use std::{io, path::PathBuf};

use crate::{neighbor_util::TopNeighbors, recall::RecallComputer, ui::progress_bar};
use clap::Args;
use easy_tiger::input::{DerefVectorStore, VectorStore};
use half::slice::HalfFloatSliceExt;
use memmap2::Mmap;
use rayon::prelude::*;
use tdigests::TDigest;
use vectors::{
    CenterAdjustment, EstimatedDistance, F32VectorCoding, QueryVectorDistance, VectorSimilarity,
    f16,
};

use super::centers::CentersArgs;

/// Number of encoded docs scored per query scorer visit so each query's lookup tables / state
/// stays hot in L1 cache rather than streaming from DRAM on every doc.
const DOC_TILE_SIZE: usize = 64;

#[derive(Args)]
pub struct QuantizationRecallArgs {
    /// Query vectors: f16 vectors in BigANN format (an 8 byte `<len,dim>` header followed by
    /// little-endian f16 vector data).
    #[arg(long)]
    query_vectors: PathBuf,
    /// If set, only process this many input queries.
    #[arg(long)]
    query_limit: Option<usize>,
    /// If set, quantize queries before scoring, bypassing any f32 x quantized distance
    /// implementation. f32 x quantized scoring is typically more accurate but slower.
    #[arg(long, default_value_t = false)]
    quantize_query: bool,

    /// Vector coding to evaluate.
    #[arg(short, long)]
    format: F32VectorCoding,
    /// Similarity function to use.
    #[arg(long)]
    similarity: VectorSimilarity,

    #[command(flatten)]
    recall: crate::recall::RecallArgs,

    /// Multiplier for recall k.
    ///
    /// Collect k * k_mult neighbors for each query and compute recall using that set. This
    /// simulates recall with full-fidelity reranking where we over retrieve to get the final set.
    #[arg(long, default_value_t = 1.0)]
    k_mult: f64,

    /// Z-Score applied to error bounds.
    ///
    /// Higher values increase confidence that recall will be accurate at the cost of higher rerank
    /// depth.
    #[arg(long, default_value_t = 1.0)]
    z_score: f64,

    #[command(flatten)]
    centers: CentersArgs,

    #[command(flatten)]
    rotation: super::RotationArgs,
}

pub fn recall(
    args: QuantizationRecallArgs,
    doc_vectors: &(impl VectorStore<Elem = f16> + Send + Sync),
) -> io::Result<()> {
    let query_vectors: DerefVectorStore<f16, Mmap> =
        DerefVectorStore::from_file(args.query_vectors)?;
    if query_vectors.elem_stride() != doc_vectors.elem_stride() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "query and doc vectors must have the same dimensionality ({} vs {})",
                query_vectors.elem_stride(),
                doc_vectors.elem_stride()
            ),
        ));
    }
    let query_limit = args
        .query_limit
        .unwrap_or(query_vectors.len())
        .min(query_vectors.len());

    let recall_computer = RecallComputer::from_args(args.recall)?.ok_or(io::Error::new(
        io::ErrorKind::InvalidInput,
        "must provide recall args",
    ))?;

    let rotator = args.rotation.rotator(doc_vectors.elem_stride());
    let centers = args
        .centers
        .load(doc_vectors.elem_stride(), rotator.as_ref())?;

    let coder = args.format.coder();
    let num_centers = centers.as_ref().map_or(1, |cs| cs.len());
    let use_asymmetric_centering =
        centers.is_some() && !args.quantize_query && args.format.supports_asymmetric_centering();

    enum QueryScorer {
        PerCenter(Vec<Box<dyn QueryVectorDistance>>),
        Asymmetric {
            scorer: Box<dyn QueryVectorDistance>,
            adjustments: Vec<CenterAdjustment>,
        },
    }

    impl QueryScorer {
        #[inline]
        fn estimated_distance(&self, doc: &[u8], center_idx: usize) -> EstimatedDistance {
            match self {
                Self::PerCenter(scorers) => scorers[center_idx].estimated_distance(doc, None),
                Self::Asymmetric {
                    scorer,
                    adjustments,
                } => scorer.estimated_distance(doc, Some(adjustments[center_idx])),
            }
        }
    }

    let query_scorers = (0..query_limit)
        .into_par_iter()
        .map(|i| {
            let query =
                vectors::prepare_vector_from_f16(&query_vectors[i], rotator.as_ref(), false, None);
            if use_asymmetric_centering {
                let cs = centers.as_ref().unwrap();
                let adjustments = (0..cs.len())
                    .map(|ci| CenterAdjustment::new(&query, &cs[ci]))
                    .collect();
                let scorer = args
                    .format
                    .query_distance_asymmetric(args.similarity, query);
                QueryScorer::Asymmetric {
                    scorer,
                    adjustments,
                }
            } else {
                let scorers = (0..num_centers)
                    .map(|ci| {
                        let center = centers.as_ref().map(|cs| cs[ci].as_ref());
                        let query = vectors::prepare_vector(&query, None, false, center);
                        if args.quantize_query {
                            args.format
                                .query_distance_symmetric(args.similarity, coder.encode(&query))
                                .expect("supports symmetric distance")
                        } else {
                            args.format
                                .query_distance_asymmetric(args.similarity, query)
                        }
                    })
                    .collect();
                QueryScorer::PerCenter(scorers)
            }
        })
        .collect::<Vec<_>>();

    let k = recall_computer.k();
    let result_len = (k as f64 * args.k_mult) as usize;
    let mut query_k = Vec::with_capacity(query_limit);
    query_k.resize_with(query_limit, || TopNeighbors::new(result_len));

    struct TileDoc {
        id: i64,
        center_idx: usize,
        slot: usize,
    }
    struct TileScratch {
        doc_f32: Vec<f32>,
        prepared: Vec<f32>,
        encoded_docs: Vec<u8>,
        docs: Vec<TileDoc>,
    }

    let dims = doc_vectors.elem_stride();
    let encoded_len = coder.byte_len(dims);
    let tile_count = doc_vectors.len().div_ceil(DOC_TILE_SIZE);
    let pb = progress_bar(doc_vectors.len(), "scoring");
    (0..tile_count).into_par_iter().for_each_init(
        || TileScratch {
            doc_f32: vec![0.0; dims],
            prepared: vec![0.0; dims],
            encoded_docs: vec![0; DOC_TILE_SIZE * encoded_len],
            docs: Vec::with_capacity(DOC_TILE_SIZE),
        },
        |scratch, tile| {
            let start = tile * DOC_TILE_SIZE;
            let len = (doc_vectors.len() - start).min(DOC_TILE_SIZE);
            scratch.docs.clear();
            for (slot, d) in (start..start + len).enumerate() {
                doc_vectors[d].convert_to_f32_slice(&mut scratch.doc_f32);
                vectors::prepare_vector_in_place(
                    &mut scratch.doc_f32,
                    rotator.as_ref(),
                    false,
                    None,
                );
                let out = &mut scratch.encoded_docs[slot * encoded_len..(slot + 1) * encoded_len];
                let center_idx = if let Some(cs) = centers.as_ref() {
                    let center_idx = cs.select_center(&scratch.doc_f32);
                    scratch.prepared.copy_from_slice(&scratch.doc_f32);
                    vectors::prepare_vector_in_place(
                        &mut scratch.prepared,
                        None,
                        false,
                        Some(&cs[center_idx]),
                    );
                    if use_asymmetric_centering {
                        coder.encode_centered_to(&scratch.prepared, &cs[center_idx], out);
                    } else {
                        coder.encode_to(&scratch.prepared, out);
                    }
                    center_idx
                } else {
                    coder.encode_to(&scratch.doc_f32, out);
                    0
                };
                scratch.docs.push(TileDoc {
                    id: d as i64,
                    center_idx,
                    slot,
                });
            }
            if num_centers > 1 {
                scratch.docs.sort_unstable_by_key(|doc| doc.center_idx);
            }
            for (q, s) in query_scorers.iter().enumerate() {
                let top_k = &query_k[q];
                for doc in &scratch.docs {
                    let bytes =
                        &scratch.encoded_docs[doc.slot * encoded_len..(doc.slot + 1) * encoded_len];
                    let mut estimate = s.estimated_distance(bytes, doc.center_idx);
                    estimate.error *= args.z_score;
                    top_k.add_estimate(doc.id, estimate);
                }
            }
            pb.inc(len as u64);
        },
    );
    pb.finish();

    let mut depth = Vec::with_capacity(query_k.len());
    let mut truncated_recall = Vec::with_capacity(query_k.len());
    let mut untruncated_recall = Vec::with_capacity(query_k.len());
    for (i, r) in query_k.into_iter().enumerate() {
        let mut results = r.into_neighbors();
        depth.push(results.len() as f64);
        untruncated_recall.push(recall_computer.compute_recall(i, &results));
        results.truncate(k);
        truncated_recall.push(recall_computer.compute_recall(i, &results));
    }
    println!(
        "Truncated   {}",
        recall_computer.summarize(&truncated_recall)
    );
    println!(
        "Untruncated {}",
        recall_computer.summarize(&untruncated_recall)
    );
    let mean_depth = depth.iter().copied().sum::<f64>() / depth.len() as f64;
    let digest = TDigest::from_values(depth);
    println!(
        "Queue depth mean {mean_depth:<6.1} p50 {:<6.1} p75 {:<6.1} p90 {:<6.1} p95 {:<6.1} p99 {:<6.1} p99.9 {:<6.1}",
        digest.estimate_quantile(0.5),
        digest.estimate_quantile(0.75),
        digest.estimate_quantile(0.9),
        digest.estimate_quantile(0.95),
        digest.estimate_quantile(0.99),
        digest.estimate_quantile(0.999)
    );

    Ok(())
}
