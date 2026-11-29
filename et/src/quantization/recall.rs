use std::{io, path::PathBuf};

use crate::{
    neighbor_util::TopNeighbors,
    recall::RecallComputer,
    ui::{progress_bar, progress_spinner},
};
use clap::Args;
use easy_tiger::{
    input::{DerefVectorStore, SubsetViewVectorStore, VecVectorStore, VectorStore},
    kmeans::{EMeansParams, emeans},
};
use half::slice::HalfFloatSliceExt;
use memmap2::Mmap;
use rand::SeedableRng;
use rayon::prelude::*;
use tdigests::TDigest;
use vectors::{F32VectorCoding, VectorSimilarity, f16};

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

    /// Number of centers to compute and use.
    ///
    /// If 0, the data set will be uncentered.
    ///
    /// If 1, a mean vector will be computed and used as the center for all queries and docs.
    ///
    /// If >1, e-means will be used to compute centers. Each comparison will happen relative to
    /// the closest center for each doc.
    #[arg(long, default_value_t = 0)]
    centers: usize,

    /// Maximum number of training vectors per centroid when computing 2 or more centers.
    ///
    /// If the data set has more than `centers * max_points_per_centroid` vectors, a uniform random
    /// sample of that size is used for clustering. Set to 0 to disable sampling and train on all
    /// vectors.
    #[arg(long, default_value_t = 256)]
    max_points_per_centroid: usize,

    /// Random seed used for clustering computations.
    /// Use a fixed value for repeatability.
    #[arg(long, default_value_t = 0x7774_7370414E4E)]
    seed: u64,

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

    // Centers are computed over unrotated vectors and rotated afterward. Rotation is orthogonal so
    // this is equivalent to computing centers over rotated vectors.
    let mut centers = match args.centers {
        0 => None,
        1 => {
            let vectors = SubsetViewVectorStore::new(doc_vectors, (0..doc_vectors.len()).collect());
            let mean = super::compute_center(&vectors);
            let mut centers = VecVectorStore::with_capacity(doc_vectors.elem_stride(), 1);
            centers.push(&mean);
            Some(centers)
        }
        _ => {
            if args.centers > doc_vectors.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "centers ({}) must not exceed doc vector count ({})",
                        args.centers,
                        doc_vectors.len()
                    ),
                ));
            }
            let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(args.seed);
            let sample_size = if args.max_points_per_centroid > 0 {
                args.centers
                    .saturating_mul(args.max_points_per_centroid)
                    .min(doc_vectors.len())
            } else {
                doc_vectors.len()
            };
            let spinner = progress_spinner(format!(
                "e-means: computing {} centers from {} vectors",
                args.centers, sample_size,
            ));
            let update_spinner = |msg: String| {
                spinner.set_message(msg);
                spinner.inc(1);
            };
            let centers = if sample_size < doc_vectors.len() {
                let indices = rand::seq::index::sample(&mut rng, doc_vectors.len(), sample_size);
                let sample = SubsetViewVectorStore::new(doc_vectors, indices.into_vec());
                emeans(
                    &sample,
                    args.centers,
                    &EMeansParams::default(),
                    &mut rng,
                    update_spinner,
                )
            } else {
                emeans(
                    doc_vectors,
                    args.centers,
                    &EMeansParams::default(),
                    &mut rng,
                    update_spinner,
                )
            };
            spinner.finish_using_style();
            Some(centers)
        }
    };
    if let (Some(r), Some(cs)) = (rotator.as_ref(), centers.as_mut()) {
        for c in cs.iter_mut() {
            r.rotate(c);
        }
    }

    let coder = args.format.coder();
    let num_centers = centers.as_ref().map_or(1, |cs| cs.len());

    let query_scorers = (0..query_limit)
        .into_par_iter()
        .map(|i| {
            let query =
                vectors::prepare_vector_from_f16(&query_vectors[i], rotator.as_ref(), false, None);
            (0..num_centers)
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
                .collect::<Vec<_>>()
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
                let center_idx =
                    select_center_for_doc(&scratch.doc_f32, centers.as_ref(), args.similarity);
                let out = &mut scratch.encoded_docs[slot * encoded_len..(slot + 1) * encoded_len];
                if let Some(center) = centers.as_ref().map(|cs| cs[center_idx].as_ref()) {
                    scratch.prepared.copy_from_slice(&scratch.doc_f32);
                    vectors::prepare_vector_in_place(
                        &mut scratch.prepared,
                        None,
                        false,
                        Some(center),
                    );
                    coder.encode_to(&scratch.prepared, out);
                } else {
                    coder.encode_to(&scratch.doc_f32, out);
                }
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
                    let mut estimate = s[doc.center_idx].estimated_distance(bytes);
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

fn select_center_for_doc(
    doc: &[f32],
    centers: Option<&VecVectorStore<f32>>,
    similarity: VectorSimilarity,
) -> usize {
    if let Some(centers) = centers {
        if centers.len() == 1 {
            0
        } else {
            let dist = similarity.distance_f32();
            centers
                .iter()
                .enumerate()
                .map(|(i, c)| (i, dist.distance_f32(doc, c)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
                .unwrap()
        }
    } else {
        0
    }
}
