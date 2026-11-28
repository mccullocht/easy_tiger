use std::{io, ops::Add, path::PathBuf};

use clap::Args;
use easy_tiger::input::{DerefVectorStore, VectorStore};
use half::slice::HalfFloatSliceExt;
use memmap2::Mmap;
use rayon::prelude::*;
use smallvec::smallvec;
use vectors::{EstimatedDistance, F32VectorCoding, VectorSimilarity, f16};

use crate::ui::progress_bar;

const Z_SCORES: &[f64] = &[1.00, 1.96, 3.00];

/// Number of docs scored per query scorer visit so each query's lookup tables / state stays hot
/// in L1 cache rather than streaming from DRAM on every doc.
const DOC_TILE_SIZE: usize = 64;

#[derive(Args)]
pub struct DistanceLossArgs {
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

    /// If set, compute the center of the dataset and apply before quantizing.
    #[arg(long, default_value_t = false)]
    center: bool,

    #[command(flatten)]
    rotation: super::RotationArgs,
}

pub fn distance_loss(
    args: DistanceLossArgs,
    vectors: &(impl VectorStore<Elem = f16> + Send + Sync),
) -> io::Result<()> {
    let query_vectors: DerefVectorStore<f16, Mmap> =
        DerefVectorStore::from_file(args.query_vectors)?;
    if query_vectors.elem_stride() != vectors.elem_stride() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "query and doc vectors must have the same dimensionality ({} vs {})",
                query_vectors.elem_stride(),
                vectors.elem_stride()
            ),
        ));
    }
    let query_limit = args
        .query_limit
        .unwrap_or(query_vectors.len())
        .min(query_vectors.len());

    let rotator = args.rotation.rotator(vectors.elem_stride());
    let center = if args.center {
        let mut center = super::compute_center(vectors);
        if let Some(r) = rotator.as_ref() {
            r.rotate(&mut center);
        }
        Some(center)
    } else {
        None
    };

    let coder = args.format.coder();
    let query_scorers = (0..query_limit)
        .into_par_iter()
        .map(|i| {
            let query = query_vectors[i].to_f32_vec();
            // NB: centering f32 only makes distance comparison less efficient.
            let f32_dist =
                F32VectorCoding::F32.query_distance_asymmetric(args.similarity, query.clone());
            // Prepare the query the same way the docs are encoded: rotate then center.
            let query = vectors::prepare_vector(&query, rotator.as_ref(), false, center.as_deref());
            let qdist = if args.quantize_query {
                args.format
                    .query_distance_symmetric(args.similarity, coder.encode(&query))
                    .expect("supports symmetric distance")
            } else {
                args.format
                    .query_distance_asymmetric(args.similarity, query)
            };
            (f32_dist, qdist)
        })
        .collect::<Vec<_>>();

    struct TileScratch {
        f32_docs: Vec<f32>,
        prepared: Vec<f32>,
        encoded_docs: Vec<u8>,
        actuals: Vec<f64>,
    }

    let dims = vectors.elem_stride();
    let encoded_len = coder.byte_len(dims);
    let tile_count = vectors.len().div_ceil(DOC_TILE_SIZE);
    let pb = progress_bar(vectors.len(), "scoring");
    let stats = (0..tile_count)
        .into_par_iter()
        .map_init(
            || TileScratch {
                f32_docs: vec![0.0; DOC_TILE_SIZE * dims],
                prepared: vec![0.0; dims],
                encoded_docs: vec![0; DOC_TILE_SIZE * encoded_len],
                actuals: vec![0.0; DOC_TILE_SIZE],
            },
            |scratch, tile| {
                let start = tile * DOC_TILE_SIZE;
                let len = (vectors.len() - start).min(DOC_TILE_SIZE);
                for (i, d) in (start..start + len).enumerate() {
                    let doc_f32 = &mut scratch.f32_docs[i * dims..(i + 1) * dims];
                    vectors[d].convert_to_f32_slice(doc_f32);
                    scratch.prepared.copy_from_slice(doc_f32);
                    vectors::prepare_vector_in_place(
                        &mut scratch.prepared,
                        rotator.as_ref(),
                        false,
                        center.as_deref(),
                    );
                    coder.encode_to(
                        &scratch.prepared,
                        &mut scratch.encoded_docs[i * encoded_len..(i + 1) * encoded_len],
                    );
                }

                let mut stats = DistanceLossStats::default();
                for (f32_dist, qdist) in query_scorers.iter() {
                    for (i, actual) in scratch.actuals[..len].iter_mut().enumerate() {
                        let doc_f32 = &scratch.f32_docs[i * dims..(i + 1) * dims];
                        *actual = f32_dist.as_ref().distance(bytemuck::cast_slice(doc_f32));
                    }
                    for (i, &actual) in scratch.actuals[..len].iter().enumerate() {
                        let doc_q = &scratch.encoded_docs[i * encoded_len..(i + 1) * encoded_len];
                        let estimate = qdist.as_ref().estimated_distance(doc_q);
                        stats.add_sample(actual, estimate);
                    }
                }
                pb.inc(len as u64);
                stats
            },
        )
        .reduce(DistanceLossStats::default, |a, b| a + b);
    pb.finish();

    let mean_z = if stats.z_count > 0 {
        stats.error_z_sum / stats.z_count as f64
    } else {
        0.0
    };
    println!(
        "Vectors: {} mean abs error: {:.6} mean square error: {:.6} mean Z score {:.6}",
        stats.count,
        stats.error_sum / stats.count as f64,
        stats.error_sq_sum / stats.count as f64,
        mean_z,
    );
    if stats.z_count > 0 {
        for (&z, s) in Z_SCORES.iter().zip(stats.zstats.iter()) {
            println!(
                "Z={z:.2} in range {:5.2}% over estimate {:5.2}% under estimate {:5.2}%",
                (s.in_range as f64 / stats.z_count as f64) * 100.0,
                (s.over as f64 / stats.z_count as f64) * 100.0,
                (s.under as f64 / stats.z_count as f64) * 100.0,
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct DistanceLossStats {
    count: usize,
    z_count: usize,
    error_sum: f64,
    error_sq_sum: f64,
    error_z_sum: f64,
    zstats: smallvec::SmallVec<[ZScoreStats; 4]>,
}

impl DistanceLossStats {
    fn add_sample(&mut self, actual: f64, estimate: EstimatedDistance) {
        let diff = actual - estimate.distance;
        self.count += 1;
        self.error_sum += diff.abs();
        self.error_sq_sum += diff.powi(2);
        if estimate.error > 0.0 {
            self.z_count += 1;
            self.error_z_sum += diff.abs() / estimate.error;
            for (s, &z) in self.zstats.iter_mut().zip(Z_SCORES.iter()) {
                s.add_sample(actual, estimate, z);
            }
        }
    }
}

impl Default for DistanceLossStats {
    fn default() -> Self {
        Self {
            count: 0,
            z_count: 0,
            error_sum: 0.0,
            error_sq_sum: 0.0,
            error_z_sum: 0.0,
            zstats: smallvec![ZScoreStats::default(); Z_SCORES.len()],
        }
    }
}

impl Add<DistanceLossStats> for DistanceLossStats {
    type Output = Self;

    fn add(self, rhs: DistanceLossStats) -> Self::Output {
        Self {
            count: self.count + rhs.count,
            z_count: self.z_count + rhs.z_count,
            error_sum: self.error_sum + rhs.error_sum,
            error_sq_sum: self.error_sq_sum + rhs.error_sq_sum,
            error_z_sum: self.error_z_sum + rhs.error_z_sum,
            zstats: self
                .zstats
                .into_iter()
                .zip(rhs.zstats.into_iter())
                .map(|(a, b)| a + b)
                .collect(),
        }
    }
}

#[derive(Debug, Copy, Clone, Default)]
struct ZScoreStats {
    /// Number of samples within the error bound (expanded by Z score).
    in_range: usize,
    /// Number of samples where distance was an over estimate of actual distance.
    over: usize,
    /// Number of samples where distance was an under estimate of actual distance.
    under: usize,
}

impl ZScoreStats {
    fn add_sample(&mut self, actual: f64, estimate: EstimatedDistance, z: f64) {
        let e = estimate.error * z;
        if actual < estimate.distance - e {
            self.over += 1;
        } else if actual > estimate.distance + e {
            self.under += 1;
        } else {
            self.in_range += 1;
        }
    }
}

impl Add<ZScoreStats> for ZScoreStats {
    type Output = Self;

    fn add(self, rhs: ZScoreStats) -> Self::Output {
        Self {
            in_range: self.in_range + rhs.in_range,
            over: self.over + rhs.over,
            under: self.under + rhs.under,
        }
    }
}
