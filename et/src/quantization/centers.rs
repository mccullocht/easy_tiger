use std::{
    io,
    ops::Index,
    path::{Path, PathBuf},
};

use clap::Args;
use easy_tiger::input::{DerefVectorStore, VecVectorStore, VectorStore};
use half::slice::HalfFloatSliceExt;
use memmap2::Mmap;
use smallvec::SmallVec;
use vectors::{
    F32VectorCoding, F32VectorDistance, VectorSimilarity, f16, float32, rotate::Rotator,
};

/// Loaded cluster centers with pre-encoded TLVQ1 vectors for accelerated nearest-center selection.
pub struct Centers {
    vectors: VecVectorStore<f32>,
    quantized: VecVectorStore<u8>,
}

impl Centers {
    /// Construct [`Centers`] from full-fidelity `f32` center vectors.
    ///
    /// *Panics* if `vectors` is empty.
    pub fn new(vectors: VecVectorStore<f32>) -> Self {
        assert!(!vectors.is_empty(), "centers must not be empty");
        let quantized = if vectors.len() > 1 {
            let coder = F32VectorCoding::TLVQ1.coder();
            let encoded_len = coder.byte_len(vectors.elem_stride());
            let mut quantized = VecVectorStore::with_capacity(encoded_len, vectors.len());
            let mut buf = vec![0u8; encoded_len];
            for c in vectors.iter() {
                coder.encode_to(c, &mut buf);
                quantized.push(&buf);
            }
            quantized
        } else {
            VecVectorStore::new(1)
        };
        Self { vectors, quantized }
    }

    /// Number of loaded centers (always at least 1).
    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    /// Select candidate centers whose TLVQ1 estimated distance lower bound is at or below the
    /// minimum estimated distance upper bound across all centers.
    fn select_candidates(&self, doc: &[f32]) -> SmallVec<[(usize, f64); 64]> {
        const INLINE_CAP: usize = 64;
        let qdist =
            F32VectorCoding::TLVQ1.query_distance_asymmetric(VectorSimilarity::Euclidean, doc);
        let mut min_ub = f64::INFINITY;
        let mut pruned_ub = f64::INFINITY;
        let mut prune_at = INLINE_CAP;
        let mut candidates: SmallVec<[(usize, f64); INLINE_CAP]> = SmallVec::new();
        for (i, q_center) in self.quantized.iter().enumerate() {
            let est = qdist.estimated_distance(q_center, None);
            let lb = est.distance - est.error;
            if lb <= min_ub {
                let ub = est.distance + est.error;
                if ub < min_ub {
                    min_ub = ub;
                }
                if candidates.len() == prune_at {
                    if min_ub < pruned_ub {
                        candidates.retain(|&mut (_, c_lb)| c_lb <= min_ub);
                        pruned_ub = min_ub;
                    }
                    prune_at = (candidates.len() * 2).max(INLINE_CAP);
                }
                candidates.push((i, lb));
            }
        }
        if min_ub < pruned_ub {
            candidates.retain(|&mut (_, lb)| lb <= min_ub);
        }
        candidates
    }

    /// Return the index of the closest center to `doc` under Euclidean distance.
    ///
    /// When there is more than one center, compares `doc` against TLVQ1-encoded centers using
    /// distance estimates to retain the closest quantized center and any center whose lower bound
    /// may beat the best upper bound, then reranks surviving candidates against full-fidelity
    /// vectors.
    pub fn select_center(&self, doc: &[f32]) -> usize {
        debug_assert_eq!(doc.len(), self.vectors.elem_stride());
        if self.vectors.len() == 1 {
            return 0;
        }
        let candidates = self.select_candidates(doc);
        if candidates.len() == 1 {
            return candidates[0].0;
        }
        let dist = float32::EuclideanDistance::get();
        candidates
            .into_iter()
            .map(|(i, _)| (i, dist.distance_f32(doc, &self.vectors[i])))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
            .unwrap()
    }
}

impl Index<usize> for Centers {
    type Output = [f32];

    fn index(&self, index: usize) -> &Self::Output {
        &self.vectors[index]
    }
}

/// Arguments controlling optional center loading for quantization evaluation tools.
#[derive(Args)]
pub struct CentersArgs {
    /// Optional file of cluster centers: f16 vectors in BigANN format (an 8 byte `<len,dim>`
    /// header followed by little-endian f16 vector data), as produced by `cluster`.
    ///
    /// If omitted, the data set will be uncentered.
    ///
    /// If provided with 1 center, that vector is used as the center for all vectors.
    ///
    /// If provided with >1 centers, each doc vector uses its closest center.
    #[arg(long)]
    centers: Option<PathBuf>,
}

impl CentersArgs {
    /// Load and validate the configured centers file (if any), rotating centers with `rotator`.
    ///
    /// Centers are stored unrotated and rotated here alongside docs and queries. Rotation is
    /// orthogonal so this is equivalent to clustering rotated vectors directly.
    pub fn load(
        &self,
        expected_dims: usize,
        rotator: Option<&Rotator>,
    ) -> io::Result<Option<Centers>> {
        let Some(path) = self.centers.as_deref() else {
            return Ok(None);
        };
        let mut centers = load_centers(path, expected_dims)?;
        if let Some(r) = rotator {
            for c in centers.iter_mut() {
                r.rotate(c);
            }
        }
        Ok(Some(Centers::new(centers)))
    }
}

/// Load a BigANN `f16` centers file and widen its vectors to `f32`.
///
/// Validates that the file contains at least one center and that its dimensionality matches
/// `expected_dims`.
fn load_centers(path: &Path, expected_dims: usize) -> io::Result<VecVectorStore<f32>> {
    let center_vectors: DerefVectorStore<f16, Mmap> = DerefVectorStore::from_file(path)?;
    if center_vectors.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "centers file must contain at least 1 center",
        ));
    }
    if center_vectors.elem_stride() != expected_dims {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "center and doc vectors must have the same dimensionality ({} vs {})",
                center_vectors.elem_stride(),
                expected_dims
            ),
        ));
    }
    let mut centers = VecVectorStore::with_capacity(expected_dims, center_vectors.len());
    let mut widened = vec![0.0f32; expected_dims];
    for c in center_vectors.iter() {
        c.convert_to_f32_slice(&mut widened);
        centers.push(&widened);
    }
    Ok(centers)
}

#[cfg(test)]
mod test {
    use std::{fs::File, io::Write};

    use super::*;

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("et_centers_{}_{name}", std::process::id()));
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn write_bigann_f16(path: &Path, dims: usize, rows: &[&[f32]]) {
        let mut f = File::create(path).unwrap();
        f.write_all(&(rows.len() as u32).to_le_bytes()).unwrap();
        f.write_all(&(dims as u32).to_le_bytes()).unwrap();
        let mut buf = vec![f16::ZERO; dims];
        for row in rows {
            buf.convert_from_f32_slice(row);
            for &x in &buf {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        f.flush().unwrap();
    }

    #[test]
    fn load_centers_reads_bigann_f16() {
        let tmp = TempFile::new("valid_centers.f16vecs");
        write_bigann_f16(&tmp.0, 4, &[&[1.0, -2.0, 0.5, 4.0], &[0.0, 3.0, -1.5, 2.0]]);

        let loaded = load_centers(&tmp.0, 4).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.elem_stride(), 4);
        assert_eq!(&loaded[0], &[1.0, -2.0, 0.5, 4.0]);
        assert_eq!(&loaded[1], &[0.0, 3.0, -1.5, 2.0]);
    }

    #[test]
    fn load_centers_rejects_empty_file() {
        let tmp = TempFile::new("empty_centers.f16vecs");
        write_bigann_f16(&tmp.0, 4, &[]);

        let err = load_centers(&tmp.0, 4).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn load_centers_rejects_mismatched_dims() {
        let tmp = TempFile::new("mismatched_dims.f16vecs");
        write_bigann_f16(&tmp.0, 4, &[&[1.0, 2.0, 3.0, 4.0]]);

        let err = load_centers(&tmp.0, 8).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn centers_args_load_none_returns_none() {
        let args = CentersArgs { centers: None };
        assert!(args.load(4, None).unwrap().is_none());
    }

    #[test]
    fn centers_args_load_applies_rotation() {
        let tmp = TempFile::new("rotated_centers.f16vecs");
        let original = [1.0f32, 2.0, -3.0, 4.0];
        write_bigann_f16(&tmp.0, 4, &[&original]);

        let rotator = Rotator::new(4, 99);
        let mut expected = original;
        rotator.rotate(&mut expected);

        let args = CentersArgs {
            centers: Some(tmp.0.clone()),
        };
        let loaded = args.load(4, Some(&rotator)).unwrap().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(&loaded[0], &expected);
        assert_eq!(loaded.select_center(&expected), 0);
    }

    #[test]
    fn select_center_picks_nearest() {
        let mut store = VecVectorStore::with_capacity(3, 3);
        store.push(&[1.0, 0.0, 0.0]);
        store.push(&[0.0, 1.0, 0.0]);
        store.push(&[0.0, 0.0, 1.0]);
        let centers = Centers::new(store);

        assert_eq!(centers.select_center(&[0.1, 0.9, 0.1]), 1);
        assert_eq!(centers.select_center(&[0.0, 0.1, 0.95]), 2);
        assert_eq!(centers.select_center(&[0.9, 0.0, 0.0]), 0);
    }

    #[test]
    fn select_center_prunes_and_matches_exact_on_clustered_vectors() {
        use rand::{RngExt, SeedableRng};
        use rand_distr::StandardNormal;
        use rand_xoshiro::Xoshiro256PlusPlus;

        let dims = 128;
        let num_centers = 256;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

        let mut store = VecVectorStore::with_capacity(dims, num_centers);
        for _ in 0..num_centers {
            let v: Vec<f32> = (0..dims)
                .map(|_| rng.sample::<f32, _>(StandardNormal))
                .collect();
            store.push(&v);
        }
        let centers = Centers::new(store);

        let f32_dist = float32::EuclideanDistance::get();
        let mut total_candidates = 0usize;
        let mut exact_matches = 0usize;
        let num_docs = 200;

        for doc_idx in 0..num_docs {
            let target_center = doc_idx % num_centers;
            let doc: Vec<f32> = centers[target_center]
                .iter()
                .map(|&x| x + 0.15 * rng.sample::<f32, _>(StandardNormal))
                .collect();

            // Verify select_candidates matches naive full TLVQ1 bound computation and includes the
            // closest quantized center.
            let qdist = F32VectorCoding::TLVQ1
                .query_distance_asymmetric(VectorSimilarity::Euclidean, doc.as_slice());
            let estimates: Vec<_> = centers
                .quantized
                .iter()
                .map(|q| qdist.estimated_distance(q, None))
                .collect();
            let expected_min_ub = estimates
                .iter()
                .map(|e| e.distance + e.error)
                .fold(f64::INFINITY, f64::min);
            let expected_candidates: Vec<usize> = estimates
                .iter()
                .enumerate()
                .filter(|(_, e)| e.distance - e.error <= expected_min_ub)
                .map(|(i, _)| i)
                .collect();
            let closest_quantized = estimates
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.distance.total_cmp(&b.1.distance))
                .unwrap()
                .0;

            let candidates = centers.select_candidates(&doc);
            let candidate_indices: Vec<usize> = candidates.iter().map(|&(i, _)| i).collect();
            assert_eq!(candidate_indices, expected_candidates);
            assert!(candidate_indices.contains(&closest_quantized));
            total_candidates += candidates.len();

            let selected = centers.select_center(&doc);
            let exact = (0..centers.len())
                .map(|i| (i, f32_dist.distance_f32(&doc, &centers[i])))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
                .0;
            if selected == exact {
                exact_matches += 1;
            }
        }

        // TLVQ1 pruning should eliminate the vast majority of centroids.
        let mean_candidates = total_candidates as f64 / num_docs as f64;
        assert!(
            mean_candidates < (num_centers as f64) * 0.1,
            "expected strong pruning, got mean_candidates={mean_candidates:.2} of {num_centers}"
        );
        assert_eq!(exact_matches, num_docs);
    }

    #[test]
    fn select_center_reranks_close_centers_with_full_fidelity() {
        use rand::{RngExt, SeedableRng};
        use rand_distr::StandardNormal;
        use rand_xoshiro::Xoshiro256PlusPlus;

        let dims = 128;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(123);

        // Two nearly identical centers plus distant distractors: both close centers will survive
        // TLVQ1 filtering and full-fidelity reranking must resolve the closer one accurately.
        let base: Vec<f32> = (0..dims)
            .map(|_| rng.sample::<f32, _>(StandardNormal))
            .collect();
        let mut near_a = base.clone();
        let mut near_b = base.clone();
        near_a[0] += 0.05;
        near_b[0] -= 0.05;

        let mut store = VecVectorStore::with_capacity(dims, 32);
        store.push(&near_a);
        store.push(&near_b);
        for _ in 2..32 {
            let v: Vec<f32> = (0..dims)
                .map(|_| rng.sample::<f32, _>(StandardNormal))
                .collect();
            store.push(&v);
        }
        let centers = Centers::new(store);

        let mut doc_near_a = base.clone();
        doc_near_a[0] += 0.04;
        let mut doc_near_b = base.clone();
        doc_near_b[0] -= 0.04;

        let cands_a = centers.select_candidates(&doc_near_a);
        assert!(
            cands_a.len() >= 2,
            "expected both close centers to survive TLVQ1 filtering"
        );
        assert_eq!(centers.select_center(&doc_near_a), 0);
        assert_eq!(centers.select_center(&doc_near_b), 1);
    }

    #[test]
    fn select_candidates_prunes_incrementally_without_spilling_on_decreasing_distances() {
        // Construct centers at strictly decreasing distances from the query along the first axis:
        // every center improves `min_ub`, so an unpruned list would accumulate all 512 centers and
        // spill off the inline SmallVec buffer. In-loop pruning should keep it inline and still
        // match the exact full-scan candidate set.
        let dims = 64;
        let num_centers = 512;
        let mut store = VecVectorStore::with_capacity(dims, num_centers);
        for i in 0..num_centers {
            let mut v = vec![0.0f32; dims];
            // Distance decreases from 512 down to 1 along dimension 0; add a small constant offset
            // on another dimension so every vector has a non-degenerate range.
            v[0] = (num_centers - i) as f32;
            v[1] = 1.0;
            store.push(&v);
        }
        let centers = Centers::new(store);
        let mut doc = vec![0.0f32; dims];
        doc[1] = 1.0;

        let qdist = F32VectorCoding::TLVQ1
            .query_distance_asymmetric(VectorSimilarity::Euclidean, doc.as_slice());
        let estimates: Vec<_> = centers
            .quantized
            .iter()
            .map(|q| qdist.estimated_distance(q, None))
            .collect();
        let expected_min_ub = estimates
            .iter()
            .map(|e| e.distance + e.error)
            .fold(f64::INFINITY, f64::min);
        let expected_candidates: Vec<usize> = estimates
            .iter()
            .enumerate()
            .filter(|(_, e)| e.distance - e.error <= expected_min_ub)
            .map(|(i, _)| i)
            .collect();

        let candidates = centers.select_candidates(&doc);
        let candidate_indices: Vec<usize> = candidates.iter().map(|&(i, _)| i).collect();
        assert_eq!(candidate_indices, expected_candidates);
        assert!(
            !candidates.spilled(),
            "expected in-loop pruning to prevent SmallVec heap spill (cap={})",
            candidates.capacity()
        );
        assert_eq!(centers.select_center(&doc), num_centers - 1);
    }
}
