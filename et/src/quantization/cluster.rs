use std::{
    fs::File,
    io::{self, BufWriter, Write},
    num::NonZero,
    path::PathBuf,
};

use clap::Args;
use easy_tiger::{
    input::{SubsetViewVectorStore, VecVectorStore, VectorStore},
    kmeans::{EMeansParams, emeans},
};
use half::slice::HalfFloatSliceExt;
use indicatif::ProgressIterator;
use rand::SeedableRng;
use vectors::f16;

use crate::ui::{progress_bar, progress_spinner};

#[derive(Args)]
pub struct ClusterArgs {
    /// Output file to write cluster centers as f16 vectors in BigANN format.
    #[arg(short, long)]
    output: PathBuf,

    /// Number of centers to compute.
    ///
    /// If 1, the mean vector of the data set is computed.
    ///
    /// If >1, e-means is used to compute centers.
    #[arg(short, long)]
    centers: NonZero<usize>,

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
}

pub fn cluster(
    args: ClusterArgs,
    doc_vectors: &(impl VectorStore<Elem = f16> + Send + Sync),
) -> io::Result<()> {
    let k = args.centers.get();
    if doc_vectors.elem_stride() == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "doc vectors must have non-zero dimensionality",
        ));
    }
    if k > doc_vectors.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "centers ({k}) must not exceed doc vector count ({})",
                doc_vectors.len()
            ),
        ));
    }

    let centers = compute_centers(doc_vectors, k, args.max_points_per_centroid, args.seed);

    let count = u32::try_from(centers.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("center count ({}) exceeds u32::MAX", centers.len()),
        )
    })?;
    let dims = u32::try_from(centers.elem_stride()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "vector dimensionality ({}) exceeds u32::MAX",
                centers.elem_stride()
            ),
        )
    })?;

    let mut out = BufWriter::new(File::create(&args.output)?);
    out.write_all(&count.to_le_bytes())?;
    out.write_all(&dims.to_le_bytes())?;
    let mut narrowed = vec![f16::ZERO; centers.elem_stride()];
    for center in centers.iter() {
        narrowed.convert_from_f32_slice(center);
        for &x in narrowed.iter() {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    out.flush()?;

    Ok(())
}

fn compute_centers(
    doc_vectors: &(impl VectorStore<Elem = f16> + Send + Sync),
    k: usize,
    max_points_per_centroid: usize,
    seed: u64,
) -> VecVectorStore<f32> {
    if k == 1 {
        let mean = compute_center(doc_vectors);
        let mut centers = VecVectorStore::with_capacity(doc_vectors.elem_stride(), 1);
        centers.push(&mean);
        centers
    } else {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);
        let sample_size = if max_points_per_centroid > 0 {
            k.saturating_mul(max_points_per_centroid)
                .min(doc_vectors.len())
        } else {
            doc_vectors.len()
        };
        let spinner = progress_spinner(format!(
            "e-means: computing {k} centers from {sample_size} vectors",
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
                k,
                &EMeansParams::default(),
                &mut rng,
                update_spinner,
            )
        } else {
            emeans(
                doc_vectors,
                k,
                &EMeansParams::default(),
                &mut rng,
                update_spinner,
            )
        };
        spinner.finish_using_style();
        centers
    }
}

fn compute_center(vectors: &impl VectorStore<Elem = f16>) -> Vec<f32> {
    let mut mean = vec![0.0; vectors.elem_stride()];
    let mut widened = vec![0.0f32; vectors.elem_stride()];
    for (i, v) in vectors
        .iter()
        .enumerate()
        .progress_with(progress_bar(vectors.len(), "Computing center"))
    {
        v.convert_to_f32_slice(&mut widened);
        for (d, m) in widened.iter().zip(mean.iter_mut()) {
            let delta = *d as f64 - *m;
            *m += delta / (i + 1) as f64;
        }
    }
    mean.into_iter().map(|m| m as f32).collect()
}

#[cfg(test)]
mod test {
    use super::*;
    use easy_tiger::input::DerefVectorStore;
    use memmap2::Mmap;

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("et_cluster_{}_{name}", std::process::id()));
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn make_f16_store(rows: &[&[f32]]) -> VecVectorStore<f16> {
        let dims = rows[0].len();
        let mut store = VecVectorStore::with_capacity(dims, rows.len());
        let mut buf = vec![f16::ZERO; dims];
        for row in rows {
            buf.convert_from_f32_slice(row);
            store.push(&buf);
        }
        store
    }

    #[test]
    fn single_center_writes_mean_bigann_f16() {
        let docs = make_f16_store(&[
            &[1.0, 2.0, 3.0, 4.0],
            &[3.0, 4.0, 5.0, 6.0],
            &[5.0, 6.0, 7.0, 8.0],
        ]);
        let tmp = TempFile::new("single_center.f16vecs");

        cluster(
            ClusterArgs {
                output: tmp.0.clone(),
                centers: NonZero::new(1).unwrap(),
                max_points_per_centroid: 256,
                seed: 42,
            },
            &docs,
        )
        .unwrap();

        let raw = std::fs::read(&tmp.0).unwrap();
        assert_eq!(raw.len(), 8 + 4 * 2);
        assert_eq!(&raw[0..4], &1u32.to_le_bytes());
        assert_eq!(&raw[4..8], &4u32.to_le_bytes());

        let loaded: DerefVectorStore<f16, Mmap> = DerefVectorStore::from_file(&tmp.0).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded.elem_stride(), 4);
        assert_eq!(loaded[0].to_f32_vec(), vec![3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn multiple_centers_writes_emeans_bigann_f16() {
        let mut rows = Vec::new();
        for _ in 0..20 {
            rows.push([10.0f32, 0.0, 0.0, 0.0]);
            rows.push([0.0f32, 10.0, 0.0, 0.0]);
            rows.push([0.0f32, 0.0, 10.0, 0.0]);
        }
        let slices: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
        let docs = make_f16_store(&slices);
        let tmp_a = TempFile::new("multi_center_a.f16vecs");
        let tmp_b = TempFile::new("multi_center_b.f16vecs");

        for tmp in [&tmp_a, &tmp_b] {
            cluster(
                ClusterArgs {
                    output: tmp.0.clone(),
                    centers: NonZero::new(3).unwrap(),
                    max_points_per_centroid: 10,
                    seed: 12345,
                },
                &docs,
            )
            .unwrap();
        }

        // Same seed produces byte-identical output.
        assert_eq!(
            std::fs::read(&tmp_a.0).unwrap(),
            std::fs::read(&tmp_b.0).unwrap()
        );

        let loaded: DerefVectorStore<f16, Mmap> = DerefVectorStore::from_file(&tmp_a.0).unwrap();
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded.elem_stride(), 4);

        // Each true cluster center should be closely matched by one of the output centers.
        let expected = [
            [10.0f32, 0.0, 0.0, 0.0],
            [0.0f32, 10.0, 0.0, 0.0],
            [0.0f32, 0.0, 10.0, 0.0],
        ];
        for target in &expected {
            let min_dist = loaded
                .iter()
                .map(|c| {
                    c.to_f32_vec()
                        .iter()
                        .zip(target)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f32>()
                        .sqrt()
                })
                .fold(f32::INFINITY, f32::min);
            assert!(
                min_dist < 0.1,
                "expected center {target:?} not recovered (min_dist={min_dist})"
            );
        }
    }

    #[test]
    fn rejects_more_centers_than_docs() {
        let docs = make_f16_store(&[&[1.0, 2.0], &[3.0, 4.0]]);
        let tmp = TempFile::new("too_many_centers.f16vecs");

        let err = cluster(
            ClusterArgs {
                output: tmp.0.clone(),
                centers: NonZero::new(3).unwrap(),
                max_points_per_centroid: 256,
                seed: 1,
            },
            &docs,
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }
}
