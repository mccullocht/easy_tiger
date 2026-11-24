mod cpu;
#[cfg(feature = "wgpu")]
mod gpu;

use std::{
    fs::File,
    io::{self, BufWriter, Read, Write},
    num::NonZero,
    path::{Path, PathBuf},
};

use clap::{Args, ValueEnum};
use vectors::VectorSimilarity;

use crate::neighbor_util::TopNeighbors;

/// Element format of input vector files.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum VectorFormat {
    /// Little-endian IEEE f16 values.
    F16,
    /// Raw signed 8-bit integers.
    I8,
}

#[derive(Args)]
pub struct ComputeNeighborsArgs {
    /// Path to f16 or i8 vectors in BigANN format: an 8 byte `<len,dim>` header followed by
    /// little-endian vector data.
    ///
    /// If this refers to the same file as `doc_vectors`, each query's own vector is filtered
    /// out of its neighbor list (it would otherwise always be its own nearest neighbor at
    /// distance 0).
    #[arg(long)]
    query_vectors: PathBuf,
    /// Maximum number of query vectors to process.
    #[arg(long)]
    query_limit: Option<usize>,
    /// Path to f16 or i8 vectors in BigANN format: an 8 byte `<len,dim>` header followed by
    /// little-endian vector data.
    #[arg(long)]
    doc_vectors: PathBuf,
    /// Maximum number of doc vectors to process.
    #[arg(long)]
    doc_limit: Option<usize>,

    /// Element format of the input vector files. If omitted, inferred from the BigANN file
    /// headers and sizes (1 byte per element = i8, 2 bytes per element = f16).
    #[arg(short, long, value_enum)]
    format: Option<VectorFormat>,

    /// Similarity function to use.
    #[arg(short, long)]
    similarity: VectorSimilarity,

    /// Path to neighbors file to write.
    ///
    /// The output file is written in BigANN format: a <count,neighbors_len> header followed by
    /// one row for each vector in query_vectors, each row containing neighbors_len vertex ids as
    /// little-endian u32.
    #[arg(short, long)]
    neighbors: PathBuf,
    /// Number of neighbors for each query in the neighbors file.
    #[arg(long, default_value_t = NonZero::new(100).unwrap())]
    neighbors_len: NonZero<usize>,

    /// If true, force the computation to run on the CPU even if a GPU adapter is available.
    #[arg(long, default_value_t = false)]
    force_cpu: bool,
}

/// Infer the vector element format of a BigANN file from its `<count,dims>` header and byte size.
/// Returns `Ok(None)` if the file has zero entries (`count == 0` or `dims == 0`).
fn detect_file_format(path: &Path) -> io::Result<Option<VectorFormat>> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{}: file is only {file_len} bytes, too short for a BigANN header",
                path.display()
            ),
        ));
    }
    let mut header = [0u8; 8];
    file.read_exact(&mut header)?;
    let count = u32::from_le_bytes(header[0..4].try_into().unwrap()) as u64;
    let dims = u32::from_le_bytes(header[4..8].try_into().unwrap()) as u64;
    let remaining = file_len - 8;
    let entries = count.checked_mul(dims).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{}: header count*dims overflows u64", path.display()),
        )
    })?;
    if entries == 0 {
        return if remaining == 0 {
            Ok(None)
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{}: header reports 0 entries but {remaining} trailing bytes remain",
                    path.display()
                ),
            ))
        };
    }
    if remaining == entries {
        Ok(Some(VectorFormat::I8))
    } else if remaining == entries * 2 {
        Ok(Some(VectorFormat::F16))
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{}: cannot infer vector format from {remaining} payload bytes for {count}x{dims} entries (expected 1 byte for i8 or 2 bytes for f16)",
                path.display()
            ),
        ))
    }
}

/// Resolve the input vector format from `--format` or by inspecting both input files.
fn resolve_format(args: &ComputeNeighborsArgs) -> io::Result<VectorFormat> {
    if let Some(format) = args.format {
        return Ok(format);
    }
    let q_fmt = detect_file_format(&args.query_vectors)?;
    let d_fmt = detect_file_format(&args.doc_vectors)?;
    match (q_fmt, d_fmt) {
        (Some(q), Some(d)) if q != d => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("query and doc vectors have different formats ({q:?} vs {d:?})"),
        )),
        (Some(f), _) | (_, Some(f)) => Ok(f),
        (None, None) => Ok(VectorFormat::F16),
    }
}

/// Returns true if `query_vectors` and `doc_vectors` refer to the same file, in which case a
/// query vector will also appear among the doc vectors and should be excluded from its own
/// neighbor list.
pub(super) fn filters_self(args: &ComputeNeighborsArgs) -> bool {
    match (
        std::fs::canonicalize(&args.query_vectors),
        std::fs::canonicalize(&args.doc_vectors),
    ) {
        (Ok(q), Ok(d)) => q == d,
        _ => false,
    }
}

/// Number of neighbors to retain per query while accumulating results. When `query_vectors` and
/// `doc_vectors` are the same file, one extra slot is kept so a self-match can be filtered out in
/// [`write_neighbors`] while still leaving `neighbors_len` real neighbors behind.
pub(super) fn top_k(args: &ComputeNeighborsArgs) -> usize {
    args.neighbors_len.get() + if filters_self(args) { 1 } else { 0 }
}

pub fn compute_neighbors(args: ComputeNeighborsArgs) -> io::Result<()> {
    let format = resolve_format(&args)?;
    #[cfg(feature = "wgpu")]
    if let Some(adapter) = gpu::try_adapter()
        && !args.force_cpu
    {
        return gpu::run(adapter, &args, format);
    }
    cpu::run(&args, format)
}

/// Write `results` (one entry per query) to `args.neighbors` in BigANN format: a
/// `<count,neighbors_len>` header followed by up to `neighbors_len` little-endian `u32` vertex
/// ids per row.
fn write_neighbors(args: &ComputeNeighborsArgs, results: Vec<TopNeighbors>) -> io::Result<()> {
    let k = args.neighbors_len.get();
    let self_filter = filters_self(args);
    let mut writer = BufWriter::new(File::create(&args.neighbors)?);
    writer.write_all(&(results.len() as u32).to_le_bytes())?;
    writer.write_all(&(k as u32).to_le_bytes())?;
    for (q, neighbors) in results
        .into_iter()
        .map(TopNeighbors::into_neighbors)
        .enumerate()
    {
        let filtered = neighbors
            .into_iter()
            .filter(|n| !self_filter || n.vertex() != q as i64)
            .take(k);
        for n in filtered {
            writer.write_all(&(n.vertex() as u32).to_le_bytes())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod test {
    use std::{fs::File, io::Write, num::NonZero, path::Path};

    use easy_tiger::input::{DerefVectorStore, VectorStore};
    use rand::{RngExt, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;
    use vectors::{F32VectorCoding, VectorSimilarity, f16, int8};

    use super::*;

    fn write_i8_file(path: &Path, vecs: &[Vec<i8>]) {
        let dims = vecs.first().map_or(0, Vec::len);
        let mut f = File::create(path).unwrap();
        f.write_all(&(vecs.len() as u32).to_le_bytes()).unwrap();
        f.write_all(&(dims as u32).to_le_bytes()).unwrap();
        for v in vecs {
            assert_eq!(v.len(), dims);
            f.write_all(bytemuck::cast_slice(v)).unwrap();
        }
    }

    fn write_f16_file(path: &Path, vecs: &[Vec<f16>]) {
        let dims = vecs.first().map_or(0, Vec::len);
        let mut f = File::create(path).unwrap();
        f.write_all(&(vecs.len() as u32).to_le_bytes()).unwrap();
        f.write_all(&(dims as u32).to_le_bytes()).unwrap();
        for v in vecs {
            assert_eq!(v.len(), dims);
            for &x in v {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
        }
    }

    fn read_neighbors(path: &Path) -> Vec<Vec<u32>> {
        let store: DerefVectorStore<u32, Vec<u8>> =
            DerefVectorStore::new(std::fs::read(path).unwrap()).unwrap();
        (0..store.len()).map(|i| store[i].to_vec()).collect()
    }

    fn make_i8_dataset(
        seed: u64,
        count: usize,
        dims: usize,
        include_extremes: bool,
    ) -> Vec<Vec<i8>> {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut vecs = Vec::with_capacity(count);
        if include_extremes && count >= 4 {
            vecs.push(vec![0; dims]);
            vecs.push(vec![i8::MIN; dims]);
            vecs.push(vec![i8::MAX; dims]);
            vecs.push(
                (0..dims)
                    .map(|i| if i % 2 == 0 { i8::MIN } else { i8::MAX })
                    .collect(),
            );
        }
        while vecs.len() < count {
            vecs.push(
                (0..dims)
                    .map(|_| rng.random_range(i8::MIN..=i8::MAX))
                    .collect(),
            );
        }
        vecs
    }

    fn make_args(
        query_vectors: PathBuf,
        doc_vectors: PathBuf,
        neighbors: PathBuf,
        similarity: VectorSimilarity,
        neighbors_len: usize,
        format: Option<VectorFormat>,
        force_cpu: bool,
    ) -> ComputeNeighborsArgs {
        ComputeNeighborsArgs {
            query_vectors,
            query_limit: None,
            doc_vectors,
            doc_limit: None,
            format,
            similarity,
            neighbors,
            neighbors_len: NonZero::new(neighbors_len).unwrap(),
            force_cpu,
        }
    }

    #[test]
    fn format_detection_and_validation() {
        let dir = tempfile::tempdir().unwrap();
        let i8_path = dir.path().join("vecs.i8vecs");
        let f16_path = dir.path().join("vecs.f16vecs");
        let out_path = dir.path().join("out.ivecs");

        write_i8_file(&i8_path, &make_i8_dataset(1, 16, 32, false));
        write_f16_file(
            &f16_path,
            &(0..16)
                .map(|_| vec![f16::from_f32(0.25); 32])
                .collect::<Vec<_>>(),
        );

        assert_eq!(
            detect_file_format(&i8_path).unwrap(),
            Some(VectorFormat::I8)
        );
        assert_eq!(
            detect_file_format(&f16_path).unwrap(),
            Some(VectorFormat::F16)
        );

        // Mismatched query/doc formats must fail.
        let mixed = make_args(
            i8_path.clone(),
            f16_path.clone(),
            out_path.clone(),
            VectorSimilarity::Dot,
            5,
            None,
            true,
        );
        assert!(resolve_format(&mixed).is_err());

        // Explicit format disagrees with file width -> fails when opening store.
        let wrong_explicit = make_args(
            i8_path.clone(),
            i8_path.clone(),
            out_path,
            VectorSimilarity::Dot,
            5,
            Some(VectorFormat::F16),
            true,
        );
        assert!(compute_neighbors(wrong_explicit).is_err());
    }

    #[test]
    fn cpu_i8_matches_reference_distance() {
        let dir = tempfile::tempdir().unwrap();
        let q_path = dir.path().join("q.i8vecs");
        let d_path = dir.path().join("d.i8vecs");
        let queries = make_i8_dataset(10, 20, 73, true);
        let docs = make_i8_dataset(11, 60, 73, true);
        write_i8_file(&q_path, &queries);
        write_i8_file(&d_path, &docs);

        let coder = int8::VectorCoder::default();
        let enc_q: Vec<Vec<u8>> = queries.iter().map(|v| coder.encode(v)).collect();
        let enc_d: Vec<Vec<u8>> = docs.iter().map(|v| coder.encode(v)).collect();

        let k = 15;
        for sim in VectorSimilarity::all() {
            let out_path = dir.path().join(format!("cpu_{sim}.ivecs"));
            compute_neighbors(make_args(
                q_path.clone(),
                d_path.clone(),
                out_path.clone(),
                sim,
                k,
                None,
                true,
            ))
            .unwrap();
            let got = read_neighbors(&out_path);
            assert_eq!(got.len(), queries.len());

            let dist_fn = F32VectorCoding::I8.distance_symmetric(sim).unwrap();
            for (qi, q_enc) in enc_q.iter().enumerate() {
                let mut expected: Vec<easy_tiger::Neighbor> = enc_d
                    .iter()
                    .enumerate()
                    .map(|(di, d_enc)| {
                        easy_tiger::Neighbor::new(di as i64, dist_fn.distance(q_enc, d_enc))
                    })
                    .collect();
                expected.sort_unstable();
                let expected_ids: Vec<u32> =
                    expected.iter().take(k).map(|n| n.vertex() as u32).collect();
                assert_eq!(got[qi], expected_ids, "mismatch for sim={sim} query={qi}");
            }
        }
    }

    #[test]
    fn cpu_i8_self_filtering() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("self.i8vecs");
        let out_path = dir.path().join("self.ivecs");
        let vecs = make_i8_dataset(20, 40, 48, true);
        write_i8_file(&path, &vecs);

        let k = 10;
        compute_neighbors(make_args(
            path.clone(),
            path,
            out_path.clone(),
            VectorSimilarity::Euclidean,
            k,
            Some(VectorFormat::I8),
            true,
        ))
        .unwrap();

        let got = read_neighbors(&out_path);
        assert_eq!(got.len(), vecs.len());
        for (q, row) in got.iter().enumerate() {
            assert_eq!(row.len(), k);
            assert!(
                !row.contains(&(q as u32)),
                "query {q} appeared in its own neighbor list"
            );
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn gpu_i8_matches_cpu_exact_across_kernels_and_dims() {
        let Some(adapter) = gpu::try_adapter() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let mut kernels = vec![gpu::i8::Kernel::Simt];
        if gpu::has_f16_coop_matrix(&adapter) {
            let info = adapter.get_info();
            let lanes = info.subgroup_min_size.max(32).min(info.subgroup_max_size);
            kernels.push(gpu::i8::Kernel::CoopMatrix { lanes });
        }

        // Cover non-aligned small dims, 1024 boundary, and >1024 chunked accumulation.
        for dims in [17usize, 300, 1024, 1500] {
            let q_path = dir.path().join(format!("q_{dims}.i8vecs"));
            let d_path = dir.path().join(format!("d_{dims}.i8vecs"));
            let queries = make_i8_dataset(100 + dims as u64, 73, dims, true);
            let docs = make_i8_dataset(200 + dims as u64, 211, dims, true);
            write_i8_file(&q_path, &queries);
            write_i8_file(&d_path, &docs);

            for sim in VectorSimilarity::all() {
                let cpu_out = dir.path().join(format!("cpu_{dims}_{sim}.ivecs"));
                compute_neighbors(make_args(
                    q_path.clone(),
                    d_path.clone(),
                    cpu_out.clone(),
                    sim,
                    32,
                    None,
                    true,
                ))
                .unwrap();
                let expected = read_neighbors(&cpu_out);

                for &kernel in &kernels {
                    let gpu_out = dir
                        .path()
                        .join(format!("gpu_{dims}_{sim}_{kernel:?}.ivecs"));
                    let args = make_args(
                        q_path.clone(),
                        d_path.clone(),
                        gpu_out.clone(),
                        sim,
                        32,
                        Some(VectorFormat::I8),
                        false,
                    );
                    gpu::i8::run_with_kernel(adapter.clone(), &args, kernel).unwrap();
                    let actual = read_neighbors(&gpu_out);
                    assert_eq!(
                        actual, expected,
                        "GPU mismatch for dims={dims} sim={sim} kernel={kernel:?}"
                    );
                }
            }
        }

        // Verify self-filtering on GPU as well.
        let self_path = dir.path().join("self_gpu.i8vecs");
        write_i8_file(&self_path, &make_i8_dataset(555, 80, 128, true));
        let cpu_self = dir.path().join("self_cpu.ivecs");
        let gpu_self = dir.path().join("self_gpu.ivecs");
        compute_neighbors(make_args(
            self_path.clone(),
            self_path.clone(),
            cpu_self.clone(),
            VectorSimilarity::Dot,
            20,
            None,
            true,
        ))
        .unwrap();
        compute_neighbors(make_args(
            self_path.clone(),
            self_path,
            gpu_self.clone(),
            VectorSimilarity::Dot,
            20,
            None,
            false,
        ))
        .unwrap();
        assert_eq!(read_neighbors(&gpu_self), read_neighbors(&cpu_self));
    }

    #[cfg(feature = "wgpu")]
    fn make_f16_dataset(seed: u64, count: usize, dims: usize, scale: f32) -> Vec<Vec<f16>> {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        (0..count)
            .map(|_| {
                let raw: Vec<f32> = (0..dims)
                    .map(|_| rng.random_range(-1.0f32..=1.0f32))
                    .collect();
                let norm = raw.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
                raw.into_iter()
                    .map(|x| f16::from_f32((x / norm) * scale))
                    .collect()
            })
            .collect()
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn gpu_f16_matches_cpu_across_kernels_and_dims() {
        let Some(adapter) = gpu::try_adapter() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let mut kernels = vec![gpu::f16::Kernel::Simt];
        if gpu::has_f16_coop_matrix(&adapter) {
            let info = adapter.get_info();
            let lanes = info.subgroup_min_size.max(32).min(info.subgroup_max_size);
            kernels.push(gpu::f16::Kernel::CoopMatrix { lanes });
        }

        // Cover unaligned dims, non-power-of-two dims, and 1024-dim aligned vectors.
        for dims in [17usize, 300, 1024] {
            let q_path = dir.path().join(format!("q_{dims}.f16vecs"));
            let d_path = dir.path().join(format!("d_{dims}.f16vecs"));
            let queries = make_f16_dataset(300 + dims as u64, 73, dims, 1.0);
            let docs = make_f16_dataset(400 + dims as u64, 211, dims, 1.0);
            write_f16_file(&q_path, &queries);
            write_f16_file(&d_path, &docs);

            for sim in VectorSimilarity::all() {
                let cpu_out = dir.path().join(format!("cpu_f16_{dims}_{sim}.ivecs"));
                compute_neighbors(make_args(
                    q_path.clone(),
                    d_path.clone(),
                    cpu_out.clone(),
                    sim,
                    32,
                    None,
                    true,
                ))
                .unwrap();
                let expected = read_neighbors(&cpu_out);

                for &kernel in &kernels {
                    let gpu_out = dir
                        .path()
                        .join(format!("gpu_f16_{dims}_{sim}_{kernel:?}.ivecs"));
                    let args = make_args(
                        q_path.clone(),
                        d_path.clone(),
                        gpu_out.clone(),
                        sim,
                        32,
                        Some(VectorFormat::F16),
                        false,
                    );
                    gpu::f16::run_with_kernel(adapter.clone(), &args, kernel).unwrap();
                    let actual = read_neighbors(&gpu_out);
                    assert_eq!(
                        actual, expected,
                        "GPU f16 mismatch for dims={dims} sim={sim} kernel={kernel:?}"
                    );
                }
            }
        }

        // Stress catastrophic cancellation in Euclidean `||q||^2 + ||d||^2 - 2(q.d)`:
        // large-norm vectors (~100) with near-duplicate doc pairs (distance ~ 1e-3 vs norm^2 ~ 1e4).
        let dims = 256;
        let q_path = dir.path().join("q_cancel.f16vecs");
        let d_path = dir.path().join("d_cancel.f16vecs");
        let queries = make_f16_dataset(777, 64, dims, 100.0);
        let mut docs = make_f16_dataset(888, 128, dims, 100.0);
        for (qi, q) in queries.iter().enumerate() {
            // Insert an identical copy and a slightly perturbed copy for every query.
            docs.push(q.clone());
            let mut near = q.clone();
            near[qi % dims] = f16::from_f32(near[qi % dims].to_f32() + 0.0625);
            docs.push(near);
        }
        write_f16_file(&q_path, &queries);
        write_f16_file(&d_path, &docs);

        let cpu_cancel = dir.path().join("cpu_cancel.ivecs");
        compute_neighbors(make_args(
            q_path.clone(),
            d_path.clone(),
            cpu_cancel.clone(),
            VectorSimilarity::Euclidean,
            16,
            None,
            true,
        ))
        .unwrap();
        let expected_cancel = read_neighbors(&cpu_cancel);
        for &kernel in &kernels {
            let gpu_cancel = dir.path().join(format!("gpu_cancel_{kernel:?}.ivecs"));
            let args = make_args(
                q_path.clone(),
                d_path.clone(),
                gpu_cancel.clone(),
                VectorSimilarity::Euclidean,
                16,
                Some(VectorFormat::F16),
                false,
            );
            gpu::f16::run_with_kernel(adapter.clone(), &args, kernel).unwrap();
            assert_eq!(
                read_neighbors(&gpu_cancel),
                expected_cancel,
                "GPU f16 Euclidean cancellation mismatch for kernel={kernel:?}"
            );
        }

        // Verify self-filtering on GPU for f16.
        let self_path = dir.path().join("self_gpu.f16vecs");
        write_f16_file(&self_path, &make_f16_dataset(999, 80, 128, 1.0));
        let cpu_self = dir.path().join("self_f16_cpu.ivecs");
        let gpu_self = dir.path().join("self_f16_gpu.ivecs");
        compute_neighbors(make_args(
            self_path.clone(),
            self_path.clone(),
            cpu_self.clone(),
            VectorSimilarity::Euclidean,
            20,
            None,
            true,
        ))
        .unwrap();
        compute_neighbors(make_args(
            self_path.clone(),
            self_path,
            gpu_self.clone(),
            VectorSimilarity::Euclidean,
            20,
            None,
            false,
        ))
        .unwrap();
        assert_eq!(read_neighbors(&gpu_self), read_neighbors(&cpu_self));
    }
}
