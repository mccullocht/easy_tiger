use std::io;

use easy_tiger::{
    Neighbor,
    input::{DerefVectorStore, VectorStore},
};
use indicatif::ParallelProgressIterator;
use memmap2::Mmap;
use rayon::prelude::*;
use vectors::{f16, int8};

use crate::neighbor_util::TopNeighbors;

use super::{ComputeNeighborsArgs, VectorFormat, write_neighbors};

pub fn run(args: &ComputeNeighborsArgs, format: VectorFormat) -> io::Result<()> {
    match format {
        VectorFormat::F16 => run_f16(args),
        VectorFormat::I8 => run_i8(args),
    }
}

fn run_f16(args: &ComputeNeighborsArgs) -> io::Result<()> {
    let query_vectors: DerefVectorStore<f16, Mmap> =
        DerefVectorStore::from_file(&args.query_vectors)?;
    let query_limit = args
        .query_limit
        .unwrap_or(query_vectors.len())
        .min(query_vectors.len());
    let doc_vectors: DerefVectorStore<f16, Mmap> = DerefVectorStore::from_file(&args.doc_vectors)?;
    let doc_limit = args
        .doc_limit
        .unwrap_or(doc_vectors.len())
        .min(doc_vectors.len());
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

    let distance_fn = args.similarity.distance_f16();
    let top_k = super::top_k(args);
    let mut results = Vec::with_capacity(query_limit);
    results.resize_with(query_limit, || TopNeighbors::new(top_k));
    (0..doc_limit)
        .into_par_iter()
        .progress_count(doc_limit as u64)
        .for_each(|d| {
            for q in 0..query_limit {
                results[q].add(Neighbor::new(
                    d as i64,
                    distance_fn.distance_f16(&query_vectors[q], &doc_vectors[d]),
                ));
            }
        });

    write_neighbors(args, results)
}

fn run_i8(args: &ComputeNeighborsArgs) -> io::Result<()> {
    let query_vectors: DerefVectorStore<i8, Mmap> =
        DerefVectorStore::from_file(&args.query_vectors)?;
    let query_limit = args
        .query_limit
        .unwrap_or(query_vectors.len())
        .min(query_vectors.len());
    let doc_vectors: DerefVectorStore<i8, Mmap> = DerefVectorStore::from_file(&args.doc_vectors)?;
    let doc_limit = args
        .doc_limit
        .unwrap_or(doc_vectors.len())
        .min(doc_vectors.len());
    let dims = query_vectors.elem_stride();
    if dims != doc_vectors.elem_stride() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "query and doc vectors must have the same dimensionality ({} vs {})",
                dims,
                doc_vectors.elem_stride()
            ),
        ));
    }
    if dims > int8::MAX_DIMENSIONS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "i8 vectors support at most {} dimensions, got {dims}",
                int8::MAX_DIMENSIONS
            ),
        ));
    }

    let coder = int8::VectorCoder::default();
    let query_norms_sq: Vec<u32> = (0..query_limit)
        .into_par_iter()
        .map(|q| coder.norm_sq(&query_vectors[q]))
        .collect();

    let similarity = args.similarity;
    let top_k = super::top_k(args);
    let mut results = Vec::with_capacity(query_limit);
    results.resize_with(query_limit, || TopNeighbors::new(top_k));
    (0..doc_limit)
        .into_par_iter()
        .progress_count(doc_limit as u64)
        .for_each(|d| {
            let doc = &doc_vectors[d];
            let doc_norm_sq = coder.norm_sq(doc);
            for q in 0..query_limit {
                let ip = coder.inner_product(&query_vectors[q], doc);
                let dist = int8::compute_distance(similarity, ip, (query_norms_sq[q], doc_norm_sq));
                results[q].add(Neighbor::new(d as i64, dist));
            }
        });

    write_neighbors(args, results)
}
