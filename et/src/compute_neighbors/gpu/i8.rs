use std::{
    io,
    ops::Range,
    sync::{atomic::Ordering, mpsc},
    time::{Duration, Instant},
};

use bytemuck::{Pod, Zeroable};
use easy_tiger::{
    Neighbor,
    input::{DerefVectorStore, VectorStore},
};
use memmap2::Mmap;
use rayon::prelude::*;
use vectors::{VectorSimilarity, int8};

use crate::{neighbor_util::TopNeighbors, ui::progress_bar};

use super::{
    BatchRange, BatchTimings, CANDIDATE_HEADER_BYTES, COOP_FEATURES, GpuParams, InFlight,
    MAX_CANDIDATE_BYTES, MAX_DISPATCH_OPS, MIN_CANDIDATE_CAPACITY, TARGET_BATCH_PAIRS, bgl_entry,
    has_f16_coop_matrix,
};
use crate::compute_neighbors::{ComputeNeighborsArgs, write_neighbors};

/// Maximum dimensionality where exact squared L2 distance fits in `u32` for any `i8` inputs:
/// `(127 - (-128))^2 * 66051 = 4_294_966_275 <= u32::MAX`.
const EUCLID_U32_MAX_DIMS: usize = (u32::MAX as usize) / (255 * 255);

/// Maximum chunk width (in dims) accumulated in `f32` cooperative matrices before flushing to
/// exact `i32`. Every `i8` is represented exactly in `f16`, and within 1024 dims every partial
/// sum satisfies `|sum| <= 128 * 128 * 1024 = 2^24`, fitting within `f32`'s exact integer range.
const COOP_EXACT_CHUNK_DIMS: usize = 1024;

/// Vector buffers are allocated in multiples of this many rows, covering every kernel's
/// workgroup tile so out-of-bounds loads past the last row of a batch cannot occur.
const ROW_ALLOC_MULTIPLE: usize = 128;

/// Queries and docs covered by one [`Kernel::CoopMatrix`] workgroup.
const COOP_TILE_Q: usize = 32;
const COOP_TILE_D: usize = 64;

/// Queries and docs covered by one [`Kernel::Simt`] workgroup.
const SIMT_TILE_Q: usize = 64;
const SIMT_TILE_D: usize = 128;

/// The `i8` distance kernel to run, chosen from the adapter's capabilities by [`Kernel::select`].
///
/// Both kernels compute exact `i32` inner products `q · d` and filter pairs on-GPU against each
/// query's current threshold for both [`VectorSimilarity::Dot`] (cosine distance) and
/// [`VectorSimilarity::Euclidean`] (squared L2 distance via `||q||² + ||d||² - 2(q·d)`).
/// Surviving pairs emit `(query, doc, ip)` and the CPU computes exact `f64` distances via
/// [`int8::compute_distance`], matching CPU results identically.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::compute_neighbors) enum Kernel {
    /// Portable `dot4I8Packed` SIMT kernel ([`SIMT_I8_SHADER`]) that runs on any adapter with no
    /// optional features. Vectors are uploaded row-major as packed `i8` bytes (4 per `u32`).
    Simt,
    /// Cooperative matrix 16x16x16 `f16 x f16 -> f32` kernel ([`COOP_I8_SHADER`] /
    /// [`COOP_I8_CHUNKED_SHADER`]). Raw packed `i8` vectors are uploaded once and converted on-GPU
    /// to 16x16 tiled `f16` by [`TILE_I8_TO_F16_SHADER`], avoiding CPU tiling overhead and
    /// halving upload traffic. Supports both `Dot` and `Euclidean`.
    ///
    /// `lanes` is the workgroup size (one subgroup; prefers Wave32 on RDNA 3/3.5 where Wave32
    /// WMMA achieves higher throughput than Wave64).
    CoopMatrix { lanes: u32 },
}

impl Kernel {
    fn select(adapter: &wgpu::Adapter) -> Self {
        if has_f16_coop_matrix(adapter) {
            let info = adapter.get_info();
            // Prefer 32-lane subgroups when supported (Wave32 is ~12% faster than Wave64 on
            // RDNA 3.5 for 32x64 WMMA), while staying within the adapter's supported range.
            let lanes = info.subgroup_min_size.max(32).min(info.subgroup_max_size);
            Self::CoopMatrix { lanes }
        } else {
            Self::Simt
        }
    }

    fn workgroup_tile(self) -> (usize, usize) {
        match self {
            Self::Simt => (SIMT_TILE_Q, SIMT_TILE_D),
            Self::CoopMatrix { .. } => (COOP_TILE_Q, COOP_TILE_D),
        }
    }

    /// Rows are zero-padded to a multiple of this many dims (zero padding changes neither inner
    /// product nor squared L2 norm).
    fn dim_multiple(self) -> usize {
        match self {
            // 4 vec4<u32> = 64 dims per stage.
            Self::Simt => 64,
            // Two 16-dim cooperative matrix steps per loop iteration.
            Self::CoopMatrix { .. } => 32,
        }
    }

    fn required_features(self) -> wgpu::Features {
        match self {
            Self::Simt => wgpu::Features::empty(),
            Self::CoopMatrix { .. } => COOP_FEATURES,
        }
    }

    fn uses_coop(self) -> bool {
        matches!(self, Self::CoopMatrix { .. })
    }

    fn shader_source(
        self,
        padded_dims: usize,
        similarity: VectorSimilarity,
        euclid_u32: bool,
    ) -> String {
        match self {
            Self::Simt => {
                let filter_row = match (similarity, euclid_u32) {
                    (VectorSimilarity::Dot, _) => "f32(ip) >= q_thr_f * bitcast<f32>(d_norms[d])",
                    (VectorSimilarity::Euclidean, true) => {
                        "(q_norm + d_norms[d] - 2u * bitcast<u32>(ip)) <= q_thr_u"
                    }
                    (VectorSimilarity::Euclidean, false) => {
                        "max(0.0, f32(q_norm) + f32(d_norms[d]) - 2.0 * f32(ip)) <= q_thr_f"
                    }
                };
                SIMT_I8_SHADER
                    .replace("__ROW_V4__", &(padded_dims / 16).to_string())
                    .replace("__FILTER_ROW__", filter_row)
            }
            Self::CoopMatrix { lanes } => {
                let filter_col = match (similarity, euclid_u32) {
                    (VectorSimilarity::Dot, _) => {
                        "f32(ip) >= bitcast<f32>(thresholds[q]) * d_norm_f"
                    }
                    (VectorSimilarity::Euclidean, true) => {
                        "(q_norms[q] + d_norm_u - 2u * bitcast<u32>(ip)) <= thresholds[q]"
                    }
                    (VectorSimilarity::Euclidean, false) => {
                        "max(0.0, f32(q_norms[q]) + f32(d_norm_u) - 2.0 * f32(ip)) <= bitcast<f32>(thresholds[q])"
                    }
                };
                let tmpl = if padded_dims > COOP_EXACT_CHUNK_DIMS {
                    COOP_I8_CHUNKED_SHADER
                } else {
                    COOP_I8_SHADER
                };
                tmpl.replace("__ROW__", &padded_dims.to_string())
                    .replace("__LANES__", &lanes.to_string())
                    .replace("__FILTER_COL__", filter_col)
            }
        }
    }
}

/// Uniform parameters for [`TILE_I8_TO_F16_SHADER`].
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TileParams {
    row_count: u32,
    row_u32: u32,
    num_blocks: u32,
    _pad: u32,
}

/// A candidate pair emitted by an `i8` shader. `query` and `doc` are relative to the batch start,
/// and `ip` is the exact `i32` inner product.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CandidateI8 {
    query: u32,
    doc: u32,
    ip: i32,
}

/// GPU shader that unpacks row-major packed `i8` vectors (`array<u32>`, 4 `i8`s per `u32`) into
/// the 16x16 tiled `f16` layout read by [`COOP_I8_SHADER`] (`array<vec4<f16>>`).
///
/// Each 4x16 workgroup (64 threads) covers one 16-row x 16-dim tile (64 `u32`s -> 64 `vec4<f16>`),
/// looping along `wid.y` with stride `nwg.y` so dispatches never exceed
/// `max_compute_workgroups_per_dimension`. Rows at or beyond `row_count` are zero-filled.
const TILE_I8_TO_F16_SHADER: &str = r#"
enable f16;

struct TileParams {
    row_count: u32,
    row_u32: u32,
    num_blocks: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> tp: TileParams;
@group(0) @binding(1) var<storage, read> src_i8: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_f16: array<vec4<f16>>;

@compute @workgroup_size(4, 16, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let k_u32 = wid.x * 4u + lid.x;
    let k_tiles = tp.row_u32 >> 2u;
    let lane_off = lid.y * 4u + lid.x;
    for (var b = wid.y; b < tp.num_blocks; b += nwg.y) {
        let r = b * 16u + lid.y;
        var v = vec4<f16>(f16(0.0));
        if r < tp.row_count {
            v = vec4<f16>(unpack4xI8(src_i8[r * tp.row_u32 + k_u32]));
        }
        dst_f16[(b * k_tiles + wid.x) * 64u + lane_off] = v;
    }
}
"#;

/// Cooperative matrix shader for exact `i8` inner products (`padded_dims <= 1024`) with on-GPU
/// candidate filtering for both `Dot` (cosine) and `Euclidean` (squared L2).
///
/// Each workgroup is one subgroup (`LANES` invocations) computing a 32 query x 64 doc tile as
/// 2 x 4 16x16 `f32` accumulator matrices over two 16-dim steps per loop iteration. Every `i8`
/// converts to `f16` losslessly, and `round()` recovers the exact `i32` inner product from the
/// `f32` accumulator. Results are spilled one 16-row strip at a time to keep workgroup storage
/// small (~4.25 KiB).
const COOP_I8_SHADER: &str = r#"
enable f16;
enable wgpu_cooperative_matrix;

struct Params {
    query_count: u32,
    doc_count: u32,
    q_offset: u32,
    d_offset: u32,
}

struct Candidate {
    query: u32,
    doc: u32,
    ip: i32,
}

struct Candidates {
    count: atomic<u32>,
    items: array<Candidate>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> query_vectors: array<f16>;
@group(0) @binding(2) var<storage, read> doc_vectors: array<f16>;
@group(0) @binding(3) var<storage, read> thresholds: array<u32>;
@group(0) @binding(4) var<storage, read_write> candidates: Candidates;
@group(0) @binding(5) var<storage, read> q_norms: array<u32>;
@group(0) @binding(6) var<storage, read> d_norms: array<u32>;

const ROW: u32 = __ROW__u;
const LANES: u32 = __LANES__u;
const TQ: u32 = 32u;
const TD: u32 = 64u;
const GROUP: u32 = 32u;
const CS: u32 = TD + 4u;

var<workgroup> scores: array<f32, 16u * CS>;

@compute @workgroup_size(LANES)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let linear = wid.y * nwg.x + wid.x;
    let per_group = GROUP * nwg.y;
    let first_q = (linear / per_group) * GROUP;
    let group_size = min(nwg.x - first_q, GROUP);
    let in_group = linear % per_group;
    let q0 = params.q_offset + (first_q + in_group % group_size) * TQ;
    let d0 = params.d_offset + (in_group / group_size) * TD;

    let qa = q0 * ROW;
    let qb = qa + 16u * ROW;
    let da = d0 * ROW;
    let db = da + 16u * ROW;
    let dc = db + 16u * ROW;
    let dd = dc + 16u * ROW;

    var c00 = coop_mat16x16<f32, C>();
    var c01 = coop_mat16x16<f32, C>();
    var c02 = coop_mat16x16<f32, C>();
    var c03 = coop_mat16x16<f32, C>();
    var c10 = coop_mat16x16<f32, C>();
    var c11 = coop_mat16x16<f32, C>();
    var c12 = coop_mat16x16<f32, C>();
    var c13 = coop_mat16x16<f32, C>();

    for (var k = 0u; k < 16u * ROW; k += 512u) {
        let a0 = coopLoadT<coop_mat16x16<f16, A>>(&query_vectors[qa + k], 16u);
        let a1 = coopLoadT<coop_mat16x16<f16, A>>(&query_vectors[qb + k], 16u);
        let b0 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[da + k], 16u);
        let b1 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[db + k], 16u);
        let b2 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[dc + k], 16u);
        let b3 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[dd + k], 16u);
        let k2 = k + 256u;
        let a2 = coopLoadT<coop_mat16x16<f16, A>>(&query_vectors[qa + k2], 16u);
        let a3 = coopLoadT<coop_mat16x16<f16, A>>(&query_vectors[qb + k2], 16u);
        let b4 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[da + k2], 16u);
        let b5 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[db + k2], 16u);
        let b6 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[dc + k2], 16u);
        let b7 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[dd + k2], 16u);
        c00 = coopMultiplyAdd(a0, b0, c00);
        c01 = coopMultiplyAdd(a0, b1, c01);
        c02 = coopMultiplyAdd(a0, b2, c02);
        c03 = coopMultiplyAdd(a0, b3, c03);
        c10 = coopMultiplyAdd(a1, b0, c10);
        c11 = coopMultiplyAdd(a1, b1, c11);
        c12 = coopMultiplyAdd(a1, b2, c12);
        c13 = coopMultiplyAdd(a1, b3, c13);
        c00 = coopMultiplyAdd(a2, b4, c00);
        c01 = coopMultiplyAdd(a2, b5, c01);
        c02 = coopMultiplyAdd(a2, b6, c02);
        c03 = coopMultiplyAdd(a2, b7, c03);
        c10 = coopMultiplyAdd(a3, b4, c10);
        c11 = coopMultiplyAdd(a3, b5, c11);
        c12 = coopMultiplyAdd(a3, b6, c12);
        c13 = coopMultiplyAdd(a3, b7, c13);
    }

    let capacity = arrayLength(&candidates.items);

    coopStoreT(c00, &scores[0u], CS);
    coopStoreT(c01, &scores[16u], CS);
    coopStoreT(c02, &scores[32u], CS);
    coopStoreT(c03, &scores[48u], CS);
    workgroupBarrier();

    for (var col = lid; col < TD; col += LANES) {
        let d = d0 + col;
        if d >= params.doc_count {
            break;
        }
        let d_norm_u = d_norms[d];
        let d_norm_f = bitcast<f32>(d_norm_u);
        for (var r = 0u; r < 16u; r++) {
            let q = q0 + r;
            if q >= params.query_count {
                break;
            }
            let ip = i32(round(scores[r * CS + col]));
            if __FILTER_COL__ {
                let idx = atomicAdd(&candidates.count, 1u);
                if idx < capacity {
                    candidates.items[idx] = Candidate(q, d, ip);
                }
            }
        }
    }
    workgroupBarrier();

    coopStoreT(c10, &scores[0u], CS);
    coopStoreT(c11, &scores[16u], CS);
    coopStoreT(c12, &scores[32u], CS);
    coopStoreT(c13, &scores[48u], CS);
    workgroupBarrier();

    for (var col = lid; col < TD; col += LANES) {
        let d = d0 + col;
        if d >= params.doc_count {
            break;
        }
        let d_norm_u = d_norms[d];
        let d_norm_f = bitcast<f32>(d_norm_u);
        for (var r = 0u; r < 16u; r++) {
            let q = q0 + 16u + r;
            if q >= params.query_count {
                break;
            }
            let ip = i32(round(scores[r * CS + col]));
            if __FILTER_COL__ {
                let idx = atomicAdd(&candidates.count, 1u);
                if idx < capacity {
                    candidates.items[idx] = Candidate(q, d, ip);
                }
            }
        }
    }
}
"#;

/// Chunked variant of [`COOP_I8_SHADER`] for `padded_dims > 1024`: flushes the `f32` cooperative
/// matrix accumulators into exact `i32` workgroup accumulators every 1024 dims so sums never
/// exceed `f32`'s `±2^24` exact integer range even for worst-case `±128` inputs.
const COOP_I8_CHUNKED_SHADER: &str = r#"
enable f16;
enable wgpu_cooperative_matrix;

struct Params {
    query_count: u32,
    doc_count: u32,
    q_offset: u32,
    d_offset: u32,
}

struct Candidate {
    query: u32,
    doc: u32,
    ip: i32,
}

struct Candidates {
    count: atomic<u32>,
    items: array<Candidate>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> query_vectors: array<f16>;
@group(0) @binding(2) var<storage, read> doc_vectors: array<f16>;
@group(0) @binding(3) var<storage, read> thresholds: array<u32>;
@group(0) @binding(4) var<storage, read_write> candidates: Candidates;
@group(0) @binding(5) var<storage, read> q_norms: array<u32>;
@group(0) @binding(6) var<storage, read> d_norms: array<u32>;

const ROW: u32 = __ROW__u;
const LANES: u32 = __LANES__u;
const TQ: u32 = 32u;
const TD: u32 = 64u;
const GROUP: u32 = 32u;
const CS: u32 = TD + 4u;
// 1024 dims * 16 rows per block = 16384 f16s per exact chunk.
const CHUNK_ELEMS: u32 = 16384u;

var<workgroup> scores: array<f32, 16u * CS>;
var<workgroup> ip_acc: array<i32, TQ * TD>;

@compute @workgroup_size(LANES)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let linear = wid.y * nwg.x + wid.x;
    let per_group = GROUP * nwg.y;
    let first_q = (linear / per_group) * GROUP;
    let group_size = min(nwg.x - first_q, GROUP);
    let in_group = linear % per_group;
    let q0 = params.q_offset + (first_q + in_group % group_size) * TQ;
    let d0 = params.d_offset + (in_group / group_size) * TD;

    let qa = q0 * ROW;
    let qb = qa + 16u * ROW;
    let da = d0 * ROW;
    let db = da + 16u * ROW;
    let dc = db + 16u * ROW;
    let dd = dc + 16u * ROW;

    for (var idx = lid; idx < TQ * TD; idx += LANES) {
        ip_acc[idx] = 0;
    }
    workgroupBarrier();

    let total_k = 16u * ROW;
    for (var ck = 0u; ck < total_k; ck += CHUNK_ELEMS) {
        let ck_end = min(ck + CHUNK_ELEMS, total_k);
        var c00 = coop_mat16x16<f32, C>();
        var c01 = coop_mat16x16<f32, C>();
        var c02 = coop_mat16x16<f32, C>();
        var c03 = coop_mat16x16<f32, C>();
        var c10 = coop_mat16x16<f32, C>();
        var c11 = coop_mat16x16<f32, C>();
        var c12 = coop_mat16x16<f32, C>();
        var c13 = coop_mat16x16<f32, C>();

        for (var k = ck; k < ck_end; k += 512u) {
            let a0 = coopLoadT<coop_mat16x16<f16, A>>(&query_vectors[qa + k], 16u);
            let a1 = coopLoadT<coop_mat16x16<f16, A>>(&query_vectors[qb + k], 16u);
            let b0 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[da + k], 16u);
            let b1 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[db + k], 16u);
            let b2 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[dc + k], 16u);
            let b3 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[dd + k], 16u);
            let k2 = k + 256u;
            let a2 = coopLoadT<coop_mat16x16<f16, A>>(&query_vectors[qa + k2], 16u);
            let a3 = coopLoadT<coop_mat16x16<f16, A>>(&query_vectors[qb + k2], 16u);
            let b4 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[da + k2], 16u);
            let b5 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[db + k2], 16u);
            let b6 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[dc + k2], 16u);
            let b7 = coopLoad<coop_mat16x16<f16, B>>(&doc_vectors[dd + k2], 16u);
            c00 = coopMultiplyAdd(a0, b0, c00);
            c01 = coopMultiplyAdd(a0, b1, c01);
            c02 = coopMultiplyAdd(a0, b2, c02);
            c03 = coopMultiplyAdd(a0, b3, c03);
            c10 = coopMultiplyAdd(a1, b0, c10);
            c11 = coopMultiplyAdd(a1, b1, c11);
            c12 = coopMultiplyAdd(a1, b2, c12);
            c13 = coopMultiplyAdd(a1, b3, c13);
            c00 = coopMultiplyAdd(a2, b4, c00);
            c01 = coopMultiplyAdd(a2, b5, c01);
            c02 = coopMultiplyAdd(a2, b6, c02);
            c03 = coopMultiplyAdd(a2, b7, c03);
            c10 = coopMultiplyAdd(a3, b4, c10);
            c11 = coopMultiplyAdd(a3, b5, c11);
            c12 = coopMultiplyAdd(a3, b6, c12);
            c13 = coopMultiplyAdd(a3, b7, c13);
        }

        coopStoreT(c00, &scores[0u], CS);
        coopStoreT(c01, &scores[16u], CS);
        coopStoreT(c02, &scores[32u], CS);
        coopStoreT(c03, &scores[48u], CS);
        workgroupBarrier();
        for (var col = lid; col < TD; col += LANES) {
            for (var r = 0u; r < 16u; r++) {
                ip_acc[r * TD + col] += i32(round(scores[r * CS + col]));
            }
        }
        workgroupBarrier();

        coopStoreT(c10, &scores[0u], CS);
        coopStoreT(c11, &scores[16u], CS);
        coopStoreT(c12, &scores[32u], CS);
        coopStoreT(c13, &scores[48u], CS);
        workgroupBarrier();
        for (var col = lid; col < TD; col += LANES) {
            for (var r = 0u; r < 16u; r++) {
                ip_acc[(16u + r) * TD + col] += i32(round(scores[r * CS + col]));
            }
        }
        workgroupBarrier();
    }

    let capacity = arrayLength(&candidates.items);
    for (var col = lid; col < TD; col += LANES) {
        let d = d0 + col;
        if d >= params.doc_count {
            break;
        }
        let d_norm_u = d_norms[d];
        let d_norm_f = bitcast<f32>(d_norm_u);
        for (var r = 0u; r < TQ; r++) {
            let q = q0 + r;
            if q >= params.query_count {
                break;
            }
            let ip = ip_acc[r * TD + col];
            if __FILTER_COL__ {
                let idx = atomicAdd(&candidates.count, 1u);
                if idx < capacity {
                    candidates.items[idx] = Candidate(q, d, ip);
                }
            }
        }
    }
}
"#;

/// Portable WGSL `dot4I8Packed` compute shader for exact `i8` inner products with on-GPU
/// candidate filtering.
///
/// Vectors are uploaded row-major as `array<vec4<u32>>` (16 `i8` dims per `vec4<u32>`, zero-padded
/// to a multiple of 64 dims). Each 16x16 workgroup computes a 64 query x 128 doc tile (4x8 = 32
/// `i32` accumulators per thread), staging 64 dims per stage into padded row-major LDS
/// (`SV4 = 5` `vec4<u32>` per row avoids LDS bank conflicts when interleaved lanes `0..15` read
/// consecutive rows). Each `dot4I8Packed` accumulates directly into a distinct register in
/// interleaved order so hardware compilers fuse into single `v_dot4_i32_iu8` instructions with no
/// extra `v_add` or back-to-back dependency stalls.
const SIMT_I8_SHADER: &str = r#"
struct Params {
    query_count: u32,
    doc_count: u32,
    q_offset: u32,
    d_offset: u32,
}

struct Candidate {
    query: u32,
    doc: u32,
    ip: i32,
}

struct Candidates {
    count: atomic<u32>,
    items: array<Candidate>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> query_vectors: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> doc_vectors: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> thresholds: array<u32>;
@group(0) @binding(4) var<storage, read_write> candidates: Candidates;
@group(0) @binding(5) var<storage, read> q_norms: array<u32>;
@group(0) @binding(6) var<storage, read> d_norms: array<u32>;

const ROW_V4: u32 = __ROW_V4__u;
const TK_V4: u32 = 4u;
const STAGES: u32 = ROW_V4 / TK_V4;
const TQ: u32 = 64u;
const TD: u32 = 128u;
const GROUP: u32 = 16u;
const SV4: u32 = 5u;

var<workgroup> q_s: array<vec4<u32>, TQ * SV4>;
var<workgroup> d_s: array<vec4<u32>, TD * SV4>;

fn emit_quad(q: u32, d0: u32, acc: vec4<i32>) {
    if q >= params.query_count {
        return;
    }
    let q_thr_u = thresholds[q];
    let q_thr_f = bitcast<f32>(q_thr_u);
    let q_norm = q_norms[q];
    let capacity = arrayLength(&candidates.items);
    for (var j = 0u; j < 4u; j++) {
        let d = d0 + j * 16u;
        if d < params.doc_count {
            let ip = acc[j];
            if __FILTER_ROW__ {
                let idx = atomicAdd(&candidates.count, 1u);
                if idx < capacity {
                    candidates.items[idx] = Candidate(q, d, ip);
                }
            }
        }
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) lid3: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let linear = wid.y * nwg.x + wid.x;
    let per_group = GROUP * nwg.y;
    let first_q = (linear / per_group) * GROUP;
    let group_size = min(nwg.x - first_q, GROUP);
    let in_group = linear % per_group;
    let qt0 = params.q_offset + (first_q + in_group % group_size) * TQ;
    let dt0 = params.d_offset + (in_group / group_size) * TD;

    let qx = lid3.x;
    let dy = lid3.y;

    let col = lid & 3u;
    let row_in_64 = lid >> 2u;
    let last_q = params.query_count - 1u;
    let last_d = params.doc_count - 1u;
    let gq = min(qt0 + row_in_64, last_q) * ROW_V4 + col;
    let gd0 = min(dt0 + row_in_64, last_d) * ROW_V4 + col;
    let gd1 = min(dt0 + row_in_64 + 64u, last_d) * ROW_V4 + col;
    let lds_q = row_in_64 * SV4 + col;
    let lds_d0 = row_in_64 * SV4 + col;
    let lds_d1 = (row_in_64 + 64u) * SV4 + col;

    var fq = query_vectors[gq];
    var fd0 = doc_vectors[gd0];
    var fd1 = doc_vectors[gd1];

    var acc00 = vec4<i32>(0); var acc01 = vec4<i32>(0);
    var acc10 = vec4<i32>(0); var acc11 = vec4<i32>(0);
    var acc20 = vec4<i32>(0); var acc21 = vec4<i32>(0);
    var acc30 = vec4<i32>(0); var acc31 = vec4<i32>(0);

    let qb0 = qx * SV4;
    let qb1 = (qx + 16u) * SV4;
    let qb2 = (qx + 32u) * SV4;
    let qb3 = (qx + 48u) * SV4;
    let db0 = dy * SV4;
    let db1 = (dy + 16u) * SV4;
    let db2 = (dy + 32u) * SV4;
    let db3 = (dy + 48u) * SV4;
    let db4 = (dy + 64u) * SV4;
    let db5 = (dy + 80u) * SV4;
    let db6 = (dy + 96u) * SV4;
    let db7 = (dy + 112u) * SV4;

    for (var s = 0u; s < STAGES; s++) {
        workgroupBarrier();
        q_s[lds_q] = fq;
        d_s[lds_d0] = fd0;
        d_s[lds_d1] = fd1;
        workgroupBarrier();

        if s + 1u < STAGES {
            let k_off = (s + 1u) * TK_V4;
            fq = query_vectors[gq + k_off];
            fd0 = doc_vectors[gd0 + k_off];
            fd1 = doc_vectors[gd1 + k_off];
        }

        for (var k = 0u; k < TK_V4; k++) {
            let a0 = q_s[qb0 + k];
            let a1 = q_s[qb1 + k];
            let a2 = q_s[qb2 + k];
            let a3 = q_s[qb3 + k];

            {
                let b0 = d_s[db0 + k];
                let b1 = d_s[db1 + k];
                let b2 = d_s[db2 + k];
                let b3 = d_s[db3 + k];
                acc00 += vec4<i32>(dot4I8Packed(a0.x, b0.x), dot4I8Packed(a0.x, b1.x), dot4I8Packed(a0.x, b2.x), dot4I8Packed(a0.x, b3.x));
                acc10 += vec4<i32>(dot4I8Packed(a1.x, b0.x), dot4I8Packed(a1.x, b1.x), dot4I8Packed(a1.x, b2.x), dot4I8Packed(a1.x, b3.x));
                acc20 += vec4<i32>(dot4I8Packed(a2.x, b0.x), dot4I8Packed(a2.x, b1.x), dot4I8Packed(a2.x, b2.x), dot4I8Packed(a2.x, b3.x));
                acc30 += vec4<i32>(dot4I8Packed(a3.x, b0.x), dot4I8Packed(a3.x, b1.x), dot4I8Packed(a3.x, b2.x), dot4I8Packed(a3.x, b3.x));

                acc00 += vec4<i32>(dot4I8Packed(a0.y, b0.y), dot4I8Packed(a0.y, b1.y), dot4I8Packed(a0.y, b2.y), dot4I8Packed(a0.y, b3.y));
                acc10 += vec4<i32>(dot4I8Packed(a1.y, b0.y), dot4I8Packed(a1.y, b1.y), dot4I8Packed(a1.y, b2.y), dot4I8Packed(a1.y, b3.y));
                acc20 += vec4<i32>(dot4I8Packed(a2.y, b0.y), dot4I8Packed(a2.y, b1.y), dot4I8Packed(a2.y, b2.y), dot4I8Packed(a2.y, b3.y));
                acc30 += vec4<i32>(dot4I8Packed(a3.y, b0.y), dot4I8Packed(a3.y, b1.y), dot4I8Packed(a3.y, b2.y), dot4I8Packed(a3.y, b3.y));

                acc00 += vec4<i32>(dot4I8Packed(a0.z, b0.z), dot4I8Packed(a0.z, b1.z), dot4I8Packed(a0.z, b2.z), dot4I8Packed(a0.z, b3.z));
                acc10 += vec4<i32>(dot4I8Packed(a1.z, b0.z), dot4I8Packed(a1.z, b1.z), dot4I8Packed(a1.z, b2.z), dot4I8Packed(a1.z, b3.z));
                acc20 += vec4<i32>(dot4I8Packed(a2.z, b0.z), dot4I8Packed(a2.z, b1.z), dot4I8Packed(a2.z, b2.z), dot4I8Packed(a2.z, b3.z));
                acc30 += vec4<i32>(dot4I8Packed(a3.z, b0.z), dot4I8Packed(a3.z, b1.z), dot4I8Packed(a3.z, b2.z), dot4I8Packed(a3.z, b3.z));

                acc00 += vec4<i32>(dot4I8Packed(a0.w, b0.w), dot4I8Packed(a0.w, b1.w), dot4I8Packed(a0.w, b2.w), dot4I8Packed(a0.w, b3.w));
                acc10 += vec4<i32>(dot4I8Packed(a1.w, b0.w), dot4I8Packed(a1.w, b1.w), dot4I8Packed(a1.w, b2.w), dot4I8Packed(a1.w, b3.w));
                acc20 += vec4<i32>(dot4I8Packed(a2.w, b0.w), dot4I8Packed(a2.w, b1.w), dot4I8Packed(a2.w, b2.w), dot4I8Packed(a2.w, b3.w));
                acc30 += vec4<i32>(dot4I8Packed(a3.w, b0.w), dot4I8Packed(a3.w, b1.w), dot4I8Packed(a3.w, b2.w), dot4I8Packed(a3.w, b3.w));
            }
            {
                let b4 = d_s[db4 + k];
                let b5 = d_s[db5 + k];
                let b6 = d_s[db6 + k];
                let b7 = d_s[db7 + k];
                acc01 += vec4<i32>(dot4I8Packed(a0.x, b4.x), dot4I8Packed(a0.x, b5.x), dot4I8Packed(a0.x, b6.x), dot4I8Packed(a0.x, b7.x));
                acc11 += vec4<i32>(dot4I8Packed(a1.x, b4.x), dot4I8Packed(a1.x, b5.x), dot4I8Packed(a1.x, b6.x), dot4I8Packed(a1.x, b7.x));
                acc21 += vec4<i32>(dot4I8Packed(a2.x, b4.x), dot4I8Packed(a2.x, b5.x), dot4I8Packed(a2.x, b6.x), dot4I8Packed(a2.x, b7.x));
                acc31 += vec4<i32>(dot4I8Packed(a3.x, b4.x), dot4I8Packed(a3.x, b5.x), dot4I8Packed(a3.x, b6.x), dot4I8Packed(a3.x, b7.x));

                acc01 += vec4<i32>(dot4I8Packed(a0.y, b4.y), dot4I8Packed(a0.y, b5.y), dot4I8Packed(a0.y, b6.y), dot4I8Packed(a0.y, b7.y));
                acc11 += vec4<i32>(dot4I8Packed(a1.y, b4.y), dot4I8Packed(a1.y, b5.y), dot4I8Packed(a1.y, b6.y), dot4I8Packed(a1.y, b7.y));
                acc21 += vec4<i32>(dot4I8Packed(a2.y, b4.y), dot4I8Packed(a2.y, b5.y), dot4I8Packed(a2.y, b6.y), dot4I8Packed(a2.y, b7.y));
                acc31 += vec4<i32>(dot4I8Packed(a3.y, b4.y), dot4I8Packed(a3.y, b5.y), dot4I8Packed(a3.y, b6.y), dot4I8Packed(a3.y, b7.y));

                acc01 += vec4<i32>(dot4I8Packed(a0.z, b4.z), dot4I8Packed(a0.z, b5.z), dot4I8Packed(a0.z, b6.z), dot4I8Packed(a0.z, b7.z));
                acc11 += vec4<i32>(dot4I8Packed(a1.z, b4.z), dot4I8Packed(a1.z, b5.z), dot4I8Packed(a1.z, b6.z), dot4I8Packed(a1.z, b7.z));
                acc21 += vec4<i32>(dot4I8Packed(a2.z, b4.z), dot4I8Packed(a2.z, b5.z), dot4I8Packed(a2.z, b6.z), dot4I8Packed(a2.z, b7.z));
                acc31 += vec4<i32>(dot4I8Packed(a3.z, b4.z), dot4I8Packed(a3.z, b5.z), dot4I8Packed(a3.z, b6.z), dot4I8Packed(a3.z, b7.z));

                acc01 += vec4<i32>(dot4I8Packed(a0.w, b4.w), dot4I8Packed(a0.w, b5.w), dot4I8Packed(a0.w, b6.w), dot4I8Packed(a0.w, b7.w));
                acc11 += vec4<i32>(dot4I8Packed(a1.w, b4.w), dot4I8Packed(a1.w, b5.w), dot4I8Packed(a1.w, b6.w), dot4I8Packed(a1.w, b7.w));
                acc21 += vec4<i32>(dot4I8Packed(a2.w, b4.w), dot4I8Packed(a2.w, b5.w), dot4I8Packed(a2.w, b6.w), dot4I8Packed(a2.w, b7.w));
                acc31 += vec4<i32>(dot4I8Packed(a3.w, b4.w), dot4I8Packed(a3.w, b5.w), dot4I8Packed(a3.w, b6.w), dot4I8Packed(a3.w, b7.w));
            }
        }
    }

    let d0 = dt0 + dy;
    let d1 = dt0 + dy + 64u;
    emit_quad(qt0 + qx, d0, acc00);       emit_quad(qt0 + qx, d1, acc01);
    emit_quad(qt0 + qx + 16u, d0, acc10); emit_quad(qt0 + qx + 16u, d1, acc11);
    emit_quad(qt0 + qx + 32u, d0, acc20); emit_quad(qt0 + qx + 32u, d1, acc21);
    emit_quad(qt0 + qx + 48u, d0, acc30); emit_quad(qt0 + qx + 48u, d1, acc31);
}
"#;

struct CoopTiler {
    pipeline: wgpu::ComputePipeline,
    q_params: wgpu::Buffer,
    d_params: wgpu::Buffer,
    q_bind_group: wgpu::BindGroup,
    d_bind_group: wgpu::BindGroup,
    max_wg_y: u32,
}

struct BatchRunner<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    pipeline: &'a wgpu::ComputePipeline,
    bind_group: &'a wgpu::BindGroup,
    tiler: Option<&'a CoopTiler>,
    query_i8_buffer: &'a wgpu::Buffer,
    doc_i8_buffer: &'a wgpu::Buffer,
    params_buffer: &'a wgpu::Buffer,
    thresholds_buffer: &'a wgpu::Buffer,
    candidates_buffer: &'a wgpu::Buffer,
    q_norms_buffer: &'a wgpu::Buffer,
    d_norms_buffer: &'a wgpu::Buffer,
    staging_buffers: &'a [wgpu::Buffer; 2],
    query_vectors: &'a DerefVectorStore<i8, Mmap>,
    doc_vectors: &'a DerefVectorStore<i8, Mmap>,
    query_norms_sq: &'a [u32],
    doc_norms_sq: &'a [u32],
    results: &'a [TopNeighbors],
    similarity: VectorSimilarity,
    euclid_u32: bool,
    kernel: Kernel,
    pb: &'a indicatif::ProgressBar,
    padded_dims: usize,
    candidate_capacity: usize,
    dispatch_q: usize,
    dispatch_d: usize,
    params_stride: usize,
    resident_queries: Option<Range<usize>>,
    upload_i8_scratch: Vec<i8>,
    params_scratch: Vec<u8>,
    thresholds_scratch: Vec<u32>,
    d_norms_scratch: Vec<u32>,
    timings: &'a BatchTimings,
}

impl BatchRunner<'_> {
    fn submit(&mut self, batch: BatchRange, slot: usize) -> InFlight {
        let current_q = batch.queries().len();
        let current_d = batch.docs().len();
        let q_tile_blocks = (current_q.next_multiple_of(COOP_TILE_Q) / 16) as u32;
        let d_tile_blocks = (current_d.next_multiple_of(COOP_TILE_D) / 16) as u32;

        let upload_start = Instant::now();
        let queries_changed = self.resident_queries.as_ref() != Some(&batch.queries());
        if queries_changed {
            write_vectors_packed_i8(
                self.queue,
                self.query_i8_buffer,
                self.query_vectors,
                batch.queries(),
                self.padded_dims,
                &mut self.upload_i8_scratch,
            );
            self.queue.write_buffer(
                self.q_norms_buffer,
                0,
                bytemuck::cast_slice(&self.query_norms_sq[batch.queries()]),
            );
            if let Some(tiler) = self.tiler {
                self.queue.write_buffer(
                    &tiler.q_params,
                    0,
                    bytemuck::bytes_of(&TileParams {
                        row_count: current_q as u32,
                        row_u32: (self.padded_dims / 4) as u32,
                        num_blocks: q_tile_blocks,
                        _pad: 0,
                    }),
                );
            }
            self.resident_queries = Some(batch.queries());
        }
        write_vectors_packed_i8(
            self.queue,
            self.doc_i8_buffer,
            self.doc_vectors,
            batch.docs(),
            self.padded_dims,
            &mut self.upload_i8_scratch,
        );
        if let Some(tiler) = self.tiler {
            self.queue.write_buffer(
                &tiler.d_params,
                0,
                bytemuck::bytes_of(&TileParams {
                    row_count: current_d as u32,
                    row_u32: (self.padded_dims / 4) as u32,
                    num_blocks: d_tile_blocks,
                    _pad: 0,
                }),
            );
        }

        match self.similarity {
            VectorSimilarity::Dot => {
                self.d_norms_scratch.clear();
                self.d_norms_scratch.extend(
                    self.doc_norms_sq[batch.docs()]
                        .iter()
                        .map(|&n| ((n as f64).sqrt() as f32).to_bits()),
                );
                self.queue.write_buffer(
                    self.d_norms_buffer,
                    0,
                    bytemuck::cast_slice(&self.d_norms_scratch),
                );
                self.thresholds_scratch.clear();
                self.thresholds_scratch.extend(
                    self.results[batch.queries()]
                        .iter()
                        .zip(&self.query_norms_sq[batch.queries()])
                        .map(|(r, &qn)| {
                            let thr = r.max_competitive_distance();
                            let scaled = if thr >= 1.0 {
                                -1e30_f32
                            } else if qn == 0 {
                                1e30_f32
                            } else {
                                // Subtract a small margin from the required cosine so f32 rounding
                                // on the GPU never drops a pair competitive in exact f64.
                                let min_cos = (1.0 - 2.0 * thr) - 1e-5;
                                (min_cos * (qn as f64).sqrt()) as f32
                            };
                            scaled.to_bits()
                        }),
                );
            }
            VectorSimilarity::Euclidean => {
                self.queue.write_buffer(
                    self.d_norms_buffer,
                    0,
                    bytemuck::cast_slice(&self.doc_norms_sq[batch.docs()]),
                );
                self.thresholds_scratch.clear();
                if self.euclid_u32 {
                    self.thresholds_scratch.extend(
                        self.results[batch.queries()]
                            .iter()
                            .map(|r| r.max_competitive_distance().min(u32::MAX as f64) as u32),
                    );
                } else {
                    self.thresholds_scratch
                        .extend(self.results[batch.queries()].iter().map(|r| {
                            let thr = r.max_competitive_distance();
                            let f = if thr == f64::MAX {
                                f32::INFINITY
                            } else {
                                (thr * (1.0 + 1e-4) + 1024.0) as f32
                            };
                            f.to_bits()
                        }));
                }
            }
        }
        self.queue.write_buffer(
            self.thresholds_buffer,
            0,
            bytemuck::cast_slice(&self.thresholds_scratch),
        );
        self.timings
            .upload_us
            .fetch_add(upload_start.elapsed().as_micros() as u64, Ordering::Relaxed);

        let submit_start = Instant::now();

        let sub_q = current_q.div_ceil(self.dispatch_q);
        let sub_d = current_d.div_ceil(self.dispatch_d);
        let n_subs = sub_q * sub_d;
        self.params_scratch.clear();
        self.params_scratch.resize(n_subs * self.params_stride, 0);
        for i in 0..sub_q {
            for j in 0..sub_d {
                let block = &mut self.params_scratch[(i * sub_d + j) * self.params_stride..]
                    [..std::mem::size_of::<GpuParams>()];
                block.copy_from_slice(bytemuck::bytes_of(&GpuParams {
                    query_count: current_q as u32,
                    doc_count: current_d as u32,
                    q_offset: (i * self.dispatch_q) as u32,
                    d_offset: (j * self.dispatch_d) as u32,
                }));
            }
        }
        self.queue
            .write_buffer(self.params_buffer, 0, &self.params_scratch);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("compute_encoder"),
            });
        encoder.clear_buffer(
            self.candidates_buffer,
            0,
            Some(CANDIDATE_HEADER_BYTES as u64),
        );

        if let Some(tiler) = self.tiler {
            let k_tiles = (self.padded_dims / 16) as u32;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tile_i8_to_f16_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&tiler.pipeline);
            if queries_changed {
                pass.set_bind_group(0, &tiler.q_bind_group, &[]);
                pass.dispatch_workgroups(k_tiles, q_tile_blocks.min(tiler.max_wg_y), 1);
            }
            pass.set_bind_group(0, &tiler.d_bind_group, &[]);
            pass.dispatch_workgroups(k_tiles, d_tile_blocks.min(tiler.max_wg_y), 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("distance_pass_i8"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.pipeline);
            let (tile_q, tile_d) = self.kernel.workgroup_tile();
            for i in 0..sub_q {
                for j in 0..sub_d {
                    let sq_start = i * self.dispatch_q;
                    let sd_start = j * self.dispatch_d;
                    let sq_end = (sq_start + self.dispatch_q).min(current_q);
                    let sd_end = (sd_start + self.dispatch_d).min(current_d);
                    pass.set_bind_group(
                        0,
                        self.bind_group,
                        &[((i * sub_d + j) * self.params_stride) as u32],
                    );
                    pass.dispatch_workgroups(
                        (sq_end - sq_start).div_ceil(tile_q) as u32,
                        (sd_end - sd_start).div_ceil(tile_d) as u32,
                        1,
                    );
                }
            }
        }

        encoder.copy_buffer_to_buffer(
            self.candidates_buffer,
            0,
            &self.staging_buffers[slot],
            0,
            self.candidates_buffer.size(),
        );
        let copy_submission = self.queue.submit([encoder.finish()]);

        self.timings
            .submit_us
            .fetch_add(submit_start.elapsed().as_micros() as u64, Ordering::Relaxed);
        self.timings
            .sub_dispatches
            .fetch_add(n_subs as u64, Ordering::Relaxed);

        InFlight {
            slot,
            copy_submission,
            batch,
        }
    }

    fn consume(&self, inflight: &InFlight) -> io::Result<bool> {
        let staging = &self.staging_buffers[inflight.slot];
        let (tx, rx) = mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                tx.send(result).unwrap();
            });
        let wait_start = Instant::now();
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(inflight.copy_submission.clone()),
                timeout: None,
            })
            .map_err(|e| io::Error::other(e.to_string()))?;
        rx.recv()
            .unwrap()
            .map_err(|e| io::Error::other(e.to_string()))?;
        self.timings
            .wait_us
            .fetch_add(wait_start.elapsed().as_micros() as u64, Ordering::Relaxed);
        self.timings.batches.fetch_add(1, Ordering::Relaxed);

        let accumulate_start = Instant::now();
        let fits = {
            let mapped = staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| io::Error::other(e.to_string()))?;
            let count =
                u32::from_le_bytes(mapped[..CANDIDATE_HEADER_BYTES].try_into().unwrap()) as usize;
            self.timings
                .candidates
                .fetch_add(count as u64, Ordering::Relaxed);
            let fits = count <= self.candidate_capacity;
            if fits {
                let candidates: &[CandidateI8] = bytemuck::cast_slice(
                    &mapped[CANDIDATE_HEADER_BYTES
                        ..CANDIDATE_HEADER_BYTES + count * std::mem::size_of::<CandidateI8>()],
                );
                let batch = inflight.batch;
                let similarity = self.similarity;
                candidates.par_iter().with_min_len(4096).for_each(|c| {
                    let q = batch.q_start + c.query as usize;
                    let d = batch.d_start + c.doc as usize;
                    let dist = int8::compute_distance(
                        similarity,
                        c.ip,
                        (self.query_norms_sq[q], self.doc_norms_sq[d]),
                    );
                    self.results[q].add(Neighbor::new(d as i64, dist));
                });
            }
            fits
        };
        staging.unmap();
        self.timings.accumulate_us.fetch_add(
            accumulate_start.elapsed().as_micros() as u64,
            Ordering::Relaxed,
        );

        if fits {
            self.pb.inc(inflight.batch.pairs());
        } else {
            self.timings.overflows.fetch_add(1, Ordering::Relaxed);
        }
        Ok(fits)
    }

    fn finish(&mut self, inflight: InFlight) -> io::Result<()> {
        if self.consume(&inflight)? {
            return Ok(());
        }
        self.recompute_halves(inflight.batch, inflight.slot)
    }

    fn recompute_halves(&mut self, batch: BatchRange, slot: usize) -> io::Result<()> {
        let (a, b) = batch
            .split()
            .ok_or_else(|| io::Error::other("candidate buffer overflowed on a single-doc range"))?;
        for half in [a, b] {
            let inflight = self.submit(half, slot);
            if !self.consume(&inflight)? {
                self.recompute_halves(half, slot)?;
            }
        }
        Ok(())
    }
}

pub fn run(adapter: wgpu::Adapter, args: &ComputeNeighborsArgs) -> io::Result<()> {
    let kernel = Kernel::select(&adapter);
    run_with_kernel(adapter, args, kernel)
}

pub(in crate::compute_neighbors) fn run_with_kernel(
    adapter: wgpu::Adapter,
    args: &ComputeNeighborsArgs,
    kernel: Kernel,
) -> io::Result<()> {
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

    let info = adapter.get_info();
    let padded_dims = dims
        .next_multiple_of(kernel.dim_multiple())
        .max(kernel.dim_multiple());
    let euclid_u32 = dims <= EUCLID_U32_MAX_DIMS;
    let k = crate::compute_neighbors::top_k(args);
    tracing::info!(
        "using GPU: {} ({:?}), i8 kernel {:?}",
        info.name,
        info.backend,
        kernel,
    );

    let coder = int8::VectorCoder::default();
    let query_norms_sq: Vec<u32> = (0..query_limit)
        .into_par_iter()
        .map(|q| coder.norm_sq(&query_vectors[q]))
        .collect();
    let doc_norms_sq: Vec<u32> = (0..doc_limit)
        .into_par_iter()
        .map(|d| coder.norm_sq(&doc_vectors[d]))
        .collect();

    let adapter_limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("compute_neighbors_i8"),
        required_features: kernel.required_features(),
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size: adapter_limits.max_buffer_size,
            max_compute_workgroup_storage_size: adapter_limits.max_compute_workgroup_storage_size,
            ..wgpu::Limits::default()
        },
        memory_hints: wgpu::MemoryHints::Performance,
        experimental_features: if kernel.required_features().intersects(COOP_FEATURES) {
            // SAFETY: cooperative matrices are an experimental wgpu feature. The coop kernel
            // only uses them as documented: subgroup-uniform loads, multiply-adds and stores of
            // 16x16 matrices in configurations the adapter reports as supported.
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        } else {
            wgpu::ExperimentalFeatures::disabled()
        },
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| io::Error::other(e.to_string()))?;

    let device_limits = device.limits();
    let max_buf_bytes = (device_limits.max_buffer_size as usize)
        .min(device_limits.max_storage_buffer_binding_size as usize);
    let max_elem_bytes = if kernel.uses_coop() { 2 } else { 1 };
    let max_row_bytes = padded_dims * max_elem_bytes;
    let max_vecs = (max_buf_bytes / max_row_bytes / ROW_ALLOC_MULTIPLE * ROW_ALLOC_MULTIPLE)
        .max(ROW_ALLOC_MULTIPLE);
    let q_batch = query_limit.min(max_vecs).max(1);
    let d_batch = (TARGET_BATCH_PAIRS / q_batch)
        .clamp(1, max_vecs)
        .min(doc_limit)
        .max(1);

    let candidate_capacity = (4 * q_batch * k)
        .max(MIN_CANDIDATE_CAPACITY)
        .min(
            (MAX_CANDIDATE_BYTES.min(max_buf_bytes) - CANDIDATE_HEADER_BYTES)
                / std::mem::size_of::<CandidateI8>(),
        )
        .max(q_batch);
    tracing::info!(
        "batch sizes: q_batch={} d_batch={} candidate_capacity={} (max_buf: {} MiB)",
        q_batch,
        d_batch,
        candidate_capacity,
        max_buf_bytes / (1024 * 1024),
    );

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("distance_shader_i8"),
        source: wgpu::ShaderSource::Wgsl(
            kernel
                .shader_source(padded_dims, args.similarity, euclid_u32)
                .into(),
        ),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("distance_bgl_i8"),
        entries: &[
            bgl_entry(0, wgpu::BufferBindingType::Uniform, true),
            bgl_entry(
                1,
                wgpu::BufferBindingType::Storage { read_only: true },
                false,
            ),
            bgl_entry(
                2,
                wgpu::BufferBindingType::Storage { read_only: true },
                false,
            ),
            bgl_entry(
                3,
                wgpu::BufferBindingType::Storage { read_only: true },
                false,
            ),
            bgl_entry(
                4,
                wgpu::BufferBindingType::Storage { read_only: false },
                false,
            ),
            bgl_entry(
                5,
                wgpu::BufferBindingType::Storage { read_only: true },
                false,
            ),
            bgl_entry(
                6,
                wgpu::BufferBindingType::Storage { read_only: true },
                false,
            ),
        ],
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("distance_pipeline_i8"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("distance_pl_i8"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            }),
        ),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let query_i8_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("query_i8_buffer"),
        size: (q_batch.next_multiple_of(ROW_ALLOC_MULTIPLE) * padded_dims) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let doc_i8_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("doc_i8_buffer"),
        size: (d_batch.next_multiple_of(ROW_ALLOC_MULTIPLE) * padded_dims) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let (query_f16_buf, doc_f16_buf, tiler) = if kernel.uses_coop() {
        let f16_row_bytes = padded_dims * 2;
        let q_f16 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("query_f16_tiled_buffer"),
            size: (q_batch.next_multiple_of(ROW_ALLOC_MULTIPLE) * f16_row_bytes) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let d_f16 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("doc_f16_tiled_buffer"),
            size: (d_batch.next_multiple_of(ROW_ALLOC_MULTIPLE) * f16_row_bytes) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let tile_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tile_i8_to_f16_shader"),
            source: wgpu::ShaderSource::Wgsl(TILE_I8_TO_F16_SHADER.into()),
        });
        let tile_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile_bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform, false),
                bgl_entry(
                    1,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                ),
                bgl_entry(
                    2,
                    wgpu::BufferBindingType::Storage { read_only: false },
                    false,
                ),
            ],
        });
        let tile_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tile_pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("tile_pl"),
                    bind_group_layouts: &[Some(&tile_bgl)],
                    immediate_size: 0,
                }),
            ),
            module: &tile_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let q_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_q_params"),
            size: std::mem::size_of::<TileParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let d_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_d_params"),
            size: std::mem::size_of::<TileParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let q_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile_q_bg"),
            layout: &tile_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: query_i8_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: q_f16.as_entire_binding(),
                },
            ],
        });
        let d_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile_d_bg"),
            layout: &tile_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: d_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: doc_i8_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: d_f16.as_entire_binding(),
                },
            ],
        });
        (
            Some(q_f16),
            Some(d_f16),
            Some(CoopTiler {
                pipeline: tile_pipeline,
                q_params,
                d_params,
                q_bind_group,
                d_bind_group,
                max_wg_y: device_limits.max_compute_workgroups_per_dimension,
            }),
        )
    } else {
        (None, None, None)
    };

    let thresholds_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("thresholds_buffer"),
        size: (q_batch * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let q_norms_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("q_norms_buffer"),
        size: (q_batch * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let d_norms_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("d_norms_buffer"),
        size: (d_batch * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let dispatch_pairs = (MAX_DISPATCH_OPS / padded_dims).max(1);
    let dispatch_side = ((dispatch_pairs as f64).sqrt() as usize / ROW_ALLOC_MULTIPLE
        * ROW_ALLOC_MULTIPLE)
        .max(ROW_ALLOC_MULTIPLE);
    let dispatch_q = dispatch_side.min(q_batch);
    let dispatch_d = dispatch_side.min(d_batch);
    let params_align = device_limits.min_uniform_buffer_offset_alignment as usize;
    let params_stride = std::mem::size_of::<GpuParams>().div_ceil(params_align) * params_align;
    let max_subs = q_batch.div_ceil(dispatch_q) * d_batch.div_ceil(dispatch_d);
    let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("params_buffer"),
        size: (max_subs * params_stride) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let candidates_size =
        (CANDIDATE_HEADER_BYTES + candidate_capacity * std::mem::size_of::<CandidateI8>()) as u64;
    let candidates_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("candidates_buffer"),
        size: candidates_size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let staging_buffers: [wgpu::Buffer; 2] = std::array::from_fn(|slot| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("staging_buffer_{slot}")),
            size: candidates_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    let q_compute_buf = query_f16_buf.as_ref().unwrap_or(&query_i8_buffer);
    let d_compute_buf = doc_f16_buf.as_ref().unwrap_or(&doc_i8_buffer);

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("distance_bg_i8"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &params_buffer,
                    offset: 0,
                    size: Some(
                        std::num::NonZero::new(std::mem::size_of::<GpuParams>() as u64).unwrap(),
                    ),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: q_compute_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: d_compute_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: thresholds_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: candidates_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: q_norms_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: d_norms_buffer.as_entire_binding(),
            },
        ],
    });

    let results: Vec<TopNeighbors> = (0..query_limit).map(|_| TopNeighbors::new(k)).collect();

    let pb = progress_bar(query_limit * doc_limit, "computing distances");
    pb.enable_steady_tick(Duration::from_millis(1000));

    let timings = BatchTimings::default();
    let mut runner = BatchRunner {
        device: &device,
        queue: &queue,
        pipeline: &pipeline,
        bind_group: &bind_group,
        tiler: tiler.as_ref(),
        query_i8_buffer: &query_i8_buffer,
        doc_i8_buffer: &doc_i8_buffer,
        params_buffer: &params_buffer,
        thresholds_buffer: &thresholds_buffer,
        candidates_buffer: &candidates_buffer,
        q_norms_buffer: &q_norms_buffer,
        d_norms_buffer: &d_norms_buffer,
        staging_buffers: &staging_buffers,
        query_vectors: &query_vectors,
        doc_vectors: &doc_vectors,
        query_norms_sq: &query_norms_sq,
        doc_norms_sq: &doc_norms_sq,
        results: &results,
        similarity: args.similarity,
        euclid_u32,
        kernel,
        pb: &pb,
        padded_dims,
        candidate_capacity,
        dispatch_q,
        dispatch_d,
        params_stride,
        resident_queries: None,
        upload_i8_scratch: Vec::new(),
        params_scratch: Vec::new(),
        thresholds_scratch: Vec::with_capacity(q_batch),
        d_norms_scratch: Vec::with_capacity(d_batch),
        timings: &timings,
    };

    // Geometric warmup ramp per query batch: after `seen` docs have been incorporated into
    // `results`, a batch of size `step` emits roughly `q_len * step * (k / seen)` candidates.
    // Stepping by `2 * seen` (starting from `candidate_capacity / q_len`) tightens thresholds
    // smoothly with zero wasted overflow batches before switching to full pipelined `d_batch`es.
    for q_start in (0..query_limit).step_by(q_batch) {
        let q_end = (q_start + q_batch).min(query_limit);
        let q_len = q_end - q_start;
        let mut d_cursor = 0;
        let mut step = (candidate_capacity / q_len).clamp(1, d_batch);
        while d_cursor < doc_limit && step < d_batch {
            let d_end = (d_cursor + step).min(doc_limit);
            let warmup = BatchRange {
                q_start,
                q_end,
                d_start: d_cursor,
                d_end,
            };
            let inflight = runner.submit(warmup, 0);
            runner.finish(inflight)?;
            d_cursor = d_end;
            step = (d_cursor * 2).min(d_batch);
        }

        let mut batches = (d_cursor..doc_limit).step_by(d_batch).map(|d_start| {
            let d_end = (d_start + d_batch).min(doc_limit);
            BatchRange {
                q_start,
                q_end,
                d_start,
                d_end,
            }
        });
        if let Some(first) = batches.next() {
            let mut inflight = runner.submit(first, 0);
            for batch in batches {
                let next = runner.submit(batch, 1 - inflight.slot);
                runner.finish(inflight)?;
                inflight = next;
            }
            runner.finish(inflight)?;
        }
    }

    pb.finish();
    timings.report("batch phase timings");

    drop(runner);
    write_neighbors(args, results)
}

fn write_vectors_packed_i8(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    store: &DerefVectorStore<i8, Mmap>,
    rows: Range<usize>,
    padded_dims: usize,
    scratch: &mut Vec<i8>,
) {
    let dims = store.elem_stride();
    if dims == padded_dims {
        let payload = store.flat_slice(rows.start * dims, rows.end * dims);
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(payload));
    } else {
        scratch.resize(rows.len() * padded_dims, 0);
        scratch
            .par_chunks_exact_mut(padded_dims)
            .enumerate()
            .for_each(|(i, dst)| {
                let src = &store[rows.start + i];
                dst[..dims].copy_from_slice(src);
                dst[dims..].fill(0);
            });
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(scratch));
    }
}
