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
use vectors::{F16VectorDistance, VectorSimilarity, f16, float16};

use crate::{neighbor_util::TopNeighbors, ui::progress_bar};

use super::{
    BatchRange, BatchTimings, CANDIDATE_HEADER_BYTES, COOP_FEATURES, GpuParams, InFlight,
    MAX_CANDIDATE_BYTES, MAX_DISPATCH_OPS, MIN_CANDIDATE_CAPACITY, TARGET_BATCH_PAIRS, bgl_entry,
    has_f16_coop_matrix,
};
use crate::compute_neighbors::{ComputeNeighborsArgs, write_neighbors};

/// Relative tolerance applied on-GPU to `||q||² + ||d||² - 2(q·d)` when filtering Euclidean
/// candidates under [`Kernel::CoopMatrix`]. This absorbs `f32` cancellation error so no true
/// neighbor is ever dropped; exact `l2_f16_f16` distances are recomputed on the CPU for
/// surviving candidates.
const EUCLID_NORM_MARGIN: f64 = 1e-4;

/// The distance kernel to run, chosen from the adapter's capabilities by [`Kernel::select`].
///
/// Both kernels share the candidate-filtering protocol described on [`SIMT_SHADER`]: only pairs
/// whose distance is no greater than the query's current threshold are appended to the candidate
/// buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::compute_neighbors) enum Kernel {
    /// f32 FMA kernel ([`SIMT_SHADER`]) that runs on any adapter. Vectors are uploaded row-major.
    Simt,
    /// Cooperative matrix kernel ([`COOP_SHADER`]) that runs on matrix units (e.g. AMD WMMA,
    /// NVIDIA tensor cores): `f16 x f16` products accumulated in `f32`. Supports both `Dot` and
    /// `Euclidean` (using precomputed squared L2 norms for GPU filtering and exact CPU `l2_f16_f16`
    /// reranking of surviving candidates). Raw row-major `f16` vectors are uploaded once and
    /// converted on-GPU to the 16x16 tiled layout by [`TILE_F16_SHADER`].
    ///
    /// `lanes` is the workgroup size (one subgroup; prefers Wave32 on RDNA 3/3.5).
    CoopMatrix { lanes: u32 },
}

impl Kernel {
    /// Use the cooperative matrix kernel if the adapter supports 16x16x16 `f16 x f16 -> f32`
    /// cooperative matrices; otherwise the SIMT kernel.
    fn select(adapter: &wgpu::Adapter) -> Self {
        if has_f16_coop_matrix(adapter) {
            let info = adapter.get_info();
            let lanes = info.subgroup_min_size.max(32).min(info.subgroup_max_size);
            Self::CoopMatrix { lanes }
        } else {
            Self::Simt
        }
    }

    /// Queries and docs covered by one workgroup.
    fn workgroup_tile(self) -> (usize, usize) {
        match self {
            Self::Simt => (64, 64),
            Self::CoopMatrix { .. } => (COOP_TILE_Q, COOP_TILE_D),
        }
    }

    /// Rows are zero-padded to a multiple of this many dims (zero padding changes neither dot
    /// product nor L2 distance).
    fn dim_multiple(self) -> usize {
        match self {
            Self::Simt => DIM_TILE,
            // The shader consumes two 16-dim matrices per loop iteration.
            Self::CoopMatrix { .. } => 2 * DIM_TILE,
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

    /// Instantiate this kernel's shader for this run's row width and similarity function.
    fn shader_source(
        self,
        padded_dims: usize,
        similarity: VectorSimilarity,
        euclid_margin: f64,
    ) -> String {
        match self {
            Self::Simt => {
                let (accum, distance) = match similarity {
                    VectorSimilarity::Euclidean => (EUCLID_ACCUM, EUCLID_DISTANCE),
                    VectorSimilarity::Dot => (DOT_ACCUM, DOT_DISTANCE),
                };
                SIMT_SHADER
                    .replace("__ROW_U32__", &(padded_dims / 2).to_string())
                    .replace("__DIM_TILE__", &DIM_TILE.to_string())
                    .replace("__ACCUM__", accum)
                    .replace("__DISTANCE__", distance)
            }
            Self::CoopMatrix { lanes } => {
                let margin_lit = format!("{:.8e}", euclid_margin as f32);
                let (norm_bindings, d_norm_load, dist_stmt, filter_cond) = match similarity {
                    VectorSimilarity::Dot => (
                        "",
                        "",
                        "let dist = (1.0 - scores[r * CS + col]) * 0.5;",
                        "dist <= thresholds[q]",
                    ),
                    VectorSimilarity::Euclidean => (
                        "@group(0) @binding(5) var<storage, read> q_norms: array<f32>;\n@group(0) @binding(6) var<storage, read> d_norms: array<f32>;",
                        "let d_norm = d_norms[d];",
                        "let sum_norms = q_norms[q] + d_norm;\n            let dist = max(0.0, sum_norms - 2.0 * scores[r * CS + col]);",
                        "dist <= thresholds[q] + __EUCLID_MARGIN__ * sum_norms",
                    ),
                };
                COOP_SHADER
                    .replace("__ROW__", &padded_dims.to_string())
                    .replace("__LANES__", &lanes.to_string())
                    .replace("__NORM_BINDINGS__", norm_bindings)
                    .replace("__D_NORM_LOAD__", d_norm_load)
                    .replace("__DIST_STMT__", dist_stmt)
                    .replace("__FILTER_COND__", filter_cond)
                    .replace("__EUCLID_MARGIN__", &margin_lit)
            }
        }
    }
}

/// Queries and docs covered by one [`Kernel::CoopMatrix`] workgroup.
const COOP_TILE_Q: usize = 32;
const COOP_TILE_D: usize = 64;

/// Uniform parameters for [`TILE_F16_SHADER`].
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TileParams {
    row_count: u32,
    row_v4: u32,
    num_blocks: u32,
    _pad: u32,
}

/// GPU shader that repacks row-major `f16` vectors (`array<vec4<f16>>`) into the 16x16 tiled
/// layout read by [`COOP_SHADER`].
///
/// Each 4x16 workgroup (64 threads) covers one 16-row x 16-dim tile (64 `vec4<f16>` = 512 bytes),
/// looping along `wid.y` with stride `nwg.y` so dispatches never exceed
/// `max_compute_workgroups_per_dimension`. Rows at or beyond `row_count` are zero-filled.
const TILE_F16_SHADER: &str = r#"
enable f16;

struct TileParams {
    row_count: u32,
    row_v4: u32,
    num_blocks: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> tp: TileParams;
@group(0) @binding(1) var<storage, read> src_f16: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> dst_f16: array<vec4<f16>>;

@compute @workgroup_size(4, 16, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let k_v4 = wid.x * 4u + lid.x;
    let k_tiles = tp.row_v4 >> 2u;
    let lane_off = lid.y * 4u + lid.x;
    for (var b = wid.y; b < tp.num_blocks; b += nwg.y) {
        let r = b * 16u + lid.y;
        var v = vec4<f16>(f16(0.0));
        if r < tp.row_count {
            v = src_f16[r * tp.row_v4 + k_v4];
        }
        dst_f16[(b * k_tiles + wid.x) * 64u + lane_off] = v;
    }
}
"#;

/// WGSL cooperative matrix shader for `f16` dot-product and Euclidean distances with on-GPU
/// candidate filtering.
///
/// Each workgroup is one subgroup (`LANES` invocations) computing a 32 query x 64 doc tile as
/// 2 x 4 16x16 `f32` accumulator matrices over two 16-dim steps per loop iteration. Results are
/// spilled one 16-row strip at a time (`16 * CS` `f32`s ~ 4.25 KiB) to keep workgroup storage
/// small and occupancy high.
const COOP_SHADER: &str = r#"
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
    distance: f32,
}

struct Candidates {
    count: atomic<u32>,
    items: array<Candidate>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> query_vectors: array<f16>;
@group(0) @binding(2) var<storage, read> doc_vectors: array<f16>;
@group(0) @binding(3) var<storage, read> thresholds: array<f32>;
@group(0) @binding(4) var<storage, read_write> candidates: Candidates;
__NORM_BINDINGS__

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
        __D_NORM_LOAD__
        for (var r = 0u; r < 16u; r++) {
            let q = q0 + r;
            if q >= params.query_count {
                break;
            }
            __DIST_STMT__
            if __FILTER_COND__ {
                let idx = atomicAdd(&candidates.count, 1u);
                if idx < capacity {
                    candidates.items[idx] = Candidate(q, d, dist);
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
        __D_NORM_LOAD__
        for (var r = 0u; r < 16u; r++) {
            let q = q0 + 16u + r;
            if q >= params.query_count {
                break;
            }
            __DIST_STMT__
            if __FILTER_COND__ {
                let idx = atomicAdd(&candidates.count, 1u);
                if idx < capacity {
                    candidates.items[idx] = Candidate(q, d, dist);
                }
            }
        }
    }
}
"#;

/// WGSL compute shader for exact pairwise distance computation with on-GPU candidate filtering.
const SIMT_SHADER: &str = r#"
struct Params {
    query_count: u32,
    doc_count: u32,
    q_offset: u32,
    d_offset: u32,
}

struct Candidate {
    query: u32,
    doc: u32,
    distance: f32,
}

struct Candidates {
    count: atomic<u32>,
    items: array<Candidate>,
}

@group(0) @binding(0) var<uniform> params: Params;
// Each u32 holds two f16s (little-endian: low half is the even element).
@group(0) @binding(1) var<storage, read> query_vectors: array<u32>;
@group(0) @binding(2) var<storage, read> doc_vectors: array<u32>;
@group(0) @binding(3) var<storage, read> thresholds: array<f32>;
@group(0) @binding(4) var<storage, read_write> candidates: Candidates;

const ROW_U32: u32 = __ROW_U32__u;
const TK: u32 = __DIM_TILE__u;
const TK_U32: u32 = TK / 2u;
const STAGES: u32 = ROW_U32 / TK_U32;
const TQ: u32 = 64u;
const TD: u32 = 64u;
const S4: u32 = 17u;

var<workgroup> q_s: array<vec4<f32>, TK * S4>;
var<workgroup> d_s: array<vec4<f32>, TK * S4>;

fn fetch_stage(stage: u32, staging_query: bool, row0: u32, last: u32, col: u32) -> vec4<u32> {
    let off = stage * TK_U32 + col;
    let r0 = min(row0, last) * ROW_U32 + off;
    let r1 = min(row0 + 1u, last) * ROW_U32 + off;
    let r2 = min(row0 + 2u, last) * ROW_U32 + off;
    let r3 = min(row0 + 3u, last) * ROW_U32 + off;
    if staging_query {
        return vec4<u32>(query_vectors[r0], query_vectors[r1], query_vectors[r2], query_vectors[r3]);
    }
    return vec4<u32>(doc_vectors[r0], doc_vectors[r1], doc_vectors[r2], doc_vectors[r3]);
}

fn store_stage(v: vec4<u32>, staging_query: bool, col: u32, rg: u32) {
    let a = unpack2x16float(v.x);
    let b = unpack2x16float(v.y);
    let c = unpack2x16float(v.z);
    let d = unpack2x16float(v.w);
    let i0 = 2u * col * S4 + rg;
    let i1 = i0 + S4;
    if staging_query {
        q_s[i0] = vec4<f32>(a.x, b.x, c.x, d.x);
        q_s[i1] = vec4<f32>(a.y, b.y, c.y, d.y);
    } else {
        d_s[i0] = vec4<f32>(a.x, b.x, c.x, d.x);
        d_s[i1] = vec4<f32>(a.y, b.y, c.y, d.y);
    }
}

fn to_distance(acc: vec4<f32>) -> vec4<f32> {
    return __DISTANCE__;
}

fn emit_row(q: u32, d0: u32, acc: vec4<f32>) {
    if q >= params.query_count {
        return;
    }
    let threshold = thresholds[q];
    let dist = to_distance(acc);
    let capacity = arrayLength(&candidates.items);
    for (var j = 0u; j < 4u; j++) {
        let d = d0 + j;
        if d < params.doc_count && dist[j] <= threshold {
            let idx = atomicAdd(&candidates.count, 1u);
            if idx < capacity {
                candidates.items[idx] = Candidate(q, d, dist[j]);
            }
        }
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) lid3: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let qx = lid3.x;
    let dy = lid3.y;
    let qt0 = params.q_offset + wid.x * TQ;
    let dt0 = params.d_offset + wid.y * TD;

    let staging_query = lid < 128u;
    let t = lid & 127u;
    let col = t & 7u;
    let rg = t >> 3u;
    let row0 = select(dt0, qt0, staging_query) + rg * 4u;
    let last = select(params.doc_count, params.query_count, staging_query) - 1u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    var next = fetch_stage(0u, staging_query, row0, last, col);
    for (var s = 0u; s < STAGES; s++) {
        workgroupBarrier();
        store_stage(next, staging_query, col, rg);
        workgroupBarrier();
        if s + 1u < STAGES {
            next = fetch_stage(s + 1u, staging_query, row0, last, col);
        }
        for (var k = 0u; k < TK; k++) {
            let a = q_s[k * S4 + qx];
            let b = d_s[k * S4 + dy];
__ACCUM__
        }
    }

    let q0 = qt0 + qx * 4u;
    let d0 = dt0 + dy * 4u;
    emit_row(q0, d0, acc0);
    emit_row(q0 + 1u, d0, acc1);
    emit_row(q0 + 2u, d0, acc2);
    emit_row(q0 + 3u, d0, acc3);
}
"#;

const DOT_ACCUM: &str = r#"            acc0 = fma(vec4<f32>(a.x), b, acc0);
            acc1 = fma(vec4<f32>(a.y), b, acc1);
            acc2 = fma(vec4<f32>(a.z), b, acc2);
            acc3 = fma(vec4<f32>(a.w), b, acc3);"#;
const DOT_DISTANCE: &str = "(vec4<f32>(1.0) - acc) * 0.5";

const EUCLID_ACCUM: &str = r#"            let e0 = vec4<f32>(a.x) - b;
            let e1 = vec4<f32>(a.y) - b;
            let e2 = vec4<f32>(a.z) - b;
            let e3 = vec4<f32>(a.w) - b;
            acc0 = fma(e0, e0, acc0);
            acc1 = fma(e1, e1, acc1);
            acc2 = fma(e2, e2, acc2);
            acc3 = fma(e3, e3, acc3);"#;
const EUCLID_DISTANCE: &str = "acc";

/// Dims staged per stage in the SIMT shader, and the cooperative matrix K dimension.
const DIM_TILE: usize = 16;

/// Vector buffers are allocated in multiples of this many rows.
const ROW_ALLOC_MULTIPLE: usize = 64;

/// A candidate pair emitted by the f16 shader. `query` and `doc` are relative to the batch start.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Candidate {
    query: u32,
    doc: u32,
    distance: f32,
}

/// A candidate pair retained across doc batches for deferred exact `l2_f16_f16` reranking under
/// [`Kernel::CoopMatrix`] + `Euclidean`.
#[derive(Copy, Clone)]
struct EuclidSurvivor {
    q_local: u32,
    doc: u32,
    gpu_dist: f32,
}

struct CoopTiler {
    pipeline: wgpu::ComputePipeline,
    q_params: wgpu::Buffer,
    d_params: wgpu::Buffer,
    q_bind_group: wgpu::BindGroup,
    d_bind_group: wgpu::BindGroup,
    max_wg_y: u32,
}

/// GPU resources and per-batch scheduling.
struct BatchRunner<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    pipeline: &'a wgpu::ComputePipeline,
    bind_group: &'a wgpu::BindGroup,
    tiler: Option<&'a CoopTiler>,
    query_raw_buffer: &'a wgpu::Buffer,
    doc_raw_buffer: &'a wgpu::Buffer,
    params_buffer: &'a wgpu::Buffer,
    thresholds_buffer: &'a wgpu::Buffer,
    candidates_buffer: &'a wgpu::Buffer,
    q_norms_buffer: &'a wgpu::Buffer,
    d_norms_buffer: &'a wgpu::Buffer,
    staging_buffers: &'a [wgpu::Buffer; 2],
    query_vectors: &'a DerefVectorStore<f16, Mmap>,
    doc_vectors: &'a DerefVectorStore<f16, Mmap>,
    query_norms_sq: &'a [f32],
    doc_norms_sq: &'a [f32],
    rerank_euclid: bool,
    euclid_margin: f64,
    k: usize,
    results: &'a [TopNeighbors],
    upper_bounds: Vec<TopNeighbors>,
    survivors: Vec<EuclidSurvivor>,
    kernel: Kernel,
    pb: &'a indicatif::ProgressBar,
    padded_dims: usize,
    candidate_capacity: usize,
    dispatch_q: usize,
    dispatch_d: usize,
    params_stride: usize,
    resident_queries: Option<Range<usize>>,
    upload_scratch: Vec<f16>,
    params_scratch: Vec<u8>,
    thresholds_scratch: Vec<f32>,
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
            write_vectors(
                self.queue,
                self.query_raw_buffer,
                self.query_vectors,
                batch.queries(),
                self.padded_dims,
                &mut self.upload_scratch,
            );
            if self.rerank_euclid {
                self.queue.write_buffer(
                    self.q_norms_buffer,
                    0,
                    bytemuck::cast_slice(&self.query_norms_sq[batch.queries()]),
                );
            }
            if let Some(tiler) = self.tiler {
                self.queue.write_buffer(
                    &tiler.q_params,
                    0,
                    bytemuck::bytes_of(&TileParams {
                        row_count: current_q as u32,
                        row_v4: (self.padded_dims / 4) as u32,
                        num_blocks: q_tile_blocks,
                        _pad: 0,
                    }),
                );
            }
            self.resident_queries = Some(batch.queries());
        }
        write_vectors(
            self.queue,
            self.doc_raw_buffer,
            self.doc_vectors,
            batch.docs(),
            self.padded_dims,
            &mut self.upload_scratch,
        );
        if self.rerank_euclid {
            self.queue.write_buffer(
                self.d_norms_buffer,
                0,
                bytemuck::cast_slice(&self.doc_norms_sq[batch.docs()]),
            );
        }
        if let Some(tiler) = self.tiler {
            self.queue.write_buffer(
                &tiler.d_params,
                0,
                bytemuck::bytes_of(&TileParams {
                    row_count: current_d as u32,
                    row_v4: (self.padded_dims / 4) as u32,
                    num_blocks: d_tile_blocks,
                    _pad: 0,
                }),
            );
        }

        self.thresholds_scratch.clear();
        if self.rerank_euclid {
            self.thresholds_scratch.extend(
                self.upper_bounds[..current_q]
                    .iter()
                    .map(|r| (r.max_competitive_distance() as f32).next_up()),
            );
        } else {
            self.thresholds_scratch.extend(
                self.results[batch.queries()]
                    .iter()
                    .map(|r| r.max_competitive_distance() as f32),
            );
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
                label: Some("tile_f16_pass"),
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
                label: Some("distance_pass"),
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

    fn consume(&mut self, inflight: &InFlight) -> io::Result<bool> {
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
                let candidates: &[Candidate] = bytemuck::cast_slice(
                    &mapped[CANDIDATE_HEADER_BYTES
                        ..CANDIDATE_HEADER_BYTES + count * std::mem::size_of::<Candidate>()],
                );
                let batch = inflight.batch;
                if self.rerank_euclid {
                    let q_len = batch.q_end - batch.q_start;
                    let euclid_margin = self.euclid_margin;
                    // Pass 1: tighten valid upper bounds `dist_gpu + margin` (no vector reads).
                    candidates.par_iter().with_min_len(4096).for_each(|c| {
                        let q_local = c.query as usize;
                        let q = batch.q_start + q_local;
                        let d = batch.d_start + c.doc as usize;
                        let margin = euclid_margin
                            * (self.query_norms_sq[q] as f64 + self.doc_norms_sq[d] as f64);
                        self.upper_bounds[q_local]
                            .add(Neighbor::new(d as i64, c.distance as f64 + margin));
                    });
                    // Pass 2: retain only candidates whose lower bound `dist_gpu - margin`
                    // still beats the tightened upper-bound threshold.
                    let thresholds: Vec<f64> = self.upper_bounds[..q_len]
                        .iter()
                        .map(|r| r.max_competitive_distance())
                        .collect();
                    let batch_survivors: Vec<EuclidSurvivor> = candidates
                        .par_iter()
                        .with_min_len(4096)
                        .filter_map(|c| {
                            let q_local = c.query as usize;
                            let q = batch.q_start + q_local;
                            let d = batch.d_start + c.doc as usize;
                            let margin = euclid_margin
                                * (self.query_norms_sq[q] as f64 + self.doc_norms_sq[d] as f64);
                            if c.distance as f64 - margin <= thresholds[q_local] {
                                Some(EuclidSurvivor {
                                    q_local: c.query,
                                    doc: d as u32,
                                    gpu_dist: c.distance,
                                })
                            } else {
                                None
                            }
                        })
                        .collect();
                    self.survivors.extend_from_slice(&batch_survivors);

                    // Bound survivor memory if a dataset has massive ties (e.g. identical vectors).
                    let prune_limit = (8 * q_len * self.k).max(MIN_CANDIDATE_CAPACITY);
                    if self.survivors.len() > prune_limit {
                        self.prune_survivors(batch.q_start, &thresholds);
                        if self.survivors.len() > prune_limit {
                            self.flush_euclid_survivors(batch.q_start, q_len);
                        }
                    }
                } else {
                    candidates.par_iter().with_min_len(4096).for_each(|c| {
                        self.results[batch.q_start + c.query as usize].add(Neighbor::new(
                            (batch.d_start + c.doc as usize) as i64,
                            c.distance as f64,
                        ));
                    });
                }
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

    fn prune_survivors(&mut self, q_start: usize, thresholds: &[f64]) {
        let euclid_margin = self.euclid_margin;
        let kept: Vec<EuclidSurvivor> = self
            .survivors
            .par_iter()
            .copied()
            .filter(|s| {
                let q_local = s.q_local as usize;
                let q = q_start + q_local;
                let margin = euclid_margin
                    * (self.query_norms_sq[q] as f64 + self.doc_norms_sq[s.doc as usize] as f64);
                s.gpu_dist as f64 - margin <= thresholds[q_local]
            })
            .collect();
        self.survivors = kept;
    }

    /// Recompute exact `l2_f16_f16` distances for all surviving candidates of the current query
    /// batch whose lower bound beats the final upper-bound threshold, and insert into `results`.
    fn flush_euclid_survivors(&mut self, q_start: usize, q_len: usize) {
        if self.survivors.is_empty() {
            return;
        }
        let rerank_start = Instant::now();
        let thresholds: Vec<f64> = self.upper_bounds[..q_len]
            .iter()
            .map(|r| r.max_competitive_distance())
            .collect();
        let euclid_margin = self.euclid_margin;
        let l2 = float16::EuclideanDistance::get();
        self.survivors.par_iter().with_min_len(1024).for_each(|s| {
            let q_local = s.q_local as usize;
            let q = q_start + q_local;
            let d = s.doc as usize;
            let margin =
                euclid_margin * (self.query_norms_sq[q] as f64 + self.doc_norms_sq[d] as f64);
            let lb = s.gpu_dist as f64 - margin;
            if lb > thresholds[q_local] || lb > self.results[q].max_competitive_distance() {
                return;
            }
            let exact = l2.distance_f16(&self.query_vectors[q], &self.doc_vectors[d]);
            self.results[q].add(Neighbor::new(d as i64, exact));
        });
        self.survivors.clear();
        self.timings
            .accumulate_us
            .fetch_add(rerank_start.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    fn reset_upper_bounds(&mut self, q_len: usize) {
        for ub in &mut self.upper_bounds[..q_len] {
            *ub = TopNeighbors::new(self.k);
        }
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
    let info = adapter.get_info();
    let dims = query_vectors.elem_stride();
    let padded_dims = dims
        .next_multiple_of(kernel.dim_multiple())
        .max(kernel.dim_multiple());
    let rerank_euclid = kernel.uses_coop() && args.similarity == VectorSimilarity::Euclidean;
    let euclid_margin = EUCLID_NORM_MARGIN.max(dims as f64 * 5e-8);
    let k = crate::compute_neighbors::top_k(args);
    tracing::info!(
        "using GPU: {} ({:?}), kernel {:?}",
        info.name,
        info.backend,
        kernel
    );

    let (query_norms_sq, doc_norms_sq) = if rerank_euclid {
        let l2 = float16::EuclideanDistance::get();
        let zeros = vec![f16::default(); dims];
        let qn: Vec<f32> = (0..query_limit)
            .into_par_iter()
            .map(|q| l2.distance_f16(&query_vectors[q], &zeros) as f32)
            .collect();
        let dn: Vec<f32> = (0..doc_limit)
            .into_par_iter()
            .map(|d| l2.distance_f16(&doc_vectors[d], &zeros) as f32)
            .collect();
        (qn, dn)
    } else {
        (Vec::new(), Vec::new())
    };

    let adapter_limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("compute_neighbors"),
        required_features: kernel.required_features(),
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size: adapter_limits.max_buffer_size,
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
    let row_bytes = padded_dims * std::mem::size_of::<f16>();
    let max_vecs = (max_buf_bytes / row_bytes / ROW_ALLOC_MULTIPLE * ROW_ALLOC_MULTIPLE)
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
                / std::mem::size_of::<Candidate>(),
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
        label: Some("distance_shader"),
        source: wgpu::ShaderSource::Wgsl(
            kernel
                .shader_source(padded_dims, args.similarity, euclid_margin)
                .into(),
        ),
    });

    let mut bgl_entries = vec![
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
    ];
    if rerank_euclid {
        bgl_entries.push(bgl_entry(
            5,
            wgpu::BufferBindingType::Storage { read_only: true },
            false,
        ));
        bgl_entries.push(bgl_entry(
            6,
            wgpu::BufferBindingType::Storage { read_only: true },
            false,
        ));
    }

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("distance_bgl"),
        entries: &bgl_entries,
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("distance_pipeline"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("distance_pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            }),
        ),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let query_raw_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("query_raw_buffer"),
        size: (q_batch.next_multiple_of(ROW_ALLOC_MULTIPLE) * row_bytes) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let doc_raw_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("doc_raw_buffer"),
        size: (d_batch.next_multiple_of(ROW_ALLOC_MULTIPLE) * row_bytes) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let (query_tiled_buf, doc_tiled_buf, tiler) = if kernel.uses_coop() {
        let q_tiled = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("query_tiled_buffer"),
            size: (q_batch.next_multiple_of(ROW_ALLOC_MULTIPLE) * row_bytes) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let d_tiled = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("doc_tiled_buffer"),
            size: (d_batch.next_multiple_of(ROW_ALLOC_MULTIPLE) * row_bytes) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let tile_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tile_f16_shader"),
            source: wgpu::ShaderSource::Wgsl(TILE_F16_SHADER.into()),
        });
        let tile_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile_f16_bgl"),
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
            label: Some("tile_f16_pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("tile_f16_pl"),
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
            label: Some("tile_f16_q_params"),
            size: std::mem::size_of::<TileParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let d_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_f16_d_params"),
            size: std::mem::size_of::<TileParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let q_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile_f16_q_bg"),
            layout: &tile_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: query_raw_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: q_tiled.as_entire_binding(),
                },
            ],
        });
        let d_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile_f16_d_bg"),
            layout: &tile_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: d_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: doc_raw_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: d_tiled.as_entire_binding(),
                },
            ],
        });
        (
            Some(q_tiled),
            Some(d_tiled),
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
        size: (q_batch * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let q_norms_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("q_norms_buffer"),
        size: (if rerank_euclid { q_batch } else { 1 } * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let d_norms_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("d_norms_buffer"),
        size: (if rerank_euclid { d_batch } else { 1 } * std::mem::size_of::<f32>()) as u64,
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
        (CANDIDATE_HEADER_BYTES + candidate_capacity * std::mem::size_of::<Candidate>()) as u64;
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

    let q_compute_buf = query_tiled_buf.as_ref().unwrap_or(&query_raw_buffer);
    let d_compute_buf = doc_tiled_buf.as_ref().unwrap_or(&doc_raw_buffer);
    let mut bg_entries = vec![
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
    ];
    if rerank_euclid {
        bg_entries.push(wgpu::BindGroupEntry {
            binding: 5,
            resource: q_norms_buffer.as_entire_binding(),
        });
        bg_entries.push(wgpu::BindGroupEntry {
            binding: 6,
            resource: d_norms_buffer.as_entire_binding(),
        });
    }

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("distance_bg"),
        layout: &bgl,
        entries: &bg_entries,
    });

    let results: Vec<TopNeighbors> = (0..query_limit).map(|_| TopNeighbors::new(k)).collect();

    let pb = progress_bar(query_limit * doc_limit, "computing distances");
    pb.enable_steady_tick(Duration::from_millis(1000));

    let upper_bounds: Vec<TopNeighbors> = if rerank_euclid {
        (0..q_batch).map(|_| TopNeighbors::new(k)).collect()
    } else {
        Vec::new()
    };

    let timings = BatchTimings::default();
    let mut runner = BatchRunner {
        device: &device,
        queue: &queue,
        pipeline: &pipeline,
        bind_group: &bind_group,
        tiler: tiler.as_ref(),
        query_raw_buffer: &query_raw_buffer,
        doc_raw_buffer: &doc_raw_buffer,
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
        rerank_euclid,
        euclid_margin,
        k,
        results: &results,
        upper_bounds,
        survivors: Vec::new(),
        kernel,
        pb: &pb,
        padded_dims,
        candidate_capacity,
        dispatch_q,
        dispatch_d,
        params_stride,
        resident_queries: None,
        upload_scratch: Vec::new(),
        params_scratch: Vec::new(),
        thresholds_scratch: Vec::with_capacity(q_batch),
        timings: &timings,
    };

    // Geometric warmup ramp per query batch (same as `i8`), tightening thresholds without
    // cold-start candidate buffer overflows before launching full pipelined doc batches.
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

        if rerank_euclid {
            runner.flush_euclid_survivors(q_start, q_len);
            runner.reset_upper_bounds(q_len);
        }
    }

    pb.finish();
    timings.report("batch phase timings");

    drop(runner);
    write_neighbors(args, results)
}

fn write_vectors(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    store: &DerefVectorStore<f16, Mmap>,
    rows: Range<usize>,
    padded_dims: usize,
    scratch: &mut Vec<f16>,
) {
    let dims = store.elem_stride();
    if dims == padded_dims {
        let payload = store.flat_slice(rows.start * dims, rows.end * dims);
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(payload));
    } else {
        scratch.resize(rows.len() * padded_dims, f16::default());
        scratch
            .par_chunks_exact_mut(padded_dims)
            .enumerate()
            .for_each(|(i, dst)| {
                let src = &store[rows.start + i];
                dst[..dims].copy_from_slice(src);
                dst[dims..].fill(f16::default());
            });
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(scratch));
    }
}
