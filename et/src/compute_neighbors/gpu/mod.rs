pub(super) mod f16;
pub(super) mod i8;

use std::{
    io,
    ops::Range,
    sync::atomic::{AtomicU64, Ordering},
};

use bytemuck::{Pod, Zeroable};

use super::{ComputeNeighborsArgs, VectorFormat};

/// Features needed by cooperative matrix kernels.
pub(super) const COOP_FEATURES: wgpu::Features =
    wgpu::Features::SHADER_F16.union(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);

/// Target (query, doc) pairs per batch. Each batch is one submission and one readback, and
/// thresholds are refreshed between batches; this keeps batches large enough to amortize the
/// per-submission cost without making threshold refreshes too infrequent.
pub(super) const TARGET_BATCH_PAIRS: usize = 1 << 29;

/// Upper bound on scalar multiply-add operations (~query * doc * dims) issued by a single
/// dispatch. Unbounded dispatches can run long enough to trip a driver watchdog (e.g. Windows
/// TDR, ~2s), which kills the device. At even 1 TFLOPS a dispatch of this size finishes in
/// ~35ms, well within the watchdog, while being large enough (16M pairs at 1024 dims) that each
/// dispatch keeps the whole GPU busy; dispatches within a pass are separated by barriers since
/// they all append to the candidate buffer, so small dispatches would leave the GPU draining.
pub(super) const MAX_DISPATCH_OPS: usize = 1 << 34;

/// Lower bound on candidate buffer capacity.
pub(super) const MIN_CANDIDATE_CAPACITY: usize = 1 << 20;
/// Upper bound on the candidate buffer size in bytes (there are three buffers this size).
pub(super) const MAX_CANDIDATE_BYTES: usize = 256 << 20;

/// Size of the candidate count header that precedes the candidates in the candidate buffer.
pub(super) const CANDIDATE_HEADER_BYTES: usize = std::mem::size_of::<u32>();

/// Uniform buffer layout for the distance shaders.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(super) struct GpuParams {
    pub query_count: u32,
    pub doc_count: u32,
    pub q_offset: u32,
    pub d_offset: u32,
}

/// Per-phase wall-clock totals across all batches, in microseconds. Phase attribution per batch
/// cycle:
///   - `upload`:   main thread copying vector bytes and thresholds into queue staging
///   - `submit`:   main thread recording/submitting the sub-dispatches and result copy
///   - `wait`:     main thread blocked waiting for the batch's result copy
///   - `accumulate`: rayon feeding candidates into the top-k accumulators
///
/// Batches are pipelined two-deep, so `accumulate` overlaps GPU work on the next batch; `wait`
/// is the time the GPU is the bottleneck. `overflows` counts batches whose candidates did not
/// fit and were recomputed in halves; a few are expected at the start of each query batch,
/// before thresholds are established.
#[derive(Default)]
pub(super) struct BatchTimings {
    pub upload_us: AtomicU64,
    pub submit_us: AtomicU64,
    pub wait_us: AtomicU64,
    pub accumulate_us: AtomicU64,
    pub batches: AtomicU64,
    pub sub_dispatches: AtomicU64,
    pub candidates: AtomicU64,
    pub overflows: AtomicU64,
}

impl BatchTimings {
    pub fn report(&self, label: &str) {
        let batches = self.batches.load(Ordering::Relaxed);
        if batches == 0 {
            return;
        }
        let us = |v: &AtomicU64| v.load(Ordering::Relaxed) / batches;
        tracing::info!(
            "{}: {} batches ({} overflowed), {} sub-dispatches; per batch: upload {} ms, submit {} ms, wait {} ms, accumulate {} ms, candidates {}",
            label,
            batches,
            self.overflows.load(Ordering::Relaxed),
            self.sub_dispatches.load(Ordering::Relaxed),
            us(&self.upload_us) as f64 / 1e3,
            us(&self.submit_us) as f64 / 1e3,
            us(&self.wait_us) as f64 / 1e3,
            us(&self.accumulate_us) as f64 / 1e3,
            self.candidates.load(Ordering::Relaxed) / batches,
        );
    }
}

/// A (query, doc) range scheduled for computation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct BatchRange {
    pub q_start: usize,
    pub q_end: usize,
    pub d_start: usize,
    pub d_end: usize,
}

impl BatchRange {
    pub fn queries(&self) -> Range<usize> {
        self.q_start..self.q_end
    }

    pub fn docs(&self) -> Range<usize> {
        self.d_start..self.d_end
    }

    pub fn pairs(&self) -> u64 {
        (self.queries().len() * self.docs().len()) as u64
    }

    /// Split the doc range in half, or `None` if it covers a single doc.
    pub fn split(&self) -> Option<(Self, Self)> {
        let len = self.docs().len();
        if len < 2 {
            return None;
        }
        let mid = self.d_start + len / 2;
        Some((
            Self {
                d_end: mid,
                ..*self
            },
            Self {
                d_start: mid,
                ..*self
            },
        ))
    }
}

/// A batch whose compute and result copy have been submitted to the GPU and which is awaiting
/// CPU-side consumption. Batches are pipelined two-deep; `slot` selects which of the two staging
/// buffers holds this batch's result copy.
pub(super) struct InFlight {
    pub slot: usize,
    /// Submission containing the copy into the staging buffer. Waiting on it also completes
    /// every earlier submission, but not the next batch's compute, which was submitted after.
    pub copy_submission: wgpu::SubmissionIndex,
    pub batch: BatchRange,
}

pub(in crate::compute_neighbors) fn has_f16_coop_matrix(adapter: &wgpu::Adapter) -> bool {
    adapter.features().contains(COOP_FEATURES)
        && adapter.cooperative_matrix_properties().iter().any(|p| {
            p.m_size == 16
                && p.n_size == 16
                && p.k_size == 16
                && p.ab_type == wgpu::CooperativeScalarType::F16
                && p.cr_type == wgpu::CooperativeScalarType::F32
        })
}

pub(super) fn bgl_entry(
    binding: u32,
    ty: wgpu::BufferBindingType,
    has_dynamic_offset: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Try to obtain a high-performance GPU adapter. Returns `None` if no suitable adapter is found.
pub fn try_adapter() -> Option<wgpu::Adapter> {
    let instance = wgpu::Instance::default();
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok()
}

pub fn run(
    adapter: wgpu::Adapter,
    args: &ComputeNeighborsArgs,
    format: VectorFormat,
) -> io::Result<()> {
    match format {
        VectorFormat::F16 => f16::run(adapter, args),
        VectorFormat::I8 => i8::run(adapter, args),
    }
}
