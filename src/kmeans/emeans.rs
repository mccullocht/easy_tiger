//! Implementation of e-means: mini-batch k-means with exponential moving average (EMA)
//! centroid updates, cosine step-size annealing, dead-cluster revival, and finalization.
//!
//! Reference: Swann Bessa, Pierre-Emmanuel Mazaré, Gergely Szilvasy, Hugo Touvron,
//! David Picard, Matthijs Douze, and Hervé Jégou,
//! "e-means: outperforming k-means (in one-tenth the epochs)", arXiv:2611.09501.

use std::f64::consts::PI;

use half::{f16, slice::HalfFloatSliceExt};
use rand::distr::{Open01, weighted::WeightedIndex};
use rand::prelude::*;
use rand::seq::index;
use rayon::prelude::*;
use vectors::{F32VectorDistance, float16, float32};

use crate::input::{VecVectorStore, VectorStore};
use crate::kmeans::InitializationMethod;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for half::f16 {}
}

/// Element type supported by [`emeans`] (`f32` and `f16`).
///
/// Allows running e-means directly over `f16` stores (such as mmapped [`crate::input::DerefVectorStore`]s)
/// without expanding the dataset to `f32`, using `f32 × f16` distance computation against `f32`
/// centroids while maintaining EMA sufficient statistics in `f64`.
pub trait EMeansElem: sealed::Sealed + Copy + Send + Sync + 'static {
    #[doc(hidden)]
    type Distance: Copy + Send + Sync;

    #[doc(hidden)]
    fn distance_fn() -> Self::Distance;

    #[doc(hidden)]
    fn distance_to_f32(dist: Self::Distance, centroid: &[f32], v: &[Self]) -> f64;

    #[doc(hidden)]
    fn copy_to_f32(src: &[Self], dst: &mut [f32]);

    #[doc(hidden)]
    fn add_to_f64(src: &[Self], dst: &mut [f64]);
}

impl EMeansElem for f32 {
    type Distance = &'static float32::EuclideanDistance;

    #[inline]
    fn distance_fn() -> Self::Distance {
        float32::EuclideanDistance::get()
    }

    #[inline]
    fn distance_to_f32(dist: Self::Distance, centroid: &[f32], v: &[Self]) -> f64 {
        dist.distance_f32(centroid, v)
    }

    #[inline]
    fn copy_to_f32(src: &[Self], dst: &mut [f32]) {
        dst.copy_from_slice(src);
    }

    #[inline]
    fn add_to_f64(src: &[Self], dst: &mut [f64]) {
        for (s, &v) in dst.iter_mut().zip(src.iter()) {
            *s += v as f64;
        }
    }
}

impl EMeansElem for f16 {
    type Distance = &'static float16::EuclideanDistance;

    #[inline]
    fn distance_fn() -> Self::Distance {
        float16::EuclideanDistance::get()
    }

    #[inline]
    fn distance_to_f32(dist: Self::Distance, centroid: &[f32], v: &[Self]) -> f64 {
        dist.distance_f32_f16(centroid, v)
    }

    #[inline]
    fn copy_to_f32(src: &[Self], dst: &mut [f32]) {
        src.convert_to_f32_slice(dst);
    }

    #[inline]
    fn add_to_f64(src: &[Self], dst: &mut [f64]) {
        for (s, &v) in dst.iter_mut().zip(src.iter()) {
            *s += f64::from(v.to_f32());
        }
    }
}

/// Initial cluster weight `N_j` (Section 3.1, Algorithm 1).
///
/// Initializing `N_j = 1e-10` and `S_j = N_j * c_j^(0)` yields the initial centroids exactly via
/// `c_j = S_j / N_j` while giving the initialization negligible weight relative to later updates.
const INIT_COUNT: f64 = 1e-10;

/// Default multiplicative perturbation `delta` for dead-cluster donor splitting (Appendix H.1).
///
/// Chosen as the machine epsilon of BF16 (`2^-7 = 0.0078125`).
const DEFAULT_REVIVAL_PERTURBATION: f32 = 1.0 / 128.0;

/// Dataset size threshold above which the batch scaling law divides `b_c` by 8 (Section 3.3).
const LARGE_SCALE_N_THRESHOLD: usize = 2_000_000;

/// Finalization strategy used to compute the final centroids at the end of e-means training
/// (Section 3.2 and Appendix I).
#[derive(Debug, Copy, Clone, PartialEq, Default)]
pub enum FinalizationStrategy {
    /// Return the main EMA centroids `S_j / N_j` directly without extra finalization.
    None,
    /// Replace each centroid with the exact mean of the training points assigned to it during the
    /// final epoch.
    ///
    /// This is the default in the paper and optimizes training MSE at negligible additional cost.
    #[default]
    LastEpochMean,
    /// Maintain a secondary constant-step EMA `(N_j^slow, S_j^slow)` that observes the same
    /// cluster assignments and donor splits without influencing training assignments.
    ///
    /// The slow EMA step size is `speed_multiplier * (cosine_floor * alpha_0)` (clamped to
    /// `(0, 1]`). Appendix I reports good out-of-sample generalization for multipliers around
    /// `0.25` to `1.0`.
    SlowEma { speed_multiplier: f64 },
}

/// Parameters for [`emeans`] clustering.
///
/// By default, `batch_size` and `alpha_0` are derived automatically from the paper's scaling laws
/// (Section 3.3, Table 2) with no dataset-specific tuning required.
#[derive(Debug, Clone, PartialEq)]
pub struct EMeansParams {
    /// Number of epochs (full passes over the dataset in random order).
    ///
    /// Defaults to `3`.
    pub epochs: usize,
    /// Optional mini-batch size `B`.
    ///
    /// When `None`, computed via [`EMeansParams::scaling_law_batch_size`]. When `Some(b)`, capped
    /// at `training_data.len()`.
    pub batch_size: Option<usize>,
    /// Optional peak EMA step size `alpha_0 = 1 - gamma_0` in `(0, 1]`.
    ///
    /// When `None`, computed via [`EMeansParams::scaling_law_alpha_0`].
    pub alpha_0: Option<f64>,
    /// Cosine annealing floor ratio `epsilon` in `[0, 1]` (Equation 5).
    ///
    /// Step size anneals from `alpha_0` down to `cosine_floor * alpha_0`. Setting this to `1.0`
    /// disables cosine annealing and keeps a constant step size `alpha_0`.
    /// Defaults to `0.1`.
    pub cosine_floor: f64,
    /// Dead-cluster revival threshold `tau` as a fraction of the mean cluster count (Section 3.1).
    ///
    /// Clusters with `N_j < revival_threshold * mean(N)` are revived every `revival_interval`
    /// batches by splitting a live donor cluster. Setting `revival_threshold = 0.0` or
    /// `revival_interval = 0` disables revival.
    /// Defaults to `0.1`.
    pub revival_threshold: f64,
    /// Number of batches between dead-cluster revival passes (Algorithm 1).
    ///
    /// Set to `0` to disable dead-cluster revival.
    /// Defaults to `5`.
    pub revival_interval: usize,
    /// Multiplicative perturbation `delta` in `[0, 1)` used when splitting a donor centroid
    /// (Equation 8, Appendix H.1).
    ///
    /// Defaults to BF16 machine epsilon (`2^-7 = 0.0078125`).
    pub revival_perturbation: f32,
    /// Centroid initialization method.
    ///
    /// Defaults to [`InitializationMethod::Random`] (uniform without replacement), as recommended
    /// in Section 4.1.
    pub initialization: InitializationMethod,
    /// Finalization strategy applied at the end of training.
    ///
    /// Defaults to [`FinalizationStrategy::LastEpochMean`].
    pub finalization: FinalizationStrategy,
}

impl Default for EMeansParams {
    fn default() -> Self {
        Self {
            epochs: 3,
            batch_size: None,
            alpha_0: None,
            cosine_floor: 0.1,
            revival_threshold: 0.1,
            revival_interval: 5,
            revival_perturbation: DEFAULT_REVIVAL_PERTURBATION,
            initialization: InitializationMethod::Random,
            finalization: FinalizationStrategy::LastEpochMean,
        }
    }
}

impl EMeansParams {
    /// Compute the default batch size `B` from the e-means batch scaling law (Equation 7, Table 2):
    ///
    /// `B = b_c * k^0.13 * n^0.88 * T^0.81`
    ///
    /// rounded to the nearest power of two and clamped to `1..=n`, with `b_c = 0.035` for
    /// `n <= 2_000_000` and `b_c = 0.035 / 8` (`~0.0044`) for `n > 2_000_000`.
    pub fn scaling_law_batch_size(n: usize, k: usize, epochs: usize) -> usize {
        assert!(n > 0, "n must be greater than 0");
        assert!(k > 0, "k must be greater than 0");
        assert!(epochs > 0, "epochs must be greater than 0");
        let b_c = if n <= LARGE_SCALE_N_THRESHOLD {
            0.035
        } else {
            0.035 / 8.0
        };
        let b_raw =
            b_c * (k as f64).powf(0.13) * (n as f64).powf(0.88) * (epochs as f64).powf(0.81);
        round_to_nearest_power_of_two(b_raw).clamp(1, n)
    }

    /// Compute the default peak step size `alpha_0` from the e-means decay rate scaling law
    /// (Equation 6, Table 2):
    ///
    /// `alpha_0 = min(0.824 * k^-0.46 * B^0.90 * n^-0.45 * T^-0.11, 1.0)`.
    pub fn scaling_law_alpha_0(n: usize, k: usize, batch_size: usize, epochs: usize) -> f64 {
        assert!(n > 0, "n must be greater than 0");
        assert!(k > 0, "k must be greater than 0");
        assert!(batch_size > 0, "batch_size must be greater than 0");
        assert!(epochs > 0, "epochs must be greater than 0");
        let alpha = 0.824
            * (k as f64).powf(-0.46)
            * (batch_size as f64).powf(0.90)
            * (n as f64).powf(-0.45)
            * (epochs as f64).powf(-0.11);
        alpha.min(1.0)
    }
}

fn round_to_nearest_power_of_two(x: f64) -> usize {
    if !x.is_finite() || x <= 1.0 {
        return 1;
    }
    let exp = x.log2().round();
    if exp >= (usize::BITS - 1) as f64 {
        return 1usize << (usize::BITS - 1);
    }
    1usize << (exp as u32)
}

/// Cosine-annealed step size `alpha(t)` for 0-based batch index `step` out of `total_steps`
/// (Equation 5).
#[inline]
fn cosine_alpha(alpha_0: f64, cosine_floor: f64, step: usize, total_steps: usize) -> f64 {
    let cos_term = 0.5 * (1.0 + (PI * step as f64 / total_steps as f64).cos());
    alpha_0 * (cosine_floor + (1.0 - cosine_floor) * cos_term)
}

/// Find the index of the nearest centroid to `v` under squared Euclidean distance.
#[inline]
fn nearest_centroid<E: EMeansElem>(
    v: &[E],
    centroids: &VecVectorStore<f32>,
    dist: E::Distance,
) -> usize {
    let mut best_idx = 0;
    let mut best_dist = E::distance_to_f32(dist, &centroids[0], v);
    for (j, c) in centroids.iter().enumerate().skip(1) {
        let d = E::distance_to_f32(dist, c, v);
        if d < best_dist {
            best_dist = d;
            best_idx = j;
        }
    }
    best_idx
}

/// Initialize `k` centroids from `training_data`.
fn initialize_emeans_centroids<V>(
    training_data: &V,
    k: usize,
    method: InitializationMethod,
    rng: &mut impl Rng,
    status: &mut impl FnMut(String),
) -> VecVectorStore<f32>
where
    V: VectorStore + Send + Sync,
    V::Elem: EMeansElem,
{
    let n = training_data.len();
    let d = training_data.elem_stride();
    let mut centroids = VecVectorStore::with_capacity(d, k);
    let mut buf = vec![0.0f32; d];
    match method {
        InitializationMethod::Random => {
            status(format!("e-means: initializing {k} random centroids"));
            for i in index::sample(rng, n, k) {
                V::Elem::copy_to_f32(&training_data[i], &mut buf);
                centroids.push(&buf);
            }
        }
        InitializationMethod::KMeansPlusPlus => {
            status(format!("e-means: k-means++ init 0/{k}"));
            let l2_dist = V::Elem::distance_fn();
            V::Elem::copy_to_f32(&training_data[rng.random_range(0..n)], &mut buf);
            centroids.push(&buf);
            let mut min_dists: Vec<f64> = (0..n)
                .into_par_iter()
                .map(|i| V::Elem::distance_to_f32(l2_dist, &centroids[0], &training_data[i]))
                .collect();
            while centroids.len() < k {
                let next_idx = match WeightedIndex::new(min_dists.iter().copied()) {
                    Ok(dist) => dist.sample(rng),
                    Err(_) => rng.random_range(0..n),
                };
                let c_idx = centroids.len();
                V::Elem::copy_to_f32(&training_data[next_idx], &mut buf);
                centroids.push(&buf);
                let c_vec = &centroids[c_idx];
                min_dists.par_iter_mut().enumerate().for_each(|(i, dist)| {
                    let candidate = V::Elem::distance_to_f32(l2_dist, c_vec, &training_data[i]);
                    if candidate < *dist {
                        *dist = candidate;
                    }
                });
                status(format!("e-means: k-means++ init {}/{k}", centroids.len()));
            }
        }
    }
    centroids
}

struct SlowEmaState {
    counts: Vec<f64>,
    sums: Vec<f64>,
    alpha: f64,
    gamma: f64,
}

impl SlowEmaState {
    fn new(counts: &[f64], sums: &[f64], alpha: f64) -> Self {
        Self {
            counts: counts.to_vec(),
            sums: sums.to_vec(),
            alpha,
            gamma: 1.0 - alpha,
        }
    }

    fn update(&mut self, batch_counts: &[usize], batch_sums: &[f64], d: usize) {
        let gamma = self.gamma;
        let alpha = self.alpha;
        for (j, &bc) in batch_counts.iter().enumerate() {
            let sum_j = &mut self.sums[j * d..(j + 1) * d];
            if bc > 0 {
                self.counts[j] = gamma * self.counts[j] + alpha * bc as f64;
                let batch_sum_j = &batch_sums[j * d..(j + 1) * d];
                for (s, &bs) in sum_j.iter_mut().zip(batch_sum_j.iter()) {
                    *s = gamma * *s + alpha * bs;
                }
            } else {
                self.counts[j] *= gamma;
                for s in sum_j.iter_mut() {
                    *s *= gamma;
                }
            }
        }
    }

    fn split_cluster(&mut self, dead_idx: usize, donor_idx: usize, delta: f32, d: usize) {
        let donor_count = self.counts[donor_idx];
        let half_count = donor_count * 0.5;
        self.counts[dead_idx] = half_count;
        self.counts[donor_idx] = half_count;
        if donor_count > 0.0 {
            let plus = 1.0 + delta as f64;
            let minus = 1.0 - delta as f64;
            for dim in 0..d {
                // Since S = c * N, halving N and scaling c by (1 ± delta) scales S by
                // 0.5 * (1 ± delta).
                let half_s = self.sums[donor_idx * d + dim] * 0.5;
                let (dead_s, donor_s) = if dim % 2 == 0 {
                    (half_s * plus, half_s * minus)
                } else {
                    (half_s * minus, half_s * plus)
                };
                self.sums[dead_idx * d + dim] = dead_s;
                self.sums[donor_idx * d + dim] = donor_s;
            }
        } else {
            self.sums[dead_idx * d..(dead_idx + 1) * d].fill(0.0);
            self.sums[donor_idx * d..(donor_idx + 1) * d].fill(0.0);
        }
    }

    fn finalize_centroids(&self, centroids: &mut VecVectorStore<f32>) {
        let d = centroids.elem_stride();
        for (j, &count) in self.counts.iter().enumerate() {
            if count > 0.0 {
                let inv = 1.0 / count;
                let sum_j = &self.sums[j * d..(j + 1) * d];
                for (c, &s) in centroids[j].iter_mut().zip(sum_j.iter()) {
                    *c = (s * inv) as f32;
                }
            }
        }
    }
}

/// Revive dead clusters whose count `N_j < threshold_fraction * mean(N)` by splitting live donor
/// clusters sampled without replacement with probability proportional to `N_{j'}` (Appendix H.1).
///
/// Returns the number of clusters revived in this pass.
#[allow(clippy::too_many_arguments)]
fn revive_dead_clusters(
    counts: &mut [f64],
    sums: &mut [f64],
    centroids: &mut VecVectorStore<f32>,
    mut slow_ema: Option<&mut SlowEmaState>,
    mut last_epoch_counts: Option<&mut [usize]>,
    threshold_fraction: f64,
    delta: f32,
    rng: &mut impl Rng,
) -> usize {
    let k = centroids.len();
    let d = centroids.elem_stride();
    if k < 2 {
        return 0;
    }

    let total_count: f64 = counts.iter().sum();
    if total_count <= 0.0 {
        return 0;
    }
    let threshold = threshold_fraction * (total_count / k as f64);

    let mut dead = Vec::new();
    let mut donors: Vec<(usize, f64)> = Vec::new();
    for (j, &count) in counts.iter().enumerate() {
        if count < threshold {
            dead.push(j);
        } else if count > 0.0 {
            donors.push((j, count));
        }
    }

    let num_revivals = dead.len().min(donors.len());
    if num_revivals == 0 {
        return 0;
    }

    // If more clusters are dead than available donors, avoid index bias when choosing which dead
    // slots to revive in this pass.
    if dead.len() > num_revivals {
        dead.shuffle(rng);
        dead.truncate(num_revivals);
    }

    // Weighted sampling without replacement via Efraimidis-Spirakis exponential keys:
    // X_i = -ln(U_i) / w_i ~ Exp(w_i), so the `num_revivals` smallest keys form an exact
    // probability-proportional-to-size sample without replacement in O(k) average time.
    let mut scored_donors: Vec<(usize, f64)> = donors
        .into_iter()
        .map(|(idx, weight)| {
            let u: f64 = rng.sample(Open01);
            (idx, -u.ln() / weight)
        })
        .collect();
    if num_revivals < scored_donors.len() {
        scored_donors.select_nth_unstable_by(num_revivals, |a, b| a.1.total_cmp(&b.1));
        scored_donors.truncate(num_revivals);
    }

    let plus = 1.0 + delta;
    let minus = 1.0 - delta;
    for (&dead_idx, &(donor_idx, _)) in dead.iter().zip(scored_donors.iter()) {
        let half_count = counts[donor_idx] * 0.5;
        counts[dead_idx] = half_count;
        counts[donor_idx] = half_count;

        for dim in 0..d {
            let v = centroids[donor_idx][dim];
            let (dead_v, donor_v) = if dim % 2 == 0 {
                (v * plus, v * minus)
            } else {
                (v * minus, v * plus)
            };
            centroids[dead_idx][dim] = dead_v;
            centroids[donor_idx][dim] = donor_v;
            sums[dead_idx * d + dim] = dead_v as f64 * half_count;
            sums[donor_idx * d + dim] = donor_v as f64 * half_count;
        }

        if let Some(slow) = slow_ema.as_deref_mut() {
            slow.split_cluster(dead_idx, donor_idx, delta, d);
        }

        if let Some(le_counts) = last_epoch_counts.as_deref_mut() {
            // Discard any stale pre-revival last-epoch count from the dead cluster's old location.
            le_counts[dead_idx] = 0;
        }
    }

    num_revivals
}

/// Cluster `training_data` into `k` centroids using e-means (Bessa et al., arXiv:2611.09501).
///
/// Runs mini-batch EMA updates over `params.epochs` shuffled passes of `training_data`, with
/// cosine-annealed step sizes, periodic dead-cluster revival via donor splitting, and optional
/// finalization.
///
/// `status` is invoked with human-readable progress messages as initialization, training batches,
/// and finalization progress. Pass `|_| {}` if status updates are not needed.
///
/// # Panics
///
/// Panics if:
/// - `k == 0`, `training_data.is_empty()`, `training_data.elem_stride() == 0`, or
///   `k > training_data.len()`
/// - `params.epochs == 0`
/// - `params.batch_size == Some(0)`
/// - `params.alpha_0` is outside `(0, 1]` or non-finite
/// - `params.cosine_floor` is outside `[0, 1]` or non-finite
/// - `params.revival_threshold` is negative or non-finite
/// - `params.revival_perturbation` is outside `[0, 1)` or non-finite
/// - `FinalizationStrategy::SlowEma { speed_multiplier }` has `speed_multiplier <= 0.0` or
///   non-finite
pub fn emeans<V>(
    training_data: &V,
    k: usize,
    params: &EMeansParams,
    rng: &mut impl Rng,
    mut status: impl FnMut(String),
) -> VecVectorStore<f32>
where
    V: VectorStore + Send + Sync,
    V::Elem: EMeansElem,
{
    let n = training_data.len();
    let d = training_data.elem_stride();

    assert!(k > 0, "k must be greater than 0");
    assert!(n > 0, "training_data must not be empty");
    assert!(d > 0, "vector dimensionality must be greater than 0");
    assert!(k <= n, "k ({k}) must not exceed training_data.len() ({n})");
    assert!(params.epochs > 0, "epochs must be greater than 0");
    if let Some(b) = params.batch_size {
        assert!(b > 0, "batch_size must be greater than 0");
    }
    if let Some(a) = params.alpha_0 {
        assert!(
            a.is_finite() && a > 0.0 && a <= 1.0,
            "alpha_0 must be finite and in (0, 1], got {a}"
        );
    }
    assert!(
        params.cosine_floor.is_finite() && (0.0..=1.0).contains(&params.cosine_floor),
        "cosine_floor must be finite and in [0, 1], got {}",
        params.cosine_floor
    );
    assert!(
        params.revival_threshold.is_finite() && params.revival_threshold >= 0.0,
        "revival_threshold must be finite and non-negative, got {}",
        params.revival_threshold
    );
    assert!(
        params.revival_perturbation.is_finite()
            && (0.0..1.0).contains(&params.revival_perturbation),
        "revival_perturbation must be finite and in [0, 1), got {}",
        params.revival_perturbation
    );
    if let FinalizationStrategy::SlowEma { speed_multiplier } = params.finalization {
        assert!(
            speed_multiplier.is_finite() && speed_multiplier > 0.0,
            "slow EMA speed_multiplier must be finite and positive, got {speed_multiplier}"
        );
    }

    // Trivial case: every vector is its own optimal centroid with zero distortion.
    if k == n {
        let mut centroids = VecVectorStore::with_capacity(d, k);
        let mut buf = vec![0.0f32; d];
        for v in training_data.iter() {
            V::Elem::copy_to_f32(v, &mut buf);
            centroids.push(&buf);
        }
        status(format!("e-means: {k} centroids from {n} vectors (trivial)"));
        return centroids;
    }

    let batch_size = match params.batch_size {
        Some(b) => b.min(n),
        None => EMeansParams::scaling_law_batch_size(n, k, params.epochs),
    };
    let alpha_0 = params
        .alpha_0
        .unwrap_or_else(|| EMeansParams::scaling_law_alpha_0(n, k, batch_size, params.epochs));

    let batches_per_epoch = n / batch_size;
    let total_steps = params.epochs * batches_per_epoch;

    let mut centroids =
        initialize_emeans_centroids(training_data, k, params.initialization, rng, &mut status);

    let mut counts = vec![INIT_COUNT; k];
    let mut sums = vec![0.0f64; k * d];
    for j in 0..k {
        let c_j = &centroids[j];
        let sum_j = &mut sums[j * d..(j + 1) * d];
        for (s, &v) in sum_j.iter_mut().zip(c_j.iter()) {
            *s = INIT_COUNT * v as f64;
        }
    }

    let mut slow_ema = match params.finalization {
        FinalizationStrategy::SlowEma { speed_multiplier } => {
            let slow_alpha = (speed_multiplier * params.cosine_floor * alpha_0).clamp(0.0, 1.0);
            Some(SlowEmaState::new(&counts, &sums, slow_alpha))
        }
        _ => None,
    };

    let use_last_epoch_mean = params.finalization == FinalizationStrategy::LastEpochMean;
    let mut last_epoch_counts = if use_last_epoch_mean {
        vec![0usize; k]
    } else {
        Vec::new()
    };
    let mut last_epoch_sums = if use_last_epoch_mean {
        vec![0.0f64; k * d]
    } else {
        Vec::new()
    };

    let mut order: Vec<usize> = (0..n).collect();
    let mut assignments = vec![0usize; batch_size];
    let mut batch_counts = vec![0usize; k];
    let mut batch_sums = vec![0.0f64; k * d];
    let l2_dist = V::Elem::distance_fn();

    let revival_enabled = params.revival_interval > 0 && params.revival_threshold > 0.0;
    let mut step = 0usize;
    let mut total_revived = 0usize;

    for epoch in 0..params.epochs {
        order.shuffle(rng);
        let is_last_epoch = epoch + 1 == params.epochs;

        for batch_idx in 0..batches_per_epoch {
            let batch = &order[batch_idx * batch_size..(batch_idx + 1) * batch_size];
            let alpha = cosine_alpha(alpha_0, params.cosine_floor, step, total_steps);
            let gamma = 1.0 - alpha;

            status(format!(
                "e-means: epoch {}/{} batch {}/{} (B={batch_size}, alpha={alpha:.4}, revived={total_revived})",
                epoch + 1,
                params.epochs,
                batch_idx + 1,
                batches_per_epoch,
            ));

            // Assign batch vectors to their nearest centroids in parallel.
            assignments
                .par_iter_mut()
                .zip(batch.par_iter())
                .for_each(|(a, &vec_idx)| {
                    *a = nearest_centroid(&training_data[vec_idx], &centroids, l2_dist);
                });

            // Accumulate per-cluster batch counts and sums (only touching active clusters).
            batch_counts.fill(0);
            for (&vec_idx, &c) in batch.iter().zip(assignments.iter()) {
                let sum_c = &mut batch_sums[c * d..(c + 1) * d];
                if batch_counts[c] == 0 {
                    sum_c.fill(0.0);
                }
                batch_counts[c] += 1;
                V::Elem::add_to_f64(&training_data[vec_idx], sum_c);
            }

            // EMA sufficient statistics update (Equation 2) and centroid read-off (Equation 4).
            for (j, &bc) in batch_counts.iter().enumerate() {
                let sum_j = &mut sums[j * d..(j + 1) * d];
                if bc > 0 {
                    counts[j] = gamma * counts[j] + alpha * bc as f64;
                    let batch_sum_j = &batch_sums[j * d..(j + 1) * d];
                    for (s, &bs) in sum_j.iter_mut().zip(batch_sum_j.iter()) {
                        *s = gamma * *s + alpha * bs;
                    }
                    if counts[j] > 0.0 {
                        let inv = 1.0 / counts[j];
                        for (c, &s) in centroids[j].iter_mut().zip(sum_j.iter()) {
                            *c = (s * inv) as f32;
                        }
                    }
                } else {
                    // Multiplying both N_j and S_j by gamma preserves S_j / N_j, so centroids[j]
                    // does not change (and avoids 0/0 if gamma == 0.0).
                    counts[j] *= gamma;
                    for s in sum_j.iter_mut() {
                        *s *= gamma;
                    }
                }
            }

            if let Some(slow) = slow_ema.as_mut() {
                slow.update(&batch_counts, &batch_sums, d);
            }

            if use_last_epoch_mean && is_last_epoch {
                for (j, &bc) in batch_counts.iter().enumerate() {
                    if bc > 0 {
                        let le_sum_j = &mut last_epoch_sums[j * d..(j + 1) * d];
                        if last_epoch_counts[j] == 0 {
                            le_sum_j.fill(0.0);
                        }
                        last_epoch_counts[j] += bc;
                        let batch_sum_j = &batch_sums[j * d..(j + 1) * d];
                        for (ls, &bs) in le_sum_j.iter_mut().zip(batch_sum_j.iter()) {
                            *ls += bs;
                        }
                    }
                }
            }

            step += 1;

            if revival_enabled && step.is_multiple_of(params.revival_interval) {
                total_revived += revive_dead_clusters(
                    &mut counts,
                    &mut sums,
                    &mut centroids,
                    slow_ema.as_mut(),
                    if use_last_epoch_mean && is_last_epoch {
                        Some(&mut last_epoch_counts)
                    } else {
                        None
                    },
                    params.revival_threshold,
                    params.revival_perturbation,
                    rng,
                );
            }
        }

        // For last-epoch-mean finalization, include any trailing remainder points (n % batch_size)
        // in the final exact cluster means without performing a partial-batch EMA update.
        if use_last_epoch_mean && is_last_epoch {
            let remainder = &order[batches_per_epoch * batch_size..];
            if !remainder.is_empty() {
                status(format!(
                    "e-means: finalizing last-epoch means ({} remainder vectors)",
                    remainder.len()
                ));
                let rem_assignments: Vec<usize> = remainder
                    .par_iter()
                    .map(|&vec_idx| nearest_centroid(&training_data[vec_idx], &centroids, l2_dist))
                    .collect();
                for (&vec_idx, &c) in remainder.iter().zip(rem_assignments.iter()) {
                    let le_sum_c = &mut last_epoch_sums[c * d..(c + 1) * d];
                    if last_epoch_counts[c] == 0 {
                        le_sum_c.fill(0.0);
                    }
                    last_epoch_counts[c] += 1;
                    V::Elem::add_to_f64(&training_data[vec_idx], le_sum_c);
                }
            }
        }
    }

    match params.finalization {
        FinalizationStrategy::None => {}
        FinalizationStrategy::LastEpochMean => {
            for (j, &count) in last_epoch_counts.iter().enumerate() {
                if count > 0 {
                    let inv = 1.0 / count as f64;
                    let le_sum_j = &last_epoch_sums[j * d..(j + 1) * d];
                    for (c, &s) in centroids[j].iter_mut().zip(le_sum_j.iter()) {
                        *c = (s * inv) as f32;
                    }
                }
            }
        }
        FinalizationStrategy::SlowEma { .. } => {
            if let Some(slow) = slow_ema.as_ref() {
                slow.finalize_centroids(&mut centroids);
            }
        }
    }

    status(format!(
        "e-means: computed {k} centers from {n} vectors ({} epochs, {total_steps} batches, revived={total_revived})",
        params.epochs
    ));

    centroids
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;
    use vectors::{F32VectorDistance, float32::EuclideanDistance};

    use super::*;
    use crate::kmeans::{Params, kmeans};

    fn compute_mse(
        data: &(impl VectorStore<Elem = f32> + Send + Sync),
        centroids: &VecVectorStore<f32>,
    ) -> f64 {
        let l2_dist = EuclideanDistance::get();
        let total: f64 = (0..data.len())
            .into_par_iter()
            .map(|i| {
                let v = &data[i];
                centroids
                    .iter()
                    .map(|c| l2_dist.distance_f32(v, c))
                    .min_by(|a, b| a.total_cmp(b))
                    .unwrap()
            })
            .sum();
        total / data.len() as f64
    }

    /// Generate `n` points from a Gaussian mixture with `num_clusters` well-separated centers.
    fn make_gaussian_mixture(
        n: usize,
        d: usize,
        num_clusters: usize,
        center_scale: f32,
        noise_scale: f32,
        rng: &mut impl Rng,
    ) -> (VecVectorStore<f32>, VecVectorStore<f32>) {
        // Simple Box-Muller standard normal draw without needing rand_distr in lib dev-deps.
        let next_normal = |rng: &mut dyn RngCoreAdapter| -> f32 {
            let u1: f64 = rng.open01();
            let u2: f64 = rng.open01();
            ((-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()) as f32
        };

        trait RngCoreAdapter {
            fn open01(&mut self) -> f64;
            fn idx(&mut self, upper: usize) -> usize;
        }
        impl<R: Rng> RngCoreAdapter for R {
            fn open01(&mut self) -> f64 {
                self.sample(Open01)
            }
            fn idx(&mut self, upper: usize) -> usize {
                self.random_range(0..upper)
            }
        }

        let mut centers = VecVectorStore::with_capacity(d, num_clusters);
        let mut buf = vec![0.0f32; d];
        for _ in 0..num_clusters {
            for x in &mut buf {
                *x = next_normal(rng) * center_scale;
            }
            centers.push(&buf);
        }

        let mut data = VecVectorStore::with_capacity(d, n);
        for _ in 0..n {
            let c_idx = rng.idx(num_clusters);
            for (dst, &center_val) in buf.iter_mut().zip(centers[c_idx].iter()) {
                *dst = center_val + next_normal(rng) * noise_scale;
            }
            data.push(&buf);
        }

        (data, centers)
    }

    #[test]
    fn scaling_law_batch_size_values() {
        // n <= 2M uses b_c = 0.035; values checked against Equation 7 / Table 2.
        assert_eq!(
            EMeansParams::scaling_law_batch_size(1_000_000, 1024, 4),
            65_536
        );
        assert_eq!(
            EMeansParams::scaling_law_batch_size(1_000_000, 16_384, 3),
            65_536
        );
        assert_eq!(EMeansParams::scaling_law_batch_size(100_000, 256, 3), 4_096);
        assert_eq!(EMeansParams::scaling_law_batch_size(1_000, 10, 3), 64);

        // n > 2M divides b_c by 8 (~0.0044).
        assert_eq!(
            EMeansParams::scaling_law_batch_size(10_000_000, 65_536, 3),
            65_536
        );

        // Crossing the 2M threshold drops the batch size by ~8x.
        let at_2m = EMeansParams::scaling_law_batch_size(2_000_000, 16_384, 3);
        let above_2m = EMeansParams::scaling_law_batch_size(2_000_001, 16_384, 3);
        assert_eq!(at_2m, above_2m * 8);

        // Clamped to 1..=n for tiny datasets.
        assert_eq!(EMeansParams::scaling_law_batch_size(5, 2, 1), 1);
        assert!(EMeansParams::scaling_law_batch_size(10, 2, 100) <= 10);
    }

    #[test]
    fn scaling_law_alpha_0_values() {
        // Capped at 1.0 when raw formula exceeds 1.
        assert_relative_eq!(
            EMeansParams::scaling_law_alpha_0(1_000_000, 1024, 65_536, 4),
            1.0,
            epsilon = 1e-12
        );
        // Formula: 0.824 * k^-0.46 * B^0.90 * n^-0.45 * T^-0.11.
        let alpha = EMeansParams::scaling_law_alpha_0(1_000_000, 16_384, 65_536, 3);
        assert_relative_eq!(alpha, 0.3628, epsilon = 1e-3);

        let alpha_large = EMeansParams::scaling_law_alpha_0(10_000_000, 65_536, 65_536, 3);
        assert_relative_eq!(alpha_large, 0.0680, epsilon = 1e-3);
    }

    #[test]
    fn cosine_schedule_properties() {
        let alpha_0 = 0.5;
        let floor = 0.1;
        let total = 100;

        // First step equals exact peak alpha_0.
        assert_relative_eq!(
            cosine_alpha(alpha_0, floor, 0, total),
            alpha_0,
            epsilon = 1e-12
        );

        // Strictly decreasing across steps.
        let mut prev = cosine_alpha(alpha_0, floor, 0, total);
        for step in 1..total {
            let cur = cosine_alpha(alpha_0, floor, step, total);
            assert!(cur < prev, "expected monotonic decrease at step {step}");
            assert!(cur >= alpha_0 * floor);
            prev = cur;
        }
        // Final step is close to floor * alpha_0.
        assert_relative_eq!(prev, alpha_0 * floor, epsilon = 1e-3);

        // floor == 1.0 gives constant step size.
        for step in 0..10 {
            assert_relative_eq!(cosine_alpha(0.4, 1.0, step, 10), 0.4, epsilon = 1e-12);
        }

        // Single-step schedule works without division issues.
        assert_relative_eq!(cosine_alpha(0.7, 0.1, 0, 1), 0.7, epsilon = 1e-12);
    }

    #[test]
    fn dead_cluster_revival_splits_donor_and_maintains_invariants() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let d = 5;
        let mut centroids = VecVectorStore::with_capacity(d, 3);
        centroids.push(&[10.0, 20.0, -30.0, 40.0, 50.0]); // donor (count = 100)
        centroids.push(&[1.0, 2.0, 3.0, 4.0, 5.0]); // dead (count = 0.5)
        centroids.push(&[-5.0, -6.0, -7.0, -8.0, -9.0]); // live (count = 50)

        let mut counts = vec![100.0, 0.5, 50.0];
        let mut sums = vec![0.0; 3 * d];
        for j in 0..3 {
            for dim in 0..d {
                sums[j * d + dim] = counts[j] * centroids[j][dim] as f64;
            }
        }
        let mut slow_ema = SlowEmaState::new(&counts, &sums, 0.05);
        let mut le_counts = vec![10, 2, 5];

        let delta = DEFAULT_REVIVAL_PERTURBATION;
        revive_dead_clusters(
            &mut counts,
            &mut sums,
            &mut centroids,
            Some(&mut slow_ema),
            Some(&mut le_counts),
            0.1,
            delta,
            &mut rng,
        );

        // Dead cluster 1 must have been revived from either donor 0 or donor 2.
        assert!(counts[1] >= 25.0);
        // Stale last-epoch count for dead cluster 1 was cleared.
        assert_eq!(le_counts[1], 0);
        // Total count is preserved.
        assert_relative_eq!(counts.iter().sum::<f64>(), 150.0, epsilon = 1e-9);

        // Identify which donor was split (its count was halved from 100 -> 50 or 50 -> 25).
        let (donor, orig_c): (usize, [f32; 5]) = if (counts[0] - 50.0).abs() < 1e-9 {
            (0, [10.0, 20.0, -30.0, 40.0, 50.0])
        } else {
            assert_relative_eq!(counts[2], 25.0, epsilon = 1e-9);
            (2, [-5.0, -6.0, -7.0, -8.0, -9.0])
        };
        assert_relative_eq!(counts[1], counts[donor], epsilon = 1e-12);
        assert_relative_eq!(slow_ema.counts[1], slow_ema.counts[donor], epsilon = 1e-12);

        // Verify Equation 8 alternating multiplicative perturbation and S_j = N_j * c_j.
        for dim in 0..d {
            let (exp_dead, exp_donor) = if dim % 2 == 0 {
                (orig_c[dim] * (1.0 + delta), orig_c[dim] * (1.0 - delta))
            } else {
                (orig_c[dim] * (1.0 - delta), orig_c[dim] * (1.0 + delta))
            };
            assert_relative_eq!(centroids[1][dim], exp_dead, epsilon = 1e-5);
            assert_relative_eq!(centroids[donor][dim], exp_donor, epsilon = 1e-5);
            assert_relative_eq!(
                sums[d + dim] / counts[1],
                centroids[1][dim] as f64,
                epsilon = 1e-6
            );
            assert_relative_eq!(
                sums[donor * d + dim] / counts[donor],
                centroids[donor][dim] as f64,
                epsilon = 1e-6
            );
            assert_relative_eq!(
                slow_ema.sums[d + dim] / slow_ema.counts[1],
                exp_dead as f64,
                epsilon = 1e-5
            );
            assert_relative_eq!(
                slow_ema.sums[donor * d + dim] / slow_ema.counts[donor],
                exp_donor as f64,
                epsilon = 1e-5
            );
        }
    }

    #[test]
    fn dead_cluster_revival_handles_more_dead_than_donors() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let d = 4;
        let mut centroids = VecVectorStore::with_capacity(d, 5);
        for i in 0..5 {
            centroids.push(&[i as f32 + 1.0; 4]);
        }
        // Only 1 live cluster, 4 dead clusters.
        let mut counts = vec![100.0, 0.0, 0.0, 0.0, 0.0];
        let mut sums = vec![0.0; 5 * d];
        sums[..d].fill(100.0);

        revive_dead_clusters(
            &mut counts,
            &mut sums,
            &mut centroids,
            None,
            None,
            0.1,
            DEFAULT_REVIVAL_PERTURBATION,
            &mut rng,
        );

        // Exactly 1 dead cluster should be revived (no replacement), leaving 2 live clusters of 50.
        let live: Vec<f64> = counts.iter().copied().filter(|&c| c > 0.0).collect();
        assert_eq!(live.len(), 2);
        assert_relative_eq!(live[0], 50.0, epsilon = 1e-9);
        assert_relative_eq!(live[1], 50.0, epsilon = 1e-9);
    }

    #[test]
    fn single_cluster_last_epoch_mean_equals_exact_dataset_mean() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(123);
        let d = 7;
        let n = 103; // prime, intentionally not divisible by batch_size
        let mut data = VecVectorStore::with_capacity(d, n);
        let mut expected_mean = vec![0.0f64; d];
        for _ in 0..n {
            let v: Vec<f32> = (0..d).map(|_| rng.random_range(-10.0..10.0)).collect();
            for (m, &x) in expected_mean.iter_mut().zip(v.iter()) {
                *m += x as f64;
            }
            data.push(&v);
        }
        for m in &mut expected_mean {
            *m /= n as f64;
        }

        let params = EMeansParams {
            epochs: 2,
            batch_size: Some(16), // 103 = 6 * 16 + 7 remainder
            finalization: FinalizationStrategy::LastEpochMean,
            ..EMeansParams::default()
        };
        let centroids = emeans(&data, 1, &params, &mut rng, |_| {});
        assert_eq!(centroids.len(), 1);
        for dim in 0..d {
            assert_relative_eq!(centroids[0][dim], expected_mean[dim] as f32, epsilon = 1e-5);
        }
    }

    #[test]
    fn k_equals_n_returns_zero_mse() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);
        let d = 4;
        let mut data = VecVectorStore::with_capacity(d, 5);
        for i in 0..5 {
            data.push(&[i as f32, (i * 2) as f32, -(i as f32), 1.0]);
        }

        let centroids = emeans(&data, 5, &EMeansParams::default(), &mut rng, |_| {});
        assert_eq!(centroids.len(), 5);
        assert_relative_eq!(compute_mse(&data, &centroids), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn alpha_one_produces_no_nans() {
        // alpha_0 = 1.0 makes gamma = 0.0 on the first batch, testing the zero-count guard.
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(314);
        let (data, _) = make_gaussian_mixture(300, 13, 12, 5.0, 0.5, &mut rng);
        let params = EMeansParams {
            epochs: 3,
            batch_size: Some(16),
            alpha_0: Some(1.0),
            cosine_floor: 1.0, // keep gamma = 0.0 on every single step!
            ..EMeansParams::default()
        };
        let centroids = emeans(&data, 12, &params, &mut rng, |_| {});
        assert_eq!(centroids.len(), 12);
        for c in centroids.iter() {
            assert!(c.iter().all(|v| v.is_finite()), "found non-finite centroid");
        }
    }

    #[test]
    fn recovers_well_separated_gaussian_clusters() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026);
        let k = 16;
        let d = 16;
        let (data, true_centers) = make_gaussian_mixture(4_000, d, k, 10.0, 0.2, &mut rng);

        // With 16 disconnected 50-sigma-separated components, k-means++ ensures each component
        // receives an initial seed; e-means must then accurately recover every true center.
        let params = EMeansParams {
            epochs: 5,
            initialization: InitializationMethod::KMeansPlusPlus,
            ..EMeansParams::default()
        };
        let centroids = emeans(&data, k, &params, &mut rng, |_| {});
        assert_eq!(centroids.len(), k);

        // Every true center should be closely matched by a unique learned centroid.
        let l2_dist = EuclideanDistance::get();
        let mut matched = vec![false; k];
        for tc in true_centers.iter() {
            let (best_j, best_dist) = centroids
                .iter()
                .enumerate()
                .map(|(j, c)| (j, l2_dist.distance_f32(tc, c)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            assert!(
                best_dist < 0.25,
                "true center not accurately recovered: min squared dist = {best_dist}"
            );
            assert!(
                !matched[best_j],
                "two true centers collapsed to same centroid"
            );
            matched[best_j] = true;
        }
    }

    /// Generate `n` isotropic standard Gaussian vectors in `d` dimensions.
    fn make_isotropic_gaussian(n: usize, d: usize, rng: &mut impl Rng) -> VecVectorStore<f32> {
        let mut data = VecVectorStore::with_capacity(d, n);
        let mut buf = vec![0.0f32; d];
        for _ in 0..n {
            for x in &mut buf {
                let u1: f64 = rng.sample(Open01);
                let u2: f64 = rng.sample(Open01);
                *x = ((-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()) as f32;
            }
            data.push(&buf);
        }
        data
    }

    #[test]
    fn all_finalization_and_init_variants_work() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(777);
        let data = make_isotropic_gaussian(2_000, 16, &mut rng);

        let mut lloyd_rng = Xoshiro256PlusPlus::seed_from_u64(12345);
        let lloyd_centroids = kmeans(
            &data,
            16,
            &Params {
                iters: 25,
                epsilon: 1e-6,
                initialization: InitializationMethod::Random,
                ..Params::default()
            },
            &mut lloyd_rng,
        )
        .unwrap_or_else(|c| c);
        let lloyd_mse = compute_mse(&data, &lloyd_centroids);

        let configs = [
            (InitializationMethod::Random, FinalizationStrategy::None),
            (
                InitializationMethod::Random,
                FinalizationStrategy::LastEpochMean,
            ),
            (
                InitializationMethod::Random,
                FinalizationStrategy::SlowEma {
                    speed_multiplier: 1.0,
                },
            ),
            (
                InitializationMethod::Random,
                FinalizationStrategy::SlowEma {
                    speed_multiplier: 0.25,
                },
            ),
            (
                InitializationMethod::KMeansPlusPlus,
                FinalizationStrategy::LastEpochMean,
            ),
        ];

        for (initialization, finalization) in configs {
            let mut run_rng = Xoshiro256PlusPlus::seed_from_u64(12345);
            let params = EMeansParams {
                epochs: 4,
                initialization,
                finalization,
                ..EMeansParams::default()
            };
            let centroids = emeans(&data, 16, &params, &mut run_rng, |_| {});
            assert_eq!(centroids.len(), 16);
            for c in centroids.iter() {
                assert!(c.iter().all(|v| v.is_finite()));
            }
            let mse = compute_mse(&data, &centroids);
            assert!(
                mse <= lloyd_mse * 1.02,
                "high MSE {mse} vs Lloyd {lloyd_mse} for init={initialization:?} finalization={finalization:?}"
            );
        }
    }

    #[test]
    fn kmeans_plus_plus_handles_duplicate_vectors() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(55);
        let mut data = VecVectorStore::with_capacity(4, 20);
        for _ in 0..20 {
            data.push(&[1.0, 2.0, 3.0, 4.0]);
        }
        let params = EMeansParams {
            epochs: 2,
            initialization: InitializationMethod::KMeansPlusPlus,
            ..EMeansParams::default()
        };
        let centroids = emeans(&data, 4, &params, &mut rng, |_| {});
        assert_eq!(centroids.len(), 4);
        assert_relative_eq!(compute_mse(&data, &centroids), 0.0, epsilon = 1e-6);
    }

    #[test]
    fn deterministic_given_same_seed() {
        let mut data_rng = Xoshiro256PlusPlus::seed_from_u64(1);
        let (data, _) = make_gaussian_mixture(500, 12, 8, 4.0, 0.5, &mut data_rng);
        let params = EMeansParams::default();

        let mut rng1 = Xoshiro256PlusPlus::seed_from_u64(98765);
        let mut rng2 = Xoshiro256PlusPlus::seed_from_u64(98765);
        let c1 = emeans(&data, 8, &params, &mut rng1, |_| {});
        let c2 = emeans(&data, 8, &params, &mut rng2, |_| {});

        assert_eq!(c1.len(), c2.len());
        for (a, b) in c1.iter().zip(c2.iter()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn revival_improves_clustering_on_imbalanced_clusters() {
        // Construct a dataset with 1 huge cluster and 7 distant small clusters, plus many points in
        // the huge cluster so random initialization puts most centroids in the huge cluster or
        // leaves small clusters orphaned unless dead-cluster revival splits heavy clusters.
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(4242);
        let d = 8;
        let mut data = VecVectorStore::with_capacity(d, 1_600);
        for c in 0..8 {
            let count = if c == 0 { 900 } else { 100 };
            for _ in 0..count {
                let mut v = vec![0.0f32; d];
                v[c] = 20.0;
                for x in &mut v {
                    *x += rng.random_range(-0.5..0.5);
                }
                data.push(&v);
            }
        }

        let mut rng_on = Xoshiro256PlusPlus::seed_from_u64(111);
        let c_on = emeans(
            &data,
            16,
            &EMeansParams {
                epochs: 5,
                batch_size: Some(64),
                revival_interval: 5,
                revival_threshold: 0.1,
                ..EMeansParams::default()
            },
            &mut rng_on,
            |_| {},
        );

        let mut rng_off = Xoshiro256PlusPlus::seed_from_u64(111);
        let c_off = emeans(
            &data,
            16,
            &EMeansParams {
                epochs: 5,
                batch_size: Some(64),
                revival_interval: 0,
                ..EMeansParams::default()
            },
            &mut rng_off,
            |_| {},
        );

        let mse_on = compute_mse(&data, &c_on);
        let mse_off = compute_mse(&data, &c_off);
        assert!(
            mse_on <= mse_off * 1.05,
            "expected revival to achieve at least comparable or better MSE: on={mse_on}, off={mse_off}"
        );
    }

    #[test]
    fn matches_or_beats_lloyd_in_few_epochs() {
        // Synthetic Gaussian mixture matching Appendix D.2 setup (sigma_mu^2 = 2/3, sigma_w^2 = 1/3).
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(8080);
        let d = 32;
        let k = 32;
        let n = 4_000;
        let (data, _) = make_gaussian_mixture(
            n,
            d,
            k,
            (2.0f32 / 3.0).sqrt(),
            (1.0f32 / 3.0).sqrt(),
            &mut rng,
        );

        let mut lloyd_rng = Xoshiro256PlusPlus::seed_from_u64(54321);
        let lloyd_centroids = kmeans(
            &data,
            k,
            &Params {
                iters: 25,
                epsilon: 1e-6,
                initialization: InitializationMethod::Random,
                ..Params::default()
            },
            &mut lloyd_rng,
        )
        .unwrap_or_else(|c| c);
        let lloyd_mse = compute_mse(&data, &lloyd_centroids);

        let mut emeans_rng = Xoshiro256PlusPlus::seed_from_u64(54321);
        let emeans_centroids = emeans(
            &data,
            k,
            &EMeansParams {
                epochs: 3,
                ..EMeansParams::default()
            },
            &mut emeans_rng,
            |_| {},
        );
        let emeans_mse = compute_mse(&data, &emeans_centroids);

        assert!(
            emeans_mse <= lloyd_mse * 1.02,
            "3-epoch e-means ({emeans_mse:.4}) should match or beat 25-iter Lloyd ({lloyd_mse:.4})"
        );
    }

    #[test]
    #[should_panic(expected = "k must be greater than 0")]
    fn panics_on_zero_k() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
        let mut data = VecVectorStore::with_capacity(2, 2);
        data.push(&[0.0, 1.0]);
        data.push(&[1.0, 0.0]);
        emeans(&data, 0, &EMeansParams::default(), &mut rng, |_| {});
    }

    #[test]
    #[should_panic(expected = "must not exceed")]
    fn panics_when_k_exceeds_n() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
        let mut data = VecVectorStore::with_capacity(2, 2);
        data.push(&[0.0, 1.0]);
        data.push(&[1.0, 0.0]);
        emeans(&data, 3, &EMeansParams::default(), &mut rng, |_| {});
    }

    #[test]
    #[should_panic(expected = "epochs must be greater than 0")]
    fn panics_on_zero_epochs() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
        let mut data = VecVectorStore::with_capacity(2, 2);
        data.push(&[0.0, 1.0]);
        data.push(&[1.0, 0.0]);
        let params = EMeansParams {
            epochs: 0,
            ..EMeansParams::default()
        };
        emeans(&data, 1, &params, &mut rng, |_| {});
    }

    #[test]
    #[should_panic(expected = "alpha_0")]
    fn panics_on_invalid_alpha_0() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
        let mut data = VecVectorStore::with_capacity(2, 2);
        data.push(&[0.0, 1.0]);
        data.push(&[1.0, 0.0]);
        let params = EMeansParams {
            alpha_0: Some(1.5),
            ..EMeansParams::default()
        };
        emeans(&data, 1, &params, &mut rng, |_| {});
    }

    fn narrow_to_f16(src: &VecVectorStore<f32>) -> VecVectorStore<f16> {
        let d = src.elem_stride();
        let mut out = VecVectorStore::with_capacity(d, src.len());
        let mut buf = vec![f16::ZERO; d];
        for v in src.iter() {
            buf.convert_from_f32_slice(v);
            out.push(&buf);
        }
        out
    }

    fn widen_to_f32(src: &VecVectorStore<f16>) -> VecVectorStore<f32> {
        let d = src.elem_stride();
        let mut out = VecVectorStore::with_capacity(d, src.len());
        let mut buf = vec![0.0f32; d];
        for v in src.iter() {
            v.convert_to_f32_slice(&mut buf);
            out.push(&buf);
        }
        out
    }

    #[test]
    fn f16_matches_widened_f32_across_variants() {
        let mut data_rng = Xoshiro256PlusPlus::seed_from_u64(31415);
        // Use a non-SIMD-aligned dimensionality (21) to also exercise SIMD tail handling.
        let raw_f32 = make_isotropic_gaussian(1_200, 21, &mut data_rng);
        let data_f16 = narrow_to_f16(&raw_f32);
        let data_f32 = widen_to_f32(&data_f16);

        let configs = [
            (InitializationMethod::Random, FinalizationStrategy::None),
            (
                InitializationMethod::Random,
                FinalizationStrategy::LastEpochMean,
            ),
            (
                InitializationMethod::Random,
                FinalizationStrategy::SlowEma {
                    speed_multiplier: 0.5,
                },
            ),
            (
                InitializationMethod::KMeansPlusPlus,
                FinalizationStrategy::LastEpochMean,
            ),
        ];

        for (initialization, finalization) in configs {
            let params = EMeansParams {
                epochs: 3,
                initialization,
                finalization,
                ..EMeansParams::default()
            };
            let mut rng_f16 = Xoshiro256PlusPlus::seed_from_u64(4242);
            let mut rng_f32 = Xoshiro256PlusPlus::seed_from_u64(4242);
            let c_f16 = emeans(&data_f16, 12, &params, &mut rng_f16, |_| {});
            let c_f32 = emeans(&data_f32, 12, &params, &mut rng_f32, |_| {});

            assert_eq!(c_f16.len(), c_f32.len());
            for c in c_f16.iter() {
                assert!(c.iter().all(|v| v.is_finite()));
            }
            let mse_f16 = compute_mse(&data_f32, &c_f16);
            let mse_f32 = compute_mse(&data_f32, &c_f32);
            assert_relative_eq!(mse_f16, mse_f32, max_relative = 1e-4, epsilon = 1e-4);
        }
    }

    #[test]
    fn f16_edge_cases_k_equals_1_and_k_equals_n() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(9001);
        let raw = make_isotropic_gaussian(53, 11, &mut rng);
        let data_f16 = narrow_to_f16(&raw);
        let data_f32 = widen_to_f32(&data_f16);

        // k == 1 with LastEpochMean (including remainder 53 % 16 = 5) matches exact mean.
        let params = EMeansParams {
            epochs: 2,
            batch_size: Some(16),
            finalization: FinalizationStrategy::LastEpochMean,
            ..EMeansParams::default()
        };
        let c1_f16 = emeans(
            &data_f16,
            1,
            &params,
            &mut Xoshiro256PlusPlus::seed_from_u64(1),
            |_| {},
        );
        let c1_f32 = emeans(
            &data_f32,
            1,
            &params,
            &mut Xoshiro256PlusPlus::seed_from_u64(1),
            |_| {},
        );
        assert_eq!(c1_f16.len(), 1);
        for dim in 0..11 {
            assert_relative_eq!(c1_f16[0][dim], c1_f32[0][dim], epsilon = 1e-6);
        }

        // k == n returns exact widened vectors with zero MSE.
        let cn = emeans(
            &data_f16,
            data_f16.len(),
            &EMeansParams::default(),
            &mut rng,
            |_| {},
        );
        assert_eq!(cn.len(), data_f16.len());
        assert_relative_eq!(compute_mse(&data_f32, &cn), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn f16_recovers_well_separated_clusters() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026);
        let k = 12;
        let d = 16;
        let (raw_f32, true_centers) = make_gaussian_mixture(3_000, d, k, 10.0, 0.2, &mut rng);
        let data_f16 = narrow_to_f16(&raw_f32);

        let params = EMeansParams {
            epochs: 4,
            initialization: InitializationMethod::KMeansPlusPlus,
            ..EMeansParams::default()
        };
        let centroids = emeans(&data_f16, k, &params, &mut rng, |_| {});
        assert_eq!(centroids.len(), k);

        let l2_dist = EuclideanDistance::get();
        let mut matched = vec![false; k];
        for tc in true_centers.iter() {
            let (best_j, best_dist) = centroids
                .iter()
                .enumerate()
                .map(|(j, c)| (j, l2_dist.distance_f32(tc, c)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            assert!(
                best_dist < 0.25,
                "true center not accurately recovered from f16 input: min squared dist = {best_dist}"
            );
            assert!(
                !matched[best_j],
                "two true centers collapsed to same centroid"
            );
            matched[best_j] = true;
        }
    }

    #[test]
    fn emits_status_updates() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(17);
        let data = make_isotropic_gaussian(100, 8, &mut rng);
        let params = EMeansParams {
            epochs: 2,
            batch_size: Some(30), // 3 batches/epoch + 10 remainder in last epoch
            ..EMeansParams::default()
        };

        let mut messages = Vec::new();
        let _ = emeans(&data, 4, &params, &mut rng, |msg| messages.push(msg));

        // 1 init + 2*3 batches + 1 remainder finalization + 1 completion summary = 9 updates.
        assert_eq!(messages.len(), 9);
        assert!(messages[0].contains("initializing"));
        assert!(messages[1].contains("epoch 1/2 batch 1/3"));
        assert!(messages[6].contains("epoch 2/2 batch 3/3"));
        assert!(messages[7].contains("finalizing"));
        assert!(messages[8].contains("computed 4 centers from 100 vectors"));
    }
}
