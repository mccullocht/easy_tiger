//! Locally adaptive Vector Quantization (LVQ): https://arxiv.org/pdf/2304.04759
//!
//! This has been modified in the same way as Optimized Scalar Quantization in Lucene where the
//! lower and upper bounds are selected by a grid search over the vector taking into account
//! anisotropic loss instead of simply taking min/max values. This grid search is more important
//! at lower bit rates; at 8 bits the search is skipped and the min/max interval is used.

#[cfg(target_arch = "aarch64")]
mod aarch64;
mod scalar;
#[cfg(test)]
mod test;
#[cfg(target_arch = "x86_64")]
mod x86_64;

use std::{
    borrow::Cow,
    ops::{Add, AddAssign},
};

use half::f16;

use crate::{
    EstimatedDistance, F32VectorCoder, QueryVectorDistance, VectorDistance, VectorSimilarity,
    packing,
};

const SUPPORTED_PRIMARY_BITS: [usize; 4] = [1, 2, 4, 8];

const fn is_supported_bits(bits: usize, allowed: &[usize]) -> bool {
    let mut i = 0;
    while i < allowed.len() {
        if bits == allowed[i] {
            return true;
        }
        i += 1;
    }
    false
}

const fn check_primary_bits(bits: usize) {
    assert!(is_supported_bits(bits, &SUPPORTED_PRIMARY_BITS));
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Kernel {
    Scalar,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Kernel {
    const CANDIDATES: &'static [Self] = &[
        #[cfg(target_arch = "aarch64")]
        Self::Neon,
        #[cfg(target_arch = "x86_64")]
        Self::Avx512,
        Self::Scalar,
    ];

    /// Returns true if the specificed kernel is available for use on this cost.
    fn is_available(&self) -> bool {
        match self {
            #[cfg(target_arch = "aarch64")]
            Self::Neon => std::arch::is_aarch64_feature_detected!("dotprod"),
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => {
                use std::arch::is_x86_feature_detected as feature;
                feature!("avx2")
                    && feature!("fma")
                    && feature!("avx512f")
                    && feature!("avx512dq")
                    && feature!("avx512bw")
                    && feature!("avx512vl")
                    && feature!("avx512vpopcntdq")
                    && feature!("avx512vnni")
            }
            Self::Scalar => true,
        }
    }

    /// Return all of the non-Scalar Kernels that are available on this host.
    #[cfg(test)]
    fn accelerated() -> impl Iterator<Item = Self> {
        Self::CANDIDATES
            .iter()
            .copied()
            .filter(|&k| k.is_available() && k != Self::Scalar)
    }
}

impl Default for Kernel {
    fn default() -> Self {
        Self::CANDIDATES
            .iter()
            .copied()
            .find(Self::is_available)
            .expect("Scalar is always available")
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct VectorStats {
    min: f32,
    max: f32,
    mean: f32,
    std_dev: f32,
    l2_norm_sq: f32,
}

impl VectorStats {
    fn new(k: Kernel, value: &[f32]) -> Self {
        if value.is_empty() {
            return VectorStats {
                l2_norm_sq: 1.0,
                ..Default::default()
            };
        }

        match k {
            Kernel::Scalar => scalar::compute_vector_stats(value),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => aarch64::compute_vector_stats(value),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe { x86_64::compute_vector_stats_avx512(value) },
        }
    }

    /// Compute only `min`, `max`, and `l2_norm_sq`, leaving `mean` and `std_dev` zeroed.
    /// Used when interval optimization is skipped (e.g. 8-bit quantization).
    fn basic(k: Kernel, value: &[f32]) -> Self {
        if value.is_empty() {
            return VectorStats {
                l2_norm_sq: 1.0,
                ..Default::default()
            };
        }

        match k {
            Kernel::Scalar => scalar::compute_basic_vector_stats(value),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => aarch64::compute_basic_vector_stats(value),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe { x86_64::compute_basic_vector_stats_avx512(value) },
        }
    }
}

fn optimize_interval(k: Kernel, vector: &[f32], stats: &VectorStats, bits: usize) -> (f32, f32) {
    // The optimization routine divides by the input range in several places and its `clamp(min, max)`
    // calls panic when `min > max`, so only enter it with a strictly positive, finite range. A
    // zero-range interval collapses to a point; every component then quantizes to the same code and
    // `VectorEncodeTerms`/`VectorDecodeTerms` guard the resulting zero delta.
    if stats.min >= stats.max {
        let bound = f16::from_f32(stats.min).to_f32();
        return (bound, bound);
    }
    if bits >= 8 {
        // At 8 bits the optimized interval barely improves on min/max but is expensive to compute,
        // and interval optimization makes encoding unstable across round trips. Round the bounds to
        // f16 and settle to a fixed point so the decoded min/max always round back to the same f16
        // bounds (needed on narrow-range vectors where `delta < ULP_f16`).
        let levels = ((1 << bits) - 1) as f32;
        let mut lower = f16::from_f32(stats.min).to_f32();
        let mut upper = f16::from_f32(stats.max).to_f32();
        while upper > lower {
            let range = upper - lower;
            let delta_inv = levels / range;
            let q_min = ((stats.min.clamp(lower, upper) - lower) * delta_inv).round();
            let q_max = ((stats.max.clamp(lower, upper) - lower) * delta_inv).round();
            if q_min == 0.0 && q_max == levels {
                break;
            }
            let delta = range / levels;
            let next_lower = f16::from_f32(q_min.mul_add(delta, lower)).to_f32();
            let next_upper = f16::from_f32(q_max.mul_add(delta, lower)).to_f32();
            if next_lower == lower && next_upper == upper {
                break;
            }
            lower = next_lower;
            upper = next_upper;
        }
        return (lower, upper);
    }
    let (lower, upper) = match k {
        Kernel::Scalar => scalar::optimize_interval_scalar(vector, stats, bits),
        #[cfg(target_arch = "aarch64")]
        Kernel::Neon => aarch64::optimize_interval_neon(vector, stats, bits),
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => unsafe { x86_64::optimize_interval_avx512(vector, stats, bits) },
    };
    // The interval bounds are stored as f16, so round them here to keep the values used to
    // quantize the vector consistent with the values a caller sees when decoding it.
    (f16::from_f32(lower).to_f32(), f16::from_f32(upper).to_f32())
}

/// Transform the unnormalized dot product of two vectors into an appropriate distance for the
/// similarity function.
fn distance_from_dot_unnormalized(
    similarity: VectorSimilarity,
    dot_unnormalized: f32,
    l2_norms_sq: (f32, f32),
) -> f32 {
    let l2_dist = l2_norms_sq.0 + l2_norms_sq.1 - (2.0 * dot_unnormalized);
    let d = match similarity {
        VectorSimilarity::Euclidean => l2_dist.max(0.0),
        // Normalize angular distance into a value in [0,1] where lower is closer.
        VectorSimilarity::Dot => (0.25 * l2_dist).clamp(0.0, 1.0),
    };
    crate::sanitize_distance(d as f64, similarity.angular()) as f32
}

#[derive(Debug, Copy, Clone)]
struct ErrorBoundTerms {
    l2_norm: f32,
    perpendicular_error_term: f32,
    mult: f32,
}

impl ErrorBoundTerms {
    fn from_header(header: &PrimaryVectorHeader, dim: usize, similarity: VectorSimilarity) -> Self {
        let mult = match similarity {
            VectorSimilarity::Dot => 0.5,
            VectorSimilarity::Euclidean => 2.0,
        } / ((dim.max(2) - 1) as f32).sqrt();
        Self {
            l2_norm: header.l2_norm,
            perpendicular_error_term: header.perpendicular_error_term,
            mult,
        }
    }

    fn error_bound<const B: usize>(&self, vector: &TurboPrimaryVector<B>) -> f32 {
        let query_error = self.perpendicular_error_term * vector.l2_norm;
        let doc_error = vector.perpendicular_error_term * self.l2_norm;
        let bound = (query_error.powi(2) + doc_error.powi(2)).sqrt() * self.mult;
        if bound.is_finite() {
            bound.max(0.0)
        } else {
            0.0
        }
    }
}

/// Header for an LVQ primary vector.
///
/// Along with the bit configuration this carries enough metadata to transform a quantized vector
/// value stream back to an f32 representation or compute angular or l2 distance from another
/// vector.
#[derive(Debug, Copy, Clone, PartialEq)]
#[repr(C)]
struct PrimaryVectorHeader {
    /// L2 norm (magnitude) of the (possibly centered) vector.
    /// This is used to compute euclidean and angular distance and the statistical bound on
    /// estimated distance. For angular similarity this is the norm of the centered unit vector.
    l2_norm: f32,
    /// The L2 norm of the residual vector (v - dequantize(quantize(v))).
    /// This term can be used to compute a statistical bound on the estimated distance.
    perpendicular_error_term: f32,
    /// Parallel error -- the projection of the vector onto the quantized residual divided by the
    /// squared l2 norm.
    ///
    /// Interval optimization minimizes this term so it is typically small.
    parallel_error_term: f32,
    /// Lower interval bound used for quantization, no smaller than the minimum component value.
    /// This is used to correct the uint dot product to an f32 dot product.
    lower: f32,
    /// Upper interval bound used for quantization, no larger than the maximum component value.
    /// This is used to correct the uint dot product to an f32 dot product.
    upper: f32,
    /// Sum of all the quantized components of the vector. This is used to correct the uint dot
    /// product to an f32 dot product.
    component_sum: u32,
}

impl PrimaryVectorHeader {
    /// Length of the encoded header in bytes.
    ///
    /// Stores 6 values -- 4 16-bit values and 2 32-bit values.
    /// * l2_norm (f32)
    /// * component_sum (u32)
    /// * perpendicular_error_term (f16)
    /// * parallel_error_term (f16)
    /// * lower (f16)
    /// * upper (f16)
    ///
    /// The first term is stored as 32 bits as it is combined directly into the final distance.
    const LEN: usize =
        std::mem::size_of::<f32>() + std::mem::size_of::<u32>() + std::mem::size_of::<f16>() * 4;

    fn new(stats: VectorStats) -> Self {
        Self {
            l2_norm: stats.l2_norm_sq.sqrt(),
            component_sum: 0,
            perpendicular_error_term: 0.0,
            parallel_error_term: 0.0,
            lower: stats.min,
            upper: stats.max,
        }
    }

    #[inline]
    fn split_output_buf(buf: &mut [u8]) -> Option<(&mut [u8], &mut [u8])> {
        buf.split_at_mut_checked(Self::LEN)
    }

    #[inline]
    fn serialize(&self, header_bytes: &mut [u8]) {
        // `deserialize` multiplies this ratio back by `l2_norm`, so a zero norm round-trips as 0.
        let perp_ratio = if self.l2_norm > 0.0 {
            self.perpendicular_error_term / self.l2_norm
        } else {
            0.0
        };
        let h16_values =
            [perp_ratio, self.parallel_error_term, self.lower, self.upper].map(f16::from_f32);
        // Persisting a non-finite header would permanently corrupt the index. Check the f16 values
        // that are actually stored, since a finite f32 can overflow when narrowed.
        assert!(
            self.l2_norm.is_finite() && h16_values.iter().all(|v| v.is_finite()),
            "non-finite LVQ header: {self:?}"
        );

        let h32 = header_bytes[..8].as_chunks_mut::<4>().0;
        h32[0] = self.l2_norm.to_le_bytes();
        h32[1] = self.component_sum.to_le_bytes();

        let h16 = header_bytes[8..16].as_chunks_mut::<2>().0;
        for (out, v) in h16.iter_mut().zip(h16_values) {
            *out = v.to_le_bytes();
        }
    }

    #[inline]
    fn deserialize(raw: &[u8]) -> Option<(Self, &[u8])> {
        let (header_bytes, vector_bytes) = raw.split_at_checked(Self::LEN)?;
        let h32 = header_bytes[..8].as_chunks::<4>().0;
        let h16 = header_bytes[8..16].as_chunks::<2>().0;
        let l2_norm = f32::from_le_bytes(h32[0]);
        Some((
            Self {
                l2_norm,
                component_sum: u32::from_le_bytes(h32[1]),
                perpendicular_error_term: f16::from_le_bytes(h16[0]).to_f32() * l2_norm,
                parallel_error_term: f16::from_le_bytes(h16[1]).to_f32(),
                lower: f16::from_le_bytes(h16[2]).to_f32(),
                upper: f16::from_le_bytes(h16[3]).to_f32(),
            },
            vector_bytes,
        ))
    }
}

#[derive(Default, Debug, Copy, Clone, PartialEq)]
struct QuantizationStats {
    /// Sum of all quantized primary components.
    primary_component_sum: u32,
    /// Squared error of the quantization residual.
    residual_error_sq: f32,
    /// The inner product of each vector component and it's primary quantization residual.
    residual_ip: f32,
}

impl QuantizationStats {
    fn add_component(self, cp: u32, v: f32, r: f32) -> Self {
        Self {
            primary_component_sum: self.primary_component_sum + cp,
            residual_error_sq: r.mul_add(r, self.residual_error_sq),
            residual_ip: v.mul_add(r, self.residual_ip),
        }
    }
}

impl Add<QuantizationStats> for QuantizationStats {
    type Output = Self;

    fn add(self, rhs: QuantizationStats) -> Self::Output {
        Self {
            primary_component_sum: self.primary_component_sum + rhs.primary_component_sum,
            residual_error_sq: self.residual_error_sq + rhs.residual_error_sq,
            residual_ip: self.residual_ip + rhs.residual_ip,
        }
    }
}

impl AddAssign<QuantizationStats> for QuantizationStats {
    fn add_assign(&mut self, rhs: QuantizationStats) {
        *self = *self + rhs;
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
struct VectorDecodeTerms {
    lower: f32,
    delta: f32,
    component_sum: u32,
    parallel_error_term: f32,
}

impl VectorDecodeTerms {
    fn from_primary<const B: usize>(header: PrimaryVectorHeader) -> Self {
        // Mirror the zero-range guard in `VectorEncodeTerms::from_primary`: a collapsed interval
        // decodes every component back to `lower`.
        let range = header.upper - header.lower;
        let delta = if range > 0.0 {
            range / ((1 << B) - 1) as f32
        } else {
            0.0
        };
        Self {
            lower: header.lower,
            delta,
            component_sum: header.component_sum,
            parallel_error_term: header.parallel_error_term,
        }
    }
}

const MINIMUM_MSE_GRID: [(f32, f32); 8] = [
    (-0.798, 0.798),
    (-1.493, 1.493),
    (-2.051, 2.051),
    (-2.514, 2.514),
    (-2.916, 2.916),
    (-3.278, 3.278),
    (-3.611, 3.611),
    (-3.922, 3.922),
];

const LAMBDA: f32 = 0.1;

#[derive(Debug, Copy, Clone, PartialEq)]
struct EncodedVector<'a> {
    terms: VectorDecodeTerms,
    data: &'a [u8],
}

impl<'a> EncodedVector<'a> {
    fn split_at(&self, i: usize) -> (Self, Self) {
        let (s, e) = self.data.split_at(i);
        (
            Self {
                terms: self.terms,
                data: s,
            },
            Self {
                terms: self.terms,
                data: e,
            },
        )
    }
}

/// Correct the dot product of two integer vectors using the stored vector terms.
fn correct_dot_uint(dot: u32, dim: usize, a: &VectorDecodeTerms, b: &VectorDecodeTerms) -> f32 {
    // Note that any dot value larger than (2 << 24) will be rounded when converted to f32 which can
    // cause vector comparisons a <-> b and b <-> a to return slightly different results. To prevent
    // this convert dot to f64 before including it in the correction.
    let fdot = (dot as f64 * (a.delta * b.delta) as f64
        + (a.component_sum as f32 * a.delta * b.lower
            + b.component_sum as f32 * b.delta * a.lower
            + a.lower * b.lower * dim as f32) as f64) as f32;
    fdot * (1.0 + a.parallel_error_term + b.parallel_error_term)
}

struct TurboPrimaryVector<'a, const B: usize> {
    rep: EncodedVector<'a>,
    l2_norm: f32,
    perpendicular_error_term: f32,
}

impl<'a, const B: usize> TurboPrimaryVector<'a, B> {
    fn new(data: &'a [u8]) -> Option<Self> {
        let (header, vector_bytes) = PrimaryVectorHeader::deserialize(data)?;
        Some(Self {
            rep: EncodedVector {
                terms: VectorDecodeTerms::from_primary::<B>(header),
                data: vector_bytes,
            },
            l2_norm: header.l2_norm,
            perpendicular_error_term: header.perpendicular_error_term,
        })
    }

    fn split_tail(&self, dim: usize) -> (usize, Self, Self) {
        let tail_dim = dim & !(packing::block_dim(B) - 1);
        let (headv, tailv) = self.rep.split_at(packing::byte_len(tail_dim, B));
        (
            tail_dim,
            Self {
                rep: headv,
                l2_norm: self.l2_norm,
                perpendicular_error_term: self.perpendicular_error_term,
            },
            Self {
                rep: tailv,
                l2_norm: self.l2_norm,
                perpendicular_error_term: self.perpendicular_error_term,
            },
        )
    }
}

#[derive(Debug)]
pub struct TurboPrimaryCoder<const B: usize> {
    k: Kernel,
    dimensions: usize,
}

impl<const B: usize> TurboPrimaryCoder<B> {
    const B_CHECK: () = { check_primary_bits(B) };

    /// Quantization is similarity-agnostic and does not center; callers apply any normalization or
    /// centering up front (see [`crate::prepare_vector`]).
    pub fn new(dimensions: usize) -> Self {
        #[allow(clippy::let_unit_value)]
        let _ = Self::B_CHECK;
        Self {
            k: Kernel::default(),
            dimensions,
        }
    }

    #[cfg(test)]
    fn with_kernel(k: Kernel, dimensions: usize) -> Self {
        assert!(k.is_available(), "{k:?}");
        #[allow(clippy::let_unit_value)]
        let _ = Self::B_CHECK;
        Self { k, dimensions }
    }

    pub(crate) const fn encoded_byte_len(dimensions: usize) -> usize {
        PrimaryVectorHeader::LEN + packing::byte_len(dimensions, B)
    }

    fn encode_parts(k: Kernel, vector: &[f32]) -> (PrimaryVectorHeader, Vec<u8>) {
        let mut out = vec![0u8; packing::byte_len(vector.len(), B)];
        let header = Self::encode_parts_to(k, vector, &mut out);
        (header, out)
    }

    fn encode_parts_to(k: Kernel, vector: &[f32], out: &mut [u8]) -> PrimaryVectorHeader {
        crate::assert_finite_vector(vector);
        let stats = if B >= 8 {
            VectorStats::basic(k, vector)
        } else {
            VectorStats::new(k, vector)
        };
        // The quantization interval is stored as f16 so the component range must fit in f16.
        assert!(
            f16::from_f32(stats.min).is_finite() && f16::from_f32(stats.max).is_finite(),
            "vector component range [{}, {}] is not representable as f16",
            stats.min,
            stats.max
        );
        let mut header = PrimaryVectorHeader::new(stats);
        (header.lower, header.upper) = optimize_interval(k, vector, &stats, B);

        let terms = VectorEncodeTerms::from_primary::<B>(&header);
        let quant_stats = match k {
            Kernel::Scalar => scalar::primary_quantize_and_pack::<B>(vector, terms, out),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => aarch64::primary_quantize_and_pack::<B>(vector, terms, out),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe {
                x86_64::primary_quantize_and_pack_avx512::<B>(vector, terms, out)
            },
        };
        header.component_sum = quant_stats.primary_component_sum;
        // A zero-norm (zero) vector has no error terms; guard the division and the sqrt domain
        // (fp cancellation can also drive `perp_error_sq` slightly negative for finite inputs).
        let inv_norm_sq = if stats.l2_norm_sq > 0.0 {
            stats.l2_norm_sq.recip()
        } else {
            0.0
        };
        let perp_error_sq = (quant_stats.residual_error_sq
            - quant_stats.residual_ip.powi(2) * inv_norm_sq)
            .max(0.0);
        header.perpendicular_error_term = perp_error_sq.sqrt();
        header.parallel_error_term = quant_stats.residual_ip * inv_norm_sq;

        // The only way a finite input reaches a non-finite header is a magnitude that overflows f32
        // when squared/summed; that vector cannot be quantized.
        assert!(
            header.l2_norm.is_finite()
                && header.lower.is_finite()
                && header.upper.is_finite()
                && header.perpendicular_error_term.is_finite()
                && header.parallel_error_term.is_finite(),
            "vector magnitude is not finite: {header:?}"
        );

        header
    }
}

fn encode_i8_parts_to(
    k: Kernel,
    similarity: VectorSimilarity,
    vector: &[i8],
    out: &mut [u8],
) -> PrimaryVectorHeader {
    assert_eq!(vector.len(), out.len());
    if vector.is_empty() {
        return PrimaryVectorHeader {
            l2_norm: 1.0,
            perpendicular_error_term: 0.0,
            parallel_error_term: 0.0,
            lower: 0.0,
            upper: 0.0,
            component_sum: 0,
        };
    }

    let (component_sum, l2_norm_sq) = match k {
        Kernel::Scalar => scalar::encode_i8_bytes(vector, out),
        #[cfg(target_arch = "aarch64")]
        Kernel::Neon => aarch64::encode_i8_bytes(vector, out),
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => unsafe { x86_64::encode_i8_bytes_avx512(vector, out) },
    };

    match similarity {
        VectorSimilarity::Euclidean => PrimaryVectorHeader {
            l2_norm: (l2_norm_sq as f64).sqrt() as f32,
            perpendicular_error_term: 0.0,
            parallel_error_term: 0.0,
            lower: -128.0,
            upper: 127.0,
            component_sum,
        },
        VectorSimilarity::Dot if l2_norm_sq == 0 => PrimaryVectorHeader {
            l2_norm: 0.0,
            perpendicular_error_term: 0.0,
            parallel_error_term: 0.0,
            lower: -128.0,
            upper: 127.0,
            component_sum,
        },
        VectorSimilarity::Dot => {
            let norm = (l2_norm_sq as f64).sqrt();
            let lower = f16::from_f64(-128.0 / norm).to_f32();
            let upper = f16::from_f64(127.0 / norm).to_f32();
            let range = upper - lower;
            let delta = if range > 0.0 {
                (range / 255.0) as f64
            } else {
                0.0
            };
            // Unit-normalized component is v_i = x_i / norm; decoded value is
            // lower + delta * (x_i + 128) = delta * x_i + (lower + 128 * delta).
            // Residual r_i = v_i - decoded_i = a * x_i + b, so residual inner product and squared
            // residual norm follow in O(1) from sum(x_i) and sum(x_i^2) = norm^2.
            let d = vector.len() as f64;
            let sum_x = (component_sum as i64 - 128 * vector.len() as i64) as f64;
            let sum_x_sq = l2_norm_sq as f64;
            let a = norm.recip() - delta;
            let b = -(lower as f64 + 128.0 * delta);
            let residual_ip = a * norm + (b / norm) * sum_x;
            let residual_error_sq = a * a * sum_x_sq + 2.0 * a * b * sum_x + b * b * d;
            let perp_error_sq = (residual_error_sq - residual_ip * residual_ip).max(0.0);

            PrimaryVectorHeader {
                l2_norm: 1.0,
                perpendicular_error_term: perp_error_sq.sqrt() as f32,
                parallel_error_term: residual_ip as f32,
                lower,
                upper,
                component_sum,
            }
        }
    }
}

pub(crate) fn encode_i8(vector: &[i8], similarity: VectorSimilarity) -> Vec<u8> {
    encode_i8_with_kernel(Kernel::default(), vector, similarity)
}

fn encode_i8_with_kernel(k: Kernel, vector: &[i8], similarity: VectorSimilarity) -> Vec<u8> {
    let mut out = vec![0u8; PrimaryVectorHeader::LEN + vector.len()];
    let (header_bytes, vector_bytes) = PrimaryVectorHeader::split_output_buf(&mut out).unwrap();
    let header = encode_i8_parts_to(k, similarity, vector, vector_bytes);
    header.serialize(header_bytes);
    out
}

impl<const B: usize> F32VectorCoder for TurboPrimaryCoder<B> {
    fn encode_to(&self, vector: &[f32], out: &mut [u8]) {
        assert_eq!(vector.len(), self.dimensions);
        assert_eq!(out.len(), self.byte_len());
        let (header_bytes, vector_bytes) = PrimaryVectorHeader::split_output_buf(out).unwrap();
        let header = Self::encode_parts_to(self.k, vector, vector_bytes);
        header.serialize(header_bytes);
    }

    fn byte_len(&self) -> usize {
        Self::encoded_byte_len(self.dimensions)
    }

    fn decode_to(&self, vector: &[u8], out: &mut [f32]) {
        assert_eq!(vector.len(), self.byte_len());
        assert_eq!(out.len(), self.dimensions);
        let vector = TurboPrimaryVector::<B>::new(vector).expect("valid primary vector");
        match self.k {
            Kernel::Scalar => scalar::primary_decode::<B>(vector, out),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => aarch64::primary_decode::<B>(vector, out),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe { x86_64::primary_decode_avx512::<B>(vector, out) },
        };
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TurboPrimaryDistance<const B: usize> {
    similarity: VectorSimilarity,
    dimensions: usize,
    inst: Kernel,
}

impl<const B: usize> TurboPrimaryDistance<B> {
    pub fn new(similarity: VectorSimilarity, dimensions: usize) -> Self {
        Self {
            similarity,
            dimensions,
            inst: Kernel::default(),
        }
    }

    #[inline]
    fn byte_len(&self) -> usize {
        TurboPrimaryCoder::<B>::encoded_byte_len(self.dimensions)
    }

    #[inline(always)]
    fn distance_internal(&self, query: &TurboPrimaryVector<B>, doc: &[u8]) -> f64 {
        assert_eq!(doc.len(), self.byte_len());
        let doc = TurboPrimaryVector::<B>::new(doc).unwrap();
        let uint_dot = match self.inst {
            Kernel::Scalar => scalar::dot_u8::<B>(query.rep.data, doc.rep.data),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => aarch64::dot_u8::<B>(query.rep.data, doc.rep.data),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe { x86_64::dot_u8_avx512::<B>(query.rep.data, doc.rep.data) },
        };
        let dot = correct_dot_uint(uint_dot, self.dimensions, &query.rep.terms, &doc.rep.terms);
        distance_from_dot_unnormalized(
            self.similarity,
            dot,
            (query.l2_norm.powi(2), doc.l2_norm.powi(2)),
        )
        .into()
    }
}

impl<const B: usize> VectorDistance for TurboPrimaryDistance<B> {
    fn distance(&self, query: &[u8], doc: &[u8]) -> f64 {
        assert_eq!(query.len(), self.byte_len());
        let query = TurboPrimaryVector::<B>::new(query).unwrap();
        self.distance_internal(&query, doc)
    }

    fn bulk_distance(&self, query: &[u8], docs: &[&[u8]], out: &mut [f64]) {
        assert_eq!(query.len(), self.byte_len());
        assert_eq!(docs.len(), out.len());
        let query = TurboPrimaryVector::<B>::new(query).unwrap();
        for (doc, out) in docs.iter().zip(out.iter_mut()) {
            *out = self.distance_internal(&query, doc);
        }
    }
}

const PRIMARY_QUERY_BITS: usize = 8;

#[derive(Debug, Clone)]
pub struct TurboPrimaryQueryDistance<const B: usize> {
    k: Kernel,
    similarity: VectorSimilarity,

    query: Vec<u8>,
    l2_norm_sq: f32,
    terms: VectorDecodeTerms,
    error_terms: ErrorBoundTerms,
}

impl<const B: usize> TurboPrimaryQueryDistance<B> {
    pub fn new(similarity: VectorSimilarity, query: Cow<'_, [f32]>) -> Self {
        let k = Kernel::default();
        let (header, query) =
            TurboPrimaryCoder::<PRIMARY_QUERY_BITS>::encode_parts(k, query.as_ref());
        Self::from_parts(k, similarity, header, query)
    }

    pub(crate) fn from_i8(similarity: VectorSimilarity, query: &[i8]) -> Self {
        let k = Kernel::default();
        let mut query_bytes = vec![0u8; query.len()];
        let header = encode_i8_parts_to(k, similarity, query, &mut query_bytes);
        Self::from_parts(k, similarity, header, query_bytes)
    }

    fn from_parts(
        k: Kernel,
        similarity: VectorSimilarity,
        header: PrimaryVectorHeader,
        query: Vec<u8>,
    ) -> Self {
        let terms = VectorDecodeTerms::from_primary::<PRIMARY_QUERY_BITS>(header);
        let error_terms = ErrorBoundTerms::from_header(&header, query.len(), similarity);

        Self {
            k,
            similarity,
            query,
            l2_norm_sq: header.l2_norm.powi(2),
            terms,
            error_terms,
        }
    }

    #[inline(always)]
    fn distance_internal_raw(&self, vector: &[u8]) -> f64 {
        assert_eq!(
            vector.len(),
            TurboPrimaryCoder::<B>::encoded_byte_len(self.query.len())
        );
        let vector = TurboPrimaryVector::<B>::new(vector).expect("valid primary vector");
        self.distance_internal(&vector)
    }

    #[inline(always)]
    fn distance_internal(&self, vector: &TurboPrimaryVector<B>) -> f64 {
        let uint8_dot = match self.k {
            Kernel::Scalar => scalar::primary_query8_dot_unnormalized::<B>(&self.query, vector),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => aarch64::primary_query8_dot_unnormalized::<B>(&self.query, vector),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe {
                x86_64::primary_query8_dot_unnormalized_avx512::<B>(&self.query, vector)
            },
        };
        let dot = correct_dot_uint(uint8_dot, self.query.len(), &self.terms, &vector.rep.terms);
        distance_from_dot_unnormalized(
            self.similarity,
            dot,
            (self.l2_norm_sq, vector.l2_norm.powi(2)),
        )
        .into()
    }
}

impl<const B: usize> QueryVectorDistance for TurboPrimaryQueryDistance<B> {
    fn distance(&self, vector: &[u8]) -> f64 {
        self.distance_internal_raw(vector)
    }

    fn bulk_distance(&self, vectors: &[&[u8]], out: &mut [f64]) {
        assert_eq!(vectors.len(), out.len());
        for (vector, out) in vectors.iter().zip(out.iter_mut()) {
            *out = self.distance_internal_raw(vector);
        }
    }

    // TODO: add tests for this. Right now it is not accurate enough to write good tests.
    fn estimated_distance(&self, vector: &[u8]) -> EstimatedDistance {
        assert_eq!(
            vector.len(),
            TurboPrimaryCoder::<B>::encoded_byte_len(self.query.len())
        );
        let vector = TurboPrimaryVector::<B>::new(vector).expect("valid primary vector");
        let distance = self.distance_internal(&vector);
        let error = self.error_terms.error_bound(&vector).into();
        EstimatedDistance { distance, error }
    }
}

/// Asymmetric distance for 1-bit document with a 4-bit query.
///
/// This trades some of the accuracy gain from asymmetric distance for speed. The query bitplane
/// is split so that the dot product can be computed entirely with popcount.
#[derive(Debug, Clone)]
pub struct TurboPrimaryQueryDistance1 {
    k: Kernel,
    similarity: VectorSimilarity,
    dimensions: usize,

    query: Vec<u8>,
    l2_norm_sq: f32,
    terms: VectorDecodeTerms,
    error_terms: ErrorBoundTerms,
}

impl TurboPrimaryQueryDistance1 {
    pub fn new(similarity: VectorSimilarity, query: Cow<'_, [f32]>) -> Self {
        let dimensions = query.len();
        let k = Kernel::default();
        let (header, query) = TurboPrimaryCoder::<4>::encode_parts(k, query.as_ref());
        let query = packing::bitplane_split4(&query);
        let terms = VectorDecodeTerms::from_primary::<4>(header);
        let error_terms = ErrorBoundTerms::from_header(&header, dimensions, similarity);

        Self {
            k,
            similarity,
            dimensions,
            query,
            l2_norm_sq: header.l2_norm.powi(2),
            terms,
            error_terms,
        }
    }

    #[inline(always)]
    fn distance_internal_raw(&self, vector: &[u8]) -> f64 {
        assert_eq!(
            vector.len(),
            TurboPrimaryCoder::<1>::encoded_byte_len(self.dimensions)
        );
        let vector = TurboPrimaryVector::<1>::new(vector).expect("valid primary vector");
        self.distance_internal(&vector)
    }

    #[inline(always)]
    fn distance_internal(&self, vector: &TurboPrimaryVector<1>) -> f64 {
        let uint8_dot = match self.k {
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => aarch64::query4_doc1_bitplane_dot(&self.query, vector.rep.data),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe {
                x86_64::query4_doc1_bitplane_dot_avx512(&self.query, vector.rep.data)
            },
            _ => scalar::query4_doc1_bitplane_dot(&self.query, vector.rep.data),
        };
        let dot = correct_dot_uint(uint8_dot, self.dimensions, &self.terms, &vector.rep.terms);
        distance_from_dot_unnormalized(
            self.similarity,
            dot,
            (self.l2_norm_sq, vector.l2_norm.powi(2)),
        )
        .into()
    }
}

impl QueryVectorDistance for TurboPrimaryQueryDistance1 {
    fn distance(&self, vector: &[u8]) -> f64 {
        self.distance_internal_raw(vector)
    }

    fn bulk_distance(&self, vectors: &[&[u8]], out: &mut [f64]) {
        assert_eq!(vectors.len(), out.len());
        for (vector, out) in vectors.iter().zip(out.iter_mut()) {
            *out = self.distance_internal_raw(vector);
        }
    }

    // TODO: add tests for this. Right now it is not accurate enough to write good tests.
    fn estimated_distance(&self, vector: &[u8]) -> EstimatedDistance {
        assert_eq!(
            vector.len(),
            TurboPrimaryCoder::<1>::encoded_byte_len(self.dimensions)
        );
        let vector = TurboPrimaryVector::<1>::new(vector).expect("valid primary vector");
        let distance = self.distance_internal(&vector);
        let error = self.error_terms.error_bound(&vector).into();
        EstimatedDistance { distance, error }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct VectorEncodeTerms {
    lower: f32,
    upper: f32,
    delta_inv: f32,
    delta: f32,
}

impl VectorEncodeTerms {
    fn from_primary<const B: usize>(primary: &PrimaryVectorHeader) -> Self {
        // A zero-range interval (zero or constant input vector) would make `delta_inv` infinite and
        // `0 * inf` NaN in the quantizer; collapse both to zero so every component encodes to code 0.
        let levels = ((1 << B) - 1) as f32;
        let range = primary.upper - primary.lower;
        let (delta, delta_inv) = if range > 0.0 {
            (range / levels, levels / range)
        } else {
            (0.0, 0.0)
        };
        Self {
            lower: primary.lower,
            upper: primary.upper,
            delta_inv,
            delta,
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn constant_vector_no_nan() {
        // Regression: constant, near-constant (components differing at the ulp), and zero vectors
        // must encode/decode and produce finite distances. These have a degenerate quantization
        // interval (min == max, or a range that f16 collapses to zero) which used to yield a zero
        // delta and NaN header terms -- reachable in SPANN rebalance via a zero residual/self-query.
        let v0 = [-0.02f32; 8];
        let v1 = [
            -0.0200001f32,
            -0.02,
            -0.0200001,
            -0.02,
            -0.0200001,
            -0.02,
            -0.0200001,
            -0.02,
        ];
        let zero = [0.0f32; 8];
        for v in [&v0[..], &v1[..], &zero[..]] {
            for bits in [1usize, 2, 4, 8] {
                let coding = match bits {
                    1 => crate::F32VectorCoding::TLVQ1,
                    2 => crate::F32VectorCoding::TLVQ2,
                    4 => crate::F32VectorCoding::TLVQ4,
                    _ => crate::F32VectorCoding::TLVQ8,
                };
                let coder = coding.coder();
                let mut bytes = vec![0u8; coder.byte_len(8)];
                coder.encode_to(v, &mut bytes);
                let mut out = vec![0f32; 8];
                coder.decode_to(&bytes, &mut out);
                for (i, x) in out.iter().enumerate() {
                    assert!(
                        x.is_finite(),
                        "TLVQ{bits} decode of {v:?} produced non-finite [{i}] = {x}"
                    );
                }
                let queries = [
                    vec![0.0f32; 8],
                    vec![
                        -0.965f32, -0.035, -0.965, -0.035, -0.965, -0.035, -0.965, -0.035,
                    ],
                ];
                for query in queries {
                    let label = format!("{query:?}");
                    let q =
                        coding.query_distance_asymmetric(crate::VectorSimilarity::Euclidean, query);
                    let d = q.distance(&bytes);
                    assert!(
                        d.is_finite(),
                        "TLVQ{bits}: distance from {label} to {v:?} is non-finite: {d}"
                    );
                }
            }
        }
    }
}
