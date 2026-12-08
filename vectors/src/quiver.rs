//! QuIVer two-bit training free quantization: https://arxiv.org/html/2605.02171v1

#[cfg(target_arch = "aarch64")]
mod aarch64;
mod scalar;
#[cfg(test)]
mod test;
#[cfg(target_arch = "x86_64")]
mod x86_64;

use crate::{F32VectorCoder, QueryVectorDistance};

/// Encapsulates operations that we may choose to accelerate using platform-specific intrinsics.
trait Kernel: Send + Sync {
    /// Compute `tau` parameter: the mean absolute value of every element in `v`.
    fn tau(&self, v: &[f32]) -> f32;

    /// Quantize `v` to `out` using `tau` to split the magnitude bit.
    /// Returns the sum of the weak values, sum of the strong values, and number of strong values.
    fn quantize(&self, v: &[f32], tau: f32, out: &mut [u8]) -> (f32, f32, u32);

    /// Compute the asymmetric distance between an i8 quantized query vector and a document vector
    /// packed using `TurboPacker<2>` where the magnitude bit represents `weak` or `strong`.
    fn asymmetric_distance(&self, q: &[i8], d: &[u8], weak: i8, strong: i8) -> i32;
}

struct Header {
    weak: f32,
    strong: f32,
    strong_count: u32,
}

impl Header {
    const LEN: usize = 12;

    fn split(data: &[u8]) -> ([u8; Self::LEN], &[u8]) {
        let (header, vector) = data.split_at(Self::LEN);
        (header.as_chunks::<{ Self::LEN }>().0[0], vector)
    }

    fn split_mut(data: &mut [u8]) -> (&mut [u8; Self::LEN], &mut [u8]) {
        let (header, vector) = data.split_at_mut(Self::LEN);
        (&mut header.as_chunks_mut::<{ Self::LEN }>().0[0], vector)
    }

    fn decode(raw: [u8; Self::LEN]) -> Self {
        let items = raw.as_ref().as_chunks::<4>().0;
        Self {
            weak: f32::from_le_bytes(items[0]),
            strong: f32::from_le_bytes(items[1]),
            strong_count: u32::from_le_bytes(items[2]),
        }
    }

    fn encode(&self, raw: &mut [u8; Self::LEN]) {
        assert!(
            self.weak.is_finite() && self.strong.is_finite(),
            "non-finite QuIVer header: weak={} strong={}",
            self.weak,
            self.strong
        );
        let items = raw.as_mut().as_chunks_mut::<4>().0;
        items[0] = self.weak.to_le_bytes();
        items[1] = self.strong.to_le_bytes();
        items[2] = self.strong_count.to_le_bytes();
    }

    fn split_and_decode(data: &[u8]) -> (Header, &[u8]) {
        let (h, v) = Self::split(data);
        (Self::decode(h), v)
    }
}

const fn encoded_byte_len(dimensions: usize) -> usize {
    dimensions.div_ceil(4) + Header::LEN
}

/// Coder for QuiVer format.
///
/// The stored encoding contains 2 bits for every dimension packed into bytes.
///
/// The vector begins with additional terms defined by the `Header` struct.
struct Coder<K: Kernel> {
    kernel: K,
    dimensions: usize,
}

impl<K: Kernel> F32VectorCoder for Coder<K> {
    fn encode_to(&self, vector: &[f32], out: &mut [u8]) {
        assert_eq!(vector.len(), self.dimensions);
        assert_eq!(out.len(), self.byte_len());
        crate::assert_finite_vector(vector);
        let tau = self.kernel.tau(vector);
        assert!(tau.is_finite(), "vector magnitude is not finite");

        let (header_bytes, vector_bytes) = Header::split_mut(out);
        let (weak_sum, strong_sum, strong_count) = self.kernel.quantize(vector, tau, vector_bytes);
        // A constant vector has every `|d| == tau`, so no component is strong (or, mirrored, all
        // are); guard both means against a 0/0 that would persist a NaN in the header.
        let weak_count = self.dimensions - strong_count as usize;
        let header = Header {
            weak: if weak_count > 0 {
                weak_sum / weak_count as f32
            } else {
                0.0
            },
            strong: if strong_count > 0 {
                strong_sum / strong_count as f32
            } else {
                0.0
            },
            strong_count,
        };
        header.encode(header_bytes);
    }

    fn byte_len(&self) -> usize {
        encoded_byte_len(self.dimensions)
    }

    fn decode_to(&self, encoded: &[u8], out: &mut [f32]) {
        assert_eq!(encoded.len(), self.byte_len());
        assert_eq!(out.len(), self.dimensions);
        let (header_bytes, vector_bytes) = Header::split(encoded);
        let header = Header::decode(header_bytes);
        let decode_table = [-header.weak, -header.strong, header.weak, header.strong];
        for (i, o) in crate::packing::TurboUnpacker::<2>::new(vector_bytes).zip(out.iter_mut()) {
            *o = decode_table[i as usize];
        }
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }
}

#[inline(always)]
fn quantize_i8(value: f32, scale: f32) -> i8 {
    (value * scale).round() as i8
}

struct QueryDistance<K: Kernel> {
    kernel: K,
    query: Vec<i8>,
    scale: f32,
    magnitude: i32,
}

impl<K: Kernel> QueryDistance<K> {
    pub fn new(kernel: K, query: &[f32]) -> Self {
        assert!(!query.is_empty(), "query vector is empty");
        crate::assert_finite_vector(query);
        // `fold(0.0, f32::max)` both replaces the panic-on-empty `unwrap()` and avoids
        // `total_cmp` ranking a stray NaN as the maximum. A zero query gives a zero scale.
        let max = query.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        let scale = if max > 0.0 { 127.0 / max } else { 0.0 };
        let query = query
            .iter()
            .map(|&d| quantize_i8(d, scale))
            .collect::<Vec<_>>();
        let magnitude = query.iter().map(|&d| d as i32 * d as i32).sum::<i32>();
        Self {
            kernel,
            query,
            scale,
            magnitude,
        }
    }
}

impl<K: Kernel> QueryVectorDistance for QueryDistance<K> {
    fn distance(&self, vector: &[u8]) -> f64 {
        assert_eq!(vector.len(), encoded_byte_len(self.query.len()));
        // Read strong/weak value and encode as i8
        let (header, vector) = Header::split_and_decode(vector);
        let strong = quantize_i8(header.strong, self.scale);
        let weak = quantize_i8(header.weak, self.scale);

        let raw_dist = self
            .kernel
            .asymmetric_distance(&self.query, vector, weak, strong);
        let doc_magnitude = (strong as i32 * strong as i32 * header.strong_count as i32)
            + (weak as i32 * weak as i32 * (self.query.len() as i32 - header.strong_count as i32));
        let distance_scale = (self.magnitude as f64 * doc_magnitude as f64).sqrt();

        // `distance_scale` is zero when the query or doc quantized to all zeros (zero vector).
        let d = if distance_scale > 0.0 {
            (raw_dist as f64 / distance_scale) * -0.5 + 0.5
        } else {
            0.5
        };
        crate::sanitize_distance(d, true)
    }
}

#[cfg(target_arch = "aarch64")]
use std::arch::is_aarch64_feature_detected as cpu_feature;
#[cfg(target_arch = "x86_64")]
use std::arch::is_x86_feature_detected as cpu_feature;

pub fn new_coder(dimensions: usize) -> Box<dyn F32VectorCoder> {
    #[cfg(target_arch = "aarch64")]
    if cpu_feature!("neon") {
        return Box::new(Coder {
            kernel: aarch64::Neon,
            dimensions,
        });
    }
    #[cfg(target_arch = "x86_64")]
    if cpu_feature!("avx512f") && cpu_feature!("avx512bw") && cpu_feature!("avx512vl") {
        return Box::new(Coder {
            kernel: x86_64::Avx512,
            dimensions,
        });
    }
    Box::new(Coder {
        kernel: scalar::Scalar,
        dimensions,
    })
}

#[cfg(test)]
pub(crate) fn new_scalar_coder(dimensions: usize) -> Box<dyn F32VectorCoder> {
    Box::new(Coder {
        kernel: scalar::Scalar,
        dimensions,
    })
}

pub fn new_asymmetric_distance(query: &[f32]) -> Box<dyn QueryVectorDistance> {
    #[cfg(target_arch = "aarch64")]
    if cpu_feature!("neon") && cpu_feature!("dotprod") {
        return Box::new(QueryDistance::new(aarch64::Neon, query));
    }
    #[cfg(target_arch = "x86_64")]
    if cpu_feature!("avx512f") && cpu_feature!("avx512vnni") && cpu_feature!("avx512bw") {
        return Box::new(QueryDistance::new(x86_64::Avx512, query));
    }
    Box::new(QueryDistance::new(scalar::Scalar, query))
}

#[cfg(test)]
pub(crate) fn new_scalar_asymmetric_distance(query: &[f32]) -> Box<dyn QueryVectorDistance> {
    Box::new(QueryDistance::new(scalar::Scalar, query))
}
