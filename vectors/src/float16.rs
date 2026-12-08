#[cfg(target_arch = "aarch64")]
mod aarch64;
mod scalar;
#[cfg(target_arch = "x86_64")]
mod x86_64;

use std::{borrow::Cow, sync::OnceLock};

use half::f16;

use crate::{F16VectorDistance, F32VectorCoder, QueryVectorDistance, VectorDistance};

#[derive(Debug, Copy, Clone)]
enum Kernel {
    Scalar,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    AvxF16c,
}

impl Default for Kernel {
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn default() -> Self {
        Kernel::Scalar
    }

    #[cfg(target_arch = "aarch64")]
    fn default() -> Self {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            Kernel::Neon
        } else {
            Kernel::Scalar
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn default() -> Self {
        use std::arch::is_x86_feature_detected as feature;
        if feature!("avx") && feature!("f16c") {
            Kernel::AvxF16c
        } else {
            Kernel::Scalar
        }
    }
}

/// Smallest f32 magnitude that rounds to infinity when converted to f16 (halfway between
/// `f16::MAX` = 65504 and 65536; ties round to even, which is the infinity encoding).
const F16_OVERFLOW_THRESHOLD: f32 = 65520.0;

/// Panic if any component of `vector` is non-finite or would overflow to infinity as an f16.
#[inline]
#[track_caller]
pub(crate) fn assert_f16_representable(vector: &[f32]) {
    if let Some(index) = vector
        .iter()
        .position(|v| v.is_nan() || v.abs() >= F16_OVERFLOW_THRESHOLD)
    {
        panic!(
            "vector component at index {index} is not representable as f16: {}",
            vector[index]
        );
    }
}

#[derive(Debug, Copy, Clone)]
pub struct VectorCoder {
    dimensions: usize,
    kernel: Kernel,
}

impl VectorCoder {
    pub fn new(dimensions: usize) -> Self {
        Self {
            dimensions,
            kernel: Kernel::default(),
        }
    }

    fn convert_and_encode(&self, vector: &[f32], scale: Option<f32>, out: &mut [u8]) {
        match self.kernel {
            Kernel::Scalar => scalar::serialize_f16(vector, scale, out),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { aarch64::serialize_f16(vector, scale, out) },
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxF16c => unsafe { x86_64::serialize_f16(vector, scale, out) },
        }
    }
}

impl F32VectorCoder for VectorCoder {
    fn encode_to(&self, vector: &[f32], out: &mut [u8]) {
        assert_eq!(vector.len(), self.dimensions);
        assert_eq!(out.len(), self.byte_len());
        assert_f16_representable(vector);
        self.convert_and_encode(vector, None, out);
    }

    fn byte_len(&self) -> usize {
        self.dimensions * std::mem::size_of::<f16>()
    }

    fn decode_to(&self, encoded: &[u8], out: &mut [f32]) {
        assert_eq!(encoded.len(), self.byte_len());
        assert_eq!(out.len(), self.dimensions);
        match self.kernel {
            Kernel::Scalar => scalar::deserialize_f16(encoded, out),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { aarch64::deserialize_f16(encoded, out) },
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxF16c => unsafe { x86_64::deserialize_f16(encoded, out) },
        }
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }
}

static DOT_DIST: OnceLock<DotProductDistance> = OnceLock::new();

#[derive(Debug, Copy, Clone, Default)]
pub struct DotProductDistance(Kernel);

impl DotProductDistance {
    /// Returns a static instance of dot product distance.
    pub fn get() -> &'static DotProductDistance {
        DOT_DIST.get_or_init(DotProductDistance::default)
    }

    fn dot(&self, a: &[u8], b: &[u8]) -> f32 {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len() % std::mem::size_of::<f16>(), 0);
        match self.0 {
            Kernel::Scalar => scalar::dot_f16_f16(a, b),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { aarch64::dot_f16_f16(a, b) },
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxF16c => unsafe { x86_64::dot_f16_f16(a, b) },
        }
    }
}

impl VectorDistance for DotProductDistance {
    fn distance(&self, query: &[u8], doc: &[u8]) -> f64 {
        let dot = self.dot(query, doc) as f64;
        let d = (-dot + 1.0) / 2.0;
        crate::sanitize_distance(d, true)
    }
}

impl F16VectorDistance for DotProductDistance {
    fn distance_f16(&self, a: &[f16], b: &[f16]) -> f64 {
        let dot = self.dot(bytemuck::cast_slice(a), bytemuck::cast_slice(b)) as f64;
        let d = (-dot + 1.0) / 2.0;
        crate::sanitize_distance(d, true)
    }
}

#[derive(Debug, Clone)]
pub struct DotProductQueryDistance<'a>(Cow<'a, [f32]>, Kernel);

impl<'a> DotProductQueryDistance<'a> {
    pub fn new(query: Cow<'a, [f32]>) -> Self {
        Self(query, Kernel::default())
    }

    fn dot(&self, v: &[u8]) -> f32 {
        assert_eq!(v.len(), self.0.len() * std::mem::size_of::<f16>());
        match self.1 {
            Kernel::Scalar => scalar::dot_f32_f16(&self.0, v),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { aarch64::dot_f32_f16(&self.0, v) },
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxF16c => unsafe { x86_64::dot_f32_f16(&self.0, v) },
        }
    }
}

impl QueryVectorDistance for DotProductQueryDistance<'_> {
    fn distance(&self, vector: &[u8]) -> f64 {
        let dot = self.dot(vector) as f64;
        let d = (-dot + 1.0) / 2.0;
        crate::sanitize_distance(d, true)
    }
}

static L2_DIST: OnceLock<EuclideanDistance> = OnceLock::new();

#[derive(Debug, Copy, Clone, Default)]
pub struct EuclideanDistance(Kernel);

impl EuclideanDistance {
    /// Returns a static instance of euclidean distance.
    pub fn get() -> &'static EuclideanDistance {
        L2_DIST.get_or_init(EuclideanDistance::default)
    }

    fn l2(&self, a: &[u8], b: &[u8]) -> f32 {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len() % std::mem::size_of::<f16>(), 0);
        match self.0 {
            Kernel::Scalar => scalar::l2_f16_f16(a, b),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { aarch64::l2_f16_f16(a, b) },
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxF16c => unsafe { x86_64::l2_f16_f16(a, b) },
        }
    }

    /// Compute the squared euclidean (l2) distance between an `f32` vector and an `f16` vector.
    ///
    /// Input vectors must be the same length or this function may panic.
    pub fn distance_f32_f16(&self, a: &[f32], b: &[f16]) -> f64 {
        assert_eq!(a.len(), b.len());
        let b_bytes = bytemuck::cast_slice(b);
        let d = match self.0 {
            Kernel::Scalar => scalar::l2_f32_f16(a, b_bytes),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { aarch64::l2_f32_f16(a, b_bytes) },
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxF16c => unsafe { x86_64::l2_f32_f16(a, b_bytes) },
        } as f64;
        crate::sanitize_distance(d, false)
    }
}

impl VectorDistance for EuclideanDistance {
    fn distance(&self, query: &[u8], doc: &[u8]) -> f64 {
        let d = self.l2(query, doc) as f64;
        crate::sanitize_distance(d, false)
    }
}

impl F16VectorDistance for EuclideanDistance {
    fn distance_f16(&self, a: &[f16], b: &[f16]) -> f64 {
        let d = self.l2(bytemuck::cast_slice(a), bytemuck::cast_slice(b)) as f64;
        crate::sanitize_distance(d, false)
    }
}

#[derive(Debug, Clone)]
pub struct EuclideanQueryDistance<'a>(Cow<'a, [f32]>, Kernel);

impl<'a> EuclideanQueryDistance<'a> {
    pub fn new(query: Cow<'a, [f32]>) -> Self {
        Self(query, Kernel::default())
    }

    fn l2(&self, v: &[u8]) -> f32 {
        assert_eq!(v.len(), self.0.len() * std::mem::size_of::<f16>());
        match self.1 {
            Kernel::Scalar => scalar::l2_f32_f16(&self.0, v),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { aarch64::l2_f32_f16(&self.0, v) },
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxF16c => unsafe { x86_64::l2_f32_f16(&self.0, v) },
        }
    }
}

impl QueryVectorDistance for EuclideanQueryDistance<'_> {
    fn distance(&self, vector: &[u8]) -> f64 {
        let d: f64 = self.l2(vector).into();
        crate::sanitize_distance(d, false)
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use approx::assert_relative_eq;
    use half::{f16, slice::HalfFloatSliceExt};

    use super::{EuclideanDistance, EuclideanQueryDistance};
    use crate::{F32VectorDistance, QueryVectorDistance, float32};

    #[test]
    fn distance_f32_f16_matches_query_and_f32_distance() {
        let f16_dist = EuclideanDistance::get();
        let f32_dist = float32::EuclideanDistance::get();
        for dim in [1, 3, 4, 7, 8, 15, 16, 21, 32, 67] {
            let a: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.37).sin()).collect();
            let b_f16: Vec<f16> = (0..dim)
                .map(|i| f16::from_f32((i as f32 * 0.53).cos()))
                .collect();
            let b_f32 = b_f16.to_f32_vec();

            let direct = f16_dist.distance_f32_f16(&a, &b_f16);
            let via_query = EuclideanQueryDistance::new(Cow::Borrowed(&a))
                .distance(bytemuck::cast_slice(&b_f16));
            let via_f32 = f32_dist.distance_f32(&a, &b_f32);

            assert_relative_eq!(direct, via_query, epsilon = 1e-12);
            assert_relative_eq!(direct, via_f32, max_relative = 1e-5, epsilon = 1e-5);
        }
    }
}
