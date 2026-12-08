//! Implementation of RaBitQ vector quantizer.
//!   Base paper: https://arxiv.org/pdf/2405.12497
//!
//! One note is that this does not include rotation inline in the quantization transform.
//! Callers are expected to rotate the vectors if component distribution is not Gaussian, and
//! they are expected to rotate the center (or compute the mean from rotated vectors).

#[cfg(target_arch = "aarch64")]
mod aarch64;
mod scalar;
#[cfg(target_arch = "x86_64")]
mod x86_64;

use rand::{RngExt, SeedableRng};

use crate::{
    EstimatedDistance, F32VectorCoder, QueryVectorDistance, VectorSimilarity, float32,
    packing::TurboPacker,
};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum Kernel {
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

    fn is_available(&self) -> bool {
        match self {
            #[cfg(target_arch = "aarch64")]
            Self::Neon => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => {
                use std::arch::is_x86_feature_detected as cpu_feature;
                cpu_feature!("avx512f")
                    && cpu_feature!("avx512bw")
                    && cpu_feature!("avx512vpopcntdq")
            }
            Self::Scalar => true,
        }
    }
}

impl Kernel {
    /// Pack the sign bit of each component of `v` into `out` in turbo format (1 if negative).
    ///
    /// Returns the number of set bits (negative components).
    pub(crate) fn quantize_and_pack(self, v: &[f32], out: &mut [u8]) -> u32 {
        match self {
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => aarch64::neon::quantize_and_pack(v, out),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe { x86_64::avx512::quantize_and_pack(v, out) },
            Kernel::Scalar => scalar::quantize_and_pack(v, out),
        }
    }

    /// Decode turbo packed sign bits into `out`, where each component is `±magnitude`.
    pub(crate) fn decode(self, v: &[u8], magnitude: f32, out: &mut [f32]) {
        match self {
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => aarch64::neon::decode(v, magnitude, out),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe { x86_64::avx512::decode(v, magnitude, out) },
            Kernel::Scalar => scalar::decode(v, magnitude, out),
        }
    }

    fn l1_norm_scaled(self, v: &[f32], scale: f32) -> f32 {
        match self {
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => aarch64::neon::l1_norm_scaled(v, scale),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe { x86_64::avx512::l1_norm_scaled(v, scale) },
            Kernel::Scalar => scalar::l1_norm_scaled(v, scale),
        }
    }

    /// Unsigned inner product of a bitplane split 4-bit query and a 1-bit turbo packed doc.
    fn turbo_4x1_inner_product(self, query: &[u8], doc: &[u8]) -> u32 {
        match self {
            Kernel::Scalar => crate::kernels::scalar::turbo_4x1_inner_product(query, doc),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => crate::kernels::aarch64::neon::turbo_4x1_inner_product(query, doc),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe {
                crate::kernels::x86_64::avx512::turbo_4x1_inner_product(query, doc)
            },
        }
    }
}

impl Default for Kernel {
    fn default() -> Self {
        Self::CANDIDATES
            .iter()
            .copied()
            .find(Self::is_available)
            .expect("scalar is always available")
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Default)]
struct Header {
    /// L2 norm of the original vector after centering.
    l2_norm: f32,
    /// Inner product of the quantized vector and normalized original vector.
    correction_term: f32,
    /// Sum of all of the component bits.
    component_sum: u32,
}

impl Header {
    const LEN: usize = 12;

    fn split_mut(bytes: &mut [u8]) -> (&mut [u8; Self::LEN], &mut [u8]) {
        let (hbytes, vbytes) = bytes.split_at_mut(Self::LEN);
        (&mut hbytes.as_chunks_mut::<{ Self::LEN }>().0[0], vbytes)
    }

    fn encode(&self, out: &mut [u8; Self::LEN]) {
        assert!(
            self.l2_norm.is_finite() && self.correction_term.is_finite(),
            "non-finite RaBitQ header: {self:?}"
        );
        let parts = out.as_chunks_mut::<4>().0;
        parts[0] = self.l2_norm.to_le_bytes();
        parts[1] = self.correction_term.to_le_bytes();
        parts[2] = self.component_sum.to_le_bytes();
    }

    fn decode(raw: &[u8]) -> (Header, &[u8]) {
        let (hbytes, vbytes) = raw.split_at(Self::LEN);
        let parts = hbytes.as_chunks::<4>().0;
        (
            Header {
                l2_norm: f32::from_le_bytes(parts[0]),
                correction_term: f32::from_le_bytes(parts[1]),
                component_sum: u32::from_le_bytes(parts[2]),
            },
            vbytes,
        )
    }
}

#[derive(Debug, Clone)]
pub struct Coder {
    kernel: Kernel,
    dimensions: usize,
    decode_magnitude: f32,
}

impl Coder {
    pub fn new(dimensions: usize) -> Self {
        Self {
            kernel: Kernel::default(),
            dimensions,
            decode_magnitude: if dimensions > 0 {
                1.0 / (dimensions as f32).sqrt()
            } else {
                0.0
            },
        }
    }

    const fn encoded_byte_len(dimensions: usize) -> usize {
        Header::LEN + dimensions.div_ceil(8)
    }
}

impl F32VectorCoder for Coder {
    fn encode_to(&self, vector: &[f32], out: &mut [u8]) {
        assert_eq!(vector.len(), self.dimensions);
        assert_eq!(out.len(), self.byte_len());
        crate::assert_finite_vector(vector);
        let l2_norm = float32::l2_norm(vector);
        assert!(l2_norm.is_finite(), "vector magnitude is not finite");
        let mut header = Header {
            l2_norm,
            ..Default::default()
        };
        // A zero vector has no meaningful direction; a zero scale yields a
        // zero correction term rather than `sum(0 * inf) = NaN`.
        let inv_norm = if l2_norm > 0.0 { l2_norm.recip() } else { 0.0 };
        header.correction_term = self.kernel.l1_norm_scaled(vector, inv_norm);

        let (hbytes, vbytes) = Header::split_mut(out);
        header.component_sum = self.kernel.quantize_and_pack(vector, vbytes);
        header.encode(hbytes);
    }

    fn byte_len(&self) -> usize {
        Self::encoded_byte_len(self.dimensions)
    }

    fn decode_to(&self, encoded: &[u8], out: &mut [f32]) {
        assert_eq!(encoded.len(), self.byte_len());
        assert_eq!(out.len(), self.dimensions);
        let (_, vector) = Header::decode(encoded);
        self.kernel.decode(vector, self.decode_magnitude, out);
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }
}

/// A unit normalized query quantized to 4 bits for comparison against 1-bit sign codes.
///
/// Query components are quantized with randomized rounding onto 16 evenly spaced values in
/// `[lower, upper]` and stored as bitplanes so that the inner product against a sign code reduces to
/// four AND + popcount passes.
pub(crate) struct Query4 {
    k: Kernel,
    dimensions: usize,
    query: Vec<u8>,
    lower: f32,
    delta: f32,
    component_sum: u32,
    dim_sqrt: f64,
}

impl Query4 {
    /// Quantize `query`, which callers are expected to have l2 normalized.
    pub(crate) fn new(query: &[f32]) -> Self {
        let dimensions = query.len();
        let dim_sqrt = (dimensions as f64).sqrt();
        let (lower, upper) = query
            .iter()
            .copied()
            .fold((f32::MAX, f32::MIN), |acc, x| (acc.0.min(x), acc.1.max(x)));
        // A constant (or zero) normalized query has a zero range; collapse the scale so every
        // component quantizes to 0 rather than dividing by zero.
        let range = upper - lower;
        let (delta, delta_inv) = if range > 0.0 {
            (range / 15.0, 15.0 / range)
        } else {
            (0.0, 0.0)
        };
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::from_seed([0xfe; 32]);
        let mut query4 = vec![0u8; dimensions.div_ceil(2)];
        let mut component_sum = 0u32;
        let mut packer = TurboPacker::<4>::new(&mut query4);
        for &x in query.iter() {
            let q = delta_inv
                .mul_add(x - lower, rng.random_range(0.0..1.0))
                .floor()
                .min(15.0) as u32;
            component_sum += q;
            packer.push(q as u8);
        }
        Self {
            k: Kernel::default(),
            dimensions,
            query: crate::packing::bitplane_split4(&query4),
            lower,
            delta,
            component_sum,
            dim_sqrt,
        }
    }

    #[inline]
    pub(crate) fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// Estimate the inner product of the query and a sign code where each component is `±1/√D`.
    ///
    /// `doc` is packed by [`Kernel::quantize_and_pack`] and `doc_component_sum` is its return value.
    #[inline]
    pub(crate) fn dot(&self, doc_component_sum: u32, doc: &[u8]) -> f64 {
        assert_eq!(doc.len(), self.dimensions.div_ceil(8));
        let ip_uint = self.k.turbo_4x1_inner_product(&self.query, doc);
        // Each query component is `lower + delta * u` and each doc component `(1 - 2b) / √D`.
        self.dim_sqrt * self.lower as f64
            - 2.0 * self.lower as f64 * doc_component_sum as f64 / self.dim_sqrt
            + self.delta as f64 * self.component_sum as f64 / self.dim_sqrt
            - 2.0 * self.delta as f64 * ip_uint as f64 / self.dim_sqrt
    }
}

pub struct QueryDistance {
    similarity: VectorSimilarity,
    query: Query4,
    l2_norm: f32,
    dim_sqrt: f64,
}

impl QueryDistance {
    pub fn new(similarity: VectorSimilarity, query: &[f32]) -> Self {
        assert!(!query.is_empty(), "query vector is empty");
        crate::assert_finite_vector(query);
        let (query, l2_norm) = float32::l2_normalize(query);
        Self {
            similarity,
            query: Query4::new(&query),
            l2_norm,
            dim_sqrt: (query.len() as f64).sqrt(),
        }
    }

    #[inline]
    fn ip(&self, header: Header, doc: &[u8]) -> f64 {
        let ip = self.query.dot(header.component_sum, doc);
        // A zero correction term (zero doc vector) carries no directional information.
        let ct = header.correction_term as f64;
        if ct != 0.0 { ip / ct } else { 0.0 }
    }

    fn distance_internal(&self, header: Header, doc: &[u8]) -> f64 {
        let qnorm: f64 = self.l2_norm.into();
        let dnorm: f64 = header.l2_norm.into();
        // L2 Distance with two centered vectors needs no additional parameters or adjustments and
        // can be used to produce the cosine similarity.
        let l2_dist = dnorm.powi(2) + qnorm.powi(2) - 2.0 * qnorm * dnorm * self.ip(header, doc);
        let d = match self.similarity {
            VectorSimilarity::Euclidean => l2_dist,
            VectorSimilarity::Dot => (0.25 * l2_dist).clamp(0.0, 1.0),
        };
        crate::sanitize_distance(d, self.similarity.angular())
    }

    fn cos_error(&self, header: Header) -> f64 {
        let c = (header.correction_term as f64).powi(2);
        // `c` is an inner product that should land in (0, 1]; quantization noise can push it to 0
        // (degenerate doc) or slightly above 1. Guard both so the bound stays finite and >= 0.
        if !c.is_finite() || c <= 0.0 {
            return 0.0;
        }
        // NB: the denominator should be (dim - 1).sqrt() but in practice this doesn't matter as dim
        // is typically very large.
        ((1.0 - c).max(0.0) / c).sqrt() / self.dim_sqrt
    }
}

impl QueryVectorDistance for QueryDistance {
    fn distance(&self, vector: &[u8]) -> f64 {
        assert_eq!(
            vector.len(),
            Coder::encoded_byte_len(self.query.dimensions())
        );
        let (header, vector) = Header::decode(vector);
        self.distance_internal(header, vector)
    }

    fn estimated_distance(&self, vector: &[u8]) -> EstimatedDistance {
        assert_eq!(
            vector.len(),
            Coder::encoded_byte_len(self.query.dimensions())
        );
        let (header, vector) = Header::decode(vector);
        let l2_error = 2.0 * self.l2_norm as f64 * header.l2_norm as f64 * self.cos_error(header);
        let error = match self.similarity {
            VectorSimilarity::Euclidean => l2_error,
            // angular distance = l2_dist / 4
            VectorSimilarity::Dot => 0.25 * l2_error,
        };
        EstimatedDistance {
            distance: self.distance_internal(header, vector),
            error: if error.is_finite() {
                error.max(0.0)
            } else {
                0.0
            },
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn gauss(rng: &mut rand_xoshiro::Xoshiro256PlusPlus) -> f32 {
        let u1: f32 = rng.random_range(1e-9f32..1.0);
        let u2: f32 = rng.random_range(0.0f32..1.0);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    /// A high dimensional vector with iid Gaussian components. RaBitQ assumes callers have applied a
    /// random rotation, which makes the component distribution look like this.
    fn gauss_vec(rng: &mut rand_xoshiro::Xoshiro256PlusPlus, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| gauss(rng)).collect()
    }

    /// Produce a vector whose true cosine with `base` is roughly `rho`.
    fn correlated(rng: &mut rand_xoshiro::Xoshiro256PlusPlus, base: &[f32], rho: f32) -> Vec<f32> {
        base.iter()
            .map(|x| rho * x + (1.0 - rho * rho).sqrt() * gauss(rng))
            .collect()
    }

    fn squared_l2(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                let d = *x as f64 - *y as f64;
                d * d
            })
            .sum()
    }

    /// The distance the codec is trying to estimate between two already-prepared vectors, computed
    /// with an *exact* inner product. The gap between this and [`QueryDistance`] output is pure
    /// quantization error.
    fn exact_distance(similarity: VectorSimilarity, a: &[f32], b: &[f32]) -> f64 {
        let l2 = squared_l2(a, b);
        match similarity {
            VectorSimilarity::Euclidean => l2,
            VectorSimilarity::Dot => (0.25 * l2).clamp(0.0, 1.0),
        }
    }

    /// A center that is offset from the data distribution so that centering meaningfully changes the
    /// encoded signs and norms rather than being a no-op.
    fn test_center(dim: usize) -> Vec<f32> {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0xce17e5);
        (0..dim).map(|_| 0.35 * gauss(&mut rng) + 0.2).collect()
    }

    const DIM: usize = 128;
    const TRIALS: usize = 4096;

    #[test]
    fn encode_decode_roundtrip() {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0x1234abcd);
        let coder = Coder::new(DIM);

        assert_eq!(coder.byte_len(), Header::LEN + DIM / 8);
        assert_eq!(coder.dimensions(), DIM);

        let magnitude = 1.0 / (DIM as f32).sqrt();
        for _ in 0..64 {
            let v = gauss_vec(&mut rng, DIM);
            let encoded = coder.encode(&v);
            assert_eq!(encoded.len(), coder.byte_len());

            let decoded = coder.decode(&encoded);
            assert_eq!(decoded.len(), DIM);

            let mut component_sum = 0u32;
            for (i, (d, c)) in decoded.iter().zip(v.iter()).enumerate() {
                assert_eq!(d.abs(), magnitude, "index {i}");
                assert_eq!(
                    d.is_sign_negative(),
                    c.is_sign_negative(),
                    "sign mismatch at index {i}: decoded {d} input {c}"
                );
                component_sum += c.is_sign_negative() as u32;
            }

            // The header records the number of set (negative) sign bits.
            let (header, _) = Header::decode(&encoded);
            assert_eq!(header.component_sum, component_sum);
            let want_norm = float32::l2_norm(&v) as f64;
            assert!(
                (want_norm - header.l2_norm as f64).abs() <= 1e-4 * want_norm.max(1.0),
                "l2_norm mismatch: want {want_norm} got {}",
                header.l2_norm
            );
        }
    }

    /// Zero and constant vectors must encode to a finite header and yield finite distances rather
    /// than the `l2_norm.recip()` / `0/0` NaNs the naive code produced.
    #[test]
    fn degenerate_inputs() {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0xdec0de);
        let coder = Coder::new(DIM);

        let mut one_hot = vec![0.0f32; DIM];
        one_hot[0] = 1.0;
        let degens: [(&str, Vec<f32>); 4] = [
            ("zero", vec![0.0; DIM]),
            ("const", vec![0.4; DIM]),
            ("const_neg", vec![-0.4; DIM]),
            ("one_hot", one_hot),
        ];

        for (name, v) in &degens {
            let encoded = coder.encode(v);
            let (header, _) = Header::decode(&encoded);
            assert!(
                header.l2_norm.is_finite() && header.correction_term.is_finite(),
                "{name}: non-finite header {header:?}"
            );
            let decoded = coder.decode(&encoded);
            assert!(
                decoded.iter().all(|x| x.is_finite()),
                "{name}: non-finite decode"
            );

            let normal = crate::prepare_vector(gauss_vec(&mut rng, DIM), None, true, None);
            let en = coder.encode(&normal);
            for sim in VectorSimilarity::all() {
                // Degenerate as the query (exercises QueryDistance::new + cos_error).
                let qd = QueryDistance::new(sim, v);
                let est = qd.estimated_distance(&en);
                assert!(
                    est.distance.is_finite() && est.error.is_finite() && est.error >= 0.0,
                    "{name} {sim}: bad estimated distance {est:?}"
                );

                // Degenerate as the doc.
                let qn = QueryDistance::new(sim, &normal);
                let est = qn.estimated_distance(&encoded);
                assert!(
                    est.distance.is_finite() && est.error.is_finite() && est.error >= 0.0,
                    "{name} {sim}: bad estimated distance (doc) {est:?}"
                );
            }
        }
    }

    /// Prepare a correlated pair of vectors centered against `test_center`, the way callers now
    /// must before handing them to the codec.
    fn centered_pair(
        rng: &mut rand_xoshiro::Xoshiro256PlusPlus,
        similarity: VectorSimilarity,
        rho: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let center = test_center(DIM);
        let l2n = similarity.angular();
        let raw_a = gauss_vec(rng, DIM);
        // `correlated` needs a unit-length base for its rho-cosine to hold.
        let base_a = crate::prepare_vector(&raw_a, None, true, None);
        let raw_b = correlated(rng, &base_a, rho);
        (
            crate::prepare_vector(&raw_a, None, l2n, Some(&center)),
            crate::prepare_vector(&raw_b, None, l2n, Some(&center)),
        )
    }

    fn eval_asymmetric(similarity: VectorSimilarity) {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0xa57a5717);
        let coder = Coder::new(DIM);

        let mut bias = 0.0f64;
        let mut mae = 0.0f64;
        let mut covered = 0usize;
        for _ in 0..TRIALS {
            let rho: f32 = rng.random_range(0.0f32..1.0);
            let (q, d) = centered_pair(&mut rng, similarity, rho);

            let qd = QueryDistance::new(similarity, &q);
            let ed = coder.encode(&d);
            let (hd, _) = Header::decode(&ed);
            let qnorm = float32::l2_norm(&q) as f64;
            let scale = 2.0 * qnorm * hd.l2_norm as f64;

            let exact = exact_distance(similarity, &q, &d);
            let est = qd.distance(&ed);
            bias += (est - exact) / scale;
            mae += ((est - exact) / scale).abs();

            // The estimated_distance error is a ~1 sigma statistical bound; Z=3 should almost
            // always contain the true distance.
            let ed_est = qd.estimated_distance(&ed);
            assert!(ed_est.error > 0.0, "error bound not populated");
            assert!((ed_est.distance - est).abs() < 1e-9);
            if (exact - ed_est.distance).abs() <= 3.0 * ed_est.error + 1e-9 {
                covered += 1;
            }
        }
        bias /= TRIALS as f64;
        mae /= TRIALS as f64;
        let coverage = covered as f64 / TRIALS as f64;
        eprintln!("ASYM {similarity:?} centered bias={bias:.4} mae={mae:.4} cov={coverage:.4}");
        assert!(bias.abs() < 0.03, "bias {bias} too large (mae {mae})");
        assert!(mae < 0.15, "mae {mae} too large (bias {bias})");
        assert!(coverage > 0.95, "Z=3 coverage {coverage} too low");
    }

    #[test]
    fn asymmetric_euclidean() {
        eval_asymmetric(VectorSimilarity::Euclidean);
    }

    #[test]
    fn asymmetric_dot() {
        eval_asymmetric(VectorSimilarity::Dot);
    }

    #[test]
    fn no_symmetric_distance() {
        let encoded = Coder::new(DIM).encode(&vec![0.5f32; DIM]);
        for sim in VectorSimilarity::all() {
            assert!(
                crate::F32VectorCoding::RaBitQ
                    .distance_symmetric(sim, DIM)
                    .is_none()
            );
            assert!(
                crate::F32VectorCoding::RaBitQ
                    .query_distance_symmetric(sim, DIM, encoded.as_slice())
                    .is_none()
            );
        }
    }

    /// Every available kernel must pack and decode identically to the scalar kernel, including
    /// dimensions with no full 128 dimension block and partial final blocks of 121-127 dimensions.
    #[test]
    fn kernels_match_scalar() {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0x5ca1a7);
        for dim in [1, 7, 8, 19, 64, 121, 127, 128, 129, 250, 255, 256, 300] {
            let v = gauss_vec(&mut rng, dim);
            let mut expected_bits = vec![0u8; dim.div_ceil(8)];
            let expected_neg = Kernel::Scalar.quantize_and_pack(&v, &mut expected_bits);
            let mut expected_decoded = vec![0.0f32; dim];
            Kernel::Scalar.decode(&expected_bits, 0.5, &mut expected_decoded);

            for k in Kernel::CANDIDATES
                .iter()
                .copied()
                .filter(Kernel::is_available)
            {
                let mut bits = vec![0u8; dim.div_ceil(8)];
                let neg = k.quantize_and_pack(&v, &mut bits);
                assert_eq!(neg, expected_neg, "{k:?} dim={dim} negative count");
                assert_eq!(bits, expected_bits, "{k:?} dim={dim} packed bits");

                let mut decoded = vec![f32::NAN; dim];
                k.decode(&expected_bits, 0.5, &mut decoded);
                assert_eq!(decoded, expected_decoded, "{k:?} dim={dim} decoded");
            }
        }
    }
}
