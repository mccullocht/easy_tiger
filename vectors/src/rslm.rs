//! Implementation of RSLM https://arxiv.org/pdf/2608.30384
//!
//! These include a few extensions:
//! * The l2 norm is stored to allow computing euclidean distance.
//! * The perpendicular error is stored to allow computing an unbiased error bound.
//! * The initial scaling parameter is sqrt(D) / norm, which is cheaper to compute than the EVT +
//!   max(abs(v)) and produces better results.
//! * The ouput scaling parameter is the ratio of the l2 norm to <v, q> instead of ||q||, which
//!   avoids biasing the final scaling downward.

#[cfg(target_arch = "aarch64")]
mod aarch64;
mod scalar;
#[cfg(target_arch = "x86_64")]
mod x86_64;

use std::borrow::Cow;

use crate::{
    EstimatedDistance, F32VectorCoder, QueryVectorDistance, VectorSimilarity,
    codebooks::{CODEBOOK4, Codebook},
    float32::{self, l2_norm},
};

#[derive(Debug, Copy, Clone, PartialEq)]
struct Header {
    l2_norm: f32,
    scale: f32,
    /// L2 norm of the quantization residual `scale * q - v` (orthogonal to `v`).
    perp_error: f32,
}

impl Header {
    const LEN: usize = 12;

    fn new(norm: f32, v_dot_q: f32, enc_norm_sq: f32) -> Self {
        let l2_norm_sq = norm as f64 * norm as f64;
        let (scale, perp_error) = if v_dot_q > 0.0 {
            let scale = l2_norm_sq / v_dot_q as f64;
            // Because `scale = ‖v‖² / ⟨v, q⟩`, the residual `scale * q - v` is orthogonal to `v`,
            // so `‖scale * q - v‖² = scale² · ‖q‖² - ‖v‖²`.
            let perp_error_sq = (scale * scale * enc_norm_sq as f64 - l2_norm_sq).max(0.0);
            (scale as f32, perp_error_sq.sqrt() as f32)
        } else {
            (0.0, 0.0)
        };
        Self {
            l2_norm: norm,
            scale,
            perp_error,
        }
    }

    fn split_mut(bytes: &mut [u8]) -> (&mut [u8; Self::LEN], &mut [u8]) {
        let (hbytes, vbytes) = bytes.split_at_mut(Self::LEN);
        (&mut hbytes.as_chunks_mut::<{ Self::LEN }>().0[0], vbytes)
    }

    fn encode(&self, out: &mut [u8; Self::LEN]) {
        let parts = out.as_chunks_mut::<4>().0;
        parts[0] = self.l2_norm.to_le_bytes();
        parts[1] = self.scale.to_le_bytes();
        parts[2] = self.perp_error.to_le_bytes();
    }

    fn decode(raw: &[u8]) -> (Self, &[u8]) {
        let (hbytes, vbytes) = raw.split_at(Self::LEN);
        let parts = hbytes.as_chunks::<4>().0;
        (
            Self {
                l2_norm: f32::from_le_bytes(parts[0]),
                scale: f32::from_le_bytes(parts[1]),
                perp_error: f32::from_le_bytes(parts[2]),
            },
            vbytes,
        )
    }
}

#[inline]
fn distance_from_l2(similarity: VectorSimilarity, l2_dist: f64) -> f64 {
    match similarity {
        VectorSimilarity::Euclidean => crate::sanitize_distance(l2_dist, false).max(0.0),
        VectorSimilarity::Dot => crate::sanitize_distance(0.25 * l2_dist, true).clamp(0.0, 1.0),
    }
}

struct LutQueryDistance {
    similarity: VectorSimilarity,
    lut: Vec<[u8; 16]>,
    l2_norm_sq: f64,
    error_mult: f32,
    delta: f32,
    bias: f32,
}

impl LutQueryDistance {
    fn from_raw_lut(
        similarity: VectorSimilarity,
        query: &[f32],
        raw_lut: Vec<[f32; 16]>,
        lo: f32,
        hi: f32,
    ) -> Self {
        assert_eq!(raw_lut.len() % 2, 0);
        let query_norm = float32::l2_norm(query);
        let l2_norm_sq = (query_norm as f64).powi(2);
        let error_mult = match similarity {
            VectorSimilarity::Dot => 0.5,
            VectorSimilarity::Euclidean => 2.0,
        } * query_norm
            / ((query.len().max(2) - 1) as f32).sqrt();

        let range = hi - lo;
        let (delta, inv_delta) = if range > 0.0 && range.is_finite() {
            (range / 255.0, 255.0 / range)
        } else {
            (0.0, 0.0)
        };
        let bias = if lo.is_finite() {
            lo * raw_lut.len() as f32
        } else {
            0.0
        };
        let lut = raw_lut
            .into_iter()
            .map(|row| row.map(|v| ((v - lo) * inv_delta).round().clamp(0.0, 255.0) as u8))
            .collect();

        Self {
            similarity,
            lut,
            l2_norm_sq,
            error_mult,
            delta,
            bias,
        }
    }

    #[inline]
    fn distance_with_header(&self, hdr: Header, v: &[u8]) -> f64 {
        let sum = v
            .iter()
            .zip(self.lut.as_chunks::<2>().0.iter())
            .fold(0u32, |sum, (&c, lut)| {
                sum + lut[0][c as usize & 0xf] as u32 + lut[1][c as usize >> 4] as u32
            });
        let dot = self.delta.mul_add(sum as f32, self.bias) as f64 * hdr.scale as f64;
        // Compute squared l2 distance even for angular similarity: centering is a shared
        // translation that cancels in l2 distance, and for unit vectors ‖q - d‖² = 2 - 2⟨q, d⟩.
        let l2_dist = self.l2_norm_sq + (hdr.l2_norm as f64).powi(2) - 2.0 * dot;
        distance_from_l2(self.similarity, l2_dist)
    }

    #[inline]
    fn expected_byte_len(&self) -> usize {
        Header::LEN + self.lut.len() / 2
    }

    #[inline]
    fn distance(&self, vector: &[u8]) -> f64 {
        assert_eq!(vector.len(), self.expected_byte_len());
        let (hdr, v) = Header::decode(vector);
        self.distance_with_header(hdr, v)
    }

    #[inline]
    fn estimated_distance(&self, vector: &[u8]) -> EstimatedDistance {
        assert_eq!(vector.len(), self.expected_byte_len());
        let (hdr, v) = Header::decode(vector);
        let error = self.error_mult as f64 * hdr.perp_error as f64;
        EstimatedDistance {
            distance: self.distance_with_header(hdr, v),
            error: if error.is_finite() {
                error.max(0.0)
            } else {
                0.0
            },
        }
    }
}

struct Codebook1;

impl Codebook1 {
    #[allow(clippy::excessive_precision)]
    const BY_COMPONENT: [[f32; 16]; 4] = [
        [
            -0.667223, -0.000491, 1.188668, -0.467725, -0.229568, 0.511224, 1.366460, -0.532846,
            0.698791, 0.173459, -1.366599, -0.683748, -1.431984, 0.013678, 0.228653, 1.178144,
        ],
        [
            -1.156572, -0.000645, -0.673327, 0.209985, -1.455663, -1.060941, -0.348822, 0.303232,
            1.232136, -0.451141, -0.395756, 1.503576, 0.286363, 0.749156, 0.377476, 0.832109,
        ],
        [
            0.867890, -0.001313, 0.886783, -0.069217, -0.377640, -0.839085, -0.473865, -0.567821,
            0.409275, 1.204719, -0.898790, -0.367668, 0.771768, 1.416614, -1.638933, -0.293186,
        ],
        [
            0.619376, -0.002269, 0.485405, 1.624921, -0.769526, 0.904128, -0.835606, -1.482903,
            -0.842221, -1.121391, 0.266300, 0.225374, -0.418472, 0.582220, -0.070251, 0.860906,
        ],
    ];

    const BY_CODE: [[f32; 4]; 16] = {
        let mut table = [[0.0f32; 4]; 16];
        let mut i = 0;
        while i < 16 {
            let mut j = 0;
            while j < 4 {
                table[i][j] = Self::BY_COMPONENT[j][i];
                j += 1;
            }
            i += 1;
        }
        table
    };

    const SQ_NORMS: [f32; 16] = {
        let mut n = [0.0f32; 16];
        let mut i = 0;
        while i < 16 {
            let mut j = 0;
            while j < 4 {
                n[i] += Self::BY_COMPONENT[j][i] * Self::BY_COMPONENT[j][i];
                j += 1;
            }
            i += 1;
        }
        n
    };

    #[inline]
    fn select_code(v: &[f32; 4]) -> usize {
        let mut mse = [0.0f32; 16];
        for i in 0..4 {
            let v = v[i];
            for (&c, o) in Self::BY_COMPONENT[i].iter().zip(mse.iter_mut()) {
                let d = v.algebraic_sub(c);
                *o = d.mul_add(d, *o);
            }
        }
        mse.iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|x| x.0)
            .unwrap()
    }
}

/// RSLM1a: 1 bit per dimension using a 4D codebook.
pub struct Coder1 {
    dimensions: usize,
    dim_sqrt: f32,
}

impl Coder1 {
    pub fn new(dimensions: usize) -> Self {
        assert_eq!(
            dimensions % 8,
            0,
            "RSLM1A requires dimensions to be a multiple of 8, got {dimensions}"
        );
        Self {
            dimensions,
            dim_sqrt: (dimensions as f32).sqrt(),
        }
    }

    const fn encoded_byte_len(dimensions: usize) -> usize {
        dimensions / 8 + Header::LEN
    }
}

impl F32VectorCoder for Coder1 {
    fn encode_to(&self, vector: &[f32], out: &mut [u8]) {
        assert_eq!(vector.len(), self.dimensions);
        assert_eq!(out.len(), self.byte_len());
        crate::assert_finite_vector(vector);
        let norm = l2_norm(vector);
        assert!(norm.is_finite(), "vector magnitude is not finite");
        let input_scale = if norm > 0.0 {
            self.dim_sqrt / norm
        } else {
            0.0
        };
        let (hdr, enc) = Header::split_mut(out);
        enc.fill(0);
        let mut v_dot_q = 0.0f32;
        let mut enc_norm_sq = 0.0f32;
        for (c, o) in vector.as_chunks::<8>().0.iter().zip(enc.iter_mut()) {
            let c = c.as_chunks::<4>().0;
            for (i, &chunk) in c.iter().enumerate() {
                let mut v = chunk;
                for o in v.iter_mut() {
                    *o = o.algebraic_mul(input_scale);
                }
                let code = Codebook1::select_code(&v);
                let q = Codebook1::BY_CODE[code];
                for j in 0..4 {
                    v_dot_q = chunk[j].mul_add(q[j], v_dot_q);
                }
                enc_norm_sq = enc_norm_sq.algebraic_add(Codebook1::SQ_NORMS[code]);
                *o |= (code << (i * 4)) as u8;
            }
        }
        Header::new(norm, v_dot_q, enc_norm_sq).encode(hdr);
    }

    fn byte_len(&self) -> usize {
        Self::encoded_byte_len(self.dimensions)
    }

    fn decode_to(&self, encoded: &[u8], out: &mut [f32]) {
        assert_eq!(encoded.len(), self.byte_len());
        assert_eq!(out.len(), self.dimensions);
        let (hdr, encoded) = Header::decode(encoded);
        let chunks = out.as_chunks_mut::<8>().0;
        let enc_norm_sq: f32 = encoded
            .iter()
            .map(|&i| Codebook1::SQ_NORMS[i as usize & 0xf] + Codebook1::SQ_NORMS[i as usize >> 4])
            .sum();
        let scale = if hdr.l2_norm > 0.0 && enc_norm_sq > 0.0 {
            hdr.l2_norm / enc_norm_sq.sqrt()
        } else {
            0.0
        };
        for (&i, o) in encoded.iter().zip(chunks) {
            let o = o.as_chunks_mut::<4>().0;
            for (dst, &c) in o[0].iter_mut().zip(&Codebook1::BY_CODE[i as usize & 0xf]) {
                *dst = c * scale;
            }
            for (dst, &c) in o[1].iter_mut().zip(&Codebook1::BY_CODE[i as usize >> 4]) {
                *dst = c * scale;
            }
        }
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }
}

pub struct QueryDistance1(LutQueryDistance);

impl QueryDistance1 {
    pub fn new(similarity: VectorSimilarity, query: Cow<'_, [f32]>) -> Self {
        assert_eq!(
            query.len() % 8,
            0,
            "RSLM1A requires dimensions to be a multiple of 8, got {}",
            query.len()
        );
        crate::assert_finite_vector(query.as_ref());
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        let raw_lut: Vec<[f32; 16]> = query
            .as_chunks::<4>()
            .0
            .iter()
            .map(|q| {
                let mut d4_lut = [0.0f32; 16];
                for (slot, code) in d4_lut.iter_mut().zip(Codebook1::BY_CODE.iter()) {
                    let ip = q
                        .iter()
                        .zip(code.iter())
                        .fold(0.0f32, |ip, (&q, &c)| q.mul_add(c, ip));
                    lo = lo.min(ip);
                    hi = hi.max(ip);
                    *slot = ip;
                }
                d4_lut
            })
            .collect();
        Self(LutQueryDistance::from_raw_lut(
            similarity,
            query.as_ref(),
            raw_lut,
            lo,
            hi,
        ))
    }
}

impl QueryVectorDistance for QueryDistance1 {
    fn distance(&self, vector: &[u8]) -> f64 {
        self.0.distance(vector)
    }

    fn estimated_distance(&self, vector: &[u8]) -> EstimatedDistance {
        self.0.estimated_distance(vector)
    }
}

struct Codebook2;

impl Codebook2 {
    #[allow(clippy::excessive_precision)]
    const BY_COMPONENT: [[f32; 16]; 2] = [
        [
            -0.495701, -0.867608, -0.972934, 0.137670, -0.003935, 1.302806, -1.734326, 0.936089,
            0.426494, 0.336818, 1.480261, 0.398970, -1.156616, -0.556493, 1.994463, -1.767952,
        ],
        [
            -0.955058, -0.126081, -1.862329, 1.779942, -0.103267, 1.235003, -0.757077, -0.007075,
            -0.856475, 0.714455, -1.110360, -1.914858, 1.603435, 0.716960, 0.116584, 0.495094,
        ],
    ];

    const BY_CODE: [[f32; 2]; 16] = {
        let mut table = [[0.0f32; 2]; 16];
        let mut i = 0;
        while i < 16 {
            let mut j = 0;
            while j < 2 {
                table[i][j] = Self::BY_COMPONENT[j][i];
                j += 1;
            }
            i += 1;
        }
        table
    };

    const SQ_NORMS: [f32; 16] = {
        let mut n = [0.0f32; 16];
        let mut i = 0;
        while i < 16 {
            let mut j = 0;
            while j < 2 {
                n[i] += Self::BY_COMPONENT[j][i] * Self::BY_COMPONENT[j][i];
                j += 1;
            }
            i += 1;
        }
        n
    };

    #[inline]
    fn select_code(v: &[f32; 2]) -> usize {
        let mut mse = [0.0f32; 16];
        for i in 0..2 {
            let v = v[i];
            for (&c, o) in Self::BY_COMPONENT[i].iter().zip(mse.iter_mut()) {
                let d = v.algebraic_sub(c);
                *o = d.mul_add(d, *o);
            }
        }
        mse.iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|x| x.0)
            .unwrap()
    }
}

/// RSLM2a: 2 bits per dimension using a 2D codebook.
pub struct Coder2 {
    dimensions: usize,
    dim_sqrt: f32,
}

impl Coder2 {
    pub fn new(dimensions: usize) -> Self {
        assert_eq!(
            dimensions % 4,
            0,
            "RSLM2A requires dimensions to be a multiple of 4, got {dimensions}"
        );
        Self {
            dimensions,
            dim_sqrt: (dimensions as f32).sqrt(),
        }
    }

    const fn encoded_byte_len(dimensions: usize) -> usize {
        dimensions / 4 + Header::LEN
    }
}

impl F32VectorCoder for Coder2 {
    fn encode_to(&self, vector: &[f32], out: &mut [u8]) {
        assert_eq!(vector.len(), self.dimensions);
        assert_eq!(out.len(), self.byte_len());
        crate::assert_finite_vector(vector);
        let norm = l2_norm(vector);
        assert!(norm.is_finite(), "vector magnitude is not finite");
        let input_scale = if norm > 0.0 {
            self.dim_sqrt / norm
        } else {
            0.0
        };
        let (hdr, enc) = Header::split_mut(out);
        enc.fill(0);
        let mut v_dot_q = 0.0f32;
        let mut enc_norm_sq = 0.0f32;
        for (c, o) in vector.as_chunks::<4>().0.iter().zip(enc.iter_mut()) {
            let c = c.as_chunks::<2>().0;
            for (i, &chunk) in c.iter().enumerate() {
                let mut v = chunk;
                for o in v.iter_mut() {
                    *o = o.algebraic_mul(input_scale);
                }
                let code = Codebook2::select_code(&v);
                let q = Codebook2::BY_CODE[code];
                for j in 0..2 {
                    v_dot_q = chunk[j].mul_add(q[j], v_dot_q);
                }
                enc_norm_sq = enc_norm_sq.algebraic_add(Codebook2::SQ_NORMS[code]);
                *o |= (code << (i * 4)) as u8;
            }
        }
        Header::new(norm, v_dot_q, enc_norm_sq).encode(hdr);
    }

    fn byte_len(&self) -> usize {
        Self::encoded_byte_len(self.dimensions)
    }

    fn decode_to(&self, encoded: &[u8], out: &mut [f32]) {
        assert_eq!(encoded.len(), self.byte_len());
        assert_eq!(out.len(), self.dimensions);
        let (hdr, encoded) = Header::decode(encoded);
        let chunks = out.as_chunks_mut::<4>().0;
        let enc_norm_sq: f32 = encoded
            .iter()
            .map(|&i| Codebook2::SQ_NORMS[i as usize & 0xf] + Codebook2::SQ_NORMS[i as usize >> 4])
            .sum();
        let scale = if hdr.l2_norm > 0.0 && enc_norm_sq > 0.0 {
            hdr.l2_norm / enc_norm_sq.sqrt()
        } else {
            0.0
        };
        for (&i, o) in encoded.iter().zip(chunks) {
            let o = o.as_chunks_mut::<2>().0;
            for (dst, &c) in o[0].iter_mut().zip(&Codebook2::BY_CODE[i as usize & 0xf]) {
                *dst = c * scale;
            }
            for (dst, &c) in o[1].iter_mut().zip(&Codebook2::BY_CODE[i as usize >> 4]) {
                *dst = c * scale;
            }
        }
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }
}

pub struct QueryDistance2(LutQueryDistance);

impl QueryDistance2 {
    pub fn new(similarity: VectorSimilarity, query: Cow<'_, [f32]>) -> Self {
        assert_eq!(
            query.len() % 4,
            0,
            "RSLM2A requires dimensions to be a multiple of 4, got {}",
            query.len()
        );
        crate::assert_finite_vector(query.as_ref());
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        let raw_lut: Vec<[f32; 16]> = query
            .as_chunks::<2>()
            .0
            .iter()
            .map(|q| {
                let mut d2_lut = [0.0f32; 16];
                for (slot, code) in d2_lut.iter_mut().zip(Codebook2::BY_CODE.iter()) {
                    let ip = q
                        .iter()
                        .zip(code.iter())
                        .fold(0.0f32, |ip, (&q, &c)| q.mul_add(c, ip));
                    lo = lo.min(ip);
                    hi = hi.max(ip);
                    *slot = ip;
                }
                d2_lut
            })
            .collect();
        Self(LutQueryDistance::from_raw_lut(
            similarity,
            query.as_ref(),
            raw_lut,
            lo,
            hi,
        ))
    }
}

impl QueryVectorDistance for QueryDistance2 {
    fn distance(&self, vector: &[u8]) -> f64 {
        self.0.distance(vector)
    }

    fn estimated_distance(&self, vector: &[u8]) -> EstimatedDistance {
        self.0.estimated_distance(vector)
    }
}

const CB4_VALUES: &[f32; 16] = CODEBOOK4.values();
const CB4_SCALE: f32 = CB4_VALUES[15] / 127.0;

const CB4_I8: [i8; 16] = {
    let inv = 127.0 / CB4_VALUES[15];
    let mut t = [0i8; 16];
    let mut i = 0;
    while i < 16 {
        let x = CB4_VALUES[i] * inv;
        t[i] = if x >= 0.0 {
            (x + 0.5) as i8
        } else {
            (x - 0.5) as i8
        };
        i += 1;
    }
    t
};

const CB4_SQ_NORMS: [f32; 16] = {
    let mut n = [0.0f32; 16];
    let mut i = 0;
    while i < 16 {
        n[i] = CB4_VALUES[i] * CB4_VALUES[i];
        i += 1;
    }
    n
};

/// RSLM4a: 4 bits per dimension using the 1D 16-entry Gaussian Lloyd-Max codebook (`CODEBOOK4`).
pub struct Coder4 {
    dimensions: usize,
    dim_sqrt: f32,
}

impl Coder4 {
    pub fn new(dimensions: usize) -> Self {
        assert_eq!(
            dimensions % 2,
            0,
            "RSLM4A requires dimensions to be a multiple of 2, got {dimensions}"
        );
        Self {
            dimensions,
            dim_sqrt: (dimensions as f32).sqrt(),
        }
    }

    const fn encoded_byte_len(dimensions: usize) -> usize {
        dimensions / 2 + Header::LEN
    }
}

impl F32VectorCoder for Coder4 {
    fn encode_to(&self, vector: &[f32], out: &mut [u8]) {
        assert_eq!(vector.len(), self.dimensions);
        assert_eq!(out.len(), self.byte_len());
        crate::assert_finite_vector(vector);
        let norm = l2_norm(vector);
        assert!(norm.is_finite(), "vector magnitude is not finite");
        let input_scale = if norm > 0.0 {
            self.dim_sqrt / norm
        } else {
            0.0
        };
        let (hdr, enc) = Header::split_mut(out);
        let mut v_dot_q = 0.0f32;
        let mut enc_norm_sq = 0.0f32;
        for (&[v0, v1], o) in vector.as_chunks::<2>().0.iter().zip(enc.iter_mut()) {
            let c0 = CODEBOOK4.encode(v0.algebraic_mul(input_scale));
            let c1 = CODEBOOK4.encode(v1.algebraic_mul(input_scale));
            v_dot_q = v0.mul_add(CODEBOOK4.decode(c0), v_dot_q);
            v_dot_q = v1.mul_add(CODEBOOK4.decode(c1), v_dot_q);
            enc_norm_sq = enc_norm_sq
                .algebraic_add(CB4_SQ_NORMS[c0 as usize])
                .algebraic_add(CB4_SQ_NORMS[c1 as usize]);
            *o = c0 | (c1 << 4);
        }
        Header::new(norm, v_dot_q, enc_norm_sq).encode(hdr);
    }

    fn byte_len(&self) -> usize {
        Self::encoded_byte_len(self.dimensions)
    }

    fn decode_to(&self, encoded: &[u8], out: &mut [f32]) {
        assert_eq!(encoded.len(), self.byte_len());
        assert_eq!(out.len(), self.dimensions);
        let (hdr, encoded) = Header::decode(encoded);
        let chunks = out.as_chunks_mut::<2>().0;
        let enc_norm_sq: f32 = encoded
            .iter()
            .map(|&b| CB4_SQ_NORMS[(b & 0x0f) as usize] + CB4_SQ_NORMS[(b >> 4) as usize])
            .sum();
        let scale = if hdr.l2_norm > 0.0 && enc_norm_sq > 0.0 {
            hdr.l2_norm / enc_norm_sq.sqrt()
        } else {
            0.0
        };
        for (&byte, o) in encoded.iter().zip(chunks) {
            o[0] = CODEBOOK4.decode(byte & 0x0f) * scale;
            o[1] = CODEBOOK4.decode(byte >> 4) * scale;
        }
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Kernel4 {
    Scalar,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Kernel4 {
    fn is_available(self) -> bool {
        match self {
            #[cfg(target_arch = "aarch64")]
            Self::Neon => std::arch::is_aarch64_feature_detected!("dotprod"),
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => {
                std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vnni")
            }
            Self::Scalar => true,
        }
    }

    /// Number of dimensions per even/odd-split SIMD block for this kernel.
    fn block_dims(self) -> usize {
        match self {
            #[cfg(target_arch = "aarch64")]
            Self::Neon => 32,
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => 128,
            Self::Scalar => 2,
        }
    }

    #[inline]
    fn inner_product(self, query_i8: &[i8], query_head_sum: i32, doc: &[u8]) -> i32 {
        match self {
            #[cfg(target_arch = "aarch64")]
            Self::Neon => {
                let _ = query_head_sum;
                unsafe { aarch64::neon::inner_product4(&CB4_I8, query_i8, doc) }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => unsafe {
                x86_64::avx512::inner_product4(&CB4_I8, query_i8, query_head_sum, doc)
            },
            Self::Scalar => {
                let _ = query_head_sum;
                scalar::inner_product4(&CB4_I8, query_i8, doc)
            }
        }
    }
}

impl Default for Kernel4 {
    fn default() -> Self {
        #[cfg(target_arch = "aarch64")]
        if Self::Neon.is_available() {
            return Self::Neon;
        }
        #[cfg(target_arch = "x86_64")]
        if Self::Avx512.is_available() {
            return Self::Avx512;
        }
        Self::Scalar
    }
}

pub struct QueryDistance4 {
    kernel: Kernel4,
    similarity: VectorSimilarity,
    /// Query quantized symmetrically to `i8`, packed as `[even, odd]` per `kernel.block_dims()`
    /// block followed by a sequential tail.
    query_i8: Vec<i8>,
    /// Sum of `query_i8` elements in the full SIMD head blocks (used by AVX-512 `vpdpbusd`
    /// bias correction).
    query_head_sum: i32,
    l2_norm_sq: f64,
    error_mult: f32,
    dot_scale: f32,
}

impl QueryDistance4 {
    pub fn new(similarity: VectorSimilarity, query: Cow<'_, [f32]>) -> Self {
        Self::with_kernel(Kernel4::default(), similarity, query)
    }

    fn with_kernel(kernel: Kernel4, similarity: VectorSimilarity, query: Cow<'_, [f32]>) -> Self {
        let q = query.as_ref();
        assert_eq!(
            q.len() % 2,
            0,
            "RSLM4A requires dimensions to be a multiple of 2, got {}",
            q.len()
        );
        crate::assert_finite_vector(q);
        let query_norm = float32::l2_norm(q);
        let l2_norm_sq = (query_norm as f64).powi(2);
        let error_mult = match similarity {
            VectorSimilarity::Dot => 0.5,
            VectorSimilarity::Euclidean => 2.0,
        } * query_norm
            / ((q.len().max(2) - 1) as f32).sqrt();

        let q_max = q.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        let (q_scale, inv_q_scale) = if q_max > 0.0 && q_max.is_finite() {
            (q_max / 127.0, 127.0 / q_max)
        } else {
            (0.0, 0.0)
        };
        let quant = |x: f32| (x * inv_q_scale).round().clamp(-127.0, 127.0) as i8;

        let block_dims = kernel.block_dims();
        let full_dims = (q.len() / block_dims) * block_dims;
        let mut query_i8 = Vec::with_capacity(q.len());
        let mut query_head_sum = 0i32;
        for chunk in q[..full_dims].chunks_exact(block_dims) {
            for i in (0..block_dims).step_by(2) {
                let v = quant(chunk[i]);
                query_head_sum += v as i32;
                query_i8.push(v);
            }
            for i in (1..block_dims).step_by(2) {
                let v = quant(chunk[i]);
                query_head_sum += v as i32;
                query_i8.push(v);
            }
        }
        for &x in &q[full_dims..] {
            query_i8.push(quant(x));
        }

        Self {
            kernel,
            similarity,
            query_i8,
            query_head_sum,
            l2_norm_sq,
            error_mult,
            dot_scale: q_scale * CB4_SCALE,
        }
    }

    #[inline]
    fn distance_with_header(&self, hdr: Header, v: &[u8]) -> f64 {
        let ip = self
            .kernel
            .inner_product(&self.query_i8, self.query_head_sum, v);
        let dot = ip as f64 * self.dot_scale as f64 * hdr.scale as f64;
        let l2_dist = self.l2_norm_sq + (hdr.l2_norm as f64).powi(2) - 2.0 * dot;
        distance_from_l2(self.similarity, l2_dist)
    }
}

impl QueryVectorDistance for QueryDistance4 {
    fn distance(&self, vector: &[u8]) -> f64 {
        assert_eq!(vector.len(), Coder4::encoded_byte_len(self.query_i8.len()));
        let (hdr, v) = Header::decode(vector);
        self.distance_with_header(hdr, v)
    }

    fn estimated_distance(&self, vector: &[u8]) -> EstimatedDistance {
        assert_eq!(vector.len(), Coder4::encoded_byte_len(self.query_i8.len()));
        let (hdr, v) = Header::decode(vector);
        let error = self.error_mult as f64 * hdr.perp_error as f64;
        EstimatedDistance {
            distance: self.distance_with_header(hdr, v),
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
    use approx::assert_abs_diff_eq;
    use rand::{RngExt, SeedableRng};
    use rand_distr::{Distribution, StandardNormal};
    use rand_xoshiro::Xoshiro256PlusPlus;

    use crate::{
        F32VectorCoder, F32VectorCoding, QueryVectorDistance, VectorSimilarity, float32,
        prepare_vector,
    };

    use super::{
        CODEBOOK4, Codebook, Codebook1, Codebook2, Coder1, Coder2, Coder4, Header, Kernel4,
        QueryDistance1, QueryDistance2, QueryDistance4,
    };

    fn standard_normal_vec(rng: &mut Xoshiro256PlusPlus, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| StandardNormal.sample(rng)).collect()
    }

    fn unit_normal_vec(rng: &mut Xoshiro256PlusPlus, dim: usize) -> Vec<f32> {
        prepare_vector(standard_normal_vec(rng, dim), None, true, None)
    }

    /// Generate a pair of unit-normalized vectors whose components are marginally standard normal
    /// before normalization and whose expected cosine similarity is `rho`.
    fn correlated_unit_pair(
        rng: &mut Xoshiro256PlusPlus,
        dim: usize,
        rho: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let a_raw = standard_normal_vec(rng, dim);
        let scale = (1.0 - rho * rho).max(0.0).sqrt();
        let b_raw = a_raw
            .iter()
            .map(|&x| {
                let z: f32 = StandardNormal.sample(rng);
                rho * x + scale * z
            })
            .collect::<Vec<_>>();
        (
            prepare_vector(a_raw, None, true, None),
            prepare_vector(b_raw, None, true, None),
        )
    }

    /// Extract the stored [`Header`] and unpack the 4-bit codeword indices from an encoded RSLM1
    /// buffer (without relying on `decode_to`).
    fn unpack_encoded(encoded: &[u8]) -> (Header, Vec<usize>) {
        let (hdr, body) = Header::decode(encoded);
        let mut codes = Vec::with_capacity(body.len() * 2);
        for &byte in body {
            codes.push((byte & 0x0f) as usize);
            codes.push((byte >> 4) as usize);
        }
        (hdr, codes)
    }

    fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
        let n = xs.len() as f64;
        let mx = xs.iter().sum::<f64>() / n;
        let my = ys.iter().sum::<f64>() / n;
        let mut num = 0.0;
        let mut dx2 = 0.0;
        let mut dy2 = 0.0;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let dx = x - mx;
            let dy = y - my;
            num += dx * dy;
            dx2 += dx * dx;
            dy2 += dy * dy;
        }
        num / (dx2 * dy2).sqrt()
    }

    #[test]
    fn encode_byte_len_and_buffer() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_0001);
        for dim in [8, 16, 64, 128, 256, 512, 768, 1024] {
            let coder = F32VectorCoding::RSLM1A.coder(dim);
            let v = unit_normal_vec(&mut rng, dim);
            let expected_len = dim.div_ceil(8) + Header::LEN;
            assert_eq!(coder.byte_len(), expected_len, "dim={dim}");
            assert_eq!(coder.dimensions(), dim, "dim={dim}");

            let encoded = coder.encode(&v);
            assert_eq!(encoded.len(), expected_len, "dim={dim}");

            // Determinism.
            assert_eq!(coder.encode(&v), encoded, "dim={dim}");

            // `encode_to` must completely overwrite any pre-existing contents in `out`.
            let mut dirty = vec![0xffu8; expected_len];
            coder.encode_to(&v, &mut dirty);
            assert_eq!(dirty, encoded, "dim={dim}");
        }
    }

    #[test]
    fn encode_header_and_codes() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_0002);

        for dim in [64, 128, 256, 512] {
            let coder = Coder1::new(dim);
            for trial in 0..32 {
                let v = unit_normal_vec(&mut rng, dim);
                let encoded = coder.encode(&v);
                let (hdr, codes) = unpack_encoded(&encoded);

                assert_abs_diff_eq!(hdr.l2_norm, 1.0, epsilon = 1e-5);
                assert!(
                    hdr.scale.is_finite() && hdr.scale > 0.0,
                    "dim={dim} trial={trial}: bad scale={}",
                    hdr.scale
                );
                assert_eq!(codes.len(), dim / 4, "dim={dim} trial={trial}");

                let input_scale = (dim as f32).sqrt() / hdr.l2_norm;
                let mut recon_norm_sq = 0.0f64;
                let mut v_dot_q = 0.0f64;
                let mut residual_sq = 0.0f64;
                for (block_idx, (&code, chunk)) in
                    codes.iter().zip(v.as_chunks::<4>().0).enumerate()
                {
                    let scaled = [
                        chunk[0] * input_scale,
                        chunk[1] * input_scale,
                        chunk[2] * input_scale,
                        chunk[3] * input_scale,
                    ];
                    let best_mse = (0..16)
                        .map(|k| {
                            (0..4)
                                .map(|j| {
                                    let d = scaled[j] - Codebook1::BY_CODE[k][j];
                                    d * d
                                })
                                .sum::<f32>()
                        })
                        .min_by(f32::total_cmp)
                        .unwrap();
                    let chosen_mse: f32 = (0..4)
                        .map(|j| {
                            let d = scaled[j] - Codebook1::BY_CODE[code][j];
                            d * d
                        })
                        .sum();
                    assert_abs_diff_eq!(chosen_mse, best_mse, epsilon = 1e-5);

                    for (&c, &x) in Codebook1::BY_CODE[code].iter().zip(chunk) {
                        let c = c as f64;
                        recon_norm_sq += c * c;
                        v_dot_q += c * x as f64;
                        let r = hdr.scale as f64 * c - x as f64;
                        residual_sq += r * r;
                    }
                    assert!(code < 16, "dim={dim} trial={trial} block={block_idx}");
                }

                // `scale = ‖v‖² / ⟨v, q⟩`, so `scale * ⟨v, q⟩ == 1.0` for unit vectors.
                assert_abs_diff_eq!(hdr.scale as f64 * v_dot_q, 1.0, epsilon = 1e-4);

                // `perp_error` must match the L2 norm of the actual residual `scale * q - v`.
                assert_abs_diff_eq!(hdr.perp_error as f64, residual_sq.sqrt(), epsilon = 1e-4);

                // The quantized direction should align strongly with the original vector.
                let cos = v_dot_q / recon_norm_sq.sqrt();
                assert!(
                    cos > 0.65,
                    "dim={dim} trial={trial}: quantized cosine similarity {cos:.4} too low"
                );
            }
        }
    }

    #[test]
    fn encode_header_non_unit_norm() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_0009);
        const DIM: usize = 256;
        let coder = F32VectorCoding::RSLM1A.coder(DIM);

        for trial in 0..32 {
            let mag: f32 = rng.random_range(0.1f32..=10.0);
            let v: Vec<f32> = unit_normal_vec(&mut rng, DIM)
                .into_iter()
                .map(|x| x * mag)
                .collect();
            let want_norm = float32::l2_norm(&v);

            let encoded = coder.encode(&v);
            let (hdr, codes) = unpack_encoded(&encoded);
            assert_abs_diff_eq!(hdr.l2_norm, want_norm, epsilon = 1e-4 * want_norm);
            assert!(
                hdr.scale.is_finite() && hdr.scale > 0.0,
                "trial={trial}: bad scale={}",
                hdr.scale
            );

            let mut v_dot_q = 0.0f64;
            let mut residual_sq = 0.0f64;
            for (&code, chunk) in codes.iter().zip(v.as_chunks::<4>().0) {
                for (&c, &x) in Codebook1::BY_CODE[code].iter().zip(chunk) {
                    let c = c as f64;
                    v_dot_q += x as f64 * c;
                    let r = hdr.scale as f64 * c - x as f64;
                    residual_sq += r * r;
                }
            }
            let want_norm_sq = (want_norm as f64).powi(2);
            assert_abs_diff_eq!(
                hdr.scale as f64 * v_dot_q,
                want_norm_sq,
                epsilon = 1e-4 * want_norm_sq
            );
            assert_abs_diff_eq!(
                hdr.perp_error as f64,
                residual_sq.sqrt(),
                epsilon = 1e-4 * want_norm as f64
            );
        }
    }

    #[test]
    fn dot_self_and_opposite_distance() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_0004);
        const DIM: usize = 512;
        let coder = F32VectorCoding::RSLM1A.coder(DIM);

        for trial in 0..128 {
            let v = unit_normal_vec(&mut rng, DIM);
            let neg_v: Vec<f32> = v.iter().map(|&x| -x).collect();
            let encoded = coder.encode(&v);

            let self_dist = F32VectorCoding::RSLM1A
                .query_distance_asymmetric(VectorSimilarity::Dot, v.as_slice())
                .distance(&encoded);
            let opp_dist = F32VectorCoding::RSLM1A
                .query_distance_asymmetric(VectorSimilarity::Dot, neg_v.as_slice())
                .distance(&encoded);

            assert!(
                self_dist.is_finite() && (0.0..=1.0).contains(&self_dist),
                "trial={trial}: self_dist={self_dist} out of [0, 1]"
            );
            assert!(
                opp_dist.is_finite() && (0.0..=1.0).contains(&opp_dist),
                "trial={trial}: opp_dist={opp_dist} out of [0, 1]"
            );
            assert!(
                self_dist < 0.02,
                "trial={trial}: self_dist={self_dist} too large"
            );
            assert!(
                opp_dist > 0.98,
                "trial={trial}: opp_dist={opp_dist} too small"
            );
            assert!(
                self_dist < opp_dist,
                "trial={trial}: self_dist={self_dist} >= opp_dist={opp_dist}"
            );
        }
    }

    #[test]
    fn dot_distance_ordering() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_0005);
        const DIM: usize = 512;
        let coder = F32VectorCoding::RSLM1A.coder(DIM);
        const RHOS: [f32; 4] = [0.8, 0.3, 0.0, -0.8];

        for trial in 0..128 {
            let q_raw = standard_normal_vec(&mut rng, DIM);
            let q = prepare_vector(&q_raw, None, true, None);
            let qd = F32VectorCoding::RSLM1A
                .query_distance_asymmetric(VectorSimilarity::Dot, q.as_slice());

            let dists: Vec<f64> = RHOS
                .iter()
                .map(|&rho| {
                    let scale = (1.0 - rho * rho).sqrt();
                    let cand_raw: Vec<f32> = q_raw
                        .iter()
                        .map(|&x| {
                            let z: f32 = StandardNormal.sample(&mut rng);
                            rho * x + scale * z
                        })
                        .collect();
                    let cand = prepare_vector(cand_raw, None, true, None);
                    let d = qd.distance(&coder.encode(&cand));
                    assert!(
                        d.is_finite() && (0.0..=1.0).contains(&d),
                        "trial={trial} rho={rho}: distance {d} out of [0, 1]"
                    );
                    d
                })
                .collect();

            for w in dists.windows(2) {
                assert!(
                    w[0] < w[1],
                    "trial={trial}: expected strictly increasing distances for rhos {RHOS:?}, got {dists:?}"
                );
            }
        }
    }

    #[test]
    fn dot_distance_accuracy_correlated() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_0006);
        let exact_fn = VectorSimilarity::Dot.distance_f32();
        const TRIALS: usize = 512;

        for dim in [256, 512] {
            let coder = F32VectorCoding::RSLM1A.coder(dim);
            let mut exacts = Vec::with_capacity(TRIALS);
            let mut ests = Vec::with_capacity(TRIALS);
            let mut bias = 0.0f64;
            let mut mae = 0.0f64;

            for trial in 0..TRIALS {
                let rho: f32 = rng.random_range(-1.0f32..=1.0);
                let (q, d) = correlated_unit_pair(&mut rng, dim, rho);
                let exact = exact_fn.distance_f32(&q, &d);

                let encoded = coder.encode(&d);
                let est = F32VectorCoding::RSLM1A
                    .query_distance_asymmetric(VectorSimilarity::Dot, q.as_slice())
                    .distance(&encoded);

                assert!(
                    est.is_finite() && (0.0..=1.0).contains(&est),
                    "dim={dim} trial={trial}: distance {est} out of [0, 1]"
                );

                bias += est - exact;
                mae += (est - exact).abs();
                exacts.push(exact);
                ests.push(est);
            }

            bias /= TRIALS as f64;
            mae /= TRIALS as f64;
            let r = pearson_r(&exacts, &ests);
            assert!(
                bias.abs() < 0.01,
                "dim={dim}: bias={bias:.4} too large (mae={mae:.4}, r={r:.4})"
            );
            assert!(
                mae < 0.03,
                "dim={dim}: mae={mae:.4} too large (bias={bias:.4}, r={r:.4})"
            );
            assert!(
                r > 0.99,
                "dim={dim}: correlation r={r:.4} too low (bias={bias:.4}, mae={mae:.4})"
            );
        }
    }

    #[test]
    fn dot_distance_random_independent_pairs() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_0007);
        let exact_fn = VectorSimilarity::Dot.distance_f32();
        const TRIALS: usize = 128;

        for dim in [128, 256, 512, 768] {
            let coder = Coder1::new(dim);
            let mut mae = 0.0f64;
            for trial in 0..TRIALS {
                let q = unit_normal_vec(&mut rng, dim);
                let d = unit_normal_vec(&mut rng, dim);
                let exact = exact_fn.distance_f32(&q, &d);

                let encoded = coder.encode(&d);
                let qd = QueryDistance1::new(VectorSimilarity::Dot, q.as_slice().into());
                let est = qd.distance(&encoded);

                assert!(
                    est.is_finite() && (0.0..=1.0).contains(&est),
                    "dim={dim} trial={trial}: distance {est} out of [0, 1]"
                );
                let err = (est - exact).abs();
                assert!(
                    err < 0.15,
                    "dim={dim} trial={trial}: est={est:.4} exact={exact:.4} err={err:.4}"
                );
                mae += err;
            }
            mae /= TRIALS as f64;
            assert!(mae < 0.04, "dim={dim}: mae={mae:.4} too large");
        }
    }

    #[test]
    fn dot_bulk_distance_matches_single() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_0008);
        const DIM: usize = 256;
        let coder = F32VectorCoding::RSLM1A.coder(DIM);

        let q = unit_normal_vec(&mut rng, DIM);
        let qd =
            F32VectorCoding::RSLM1A.query_distance_asymmetric(VectorSimilarity::Dot, q.as_slice());

        let docs: Vec<Vec<u8>> = (0..32)
            .map(|_| coder.encode(&unit_normal_vec(&mut rng, DIM)))
            .collect();
        let doc_refs: Vec<&[u8]> = docs.iter().map(Vec::as_slice).collect();

        let mut bulk = vec![0.0f64; docs.len()];
        qd.bulk_distance(&doc_refs, &mut bulk);

        for (i, (doc, &got)) in doc_refs.iter().zip(bulk.iter()).enumerate() {
            assert_eq!(got, qd.distance(doc), "doc index {i}");
        }
    }

    #[test]
    fn euclidean_self_distance() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_000a);
        const DIM: usize = 512;
        let coder = F32VectorCoding::RSLM1A.coder(DIM);

        for trial in 0..64 {
            let v = standard_normal_vec(&mut rng, DIM);
            let norm_sq = (float32::l2_norm(&v) as f64).powi(2);
            let encoded = coder.encode(&v);
            let dist = F32VectorCoding::RSLM1A
                .query_distance_asymmetric(VectorSimilarity::Euclidean, v.as_slice())
                .distance(&encoded);

            assert!(dist.is_finite(), "trial={trial}: non-finite {dist}");
            assert!(
                dist.abs() < norm_sq * 0.02,
                "trial={trial}: self dist={dist} too far from 0 (norm_sq={norm_sq})"
            );
        }
    }

    #[test]
    fn euclidean_distance_ordering() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_000b);
        const DIM: usize = 512;
        let coder = F32VectorCoding::RSLM1A.coder(DIM);

        for trial in 0..128 {
            let q = standard_normal_vec(&mut rng, DIM);
            let qd = F32VectorCoding::RSLM1A
                .query_distance_asymmetric(VectorSimilarity::Euclidean, q.as_slice());

            // Add increasing levels of Gaussian noise so true squared L2 grows monotonically.
            let noise_levels = [0.25f32, 0.75, 1.5, 3.0];
            let dists: Vec<f64> = noise_levels
                .iter()
                .map(|&sigma| {
                    let cand: Vec<f32> = q
                        .iter()
                        .map(|&x| {
                            let z: f32 = StandardNormal.sample(&mut rng);
                            x + sigma * z
                        })
                        .collect();
                    let d = qd.distance(&coder.encode(&cand));
                    assert!(d.is_finite(), "trial={trial} sigma={sigma}: {d}");
                    d
                })
                .collect();

            for w in dists.windows(2) {
                assert!(
                    w[0] < w[1],
                    "trial={trial}: expected strictly increasing distances for sigmas {noise_levels:?}, got {dists:?}"
                );
            }
        }
    }

    #[test]
    fn euclidean_distance_accuracy() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_000c);
        let exact_fn = VectorSimilarity::Euclidean.distance_f32();
        const TRIALS: usize = 256;

        for dim in [256, 512] {
            let coder = F32VectorCoding::RSLM1A.coder(dim);
            let mut exacts = Vec::with_capacity(TRIALS);
            let mut ests = Vec::with_capacity(TRIALS);
            let mut norm_bias = 0.0f64;
            let mut norm_mae = 0.0f64;

            for trial in 0..TRIALS {
                let rho: f32 = rng.random_range(-1.0f32..=1.0);
                let (q_unit, d_unit) = correlated_unit_pair(&mut rng, dim, rho);
                let q_mag: f32 = rng.random_range(0.5f32..=3.0);
                let d_mag: f32 = rng.random_range(0.5f32..=3.0);
                let q: Vec<f32> = q_unit.into_iter().map(|x| x * q_mag).collect();
                let d: Vec<f32> = d_unit.into_iter().map(|x| x * d_mag).collect();

                let exact = exact_fn.distance_f32(&q, &d);
                let encoded = coder.encode(&d);
                let est = F32VectorCoding::RSLM1A
                    .query_distance_asymmetric(VectorSimilarity::Euclidean, q.as_slice())
                    .distance(&encoded);
                assert!(est.is_finite(), "dim={dim} trial={trial}: non-finite {est}");

                // Normalize error by 2‖q‖‖d‖ so errors are comparable across magnitudes.
                let scale = 2.0 * q_mag as f64 * d_mag as f64;
                norm_bias += (est - exact) / scale;
                norm_mae += ((est - exact) / scale).abs();
                exacts.push(exact);
                ests.push(est);
            }

            norm_bias /= TRIALS as f64;
            norm_mae /= TRIALS as f64;
            let r = pearson_r(&exacts, &ests);
            assert!(
                norm_bias.abs() < 0.02,
                "dim={dim}: norm_bias={norm_bias:.4} too large (mae={norm_mae:.4}, r={r:.4})"
            );
            assert!(
                norm_mae < 0.05,
                "dim={dim}: norm_mae={norm_mae:.4} too large (bias={norm_bias:.4}, r={r:.4})"
            );
            assert!(
                r > 0.98,
                "dim={dim}: correlation r={r:.4} too low (bias={norm_bias:.4}, mae={norm_mae:.4})"
            );
        }
    }

    #[test]
    fn euclidean_bulk_distance_matches_single() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_000d);
        const DIM: usize = 256;
        let coder = F32VectorCoding::RSLM1A.coder(DIM);

        let q = standard_normal_vec(&mut rng, DIM);
        let qd = F32VectorCoding::RSLM1A
            .query_distance_asymmetric(VectorSimilarity::Euclidean, q.as_slice());

        let docs: Vec<Vec<u8>> = (0..32)
            .map(|_| coder.encode(&standard_normal_vec(&mut rng, DIM)))
            .collect();
        let doc_refs: Vec<&[u8]> = docs.iter().map(Vec::as_slice).collect();

        let mut bulk = vec![0.0f64; docs.len()];
        qd.bulk_distance(&doc_refs, &mut bulk);

        for (i, (doc, &got)) in doc_refs.iter().zip(bulk.iter()).enumerate() {
            assert_eq!(got, qd.distance(doc), "doc index {i}");
        }
    }

    /// Dot distance on centered unit vectors should still estimate the angular distance between
    /// the original unit vectors, because centering is a shared translation that cancels in
    /// squared L2 distance.
    #[test]
    fn centered_dot_distance() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_000e);
        const DIM: usize = 512;
        let coder = F32VectorCoding::RSLM1A.coder(DIM);
        const TRIALS: usize = 128;

        // Shared mean direction, like real embeddings whose vectors lie in a cone.
        let mean_dir = unit_normal_vec(&mut rng, DIM);
        let center: Vec<f32> = mean_dir.iter().map(|&x| x * 0.5).collect();
        let exact_fn = VectorSimilarity::Dot.distance_f32();
        let mut mae = 0.0f64;

        for trial in 0..TRIALS {
            let mut gen_vec = || {
                let noise = unit_normal_vec(&mut rng, DIM);
                let v: Vec<f32> = mean_dir.iter().zip(&noise).map(|(m, n)| m + n).collect();
                prepare_vector(v, None, true, None)
            };
            let (q, d) = (gen_vec(), gen_vec());
            let expected = exact_fn.distance_f32(&q, &d);
            let q_centered = prepare_vector(&q, None, false, Some(&center));
            let d_centered = prepare_vector(&d, None, false, Some(&center));

            let est = F32VectorCoding::RSLM1A
                .query_distance_asymmetric(VectorSimilarity::Dot, q_centered.as_slice())
                .distance(&coder.encode(&d_centered));
            assert!(
                est.is_finite() && (0.0..=1.0).contains(&est),
                "trial={trial}: centered dot est={est} out of [0, 1]"
            );
            let err = (est - expected).abs();
            assert!(
                err < 0.08,
                "trial={trial}: est={est:.4} expected={expected:.4} err={err:.4}"
            );
            mae += err;
        }
        mae /= TRIALS as f64;
        assert!(mae < 0.025, "centered dot mae={mae:.4} too large");
    }

    #[test]
    fn centered_euclidean_distance() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_000f);
        const DIM: usize = 512;
        let coder = F32VectorCoding::RSLM1A.coder(DIM);
        const TRIALS: usize = 64;

        let center: Vec<f32> = standard_normal_vec(&mut rng, DIM)
            .into_iter()
            .map(|x| x * 2.0)
            .collect();
        let exact_fn = VectorSimilarity::Euclidean.distance_f32();
        let mut exacts = Vec::with_capacity(TRIALS);
        let mut ests = Vec::with_capacity(TRIALS);

        for trial in 0..TRIALS {
            let q: Vec<f32> = center
                .iter()
                .map(|&c| {
                    let z: f32 = StandardNormal.sample(&mut rng);
                    c + z
                })
                .collect();
            let d: Vec<f32> = center
                .iter()
                .map(|&c| {
                    let z: f32 = StandardNormal.sample(&mut rng);
                    c + z
                })
                .collect();
            let exact = exact_fn.distance_f32(&q, &d);

            let q_centered = prepare_vector(&q, None, false, Some(&center));
            let d_centered = prepare_vector(&d, None, false, Some(&center));
            let est = F32VectorCoding::RSLM1A
                .query_distance_asymmetric(VectorSimilarity::Euclidean, q_centered.as_slice())
                .distance(&coder.encode(&d_centered));

            assert!(
                est.is_finite(),
                "trial={trial}: non-finite centered euclidean {est}"
            );
            exacts.push(exact);
            ests.push(est);
        }
        let r = pearson_r(&exacts, &ests);
        assert!(r > 0.85, "centered euclidean correlation r={r:.4} too low");
    }

    /// Statistical error bounds returned by `estimated_distance` should correspond to Z = 1.0
    /// (~68% at 1σ, ~95% at 1.96σ, >98% at 3σ) for both `RSLM1A` and `RSLM2A` across both
    /// similarity functions, with `RSLM2A` producing strictly tighter bounds than `RSLM1A`.
    #[test]
    fn estimated_distance_error_bounds() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x251a_0010);
        const DIM: usize = 512;
        const TRIALS: usize = 1024;

        for sim in VectorSimilarity::all() {
            let exact_fn = sim.distance_f32();
            let mut mean_err_bound = [0.0f64; 2];

            for (idx, coding) in [F32VectorCoding::RSLM1A, F32VectorCoding::RSLM2A]
                .into_iter()
                .enumerate()
            {
                let coder = coding.coder(DIM);
                let mut z1 = 0usize;
                let mut z2 = 0usize;
                let mut z3 = 0usize;
                let mut err_sum = 0.0f64;

                for trial in 0..TRIALS {
                    let (q, d) = if sim.angular() {
                        (
                            unit_normal_vec(&mut rng, DIM),
                            unit_normal_vec(&mut rng, DIM),
                        )
                    } else {
                        (
                            standard_normal_vec(&mut rng, DIM),
                            standard_normal_vec(&mut rng, DIM),
                        )
                    };
                    let exact = exact_fn.distance_f32(&q, &d);
                    let encoded = coder.encode(&d);
                    let qd = coding.query_distance_asymmetric(sim, q.as_slice());

                    let dist = qd.distance(&encoded);
                    let est = qd.estimated_distance(&encoded);
                    assert_eq!(est.distance, dist, "{coding} {sim:?} trial={trial}");
                    assert!(
                        est.error.is_finite() && est.error > 0.0,
                        "{coding} {sim:?} trial={trial}: bad error bound {}",
                        est.error
                    );

                    let abs_err = (exact - est.distance).abs();
                    if abs_err <= est.error {
                        z1 += 1;
                    }
                    if abs_err <= 1.96 * est.error {
                        z2 += 1;
                    }
                    if abs_err <= 3.0 * est.error {
                        z3 += 1;
                    }
                    err_sum += est.error;
                }

                let cov1 = z1 as f64 / TRIALS as f64;
                let cov2 = z2 as f64 / TRIALS as f64;
                let cov3 = z3 as f64 / TRIALS as f64;
                assert!(
                    (0.60..=0.76).contains(&cov1),
                    "{coding} {sim:?}: Z=1.00 coverage {cov1:.4} out of expected range"
                );
                assert!(
                    (0.91..=0.98).contains(&cov2),
                    "{coding} {sim:?}: Z=1.96 coverage {cov2:.4} out of expected range"
                );
                assert!(
                    cov3 > 0.985,
                    "{coding} {sim:?}: Z=3.00 coverage {cov3:.4} too low"
                );
                mean_err_bound[idx] = err_sum / TRIALS as f64;
            }

            assert!(
                mean_err_bound[1] < mean_err_bound[0] * 0.6,
                "{sim:?}: expected RSLM2A error bound ({:.5}) << RSLM1A ({:.5})",
                mean_err_bound[1],
                mean_err_bound[0]
            );
        }
    }

    mod rslm2a {
        use super::*;

        #[test]
        fn encode_byte_len_and_buffer() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_0001);

            for dim in [4, 8, 12, 16, 64, 128, 256, 512, 768, 1024] {
                let coder = F32VectorCoding::RSLM2A.coder(dim);
                let v = unit_normal_vec(&mut rng, dim);
                let expected_len = dim.div_ceil(4) + Header::LEN;
                assert_eq!(coder.byte_len(), expected_len, "dim={dim}");
                assert_eq!(coder.dimensions(), dim, "dim={dim}");

                let encoded = coder.encode(&v);
                assert_eq!(encoded.len(), expected_len, "dim={dim}");
                assert_eq!(coder.encode(&v), encoded, "dim={dim}");

                let mut dirty = vec![0xffu8; expected_len];
                coder.encode_to(&v, &mut dirty);
                assert_eq!(dirty, encoded, "dim={dim}");
            }
        }

        #[test]
        fn encode_header_and_codes() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_0002);

            for dim in [64, 128, 256, 512] {
                let coder = Coder2::new(dim);
                for trial in 0..32 {
                    let v = unit_normal_vec(&mut rng, dim);
                    let encoded = coder.encode(&v);
                    let (hdr, codes) = unpack_encoded(&encoded);

                    assert_abs_diff_eq!(hdr.l2_norm, 1.0, epsilon = 1e-5);
                    assert!(
                        hdr.scale.is_finite() && hdr.scale > 0.0,
                        "dim={dim} trial={trial}: bad scale={}",
                        hdr.scale
                    );
                    assert_eq!(codes.len(), dim / 2, "dim={dim} trial={trial}");

                    let input_scale = (dim as f32).sqrt() / hdr.l2_norm;
                    let mut recon_norm_sq = 0.0f64;
                    let mut v_dot_q = 0.0f64;
                    let mut residual_sq = 0.0f64;
                    for (block_idx, (&code, chunk)) in
                        codes.iter().zip(v.as_chunks::<2>().0).enumerate()
                    {
                        let scaled = [chunk[0] * input_scale, chunk[1] * input_scale];
                        let best_mse = (0..16)
                            .map(|k| {
                                (0..2)
                                    .map(|j| {
                                        let d = scaled[j] - Codebook2::BY_CODE[k][j];
                                        d * d
                                    })
                                    .sum::<f32>()
                            })
                            .min_by(f32::total_cmp)
                            .unwrap();
                        let chosen_mse: f32 = (0..2)
                            .map(|j| {
                                let d = scaled[j] - Codebook2::BY_CODE[code][j];
                                d * d
                            })
                            .sum();
                        assert_abs_diff_eq!(chosen_mse, best_mse, epsilon = 1e-5);

                        for (&c, &x) in Codebook2::BY_CODE[code].iter().zip(chunk) {
                            let c = c as f64;
                            recon_norm_sq += c * c;
                            v_dot_q += x as f64 * c;
                            let r = hdr.scale as f64 * c - x as f64;
                            residual_sq += r * r;
                        }
                        assert!(code < 16, "dim={dim} trial={trial} block={block_idx}");
                    }

                    // `scale = ‖v‖² / ⟨v, q⟩`, so `scale * ⟨v, q⟩ == 1.0` for unit vectors.
                    assert_abs_diff_eq!(hdr.scale as f64 * v_dot_q, 1.0, epsilon = 1e-4);

                    // `perp_error` must match the L2 norm of the actual residual `scale * q - v`.
                    assert_abs_diff_eq!(hdr.perp_error as f64, residual_sq.sqrt(), epsilon = 1e-4);

                    // 2-bit 2D VQ should achieve substantially higher cosine alignment than 1-bit.
                    let cos = v_dot_q / recon_norm_sq.sqrt();
                    assert!(
                        cos > 0.88,
                        "dim={dim} trial={trial}: quantized cosine similarity {cos:.4} too low"
                    );
                }
            }
        }

        #[test]
        fn encode_header_non_unit_norm() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_0003);
            const DIM: usize = 256;
            let coder = F32VectorCoding::RSLM2A.coder(DIM);

            for trial in 0..32 {
                let mag: f32 = rng.random_range(0.1f32..=10.0);
                let v: Vec<f32> = unit_normal_vec(&mut rng, DIM)
                    .into_iter()
                    .map(|x| x * mag)
                    .collect();
                let want_norm = float32::l2_norm(&v);

                let encoded = coder.encode(&v);
                let (hdr, codes) = unpack_encoded(&encoded);
                assert_abs_diff_eq!(hdr.l2_norm, want_norm, epsilon = 1e-4 * want_norm);
                assert!(
                    hdr.scale.is_finite() && hdr.scale > 0.0,
                    "trial={trial}: bad scale={}",
                    hdr.scale
                );

                let mut v_dot_q = 0.0f64;
                let mut residual_sq = 0.0f64;
                for (&code, chunk) in codes.iter().zip(v.as_chunks::<2>().0) {
                    for (&c, &x) in Codebook2::BY_CODE[code].iter().zip(chunk) {
                        let c = c as f64;
                        v_dot_q += x as f64 * c;
                        let r = hdr.scale as f64 * c - x as f64;
                        residual_sq += r * r;
                    }
                }
                let want_norm_sq = (want_norm as f64).powi(2);
                assert_abs_diff_eq!(
                    hdr.scale as f64 * v_dot_q,
                    want_norm_sq,
                    epsilon = 1e-4 * want_norm_sq
                );
                assert_abs_diff_eq!(
                    hdr.perp_error as f64,
                    residual_sq.sqrt(),
                    epsilon = 1e-4 * want_norm as f64
                );
            }
        }

        #[test]
        fn dot_self_and_opposite_distance() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_0004);
            const DIM: usize = 512;
            let coder = F32VectorCoding::RSLM2A.coder(DIM);

            for trial in 0..128 {
                let v = unit_normal_vec(&mut rng, DIM);
                let neg_v: Vec<f32> = v.iter().map(|&x| -x).collect();
                let encoded = coder.encode(&v);

                let self_dist = F32VectorCoding::RSLM2A
                    .query_distance_asymmetric(VectorSimilarity::Dot, v.as_slice())
                    .distance(&encoded);
                let opp_dist = F32VectorCoding::RSLM2A
                    .query_distance_asymmetric(VectorSimilarity::Dot, neg_v.as_slice())
                    .distance(&encoded);

                assert!(
                    self_dist.is_finite() && (0.0..=1.0).contains(&self_dist),
                    "trial={trial}: self_dist={self_dist} out of [0, 1]"
                );
                assert!(
                    opp_dist.is_finite() && (0.0..=1.0).contains(&opp_dist),
                    "trial={trial}: opp_dist={opp_dist} out of [0, 1]"
                );
                assert!(
                    self_dist < 0.02,
                    "trial={trial}: self_dist={self_dist} too large"
                );
                assert!(
                    opp_dist > 0.98,
                    "trial={trial}: opp_dist={opp_dist} too small"
                );
                assert!(self_dist < opp_dist);
            }
        }

        #[test]
        fn dot_distance_ordering() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_0005);
            const DIM: usize = 512;
            let coder = F32VectorCoding::RSLM2A.coder(DIM);
            const RHOS: [f32; 4] = [0.8, 0.3, 0.0, -0.8];

            for trial in 0..128 {
                let q_raw = standard_normal_vec(&mut rng, DIM);
                let q = prepare_vector(&q_raw, None, true, None);
                let qd = F32VectorCoding::RSLM2A
                    .query_distance_asymmetric(VectorSimilarity::Dot, q.as_slice());

                let dists: Vec<f64> = RHOS
                    .iter()
                    .map(|&rho| {
                        let scale = (1.0 - rho * rho).sqrt();
                        let cand_raw: Vec<f32> = q_raw
                            .iter()
                            .map(|&x| {
                                let z: f32 = StandardNormal.sample(&mut rng);
                                rho * x + scale * z
                            })
                            .collect();
                        let cand = prepare_vector(cand_raw, None, true, None);
                        let d = qd.distance(&coder.encode(&cand));
                        assert!(
                            d.is_finite() && (0.0..=1.0).contains(&d),
                            "trial={trial} rho={rho}: distance {d} out of [0, 1]"
                        );
                        d
                    })
                    .collect();

                for w in dists.windows(2) {
                    assert!(
                        w[0] < w[1],
                        "trial={trial}: expected strictly increasing distances for rhos {RHOS:?}, got {dists:?}"
                    );
                }
            }
        }

        #[test]
        fn dot_distance_accuracy_correlated() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_0006);
            let exact_fn = VectorSimilarity::Dot.distance_f32();
            const TRIALS: usize = 512;

            for dim in [256, 512] {
                let coder2 = F32VectorCoding::RSLM2A.coder(dim);
                let coder1 = F32VectorCoding::RSLM1A.coder(dim);
                let mut exacts = Vec::with_capacity(TRIALS);
                let mut ests = Vec::with_capacity(TRIALS);
                let mut bias = 0.0f64;
                let mut mae = 0.0f64;
                let mut mae_1a = 0.0f64;

                for trial in 0..TRIALS {
                    let rho: f32 = rng.random_range(-1.0f32..=1.0);
                    let (q, d) = correlated_unit_pair(&mut rng, dim, rho);
                    let exact = exact_fn.distance_f32(&q, &d);

                    let est = F32VectorCoding::RSLM2A
                        .query_distance_asymmetric(VectorSimilarity::Dot, q.as_slice())
                        .distance(&coder2.encode(&d));
                    let est_1a = F32VectorCoding::RSLM1A
                        .query_distance_asymmetric(VectorSimilarity::Dot, q.as_slice())
                        .distance(&coder1.encode(&d));

                    assert!(
                        est.is_finite() && (0.0..=1.0).contains(&est),
                        "dim={dim} trial={trial}: distance {est} out of [0, 1]"
                    );

                    bias += est - exact;
                    mae += (est - exact).abs();
                    mae_1a += (est_1a - exact).abs();
                    exacts.push(exact);
                    ests.push(est);
                }

                bias /= TRIALS as f64;
                mae /= TRIALS as f64;
                mae_1a /= TRIALS as f64;
                let r = pearson_r(&exacts, &ests);
                assert!(
                    bias.abs() < 0.005,
                    "dim={dim}: bias={bias:.4} too large (mae={mae:.4}, r={r:.4})"
                );
                assert!(
                    mae < 0.015,
                    "dim={dim}: mae={mae:.4} too large (bias={bias:.4}, r={r:.4})"
                );
                assert!(
                    mae < mae_1a * 0.65,
                    "dim={dim}: RSLM2A mae={mae:.4} should beat RSLM1A mae={mae_1a:.4}"
                );
                assert!(
                    r > 0.998,
                    "dim={dim}: correlation r={r:.5} too low (bias={bias:.4}, mae={mae:.4})"
                );
            }
        }

        #[test]
        fn dot_distance_random_independent_pairs() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_0007);
            let exact_fn = VectorSimilarity::Dot.distance_f32();
            const TRIALS: usize = 128;

            for dim in [128, 256, 512, 768] {
                let coder = Coder2::new(dim);
                let mut mae = 0.0f64;
                for trial in 0..TRIALS {
                    let q = unit_normal_vec(&mut rng, dim);
                    let d = unit_normal_vec(&mut rng, dim);
                    let exact = exact_fn.distance_f32(&q, &d);

                    let encoded = coder.encode(&d);
                    let qd = QueryDistance2::new(VectorSimilarity::Dot, q.as_slice().into());
                    let est = qd.distance(&encoded);

                    assert!(
                        est.is_finite() && (0.0..=1.0).contains(&est),
                        "dim={dim} trial={trial}: distance {est} out of [0, 1]"
                    );
                    let err = (est - exact).abs();
                    assert!(
                        err < 0.08,
                        "dim={dim} trial={trial}: est={est:.4} exact={exact:.4} err={err:.4}"
                    );
                    mae += err;
                }
                mae /= TRIALS as f64;
                assert!(mae < 0.018, "dim={dim}: mae={mae:.4} too large");
            }
        }

        #[test]
        fn euclidean_self_distance() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_0008);
            const DIM: usize = 512;
            let coder = F32VectorCoding::RSLM2A.coder(DIM);

            for trial in 0..64 {
                let v = standard_normal_vec(&mut rng, DIM);
                let norm_sq = (float32::l2_norm(&v) as f64).powi(2);
                let encoded = coder.encode(&v);
                let dist = F32VectorCoding::RSLM2A
                    .query_distance_asymmetric(VectorSimilarity::Euclidean, v.as_slice())
                    .distance(&encoded);

                assert!(dist.is_finite(), "trial={trial}: non-finite {dist}");
                assert!(
                    dist.abs() < norm_sq * 0.01,
                    "trial={trial}: self dist={dist} too far from 0 (norm_sq={norm_sq})"
                );
            }
        }

        #[test]
        fn euclidean_distance_ordering() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_0009);
            const DIM: usize = 512;
            let coder = F32VectorCoding::RSLM2A.coder(DIM);

            for trial in 0..128 {
                let q = standard_normal_vec(&mut rng, DIM);
                let qd = F32VectorCoding::RSLM2A
                    .query_distance_asymmetric(VectorSimilarity::Euclidean, q.as_slice());

                let noise_levels = [0.25f32, 0.75, 1.5, 3.0];
                let dists: Vec<f64> = noise_levels
                    .iter()
                    .map(|&sigma| {
                        let cand: Vec<f32> = q
                            .iter()
                            .map(|&x| {
                                let z: f32 = StandardNormal.sample(&mut rng);
                                x + sigma * z
                            })
                            .collect();
                        let d = qd.distance(&coder.encode(&cand));
                        assert!(d.is_finite(), "trial={trial} sigma={sigma}: {d}");
                        d
                    })
                    .collect();

                for w in dists.windows(2) {
                    assert!(
                        w[0] < w[1],
                        "trial={trial}: expected strictly increasing distances for sigmas {noise_levels:?}, got {dists:?}"
                    );
                }
            }
        }

        #[test]
        fn euclidean_distance_accuracy() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_000a);
            let exact_fn = VectorSimilarity::Euclidean.distance_f32();
            const TRIALS: usize = 256;

            for dim in [256, 512] {
                let coder = F32VectorCoding::RSLM2A.coder(dim);
                let mut exacts = Vec::with_capacity(TRIALS);
                let mut ests = Vec::with_capacity(TRIALS);
                let mut norm_bias = 0.0f64;
                let mut norm_mae = 0.0f64;

                for trial in 0..TRIALS {
                    let rho: f32 = rng.random_range(-1.0f32..=1.0);
                    let (q_unit, d_unit) = correlated_unit_pair(&mut rng, dim, rho);
                    let q_mag: f32 = rng.random_range(0.5f32..=3.0);
                    let d_mag: f32 = rng.random_range(0.5f32..=3.0);
                    let q: Vec<f32> = q_unit.into_iter().map(|x| x * q_mag).collect();
                    let d: Vec<f32> = d_unit.into_iter().map(|x| x * d_mag).collect();

                    let exact = exact_fn.distance_f32(&q, &d);
                    let encoded = coder.encode(&d);
                    let est = F32VectorCoding::RSLM2A
                        .query_distance_asymmetric(VectorSimilarity::Euclidean, q.as_slice())
                        .distance(&encoded);
                    assert!(est.is_finite(), "dim={dim} trial={trial}: non-finite {est}");

                    let scale = 2.0 * q_mag as f64 * d_mag as f64;
                    norm_bias += (est - exact) / scale;
                    norm_mae += ((est - exact) / scale).abs();
                    exacts.push(exact);
                    ests.push(est);
                }

                norm_bias /= TRIALS as f64;
                norm_mae /= TRIALS as f64;
                let r = pearson_r(&exacts, &ests);
                assert!(
                    norm_bias.abs() < 0.01,
                    "dim={dim}: norm_bias={norm_bias:.4} too large (mae={norm_mae:.4}, r={r:.4})"
                );
                assert!(
                    norm_mae < 0.025,
                    "dim={dim}: norm_mae={norm_mae:.4} too large (bias={norm_bias:.4}, r={r:.4})"
                );
                assert!(
                    r > 0.995,
                    "dim={dim}: correlation r={r:.5} too low (bias={norm_bias:.4}, mae={norm_mae:.4})"
                );
            }
        }

        #[test]
        fn centered_dot_and_euclidean_distance() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_000b);
            const DIM: usize = 512;
            let coder = F32VectorCoding::RSLM2A.coder(DIM);
            const TRIALS: usize = 128;

            let mean_dir = unit_normal_vec(&mut rng, DIM);
            let dot_center: Vec<f32> = mean_dir.iter().map(|&x| x * 0.5).collect();
            let exact_dot = VectorSimilarity::Dot.distance_f32();
            let mut dot_mae = 0.0f64;

            for trial in 0..TRIALS {
                let mut gen_vec = || {
                    let noise = unit_normal_vec(&mut rng, DIM);
                    let v: Vec<f32> = mean_dir.iter().zip(&noise).map(|(m, n)| m + n).collect();
                    prepare_vector(v, None, true, None)
                };
                let (q, d) = (gen_vec(), gen_vec());
                let expected = exact_dot.distance_f32(&q, &d);

                let q_c = prepare_vector(&q, None, false, Some(&dot_center));
                let d_c = prepare_vector(&d, None, false, Some(&dot_center));
                let est = F32VectorCoding::RSLM2A
                    .query_distance_asymmetric(VectorSimilarity::Dot, q_c.as_slice())
                    .distance(&coder.encode(&d_c));

                assert!(
                    est.is_finite() && (0.0..=1.0).contains(&est),
                    "trial={trial}: centered dot est={est} out of [0, 1]"
                );
                let err = (est - expected).abs();
                assert!(
                    err < 0.04,
                    "trial={trial}: est={est:.4} expected={expected:.4} err={err:.4}"
                );
                dot_mae += err;
            }
            dot_mae /= TRIALS as f64;
            assert!(dot_mae < 0.01, "centered dot mae={dot_mae:.4} too large");

            let l2_center: Vec<f32> = standard_normal_vec(&mut rng, DIM)
                .into_iter()
                .map(|x| x * 2.0)
                .collect();
            let exact_l2 = VectorSimilarity::Euclidean.distance_f32();
            let mut exacts = Vec::with_capacity(TRIALS);
            let mut ests = Vec::with_capacity(TRIALS);

            for trial in 0..TRIALS {
                let q: Vec<f32> = l2_center
                    .iter()
                    .map(|&c| {
                        let z: f32 = StandardNormal.sample(&mut rng);
                        c + z
                    })
                    .collect();
                let d: Vec<f32> = l2_center
                    .iter()
                    .map(|&c| {
                        let z: f32 = StandardNormal.sample(&mut rng);
                        c + z
                    })
                    .collect();
                let exact = exact_l2.distance_f32(&q, &d);

                let q_c = prepare_vector(&q, None, false, Some(&l2_center));
                let d_c = prepare_vector(&d, None, false, Some(&l2_center));
                let est = F32VectorCoding::RSLM2A
                    .query_distance_asymmetric(VectorSimilarity::Euclidean, q_c.as_slice())
                    .distance(&coder.encode(&d_c));
                assert!(
                    est.is_finite(),
                    "trial={trial}: non-finite centered l2 {est}"
                );
                exacts.push(exact);
                ests.push(est);
            }
            let r = pearson_r(&exacts, &ests);
            assert!(r > 0.96, "centered euclidean correlation r={r:.4} too low");
        }

        #[test]
        fn bulk_distance_matches_single() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x252a_000c);
            const DIM: usize = 256;
            let coder = F32VectorCoding::RSLM2A.coder(DIM);

            for sim in VectorSimilarity::all() {
                assert!(
                    F32VectorCoding::RSLM2A
                        .distance_symmetric(sim, DIM)
                        .is_none()
                );

                let q = if sim.angular() {
                    unit_normal_vec(&mut rng, DIM)
                } else {
                    standard_normal_vec(&mut rng, DIM)
                };
                let qd = F32VectorCoding::RSLM2A.query_distance_asymmetric(sim, q.as_slice());

                let docs: Vec<Vec<u8>> = (0..32)
                    .map(|_| {
                        let v = if sim.angular() {
                            unit_normal_vec(&mut rng, DIM)
                        } else {
                            standard_normal_vec(&mut rng, DIM)
                        };
                        coder.encode(&v)
                    })
                    .collect();
                let doc_refs: Vec<&[u8]> = docs.iter().map(Vec::as_slice).collect();

                let mut bulk = vec![0.0f64; docs.len()];
                qd.bulk_distance(&doc_refs, &mut bulk);

                for (i, (doc, &got)) in doc_refs.iter().zip(bulk.iter()).enumerate() {
                    assert_eq!(got, qd.distance(doc), "{sim:?} doc index {i}");
                }
            }
        }
    }

    mod rslm4a {
        use super::*;

        #[test]
        fn encode_byte_len_and_buffer() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x254a_0001);

            for dim in [2, 4, 16, 30, 32, 34, 64, 128, 256, 512, 768, 1024] {
                let coder = F32VectorCoding::RSLM4A.coder(dim);
                let v = unit_normal_vec(&mut rng, dim);
                let expected_len = dim.div_ceil(2) + Header::LEN;
                assert_eq!(coder.byte_len(), expected_len, "dim={dim}");
                assert_eq!(coder.dimensions(), dim, "dim={dim}");

                let encoded = coder.encode(&v);
                assert_eq!(encoded.len(), expected_len, "dim={dim}");
                assert_eq!(coder.encode(&v), encoded, "dim={dim}");

                let mut dirty = vec![0xffu8; expected_len];
                coder.encode_to(&v, &mut dirty);
                assert_eq!(dirty, encoded, "dim={dim}");
            }
        }

        #[test]
        fn encode_header_and_codes() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x254a_0002);

            for dim in [32, 64, 128, 256, 512] {
                let coder = Coder4::new(dim);
                for trial in 0..32 {
                    let v = unit_normal_vec(&mut rng, dim);
                    let encoded = coder.encode(&v);
                    let (hdr, codes) = unpack_encoded(&encoded);

                    assert_abs_diff_eq!(hdr.l2_norm, 1.0, epsilon = 1e-5);
                    assert!(
                        hdr.scale.is_finite() && hdr.scale > 0.0,
                        "dim={dim} trial={trial}: bad scale={}",
                        hdr.scale
                    );
                    assert_eq!(codes.len(), dim, "dim={dim} trial={trial}");

                    let input_scale = (dim as f32).sqrt() / hdr.l2_norm;
                    let mut recon_norm_sq = 0.0f64;
                    let mut v_dot_q = 0.0f64;
                    let mut residual_sq = 0.0f64;
                    for (idx, (&code, &x)) in codes.iter().zip(v.iter()).enumerate() {
                        assert!(code < 16, "dim={dim} trial={trial} idx={idx}");
                        let scaled = x * input_scale;
                        let best_err = (0..16)
                            .map(|k| (scaled - CODEBOOK4.decode(k as u8)).abs())
                            .min_by(f32::total_cmp)
                            .unwrap();
                        let chosen_err = (scaled - CODEBOOK4.decode(code as u8)).abs();
                        assert_abs_diff_eq!(chosen_err, best_err, epsilon = 1e-5);

                        let c = CODEBOOK4.decode(code as u8) as f64;
                        recon_norm_sq += c * c;
                        v_dot_q += x as f64 * c;
                        let r = hdr.scale as f64 * c - x as f64;
                        residual_sq += r * r;
                    }

                    assert_abs_diff_eq!(hdr.scale as f64 * v_dot_q, 1.0, epsilon = 1e-4);
                    assert_abs_diff_eq!(hdr.perp_error as f64, residual_sq.sqrt(), epsilon = 1e-4);

                    let cos = v_dot_q / recon_norm_sq.sqrt();
                    assert!(
                        cos > 0.985,
                        "dim={dim} trial={trial}: quantized cosine similarity {cos:.4} too low"
                    );
                }
            }
        }

        #[test]
        fn encode_header_non_unit_norm() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x254a_0003);
            const DIM: usize = 256;
            let coder = F32VectorCoding::RSLM4A.coder(DIM);

            for trial in 0..32 {
                let mag: f32 = rng.random_range(0.1f32..=10.0);
                let v: Vec<f32> = unit_normal_vec(&mut rng, DIM)
                    .into_iter()
                    .map(|x| x * mag)
                    .collect();
                let want_norm = float32::l2_norm(&v);

                let encoded = coder.encode(&v);
                let (hdr, codes) = unpack_encoded(&encoded);
                assert_abs_diff_eq!(hdr.l2_norm, want_norm, epsilon = 1e-4 * want_norm);
                assert!(
                    hdr.scale.is_finite() && hdr.scale > 0.0,
                    "trial={trial}: bad scale={}",
                    hdr.scale
                );

                let mut v_dot_q = 0.0f64;
                let mut residual_sq = 0.0f64;
                for (&code, &x) in codes.iter().zip(v.iter()) {
                    let c = CODEBOOK4.decode(code as u8) as f64;
                    v_dot_q += x as f64 * c;
                    let r = hdr.scale as f64 * c - x as f64;
                    residual_sq += r * r;
                }
                let want_norm_sq = (want_norm as f64).powi(2);
                assert_abs_diff_eq!(
                    hdr.scale as f64 * v_dot_q,
                    want_norm_sq,
                    epsilon = 1e-4 * want_norm_sq
                );
                assert_abs_diff_eq!(
                    hdr.perp_error as f64,
                    residual_sq.sqrt(),
                    epsilon = 1e-4 * want_norm as f64
                );
            }
        }

        #[test]
        fn kernels_match_scalar() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x254a_0004);

            for dim in [
                2, 4, 30, 32, 34, 62, 64, 66, 126, 128, 130, 254, 256, 258, 300,
            ] {
                let coder = Coder4::new(dim);
                for sim in VectorSimilarity::all() {
                    let q = if sim.angular() {
                        unit_normal_vec(&mut rng, dim)
                    } else {
                        standard_normal_vec(&mut rng, dim)
                    };
                    let d = if sim.angular() {
                        unit_normal_vec(&mut rng, dim)
                    } else {
                        standard_normal_vec(&mut rng, dim)
                    };
                    let encoded = coder.encode(&d);
                    let scalar =
                        QueryDistance4::with_kernel(Kernel4::Scalar, sim, q.as_slice().into());
                    let default_qd = QueryDistance4::new(sim, q.as_slice().into());

                    assert_eq!(
                        default_qd.distance(&encoded),
                        scalar.distance(&encoded),
                        "{sim:?} dim={dim}"
                    );
                    assert_eq!(
                        default_qd.estimated_distance(&encoded),
                        scalar.estimated_distance(&encoded),
                        "{sim:?} dim={dim}"
                    );
                }
            }
        }

        #[test]
        fn dot_self_and_opposite_distance() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x254a_0005);
            const DIM: usize = 512;
            let coder = F32VectorCoding::RSLM4A.coder(DIM);

            for trial in 0..128 {
                let v = unit_normal_vec(&mut rng, DIM);
                let neg_v: Vec<f32> = v.iter().map(|&x| -x).collect();
                let encoded = coder.encode(&v);

                let self_dist = F32VectorCoding::RSLM4A
                    .query_distance_asymmetric(VectorSimilarity::Dot, v.as_slice())
                    .distance(&encoded);
                let opp_dist = F32VectorCoding::RSLM4A
                    .query_distance_asymmetric(VectorSimilarity::Dot, neg_v.as_slice())
                    .distance(&encoded);

                assert!(
                    self_dist.is_finite() && (0.0..=1.0).contains(&self_dist),
                    "trial={trial}: self_dist={self_dist} out of [0, 1]"
                );
                assert!(
                    opp_dist.is_finite() && (0.0..=1.0).contains(&opp_dist),
                    "trial={trial}: opp_dist={opp_dist} out of [0, 1]"
                );
                assert!(
                    self_dist < 0.005,
                    "trial={trial}: self_dist={self_dist} too large"
                );
                assert!(
                    opp_dist > 0.995,
                    "trial={trial}: opp_dist={opp_dist} too small"
                );
                assert!(self_dist < opp_dist);
            }
        }

        #[test]
        fn dot_distance_accuracy_correlated() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x254a_0006);
            let exact_fn = VectorSimilarity::Dot.distance_f32();
            const TRIALS: usize = 512;

            for dim in [256, 512] {
                let coder4 = F32VectorCoding::RSLM4A.coder(dim);
                let coder2 = F32VectorCoding::RSLM2A.coder(dim);
                let mut exacts = Vec::with_capacity(TRIALS);
                let mut ests = Vec::with_capacity(TRIALS);
                let mut bias = 0.0f64;
                let mut mae = 0.0f64;
                let mut mae_2a = 0.0f64;

                for trial in 0..TRIALS {
                    let rho: f32 = rng.random_range(-1.0f32..=1.0);
                    let (q, d) = correlated_unit_pair(&mut rng, dim, rho);
                    let exact = exact_fn.distance_f32(&q, &d);

                    let est = F32VectorCoding::RSLM4A
                        .query_distance_asymmetric(VectorSimilarity::Dot, q.as_slice())
                        .distance(&coder4.encode(&d));
                    let est_2a = F32VectorCoding::RSLM2A
                        .query_distance_asymmetric(VectorSimilarity::Dot, q.as_slice())
                        .distance(&coder2.encode(&d));

                    assert!(
                        est.is_finite() && (0.0..=1.0).contains(&est),
                        "dim={dim} trial={trial}: distance {est} out of [0, 1]"
                    );

                    bias += est - exact;
                    mae += (est - exact).abs();
                    mae_2a += (est_2a - exact).abs();
                    exacts.push(exact);
                    ests.push(est);
                }

                bias /= TRIALS as f64;
                mae /= TRIALS as f64;
                mae_2a /= TRIALS as f64;
                let r = pearson_r(&exacts, &ests);
                assert!(
                    bias.abs() < 0.002,
                    "dim={dim}: bias={bias:.5} too large (mae={mae:.5}, r={r:.6})"
                );
                assert!(
                    mae < 0.005,
                    "dim={dim}: mae={mae:.5} too large (bias={bias:.5}, r={r:.6})"
                );
                assert!(
                    mae < mae_2a * 0.4,
                    "dim={dim}: RSLM4A mae={mae:.5} should beat RSLM2A mae={mae_2a:.5}"
                );
                assert!(
                    r > 0.9998,
                    "dim={dim}: correlation r={r:.6} too low (bias={bias:.5}, mae={mae:.5})"
                );
            }
        }

        #[test]
        fn euclidean_distance_accuracy() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x254a_0007);
            let exact_fn = VectorSimilarity::Euclidean.distance_f32();
            const TRIALS: usize = 256;

            for dim in [256, 512] {
                let coder = F32VectorCoding::RSLM4A.coder(dim);
                let mut exacts = Vec::with_capacity(TRIALS);
                let mut ests = Vec::with_capacity(TRIALS);
                let mut norm_bias = 0.0f64;
                let mut norm_mae = 0.0f64;

                for trial in 0..TRIALS {
                    let rho: f32 = rng.random_range(-1.0f32..=1.0);
                    let (q_unit, d_unit) = correlated_unit_pair(&mut rng, dim, rho);
                    let q_mag: f32 = rng.random_range(0.5f32..=3.0);
                    let d_mag: f32 = rng.random_range(0.5f32..=3.0);
                    let q: Vec<f32> = q_unit.into_iter().map(|x| x * q_mag).collect();
                    let d: Vec<f32> = d_unit.into_iter().map(|x| x * d_mag).collect();

                    let exact = exact_fn.distance_f32(&q, &d);
                    let est = F32VectorCoding::RSLM4A
                        .query_distance_asymmetric(VectorSimilarity::Euclidean, q.as_slice())
                        .distance(&coder.encode(&d));
                    assert!(est.is_finite(), "dim={dim} trial={trial}: non-finite {est}");

                    let scale = 2.0 * q_mag as f64 * d_mag as f64;
                    norm_bias += (est - exact) / scale;
                    norm_mae += ((est - exact) / scale).abs();
                    exacts.push(exact);
                    ests.push(est);
                }

                norm_bias /= TRIALS as f64;
                norm_mae /= TRIALS as f64;
                let r = pearson_r(&exacts, &ests);
                assert!(
                    norm_bias.abs() < 0.004,
                    "dim={dim}: norm_bias={norm_bias:.5} too large (mae={norm_mae:.5}, r={r:.6})"
                );
                assert!(
                    norm_mae < 0.008,
                    "dim={dim}: norm_mae={norm_mae:.5} too large (bias={norm_bias:.5}, r={r:.6})"
                );
                assert!(
                    r > 0.9995,
                    "dim={dim}: correlation r={r:.6} too low (bias={norm_bias:.5}, mae={norm_mae:.5})"
                );
            }
        }

        #[test]
        fn centered_dot_and_euclidean_distance() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x254a_0008);
            const DIM: usize = 512;
            let coder = F32VectorCoding::RSLM4A.coder(DIM);
            const TRIALS: usize = 128;

            let mean_dir = unit_normal_vec(&mut rng, DIM);
            let dot_center: Vec<f32> = mean_dir.iter().map(|&x| x * 0.5).collect();
            let exact_dot = VectorSimilarity::Dot.distance_f32();
            let mut dot_mae = 0.0f64;

            for trial in 0..TRIALS {
                let mut gen_vec = || {
                    let noise = unit_normal_vec(&mut rng, DIM);
                    let v: Vec<f32> = mean_dir.iter().zip(&noise).map(|(m, n)| m + n).collect();
                    prepare_vector(v, None, true, None)
                };
                let (q, d) = (gen_vec(), gen_vec());
                let expected = exact_dot.distance_f32(&q, &d);

                let q_c = prepare_vector(&q, None, false, Some(&dot_center));
                let d_c = prepare_vector(&d, None, false, Some(&dot_center));
                let est = F32VectorCoding::RSLM4A
                    .query_distance_asymmetric(VectorSimilarity::Dot, q_c.as_slice())
                    .distance(&coder.encode(&d_c));

                assert!(
                    est.is_finite() && (0.0..=1.0).contains(&est),
                    "trial={trial}: centered dot est={est} out of [0, 1]"
                );
                let err = (est - expected).abs();
                assert!(
                    err < 0.015,
                    "trial={trial}: est={est:.5} expected={expected:.5} err={err:.5}"
                );
                dot_mae += err;
            }
            dot_mae /= TRIALS as f64;
            assert!(dot_mae < 0.003, "centered dot mae={dot_mae:.5} too large");

            let l2_center: Vec<f32> = standard_normal_vec(&mut rng, DIM)
                .into_iter()
                .map(|x| x * 2.0)
                .collect();
            let exact_l2 = VectorSimilarity::Euclidean.distance_f32();
            let mut exacts = Vec::with_capacity(TRIALS);
            let mut ests = Vec::with_capacity(TRIALS);

            for trial in 0..TRIALS {
                let q: Vec<f32> = l2_center
                    .iter()
                    .map(|&c| {
                        let z: f32 = StandardNormal.sample(&mut rng);
                        c + z
                    })
                    .collect();
                let d: Vec<f32> = l2_center
                    .iter()
                    .map(|&c| {
                        let z: f32 = StandardNormal.sample(&mut rng);
                        c + z
                    })
                    .collect();
                let exact = exact_l2.distance_f32(&q, &d);

                let q_c = prepare_vector(&q, None, false, Some(&l2_center));
                let d_c = prepare_vector(&d, None, false, Some(&l2_center));
                let est = F32VectorCoding::RSLM4A
                    .query_distance_asymmetric(VectorSimilarity::Euclidean, q_c.as_slice())
                    .distance(&coder.encode(&d_c));
                assert!(
                    est.is_finite(),
                    "trial={trial}: non-finite centered l2 {est}"
                );
                exacts.push(exact);
                ests.push(est);
            }
            let r = pearson_r(&exacts, &ests);
            assert!(r > 0.995, "centered euclidean correlation r={r:.5} too low");
        }

        #[test]
        fn estimated_distance_error_bounds() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x254a_0009);
            const DIM: usize = 512;
            let coder = F32VectorCoding::RSLM4A.coder(DIM);
            const TRIALS: usize = 1024;

            for sim in VectorSimilarity::all() {
                let exact_fn = sim.distance_f32();
                let mut z1 = 0usize;
                let mut z2 = 0usize;
                let mut z3 = 0usize;

                for trial in 0..TRIALS {
                    let (q, d) = if sim.angular() {
                        (
                            unit_normal_vec(&mut rng, DIM),
                            unit_normal_vec(&mut rng, DIM),
                        )
                    } else {
                        (
                            standard_normal_vec(&mut rng, DIM),
                            standard_normal_vec(&mut rng, DIM),
                        )
                    };
                    let exact = exact_fn.distance_f32(&q, &d);
                    let encoded = coder.encode(&d);
                    let qd = F32VectorCoding::RSLM4A.query_distance_asymmetric(sim, q.as_slice());

                    let est = qd.estimated_distance(&encoded);
                    assert_eq!(est.distance, qd.distance(&encoded), "{sim:?} trial={trial}");
                    assert!(
                        est.error.is_finite() && est.error > 0.0,
                        "{sim:?} trial={trial}: bad error bound {}",
                        est.error
                    );

                    let abs_err = (exact - est.distance).abs();
                    if abs_err <= est.error {
                        z1 += 1;
                    }
                    if abs_err <= 1.96 * est.error {
                        z2 += 1;
                    }
                    if abs_err <= 3.0 * est.error {
                        z3 += 1;
                    }
                }

                let cov1 = z1 as f64 / TRIALS as f64;
                let cov2 = z2 as f64 / TRIALS as f64;
                let cov3 = z3 as f64 / TRIALS as f64;
                assert!(
                    (0.60..=0.76).contains(&cov1),
                    "{sim:?}: Z=1.00 coverage {cov1:.4} out of expected range"
                );
                assert!(
                    (0.91..=0.98).contains(&cov2),
                    "{sim:?}: Z=1.96 coverage {cov2:.4} out of expected range"
                );
                assert!(cov3 > 0.985, "{sim:?}: Z=3.00 coverage {cov3:.4} too low");
            }
        }

        #[test]
        fn bulk_distance_matches_single() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x254a_000a);
            const DIM: usize = 256;
            let coder = F32VectorCoding::RSLM4A.coder(DIM);

            for sim in VectorSimilarity::all() {
                assert!(
                    F32VectorCoding::RSLM4A
                        .distance_symmetric(sim, DIM)
                        .is_none()
                );

                let q = if sim.angular() {
                    unit_normal_vec(&mut rng, DIM)
                } else {
                    standard_normal_vec(&mut rng, DIM)
                };
                let qd = F32VectorCoding::RSLM4A.query_distance_asymmetric(sim, q.as_slice());

                let docs: Vec<Vec<u8>> = (0..32)
                    .map(|_| {
                        let v = if sim.angular() {
                            unit_normal_vec(&mut rng, DIM)
                        } else {
                            standard_normal_vec(&mut rng, DIM)
                        };
                        coder.encode(&v)
                    })
                    .collect();
                let doc_refs: Vec<&[u8]> = docs.iter().map(Vec::as_slice).collect();

                let mut bulk = vec![0.0f64; docs.len()];
                qd.bulk_distance(&doc_refs, &mut bulk);

                for (i, (doc, &got)) in doc_refs.iter().zip(bulk.iter()).enumerate() {
                    assert_eq!(got, qd.distance(doc), "{sim:?} doc index {i}");
                }
            }
        }
    }

    #[test]
    fn decode_preserves_l2_norm() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x25de_0001);
        const DIM: usize = 256;

        let configs = [
            (F32VectorCoding::RSLM1A, 0.70f64),
            (F32VectorCoding::RSLM2A, 0.90f64),
            (F32VectorCoding::RSLM4A, 0.99f64),
        ];
        let mut mean_mse = [0.0f64; 3];

        for (idx, (coding, min_cos)) in configs.into_iter().enumerate() {
            let coder = coding.coder(DIM);
            assert_eq!(coder.dimensions(), DIM, "{coding}");

            // Zero vector roundtrips cleanly to all zeros.
            let zero = vec![0.0f32; DIM];
            let decoded_zero = coder.decode(&coder.encode(&zero));
            assert_eq!(decoded_zero, zero, "{coding} zero vector");

            let mut mse_sum = 0.0f64;
            for trial in 0..32 {
                let mag: f32 = if trial < 16 {
                    1.0
                } else {
                    rng.random_range(0.1f32..=10.0)
                };
                let v: Vec<f32> = unit_normal_vec(&mut rng, DIM)
                    .into_iter()
                    .map(|x| x * mag)
                    .collect();
                let want_norm = float32::l2_norm(&v);

                let encoded = coder.encode(&v);
                let decoded = coder.decode(&encoded);
                assert_eq!(decoded.len(), DIM, "{coding} trial={trial}");
                assert!(
                    decoded.iter().all(|x| x.is_finite()),
                    "{coding} trial={trial}: non-finite decoded value"
                );

                let got_norm = float32::l2_norm(&decoded);
                assert_abs_diff_eq!(got_norm, want_norm, epsilon = 1e-4 * want_norm);

                let dot: f64 = v
                    .iter()
                    .zip(&decoded)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum();
                let cos = dot / (want_norm as f64 * got_norm as f64);
                assert!(
                    cos > min_cos,
                    "{coding} trial={trial}: cos={cos:.4} <= {min_cos}"
                );

                let rel_mse: f64 = v
                    .iter()
                    .zip(&decoded)
                    .map(|(&a, &b)| ((a - b) as f64).powi(2))
                    .sum::<f64>()
                    / (want_norm as f64).powi(2);
                mse_sum += rel_mse;
            }
            mean_mse[idx] = mse_sum / 32.0;
        }

        assert!(
            mean_mse[2] < mean_mse[1] && mean_mse[1] < mean_mse[0],
            "expected RSLM4A < RSLM2A < RSLM1A decode MSE, got {mean_mse:?}"
        );
    }

    #[test]
    fn asserts_reject_invalid_inputs() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let assert_panics = |label: &str, f: Box<dyn FnOnce()>| {
            assert!(
                catch_unwind(AssertUnwindSafe(f)).is_err(),
                "{label} did not panic"
            );
        };

        for (coding, align) in [
            (F32VectorCoding::RSLM1A, 8usize),
            (F32VectorCoding::RSLM2A, 4),
            (F32VectorCoding::RSLM4A, 2),
        ] {
            assert_panics(
                &format!("{coding} coder bad dim"),
                Box::new(move || {
                    let _ = coding.coder(align + 1);
                }),
            );

            let bad_dim_q = vec![1.0f32; align + 1];
            assert_panics(
                &format!("{coding} query bad dim"),
                Box::new(move || {
                    let _ = coding.query_distance_asymmetric(VectorSimilarity::Dot, bad_dim_q);
                }),
            );

            let dim = align * 2;
            let valid = vec![1.0f32; dim];
            let short_len = coding.coder(dim).byte_len() - 1;
            assert_panics(
                &format!("{coding} encode_to short out"),
                Box::new(move || {
                    let mut out = vec![0u8; short_len];
                    coding.coder(dim).encode_to(&valid, &mut out);
                }),
            );

            let overflow = vec![1e20f32; dim];
            assert_panics(
                &format!("{coding} encode norm overflow"),
                Box::new(move || {
                    let _ = coding.coder(dim).encode(&overflow);
                }),
            );

            let encoded = coding.coder(dim).encode(&vec![1.0f32; dim]);
            assert_panics(
                &format!("{coding} decode_to short out"),
                Box::new(move || {
                    let mut out = vec![0.0f32; dim - 1];
                    coding.coder(dim).decode_to(&encoded, &mut out);
                }),
            );
        }
    }
}
