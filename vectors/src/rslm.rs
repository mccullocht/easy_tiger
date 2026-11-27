//! Implementation of RSLM https://arxiv.org/pdf/2608.30384

use core::f32;
use std::borrow::Cow;

use crate::{F32VectorCoder, QueryVectorDistance, VectorSimilarity, float32};

const HEADER_LEN: usize = 4;

/// Codebook for groups of 4 dimensions, stored component-major.
const CODEBOOK: [[f32; 16]; 4] = [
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

#[inline]
fn select_code(v: &[f32; 4]) -> usize {
    let mut mse = [0.0f32; 16];
    for i in 0..4 {
        let v = v[i];
        for (&c, o) in CODEBOOK[i].iter().zip(mse.iter_mut()) {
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

fn max_abs(v: &[f32]) -> f32 {
    v.iter()
        .copied()
        .map(f32::abs)
        .max_by(f32::total_cmp)
        .unwrap()
}

fn evt_max(d: usize) -> f32 {
    const LAMBDA: f32 = 0.57721566;
    let ln_d = (d as f32).ln();
    let sqrt_2_ln_d = (2.0 * ln_d).sqrt();
    let a = sqrt_2_ln_d - ((ln_d.ln() + (4.0 * f32::consts::PI).ln()) / (2.0 * sqrt_2_ln_d));
    let b = 1.0 / sqrt_2_ln_d;
    a + LAMBDA * b
}

pub struct Coder1;

impl Coder1 {
    /// Squared norm of each codebook entry.
    const CODEBOOK_SQ_NORMS: [f32; 16] = {
        let mut n = [0.0f32; 16];
        let mut i = 0;
        while i < 16 {
            let mut j = 0;
            while j < 4 {
                n[i] += CODEBOOK[j][i] * CODEBOOK[j][i];
                j += 1;
            }
            i += 1;
        }
        n
    };
}

impl F32VectorCoder for Coder1 {
    fn encode_to(&self, vector: &[f32], out: &mut [u8]) {
        let scale = evt_max(vector.len()) / max_abs(vector);
        let (hdr, enc) = out.split_at_mut(HEADER_LEN);
        enc.fill(0);
        let mut enc_norm_sq = 0.0f32;
        for (c, o) in vector.as_chunks::<8>().0.iter().zip(enc.iter_mut()) {
            let c = c.as_chunks::<4>().0;
            for i in 0..2 {
                let mut v = c[i];
                for o in v.iter_mut() {
                    *o = o.algebraic_mul(scale);
                }
                let code = select_code(&v);
                let code_norm_sq = Self::CODEBOOK_SQ_NORMS[code];
                enc_norm_sq = code_norm_sq.mul_add(code_norm_sq, enc_norm_sq);
                *o |= (code << (i * 4)) as u8;
            }
        }
        let l2_norm_sq = float32::l2_norm(vector).powi(2);
        // XXX not sure if this is right or should be inverted.
        hdr.copy_from_slice(&(l2_norm_sq / enc_norm_sq).sqrt().to_le_bytes());
    }

    fn byte_len(&self, dimensions: usize) -> usize {
        dimensions.div_ceil(8) + HEADER_LEN
    }

    fn decode_to(&self, encoded: &[u8], out: &mut [f32]) {
        // XXX this is scaled wrong
        let encoded = encoded.split_at(HEADER_LEN).1;
        for (&i, o) in encoded.iter().zip(out.as_chunks_mut::<8>().0) {
            let o = o.as_chunks_mut::<4>().0;
            o[0].copy_from_slice(&CODEBOOK[i as usize & 0xf]);
            o[1].copy_from_slice(&CODEBOOK[i as usize >> 4]);
        }
    }

    fn dimensions(&self, byte_len: usize) -> usize {
        byte_len.saturating_sub(HEADER_LEN) * 4
    }
}

pub struct QueryDistance1<'a> {
    similarity: VectorSimilarity,
    query: Cow<'a, [f32]>,
}

impl<'a> QueryDistance1<'a> {
    pub fn new(similarity: VectorSimilarity, query: Cow<'a, [f32]>) -> Self {
        Self { similarity, query }
    }
}

impl QueryVectorDistance for QueryDistance1<'_> {
    fn distance(&self, vector: &[u8]) -> f64 {
        let (hdr, v) = vector.split_at(HEADER_LEN);
        let norm_scale = f32::from_le_bytes(hdr.try_into().unwrap());
        match self.similarity {
            VectorSimilarity::Dot => {
                let dot = v
                    .iter()
                    .flat_map(|&c| {
                        let c0 = c as usize & 0xf;
                        let c1 = c as usize >> 4;
                        [
                            CODEBOOK[0][c0],
                            CODEBOOK[1][c0],
                            CODEBOOK[2][c0],
                            CODEBOOK[3][c0],
                            CODEBOOK[0][c1],
                            CODEBOOK[1][c1],
                            CODEBOOK[2][c1],
                            CODEBOOK[3][c1],
                        ]
                    })
                    .zip(self.query.iter())
                    .fold(0.0f32, |dot, (d, &q)| d.mul_add(q, dot));
                dot.algebraic_mul(norm_scale).into()
            }
            VectorSimilarity::Euclidean => todo!(),
        }
    }
}
