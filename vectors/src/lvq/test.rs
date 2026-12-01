use approx::{AbsDiffEq, abs_diff_eq, assert_abs_diff_eq};
use rand::{RngExt, SeedableRng, TryRng, rngs::SysRng};

use crate::lvq::{Kernel, PrimaryVectorHeader, TurboPrimaryCoder, VectorStats};
use crate::{
    CenterAdjustment, F32VectorCoder, F32VectorCoding, VectorSimilarity, float32::l2_normalize,
};

impl AbsDiffEq for PrimaryVectorHeader {
    type Epsilon = f32;

    fn default_epsilon() -> Self::Epsilon {
        0.00001
    }

    fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        abs_diff_eq!(self.l2_norm, other.l2_norm, epsilon = epsilon)
            && abs_diff_eq!(self.c_dot_r_hat, other.c_dot_r_hat, epsilon = epsilon)
            && abs_diff_eq!(self.lower, other.lower, epsilon = epsilon)
            && abs_diff_eq!(self.upper, other.upper, epsilon = epsilon)
            && abs_diff_eq!(
                self.perpendicular_error_term,
                other.perpendicular_error_term,
                epsilon = epsilon
            )
            && abs_diff_eq!(
                self.parallel_error_term,
                other.parallel_error_term,
                epsilon = epsilon
            )
            && abs_diff_eq!(self.component_sum, other.component_sum)
    }
}

impl AbsDiffEq for VectorStats {
    type Epsilon = f32;

    fn default_epsilon() -> Self::Epsilon {
        0.00001
    }

    fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        abs_diff_eq!(self.min, other.min, epsilon = epsilon)
            && abs_diff_eq!(self.max, other.max, epsilon = epsilon)
            && abs_diff_eq!(self.mean, other.mean, epsilon = epsilon)
            && abs_diff_eq!(self.std_dev, other.std_dev, epsilon = epsilon)
            && abs_diff_eq!(self.l2_norm_sq, other.l2_norm_sq, epsilon = epsilon)
    }
}

// This test vector contains randomly generated numbers in [-1,1] but is not l2 normalized.
// It has 19 elements -- long enough to trigger SIMD optimizations but with some remainder to
// test scalar tail paths.
const TEST_VECTOR: [f32; 19] = [
    -0.921, -0.061, 0.659, 0.67, 0.573, 0.431, 0.646, 0.001, -0.2, -0.428, 0.73, -0.704, -0.273,
    0.539, -0.731, 0.436, 0.913, 0.694, 0.202,
];

#[test]
fn vector_stats_simd() {
    let scalar_stats = VectorStats::new(super::Kernel::Scalar, TEST_VECTOR.as_ref());
    for k in Kernel::accelerated() {
        assert_abs_diff_eq!(scalar_stats, VectorStats::new(k, TEST_VECTOR.as_ref()));
    }
}

macro_rules! tlvq_coder_test {
    ($name:ident, $coder:ty, $primary_header:expr, $decoded:expr) => {
        #[test]
        fn $name() {
            let coder = <$coder>::new();
            let encoded = coder.encode(&TEST_VECTOR);
            assert_abs_diff_eq!(
                PrimaryVectorHeader::deserialize(&encoded).unwrap().0,
                $primary_header
            );
            let mut decoded = vec![0.0f32; TEST_VECTOR.len()];
            coder.decode_to(&encoded, &mut decoded);
            assert_abs_diff_eq!(decoded.as_ref(), $decoded.as_ref(), epsilon = 0.00001);
        }
    };
}

tlvq_coder_test!(
    tlvq1_coder,
    TurboPrimaryCoder::<1>,
    PrimaryVectorHeader {
        l2_norm: 2.5234375,
        c_dot_r_hat: 0.0,
        perpendicular_error_term: 1.163147,
        parallel_error_term: 0.021774292,
        lower: -0.49560547,
        upper: 0.7055664,
        component_sum: 11,
    },
    [
        -0.49560547,
        -0.49560547,
        0.7055664,
        0.7055664,
        0.7055664,
        0.7055664,
        0.7055664,
        -0.49560547,
        -0.49560547,
        -0.49560547,
        0.7055664,
        -0.49560547,
        -0.49560547,
        0.7055664,
        -0.49560547,
        0.7055664,
        0.7055664,
        0.7055664,
        0.7055664
    ]
);

tlvq_coder_test!(
    tlvq2_coder,
    TurboPrimaryCoder::<2>,
    PrimaryVectorHeader {
        l2_norm: 2.5234375,
        c_dot_r_hat: 0.0,
        perpendicular_error_term: 0.67152023,
        parallel_error_term: 0.0073165894,
        lower: -0.67089844,
        upper: 0.8408203,
        component_sum: 32,
    },
    [
        -0.67089844,
        -0.16699219,
        0.8408203,
        0.8408203,
        0.33691406,
        0.33691406,
        0.8408203,
        -0.16699219,
        -0.16699219,
        -0.67089844,
        0.8408203,
        -0.67089844,
        -0.16699219,
        0.33691406,
        -0.67089844,
        0.33691406,
        0.8408203,
        0.8408203,
        0.33691406
    ]
);

tlvq_coder_test!(
    tlvq4_coder,
    TurboPrimaryCoder::<4>,
    PrimaryVectorHeader {
        l2_norm: 2.5234375,
        c_dot_r_hat: 0.0,
        perpendicular_error_term: 0.11851716,
        parallel_error_term: 0.00030064583,
        lower: -0.9345703,
        upper: 0.91308594,
        component_sum: 170,
    },
    [
        -0.9345703,
        -0.07233074,
        0.6667317,
        0.6667317,
        0.54355466,
        0.42037758,
        0.6667317,
        0.05084634,
        -0.19550782,
        -0.441862,
        0.7899088,
        -0.68821615,
        -0.3186849,
        0.54355466,
        -0.68821615,
        0.42037758,
        0.91308594,
        0.6667317,
        0.17402342
    ]
);

tlvq_coder_test!(
    tlvq8_coder,
    TurboPrimaryCoder::<8>,
    PrimaryVectorHeader {
        l2_norm: 2.5234375,
        c_dot_r_hat: 0.0,
        perpendicular_error_term: 0.007869378,
        parallel_error_term: -0.0015544891,
        lower: -0.92089844,
        upper: 0.91308594,
        component_sum: 2876,
    },
    [
        -0.92089844,
        -0.05784695,
        0.66136265,
        0.6685547,
        0.5750575,
        0.43121555,
        0.64697844,
        -0.00031018257,
        -0.20168886,
        -0.42464384,
        0.7332836,
        -0.7051356,
        -0.27360982,
        0.539097,
        -0.73390394,
        0.43840766,
        0.913086,
        0.6973231,
        0.20106849
    ]
);

// Deterministic 135-element test vectors (using a simple LCG).
// 135 is deliberately chosen: it is not a multiple of 8, 16, 32, 64, or 128, so it exercises
// the scalar tail paths of every SIMD kernel.
fn lvq_test_vecs_135() -> ([Vec<f32>; 3], Vec<f32>) {
    let mut s = 0xDEAD_BEEFu32;
    let mut next = || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (s >> 16) as f32 / 32_768.0 - 1.0 // uniform in [-1, 1)
    };
    let vecs = std::array::from_fn(|_| (0..135).map(|_| next()).collect::<Vec<_>>());
    // Center has smaller magnitude, as is typical for a dataset centroid.
    let center: Vec<f32> = (0..135).map(|_| next() * 0.4).collect();
    (vecs, center)
}

// With `a` and `b` centered against `center` and encoded with `format`, verify that the symmetric
// (doc-doc), symmetric-query (encoded-query vs doc) and asymmetric-query (f32-query vs doc)
// distances all agree with the f32 reference -- i.e. that centering stays transparent to distance.
//
// The tolerance is derived from the per-vector residual norms e_a = ‖a − decode(encode(a))‖₂
// and e_b = ‖b − decode(encode(b))‖₂. For squared-Euclidean the bound is tight:
//   |d(a,b) − d(qa,qb)| ≤ (e_a + e_b) · (e_a + e_b + 2‖a−b‖₂)
// For Dot (distance ∈ [0,1]) the same formula is conservative since √f32_dist ≤ 1.
fn check_lvq_centered_distance(
    format: F32VectorCoding,
    sim: VectorSimilarity,
    a: &[f32],
    b: &[f32],
    center: &[f32],
) {
    // Dot similarity assumes l2-normalized inputs.
    let (a, b) = if sim == VectorSimilarity::Dot {
        (
            l2_normalize(a).0.into_owned(),
            l2_normalize(b).0.into_owned(),
        )
    } else {
        (a.to_vec(), b.to_vec())
    };

    // The reference distance is between the uncentered (normalized) vectors: centering is a shared
    // translation that cancels in the squared-Euclidean term the codec estimates.
    let f32_dist = sim.distance_f32().distance_f32(&a, &b);

    // The coder no longer centers; normalization already happened above (Dot), so this prepare
    // only subtracts the center.
    let a = crate::prepare_vector(&a, None, false, Some(center));
    let b = crate::prepare_vector(&b, None, false, Some(center));

    let coder = format.coder();
    let enc_a = coder.encode(&a);
    let enc_b = coder.encode(&b);

    let residual_norm = |orig: &[f32], enc: &[u8]| -> f64 {
        let decoded = coder.decode(enc);
        orig.iter()
            .zip(decoded.iter())
            .map(|(o, d)| (*o - *d) as f64 * (*o - *d) as f64)
            .sum::<f64>()
            .sqrt()
    };
    let ea = residual_norm(&a, &enc_a);
    let eb = residual_norm(&b, &enc_b);
    let abs_epsilon = (ea + eb) * (ea + eb + 2.0 * f32_dist.abs().sqrt());

    // doc-doc symmetric distance
    let sym = format
        .distance_symmetric(sim)
        .expect("supports symmetric distance")
        .distance(&enc_a, &enc_b);
    assert_abs_diff_eq!(f32_dist, sym, epsilon = abs_epsilon);

    // encoded-query vs doc distance
    let qd = format
        .query_distance_symmetric(sim, enc_a.as_slice())
        .expect("supports symmetric distance")
        .distance(&enc_b, None);
    assert_abs_diff_eq!(f32_dist, qd, epsilon = abs_epsilon);

    // f32-query vs doc distance
    let qda = format
        .query_distance_asymmetric(sim, a.as_slice())
        .distance(&enc_b, None);
    assert_abs_diff_eq!(f32_dist, qda, epsilon = abs_epsilon);
}

macro_rules! lvq_centered_distance_135_test {
    ($name:ident, $format:expr) => {
        #[test]
        fn $name() {
            let (vecs, center) = lvq_test_vecs_135();
            let pairs = [
                (&vecs[0], &vecs[1]),
                (&vecs[1], &vecs[2]),
                (&vecs[0], &vecs[2]),
            ];
            for (a, b) in pairs {
                for sim in [VectorSimilarity::Dot, VectorSimilarity::Euclidean] {
                    check_lvq_centered_distance($format, sim, a, b, &center);
                }
            }
        }
    };
}

lvq_centered_distance_135_test!(centered_distance_135_tlvq1, F32VectorCoding::TLVQ1);
lvq_centered_distance_135_test!(centered_distance_135_tlvq2, F32VectorCoding::TLVQ2);
lvq_centered_distance_135_test!(centered_distance_135_tlvq4, F32VectorCoding::TLVQ4);
lvq_centered_distance_135_test!(centered_distance_135_tlvq8, F32VectorCoding::TLVQ8);

#[test]
fn null_vector_decode() {
    let vector = vec![0.0f32; 256];
    for coding in [
        F32VectorCoding::TLVQ1,
        F32VectorCoding::TLVQ2,
        F32VectorCoding::TLVQ4,
        F32VectorCoding::TLVQ8,
    ] {
        let coder = coding.coder();
        let encoded = coder.encode(&vector);
        let decoded = coder.decode(&encoded);
        assert_abs_diff_eq!(decoded.as_slice(), vector.as_ref());
    }
}

#[test]
fn fill_vector_decode() {
    let vector = vec![1.0f32; 256];
    for coding in [
        F32VectorCoding::TLVQ1,
        F32VectorCoding::TLVQ2,
        F32VectorCoding::TLVQ4,
        F32VectorCoding::TLVQ8,
    ] {
        let coder = coding.coder();
        let encoded = coder.encode(&vector);
        let decoded = coder.decode(&encoded);
        assert_abs_diff_eq!(decoded.as_slice(), vector.as_ref());

        // Distances between degenerate vectors must stay finite, not just decode.
        for sim in [VectorSimilarity::Dot, VectorSimilarity::Euclidean] {
            let sd = coding
                .distance_symmetric(sim)
                .expect("supports symmetric distance")
                .distance(&encoded, &encoded);
            assert!(
                sd.is_finite(),
                "{coding} {sim} self-distance not finite: {sd}"
            );
            let qd = coding
                .query_distance_asymmetric(sim, vector.clone())
                .distance(&encoded, None);
            assert!(
                qd.is_finite(),
                "{coding} {sim} query distance not finite: {qd}"
            );
        }
    }
}

/// Degenerate inputs (zero / constant / one-hot) must encode identically enough on the scalar and
/// SIMD paths -- the zero-range guards live in kernel-independent code, so the accelerated kernels
/// must never diverge into a NaN.
#[test]
fn degenerate_simd_parity() {
    fn check<const B: usize>(coding: F32VectorCoding) {
        let scalar = TurboPrimaryCoder::<B>::with_kernel(Kernel::Scalar);
        for k in Kernel::accelerated() {
            let accel = TurboPrimaryCoder::<B>::with_kernel(k);
            for dim in [8usize, 32, 65, 128, 129, 256] {
                let mut one_hot = vec![0.0f32; dim];
                one_hot[0] = 1.0;
                let inputs = [
                    ("zero", vec![0.0f32; dim]),
                    ("const_pos", vec![0.37f32; dim]),
                    ("const_neg", vec![-0.37f32; dim]),
                    ("one_hot", one_hot),
                ];
                for (name, v) in inputs {
                    let se = scalar.encode(&v);
                    let ae = accel.encode(&v);
                    let sd = scalar.decode(&se);
                    let ad = accel.decode(&ae);
                    assert!(
                        sd.iter().chain(ad.iter()).all(|x| x.is_finite()),
                        "B={B} k={k:?} dim={dim} {name}: non-finite decode"
                    );
                    assert_abs_diff_eq!(sd.as_slice(), ad.as_slice(), epsilon = 1e-4);

                    for sim in [VectorSimilarity::Dot, VectorSimilarity::Euclidean] {
                        let d = coding
                            .distance_symmetric(sim)
                            .expect("supports symmetric distance")
                            .distance(&se, &ae);
                        assert!(
                            d.is_finite(),
                            "B={B} k={k:?} dim={dim} {name} {sim}: non-finite distance"
                        );
                    }
                }
            }
        }
    }

    check::<1>(F32VectorCoding::TLVQ1);
    check::<2>(F32VectorCoding::TLVQ2);
    check::<4>(F32VectorCoding::TLVQ4);
    check::<8>(F32VectorCoding::TLVQ8);
}

macro_rules! lvq_coding_simd_test {
    ($name:ident, $coder:ty) => {
        #[test]
        fn $name() {
            use crate::lvq::Kernel;

            let seed = SysRng::default().try_next_u64().unwrap();
            println!("SEED {seed:#016x}");
            let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);
            let scoder = <$coder>::with_kernel(Kernel::Scalar);
            for k in Kernel::accelerated() {
                let ocoder = <$coder>::new();
                // TODO: use randomly sized vectors like we do for distance tests.
                for i in 0..1024 {
                    let vec = l2_normalize(
                        (0..128)
                            .map(|_| rng.random_range(-1.0f32..=1.0))
                            .collect::<Vec<_>>(),
                    ).0;
                    // SIMD and scalar interval/statistics paths may round slightly
                    // differently, shifting the residual by a level or two. Rather
                    // than requiring bit-identical decodes, compare the mean squared
                    // error of each decode against the original vector: both coders
                    // should reconstruct the vector just as well.
                    let mse = |decoded: &Vec<f32>| {
                        decoded
                            .iter()
                            .zip(vec.iter())
                            .map(|(d, o)| (d - o) * (d - o))
                            .sum::<f32>()
                            / decoded.len() as f32
                    };
                    let smse = mse(&scoder.decode(&scoder.encode(&vec)));
                    let omse = mse(&ocoder.decode(&ocoder.encode(&vec)));
                    assert!(
                        smse.abs_diff_eq(&omse, 1e-5),
                        "index {i} scalar mse {smse:.9} vs optimized mse {omse:.9} kernel {k:?} input vector {vec:?}"
                    );
                }
            }
        }
    };
}

lvq_coding_simd_test!(tlvq1_coding_simd, TurboPrimaryCoder::<1>);
lvq_coding_simd_test!(tlvq2_coding_simd, TurboPrimaryCoder::<2>);
lvq_coding_simd_test!(tlvq4_coding_simd, TurboPrimaryCoder::<4>);
lvq_coding_simd_test!(tlvq8_coding_simd, TurboPrimaryCoder::<8>);

/// Reconstruct the 4 bit dimension values from the output of `bitplane_split4`.
///
/// The head of the split is interleaved in 64 byte groups (4 x 16 byte bitplanes covering 128
/// dimensions); the tail is packed as 4 equally sized single bit turbo packed bitplanes.
fn bitplane_join4(split: &[u8], dimensions: usize) -> Vec<u8> {
    use crate::packing::TurboUnpacker;

    let head_groups = crate::packing::byte_len(dimensions, 4) / 64;
    let (head, tail) = split.split_at(head_groups * 64);
    let mut out = Vec::with_capacity(dimensions);
    for group in head.as_chunks::<64>().0 {
        let planes = group.as_chunks::<16>().0;
        // Each 16 byte bitplane covers 4 turbo blocks of 32 dimensions each. Within a plane byte
        // the low nibble of input byte `p` of block `i` lands at bit `i * 2` and the high nibble
        // at bit `i * 2 + 1`.
        for i in 0..4 {
            for half in 0..2 {
                for p in 0..16 {
                    let mut v = 0u8;
                    for (k, plane) in planes.iter().enumerate() {
                        v |= ((plane[p] >> (i * 2 + half)) & 1) << k;
                    }
                    out.push(v);
                }
            }
        }
    }

    if !tail.is_empty() {
        let mut planes = tail.chunks(tail.len() / 4).map(TurboUnpacker::<1>::new);
        let mut b0 = planes.next().unwrap();
        let mut b1 = planes.next().unwrap();
        let mut b2 = planes.next().unwrap();
        let mut b3 = planes.next().unwrap();
        while out.len() < dimensions {
            let v = b0.next().unwrap()
                | (b1.next().unwrap() << 1)
                | (b2.next().unwrap() << 2)
                | (b3.next().unwrap() << 3);
            out.push(v);
        }
    }

    out.truncate(dimensions);
    out
}

#[test]
fn bitplane_split4_roundtrip() {
    use crate::packing::{TurboPacker, bitplane_split4, byte_len};

    let seed = SysRng.try_next_u64().unwrap();
    println!("SEED {seed:#016x}");
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);
    // Cover vectors with and without a head, and with block aligned and unaligned tails.
    for dimensions in [8, 32, 40, 96, 128, 136, 160, 256, 384, 391, 1024, 1536] {
        let dims = (0..dimensions)
            .map(|_| rng.random_range(0u8..16))
            .collect::<Vec<_>>();
        let mut packed = vec![0u8; byte_len(dimensions, 4)];
        let mut packer = TurboPacker::<4>::new(&mut packed);
        for d in dims.iter().copied() {
            packer.push(d);
        }

        let split = bitplane_split4(&packed);
        assert_eq!(split.len(), dimensions.div_ceil(8) * 4);
        assert_eq!(bitplane_join4(&split, dimensions), dims, "dim {dimensions}");
    }
}

/// TLVQ8 uses the min/max interval with no optimization, so re-encoding a decoded vector must
/// reproduce the same interval and codes, i.e. encode(decode(encode(x))) == encode(x) apart from
/// the norm and error terms, which describe the input vector rather than the codes.
#[test]
fn tlvq8_encode_roundtrip() {
    let seed = SysRng.try_next_u64().unwrap();
    println!("SEED {seed:#016x}");
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);
    for k in Kernel::CANDIDATES
        .iter()
        .copied()
        .filter(|k| k.is_available())
    {
        let coder = TurboPrimaryCoder::<8>::with_kernel(k);
        for i in 0..1024 {
            let dim = rng.random_range(1..=1024);
            // Gaussian components, like real embeddings. Interval optimization
            // shrinks the interval inside [min, max] for this distribution, which is what made
            // the roundtrip lossy.
            let vector = l2_normalize(
                (0..dim)
                    .map(|_| {
                        // Box-Muller transform.
                        let u1 = rng.random_range(f32::EPSILON..1.0f32);
                        let u2 = rng.random_range(0.0..1.0f32);
                        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
                    })
                    .collect::<Vec<_>>(),
            )
            .0;

            let encoded = coder.encode(&vector);
            let decoded = coder.decode(&encoded);
            let reencoded = coder.encode(&decoded);

            let (header, codes) = PrimaryVectorHeader::deserialize(&encoded).unwrap();
            let (reheader, recodes) = PrimaryVectorHeader::deserialize(&reencoded).unwrap();
            let ctx = format!("kernel {k:?} index {i} dim {dim}");
            assert_eq!(header.lower, reheader.lower, "{ctx}");
            assert_eq!(header.upper, reheader.upper, "{ctx}");
            assert_eq!(header.component_sum, reheader.component_sum, "{ctx}");
            assert_eq!(codes, recodes, "{ctx}");
            assert_eq!(decoded, coder.decode(&reencoded), "{ctx}");
        }
    }
}

fn gauss_sample(rng: &mut rand_xoshiro::Xoshiro256PlusPlus) -> f32 {
    let u1 = rng.random_range(f32::EPSILON..1.0f32);
    let u2 = rng.random_range(0.0..1.0f32);
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

fn gauss_vec(rng: &mut rand_xoshiro::Xoshiro256PlusPlus, dim: usize) -> Vec<f32> {
    (0..dim).map(|_| gauss_sample(rng)).collect()
}

/// Asymmetric centering (`encode_centered` + uncentered query + `CenterAdjustment`) must agree
/// with the exact `f32` distance and closely match symmetric centering across all TLVQ bit widths,
/// similarities, and non-multiple-of-SIMD dimensions (135). Also verifies that two
/// `encode_centered` docs sharing a center still work with symmetric `distance_symmetric`.
#[test]
fn asymmetric_centered_distance_135() {
    let (vecs, center) = lvq_test_vecs_135();
    let pairs = [
        (&vecs[0], &vecs[1]),
        (&vecs[1], &vecs[2]),
        (&vecs[0], &vecs[2]),
    ];
    for format in [
        F32VectorCoding::TLVQ1,
        F32VectorCoding::TLVQ2,
        F32VectorCoding::TLVQ4,
        F32VectorCoding::TLVQ8,
    ] {
        assert!(format.supports_asymmetric_centering());
        let coder = format.coder();
        for (a_raw, b_raw) in pairs {
            for sim in [VectorSimilarity::Dot, VectorSimilarity::Euclidean] {
                let (a, b, c) = if sim == VectorSimilarity::Dot {
                    (
                        l2_normalize(a_raw).0.into_owned(),
                        l2_normalize(b_raw).0.into_owned(),
                        // Scale center to a realistic centroid magnitude for unit vectors.
                        l2_normalize(&center)
                            .0
                            .iter()
                            .map(|&x| x * 0.5)
                            .collect::<Vec<_>>(),
                    )
                } else {
                    (a_raw.to_vec(), b_raw.to_vec(), center.clone())
                };

                let f32_dist = sim.distance_f32().distance_f32(&a, &b);

                let a_res = crate::prepare_vector(&a, None, false, Some(&c));
                let b_res = crate::prepare_vector(&b, None, false, Some(&c));
                let enc_a = coder.encode_centered(&a_res, &c);
                let enc_b = coder.encode_centered(&b_res, &c);
                assert_eq!(enc_b.len(), coder.byte_len(b.len()));

                let residual_norm = |orig: &[f32], enc: &[u8]| -> f64 {
                    let decoded = coder.decode(enc);
                    orig.iter()
                        .zip(decoded.iter())
                        .map(|(o, d)| (*o - *d) as f64 * (*o - *d) as f64)
                        .sum::<f64>()
                        .sqrt()
                };
                let eb = residual_norm(&b_res, &enc_b);
                let q_minus_c_norm = CenterAdjustment::new(&a, &c).l2_dist;
                // Bound accounts for doc residual error dotted with (q - c) plus query quantization
                // and f16 header rounding.
                let abs_epsilon = 2.5 * eb * q_minus_c_norm + 0.05 * (1.0 + f32_dist);

                let adj = CenterAdjustment::new(&a, &c);
                let qd = format.query_distance_asymmetric(sim, a.as_slice());
                let asym_centered = qd.distance(&enc_b, Some(adj));
                assert_abs_diff_eq!(f32_dist, asym_centered, epsilon = abs_epsilon);

                // bulk_distance with Some(adj) must match single-vector distance bit-for-bit.
                let mut bulk = [0.0; 2];
                qd.bulk_distance(&[&enc_a, &enc_b], Some(adj), &mut bulk);
                assert_eq!(bulk[0], qd.distance(&enc_a, Some(adj)));
                assert_eq!(bulk[1], asym_centered);

                // Symmetric doc-doc distance between two centered docs sharing a center must still
                // match f32_dist (uses `l2_norm`, ignores `c_dot_r_hat`).
                let ea = residual_norm(&a_res, &enc_a);
                let sym_eps = (ea + eb) * (ea + eb + 2.0 * f32_dist.abs().sqrt()) + 0.05;
                let sym = format
                    .distance_symmetric(sim)
                    .expect("supports symmetric distance")
                    .distance(&enc_a, &enc_b);
                assert_abs_diff_eq!(f32_dist, sym, epsilon = sym_eps);
            }
        }
    }
}

/// When `q == c`, `adj.l2_dist_sq == 0` and `<q, r_hat> == <c, r_hat>`, so the estimated squared
/// L2 distance collapses to `||r||^2` (modulo query quantization and `f16` rounding).
#[test]
fn asymmetric_centered_query_equals_center() {
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0x9ec0_0001);
    const DIM: usize = 256;
    let center = l2_normalize(gauss_vec(&mut rng, DIM)).0.into_owned();
    let doc = l2_normalize(
        center
            .iter()
            .zip(gauss_vec(&mut rng, DIM))
            .map(|(&c, n)| c + 0.4 * n)
            .collect::<Vec<_>>(),
    )
    .0
    .into_owned();
    let res = crate::prepare_vector(&doc, None, false, Some(&center));
    let exact_l2: f64 = res.iter().map(|&x| (x as f64).powi(2)).sum();
    let adj = CenterAdjustment::new(&center, &center);
    assert_eq!(adj.l2_dist_sq, 0.0);
    assert_eq!(adj.l2_dist, 0.0);

    for (format, tol) in [
        (F32VectorCoding::TLVQ1, 0.04),
        (F32VectorCoding::TLVQ2, 0.01),
        (F32VectorCoding::TLVQ4, 0.005),
        (F32VectorCoding::TLVQ8, 0.005),
    ] {
        let enc = format.coder().encode_centered(&res, &center);
        for sim in [VectorSimilarity::Dot, VectorSimilarity::Euclidean] {
            let expected = if sim.angular() {
                0.25 * exact_l2
            } else {
                exact_l2
            };
            let qd = format.query_distance_asymmetric(sim, center.as_slice());
            let est = qd.estimated_distance(&enc, Some(adj));
            assert_abs_diff_eq!(est.distance, expected, epsilon = tol);
            // With q == c, doc_error == 0; only the small query quantization error remains.
            assert!(
                est.error.is_finite() && est.error >= 0.0,
                "{format} {sim}: bad error bound {est:?}"
            );
        }
    }
}

/// Verify that asymmetric centering achieves calibrated Z=3 error-bound coverage and strictly
/// tighter error bounds than uncentered encoding on clustered embeddings.
#[test]
fn asymmetric_centered_error_bounds_and_calibration() {
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0xce47_e200);
    const DIM: usize = 256;
    const TRIALS: usize = 512;

    // Shared mean direction representing a cluster centroid.
    let dot_center: Vec<f32> = l2_normalize(gauss_vec(&mut rng, DIM))
        .0
        .iter()
        .map(|&x| x * 0.85)
        .collect();
    let l2_center: Vec<f32> = gauss_vec(&mut rng, DIM).into_iter().map(|x| x * 0.5).collect();

    for format in [
        F32VectorCoding::TLVQ1,
        F32VectorCoding::TLVQ2,
        F32VectorCoding::TLVQ4,
        F32VectorCoding::TLVQ8,
    ] {
        let coder = format.coder();
        for sim in [VectorSimilarity::Dot, VectorSimilarity::Euclidean] {
            let center = if sim.angular() {
                &dot_center
            } else {
                &l2_center
            };
            let mut covered = 0usize;
            let mut centered_err_sum = 0.0f64;
            let mut uncentered_err_sum = 0.0f64;
            let mut mae_centered = 0.0f64;
            let mut mae_uncentered = 0.0f64;

            for _ in 0..TRIALS {
                let sample_vec = |rng: &mut rand_xoshiro::Xoshiro256PlusPlus| {
                    let v: Vec<f32> = center
                        .iter()
                        .zip(gauss_vec(rng, DIM))
                        .map(|(&c, n)| c + 0.03 * n)
                        .collect();
                    if sim.angular() {
                        l2_normalize(v).0.into_owned()
                    } else {
                        v
                    }
                };
                let q = sample_vec(&mut rng);
                let d = sample_vec(&mut rng);
                let exact = sim.distance_f32().distance_f32(&q, &d);

                let d_res = crate::prepare_vector(&d, None, false, Some(center));
                let enc_centered = coder.encode_centered(&d_res, center);
                let enc_uncentered = coder.encode(&d);

                let qd = format.query_distance_asymmetric(sim, q.as_slice());
                let adj = CenterAdjustment::new(&q, center);
                let est_c = qd.estimated_distance(&enc_centered, Some(adj));
                let est_u = qd.estimated_distance(&enc_uncentered, None);

                assert!(est_c.distance.is_finite() && est_c.error.is_finite());
                if (exact - est_c.distance).abs() <= 3.0 * est_c.error + 5e-4 {
                    covered += 1;
                }
                centered_err_sum += est_c.error;
                uncentered_err_sum += est_u.error;
                mae_centered += (exact - est_c.distance).abs();
                mae_uncentered += (exact - est_u.distance).abs();
            }

            let coverage = covered as f64 / TRIALS as f64;
            let mean_err_c = centered_err_sum / TRIALS as f64;
            let mean_err_u = uncentered_err_sum / TRIALS as f64;
            mae_centered /= TRIALS as f64;
            mae_uncentered /= TRIALS as f64;

            assert!(
                coverage > 0.94,
                "{format} {sim}: Z=3 coverage {coverage:.3} too low (mae_c={mae_centered:.5}, mean_err_c={mean_err_c:.5})"
            );
            assert!(
                mean_err_c < mean_err_u * 0.6,
                "{format} {sim}: expected centered error bound ({mean_err_c:.5}) << uncentered ({mean_err_u:.5})"
            );
            assert!(
                mae_centered < mae_uncentered,
                "{format} {sim}: expected centered MAE ({mae_centered:.5}) < uncentered ({mae_uncentered:.5})"
            );
        }
    }
}

/// Degenerate inputs (zero residual `d == c`, zero center, constant vectors) must produce finite
/// distances and non-negative finite error bounds under asymmetric centering.
#[test]
fn asymmetric_centered_degenerate_inputs() {
    const DIM: usize = 128;
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0xdec0_0002);
    let unit = l2_normalize(gauss_vec(&mut rng, DIM)).0.into_owned();
    let zero = vec![0.0f32; DIM];
    let constant = vec![0.25f32; DIM];

    for format in [
        F32VectorCoding::TLVQ1,
        F32VectorCoding::TLVQ2,
        F32VectorCoding::TLVQ4,
        F32VectorCoding::TLVQ8,
    ] {
        let coder = format.coder();
        for (label, res, center, query) in [
            ("zero_residual", &zero, &unit, &unit),
            ("zero_center", &unit, &zero, &unit),
            ("all_zero", &zero, &zero, &zero),
            ("const_residual", &constant, &unit, &unit),
        ] {
            let enc = coder.encode_centered(res, center);
            let adj = CenterAdjustment::new(query, center);
            for sim in [VectorSimilarity::Dot, VectorSimilarity::Euclidean] {
                let qd = format.query_distance_asymmetric(sim, query.as_slice());
                let est = qd.estimated_distance(&enc, Some(adj));
                assert!(
                    est.distance.is_finite() && est.error.is_finite() && est.error >= 0.0,
                    "{format} {sim} {label}: bad estimate {est:?}"
                );
            }
        }
    }
}
