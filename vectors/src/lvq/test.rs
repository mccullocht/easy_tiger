use approx::{AbsDiffEq, abs_diff_eq, assert_abs_diff_eq, assert_relative_eq};
use rand::{RngExt, SeedableRng, TryRng, rngs::SysRng};

use crate::lvq::{
    Kernel, PrimaryVectorHeader, TurboPrimaryCoder, VectorStats, encode_i8_parts_to,
    encode_i8_with_kernel,
};
use crate::{F32VectorCoder, F32VectorCoding, VectorSimilarity, float32::l2_normalize};

impl AbsDiffEq for PrimaryVectorHeader {
    type Epsilon = f32;

    fn default_epsilon() -> Self::Epsilon {
        0.00001
    }

    fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        abs_diff_eq!(self.l2_norm, other.l2_norm, epsilon = epsilon)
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

#[test]
fn basic_vector_stats_simd() {
    let scalar_stats = VectorStats::basic(Kernel::Scalar, TEST_VECTOR.as_ref());
    assert_eq!(scalar_stats.mean, 0.0);
    assert_eq!(scalar_stats.std_dev, 0.0);
    for k in Kernel::accelerated() {
        assert_abs_diff_eq!(scalar_stats, VectorStats::basic(k, TEST_VECTOR.as_ref()));
    }

    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0x455A_5469676572);
    // Cover empty, scalar-only, single-SIMD, unrolled-SIMD, and unaligned tail lengths.
    for len in [0usize, 1, 3, 4, 5, 15, 16, 19, 31, 63, 64, 65, 135, 1024] {
        let mixed: Vec<f32> = (0..len).map(|_| rng.random_range(-1.0f32..=1.0)).collect();
        let positive: Vec<f32> = (0..len).map(|_| rng.random_range(0.5f32..=2.0)).collect();
        let negative: Vec<f32> = (0..len).map(|_| rng.random_range(-2.0f32..=-0.5)).collect();
        for vec in [&mixed, &positive, &negative] {
            let full = VectorStats::new(Kernel::Scalar, vec);
            let scalar = VectorStats::basic(Kernel::Scalar, vec);
            assert_eq!(scalar.min, full.min, "len={len}");
            assert_eq!(scalar.max, full.max, "len={len}");
            assert_eq!(scalar.mean, 0.0, "len={len}");
            assert_eq!(scalar.std_dev, 0.0, "len={len}");
            assert_relative_eq!(
                scalar.l2_norm_sq,
                full.l2_norm_sq,
                epsilon = 1e-5,
                max_relative = 1e-5
            );

            for k in Kernel::accelerated() {
                let accel = VectorStats::basic(k, vec);
                assert_eq!(accel.min, scalar.min, "kernel={k:?} len={len}");
                assert_eq!(accel.max, scalar.max, "kernel={k:?} len={len}");
                assert_eq!(accel.mean, 0.0, "kernel={k:?} len={len}");
                assert_eq!(accel.std_dev, 0.0, "kernel={k:?} len={len}");
                assert_relative_eq!(
                    accel.l2_norm_sq,
                    scalar.l2_norm_sq,
                    epsilon = 1e-5,
                    max_relative = 1e-5
                );
            }
        }
    }
}

macro_rules! tlvq_coder_test {
    ($name:ident, $coder:ty, $primary_header:expr, $decoded:expr) => {
        #[test]
        fn $name() {
            let coder = <$coder>::new(TEST_VECTOR.len());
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
        l2_norm: 2.5226507,
        perpendicular_error_term: 1.1627843,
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
        l2_norm: 2.5226507,
        perpendicular_error_term: 0.67131084,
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
        l2_norm: 2.5226507,
        perpendicular_error_term: 0.118480206,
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
        l2_norm: 2.5226507,
        perpendicular_error_term: 0.007866924,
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

    let dim = a.len();
    let coder = format.coder(dim);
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
        .distance_symmetric(sim, dim)
        .expect("supports symmetric distance")
        .distance(&enc_a, &enc_b);
    assert_abs_diff_eq!(f32_dist, sym, epsilon = abs_epsilon);

    // encoded-query vs doc distance
    let qd = format
        .query_distance_symmetric(sim, dim, enc_a.as_slice())
        .expect("supports symmetric distance")
        .distance(&enc_b);
    assert_abs_diff_eq!(f32_dist, qd, epsilon = abs_epsilon);

    // f32-query vs doc distance
    let qda = format
        .query_distance_asymmetric(sim, a.as_slice())
        .distance(&enc_b);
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
        let coder = coding.coder(vector.len());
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
        let coder = coding.coder(vector.len());
        let encoded = coder.encode(&vector);
        let decoded = coder.decode(&encoded);
        assert_abs_diff_eq!(decoded.as_slice(), vector.as_ref());

        // Distances between degenerate vectors must stay finite, not just decode.
        for sim in [VectorSimilarity::Dot, VectorSimilarity::Euclidean] {
            let sd = coding
                .distance_symmetric(sim, vector.len())
                .expect("supports symmetric distance")
                .distance(&encoded, &encoded);
            assert!(
                sd.is_finite(),
                "{coding} {sim} self-distance not finite: {sd}"
            );
            let qd = coding
                .query_distance_asymmetric(sim, vector.clone())
                .distance(&encoded);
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
        for k in Kernel::accelerated() {
            for dim in [8usize, 32, 65, 128, 129, 256] {
                let scalar = TurboPrimaryCoder::<B>::with_kernel(Kernel::Scalar, dim);
                let accel = TurboPrimaryCoder::<B>::with_kernel(k, dim);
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
                            .distance_symmetric(sim, dim)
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
            let scoder = <$coder>::with_kernel(Kernel::Scalar, 128);
            for k in Kernel::accelerated() {
                let ocoder = <$coder>::with_kernel(k, 128);
                // TODO: use randomly sized vectors like we do for distance tests.
                const TRIALS: usize = 1024;
                let mut total_smse = 0.0f64;
                let mut total_omse = 0.0f64;
                let mut outliers = 0usize;
                for i in 0..TRIALS {
                    let vec = l2_normalize(
                        (0..128)
                            .map(|_| rng.random_range(-1.0f32..=1.0))
                            .collect::<Vec<_>>(),
                    )
                    .0;
                    let s_encoded = scoder.encode(&vec);
                    let s_decoded = scoder.decode(&s_encoded);
                    let o_decoded_from_s = ocoder.decode(&s_encoded);
                    for (dim, (&sd, &od)) in s_decoded.iter().zip(&o_decoded_from_s).enumerate() {
                        assert!(
                            sd.abs_diff_eq(&od, 1e-6),
                            "decode parity mismatch at index {i} dim {dim} kernel {k:?}: scalar {sd} vs optimized {od}"
                        );
                    }

                    // SIMD and scalar interval/statistics paths may round slightly differently due
                    // to FMA and reduction order. Coordinate descent has a hard early-exit on
                    // `loss_candidate > loss`, so a rare vector near a rounding boundary can stop
                    // at a different iteration and shift single-vector MSE by more than 1e-5 (in
                    // either direction). Verify tight aggregate MSE parity across the batch plus a
                    // strict outlier cap and per-vector sanity bound.
                    let mse = |decoded: &[f32]| {
                        decoded
                            .iter()
                            .zip(vec.iter())
                            .map(|(d, o)| (d - o) * (d - o))
                            .sum::<f32>()
                            / decoded.len() as f32
                    };
                    let smse = mse(&s_decoded);
                    let omse = mse(&ocoder.decode(&ocoder.encode(&vec)));
                    total_smse += smse as f64;
                    total_omse += omse as f64;
                    assert!(
                        smse.abs_diff_eq(&omse, 5e-4),
                        "index {i} scalar mse {smse:.9} vs optimized mse {omse:.9} kernel {k:?} input vector {vec:?}"
                    );
                    if !smse.abs_diff_eq(&omse, 1e-5) {
                        outliers += 1;
                    }
                }
                let mean_smse = total_smse / TRIALS as f64;
                let mean_omse = total_omse / TRIALS as f64;
                assert!(
                    mean_smse.abs_diff_eq(&mean_omse, 2e-6),
                    "mean mse mismatch for kernel {k:?}: scalar {mean_smse:.9} vs optimized {mean_omse:.9} (outliers={outliers})"
                );
                assert!(
                    outliers <= 8,
                    "too many per-vector MSE outliers ({outliers}/{TRIALS}) for kernel {k:?}"
                );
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
        let check = |vector: &[f32], ctx: String| {
            let coder = TurboPrimaryCoder::<8>::with_kernel(k, vector.len());
            let encoded = coder.encode(vector);
            let decoded = coder.decode(&encoded);
            let reencoded = coder.encode(&decoded);

            let (header, codes) = PrimaryVectorHeader::deserialize(&encoded).unwrap();
            let (reheader, recodes) = PrimaryVectorHeader::deserialize(&reencoded).unwrap();
            assert_eq!(header.lower, reheader.lower, "{ctx}");
            assert_eq!(header.upper, reheader.upper, "{ctx}");
            assert_eq!(header.component_sum, reheader.component_sum, "{ctx}");
            assert_eq!(codes, recodes, "{ctx}");
            assert_eq!(decoded, coder.decode(&reencoded), "{ctx}");
        };

        // Narrow-range vectors where `delta < ULP_f16`, which previously shifted `lower` or
        // `upper` by 1 f16 ULP on re-encode.
        for (label, vector) in [
            ("narrow_pos", &[0.5441097f32, 0.56442, 0.6207856][..]),
            ("narrow_neg", &[-0.7227096f32, -0.69115186][..]),
            ("adjacent_f16", &[0.50015f32, 0.50035][..]),
        ] {
            check(vector, format!("kernel {k:?} case {label}"));
        }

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

            check(&vector, format!("kernel {k:?} index {i} dim {dim}"));
        }
    }
}

#[test]
fn encode_i8_as_tlvq8_kernel_parity() {
    let seed = SysRng.try_next_u64().unwrap();
    println!("SEED {seed:#016x}");
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);

    for dim in [
        0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 257, 1024,
    ] {
        let v: Vec<i8> = (0..dim).map(|_| rng.random::<i8>()).collect();
        for sim in VectorSimilarity::all() {
            let expected = encode_i8_with_kernel(Kernel::Scalar, &v, sim);
            for k in Kernel::accelerated() {
                let actual = encode_i8_with_kernel(k, &v, sim);
                assert_eq!(expected, actual, "kernel={k:?} sim={sim} dim={dim}");
            }
        }
    }
}

#[test]
fn encode_i8_as_tlvq8_euclidean_lossless() {
    let seed = SysRng.try_next_u64().unwrap();
    println!("SEED {seed:#016x}");
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);

    for i in 0..256 {
        let dim = rng.random_range(1..=512);
        let coder = F32VectorCoding::TLVQ8.coder(dim);
        // Mix full-range and narrow-range i8 vectors to confirm zero loss even when max - min < 255.
        let v: Vec<i8> = if i % 2 == 0 {
            (0..dim).map(|_| rng.random::<i8>()).collect()
        } else {
            (0..dim).map(|_| rng.random_range(-20i8..=30)).collect()
        };

        let encoded = crate::encode_i8_as_tlvq8(&v, VectorSimilarity::Euclidean);
        let (header, _) = PrimaryVectorHeader::deserialize(&encoded).unwrap();
        assert_eq!(header.lower, -128.0);
        assert_eq!(header.upper, 127.0);
        assert_eq!(header.perpendicular_error_term, 0.0);
        assert_eq!(header.parallel_error_term, 0.0);

        let decoded = coder.decode(&encoded);
        let expected: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        assert_eq!(decoded, expected, "index={i} dim={dim}");
    }
}

#[test]
fn encode_i8_as_tlvq8_dot_residual_terms_match_explicit() {
    let seed = SysRng.try_next_u64().unwrap();
    println!("SEED {seed:#016x}");
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);

    for i in 0..256 {
        let dim = rng.random_range(1..=512);
        let coder = F32VectorCoding::TLVQ8.coder(dim);
        let v: Vec<i8> = (0..dim).map(|_| rng.random::<i8>()).collect();
        if v.iter().all(|&x| x == 0) {
            continue;
        }

        let mut out = vec![0u8; dim];
        let header = encode_i8_parts_to(Kernel::default(), VectorSimilarity::Dot, &v, &mut out);
        assert_eq!(header.l2_norm, 1.0);

        let encoded = crate::encode_i8_as_tlvq8(&v, VectorSimilarity::Dot);
        let decoded = coder.decode(&encoded);

        let norm = v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        // `encode_i8_parts_to` stores `lower = f16(-128 / norm)` and `upper = f16(127 / norm)`.
        // Half-ULP f16 rounding on bounds of magnitude `128 / norm` is at most `(128 / norm) / 2048`.
        let max_decode_err = (128.0 / norm) / 2048.0 + 1e-5;
        let mut explicit_ip = 0.0f64;
        let mut explicit_err_sq = 0.0f64;
        for (&xi, &di) in v.iter().zip(&decoded) {
            let vi = xi as f64 / norm;
            let ri = vi - di as f64;
            explicit_ip += vi * ri;
            explicit_err_sq += ri * ri;
            assert!(
                ri.abs() <= max_decode_err,
                "index={i} dim={dim} norm={norm} decode error too large: vi={vi} di={di} err={} max={max_decode_err}",
                ri.abs()
            );
        }
        let explicit_perp = (explicit_err_sq - explicit_ip * explicit_ip)
            .max(0.0)
            .sqrt();

        assert_abs_diff_eq!(
            header.parallel_error_term,
            explicit_ip as f32,
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            header.perpendicular_error_term,
            explicit_perp as f32,
            epsilon = 1e-6
        );
    }
}

#[test]
fn encode_i8_as_tlvq8_distances_and_qvd() {
    let seed = SysRng.try_next_u64().unwrap();
    println!("SEED {seed:#016x}");
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);

    for sim in VectorSimilarity::all() {
        for i in 0..256 {
            let dim = rng.random_range(16..=512);
            let i8_coder = crate::int8::VectorCoder::new(dim);
            let tlvq8_coder = F32VectorCoding::TLVQ8.coder(dim);
            let i8_dist = F32VectorCoding::I8.distance_symmetric(sim, dim).unwrap();
            let tlvq8_dist = F32VectorCoding::TLVQ8.distance_symmetric(sim, dim).unwrap();
            let a: Vec<i8> = (0..dim).map(|_| rng.random::<i8>()).collect();
            let b: Vec<i8> = (0..dim).map(|_| rng.random::<i8>()).collect();

            let i8_a = i8_coder.encode(&a);
            let i8_b = i8_coder.encode(&b);
            let exact = i8_dist.distance(&i8_a, &i8_b);

            let enc_a = crate::encode_i8_as_tlvq8(&a, sim);
            let enc_b = crate::encode_i8_as_tlvq8(&b, sim);

            let sym_d = tlvq8_dist.distance(&enc_a, &enc_b);
            let qsym_d = F32VectorCoding::TLVQ8
                .query_distance_symmetric(sim, dim, enc_a.as_slice())
                .unwrap()
                .distance(&enc_b);
            let i8_qvd = crate::tlvq8_query_distance_from_i8(sim, &a);
            let qvd_d = i8_qvd.distance(&enc_b);

            // Cross-compatibility with f32-encoded TLVQ8 documents and queries.
            let f32_a = crate::prepare_vector_from_i8(&a, None, sim.angular(), None);
            let f32_b = crate::prepare_vector_from_i8(&b, None, sim.angular(), None);
            let f32_enc_b = tlvq8_coder.encode(&f32_b);
            let qvd_vs_f32_doc = i8_qvd.distance(&f32_enc_b);
            let f32_qvd_vs_i8_doc = F32VectorCoding::TLVQ8
                .query_distance_asymmetric(sim, f32_a.as_slice())
                .distance(&enc_b);

            let est = i8_qvd.estimated_distance(&enc_b);
            assert!(est.distance.is_finite());
            assert!(est.error.is_finite() && est.error >= 0.0);

            if sim == VectorSimilarity::Euclidean {
                assert_eq!(sym_d, qvd_d, "sim={sim} index={i} dim={dim}");
                assert_eq!(qsym_d, qvd_d, "sim={sim} index={i} dim={dim}");
                let tol = (exact * 1e-5).max(1.0);
                assert_abs_diff_eq!(sym_d, exact, epsilon = tol);
                assert_abs_diff_eq!(qvd_vs_f32_doc, exact, epsilon = (exact * 1e-2).max(10.0));
                assert_abs_diff_eq!(f32_qvd_vs_i8_doc, exact, epsilon = (exact * 1e-2).max(10.0));
            } else {
                assert_abs_diff_eq!(sym_d, exact, epsilon = 2e-3);
                assert_abs_diff_eq!(qsym_d, exact, epsilon = 2e-3);
                assert_abs_diff_eq!(qvd_d, exact, epsilon = 2e-3);
                assert_abs_diff_eq!(qvd_vs_f32_doc, exact, epsilon = 5e-3);
                assert_abs_diff_eq!(f32_qvd_vs_i8_doc, exact, epsilon = 5e-3);
            }
        }
    }
}

#[test]
fn encode_i8_as_tlvq8_degenerates() {
    // Empty vector.
    let empty_coder = F32VectorCoding::TLVQ8.coder(0);
    for sim in VectorSimilarity::all() {
        let enc = crate::encode_i8_as_tlvq8(&[], sim);
        assert_eq!(empty_coder.decode(&enc), Vec::<f32>::new());
        let qvd = crate::tlvq8_query_distance_from_i8(sim, &[]);
        assert!(qvd.distance(&enc).is_finite());
    }

    for dim in [1usize, 16, 65, 256] {
        let coder = F32VectorCoding::TLVQ8.coder(dim);
        let mut one_hot_1 = vec![0i8; dim];
        one_hot_1[0] = 1;
        let mut one_hot_max = vec![0i8; dim];
        one_hot_max[0] = i8::MAX;
        let mut one_hot_min = vec![0i8; dim];
        one_hot_min[0] = i8::MIN;
        let cases: Vec<(&str, Vec<i8>)> = vec![
            ("zero", vec![0; dim]),
            ("const_pos", vec![42; dim]),
            ("const_neg", vec![-42; dim]),
            ("all_min", vec![i8::MIN; dim]),
            ("all_max", vec![i8::MAX; dim]),
            ("one_hot_1", one_hot_1),
            ("one_hot_max", one_hot_max),
            ("one_hot_min", one_hot_min),
            (
                "alternating",
                (0..dim)
                    .map(|i| if i % 2 == 0 { i8::MAX } else { i8::MIN })
                    .collect(),
            ),
        ];

        for sim in VectorSimilarity::all() {
            let sym = F32VectorCoding::TLVQ8.distance_symmetric(sim, dim).unwrap();
            let encoded: Vec<_> = cases
                .iter()
                .map(|(name, v)| {
                    let enc = crate::encode_i8_as_tlvq8(v, sim);
                    let dec = coder.decode(&enc);
                    assert!(
                        dec.iter().all(|x| x.is_finite()),
                        "{sim} dim={dim} {name}: non-finite decode"
                    );
                    (*name, v, enc)
                })
                .collect();

            for (na, va, ea) in &encoded {
                let qvd = crate::tlvq8_query_distance_from_i8(sim, va);
                for (nb, _, eb) in &encoded {
                    let ds = sym.distance(ea, eb);
                    let dq = qvd.distance(eb);
                    let est = qvd.estimated_distance(eb);
                    for (label, d) in [("sym", ds), ("qvd", dq), ("est", est.distance)] {
                        assert!(
                            d.is_finite(),
                            "{sim} dim={dim} {na}<->{nb} {label}: non-finite {d}"
                        );
                        if sim.angular() {
                            assert!(
                                (0.0..=1.0).contains(&d),
                                "{sim} dim={dim} {na}<->{nb} {label}: out of [0, 1]: {d}"
                            );
                        }
                    }
                    assert!(est.error.is_finite() && est.error >= 0.0);
                }
            }
        }
    }
}
