#![allow(unsafe_op_in_unsafe_fn)]

use std::arch::x86_64::{
    __m128i, __m512, __m512i, _MM_FROUND_NO_EXC, _MM_FROUND_TRUNC, _mm_add_pd, _mm_add_ps,
    _mm_cvtps_pd, _mm_cvtsd_f64, _mm_fmadd_pd, _mm_fmadd_ps, _mm_hadd_pd, _mm_hsub_pd,
    _mm_lddqu_si128, _mm_movehl_ps, _mm_mul_pd, _mm_mul_ps, _mm_set1_epi64x, _mm_set1_pd,
    _mm_set1_ps, _mm_storeu_si128, _mm_sub_pd, _mm_sub_ps, _mm256_add_ps, _mm256_castps256_ps128,
    _mm256_cvtepu8_epi16, _mm256_extractf32x4_ps, _mm256_fmadd_ps, _mm256_mul_ps, _mm256_set1_ps,
    _mm256_sub_ps, _mm512_add_epi8, _mm512_add_epi32, _mm512_add_ps, _mm512_and_si512,
    _mm512_broadcast_i32x4, _mm512_castps512_ps256, _mm512_cvtepi16_epi32, _mm512_cvtepi32_epi8,
    _mm512_cvtepu32_ps, _mm512_cvtps_epu32, _mm512_div_ps, _mm512_dpbusd_epi32,
    _mm512_dpwssd_epi32, _mm512_extractf32x8_ps, _mm512_fmadd_ps, _mm512_loadu_epi8,
    _mm512_loadu_ps, _mm512_loadu_si512, _mm512_mask_mul_ps, _mm512_mask_storeu_epi8,
    _mm512_mask_sub_ps, _mm512_maskz_add_epi8, _mm512_maskz_loadu_epi8, _mm512_maskz_loadu_epi64,
    _mm512_maskz_loadu_ps, _mm512_max_ps, _mm512_min_ps, _mm512_mul_ps, _mm512_mullo_epi32,
    _mm512_or_si512, _mm512_popcnt_epi32, _mm512_reduce_add_epi32, _mm512_reduce_add_ps,
    _mm512_reduce_max_ps, _mm512_reduce_min_ps, _mm512_roundscale_ps, _mm512_set_epi32,
    _mm512_set_epi64, _mm512_set1_epi8, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_si512,
    _mm512_shuffle_i64x2, _mm512_sll_epi32, _mm512_srli_epi32, _mm512_srli_epi64,
    _mm512_srlv_epi64, _mm512_storeu_ps, _mm512_storeu_si512, _mm512_sub_ps, _mm512_unpackhi_epi8,
    _mm512_unpacklo_epi8,
};

use crate::lvq::{TurboPrimaryVector, VectorEncodeTerms};
use crate::packing::{self, TURBO_BLOCK_SIZE};

use super::{LAMBDA, MINIMUM_MSE_GRID, QuantizationStats, VectorStats};

/// For an input vector `v` where all values are non-negative, round each value with ties (e.g. 0.5)
/// rounding away from zero.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn mm512_round_nonnegative_ties_away_zero_ps(v: __m512) -> __m512 {
    _mm512_roundscale_ps(
        _mm512_add_ps(v, _mm512_set1_ps(0.5)),
        _MM_FROUND_TRUNC | _MM_FROUND_NO_EXC,
    )
}

#[target_feature(enable = "avx512f")]
pub unsafe fn compute_basic_vector_stats_avx512(vector: &[f32]) -> VectorStats {
    let (head, tail) = vector.as_chunks::<16>();
    let (mut min, mut max, mut dot) = if !head.is_empty() {
        let mut min0 = _mm512_set1_ps(f32::MAX);
        let mut max0 = _mm512_set1_ps(f32::MIN);
        let mut dot0 = _mm512_set1_ps(0.0);

        let (head4, head_rem) = head.as_chunks::<4>();
        if !head4.is_empty() {
            let mut min1 = _mm512_set1_ps(f32::MAX);
            let mut min2 = _mm512_set1_ps(f32::MAX);
            let mut min3 = _mm512_set1_ps(f32::MAX);
            let mut max1 = _mm512_set1_ps(f32::MIN);
            let mut max2 = _mm512_set1_ps(f32::MIN);
            let mut max3 = _mm512_set1_ps(f32::MIN);
            let mut dot1 = _mm512_set1_ps(0.0);
            let mut dot2 = _mm512_set1_ps(0.0);
            let mut dot3 = _mm512_set1_ps(0.0);

            for [c0, c1, c2, c3] in head4 {
                let x0 = _mm512_loadu_ps(c0.as_ptr());
                min0 = _mm512_min_ps(min0, x0);
                max0 = _mm512_max_ps(max0, x0);
                dot0 = _mm512_fmadd_ps(x0, x0, dot0);

                let x1 = _mm512_loadu_ps(c1.as_ptr());
                min1 = _mm512_min_ps(min1, x1);
                max1 = _mm512_max_ps(max1, x1);
                dot1 = _mm512_fmadd_ps(x1, x1, dot1);

                let x2 = _mm512_loadu_ps(c2.as_ptr());
                min2 = _mm512_min_ps(min2, x2);
                max2 = _mm512_max_ps(max2, x2);
                dot2 = _mm512_fmadd_ps(x2, x2, dot2);

                let x3 = _mm512_loadu_ps(c3.as_ptr());
                min3 = _mm512_min_ps(min3, x3);
                max3 = _mm512_max_ps(max3, x3);
                dot3 = _mm512_fmadd_ps(x3, x3, dot3);
            }

            min0 = _mm512_min_ps(_mm512_min_ps(min0, min1), _mm512_min_ps(min2, min3));
            max0 = _mm512_max_ps(_mm512_max_ps(max0, max1), _mm512_max_ps(max2, max3));
            dot0 = _mm512_add_ps(_mm512_add_ps(dot0, dot1), _mm512_add_ps(dot2, dot3));
        }

        for c in head_rem {
            let x = _mm512_loadu_ps(c.as_ptr());
            min0 = _mm512_min_ps(min0, x);
            max0 = _mm512_max_ps(max0, x);
            dot0 = _mm512_fmadd_ps(x, x, dot0);
        }

        (
            _mm512_reduce_min_ps(min0),
            _mm512_reduce_max_ps(max0),
            _mm512_reduce_add_ps(dot0),
        )
    } else {
        (f32::MAX, f32::MIN, 0.0)
    };

    for &x in tail {
        min = x.min(min);
        max = x.max(max);
        dot = x.mul_add(x, dot);
    }

    VectorStats {
        min,
        max,
        l2_norm_sq: dot,
        ..Default::default()
    }
}

#[target_feature(enable = "avx512f,avx,fma,avx512dq")]
pub unsafe fn compute_vector_stats_avx512(vector: &[f32]) -> VectorStats {
    let mut minv = _mm512_set1_ps(f32::MAX);
    let mut maxv = _mm512_set1_ps(f32::MIN);
    let mut meanv = _mm512_set1_ps(0.0);
    let mut variancev = _mm512_set1_ps(0.0);
    let mut dotv = _mm512_set1_ps(0.0);
    let (head, tail) = vector.as_chunks::<16>();
    for (i, c) in head.iter().enumerate() {
        let x = _mm512_loadu_ps(c.as_ptr());
        minv = _mm512_min_ps(minv, x);
        maxv = _mm512_max_ps(maxv, x);
        let delta = _mm512_sub_ps(x, meanv);
        meanv = _mm512_add_ps(meanv, _mm512_div_ps(delta, _mm512_set1_ps((i + 1) as f32)));
        let delta2 = _mm512_sub_ps(x, meanv);
        variancev = _mm512_fmadd_ps(delta, delta2, variancev);
        dotv = _mm512_fmadd_ps(x, x, dotv);
    }

    let base = head.len() * 16;
    let mut min = _mm512_reduce_min_ps(minv);
    let mut max = _mm512_reduce_max_ps(maxv);
    let mut mean = _mm512_reduce_add_ps(meanv) / 16.0;
    let mut variance = {
        let (means_8, m2_8) = {
            let means = (
                _mm512_castps512_ps256(meanv),
                _mm512_extractf32x8_ps(meanv, 1),
            );
            let m2s = (
                _mm512_castps512_ps256(variancev),
                _mm512_extractf32x8_ps(variancev, 1),
            );

            let mean = _mm256_mul_ps(_mm256_add_ps(means.0, means.1), _mm256_set1_ps(0.5));
            let delta = _mm256_sub_ps(means.0, means.1);
            let delta_sq = _mm256_mul_ps(delta, delta);
            let m2 = _mm256_fmadd_ps(
                delta_sq,
                _mm256_set1_ps(base as f32 / 32.0),
                _mm256_add_ps(m2s.0, m2s.1),
            );

            (mean, m2)
        };

        let (means_4, m2_4) = {
            let means = (
                _mm256_castps256_ps128(means_8),
                _mm256_extractf32x4_ps(means_8, 1),
            );
            let m2s = (
                _mm256_castps256_ps128(m2_8),
                _mm256_extractf32x4_ps(m2_8, 1),
            );

            let mean = _mm_mul_ps(_mm_add_ps(means.0, means.1), _mm_set1_ps(0.5));
            let delta = _mm_sub_ps(means.0, means.1);
            let delta_sq = _mm_mul_ps(delta, delta);
            let m2 = _mm_fmadd_ps(
                delta_sq,
                _mm_set1_ps(base as f32 / 16.0),
                _mm_add_ps(m2s.0, m2s.1),
            );

            (mean, m2)
        };

        let (means_2, m2_2) = {
            let means0 = _mm_cvtps_pd(means_4);
            let means1 = _mm_cvtps_pd(_mm_movehl_ps(means_4, means_4));
            let var0 = _mm_cvtps_pd(m2_4);
            let var1 = _mm_cvtps_pd(_mm_movehl_ps(m2_4, m2_4));

            let mean = _mm_mul_pd(_mm_add_pd(means0, means1), _mm_set1_pd(0.5));
            let delta = _mm_sub_pd(means0, means1);
            let delta_sq = _mm_mul_pd(delta, delta);
            let m2 = _mm_fmadd_pd(
                delta_sq,
                _mm_set1_pd(base as f64 / 8.0),
                _mm_add_pd(var0, var1),
            );

            (mean, m2)
        };

        let delta = _mm_hsub_pd(means_2, means_2);
        let delta_sq = _mm_mul_pd(delta, delta);
        _mm_cvtsd_f64(_mm_fmadd_pd(
            delta_sq,
            _mm_set1_pd(base as f64 / 4.0),
            _mm_hadd_pd(m2_2, m2_2),
        )) as f32
    };
    let mut dot = _mm512_reduce_add_ps(dotv);

    for (i, x) in tail.iter().enumerate() {
        min = x.min(min);
        max = x.max(max);
        let delta = *x - mean;
        mean += delta / (base + i + 1) as f32;
        variance += delta * (x - mean);
        dot += x * x;
    }

    VectorStats {
        min,
        max,
        mean,
        std_dev: (variance / vector.len() as f32).sqrt(),
        l2_norm_sq: dot,
    }
}

#[target_feature(enable = "avx512f")]
pub unsafe fn optimize_interval_avx512(
    vector: &[f32],
    stats: &VectorStats,
    bits: usize,
) -> (f32, f32) {
    let norm_sq = stats.l2_norm_sq;
    let mut loss = unsafe { compute_loss(vector, (stats.min, stats.max), norm_sq.into(), bits) };

    let scale = (1.0 - LAMBDA) / norm_sq;
    let mut lower =
        (MINIMUM_MSE_GRID[bits - 1].0 * stats.std_dev + stats.mean).clamp(stats.min, stats.max);
    let mut upper =
        (MINIMUM_MSE_GRID[bits - 1].1 * stats.std_dev + stats.mean).clamp(stats.min, stats.max);

    let points_incl = ((1 << bits) - 1) as f32;
    for _ in 0..5 {
        let lowerv = _mm512_set1_ps(lower);
        let upperv = _mm512_set1_ps(upper);
        let step_inv = _mm512_set1_ps(points_incl / (upper - lower));
        let points_incl_inv = _mm512_set1_ps(1.0 / points_incl);
        // calculate the grid points for coordinate descent.
        let mut daav = _mm512_set1_ps(0.0);
        let mut dabv = _mm512_set1_ps(0.0);
        let mut dbbv = _mm512_set1_ps(0.0);
        let mut daxv = _mm512_set1_ps(0.0);
        let mut dbxv = _mm512_set1_ps(0.0);
        for c in vector.chunks(16) {
            let mask = u16::MAX >> (16 - c.len());
            let xv = _mm512_maskz_loadu_ps(mask, c.as_ptr());
            let mut xq = _mm512_max_ps(xv, lowerv);
            xq = _mm512_min_ps(xq, upperv);
            xq = _mm512_sub_ps(xq, lowerv);
            xq = _mm512_mul_ps(xq, step_inv);
            xq = mm512_round_nonnegative_ties_away_zero_ps(xq);
            let s = _mm512_mask_mul_ps(_mm512_set1_ps(0.0), mask, xq, points_incl_inv);
            let s1 = _mm512_mask_sub_ps(_mm512_set1_ps(0.0), mask, _mm512_set1_ps(1.0), s);
            daav = _mm512_fmadd_ps(s1, s1, daav);
            dabv = _mm512_fmadd_ps(s1, s, dabv);
            dbbv = _mm512_fmadd_ps(s, s, dbbv);
            daxv = _mm512_fmadd_ps(xv, s1, daxv);
            dbxv = _mm512_fmadd_ps(xv, s, dbxv);
        }

        let daa = _mm512_reduce_add_ps(daav);
        let dab = _mm512_reduce_add_ps(dabv);
        let dbb = _mm512_reduce_add_ps(dbbv);
        let dax = _mm512_reduce_add_ps(daxv);
        let dbx = _mm512_reduce_add_ps(dbxv);

        let m0 = scale * dax * dax + LAMBDA * daa;
        let m1 = scale * dax * dbx + LAMBDA * dab;
        let m2 = scale * dbx * dbx + LAMBDA * dbb;
        let det = m0 * m2 - m1 * m1;
        // if the determinant is zero we can't update the interval
        if det == 0.0 {
            break;
        }

        let lower_candidate = (m2 * dax - m1 * dbx) / det;
        let upper_candidate = (m0 * dbx - m1 * dax) / det;
        if (lower - lower_candidate).abs() < 1e-8 && (upper - upper_candidate).abs() < 1e-8 {
            break;
        }
        let loss_candidate = unsafe {
            compute_loss(
                vector,
                (lower_candidate, upper_candidate),
                norm_sq.into(),
                bits,
            )
        };
        if loss_candidate > loss {
            break;
        }
        lower = lower_candidate;
        upper = upper_candidate;
        loss = loss_candidate;
    }
    (lower, upper)
}

#[target_feature(enable = "avx512f,avx512vbmi2")]
unsafe fn compute_loss(vector: &[f32], interval: (f32, f32), norm_sq: f64, bits: usize) -> f64 {
    let a: f64 = interval.0.into();
    let b: f64 = interval.1.into();
    let step = (b - a) / ((1 << bits) - 1) as f64;
    let step_inv = step.recip();

    let av = _mm512_set1_ps(a as f32);
    let bv = _mm512_set1_ps(b as f32);
    let stepv = _mm512_set1_ps(step as f32);
    let step_invv = _mm512_set1_ps(step_inv as f32);
    let mut xev = _mm512_set1_ps(0.0);
    let mut ev = _mm512_set1_ps(0.0);
    for c in vector.chunks(16) {
        let mask = u16::MAX >> (16 - c.len());
        let xi = _mm512_maskz_loadu_ps(mask, c.as_ptr());
        let mut xiq = _mm512_max_ps(xi, av);
        xiq = _mm512_min_ps(xiq, bv);
        xiq = _mm512_sub_ps(xiq, av);
        xiq = _mm512_mul_ps(xiq, step_invv);
        xiq = mm512_round_nonnegative_ties_away_zero_ps(xiq);
        xiq = _mm512_fmadd_ps(stepv, xiq, av);
        let diff = _mm512_mask_sub_ps(_mm512_set1_ps(0.0), mask, xi, xiq);
        xev = _mm512_fmadd_ps(xi, diff, xev);
        ev = _mm512_fmadd_ps(diff, diff, ev);
    }

    let xe = _mm512_reduce_add_ps(xev) as f64;
    let e = _mm512_reduce_add_ps(ev) as f64;
    (1.0 - LAMBDA as f64) * xe * xe / norm_sq + LAMBDA as f64 * e
}

#[target_feature(enable = "avx512f")]
pub unsafe fn primary_quantize_and_pack_avx512<const B: usize>(
    vector: &[f32],
    terms: VectorEncodeTerms,
    out: &mut [u8],
) -> QuantizationStats {
    let tail_split = vector.len() & !(packing::block_dim(B) - 1);
    let (in_head, in_tail) = vector.split_at(tail_split);
    let (out_head, out_tail) = out.split_at_mut(packing::byte_len(tail_split, B));

    let mut stats = if !in_head.is_empty() {
        let terms = VectorEncodeTermsAvx512::from_terms(&terms);
        let mut qbuf = _mm512_set1_epi32(0);
        let mut component_sum = _mm512_set1_epi32(0);
        let mut residual_error_sq = _mm512_set1_ps(0.0);
        let mut residual_ip = _mm512_set1_ps(0.0);
        let mut shift = 0;
        for i in (0..tail_split).step_by(16) {
            let v = _mm512_loadu_ps(in_head.as_ptr().add(i));
            let q = terms.quantize(v);
            let d = terms.dequantize(q);
            let diff = _mm512_sub_ps(v, d);
            residual_error_sq = _mm512_fmadd_ps(diff, diff, residual_error_sq);
            residual_ip = _mm512_fmadd_ps(v, diff, residual_ip);
            component_sum = _mm512_add_epi32(component_sum, q);
            qbuf = _mm512_or_si512(qbuf, _mm512_sll_epi32(q, _mm_set1_epi64x(shift as i64)));
            shift += B;
            if shift == 8 {
                _mm_storeu_si128(
                    out_head.as_mut_ptr().add(i / packing::block_dim(B) * 16) as *mut __m128i,
                    _mm512_cvtepi32_epi8(qbuf),
                );
                qbuf = _mm512_set1_epi32(0);
                shift = 0;
            }
        }

        // tail_split should be a multiple of the number of dimensions per block.
        assert_eq!(shift, 0);

        QuantizationStats {
            primary_component_sum: _mm512_reduce_add_epi32(component_sum) as u32,
            residual_error_sq: _mm512_reduce_add_ps(residual_error_sq),
            residual_ip: _mm512_reduce_add_ps(residual_ip),
        }
    } else {
        QuantizationStats::default()
    };

    if !in_tail.is_empty() {
        stats += super::scalar::primary_quantize_and_pack::<B>(in_tail, terms, out_tail);
    }

    stats
}

#[target_feature(enable = "avx512f,avx512bw,avx2")]
pub unsafe fn primary_decode_avx512<const B: usize>(
    vector: TurboPrimaryVector<'_, B>,
    out: &mut [f32],
) {
    let (tail_split, in_head, in_tail) = vector.split_tail(out.len());
    let (out_head, out_tail) = out.split_at_mut(tail_split);

    if !in_head.rep.data.is_empty() {
        unsafe {
            let load_interval = TURBO_BLOCK_SIZE * 8 / B;
            let lower = _mm512_set1_ps(vector.rep.terms.lower);
            let delta = _mm512_set1_ps(vector.rep.terms.delta);
            let mask = _mm512_set1_epi32(i32::from(u8::MAX >> (8 - B)));
            let mut d = _mm512_set1_epi32(0);
            for i in (0..tail_split).step_by(16) {
                d = if i.is_multiple_of(load_interval) {
                    // Load 16 bytes but expand such that each byte is LSB of a 32-bit integer
                    _mm512_cvtepi16_epi32(_mm256_cvtepu8_epi16(_mm_lddqu_si128(
                        in_head
                            .rep
                            .data
                            .as_ptr()
                            .add(i / load_interval * TURBO_BLOCK_SIZE)
                            as *const __m128i,
                    )))
                } else {
                    match B {
                        1 => _mm512_srli_epi32::<1>(d),
                        2 => _mm512_srli_epi32::<2>(d),
                        4 => _mm512_srli_epi32::<4>(d),
                        // 8 will load on every iteration of the loop.
                        _ => unreachable!(),
                    }
                };
                _mm512_storeu_ps(
                    out_head.as_mut_ptr().add(i),
                    _mm512_fmadd_ps(_mm512_cvtepu32_ps(_mm512_and_si512(d, mask)), delta, lower),
                );
            }
        }
    }

    if !in_tail.rep.data.is_empty() {
        super::scalar::primary_decode::<B>(in_tail, out_tail);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
pub unsafe fn encode_i8_bytes_avx512(vector: &[i8], out: &mut [u8]) -> (u32, u32) {
    assert_eq!(vector.len(), out.len());
    let sign_flip = _mm512_set1_epi8(-128);
    let ones = _mm512_set1_epi8(1);
    let mut sum_q = _mm512_setzero_si512();
    let mut ip_qx = _mm512_setzero_si512();

    // Flipping the sign bit is equivalent to wrapping +128 in i8, so q_i = x_i + 128 in u8.
    // VNNI dpbusd computes u8*i8 -> i32, giving both sum(q_i) and sum(q_i * x_i) = sum(x_i^2) +
    // 128 * sum(x_i) in two instructions per 64 elements.
    let (vhead, vtail) = vector.as_chunks::<64>();
    let (ohead, otail) = out.as_chunks_mut::<64>();
    for (vc, oc) in vhead.iter().zip(ohead.iter_mut()) {
        let x = _mm512_loadu_si512(vc.as_ptr() as *const __m512i);
        let q = _mm512_add_epi8(x, sign_flip);
        _mm512_storeu_si512(oc.as_mut_ptr() as *mut __m512i, q);
        sum_q = _mm512_dpbusd_epi32(sum_q, q, ones);
        ip_qx = _mm512_dpbusd_epi32(ip_qx, q, x);
    }

    if !vtail.is_empty() {
        let mask = u64::MAX >> (64 - vtail.len());
        let x = _mm512_maskz_loadu_epi8(mask, vtail.as_ptr());
        let q = _mm512_maskz_add_epi8(mask, x, sign_flip);
        _mm512_mask_storeu_epi8(otail.as_mut_ptr() as *mut i8, mask, q);
        sum_q = _mm512_dpbusd_epi32(sum_q, q, ones);
        ip_qx = _mm512_dpbusd_epi32(ip_qx, q, x);
    }

    let component_sum = _mm512_reduce_add_epi32(sum_q) as u32;
    let sum_x = component_sum.wrapping_sub((vector.len() as u32).wrapping_shl(7));
    let l2_norm_sq = (_mm512_reduce_add_epi32(ip_qx) as u32).wrapping_sub(sum_x.wrapping_shl(7));
    (component_sum, l2_norm_sq)
}

#[target_feature(enable = "avx512vnni,avx512bw,avx512vl,avx512vpopcntdq,avx512f")]
#[inline]
pub unsafe fn dot_u8_avx512<const B: usize>(a: &[u8], b: &[u8]) -> u32 {
    match B {
        1 => crate::kernels::x86_64::avx512::bitstring_inner_product(a, b),
        2 => {
            let mut dot0 = _mm512_set1_epi32(0);
            let mut dot1 = _mm512_set1_epi32(0);
            let mut dot2 = _mm512_set1_epi32(0);
            let mut dot3 = _mm512_set1_epi32(0);
            let dibit_mask = _mm512_set1_epi8(0x3);
            for (ac, bc) in a.chunks(64).zip(b.chunks(64)) {
                let mask = u64::MAX >> (64 - ac.len());
                let av = _mm512_maskz_loadu_epi8(mask, ac.as_ptr() as *const i8);
                let bv = _mm512_maskz_loadu_epi8(mask, bc.as_ptr() as *const i8);

                dot0 = _mm512_dpbusd_epi32(
                    dot0,
                    _mm512_and_si512(av, dibit_mask),
                    _mm512_and_si512(bv, dibit_mask),
                );
                dot1 = _mm512_dpbusd_epi32(
                    dot1,
                    _mm512_and_si512(_mm512_srli_epi64::<2>(av), dibit_mask),
                    _mm512_and_si512(_mm512_srli_epi64::<2>(bv), dibit_mask),
                );
                dot2 = _mm512_dpbusd_epi32(
                    dot2,
                    _mm512_and_si512(_mm512_srli_epi64::<4>(av), dibit_mask),
                    _mm512_and_si512(_mm512_srli_epi64::<4>(bv), dibit_mask),
                );
                dot3 = _mm512_dpbusd_epi32(
                    dot3,
                    _mm512_and_si512(_mm512_srli_epi64::<6>(av), dibit_mask),
                    _mm512_and_si512(_mm512_srli_epi64::<6>(bv), dibit_mask),
                );
            }
            dot0 = _mm512_add_epi32(dot0, dot1);
            dot2 = _mm512_add_epi32(dot2, dot3);
            _mm512_reduce_add_epi32(_mm512_add_epi32(dot0, dot2)) as u32
        }
        4 => {
            let mut dot0 = _mm512_set1_epi32(0);
            let mut dot1 = _mm512_set1_epi32(0);
            let nibble_mask = _mm512_set1_epi8(0xf);
            for (ac, bc) in a.chunks(64).zip(b.chunks(64)) {
                let mask = u64::MAX >> (64 - ac.len());
                let av = _mm512_maskz_loadu_epi8(mask, ac.as_ptr() as *const i8);
                let av_even = _mm512_and_si512(av, nibble_mask);
                let av_odd = _mm512_and_si512(_mm512_srli_epi64::<4>(av), nibble_mask);
                let bv = _mm512_maskz_loadu_epi8(mask, bc.as_ptr() as *const i8);
                let bv_even = _mm512_and_si512(bv, nibble_mask);
                let bv_odd = _mm512_and_si512(_mm512_srli_epi64::<4>(bv), nibble_mask);

                dot0 = _mm512_dpbusd_epi32(dot0, av_even, bv_even);
                dot1 = _mm512_dpbusd_epi32(dot1, av_odd, bv_odd);
            }
            _mm512_reduce_add_epi32(_mm512_add_epi32(dot0, dot1)) as u32
        }
        8 => {
            let zero = _mm512_set1_epi8(0);
            let mut dot0 = _mm512_set1_epi32(0);
            let mut dot1 = _mm512_set1_epi32(0);
            for (ac, bc) in a.chunks(64).zip(b.chunks(64)) {
                let mask = u64::MAX >> (64 - ac.len());
                let av = _mm512_maskz_loadu_epi8(mask, ac.as_ptr() as *const i8);
                let av_lo = _mm512_unpacklo_epi8(av, zero);
                let av_hi = _mm512_unpackhi_epi8(av, zero);
                let bv = _mm512_maskz_loadu_epi8(mask, bc.as_ptr() as *const i8);
                let bv_lo = _mm512_unpacklo_epi8(bv, zero);
                let bv_hi = _mm512_unpackhi_epi8(bv, zero);

                dot0 = _mm512_dpwssd_epi32(dot0, av_lo, bv_lo);
                dot1 = _mm512_dpwssd_epi32(dot1, av_hi, bv_hi);
            }
            _mm512_reduce_add_epi32(_mm512_add_epi32(dot0, dot1)) as u32
        }
        _ => unimplemented!(),
    }
}

#[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
#[inline]
pub unsafe fn primary_query8_dot_unnormalized_avx512<const B: usize>(
    query: &[u8],
    doc: &TurboPrimaryVector<'_, B>,
) -> u32 {
    // 1, 2, and 4 bits are specialized. 8 bit can use the symmetrical impl.
    match B {
        1 | 2 | 4 => {}
        8 => return dot_u8_avx512::<8>(query, doc.rep.data),
        _ => unimplemented!(),
    }

    let (tail_split, doc_head, doc_tail) = doc.split_tail(query.len());
    let (query_head, query_tail) = query.split_at(tail_split);
    // TODO: unroll these loops to use more accumulator registers.
    let mut dot = match B {
        1 => {
            let mut dot0 = _mm512_set1_epi32(0);
            let mut dot1 = _mm512_set1_epi32(0);
            for i in (0..tail_split).step_by(128) {
                let (dv64, dv128) = unpack_u1_avx512(_mm_lddqu_si128(
                    doc_head.rep.data.as_ptr().add(i / 128 * 16) as *const __m128i,
                ));

                dot0 = _mm512_dpbusd_epi32(
                    dot0,
                    _mm512_loadu_epi8(query_head.as_ptr().add(i) as *const i8),
                    dv64,
                );
                dot1 = _mm512_dpbusd_epi32(
                    dot1,
                    _mm512_loadu_epi8(query_head.as_ptr().add(i + 64) as *const i8),
                    dv128,
                );
            }

            _mm512_reduce_add_epi32(_mm512_add_epi32(dot0, dot1)) as u32
        }
        2 => {
            let mut dot = _mm512_set1_epi32(0);
            for i in (0..tail_split).step_by(64) {
                let dv = unpack_u2_avx512(_mm_lddqu_si128(
                    doc_head.rep.data.as_ptr().add(i / 64 * 16) as *const __m128i,
                ));

                dot = _mm512_dpbusd_epi32(
                    dot,
                    _mm512_loadu_epi8(query_head.as_ptr().add(i) as *const i8),
                    dv,
                );
            }

            _mm512_reduce_add_epi32(dot) as u32
        }
        4 => {
            let mut dot = _mm512_set1_epi32(0);
            for i in (0..tail_split).step_by(64) {
                let load_mask = u8::MAX >> (8 - (tail_split - i).min(64) / 16);
                let dv = unpack_u4_avx512(_mm512_maskz_loadu_epi64(
                    load_mask,
                    doc_head.rep.data.as_ptr().add(i / 2) as *const i64,
                ));

                dot = _mm512_dpbusd_epi32(
                    dot,
                    _mm512_maskz_loadu_epi8(
                        u64::MAX >> (64 - (tail_split - i).min(64)),
                        query_head.as_ptr().add(i) as *const i8,
                    ),
                    dv,
                );
            }

            _mm512_reduce_add_epi32(dot) as u32
        }
        _ => unreachable!(),
    };

    if !query_tail.is_empty() {
        dot += super::scalar::primary_query8_dot_unnormalized::<B>(query_tail, &doc_tail);
    }
    dot
}

/// Compute the unnormalized dot product of a bitplane-split 4-bit query with a 1-bit document.
///
/// `query` must be the output of `packing::bitplane_split4()`; `doc` is the packed 1-bit document
/// data covering the same number of dimensions (`query.len() * 2`).
#[target_feature(enable = "avx512f,avx512bw,avx512vpopcntdq")]
#[inline]
pub unsafe fn query4_doc1_bitplane_dot_avx512(query: &[u8], doc: &[u8]) -> u32 {
    let (qhead, qtail) = query.as_chunks::<64>();
    let (dhead, dtail) = doc.split_at(qhead.len() * 16);

    // Each 64 byte query chunk holds the four 128-bit query bitplanes for the 128 dimensions
    // covered by the matching 16 doc bytes, so one 512-bit load covers all four planes and the
    // doc value can be broadcast to each 128-bit lane.
    //
    // Popcounts are accumulated per 32-bit lane and only weighted by the plane significance at
    // the end: each iteration adds at most 32 to a lane, so this can absorb millions of
    // iterations before overflow.
    let mut dot = {
        let mut acc = _mm512_set1_epi32(0);
        for (q, d) in qhead.iter().zip(dhead.as_chunks::<16>().0) {
            let q = _mm512_loadu_epi8(q.as_ptr() as *const i8);
            let d = _mm512_broadcast_i32x4(_mm_lddqu_si128(d.as_ptr() as *const __m128i));
            acc = _mm512_add_epi32(acc, _mm512_popcnt_epi32(_mm512_and_si512(q, d)));
        }

        // Weight each 128-bit lane (one bitplane) by its significance before reducing.
        let weights = _mm512_set_epi32(8, 8, 8, 8, 4, 4, 4, 4, 2, 2, 2, 2, 1, 1, 1, 1);
        _mm512_reduce_add_epi32(_mm512_mullo_epi32(acc, weights)) as u32
    };

    if !qtail.is_empty() {
        dot += super::scalar::query4_doc1_bitplane_dot(qtail, dtail);
    }

    dot
}

struct VectorEncodeTermsAvx512 {
    lower: __m512,
    upper: __m512,
    delta_inv: __m512,
    delta: __m512,
}

impl VectorEncodeTermsAvx512 {
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn from_terms(terms: &VectorEncodeTerms) -> Self {
        Self {
            lower: _mm512_set1_ps(terms.lower),
            upper: _mm512_set1_ps(terms.upper),
            delta_inv: _mm512_set1_ps(terms.delta_inv),
            delta: _mm512_set1_ps(terms.delta),
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn quantize(&self, v: __m512) -> __m512i {
        let v = _mm512_min_ps(v, self.upper);
        let v = _mm512_max_ps(v, self.lower);
        let v = _mm512_sub_ps(v, self.lower);
        let v = _mm512_mul_ps(v, self.delta_inv);
        let v = mm512_round_nonnegative_ties_away_zero_ps(v);
        _mm512_cvtps_epu32(v)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn dequantize(&self, v: __m512i) -> __m512 {
        _mm512_fmadd_ps(_mm512_cvtepu32_ps(v), self.delta, self.lower)
    }
}

/// Unpack 128 bits of u1 input as 128 bytes with 1 dimension per byte.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn unpack_u1_avx512(v: __m128i) -> (__m512i, __m512i) {
    // Broadcast the 128 bit to all lanes in the 512 bit register.
    let b = _mm512_broadcast_i32x4(v);
    // Shift each 128 bit lane to the right to expose bits [0, 1, 2, 3]
    let shifted = _mm512_srlv_epi64(b, _mm512_set_epi64(3, 3, 2, 2, 1, 1, 0, 0));
    // Shift one copy of the register right by 4 to expose bits [4, 5, 6, 7].
    // Then mask both outputs to the lowest byte.
    let mask = _mm512_set1_epi8(1);
    (
        _mm512_and_si512(shifted, mask),
        _mm512_and_si512(_mm512_srli_epi64::<4>(shifted), mask),
    )
}

/// Unpack 128 bits of u2 input as 64 bytes with 1 dimension per byte.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn unpack_u2_avx512(v: __m128i) -> __m512i {
    // Broadcast the 128 bit to all lanes in the 512 bit register.
    let b = _mm512_broadcast_i32x4(v);
    // Shift each 128 bit lane to the right to expose bits [0, 2, 4, 6]
    let shifted = _mm512_srlv_epi64(b, _mm512_set_epi64(6, 6, 4, 4, 2, 2, 0, 0));
    // Mask each dimensio ndown to 2 bits.
    _mm512_and_si512(shifted, _mm512_set1_epi8(3))
}

/// Unpack 256 bits of u4 input (passed as 512) as 64 bytes with 1 dimension per byte.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn unpack_u4_avx512(v: __m512i) -> __m512i {
    // Broadcast to place the low 128 bits end-to-end as 256, do the same with the next 128.
    let b = _mm512_shuffle_i64x2::<0b0101_0000>(v, v);
    // Shift each 128 bit lane right [0, 4, 0, 4] to align the low nibbles correctly.
    let shifted = _mm512_srlv_epi64(b, _mm512_set_epi64(4, 4, 0, 0, 4, 4, 0, 0));
    // Mask each dimension down to 4 bits.
    _mm512_and_si512(shifted, _mm512_set1_epi8(0xf))
}

#[cfg(test)]
mod test {
    use crate::packing;

    #[test]
    fn query4_doc1_bitplane_dot() {
        if !std::arch::is_x86_feature_detected!("avx512vpopcntdq") {
            return;
        }

        // Cover full 128-dim blocks plus every kind of tail.
        for dims in [4usize, 17, 128, 129, 200, 256, 384, 999] {
            let query4 = (0..dims.div_ceil(2))
                .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
                .collect::<Vec<_>>();
            let query = packing::bitplane_split4(&query4);
            let doc = (0..dims.div_ceil(8))
                .map(|i| (i as u8).wrapping_mul(101).wrapping_add(7))
                .collect::<Vec<_>>();
            assert_eq!(
                unsafe { super::query4_doc1_bitplane_dot_avx512(&query, &doc) },
                crate::lvq::scalar::query4_doc1_bitplane_dot(&query, &doc),
                "dims={dims}"
            );
        }
    }
}
