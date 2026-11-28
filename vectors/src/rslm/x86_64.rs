//! x86_64 kernel implementations for RSLM.

/// AVX-512 specific kernel implementations.
pub mod avx512 {
    use std::arch::x86_64::{
        __m128i, __m512i, _mm_loadu_si128, _mm512_add_epi32, _mm512_and_si512,
        _mm512_broadcast_i32x4, _mm512_dpbusd_epi32, _mm512_loadu_si512, _mm512_reduce_add_epi32,
        _mm512_set1_epi8, _mm512_setzero_si512, _mm512_shuffle_epi8, _mm512_srli_epi16,
        _mm512_xor_si512,
    };

    /// Compute the inner product of a 128-dimension-blocked `i8` query (`[even_0..63, odd_0..63]`
    /// per 128-dim block followed by a sequential tail) against a nibble-packed 4-bit doc using
    /// `codebook`.
    ///
    /// `query_head_sum` must equal the sum of all `i8` elements in the full 128-dim head blocks of
    /// `query_i8` so the `+128` offset applied to make `codebook` unsigned for `vpdpbusd` can be
    /// removed without accumulating a query sum inside the hot loop.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[inline]
    pub unsafe fn inner_product4(
        codebook: &[i8; 16],
        query_i8: &[i8],
        query_head_sum: i32,
        doc: &[u8],
    ) -> i32 {
        let (doc_head, doc_tail) = doc.as_chunks::<64>();
        let (q_head, q_tail) = query_i8.as_chunks::<128>();

        let head_blocks = doc_head.len().min(q_head.len());
        let head_ip = if head_blocks > 0 {
            let raw = unsafe {
                let cb_i8 =
                    _mm512_broadcast_i32x4(_mm_loadu_si128(codebook.as_ptr() as *const __m128i));
                // Shift `codebook` from `i8` into logical `u8` (`c + 128`) once outside the loop
                // so `vpdpbusd` can consume decoded doc bytes directly as unsigned operands.
                let cb_u8 = _mm512_xor_si512(cb_i8, _mm512_set1_epi8(-128));
                let mask_0f = _mm512_set1_epi8(0x0f);

                let mut acc0 = _mm512_setzero_si512();
                let mut acc1 = _mm512_setzero_si512();
                for (d64, q128) in doc_head.iter().zip(q_head.iter()) {
                    let packed = _mm512_loadu_si512(d64.as_ptr() as *const __m512i);
                    let lo = _mm512_and_si512(packed, mask_0f);
                    let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(packed), mask_0f);
                    let d_lo = _mm512_shuffle_epi8(cb_u8, lo);
                    let d_hi = _mm512_shuffle_epi8(cb_u8, hi);
                    let q_lo = _mm512_loadu_si512(q128.as_ptr() as *const __m512i);
                    let q_hi = _mm512_loadu_si512(q128.as_ptr().add(64) as *const __m512i);
                    acc0 = _mm512_dpbusd_epi32(acc0, d_lo, q_lo);
                    acc1 = _mm512_dpbusd_epi32(acc1, d_hi, q_hi);
                }
                _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1))
            };
            let q_sum = if head_blocks == q_head.len() {
                query_head_sum
            } else {
                q_head[..head_blocks]
                    .iter()
                    .flatten()
                    .map(|&x| x as i32)
                    .sum()
            };
            raw.wrapping_sub(q_sum.wrapping_mul(128))
        } else {
            0
        };

        head_ip + super::super::scalar::inner_product4(codebook, q_tail, doc_tail)
    }
}
