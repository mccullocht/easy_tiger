//! aarch64 kernel implementations for RSLM.

/// NEON-specific kernel implementations.
pub mod neon {
    use std::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vandq_u8, vdotq_s32, vdupq_n_s32, vdupq_n_u8, vld1q_s8, vld1q_u8,
        vqtbl1q_s8, vshrq_n_u8,
    };

    #[target_feature(enable = "dotprod")]
    pub unsafe fn inner_product4(codebook: &[i8; 16], query_i8: &[i8], doc: &[u8]) -> i32 {
        let (doc_head, doc_tail) = doc.as_chunks::<16>();
        let (q_head, q_tail) = query_i8.as_chunks::<32>();
        assert_eq!(doc_head.len(), q_head.len());

        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let cb = unsafe { vld1q_s8(codebook.as_ptr()) };
        let mask_0f = vdupq_n_u8(0x0f);

        for (d16, q32) in doc_head.iter().zip(q_head.iter()) {
            let packed = unsafe { vld1q_u8(d16.as_ptr()) };
            let lo = vandq_u8(packed, mask_0f);
            let hi = vshrq_n_u8::<4>(packed);
            let d_lo = vqtbl1q_s8(cb, lo);
            let d_hi = vqtbl1q_s8(cb, hi);
            let q_lo = unsafe { vld1q_s8(q32.as_ptr()) };
            let q_hi = unsafe { vld1q_s8(q32.as_ptr().add(16)) };
            acc0 = vdotq_s32(acc0, d_lo, q_lo);
            acc1 = vdotq_s32(acc1, d_hi, q_hi);
        }

        vaddvq_s32(vaddq_s32(acc0, acc1))
            + super::super::scalar::inner_product4(codebook, q_tail, doc_tail)
    }
}
