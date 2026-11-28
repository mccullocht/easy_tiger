//! Platform-independent RSLM kernel implementations written in safe Rust.

#[inline(always)]
pub fn inner_product4(codebook: &[i8; 16], query_i8: &[i8], doc: &[u8]) -> i32 {
    let mut acc = 0i32;
    for (&b, &[q0, q1]) in doc.iter().zip(query_i8.as_chunks::<2>().0.iter()) {
        acc += codebook[(b & 0x0f) as usize] as i32 * q0 as i32;
        acc += codebook[(b >> 4) as usize] as i32 * q1 as i32;
    }
    acc
}
