//! Scalar implementations of kernel functions.

/// Computes the unsigned bitwise inner product (AND + popcount) of two bit strings byte-by-byte
/// for processing a vector `tail`.
#[inline]
pub fn bitstring_inner_product_tail(a: &[u8], b: &[u8]) -> u32 {
    a.iter()
        .zip(b.iter())
        .map(|(a, b)| (a & b).count_ones())
        .sum::<u32>()
}

/// Compute a 4-bit by 1-bit inner product in the turbo packed format.
///
/// The bitwise comparison is an unsigned dot product (AND) of bit vectors.
///
/// Dimensions are packed in 16 byte blocks with a potential remainder. `a` has 4x as many blocks
/// as `b`, where each block in `a` represents a bitplane split of a 4-bit query.
#[inline]
pub fn turbo_4x1_inner_product(a: &[u8], b: &[u8]) -> u32 {
    let (ahead, atail) = a.as_chunks::<64>();
    let (bhead, btail) = b.split_at(ahead.len() * 16);
    let bhead = bhead.as_chunks::<16>().0;
    let mut pdot = [0u32; 4];
    for (a, b) in ahead.iter().zip(bhead.iter()) {
        let ac = a.as_chunks::<16>().0;
        let a0 = u128::from_le_bytes(ac[0]);
        let a1 = u128::from_le_bytes(ac[1]);
        let a2 = u128::from_le_bytes(ac[2]);
        let a3 = u128::from_le_bytes(ac[3]);
        let b = u128::from_le_bytes(*b);

        pdot[0] += (a0 & b).count_ones();
        pdot[1] += (a1 & b).count_ones();
        pdot[2] += (a2 & b).count_ones();
        pdot[3] += (a3 & b).count_ones();
    }

    let tail_dot = if !atail.is_empty() {
        turbo_4x1_inner_product_tail(atail, btail)
    } else {
        0
    };
    tail_dot + pdot[0] + pdot[1] * 2 + pdot[2] * 4 + pdot[3] * 8
}

/// Compute a 4-bit by 1-bit unsigned inner product in the turbo packed format byte-by-byte.
#[inline]
pub fn turbo_4x1_inner_product_tail(a: &[u8], b: &[u8]) -> u32 {
    let mut pdot = [0u32; 4];
    let mut ait = a.chunks(a.len() / 4);
    let a = [
        ait.next().unwrap(),
        ait.next().unwrap(),
        ait.next().unwrap(),
        ait.next().unwrap(),
    ];

    for (i, &b) in b.iter().enumerate() {
        pdot[0] += (a[0][i] & b).count_ones();
        pdot[1] += (a[1][i] & b).count_ones();
        pdot[2] += (a[2][i] & b).count_ones();
        pdot[3] += (a[3][i] & b).count_ones();
    }

    pdot[0] + pdot[1] * 2 + pdot[2] * 4 + pdot[3] * 8
}
