use super::Kernel;

/// Scalar kernel for QuIVer operations implemented in safe Rust.
#[derive(Default)]
pub struct Scalar;

impl Kernel for Scalar {
    #[inline]
    fn tau(&self, v: &[f32]) -> f32 {
        v.iter().copied().map(f32::abs).sum::<f32>() / v.len() as f32
    }

    #[inline]
    fn quantize(&self, v: &[f32], tau: f32, out: &mut [u8]) -> (f32, f32, u32) {
        let mut weak_sum = 0.0f32;
        let mut strong_sum = 0.0f32;
        let mut strong_count = 0u32;
        out.fill(0);
        let mut packer = crate::packing::TurboPacker::<2>::new(out);
        for &d in v.iter() {
            let q = if d.is_sign_positive() { 2u8 } else { 0u8 }
                | if d.abs() > tau {
                    strong_sum += d.abs();
                    strong_count += 1;
                    1u8
                } else {
                    weak_sum += d.abs();
                    0u8
                };
            packer.push(q);
        }
        (weak_sum, strong_sum, strong_count)
    }

    #[inline]
    fn asymmetric_distance(&self, q: &[i8], d: &[u8], weak: i8, strong: i8) -> i32 {
        let table = [-weak as i32, -strong as i32, weak as i32, strong as i32];
        q.iter()
            .map(|x| *x as i32)
            .zip(crate::packing::TurboUnpacker::<2>::new(d).map(|x| table[x as usize]))
            .map(|(q, d)| q * d)
            .sum::<i32>()
    }
}
