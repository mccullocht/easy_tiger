use std::io;

use clap::Args;
use easy_tiger::input::VectorStore;
use indicatif::ParallelProgressIterator;
use rayon::prelude::*;
use vectors::{F32VectorCoding, f16};

use crate::ui::progress_bar;

use super::centers::CentersArgs;

#[derive(Args)]
pub struct LossArgs {
    /// Vector coding to evaluate.
    #[arg(short, long)]
    format: F32VectorCoding,

    #[command(flatten)]
    centers: CentersArgs,

    #[command(flatten)]
    rotation: super::RotationArgs,
}

pub fn loss(
    args: LossArgs,
    vectors: &(impl VectorStore<Elem = f16> + Send + Sync),
) -> io::Result<()> {
    let rotator = args.rotation.rotator(vectors.elem_stride());
    let centers = args.centers.load(vectors.elem_stride(), rotator.as_ref())?;

    let coder = args.format.coder(vectors.elem_stride());
    let (abs_error, sq_error, magnitude, residual_magnitude) = (0..vectors.len())
        .into_par_iter()
        .progress_with(progress_bar(vectors.len(), "loss"))
        .map(|i| {
            let mut v =
                vectors::prepare_vector_from_f16(&vectors[i], rotator.as_ref(), false, None);
            let orig_magnitude = if let Some(cs) = centers.as_ref() {
                let mag = v.iter().map(|d| d * d).sum::<f32>().sqrt();
                let center_idx = cs.select_center(&v);
                vectors::prepare_vector_in_place(&mut v, None, false, Some(&cs[center_idx]));
                Some(mag)
            } else {
                None
            };
            let encoded = coder.encode(&v);
            let q = coder.decode(&encoded);
            let (abs_error, sq_error, sq_residual_magnitude) = v
                .iter()
                .zip(q.iter())
                .map(|(d, q)| {
                    let diff = *d - *q;
                    (diff.abs(), diff * diff, *d * *d)
                })
                .reduce(|a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
                .unwrap();
            let residual_magnitude = sq_residual_magnitude.sqrt();
            let orig_magnitude = orig_magnitude.unwrap_or(residual_magnitude);
            (
                abs_error as f64,
                sq_error.sqrt() as f64,
                orig_magnitude as f64,
                residual_magnitude as f64,
            )
        })
        .reduce(
            || (0.0f64, 0.0f64, 0.0f64, 0.0f64),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
        );
    let n = vectors.len() as f64;
    let mean_magnitude = magnitude / n;
    println!("Vectors: {}", vectors.len());
    println!(
        "Sum of absolute error: {:.6} error l2 norm: {:.6}",
        abs_error, sq_error
    );
    println!(
        "Per vector absolute error: {:.6} error l2 norm: {:.6}",
        abs_error / n,
        sq_error / n
    );
    if centers.is_some() {
        println!(
            "Mean vector magnitude: {:.6} residual magnitude: {:.6}",
            mean_magnitude,
            residual_magnitude / n
        );
    } else {
        println!("Mean vector magnitude: {:.6}", mean_magnitude);
    }
    println!(
        "Error ratio (abs/magnitude): {:.6} error ratio (l2/magnitude): {:.6}",
        abs_error / n / mean_magnitude,
        sq_error / n / mean_magnitude
    );
    Ok(())
}
