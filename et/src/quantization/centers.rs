use std::{
    io,
    path::{Path, PathBuf},
};

use clap::Args;
use easy_tiger::input::{DerefVectorStore, VecVectorStore, VectorStore};
use half::slice::HalfFloatSliceExt;
use memmap2::Mmap;
use vectors::{F32VectorDistance, f16, float32, rotate::Rotator};

/// Arguments controlling optional center loading for quantization evaluation tools.
#[derive(Args)]
pub struct CentersArgs {
    /// Optional file of cluster centers: f16 vectors in BigANN format (an 8 byte `<len,dim>`
    /// header followed by little-endian f16 vector data), as produced by `cluster`.
    ///
    /// If omitted, the data set will be uncentered.
    ///
    /// If provided with 1 center, that vector is used as the center for all vectors.
    ///
    /// If provided with >1 centers, each doc vector uses its closest center.
    #[arg(long)]
    centers: Option<PathBuf>,
}

impl CentersArgs {
    /// Load and validate the configured centers file (if any), rotating centers with `rotator`.
    ///
    /// Centers are stored unrotated and rotated here alongside docs and queries. Rotation is
    /// orthogonal so this is equivalent to clustering rotated vectors directly.
    pub fn load(
        &self,
        expected_dims: usize,
        rotator: Option<&Rotator>,
    ) -> io::Result<Option<VecVectorStore<f32>>> {
        let mut centers = self
            .centers
            .as_deref()
            .map(|path| load_centers(path, expected_dims))
            .transpose()?;
        if let (Some(r), Some(cs)) = (rotator, centers.as_mut()) {
            for c in cs.iter_mut() {
                r.rotate(c);
            }
        }
        Ok(centers)
    }
}

/// Load a BigANN `f16` centers file and widen its vectors to `f32`.
///
/// Validates that the file contains at least one center and that its dimensionality matches
/// `expected_dims`.
pub fn load_centers(path: &Path, expected_dims: usize) -> io::Result<VecVectorStore<f32>> {
    let center_vectors: DerefVectorStore<f16, Mmap> = DerefVectorStore::from_file(path)?;
    if center_vectors.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "centers file must contain at least 1 center",
        ));
    }
    if center_vectors.elem_stride() != expected_dims {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "center and doc vectors must have the same dimensionality ({} vs {})",
                center_vectors.elem_stride(),
                expected_dims
            ),
        ));
    }
    let mut centers = VecVectorStore::with_capacity(expected_dims, center_vectors.len());
    let mut widened = vec![0.0f32; expected_dims];
    for c in center_vectors.iter() {
        c.convert_to_f32_slice(&mut widened);
        centers.push(&widened);
    }
    Ok(centers)
}

/// Return the index of the closest center to `doc` under `similarity`, or `0` if `centers` is
/// `None` or contains only a single center.
pub fn select_center_for_doc(doc: &[f32], centers: Option<&VecVectorStore<f32>>) -> usize {
    if let Some(centers) = centers {
        if centers.len() == 1 {
            0
        } else {
            let dist = float32::EuclideanDistance::get();
            centers
                .iter()
                .enumerate()
                .map(|(i, c)| (i, dist.distance_f32(doc, c)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
                .unwrap()
        }
    } else {
        0
    }
}

#[cfg(test)]
mod test {
    use std::{fs::File, io::Write};

    use super::*;

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("et_centers_{}_{name}", std::process::id()));
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn write_bigann_f16(path: &Path, dims: usize, rows: &[&[f32]]) {
        let mut f = File::create(path).unwrap();
        f.write_all(&(rows.len() as u32).to_le_bytes()).unwrap();
        f.write_all(&(dims as u32).to_le_bytes()).unwrap();
        let mut buf = vec![f16::ZERO; dims];
        for row in rows {
            buf.convert_from_f32_slice(row);
            for &x in &buf {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        f.flush().unwrap();
    }

    #[test]
    fn load_centers_reads_bigann_f16() {
        let tmp = TempFile::new("valid_centers.f16vecs");
        write_bigann_f16(&tmp.0, 4, &[&[1.0, -2.0, 0.5, 4.0], &[0.0, 3.0, -1.5, 2.0]]);

        let loaded = load_centers(&tmp.0, 4).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.elem_stride(), 4);
        assert_eq!(&loaded[0], &[1.0, -2.0, 0.5, 4.0]);
        assert_eq!(&loaded[1], &[0.0, 3.0, -1.5, 2.0]);
    }

    #[test]
    fn load_centers_rejects_empty_file() {
        let tmp = TempFile::new("empty_centers.f16vecs");
        write_bigann_f16(&tmp.0, 4, &[]);

        let err = load_centers(&tmp.0, 4).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn load_centers_rejects_mismatched_dims() {
        let tmp = TempFile::new("mismatched_dims.f16vecs");
        write_bigann_f16(&tmp.0, 4, &[&[1.0, 2.0, 3.0, 4.0]]);

        let err = load_centers(&tmp.0, 8).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn centers_args_load_applies_rotation() {
        let tmp = TempFile::new("rotated_centers.f16vecs");
        let original = [1.0f32, 2.0, -3.0, 4.0];
        write_bigann_f16(&tmp.0, 4, &[&original]);

        let rotator = Rotator::new(4, 99);
        let mut expected = original;
        rotator.rotate(&mut expected);

        let args = CentersArgs {
            centers: Some(tmp.0.clone()),
        };
        let loaded = args.load(4, Some(&rotator)).unwrap().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(&loaded[0], &expected);
    }

    #[test]
    fn select_center_for_doc_picks_nearest() {
        let mut centers = VecVectorStore::with_capacity(3, 3);
        centers.push(&[1.0, 0.0, 0.0]);
        centers.push(&[0.0, 1.0, 0.0]);
        centers.push(&[0.0, 0.0, 1.0]);

        assert_eq!(select_center_for_doc(&[0.1, 0.9, 0.1], Some(&centers),), 1);
        assert_eq!(select_center_for_doc(&[0.0, 0.1, 0.95], Some(&centers)), 2);
        assert_eq!(select_center_for_doc(&[0.5, 0.5, 0.5], None), 0);
    }
}
