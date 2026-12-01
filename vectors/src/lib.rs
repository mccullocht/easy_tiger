//! Vector handling: formatting/quantization and distance computation.

use std::{borrow::Cow, fmt::Debug, io, str::FromStr};

mod codebooks;
pub mod float16;
pub mod float32;
pub mod int8;
mod kernels;
mod lvq;
mod packing;
mod quiver;
mod rabitq;
pub mod rotate;
mod rslm;
mod turbo_quant;

use half::slice::HalfFloatSliceExt;
use serde::{Deserialize, Serialize};

pub use half::f16;

use crate::rotate::Rotator;

/// Panic if any component of `vector` is `NaN` or infinite.
#[inline]
#[track_caller]
pub(crate) fn assert_finite_vector(vector: &[f32]) {
    if let Some(index) = vector.iter().position(|v| !v.is_finite()) {
        panic!(
            "non-finite vector component at index {index}: {}",
            vector[index]
        );
    }
}

/// Coerce a non-finite distance to a finite fallback.
///
/// Angular distances are bounded to `[0, 1]` so the fallback is `1.0` (the worst match); euclidean
/// distance is unbounded so the fallback is [`f64::MAX`]. Finite inputs pass through unchanged.
#[inline]
pub(crate) fn sanitize_distance(distance: f64, angular: bool) -> f64 {
    if distance.is_finite() {
        distance
    } else if angular {
        1.0
    } else {
        f64::MAX
    }
}

/// Prepare `vector` in place for further processing, typically either encoding or as input to an
/// asymmetric distance function.
///
/// There are three optional operations that may be performed in order:
/// 1. Rotate the vector. Requires that the dimensionality of the rotator and vector are the same.
/// 2. L2 normalize the vector. This is recommended for angular distance.
/// 3. Compute the residual of `vector` against `center`. Requires that the dimensionality of
///    `vector` and `center` are the same.
///
/// This method mutates the vector in place.
///
/// *Panics* if the input contains a `NaN` or infinite component, or if preparation overflows a
/// component to non-finite.
pub fn prepare_vector_in_place(
    vector: &mut [f32],
    rotator: Option<&Rotator>,
    l2_normalize: bool,
    center: Option<&[f32]>,
) {
    assert_finite_vector(vector);

    if let Some(rotator) = rotator {
        rotator.rotate(vector);
    }

    if l2_normalize {
        float32::l2_normalize_in_place(vector);
    }

    if let Some(center) = center {
        for (d, c) in vector.iter_mut().zip(center.iter()) {
            *d -= *c;
        }
    }

    // The input was already validated finite; a non-finite component here means an intermediate
    // overflowed (e.g. `inf + -inf` in the rotation butterfly, or a huge-magnitude residual).
    assert!(
        vector.iter().all(|v| v.is_finite()),
        "vector magnitude is not finite after preparation"
    );
}

/// Prepare `vector` in place for further processing, typically either encoding or as input to an
/// asymmetric distance function.
///
/// There are three optional operations that may be performed in order:
/// 1. Rotate the vector. Requires that the dimensionality of the rotator and vector are the same.
/// 2. L2 normalize the vector. This is recommended for angular distance.
/// 3. Compute the residual of `vector` against `center`. Requires that the dimensionality of
///    `vector` and `center` are the same.
///
/// This method returns a copy of the vector after mutation.
///
/// *Panics* under the same conditions as [`prepare_vector_in_place`].
pub fn prepare_vector(
    vector: impl AsRef<[f32]>,
    rotator: Option<&Rotator>,
    l2_normalize: bool,
    center: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vector.as_ref().to_vec();
    prepare_vector_in_place(&mut out, rotator, l2_normalize, center);
    out
}

/// Prepare `vector` in place for further processing, typically either encoding or as input to an
/// asymmetric distance function.
///
/// This method begins by widening the vector to single precision float, then there are three
/// optional operations that may be performed in order:
/// 1. Rotate the vector. Requires that the dimensionality of the rotator and vector are the same.
/// 2. L2 normalize the vector. This is recommended for angular distance.
/// 3. Compute the residual of `vector` against `center`. Requires that the dimensionality of
///    `vector` and `center` are the same.
pub fn prepare_vector_from_f16(
    vector: impl AsRef<[f16]>,
    rotator: Option<&Rotator>,
    l2_normalize: bool,
    center: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vector.as_ref().to_f32_vec();
    prepare_vector_in_place(&mut out, rotator, l2_normalize, center);
    out
}

/// Prepare `vector` in place for further processing, typically either encoding or as input to an
/// asymmetric distance function.
///
/// This method begins by casting each vector element `as f32` into a value in `-128.0..127.0`, then
/// there are three optional operations that may be performed in order:
/// 1. Rotate the vector. Requires that the dimensionality of the rotator and vector are the same.
/// 2. L2 normalize the vector. This is recommended for angular distance.
/// 3. Compute the residual of `vector` against `center`. Requires that the dimensionality of
///    `vector` and `center` are the same.
pub fn prepare_vector_from_i8(
    vector: impl AsRef<[i8]>,
    rotator: Option<&Rotator>,
    l2_normalize: bool,
    center: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; vector.as_ref().len()];
    int8::VectorCoder::default().convert_slice_to_f32(vector.as_ref(), &mut out);
    prepare_vector_in_place(&mut out, rotator, l2_normalize, center);
    out
}

/// Functions used for to compute the distance between two vectors.
///
/// There is no dedicated cosine function: cosine distance is [`Self::Dot`] over l2-normalized
/// vectors, and normalization is the caller's responsibility (see [`prepare_vector`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VectorSimilarity {
    /// Euclidean (l2) distance, squared.
    ///
    /// True euclidean distance is the square root of this calculation, but computing the square
    /// root is expensive and would not alter the order of results.
    Euclidean,
    /// Dot product distance -- cosine similarity over unit normalized vectors.
    ///
    /// Produces a distance in [0,1] where lower values are better from a simple transform of a
    /// cosine similarity score in [-1,1]. This requires that input vectors to encoding and
    /// asymmetric distance are unit normalized, call [`prepare_vector()`] or similar with the
    /// `l2_normalize` flag set.
    Dot,
}

impl VectorSimilarity {
    /// Return an [`F32VectorDistance`] for this similarity function.
    pub fn distance_f32(&self) -> Box<dyn F32VectorDistance> {
        match self {
            Self::Euclidean => Box::new(float32::EuclideanDistance::default()),
            Self::Dot => Box::new(float32::DotProductDistance::default()),
        }
    }

    /// Return an [`F16VectorDistance`] for this similarity function.
    pub fn distance_f16(&self) -> Box<dyn F16VectorDistance> {
        match self {
            Self::Euclidean => Box::new(float16::EuclideanDistance::default()),
            Self::Dot => Box::new(float16::DotProductDistance::default()),
        }
    }

    /// Return true if this is an angular (dot-product) distance measure.
    pub fn angular(&self) -> bool {
        *self == Self::Dot
    }

    /// Return an iterator over all similarity functions.
    pub fn all() -> impl ExactSizeIterator<Item = VectorSimilarity> {
        [VectorSimilarity::Euclidean, VectorSimilarity::Dot].into_iter()
    }
}

impl FromStr for VectorSimilarity {
    type Err = io::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "euclidean" | "l2" => Ok(VectorSimilarity::Euclidean),
            "dot" => Ok(VectorSimilarity::Dot),
            x => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unknown similarity function {x}"),
            )),
        }
    }
}

impl std::fmt::Display for VectorSimilarity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Euclidean => write!(f, "l2"),
            Self::Dot => write!(f, "dot"),
        }
    }
}

/// Supported coding schemes for input f32 vectors.
///
/// Raw vectors are stored little endian but the remaining formats are all lossy in some way with
/// varying degrees of compression and fidelity in distance computation.
#[derive(Debug, Copy, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum F32VectorCoding {
    /// Little-endian f32 values.
    #[default]
    F32,
    /// Little-endian IEEE f16 encoding.
    F16,
    /// Turbo LVQ; 1 bit primary vector.
    ///
    /// This encoding is optimized for cases where dimensionality is a multiple of 128.
    TLVQ1,
    /// Turbo LVQ; 2 bit primary vector.
    ///
    /// This encoding is optimized for cases where dimensionality is a multiple of 64.
    TLVQ2,
    /// Turbo LVQ; 4 bit primary vector.
    ///
    /// This encoding is optimized for cases where dimensionality is a multiple of 32.
    TLVQ4,
    /// Turbo LVQ; 8 bit primary vector.
    ///
    /// This encoding is optimized for cases where dimensionality is a multiple of 16.
    TLVQ8,
    /// RaBitQ; 1 bit binary quantization with distance estimation.
    RaBitQ,
    /// QuIVer; 2 bit binary quantization with sign + magnitude.
    QuIVer,
    /// TurboQuantMSE with 1 bit per dimension.
    ///
    /// Inputs should be randomly rotated before encoding (see [`prepare_vector`]).
    TurboQuantM1,
    /// TurboQuantMSE with 2 bits per dimension.
    ///
    /// Inputs should be randomly rotated before encoding (see [`prepare_vector`]).
    TurboQuantM2,
    /// TurboQuantMSE with 4 bits per dimension.
    ///
    /// Inputs should be randomly rotated before encoding (see [`prepare_vector`]).
    TurboQuantM4,
    /// TurboQuantMSE with 8 bits per dimension.
    ///
    /// Inputs should be randomly rotated before encoding (see [`prepare_vector`]).
    TurboQuantM8,
    /// Raw `i8` vectors with a squared l2 norm header.
    ///
    /// This format exists to ingest vectors that are already `i8` quantized. Vectors must be
    /// encoded with [`int8::VectorCoder::encode`]; encoding `f32` vectors with [`Self::coder`] is
    /// not supported and will panic, as will [`Self::query_distance_asymmetric`]. Use
    /// [`Self::query_distance_symmetric`] with an encoded `i8` query instead.
    ///
    /// [`VectorSimilarity::Dot`] computes cosine distance, so vectors do not need to be normalized.
    I8,
    /// RSLM with 1 bit per dimension, with extensions.
    ///
    /// Inputs should be randomly rotated before encoding (see [`prepare_vector`]).
    RSLM1A,
    /// RSLM with 2 bits per dimension, with extensions.
    ///
    /// Inputs should be randomly rotated before encoding (see [`prepare_vector`]).
    RSLM2A,
    /// RSLM with 4 bits per dimension, with extensions.
    ///
    /// Inputs should be randomly rotated before encoding (see [`prepare_vector`]).
    RSLM4A,
}

impl F32VectorCoding {
    /// Create a new coder for this format.
    ///
    /// Encoding is similarity-agnostic and does not center: callers are responsible for any
    /// normalization and centering, typically via [`prepare_vector`]. Centering (computing the
    /// residual of each vector against a shared center, e.g. the dataset mean) reduces the dynamic
    /// range of the vectors and can reduce quantization loss substantially, particularly for lower
    /// bit rate formats.
    pub fn coder(&self) -> Box<dyn F32VectorCoder> {
        match self {
            Self::F32 => Box::new(float32::VectorCoder::new()),
            Self::F16 => Box::new(float16::VectorCoder::new()),
            Self::TLVQ1 => Box::new(lvq::TurboPrimaryCoder::<1>::new()),
            Self::TLVQ2 => Box::new(lvq::TurboPrimaryCoder::<2>::new()),
            Self::TLVQ4 => Box::new(lvq::TurboPrimaryCoder::<4>::new()),
            Self::TLVQ8 => Box::new(lvq::TurboPrimaryCoder::<8>::new()),
            Self::RaBitQ => Box::new(rabitq::Coder::new()),
            Self::QuIVer => quiver::new_coder(),
            Self::TurboQuantM1 => Box::new(turbo_quant::MSE1Coder::new(&codebooks::CODEBOOK1)),
            Self::TurboQuantM2 => {
                Box::new(turbo_quant::MSECoder::<2, _>::new(&codebooks::CODEBOOK2))
            }
            Self::TurboQuantM4 => {
                Box::new(turbo_quant::MSECoder::<4, _>::new(&codebooks::CODEBOOK4))
            }
            Self::TurboQuantM8 => {
                Box::new(turbo_quant::MSECoder::<8, _>::new(&codebooks::CODEBOOK8))
            }
            Self::I8 => Box::new(int8::VectorCoder::default()),
            Self::RSLM1A => Box::new(rslm::Coder1),
            Self::RSLM2A => Box::new(rslm::Coder2),
            Self::RSLM4A => Box::new(rslm::Coder4),
        }
    }

    /// Returns a [`VectorDistance`] between vectors encoded using this scheme.
    ///
    /// If the encoded vectors were centered before encoding, distance is unaffected: centering is a
    /// shared translation that cancels in every metric that reduces to a difference of vectors.
    ///
    /// Returns `None` if this coding does not support symmetric distance.
    pub fn distance_symmetric(
        &self,
        similarity: VectorSimilarity,
    ) -> Option<Box<dyn VectorDistance>> {
        use VectorSimilarity::{Dot, Euclidean};

        let dist: Box<dyn VectorDistance> = match (self, similarity) {
            (Self::F32, Dot) => Box::new(float32::DotProductDistance::default()),
            (Self::F32, Euclidean) => Box::new(float32::EuclideanDistance::default()),
            (Self::F16, Dot) => Box::new(float16::DotProductDistance::default()),
            (Self::F16, Euclidean) => Box::new(float16::EuclideanDistance::default()),
            (Self::TLVQ1, _) => Box::new(lvq::TurboPrimaryDistance::<1>::new(similarity)),
            (Self::TLVQ2, _) => Box::new(lvq::TurboPrimaryDistance::<2>::new(similarity)),
            (Self::TLVQ4, _) => Box::new(lvq::TurboPrimaryDistance::<4>::new(similarity)),
            (Self::TLVQ8, _) => Box::new(lvq::TurboPrimaryDistance::<8>::new(similarity)),
            (Self::RaBitQ, _) => Box::new(rabitq::Distance::new(similarity)),
            (Self::QuIVer, _) => quiver::new_symmetric_distance(),
            (Self::I8, _) => Box::new(int8::Distance::new(similarity)),
            (Self::TurboQuantM1, _)
            | (Self::TurboQuantM2, _)
            | (Self::TurboQuantM4, _)
            | (Self::TurboQuantM8, _)
            | (Self::RSLM1A, _)
            | (Self::RSLM2A, _)
            | (Self::RSLM4A, _) => return None,
        };
        Some(dist)
    }

    /// Create a new [`QueryVectorDistance`] that computes distance between a fixed float query and
    /// an arbitrary vector using this vector coding.
    ///
    /// The query must be prepared the same way the stored vectors were (normalization and, if the
    /// stored vectors were centered, the same centering) -- typically via [`prepare_vector`].
    ///
    /// *Panics* if `query` contains a non-finite component, or is empty for codecs that require a
    /// non-empty query. Also panics for [`F32VectorCoding::I8`], which does not support `f32`
    /// queries.
    pub fn query_distance_asymmetric<'a>(
        &self,
        similarity: VectorSimilarity,
        query: impl Into<Cow<'a, [f32]>>,
    ) -> Box<dyn QueryVectorDistance + 'a> {
        let query = query.into();
        assert_finite_vector(query.as_ref());
        match (*self, similarity) {
            (F32VectorCoding::F32, _) => float32::new_query_vector_distance(similarity, query),
            (F32VectorCoding::F16, VectorSimilarity::Dot) => {
                Box::new(float16::DotProductQueryDistance::new(query))
            }
            (F32VectorCoding::F16, VectorSimilarity::Euclidean) => {
                Box::new(float16::EuclideanQueryDistance::new(query))
            }
            (F32VectorCoding::TLVQ1, _) => {
                Box::new(lvq::TurboPrimaryQueryDistance1::new(similarity, query))
            }
            (F32VectorCoding::TLVQ2, _) => {
                Box::new(lvq::TurboPrimaryQueryDistance::<2>::new(similarity, query))
            }
            (F32VectorCoding::TLVQ4, _) => {
                Box::new(lvq::TurboPrimaryQueryDistance::<4>::new(similarity, query))
            }
            (F32VectorCoding::TLVQ8, _) => {
                Box::new(lvq::TurboPrimaryQueryDistance::<8>::new(similarity, query))
            }
            (Self::RaBitQ, _) => Box::new(rabitq::QueryDistance::new(similarity, query.as_ref())),
            (Self::QuIVer, _) => quiver::new_asymmetric_distance(query.as_ref()),
            (Self::TurboQuantM1, _) => Box::new(turbo_quant::MSE1QueryDistance::new(
                similarity,
                query,
                &codebooks::CODEBOOK1,
            )),
            (Self::TurboQuantM2, _) => Box::new(turbo_quant::MSEQueryDistance::<2, _>::new(
                similarity,
                query,
                &codebooks::CODEBOOK2,
            )),
            (Self::TurboQuantM4, _) => Box::new(turbo_quant::MSEQueryDistance::<4, _>::new(
                similarity,
                query,
                &codebooks::CODEBOOK4,
            )),
            (Self::TurboQuantM8, _) => Box::new(turbo_quant::MSEQueryDistance::<8, _>::new(
                similarity,
                query,
                &codebooks::CODEBOOK8,
            )),
            (Self::RSLM1A, _) => Box::new(rslm::QueryDistance1::new(similarity, query)),
            (Self::RSLM2A, _) => Box::new(rslm::QueryDistance2::new(similarity, query)),
            (Self::RSLM4A, _) => Box::new(rslm::QueryDistance4::new(similarity, query)),
            (Self::I8, _) => panic!(
                "asymmetric f32 queries are not supported for i8 vectors; \
                 encode the query as i8 and use query_distance_symmetric()"
            ),
        }
    }

    /// Create a new [`QueryVectorDistance`] that computes distance between a fixed query encoded
    /// in this format and other vectors that are also in this format.
    ///
    /// If `center` is present then it will be accounted for in the distance calculation assuming
    /// all input vectors _also_ use the same center value.
    ///
    /// Returns `None` if this coding does not support symmetric distance.
    pub fn query_distance_symmetric<'a>(
        &self,
        similarity: VectorSimilarity,
        query: impl Into<Cow<'a, [u8]>>,
    ) -> Option<Box<dyn QueryVectorDistance + 'a>> {
        use VectorSimilarity::{Dot, Euclidean};
        macro_rules! quantized_qvd {
            ($dist_fn:expr, $query:ident) => {
                Box::new(QuantizedQueryVectorDistance::new($dist_fn, $query))
            };
        }
        let dist: Box<dyn QueryVectorDistance + 'a> = match (similarity, *self) {
            (Dot, F32VectorCoding::F32) => {
                quantized_qvd!(float32::DotProductDistance::default(), query)
            }
            (Euclidean, F32VectorCoding::F32) => {
                quantized_qvd!(float32::EuclideanDistance::default(), query)
            }
            (Dot, F32VectorCoding::F16) => {
                quantized_qvd!(float16::DotProductDistance::default(), query)
            }
            (Euclidean, F32VectorCoding::F16) => {
                quantized_qvd!(float16::EuclideanDistance::default(), query)
            }
            (_, F32VectorCoding::TLVQ1) => {
                quantized_qvd!(lvq::TurboPrimaryDistance::<1>::new(similarity), query)
            }
            (_, F32VectorCoding::TLVQ2) => {
                quantized_qvd!(lvq::TurboPrimaryDistance::<2>::new(similarity), query)
            }
            (_, F32VectorCoding::TLVQ4) => {
                quantized_qvd!(lvq::TurboPrimaryDistance::<4>::new(similarity), query)
            }
            (_, F32VectorCoding::TLVQ8) => {
                quantized_qvd!(lvq::TurboPrimaryDistance::<8>::new(similarity), query)
            }
            (_, Self::RaBitQ) => quantized_qvd!(rabitq::Distance::new(similarity), query),
            (_, Self::QuIVer) => quiver::new_symmetric_query_distance(query.into()),
            (_, Self::I8) => Box::new(int8::QueryDistance::new(similarity, query.into())),
            (_, Self::TurboQuantM1)
            | (_, Self::TurboQuantM2)
            | (_, Self::TurboQuantM4)
            | (_, Self::TurboQuantM8)
            | (_, Self::RSLM1A)
            | (_, Self::RSLM2A)
            | (_, Self::RSLM4A) => return None,
        };
        Some(dist)
    }

    /// Return true if this coding supports asymmetric multi-center quantization via
    /// [`F32VectorCoder::encode_centered_to`] and passing `Some(CenterAdjustment)` to
    /// [`QueryVectorDistance`].
    pub fn supports_asymmetric_centering(&self) -> bool {
        matches!(
            self,
            Self::TLVQ1 | Self::TLVQ2 | Self::TLVQ4 | Self::TLVQ8
        )
    }
}

impl FromStr for F32VectorCoding {
    type Err = io::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let input_err = |s| io::Error::new(io::ErrorKind::InvalidInput, s);
        match s {
            "raw" | "raw-l2-norm" | "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "tlvq1" => Ok(Self::TLVQ1),
            "tlvq2" => Ok(Self::TLVQ2),
            "tlvq4" => Ok(Self::TLVQ4),
            "tlvq8" => Ok(Self::TLVQ8),
            "RaBitQ" => Ok(Self::RaBitQ),
            "QuIVer" => Ok(Self::QuIVer),
            "tqm1" => Ok(Self::TurboQuantM1),
            "tqm2" => Ok(Self::TurboQuantM2),
            "tqm4" => Ok(Self::TurboQuantM4),
            "tqm8" => Ok(Self::TurboQuantM8),
            "i8" => Ok(Self::I8),
            "rslm1a" => Ok(Self::RSLM1A),
            "rslm2a" => Ok(Self::RSLM2A),
            "rslm4a" => Ok(Self::RSLM4A),
            _ => Err(input_err(format!("unknown vector coding {s}"))),
        }
    }
}

impl std::fmt::Display for F32VectorCoding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::F32 => write!(f, "f32"),
            Self::F16 => write!(f, "f16"),
            Self::TLVQ1 => write!(f, "tlvq1"),
            Self::TLVQ2 => write!(f, "tlvq2"),
            Self::TLVQ4 => write!(f, "tlvq4"),
            Self::TLVQ8 => write!(f, "tlvq8"),
            Self::RaBitQ => write!(f, "RaBitQ"),
            Self::QuIVer => write!(f, "QuIVer"),
            Self::TurboQuantM1 => write!(f, "tqm1"),
            Self::TurboQuantM2 => write!(f, "tqm2"),
            Self::TurboQuantM4 => write!(f, "tqm4"),
            Self::TurboQuantM8 => write!(f, "tqm8"),
            Self::I8 => write!(f, "i8"),
            Self::RSLM1A => write!(f, "rslm1a"),
            Self::RSLM2A => write!(f, "rslm2a"),
            Self::RSLM4A => write!(f, "rslm4a"),
        }
    }
}

/// Encode an f32 vector into byte stream, possibly quantizing the vector in the process.
pub trait F32VectorCoder: Send + Sync {
    /// Encode the input vector and return the encoded byte buffer.
    ///
    /// *Panics* if `vector` contains a `NaN` or infinite component, or if its magnitude cannot be
    /// represented.
    fn encode(&self, vector: &[f32]) -> Vec<u8> {
        let mut out = vec![0; self.byte_len(vector.len())];
        self.encode_to(vector, &mut out);
        out
    }

    /// Encode `vector` and write to `out`.
    ///
    /// *Panics* if `out.len() < self.byte_len(vector.len())`. Also panics for a
    /// non-finite input; see [`Self::encode`].
    fn encode_to(&self, vector: &[f32], out: &mut [u8]);

    /// Encode `residual = d - c` with centering metadata against `center` and return the encoded
    /// byte buffer.
    ///
    /// See [`Self::encode_centered_to`] for requirements and panic conditions.
    fn encode_centered(&self, residual: &[f32], center: &[f32]) -> Vec<u8> {
        let mut out = vec![0; self.byte_len(residual.len())];
        self.encode_centered_to(residual, center, &mut out);
        out
    }

    /// Encode `residual = d - c` and write to `out`, recording the per-document centering term
    /// against `center` so an uncentered query can score this vector by passing
    /// `Some(CenterAdjustment)` to [`QueryVectorDistance`].
    ///
    /// The encoded byte length is identical to [`Self::encode_to`]. Callers are expected to have
    /// already computed `residual = d - c` in the same prepared space as `center`.
    ///
    /// *Panics* if this codec does not support asymmetric centering (see
    /// [`F32VectorCoding::supports_asymmetric_centering`]), if `residual.len() != center.len()`,
    /// if `out.len() < self.byte_len(residual.len())`, or if inputs contain non-finite values.
    fn encode_centered_to(&self, _residual: &[f32], _center: &[f32], _out: &mut [u8]) {
        unimplemented!("asymmetric centering is not supported for this vector coding")
    }

    /// Return the number of bytes required to encode a vector of length `dimensions`.
    fn byte_len(&self, dimensions: usize) -> usize;

    /// Decode `encoded` to a float vector.
    fn decode(&self, encoded: &[u8]) -> Vec<f32> {
        let mut out = vec![0.0; self.dimensions(encoded.len())];
        self.decode_to(encoded, &mut out);
        out
    }

    /// Decode `encoded` to `out`.
    ///
    /// *Panics* if `out.len() < self.dimensions(encoded.len())`.
    fn decode_to(&self, encoded: &[u8], out: &mut [f32]);

    /// Return the number of dimensions that a vector of `byte_len` bytes will decode to.
    ///
    /// Some codecs may generate more dimensions than were originally specified due to sub-byte
    /// packing of dimensions.
    fn dimensions(&self, byte_len: usize) -> usize;
}

/// Distance function for coded vectors.
///
/// This trait is object-safe; it may be instantiated at runtime based on
/// data that appears in a file or other backing store.
pub trait VectorDistance: Send + Sync {
    /// Score the `query` vector against the `doc` vector. Returns a score
    /// where larger values are better matches.
    ///
    /// This function is not required to be commutative and may panic if
    /// one of the inputs is misshapen.
    fn distance(&self, query: &[u8], doc: &[u8]) -> f64;

    /// Compute the distance between the `query` vector and each of the `docs` vectors, writing
    /// the results to `out`.
    ///
    /// This function is not required to be commutative and may panic if one of the inputs is
    /// misshapen. It may also panic if `docs` and `out` are not the same length.
    fn bulk_distance(&self, query: &[u8], docs: &[&[u8]], out: &mut [f64]) {
        for (doc, out) in docs.iter().zip(out.iter_mut()) {
            *out = self.distance(query, doc);
        }
    }
}

/// Distance function for `f32` vectors.
pub trait F32VectorDistance: VectorDistance {
    /// Compute the distance between `a` and `b`; smaller values are better.
    ///
    /// Input vectors must be the same length or this function may panic.
    fn distance_f32(&self, a: &[f32], b: &[f32]) -> f64;
}

/// Distance function for `f16` vectors.
pub trait F16VectorDistance: VectorDistance {
    /// Compute the distance between `a` and `b`; smaller values are better.
    ///
    /// Input vectors must be the same length or this function may panic.
    fn distance_f16(&self, a: &[f16], b: &[f16]) -> f64;
}

/// Estimated distance between two vectors including an error bound.
///
/// The error bound is expected to be a statistical bound as opposed to an arithmetic bound.
/// If the input vector components have a Gaussian distribution then the error bounds should
/// correspond to a Z score of 1.0; callers may adjust the bound depending on their tolerance.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EstimatedDistance {
    /// Estimated distance.
    pub distance: f64,
    /// Error; actual distance is expected to be `distance +/- error`.
    pub error: f64,
}

/// Precomputed query-to-center scalars for scoring documents residual-encoded against a center `c`
/// (`r = d - c`) using an uncentered query `q`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CenterAdjustment {
    /// Squared L2 distance `||q - c||^2`.
    pub l2_dist_sq: f64,
    /// L2 distance `||q - c||` (cached to avoid `sqrt` per doc in `estimated_distance`).
    pub l2_dist: f64,
}

impl CenterAdjustment {
    /// Compute from prepared `query` and `center` in the same space (rotated, and
    /// l2-normalized for [`VectorSimilarity::Dot`]). Works for both `Euclidean` and `Dot`,
    /// including non-unit centroids.
    pub fn new(query: &[f32], center: &[f32]) -> Self {
        let l2_dist_sq = float32::EuclideanDistance::get().distance_f32(query, center);
        Self::from_l2_dist_sq(l2_dist_sq)
    }

    /// Construct directly when `||q - c||^2` is already known (e.g., from an exact head search;
    /// for unit-normalized `Dot` centroids, pass `4.0 * head_distance`).
    pub fn from_l2_dist_sq(l2_dist_sq: f64) -> Self {
        let l2_dist_sq = l2_dist_sq.max(0.0);
        Self {
            l2_dist_sq,
            l2_dist: l2_dist_sq.sqrt(),
        }
    }
}

/// Compute the distance between a fixed vector provided at creation time and other vectors.
/// This is often useful in query flows where everything references a specific point.
pub trait QueryVectorDistance: Send + Sync {
    /// Compute the distance between the bound query vector and `vector`.
    ///
    /// When `center` is `Some`, `vector` must have been encoded with
    /// [`F32VectorCoder::encode_centered_to`] against the same center `c` used to compute
    /// `center`, and the bound query must be uncentered.
    ///
    /// May panic if `vector` has an unexpected shape, or if `center` is `Some` on a distance
    /// implementation that does not support asymmetric centering.
    fn distance(&self, vector: &[u8], center: Option<CenterAdjustment>) -> f64;

    /// Compute the distance between the bound query vector and `vectors`, writing the results to
    /// `out`. When `center` is `Some`, all `vectors` must share that center.
    ///
    /// May panic if `vectors` and `out` are not the same length, if any of the vectors have an
    /// unexpected shape, or if `center` is `Some` on an unsupported distance implementation.
    fn bulk_distance(
        &self,
        vectors: &[&[u8]],
        center: Option<CenterAdjustment>,
        out: &mut [f64],
    ) {
        for (vector, out) in vectors.iter().zip(out.iter_mut()) {
            *out = self.distance(vector, center);
        }
    }

    /// Estimated distance between the bound query vector and `vector`.
    ///
    /// Note that not all distance functions will support this so callers should be prepared for the
    /// degenerate case where the error bound is 0.0.
    fn estimated_distance(
        &self,
        vector: &[u8],
        center: Option<CenterAdjustment>,
    ) -> EstimatedDistance {
        EstimatedDistance {
            distance: self.distance(vector, center),
            error: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct QuantizedQueryVectorDistance<'a, D> {
    distance_fn: D,
    query: Cow<'a, [u8]>,
}

impl<'a, D: VectorDistance> QuantizedQueryVectorDistance<'a, D> {
    fn new(distance_fn: D, query: impl Into<Cow<'a, [u8]>>) -> Self {
        Self {
            distance_fn,
            query: query.into(),
        }
    }
}

impl<'a, D: VectorDistance> QueryVectorDistance for QuantizedQueryVectorDistance<'a, D> {
    fn distance(&self, vector: &[u8], center: Option<CenterAdjustment>) -> f64 {
        assert!(
            center.is_none(),
            "asymmetric centering is not supported for symmetric query distances"
        );
        self.distance_fn.distance(self.query.as_ref(), vector)
    }
}

#[cfg(test)]
mod test {
    use crate::{F32VectorCoder, F32VectorCoding, VectorSimilarity, float32::l2_normalize};

    struct TestVector {
        rvec: Vec<f32>,
        qvec: Vec<u8>,
    }

    impl TestVector {
        pub fn new(
            vec: &[f32],
            similarity: VectorSimilarity,
            coder: &(impl F32VectorCoder + ?Sized),
        ) -> Self {
            // Coders and distance functions assume angular-similarity vectors are already l2
            // normalized by the caller (see `prepare_vector`).
            let vec = if similarity.angular() {
                l2_normalize(vec).0
            } else {
                vec.into()
            };
            let f32_coder = F32VectorCoding::F32.coder();
            let rvec = f32_coder
                .encode(&vec)
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>();
            let qvec = coder.encode(&vec);
            Self { rvec, qvec }
        }
    }

    macro_rules! assert_float_near {
        ($expected:expr, $actual:expr, $epsilon:expr, $index:expr) => {{
            let range = ($expected * (1.0 - $epsilon))..=($expected * (1.0 + $epsilon));
            assert!(
                range.contains(&$actual),
                "expected {} (range={:?}) actual {} index={}",
                $expected,
                range,
                $actual,
                $index
            );
        }};
    }

    fn distance_compare(
        similarity: VectorSimilarity,
        format: F32VectorCoding,
        index: usize,
        a: &[f32],
        b: &[f32],
        threshold: f64,
    ) {
        let coder = format.coder();
        let a = TestVector::new(a, similarity, coder.as_ref());
        let b = TestVector::new(b, similarity, coder.as_ref());

        let f32_dist_fn = similarity.distance_f32();
        let rf32_dist = f32_dist_fn.distance_f32(&a.rvec, &b.rvec);
        let ru8_dist =
            f32_dist_fn.distance(bytemuck::cast_slice(&a.rvec), bytemuck::cast_slice(&b.rvec));
        assert_float_near!(rf32_dist, ru8_dist, 0.0001, index);

        let dist_fn = format
            .distance_symmetric(similarity)
            .expect("supports symmetric distance");
        let qdist = dist_fn.distance(&a.qvec, &b.qvec);
        assert_float_near!(rf32_dist, qdist, threshold, index);
    }

    fn query_distance_compare(
        similarity: VectorSimilarity,
        format: F32VectorCoding,
        index: usize,
        a: &[f32],
        b: &[f32],
        threshold: f64,
    ) {
        let coder = format.coder();
        let a = TestVector::new(a, similarity, coder.as_ref());
        let b = TestVector::new(b, similarity, coder.as_ref());

        let f32_dist_fn = similarity.distance_f32();
        let f32_dist = f32_dist_fn.distance_f32(&a.rvec, &b.rvec);

        let query_dist_fn = format.query_distance_asymmetric(similarity, &a.rvec);
        let query_dist = query_dist_fn.distance(&b.qvec, None);

        assert_float_near!(f32_dist, query_dist, threshold, index);
    }

    use F32VectorCoding::{F16, TLVQ1, TLVQ2, TLVQ4, TLVQ8};
    use VectorSimilarity::{Dot, Euclidean};
    use rand::{RngExt, SeedableRng, TryRng, rngs::SysRng};

    macro_rules! distance_test {
        ($name:ident, $sim:path, $coder:path, $epsilon:literal) => {
            #[test]
            fn $name() {
                let seed = SysRng::default().try_next_u64().unwrap();
                println!("SEED {seed:#016x}");
                let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);
                for i in 0..1024 {
                    let dim = rng.random_range(128..=256);
                    let a = (0..dim)
                        .map(|_| rng.random_range(-1.0f32..=1.0))
                        .collect::<Vec<_>>();
                    let b = (0..dim)
                        .map(|_| rng.random_range(-1.0f32..=1.0))
                        .collect::<Vec<_>>();

                    distance_compare($sim, $coder, i, &a, &b, $epsilon);
                    query_distance_compare($sim, $coder, i, &a, &b, $epsilon);
                }
            }
        };
    }

    distance_test!(f16_dot_dist, Dot, F16, 0.001);
    distance_test!(f16_l2_dist, Euclidean, F16, 0.001);

    distance_test!(tlvq1_dot_dist, Dot, TLVQ1, 0.4);
    distance_test!(tlvq1_l2_dist, Euclidean, TLVQ1, 0.4);
    distance_test!(tlvq2_dot_dist, Dot, TLVQ2, 0.2);
    distance_test!(tlvq2_l2_dist, Euclidean, TLVQ2, 0.2);
    distance_test!(tlvq4_dot_dist, Dot, TLVQ4, 0.1);
    distance_test!(tlvq4_l2_dist, Euclidean, TLVQ4, 0.1);
    distance_test!(tlvq8_dot_dist, Dot, TLVQ8, 0.01);
    distance_test!(tlvq8_l2_dist, Euclidean, TLVQ8, 0.01);
}

/// Degenerate-but-finite inputs (zero vector, constant vector, ...) must be corrected, never
/// rejected: they have to round-trip to a finite decode and produce finite, in-range distances
/// through every coder and every distance entry point.
#[cfg(test)]
mod degenerate_test {
    use crate::{F32VectorCoding, VectorSimilarity, float32::l2_normalize};
    use rand::{RngExt, SeedableRng, TryRng, rngs::SysRng};

    const CODINGS: [F32VectorCoding; 7] = [
        F32VectorCoding::F16,
        F32VectorCoding::TLVQ1,
        F32VectorCoding::TLVQ2,
        F32VectorCoding::TLVQ4,
        F32VectorCoding::TLVQ8,
        F32VectorCoding::RaBitQ,
        F32VectorCoding::QuIVer,
    ];

    fn random_unit(rng: &mut rand_xoshiro::Xoshiro256PlusPlus, dim: usize) -> Vec<f32> {
        let v = (0..dim)
            .map(|_| rng.random_range(-1.0f32..=1.0))
            .collect::<Vec<_>>();
        l2_normalize(v).0.into_owned()
    }

    /// A labelled set of degenerate inputs of length `dim`. These are deliberately left
    /// un-normalized -- that is the condition under test.
    fn degenerates(dim: usize) -> Vec<(&'static str, Vec<f32>)> {
        let mut one_hot = vec![0.0f32; dim];
        one_hot[0] = 1.0;
        vec![
            ("zero", vec![0.0; dim]),
            ("const_pos", vec![0.37; dim]),
            ("const_neg", vec![-0.37; dim]),
            ("tiny", vec![1e-30; dim]),
            ("one_hot", one_hot),
            (
                "alternating",
                (0..dim)
                    .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
                    .collect(),
            ),
        ]
    }

    fn check_finite(label: &str, distance: f64, angular: bool) {
        assert!(
            distance.is_finite(),
            "{label}: distance is not finite ({distance})"
        );
        if angular {
            assert!(
                (-1e-6..=1.0 + 1e-6).contains(&distance),
                "{label}: angular distance out of [0,1]: {distance}"
            );
        }
    }

    /// Run `a` and `b` through every distance entry point for `coding`/`sim` and assert the result
    /// is finite. `angular` results are additionally checked to be in range -- but only when both
    /// inputs are unit vectors, since the transform assumes that.
    fn assert_all_finite(
        coding: F32VectorCoding,
        sim: VectorSimilarity,
        label: &str,
        a: &[f32],
        b: &[f32],
        check_range: bool,
    ) {
        let coder = coding.coder();
        let angular = sim.angular() && check_range;
        let ea = coder.encode(a);
        let eb = coder.encode(b);

        let sym = coding
            .distance_symmetric(sim)
            .expect("supports symmetric distance");
        check_finite(
            &format!("{label} sym(a,b)"),
            sym.distance(&ea, &eb),
            angular,
        );
        check_finite(
            &format!("{label} sym(b,a)"),
            sym.distance(&eb, &ea),
            angular,
        );

        let asym = coding.query_distance_asymmetric(sim, a.to_vec());
        check_finite(
            &format!("{label} asym(a->b)"),
            asym.distance(&eb, None),
            angular,
        );
        let est = asym.estimated_distance(&eb, None);
        check_finite(&format!("{label} asym-est(a->b)"), est.distance, angular);
        assert!(
            est.error.is_finite() && est.error >= 0.0,
            "{label}: estimated_distance error bound is bad: {}",
            est.error
        );

        let qsym = coding
            .query_distance_symmetric(sim, ea.clone())
            .expect("supports symmetric distance");
        check_finite(
            &format!("{label} qsym(a->b)"),
            qsym.distance(&eb, None),
            angular,
        );
    }

    #[test]
    fn degenerate_pairs_are_finite() {
        let seed = SysRng.try_next_u64().unwrap();
        println!("SEED {seed:#016x}");
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);

        for dim in [8usize, 65, 128, 256] {
            let normal = random_unit(&mut rng, dim);
            let degens = degenerates(dim);
            for coding in CODINGS {
                for sim in VectorSimilarity::all() {
                    for (na, a) in &degens {
                        // degenerate vs normal, both orders
                        let label = format!("{coding} {sim} dim={dim} {na}<->normal");
                        assert_all_finite(coding, sim, &label, a, &normal, false);
                        assert_all_finite(coding, sim, &label, &normal, a, false);
                        // degenerate vs every degenerate (incl. itself)
                        for (nb, b) in &degens {
                            let label = format!("{coding} {sim} dim={dim} {na}<->{nb}");
                            assert_all_finite(coding, sim, &label, a, b, false);
                        }
                    }
                }
            }
        }
    }

    /// The user's seed case: a zero vector compared against normal unit vectors under Dot
    /// similarity must yield a finite, in-range distance from every coder.
    #[test]
    fn zero_vector_dot_is_finite() {
        let seed = SysRng.try_next_u64().unwrap();
        println!("SEED {seed:#016x}");
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);

        for dim in [8usize, 65, 128, 256] {
            let zero = vec![0.0f32; dim];
            for coding in CODINGS {
                for _ in 0..32 {
                    let normal = random_unit(&mut rng, dim);
                    let label = format!("{coding} dim={dim} zero<->unit");
                    assert_all_finite(coding, VectorSimilarity::Dot, &label, &zero, &normal, true);
                    assert_all_finite(coding, VectorSimilarity::Dot, &label, &normal, &zero, true);
                }
            }
        }
    }
}

/// Non-finite input components (NaN / +-inf) are a contract violation: the crate panics at its
/// preparation/encode boundary rather than persisting silently corrupt codes.
#[cfg(test)]
mod nonfinite_input_test {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use crate::{F32VectorCoding, VectorSimilarity, f16, prepare_vector, prepare_vector_from_f16};

    fn assert_panics<R>(label: &str, f: impl FnOnce() -> R) {
        assert!(
            catch_unwind(AssertUnwindSafe(f)).is_err(),
            "{label} did not panic"
        );
    }

    #[test]
    #[should_panic(expected = "non-finite vector component at index 1")]
    fn prepare_vector_rejects_nan() {
        prepare_vector([1.0f32, f32::NAN, 2.0, 3.0], None, false, None);
    }

    #[test]
    #[should_panic(expected = "non-finite vector component at index 1")]
    fn prepare_vector_rejects_inf() {
        prepare_vector([1.0f32, f32::INFINITY, 2.0, 3.0], None, true, None);
    }

    #[test]
    #[should_panic(expected = "non-finite vector component at index 1")]
    fn prepare_vector_from_f16_rejects_nan() {
        prepare_vector_from_f16([f16::from_f32(1.0), f16::NAN], None, false, None);
    }

    #[test]
    fn every_coder_rejects_nan() {
        let bad = [0.1f32, 0.2, f32::NAN, 0.3, 0.4, 0.5, 0.6, 0.7];
        for coding in [
            F32VectorCoding::F32,
            F32VectorCoding::F16,
            F32VectorCoding::TLVQ1,
            F32VectorCoding::TLVQ2,
            F32VectorCoding::TLVQ4,
            F32VectorCoding::TLVQ8,
            F32VectorCoding::RaBitQ,
            F32VectorCoding::QuIVer,
            F32VectorCoding::RSLM1A,
            F32VectorCoding::RSLM2A,
            F32VectorCoding::RSLM4A,
        ] {
            assert_panics(&format!("{coding} encode"), || coding.coder().encode(&bad));
            assert_panics(&format!("{coding} query_distance_asymmetric"), || {
                coding.query_distance_asymmetric(VectorSimilarity::Dot, bad.to_vec())
            });
        }
    }

    /// Finite components that overflow f16 must be rejected by codecs that store f16 values rather
    /// than silently persisted as infinity.
    #[test]
    fn f16_overflow_is_rejected() {
        let mut big = vec![0.5f32; 128];
        big[3] = 70000.0;
        big[7] = -35000.0;
        for coding in [
            F32VectorCoding::F16,
            F32VectorCoding::TLVQ1,
            F32VectorCoding::TLVQ2,
            F32VectorCoding::TLVQ4,
            F32VectorCoding::TLVQ8,
        ] {
            assert_panics(&format!("{coding} encode"), || coding.coder().encode(&big));
        }

        // The largest finite f16 must still encode.
        let mut edge = vec![0.5f32; 128];
        edge[0] = f16::MAX.to_f32();
        edge[1] = -f16::MAX.to_f32();
        let decoded = F32VectorCoding::F16
            .coder()
            .decode(&F32VectorCoding::F16.coder().encode(&edge));
        assert_eq!(decoded, edge);
    }

    #[test]
    fn empty_query_is_rejected() {
        for coding in [F32VectorCoding::RaBitQ, F32VectorCoding::QuIVer] {
            assert_panics(&format!("{coding} empty query"), || {
                coding.query_distance_asymmetric(VectorSimilarity::Dot, Vec::new())
            });
        }
    }
}

#[cfg(test)]
mod prepare_test {
    use approx::assert_abs_diff_eq;

    use crate::{
        f16, float32::l2_norm, prepare_vector, prepare_vector_from_f16, prepare_vector_in_place,
        rotate::Rotator,
    };

    /// Components whose sum of squares overflows or underflows f32 must still normalize to unit
    /// length rather than being returned unnormalized.
    #[test]
    fn normalize_extreme_magnitudes() {
        for (label, value) in [("huge", 1e20f32), ("tiny", 1e-30), ("subnormal", 1e-39)] {
            let mut v = vec![value; 128];
            v[5] = -value;
            let p = prepare_vector(&v, None, true, None);
            assert_abs_diff_eq!(l2_norm(&p), 1.0, epsilon = 1e-5);
            assert_abs_diff_eq!(p[0], 128f32.sqrt().recip(), epsilon = 1e-6);
            assert!(p[5] < 0.0, "{label}: sign lost");

            let (n, norm) = crate::float32::l2_normalize(v.as_slice());
            assert_eq!(n.as_ref(), p.as_slice(), "{label}");
            assert_abs_diff_eq!(norm / (value * 128f32.sqrt()), 1.0, epsilon = 1e-5);
        }

        // Zero vectors are left as-is.
        assert_eq!(
            prepare_vector(vec![0.0f32; 8], None, true, None),
            vec![0.0; 8]
        );
    }

    fn manual(
        vector: &[f32],
        rotator: Option<&Rotator>,
        l2_normalize: bool,
        center: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut v = vector.to_vec();
        if let Some(r) = rotator {
            r.rotate(&mut v);
        }
        if l2_normalize {
            let norm = l2_norm(&v);
            for d in v.iter_mut() {
                *d /= norm;
            }
        }
        if let Some(center) = center {
            for (d, c) in v.iter_mut().zip(center) {
                *d -= *c;
            }
        }
        v
    }

    #[test]
    fn no_ops_is_identity() {
        let v = vec![1.0f32, -2.0, 3.0, 0.5];
        assert_eq!(prepare_vector(&v, None, false, None), v);
    }

    #[test]
    fn all_ops_match_manual_and_apply_in_order() {
        let rotator = Rotator::new(6, 0xabcd);
        let v = vec![0.3f32, -1.2, 4.0, 2.5, -0.75, 1.1];
        let center = vec![0.1f32, 0.2, -0.3, 0.4, -0.5, 0.6];

        for &rotate in &[false, true] {
            for &norm in &[false, true] {
                for center in [None, Some(center.as_slice())] {
                    let rotator = rotate.then_some(&rotator);
                    let want = manual(&v, rotator, norm, center);

                    let got = prepare_vector(&v, rotator, norm, center);
                    for (a, b) in got.iter().zip(&want) {
                        assert_abs_diff_eq!(a, b, epsilon = 1e-5);
                    }

                    let mut in_place = v.clone();
                    prepare_vector_in_place(&mut in_place, rotator, norm, center);
                    assert_eq!(in_place, got);

                    let f16_in: Vec<f16> = v.iter().map(|d| f16::from_f32(*d)).collect();
                    let from_f16 = prepare_vector_from_f16(&f16_in, rotator, norm, center);
                    let want_f16 = manual(
                        &f16_in.iter().map(|d| d.to_f32()).collect::<Vec<_>>(),
                        rotator,
                        norm,
                        center,
                    );
                    for (a, b) in from_f16.iter().zip(&want_f16) {
                        assert_abs_diff_eq!(a, b, epsilon = 1e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn normalize_produces_unit_norm() {
        let v = vec![3.0f32, 4.0, 0.0, 0.0];
        let prepared = prepare_vector(&v, None, true, None);
        assert_abs_diff_eq!(l2_norm(&prepared), 1.0, epsilon = 1e-6);
    }
}
