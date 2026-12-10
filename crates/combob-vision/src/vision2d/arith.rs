//! Per-sample arithmetic, bitwise logic, blending, and normalization over [`Image`]s.
//!
//! Binary operations require matching shapes and keep the first image's
//! [`SampleType`](crate::image::SampleType). Normalization can select an output sample type.

use std::error::Error;
use std::fmt;

use crate::dispatch_image;
use crate::image::{Image, ImageBuf, Sample, SampleType};

/// A per-sample binary operation between two images.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BinaryOp {
    Add,
    Sub,
    AbsDiff,
    Mul,
    BitAnd,
    BitOr,
    BitXor,
}

/// The norm used to scale an image with [`normalize`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NormType {
    /// Linearly maps the smallest and largest sample to `alpha` and `beta`.
    MinMax,
    /// Scales the sum of absolute samples to `alpha`.
    L1,
    /// Scales the Euclidean norm to `alpha`.
    L2,
    /// Scales the largest absolute sample to `alpha`.
    Inf,
}

/// Why an arithmetic or logic operation could not run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ArithError {
    ShapeMismatch {
        first: (u32, u32, u32),
        second: (u32, u32, u32),
    },
    InvalidParam(String),
}

impl fmt::Display for ArithError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { first, second } => write!(
                f,
                "image shapes do not match: {}×{}×{} vs {}×{}×{}",
                first.0, first.1, first.2, second.0, second.1, second.2
            ),
            Self::InvalidParam(message) => f.write_str(message),
        }
    }
}

impl Error for ArithError {}

/// Why an image could not be normalized.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NormalizeError {
    /// `alpha` or a range bound required by the selected norm is not finite.
    InvalidParameter(&'static str),
    /// A sample is NaN or infinite.
    NonFiniteSample,
}

impl fmt::Display for NormalizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(message) => f.write_str(message),
            Self::NonFiniteSample => f.write_str("cannot normalize non-finite samples"),
        }
    }
}

impl Error for NormalizeError {}

/// Scales all samples to the requested range or norm.
///
/// [`NormType::MinMax`] maps the smallest sample to `alpha` and the largest to `beta`.
/// Other modes scale the corresponding norm to `alpha`; `beta` is ignored for those modes.
/// A constant image remains unchanged for [`NormType::MinMax`] and becomes zero for the other
/// modes. The result is converted to `output_type` using the
/// [sample conversion rules](crate::image#sample-conversion).
///
/// # Errors
///
/// Fails with [`NormalizeError::InvalidParameter`] when a value used by `norm_type` is not
/// finite, or with [`NormalizeError::NonFiniteSample`] when the image contains NaN or infinity.
pub fn normalize(
    image: &Image,
    alpha: f64,
    beta: f64,
    norm_type: NormType,
    output_type: SampleType,
) -> Result<Image, NormalizeError> {
    if !alpha.is_finite() {
        return Err(NormalizeError::InvalidParameter("alpha must be finite"));
    }
    if norm_type == NormType::MinMax && !beta.is_finite() {
        return Err(NormalizeError::InvalidParameter("beta must be finite"));
    }

    let samples: Vec<f64> = dispatch_image!(image, buf => {
        buf.as_slice().iter().map(|value| value.to_f64()).collect()
    });
    if samples.iter().any(|value| !value.is_finite()) {
        return Err(NormalizeError::NonFiniteSample);
    }

    let mut normalized = samples;
    match norm_type {
        NormType::MinMax => {
            let min = normalized.iter().copied().fold(f64::INFINITY, f64::min);
            let max = normalized.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if min == max {
                normalized.fill(min);
            } else {
                let magnitude = min.abs().max(max.abs());
                for value in &mut normalized {
                    let ratio = (*value / magnitude - min / magnitude)
                        / (max / magnitude - min / magnitude);
                    *value = alpha * (1.0 - ratio) + beta * ratio;
                }
            }
        }
        NormType::L1 => {
            let max = normalized
                .iter()
                .fold(0.0_f64, |max, value| max.max(value.abs()));
            if max == 0.0 {
                normalized.fill(0.0);
            } else {
                let scaled_sum: f64 = normalized.iter().map(|value| (value / max).abs()).sum();
                let scale = alpha / scaled_sum;
                for value in &mut normalized {
                    *value = (*value / max) * scale;
                }
            }
        }
        NormType::L2 => {
            let max = normalized
                .iter()
                .fold(0.0_f64, |max, value| max.max(value.abs()));
            if max == 0.0 {
                normalized.fill(0.0);
            } else {
                let scaled_sum: f64 = normalized
                    .iter()
                    .map(|value| {
                        let value = value / max;
                        value * value
                    })
                    .sum();
                let scale = alpha / scaled_sum.sqrt();
                for value in &mut normalized {
                    *value = (*value / max) * scale;
                }
            }
        }
        NormType::Inf => {
            let max = normalized
                .iter()
                .fold(0.0_f64, |max, value| max.max(value.abs()));
            if max == 0.0 {
                normalized.fill(0.0);
            } else {
                for value in &mut normalized {
                    *value = (*value / max) * alpha;
                }
            }
        }
    }

    let convert = |samples: Vec<f64>| {
        macro_rules! output {
            ($type:ty) => {
                Image::new(
                    image.width(),
                    image.height(),
                    image.channels(),
                    samples.into_iter().map(<$type>::from_f64).collect(),
                )
                .expect("normalization preserves the image dimensions")
            };
        }
        match output_type {
            SampleType::U8 => output!(u8),
            SampleType::U16 => output!(u16),
            SampleType::U32 => output!(u32),
            SampleType::I8 => output!(i8),
            SampleType::I16 => output!(i16),
            SampleType::I32 => output!(i32),
            SampleType::F32 => output!(f32),
            SampleType::F64 => output!(f64),
        }
    };
    Ok(convert(normalized))
}

/// Applies a per-sample binary operation `op` to `a` and `b`.
///
/// For bitwise operations (`BitAnd`, `BitOr`, `BitXor`), samples are rounded to `i64`, combined
/// bitwise, and converted back to `a`'s sample type.
///
/// # Errors
///
/// Fails with [`ArithError::ShapeMismatch`] when dimensions or channel counts differ.
pub fn binary(a: &Image, b: &Image, op: BinaryOp) -> Result<Image, ArithError> {
    check_shape(a, b)?;
    let bits = |x: f64| x.round() as i64;
    Ok(match op {
        BinaryOp::Add => combine(a, b, |x, y| x + y),
        BinaryOp::Sub => combine(a, b, |x, y| x - y),
        BinaryOp::AbsDiff => combine(a, b, |x, y| (x - y).abs()),
        BinaryOp::Mul => combine(a, b, |x, y| x * y),
        BinaryOp::BitAnd => combine(a, b, |x, y| (bits(x) & bits(y)) as f64),
        BinaryOp::BitOr => combine(a, b, |x, y| (bits(x) | bits(y)) as f64),
        BinaryOp::BitXor => combine(a, b, |x, y| (bits(x) ^ bits(y)) as f64),
    })
}

/// Linearly blends two images: `alpha * a + (1.0 - alpha) * b`.
///
/// # Errors
///
/// Fails when shapes differ or `alpha` is not finite in `[0.0, 1.0]`.
pub fn blend(a: &Image, b: &Image, alpha: f64) -> Result<Image, ArithError> {
    check_shape(a, b)?;
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(ArithError::InvalidParam(
            "blend alpha must be between 0.0 and 1.0".into(),
        ));
    }
    let beta = 1.0 - alpha;
    Ok(combine(a, b, |x, y| alpha * x + beta * y))
}

/// Applies `op` to each pair of samples in f64 and stores the result in `a`'s sample type.
fn combine(a: &Image, b: &Image, op: impl Fn(f64, f64) -> f64) -> Image {
    dispatch_image!(a, a: T => match b.as_slice::<T>() {
        Some(b) => zip_samples(a, b, op),
        None => zip_samples(a, b.to_buf::<f64>().as_slice(), op),
    })
}

fn zip_samples<T: Sample, U: Sample>(
    a: &ImageBuf<T>,
    b: &[U],
    op: impl Fn(f64, f64) -> f64,
) -> Image {
    let samples = a
        .as_slice()
        .iter()
        .zip(b)
        .map(|(x, y)| T::from_f64(op(x.to_f64(), y.to_f64())))
        .collect();
    Image::new(a.width(), a.height(), a.channels(), samples)
        .expect("the output keeps the extents of a")
}

fn check_shape(a: &Image, b: &Image) -> Result<(), ArithError> {
    if a.width() != b.width() || a.height() != b.height() || a.channels() != b.channels() {
        return Err(ArithError::ShapeMismatch {
            first: (a.width(), a.height(), a.channels()),
            second: (b.width(), b.height(), b.channels()),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abs_diff_and_saturating_add_work_on_u8() {
        let a = Image::new(2, 1, 1, vec![200u8, 30]).unwrap();
        let b = Image::new(2, 1, 1, vec![100u8, 80]).unwrap();
        let added = binary(&a, &b, BinaryOp::Add).unwrap();
        assert_eq!(added.as_slice::<u8>().unwrap(), &[255, 110]);
        let diff = binary(&a, &b, BinaryOp::AbsDiff).unwrap();
        assert_eq!(diff.as_slice::<u8>().unwrap(), &[100, 50]);
    }

    #[test]
    fn blend_interpolates_images() {
        let a = Image::new(2, 1, 1, vec![0u8, 200]).unwrap();
        let b = Image::new(2, 1, 1, vec![100u8, 100]).unwrap();
        let mixed = blend(&a, &b, 0.25).unwrap();
        assert_eq!(mixed.as_slice::<u8>().unwrap(), &[75, 125]);
    }

    #[test]
    fn normalization_supports_norms_and_output_types() {
        let image = Image::new(2, 2, 1, vec![-3.0f64, 0.0, 3.0, 4.0]).unwrap();

        let min_max = normalize(&image, 0.0, 1.0, NormType::MinMax, SampleType::F32).unwrap();
        assert_eq!(
            min_max.as_slice::<f32>(),
            Some(&[0.0, 3.0 / 7.0, 6.0 / 7.0, 1.0][..])
        );

        let l1 = normalize(&image, 10.0, 0.0, NormType::L1, SampleType::F64).unwrap();
        assert_eq!(l1.as_slice::<f64>().unwrap().iter().sum::<f64>().abs(), 4.0);
        assert_eq!(
            l1.as_slice::<f64>()
                .unwrap()
                .iter()
                .map(|value| value.abs())
                .sum::<f64>(),
            10.0
        );

        let l2 = normalize(&image, 2.0, 0.0, NormType::L2, SampleType::F64).unwrap();
        assert!(
            (l2.as_slice::<f64>()
                .unwrap()
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                - 2.0)
                .abs()
                < 1e-12
        );

        let inf = normalize(&image, 8.0, 0.0, NormType::Inf, SampleType::F64).unwrap();
        assert_eq!(
            inf.as_slice::<f64>()
                .unwrap()
                .iter()
                .fold(0.0_f64, |max, value| max.max(value.abs())),
            8.0
        );
    }

    #[test]
    fn normalization_reverses_ranges_and_rejects_non_finite_input() {
        let image = Image::new(2, 1, 2, vec![0u16, 10, 20, 30]).unwrap();
        let output = normalize(&image, 255.0, 0.0, NormType::MinMax, SampleType::U8).unwrap();
        assert_eq!(output.as_slice::<u8>(), Some(&[255, 170, 85, 0][..]));

        let invalid = Image::new(1, 1, 1, vec![f32::NAN]).unwrap();
        assert_eq!(
            normalize(&invalid, 0.0, 1.0, NormType::MinMax, SampleType::F32),
            Err(NormalizeError::NonFiniteSample)
        );
    }
}
