//! Per-pixel arithmetic and bitwise logic operations between two [`Image`]s.
//!
//! Both inputs must have the same width, height, and channel count. Output keeps the first
//! image's [`SampleType`](crate::image::SampleType) with standard rounding and saturation.

use std::error::Error;
use std::fmt;

use crate::dispatch_image;
use crate::image::{Image, ImageBuf, Sample};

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
}
