//! Per-pixel arithmetic and bitwise logic operations between two [`Image`]s.
//!
//! Both inputs must have the same width, height, and channel count. Output keeps the first
//! image's [`SampleType`](crate::image::SampleType) with standard rounding and saturation.

use std::error::Error;
use std::fmt;

use crate::image::{Image, Samples};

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
    let va = a.samples().to_f64_vec();
    let vb = b.samples().to_f64_vec();
    let out: Vec<f64> = va
        .iter()
        .zip(&vb)
        .map(|(&x, &y)| match op {
            BinaryOp::Add => x + y,
            BinaryOp::Sub => x - y,
            BinaryOp::AbsDiff => (x - y).abs(),
            BinaryOp::Mul => x * y,
            BinaryOp::BitAnd => ((x.round() as i64) & (y.round() as i64)) as f64,
            BinaryOp::BitOr => ((x.round() as i64) | (y.round() as i64)) as f64,
            BinaryOp::BitXor => ((x.round() as i64) ^ (y.round() as i64)) as f64,
        })
        .collect();
    let samples = Samples::from_f64_vec(a.sample_type(), &out);
    Ok(Image::new(a.width(), a.height(), a.channels(), samples)
        .expect("dimensions match source image"))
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
    let va = a.samples().to_f64_vec();
    let vb = b.samples().to_f64_vec();
    let beta = 1.0 - alpha;
    let out: Vec<f64> = va
        .iter()
        .zip(&vb)
        .map(|(&x, &y)| alpha * x + beta * y)
        .collect();
    let samples = Samples::from_f64_vec(a.sample_type(), &out);
    Ok(Image::new(a.width(), a.height(), a.channels(), samples)
        .expect("dimensions match source image"))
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
        assert_eq!(added.samples().as_u8().unwrap(), &[255, 110]);
        let diff = binary(&a, &b, BinaryOp::AbsDiff).unwrap();
        assert_eq!(diff.samples().as_u8().unwrap(), &[100, 50]);
    }

    #[test]
    fn blend_interpolates_images() {
        let a = Image::new(2, 1, 1, vec![0u8, 200]).unwrap();
        let b = Image::new(2, 1, 1, vec![100u8, 100]).unwrap();
        let mixed = blend(&a, &b, 0.25).unwrap();
        assert_eq!(mixed.samples().as_u8().unwrap(), &[75, 125]);
    }
}
