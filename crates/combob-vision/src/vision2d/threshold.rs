//! Thresholding, inversion, and masking operations over [`Image`].
//!
//! Thresholding functions accept single-channel images (or convert multi-channel images to
//! grayscale first via BT.709 luminance) and return a single-channel `u8` binary mask with values
//! `0` and `255`.

use std::error::Error;
use std::fmt;

use crate::color::{GrayscaleStandard, grayscale};
use crate::dispatch_image;
use crate::image::{Image, Sample, SampleType};

/// Why a threshold or masking operation could not run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ThresholdError {
    /// A parameter was out of range or non-finite.
    InvalidParam(String),
    /// The mask and image dimensions did not match.
    SizeMismatch { image: (u32, u32), mask: (u32, u32) },
}

impl fmt::Display for ThresholdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(message) => f.write_str(message),
            Self::SizeMismatch { image, mask } => write!(
                f,
                "mask size {}×{} does not match image size {}×{}",
                mask.0, mask.1, image.0, image.1
            ),
        }
    }
}

impl Error for ThresholdError {}

/// Applies a fixed scalar threshold to produce a `u8` binary mask (`0` or `255`).
///
/// Pixels strictly greater than `threshold` become `255` (or `0` when `invert` is true).
///
/// # Errors
///
/// Fails with [`ThresholdError::InvalidParam`] when `threshold` is not finite or the input image
/// cannot be converted to grayscale.
pub fn fixed(image: &Image, threshold: f64, invert: bool) -> Result<Image, ThresholdError> {
    if !threshold.is_finite() {
        return Err(ThresholdError::InvalidParam(
            "threshold must be finite".into(),
        ));
    }
    let gray = to_gray_plane(image)?;
    let (hi, lo) = if invert { (0u8, 255u8) } else { (255u8, 0u8) };
    let mask: Vec<u8> = gray
        .into_iter()
        .map(|v| if v > threshold { hi } else { lo })
        .collect();
    Ok(Image::new(image.width(), image.height(), 1, mask).expect("dimensions match source image"))
}

/// Computes Otsu's global threshold by maximizing between-class variance over a 256-bin histogram,
/// returning `(binary_mask, threshold_value)`.
///
/// # Errors
///
/// Fails with [`ThresholdError::InvalidParam`] if the image cannot be converted to grayscale.
pub fn otsu(image: &Image, invert: bool) -> Result<(Image, f64), ThresholdError> {
    let gray = to_gray_plane(image)?;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for &v in &gray {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }
    if (max - min).abs() <= 1e-12 {
        let val = if invert { 255u8 } else { 0u8 };
        let mask = Image::new(image.width(), image.height(), 1, vec![val; gray.len()])
            .expect("dimensions match source image");
        return Ok((mask, min));
    }

    let mut hist = [0u64; 256];
    let inv_span = 255.0 / (max - min);
    for &v in &gray {
        let bin = ((v - min) * inv_span).round().clamp(0.0, 255.0) as usize;
        hist[bin] += 1;
    }

    let total = gray.len() as f64;
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(bin, &count)| bin as f64 * count as f64)
        .sum();

    let mut w_bg = 0.0;
    let mut sum_bg = 0.0;
    let mut best_var = -1.0;
    let mut best_bin = 0usize;

    for (bin, &count) in hist.iter().enumerate() {
        w_bg += count as f64;
        if w_bg == 0.0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg == 0.0 {
            break;
        }
        sum_bg += bin as f64 * count as f64;
        let mean_bg = sum_bg / w_bg;
        let mean_fg = (sum_all - sum_bg) / w_fg;
        let diff = mean_bg - mean_fg;
        let between = w_bg * w_fg * diff * diff;
        if between > best_var {
            best_var = between;
            best_bin = bin;
        }
    }

    let threshold = min + (best_bin as f64 / 255.0) * (max - min);
    let (hi, lo) = if invert { (0u8, 255u8) } else { (255u8, 0u8) };
    let mask: Vec<u8> = gray
        .into_iter()
        .map(|v| if v > threshold { hi } else { lo })
        .collect();
    let mask =
        Image::new(image.width(), image.height(), 1, mask).expect("dimensions match source image");
    Ok((mask, threshold))
}

/// Applies adaptive local-mean thresholding using a 2D integral image (`O(1)` per pixel).
///
/// Each pixel is compared against `local_mean - offset` over its `(2 * radius + 1)` square
/// neighborhood.
///
/// # Errors
///
/// Fails with [`ThresholdError::InvalidParam`] when `radius` is zero or `offset` is not finite.
pub fn adaptive(
    image: &Image,
    radius: u32,
    offset: f64,
    invert: bool,
) -> Result<Image, ThresholdError> {
    if radius == 0 {
        return Err(ThresholdError::InvalidParam(
            "adaptive threshold radius must be at least 1".into(),
        ));
    }
    if !offset.is_finite() {
        return Err(ThresholdError::InvalidParam(
            "adaptive threshold offset must be finite".into(),
        ));
    }
    let gray = to_gray_plane(image)?;
    let width = image.width() as usize;
    let height = image.height() as usize;
    let r = (radius as usize).min(width.max(height));

    let stride = width + 1;
    let mut integral = vec![0.0; stride * (height + 1)];
    for y in 0..height {
        let mut row_sum = 0.0;
        for x in 0..width {
            row_sum += gray[y * width + x];
            integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + row_sum;
        }
    }

    let (hi, lo) = if invert { (0u8, 255u8) } else { (255u8, 0u8) };
    let mut mask = vec![0u8; width * height];
    for y in 0..height {
        let top = y.saturating_sub(r);
        let bottom = (y + r).min(height - 1);
        for x in 0..width {
            let left = x.saturating_sub(r);
            let right = (x + r).min(width - 1);
            let sum = integral[(bottom + 1) * stride + right + 1]
                - integral[top * stride + right + 1]
                - integral[(bottom + 1) * stride + left]
                + integral[top * stride + left];
            let count = (bottom - top + 1) * (right - left + 1);
            let local_mean = sum / count as f64;
            mask[y * width + x] = if gray[y * width + x] > local_mean - offset {
                hi
            } else {
                lo
            };
        }
    }
    Ok(Image::new(image.width(), image.height(), 1, mask).expect("dimensions match source image"))
}

/// Inverts integer samples across their type range and float samples across their observed range.
pub fn invert(image: &Image) -> Image {
    let range = match image.sample_type() {
        SampleType::U8 => Some((0.0, u8::MAX as f64)),
        SampleType::U16 => Some((0.0, u16::MAX as f64)),
        SampleType::U32 => Some((0.0, u32::MAX as f64)),
        SampleType::I8 => Some((i8::MIN as f64, i8::MAX as f64)),
        SampleType::I16 => Some((i16::MIN as f64, i16::MAX as f64)),
        SampleType::I32 => Some((i32::MIN as f64, i32::MAX as f64)),
        SampleType::F32 | SampleType::F64 => image.finite_sample_range(),
    };
    let Some((low, high)) = range else {
        return image.clone();
    };
    dispatch_image!(image, buf: T => {
        buf.map(|value| T::from_f64(low + high - value.to_f64())).into()
    })
}

/// Keeps pixels of `image` where the first channel of `mask` is non-zero, and sets all other
/// pixels to zero.
///
/// # Errors
///
/// Fails with [`ThresholdError::SizeMismatch`] when `image` and `mask` differ in width or height.
pub fn apply_mask(image: &Image, mask: &Image) -> Result<Image, ThresholdError> {
    if image.width() != mask.width() || image.height() != mask.height() {
        return Err(ThresholdError::SizeMismatch {
            image: (image.width(), image.height()),
            mask: (mask.width(), mask.height()),
        });
    }
    let keep: Vec<bool> = dispatch_image!(mask, buf: T => {
        let channels = buf.channels() as usize;
        buf.as_slice().iter().step_by(channels).map(|&value| value != T::default()).collect()
    });
    let mut out = image.clone();
    dispatch_image!(&mut out, buf => {
        let channels = buf.channels() as usize;
        for (pixel, &keep) in buf.as_mut_slice().chunks_exact_mut(channels).zip(&keep) {
            if !keep {
                pixel.fill(Default::default());
            }
        }
    });
    Ok(out)
}

fn to_gray_plane(image: &Image) -> Result<Vec<f64>, ThresholdError> {
    let gray = grayscale(image, GrayscaleStandard::Bt709)
        .map_err(|error| ThresholdError::InvalidParam(error.to_string()))?;
    Ok(gray.channel_planes().into_iter().next().unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn otsu_separates_a_bimodal_image() {
        let mut data = vec![20u8; 64];
        for v in &mut data[32..] {
            *v = 220;
        }
        let img = Image::new(8, 8, 1, data).unwrap();
        let (mask, threshold) = otsu(&img, false).unwrap();
        assert!((20.0..220.0).contains(&threshold));
        let bytes = mask.as_slice::<u8>().unwrap();
        assert!(bytes[..32].iter().all(|&b| b == 0));
        assert!(bytes[32..].iter().all(|&b| b == 255));
    }

    #[test]
    fn adaptive_threshold_detects_bright_spot_on_uneven_background() {
        let mut data = vec![0u8; 9 * 9];
        for y in 0..9 {
            for x in 0..9 {
                data[y * 9 + x] = (x * 15) as u8;
            }
        }
        data[4 * 9 + 4] = 250;
        let img = Image::new(9, 9, 1, data).unwrap();
        let mask = adaptive(&img, 2, -20.0, false).unwrap();
        assert_eq!(mask.get(4, 4, 0), 255.0);
        assert_eq!(mask.get(0, 0, 0), 0.0);
    }

    #[test]
    fn apply_mask_zeros_masked_out_pixels() {
        let img = Image::new(2, 1, 3, vec![10u8, 20, 30, 40, 50, 60]).unwrap();
        let mask = Image::new(2, 1, 1, vec![0u8, 255]).unwrap();
        let out = apply_mask(&img, &mask).unwrap();
        assert_eq!(out.as_slice::<u8>().unwrap(), &[0, 0, 0, 40, 50, 60]);
    }

    #[test]
    fn invert_preserves_signed_endpoints() {
        let img = Image::new(3, 1, 1, vec![i8::MIN, -1, i8::MAX]).unwrap();
        let inverted = invert(&img);
        assert_eq!(inverted.as_slice::<i8>(), Some(&[127, 0, -128][..]));
    }

    #[test]
    fn invert_uses_the_observed_float_range() {
        let img = Image::new(3, 1, 1, vec![100.0f32, 200.0, 300.0]).unwrap();
        let inverted = invert(&img);
        assert_eq!(inverted.as_slice::<f32>(), Some(&[300.0, 200.0, 100.0][..]));
    }
}
