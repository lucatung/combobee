//! Color-space conversions, channel operations, and intensity adjustments over [`Image`].
//!
//! All functions are pure and operate on `f64` intermediates before converting back to the
//! destination [`SampleType`].

use std::error::Error;
use std::fmt;

use crate::image::{Image, SampleType, Samples};

/// Method for converting RGB to grayscale.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GrayscaleStandard {
    /// ITU-R BT.709 (`0.2126 R + 0.7152 G + 0.0722 B`).
    #[default]
    Bt709,
    /// ITU-R BT.601 (`0.299 R + 0.587 G + 0.114 B`).
    Bt601,
    /// Arithmetic mean of the RGB channels.
    Average,
}

/// Why a color or intensity operation could not run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ColorError {
    /// The input image does not have the required number of channels.
    InvalidChannels { expected: &'static str, actual: u32 },
    /// Merging channels requires at least one image and matching dimensions and sample types.
    IncompatibleMerge(String),
    /// A numeric parameter was invalid (non-finite or out of range).
    InvalidParam(String),
}

impl fmt::Display for ColorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidChannels { expected, actual } => {
                write!(f, "expected {expected} channels, got {actual}")
            }
            Self::IncompatibleMerge(message) => f.write_str(message),
            Self::InvalidParam(message) => f.write_str(message),
        }
    }
}

impl Error for ColorError {}

/// Converts an image to single-channel grayscale, preserving width, height, and sample type.
///
/// A 1-channel image is returned unchanged. A 3- or 4-channel image uses the first three channels
/// as RGB with the weights selected by `standard`.
///
/// # Errors
///
/// Fails with [`ColorError::InvalidChannels`] when the image has 2 channels.
pub fn grayscale(image: &Image, standard: GrayscaleStandard) -> Result<Image, ColorError> {
    if image.channels() == 1 {
        return Ok(image.clone());
    }
    if image.channels() < 3 {
        return Err(ColorError::InvalidChannels {
            expected: "1, 3, or 4",
            actual: image.channels(),
        });
    }
    let (wr, wg, wb) = match standard {
        GrayscaleStandard::Bt709 => (0.2126, 0.7152, 0.0722),
        GrayscaleStandard::Bt601 => (0.299, 0.587, 0.114),
        GrayscaleStandard::Average => (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    };
    let planes = image.channel_planes();
    let gray: Vec<f64> = planes[0]
        .iter()
        .zip(&planes[1])
        .zip(&planes[2])
        .map(|((&r, &g), &b)| wr * r + wg * g + wb * b)
        .collect();
    let samples = Samples::from_f64_vec(image.sample_type(), &gray);
    Ok(Image::new(image.width(), image.height(), 1, samples)
        .expect("dimensions match source image"))
}

/// Converts a 3- or 4-channel RGB image to a 3-channel `f32` HSV image.
///
/// Output channels are Hue in `[0.0, 360.0)`, Saturation in `[0.0, 1.0]`, and Value in `[0.0, 1.0]`.
/// Integer inputs are scaled by their sample-type maximum (`255.0` for `u8`, `65535.0` for `u16`,
/// etc.); floating-point inputs are assumed to be in `[0.0, 1.0]`.
///
/// # Errors
///
/// Fails with [`ColorError::InvalidChannels`] when the image has fewer than 3 channels.
pub fn rgb_to_hsv(image: &Image) -> Result<Image, ColorError> {
    if image.channels() < 3 {
        return Err(ColorError::InvalidChannels {
            expected: "3 or 4",
            actual: image.channels(),
        });
    }
    let scale = 1.0 / sample_nominal_max(image.sample_type());
    let planes = image.channel_planes();
    let pixels = image.width() as usize * image.height() as usize;
    let mut out = vec![0.0f32; pixels * 3];
    for (i, ((&pr, &pg), &pb)) in planes[0].iter().zip(&planes[1]).zip(&planes[2]).enumerate() {
        let r = (pr * scale).clamp(0.0, 1.0);
        let g = (pg * scale).clamp(0.0, 1.0);
        let b = (pb * scale).clamp(0.0, 1.0);
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        let delta = max - min;
        let h = if delta <= 1e-12 {
            0.0
        } else if (max - r).abs() <= 1e-12 {
            60.0 * (((g - b) / delta).rem_euclid(6.0))
        } else if (max - g).abs() <= 1e-12 {
            60.0 * (((b - r) / delta) + 2.0)
        } else {
            60.0 * (((r - g) / delta) + 4.0)
        };
        let s = if max <= 1e-12 { 0.0 } else { delta / max };
        let base = i * 3;
        out[base] = h as f32;
        out[base + 1] = s as f32;
        out[base + 2] = max as f32;
    }
    Ok(Image::new(image.width(), image.height(), 3, out).expect("dimensions match source image"))
}

/// Converts a 3- or 4-channel HSV image to a 3-channel `f32` RGB image.
///
/// Hue is measured in degrees and wraps modulo 360; saturation and value are clamped to `[0, 1]`.
/// An alpha channel, when present, is ignored. Returned RGB samples are in `[0, 1]`.
///
/// # Errors
///
/// Fails with [`ColorError::InvalidChannels`] when the image has fewer than 3 channels.
pub fn hsv_to_rgb(image: &Image) -> Result<Image, ColorError> {
    if image.channels() < 3 {
        return Err(ColorError::InvalidChannels {
            expected: "3 or 4",
            actual: image.channels(),
        });
    }
    let planes = image.channel_planes();
    let pixels = image.width() as usize * image.height() as usize;
    let mut out = vec![0.0f32; pixels * 3];
    for (i, ((&h, &s), &v)) in planes[0].iter().zip(&planes[1]).zip(&planes[2]).enumerate() {
        let hue = h.rem_euclid(360.0);
        let saturation = s.clamp(0.0, 1.0);
        let value = v.clamp(0.0, 1.0);
        let chroma = value * saturation;
        let sector = hue / 60.0;
        let intermediate = chroma * (1.0 - (sector.rem_euclid(2.0) - 1.0).abs());
        let (red, green, blue) = match sector as u8 {
            0 => (chroma, intermediate, 0.0),
            1 => (intermediate, chroma, 0.0),
            2 => (0.0, chroma, intermediate),
            3 => (0.0, intermediate, chroma),
            4 => (intermediate, 0.0, chroma),
            _ => (chroma, 0.0, intermediate),
        };
        let offset = value - chroma;
        let base = i * 3;
        out[base] = (red + offset) as f32;
        out[base + 1] = (green + offset) as f32;
        out[base + 2] = (blue + offset) as f32;
    }
    Ok(Image::new(image.width(), image.height(), 3, out).expect("dimensions match source image"))
}

/// Splits an image into one single-channel image per channel, preserving sample type.
pub fn split_channels(image: &Image) -> Vec<Image> {
    image
        .channel_planes()
        .into_iter()
        .map(|plane| {
            let samples = Samples::from_f64_vec(image.sample_type(), &plane);
            Image::new(image.width(), image.height(), 1, samples)
                .expect("dimensions match source image")
        })
        .collect()
}

/// Merges single- or multi-channel images of the same size and sample type into one image.
///
/// # Errors
///
/// Fails with [`ColorError::IncompatibleMerge`] if `images` is empty or their widths, heights, or
/// sample types do not match.
pub fn merge_channels(images: &[&Image]) -> Result<Image, ColorError> {
    let Some(first) = images.first() else {
        return Err(ColorError::IncompatibleMerge(
            "at least one image is required to merge".into(),
        ));
    };
    let width = first.width();
    let height = first.height();
    let sample_type = first.sample_type();
    let mut planes = Vec::new();
    for (index, img) in images.iter().enumerate() {
        if img.width() != width || img.height() != height {
            return Err(ColorError::IncompatibleMerge(format!(
                "image {index} has size {}×{}, expected {width}×{height}",
                img.width(),
                img.height()
            )));
        }
        if img.sample_type() != sample_type {
            return Err(ColorError::IncompatibleMerge(format!(
                "image {index} has sample type {:?}, expected {sample_type:?}",
                img.sample_type()
            )));
        }
        planes.extend(img.channel_planes());
    }
    let channels = planes.len() as u32;
    let pixels = width as usize * height as usize;
    let mut interleaved = vec![0.0; pixels * planes.len()];
    for (c, plane) in planes.iter().enumerate() {
        for (p, &val) in plane.iter().enumerate() {
            interleaved[p * planes.len() + c] = val;
        }
    }
    let samples = Samples::from_f64_vec(sample_type, &interleaved);
    Image::new(width, height, channels, samples)
        .map_err(|error| ColorError::IncompatibleMerge(error.to_string()))
}

/// Linearly rescales each channel's `[min, max]` range to `[out_min, out_max]`.
///
/// Constant channels are filled with `out_min`.
///
/// # Errors
///
/// Fails with [`ColorError::InvalidParam`] when `out_min` or `out_max` is non-finite or
/// `out_min >= out_max`.
pub fn normalize(image: &Image, out_min: f64, out_max: f64) -> Result<Image, ColorError> {
    if !out_min.is_finite() || !out_max.is_finite() || out_min >= out_max {
        return Err(ColorError::InvalidParam(
            "output range must be finite with min < max".into(),
        ));
    }
    let planes = image
        .channel_planes()
        .into_iter()
        .map(|mut plane| {
            let mut min = f64::INFINITY;
            let mut max = f64::NEG_INFINITY;
            for &v in &plane {
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
            }
            let span = max - min;
            if span <= 1e-12 {
                plane.fill(out_min);
            } else {
                let scale = (out_max - out_min) / span;
                for v in &mut plane {
                    *v = out_min + (*v - min) * scale;
                }
            }
            plane
        })
        .collect();
    Ok(image.with_channel_planes(planes))
}

/// Applies gamma correction `max * (x / max)^gamma` per channel.
///
/// # Errors
///
/// Fails with [`ColorError::InvalidParam`] when `gamma_val` is not finite and greater than zero.
pub fn gamma(image: &Image, gamma_val: f64) -> Result<Image, ColorError> {
    if !gamma_val.is_finite() || gamma_val <= 0.0 {
        return Err(ColorError::InvalidParam(
            "gamma must be finite and greater than 0".into(),
        ));
    }
    let nominal = sample_nominal_max(image.sample_type());
    let inv = 1.0 / nominal;
    let planes = image
        .channel_planes()
        .into_iter()
        .map(|mut plane| {
            for v in &mut plane {
                let norm = (*v * inv).clamp(0.0, 1.0);
                *v = norm.powf(gamma_val) * nominal;
            }
            plane
        })
        .collect();
    Ok(image.with_channel_planes(planes))
}

/// Equalizes each channel's intensity histogram using a 256-bin CDF mapping.
pub fn hist_equalize(image: &Image) -> Image {
    let nominal = sample_nominal_max(image.sample_type());
    let planes = image
        .channel_planes()
        .into_iter()
        .map(|plane| equalize_plane(&plane, nominal))
        .collect();
    image.with_channel_planes(planes)
}

/// Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) per channel.
///
/// Splits the image into `grid_x × grid_y` tiles, computes a clipped 256-bin histogram CDF per
/// tile (redistributing excess counts evenly), and bilinearly interpolates each pixel's mapped
/// value from its four nearest tile centers.
///
/// # Errors
///
/// Fails with [`ColorError::InvalidParam`] when `grid_x` or `grid_y` is zero, or `clip_limit` is
/// not finite and positive.
pub fn clahe(
    image: &Image,
    grid_x: u32,
    grid_y: u32,
    clip_limit: f64,
) -> Result<Image, ColorError> {
    if grid_x == 0 || grid_y == 0 {
        return Err(ColorError::InvalidParam(
            "CLAHE tile grid dimensions must be at least 1".into(),
        ));
    }
    if !clip_limit.is_finite() || clip_limit <= 0.0 {
        return Err(ColorError::InvalidParam(
            "CLAHE clip limit must be finite and greater than 0".into(),
        ));
    }
    let width = image.width() as usize;
    let height = image.height() as usize;
    let gx = (grid_x as usize).min(width);
    let gy = (grid_y as usize).min(height);
    let nominal = sample_nominal_max(image.sample_type());
    let planes = image
        .channel_planes()
        .into_iter()
        .map(|plane| clahe_plane(&plane, width, height, gx, gy, clip_limit, nominal))
        .collect();
    Ok(image.with_channel_planes(planes))
}

pub(crate) fn sample_nominal_max(sample_type: SampleType) -> f64 {
    match sample_type {
        SampleType::U8 => u8::MAX as f64,
        SampleType::U16 => u16::MAX as f64,
        SampleType::U32 => u32::MAX as f64,
        SampleType::I8 => i8::MAX as f64,
        SampleType::I16 => i16::MAX as f64,
        SampleType::I32 => i32::MAX as f64,
        SampleType::F32 | SampleType::F64 => 1.0,
    }
}

fn value_to_bin(v: f64, nominal: f64) -> usize {
    ((v / nominal).clamp(0.0, 1.0) * 255.0).round() as usize
}

fn build_lut(hist: &[u32; 256], total: u32, nominal: f64) -> [f64; 256] {
    let mut cdf = [0u32; 256];
    let mut acc = 0u32;
    let mut first_non_zero = None;
    for i in 0..256 {
        acc += hist[i];
        cdf[i] = acc;
        if first_non_zero.is_none() && acc > 0 {
            first_non_zero = Some(acc);
        }
    }
    let min_cdf = first_non_zero.unwrap_or(0);
    let denom = total.saturating_sub(min_cdf);
    let mut lut = [0.0; 256];
    for i in 0..256 {
        lut[i] = if denom == 0 {
            (i as f64 / 255.0) * nominal
        } else {
            (cdf[i].saturating_sub(min_cdf) as f64 / denom as f64) * nominal
        };
    }
    lut
}

fn equalize_plane(plane: &[f64], nominal: f64) -> Vec<f64> {
    let mut hist = [0u32; 256];
    for &v in plane {
        hist[value_to_bin(v, nominal)] += 1;
    }
    let lut = build_lut(&hist, plane.len() as u32, nominal);
    plane
        .iter()
        .map(|&v| lut[value_to_bin(v, nominal)])
        .collect()
}

fn clahe_plane(
    plane: &[f64],
    width: usize,
    height: usize,
    gx: usize,
    gy: usize,
    clip_limit: f64,
    nominal: f64,
) -> Vec<f64> {
    let tile_w = width as f64 / gx as f64;
    let tile_h = height as f64 / gy as f64;
    let mut luts = vec![[0.0; 256]; gx * gy];

    for ty in 0..gy {
        let y0 = (ty as f64 * tile_h).floor() as usize;
        let y1 = if ty + 1 == gy {
            height
        } else {
            (((ty + 1) as f64 * tile_h).floor() as usize).min(height)
        };
        for tx in 0..gx {
            let x0 = (tx as f64 * tile_w).floor() as usize;
            let x1 = if tx + 1 == gx {
                width
            } else {
                (((tx + 1) as f64 * tile_w).floor() as usize).min(width)
            };
            let mut hist = [0u32; 256];
            let mut count = 0u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    hist[value_to_bin(plane[y * width + x], nominal)] += 1;
                    count += 1;
                }
            }
            let limit = ((clip_limit * count as f64 / 256.0).round() as u32).max(1);
            let mut excess = 0u32;
            for bin in &mut hist {
                if *bin > limit {
                    excess += *bin - limit;
                    *bin = limit;
                }
            }
            let add_each = excess / 256;
            let rem = (excess % 256) as usize;
            for (i, bin) in hist.iter_mut().enumerate() {
                *bin += add_each + u32::from(i < rem);
            }
            luts[ty * gx + tx] = build_lut(&hist, count, nominal);
        }
    }

    let mut out = vec![0.0; width * height];
    for y in 0..height {
        let fy = (y as f64 + 0.5) / tile_h - 0.5;
        let ty0 = (fy.floor() as isize).clamp(0, gy as isize - 1) as usize;
        let ty1 = (ty0 + 1).min(gy - 1);
        let wy = (fy - ty0 as f64).clamp(0.0, 1.0);
        for x in 0..width {
            let fx = (x as f64 + 0.5) / tile_w - 0.5;
            let tx0 = (fx.floor() as isize).clamp(0, gx as isize - 1) as usize;
            let tx1 = (tx0 + 1).min(gx - 1);
            let wx = (fx - tx0 as f64).clamp(0.0, 1.0);
            let bin = value_to_bin(plane[y * width + x], nominal);
            let v00 = luts[ty0 * gx + tx0][bin];
            let v10 = luts[ty0 * gx + tx1][bin];
            let v01 = luts[ty1 * gx + tx0][bin];
            let v11 = luts[ty1 * gx + tx1][bin];
            let top = v00 * (1.0 - wx) + v10 * wx;
            let bottom = v01 * (1.0 - wx) + v11 * wx;
            out[y * width + x] = top * (1.0 - wy) + bottom * wy;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grayscale_uses_standard_luminance_weights() {
        let img = Image::new(1, 1, 3, vec![100u8, 200, 50]).unwrap();
        let gray = grayscale(&img, GrayscaleStandard::Bt709).unwrap();
        assert_eq!(gray.channels(), 1);
        let expected = (0.2126_f64 * 100.0 + 0.7152 * 200.0 + 0.0722 * 50.0).round();
        assert_eq!(gray.get(0, 0, 0), expected);
    }

    #[test]
    fn grayscale_average_uses_equal_rgb_weights_and_ignores_alpha() {
        let img = Image::new(1, 1, 4, vec![100u8, 200, 50, 0]).unwrap();
        let gray = grayscale(&img, GrayscaleStandard::Average).unwrap();
        assert_eq!(gray.channels(), 1);
        assert_eq!(gray.get(0, 0, 0), 117.0);
    }

    #[test]
    fn rgb_to_hsv_converts_pure_red_green_blue() {
        let img = Image::new(3, 1, 3, vec![255u8, 0, 0, 0, 255, 0, 0, 0, 255]).unwrap();
        let hsv = rgb_to_hsv(&img).unwrap();
        assert_eq!(hsv.sample_type(), SampleType::F32);
        assert!((hsv.get(0, 0, 0) - 0.0).abs() < 1e-4);
        assert!((hsv.get(1, 0, 0) - 120.0).abs() < 1e-4);
        assert!((hsv.get(2, 0, 0) - 240.0).abs() < 1e-4);
        assert!((hsv.get(0, 0, 1) - 1.0).abs() < 1e-4);
        assert!((hsv.get(0, 0, 2) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn color_space_conversion_round_trips_rgb_and_hsv() {
        let rgb = Image::new(
            4,
            1,
            3,
            vec![255u8, 0, 0, 0, 255, 0, 0, 0, 255, 128, 64, 192],
        )
        .unwrap();
        let hsv = rgb_to_hsv(&rgb).unwrap();
        let round_trip = hsv_to_rgb(&hsv).unwrap();
        for (pixel, expected) in [0usize, 1, 2, 3].into_iter().zip([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [128.0 / 255.0, 64.0 / 255.0, 192.0 / 255.0],
        ]) {
            for channel in 0..3 {
                assert!(
                    (round_trip.get(pixel as u32, 0, channel) - expected[channel as usize]).abs()
                        < 1e-6
                );
            }
        }
    }

    #[test]
    fn split_and_merge_round_trip_an_rgb_image() {
        let img = Image::new(2, 2, 3, vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]).unwrap();
        let parts = split_channels(&img);
        assert_eq!(parts.len(), 3);
        let merged = merge_channels(&[&parts[0], &parts[1], &parts[2]]).unwrap();
        assert_eq!(merged, img);
    }

    #[test]
    fn normalize_stretches_contrast_to_requested_range() {
        let img = Image::new(2, 1, 1, vec![50u8, 150]).unwrap();
        let norm = normalize(&img, 0.0, 255.0).unwrap();
        assert_eq!(norm.get(0, 0, 0), 0.0);
        assert_eq!(norm.get(1, 0, 0), 255.0);
    }

    #[test]
    fn clahe_preserves_dimensions_and_enhances_low_contrast_image() {
        let mut data = Vec::with_capacity(16 * 16);
        for y in 0..16u8 {
            for x in 0..16u8 {
                data.push(100 + ((x + y) % 10));
            }
        }
        let img = Image::new(16, 16, 1, data).unwrap();
        let out = clahe(&img, 4, 4, 2.0).unwrap();
        assert_eq!((out.width(), out.height(), out.channels()), (16, 16, 1));
        let samples = out.samples().as_u8().unwrap();
        let span = samples.iter().max().unwrap() - samples.iter().min().unwrap();
        assert!(span > 50, "expected enhanced contrast, got span {span}");
    }
}
