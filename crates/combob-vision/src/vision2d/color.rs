//! Color-space conversions, channel operations, and intensity adjustments over [`Image`].
//!
//! All functions are pure and operate on `f64` intermediates before converting back to the
//! destination [`SampleType`](crate::image::SampleType).

use std::error::Error;
use std::fmt;

use crate::dispatch_image;
use crate::image::{Image, Sample, SampleType};

/// Method for converting RGB to grayscale.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GrayscaleStandard {
    /// ITU-R BT.709.
    Bt709,
    /// ITU-R BT.601.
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
    dispatch_image!(image, buf: T => {
        let gray = buf
            .as_slice()
            .chunks_exact(buf.channels() as usize)
            .map(|pixel| {
                let [r, g, b] = [pixel[0], pixel[1], pixel[2]].map(T::to_f64);
                T::from_f64(wr * r + wg * g + wb * b)
            })
            .collect();
        Ok(Image::new(buf.width(), buf.height(), 1, gray).expect("dimensions match source image"))
    })
}

/// Converts a 3- or 4-channel RGB image to a 3-channel `f32` HSV image.
///
/// Output channels are Hue in `[0.0, 360.0)`, Saturation in `[0.0, 1.0]`, and Value in `[0.0, 1.0]`.
/// Integer inputs are scaled from their type's full range to `[0.0, 1.0]`. Floating-point inputs
/// are scaled from their finite observed range.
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
    let (low, high) = processing_range(image)
        .ok_or_else(|| ColorError::InvalidParam("input image has no finite samples".into()))?;
    let scale = 1.0 / (high - low);
    let planes = image.channel_planes();
    let pixels = image.width() as usize * image.height() as usize;
    let mut out = vec![0.0f32; pixels * 3];
    for (i, ((&pr, &pg), &pb)) in planes[0].iter().zip(&planes[1]).zip(&planes[2]).enumerate() {
        let r = ((pr - low) * scale).clamp(0.0, 1.0);
        let g = ((pg - low) * scale).clamp(0.0, 1.0);
        let b = ((pb - low) * scale).clamp(0.0, 1.0);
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
    dispatch_image!(image, buf => {
        let channels = buf.channels() as usize;
        (0..channels)
            .map(|channel| {
                let plane = buf.as_slice()[channel..].iter().step_by(channels).copied().collect();
                Image::new(buf.width(), buf.height(), 1, plane)
                    .expect("dimensions match source image")
            })
            .collect()
    })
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
    }
    let channels: u32 = images.iter().map(|image| image.channels()).sum();
    dispatch_image!(*first, _first: T => {
        let mut sources: Vec<_> = images
            .iter()
            .map(|image| {
                let buf = image.as_buf::<T>().expect("sample types were checked");
                buf.as_slice().chunks_exact(buf.channels() as usize)
            })
            .collect();
        let pixels = width as usize * height as usize;
        let mut samples = Vec::with_capacity(pixels * channels as usize);
        for _ in 0..pixels {
            for source in &mut sources {
                samples.extend_from_slice(source.next().expect("sizes were checked"));
            }
        }
        Image::new(width, height, channels, samples)
            .map_err(|error| ColorError::IncompatibleMerge(error.to_string()))
    })
}

/// Applies gamma correction over the integer type range or the observed floating-point range.
///
/// # Errors
///
/// Fails with [`ColorError::InvalidParam`] when `gamma_val` is not finite or is not positive.
pub fn gamma(image: &Image, gamma_val: f64) -> Result<Image, ColorError> {
    if !gamma_val.is_finite() || gamma_val <= 0.0 {
        return Err(ColorError::InvalidParam(
            "gamma must be finite and greater than 0".into(),
        ));
    }
    let (low, high) = processing_range(image)
        .ok_or_else(|| ColorError::InvalidParam("input image has no finite samples".into()))?;
    if high == low {
        return Ok(image.clone());
    }
    let span = high - low;
    let planes = image
        .channel_planes()
        .into_iter()
        .map(|mut plane| {
            for v in &mut plane {
                let norm = ((*v - low) / span).clamp(0.0, 1.0);
                *v = low + norm.powf(gamma_val) * span;
            }
            plane
        })
        .collect();
    Ok(image.with_channel_planes(planes))
}

/// Equalizes each channel's intensity histogram using a 256-bin CDF mapping.
pub fn hist_equalize(image: &Image) -> Image {
    let Some(range) = processing_range(image) else {
        return image.clone();
    };
    let planes = image
        .channel_planes()
        .into_iter()
        .map(|plane| equalize_plane(&plane, range))
        .collect();
    image.with_channel_planes(planes)
}

/// Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) per channel.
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
    let range = processing_range(image)
        .ok_or_else(|| ColorError::InvalidParam("input image has no finite samples".into()))?;
    let planes = image
        .channel_planes()
        .into_iter()
        .map(|plane| clahe_plane(&plane, width, height, gx, gy, clip_limit, range))
        .collect();
    Ok(image.with_channel_planes(planes))
}

fn processing_range(image: &Image) -> Option<(f64, f64)> {
    match image.sample_type() {
        SampleType::U8 => Some((0.0, u8::MAX as f64)),
        SampleType::U16 => Some((0.0, u16::MAX as f64)),
        SampleType::U32 => Some((0.0, u32::MAX as f64)),
        SampleType::I8 => Some((i8::MIN as f64, i8::MAX as f64)),
        SampleType::I16 => Some((i16::MIN as f64, i16::MAX as f64)),
        SampleType::I32 => Some((i32::MIN as f64, i32::MAX as f64)),
        SampleType::F32 | SampleType::F64 => image.finite_sample_range(),
    }
}

fn value_to_bin(v: f64, (low, high): (f64, f64)) -> usize {
    if high == low {
        return 0;
    }
    (((v - low) / (high - low)).clamp(0.0, 1.0) * 255.0).round() as usize
}

fn build_lut(hist: &[u32; 256], total: u32, (low, high): (f64, f64)) -> [f64; 256] {
    if high == low {
        return [low; 256];
    }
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
            low + (i as f64 / 255.0) * (high - low)
        } else {
            low + (cdf[i].saturating_sub(min_cdf) as f64 / denom as f64) * (high - low)
        };
    }
    lut
}

fn equalize_plane(plane: &[f64], range: (f64, f64)) -> Vec<f64> {
    let mut hist = [0u32; 256];
    for &v in plane {
        hist[value_to_bin(v, range)] += 1;
    }
    let lut = build_lut(&hist, plane.len() as u32, range);
    plane.iter().map(|&v| lut[value_to_bin(v, range)]).collect()
}

fn clahe_plane(
    plane: &[f64],
    width: usize,
    height: usize,
    gx: usize,
    gy: usize,
    clip_limit: f64,
    range: (f64, f64),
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
                    hist[value_to_bin(plane[y * width + x], range)] += 1;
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
            luts[ty * gx + tx] = build_lut(&hist, count, range);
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
            let bin = value_to_bin(plane[y * width + x], range);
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
    use crate::image::SampleType;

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
    fn signed_samples_use_the_full_intensity_range() {
        let img = Image::new(2, 1, 3, vec![-128i8; 3].into_iter().chain([0; 3]).collect()).unwrap();
        let hsv = rgb_to_hsv(&img).unwrap();
        assert_eq!(hsv.get(0, 0, 2), 0.0);
        assert!((hsv.get(1, 0, 2) - 128.0 / 255.0).abs() < 1e-6);

        let corrected = gamma(&img, 1.0).unwrap();
        assert_eq!(corrected, img);
    }

    #[test]
    fn floating_point_adjustments_use_the_observed_range() {
        let gray = Image::new(3, 1, 1, vec![1000.0f32, 2000.0, 3000.0]).unwrap();
        assert_eq!(
            gamma(&gray, 2.0).unwrap().as_slice::<f32>(),
            Some(&[1000.0, 1500.0, 3000.0][..])
        );

        let rgb = Image::new(2, 1, 3, vec![2000.0f32, 0.0, 0.0, 0.0, 2000.0, 0.0]).unwrap();
        let hsv = rgb_to_hsv(&rgb).unwrap();
        assert_eq!(
            hsv.as_slice::<f32>(),
            Some(&[0.0, 1.0, 1.0, 120.0, 1.0, 1.0][..])
        );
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
        let samples = out.as_slice::<u8>().unwrap();
        let span = samples.iter().max().unwrap() - samples.iter().min().unwrap();
        assert!(span > 50, "expected enhanced contrast, got span {span}");
    }
}
