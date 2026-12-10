//! Turning images into something to look at: display pixels, thumbnails, and statistics.
//!
//! Images keep their own sample type, so showing one means choosing how sample values map to the
//! 0 to 255 levels of a screen: [`DisplayRange::Full`] uses the representable range of integer
//! types and the finite sample range of floating-point images, while [`DisplayRange::Auto`]
//! stretches the range present in the image. One or two channels display as gray, three or more as
//! RGB, and alpha is never blended.
//!
//! These helpers only read samples, so they cost nothing for a host that never displays an image.

use crate::dispatch_image;
use crate::image::{Image, Sample, SampleType};

/// How sample values map to display levels. See the [module documentation](self).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DisplayRange {
    #[default]
    Full,
    Auto,
}

/// An 8-bit RGBA pixel buffer, ready to upload as a texture.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Rgba {
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` bytes, row by row, alpha always 255.
    pub pixels: Vec<u8>,
}

/// Summary of one channel of an image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelStats {
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    /// The population standard deviation.
    pub std_dev: f64,
}

/// The distribution of one channel's samples over equal-width bins.
#[derive(Clone, Debug, PartialEq)]
pub struct Histogram {
    /// The sample count of each bin, lowest values first.
    pub counts: Vec<u32>,
    /// The smallest and largest sample, which are the lower edge of the first bin and the upper
    /// edge of the last.
    pub range: (f64, f64),
}

/// Converts `image` to display pixels at full resolution.
pub fn to_rgba(image: &Image, range: DisplayRange) -> Rgba {
    let full = full_display_range(image);
    let (low, high) = match range {
        DisplayRange::Full => full,
        DisplayRange::Auto => match image.finite_sample_range() {
            Some((low, high)) if high > low => (low, high),
            _ => full,
        },
    };
    let scale = if high > low {
        255.0 / (high - low)
    } else {
        0.0
    };
    let channels = image.channels() as usize;
    let pixels = image.width() as usize * image.height() as usize;
    let mut out = vec![255u8; pixels * 4];
    let level = |value: f64| u8::from_f64((value - low) * scale);
    dispatch_image!(image, buf => {
        let source = buf.as_slice().chunks_exact(channels);
        for (pixel, out) in source.zip(out.as_chunks_mut::<4>().0) {
            let first = level(pixel[0].to_f64());
            let (g, b) = if channels >= 3 {
                (level(pixel[1].to_f64()), level(pixel[2].to_f64()))
            } else {
                (first, first)
            };
            out[0] = first;
            out[1] = g;
            out[2] = b;
        }
    });
    Rgba {
        width: image.width(),
        height: image.height(),
        pixels: out,
    }
}

/// Converts `image` to a display image whose longer side is at most `max_side` pixels, by nearest
/// sampling with [`DisplayRange::Full`]. A smaller image keeps its size.
///
/// Reads only the pixels it shows, so it costs the thumbnail's area, not the image's.
pub fn thumbnail(image: &Image, max_side: u32) -> Rgba {
    let longest = image.width().max(image.height());
    let scale = (f64::from(max_side) / f64::from(longest)).min(1.0);
    let width = ((f64::from(image.width()) * scale).round() as u32).max(1);
    let height = ((f64::from(image.height()) * scale).round() as u32).max(1);
    let (low, high) = full_display_range(image);
    let factor = if high > low {
        255.0 / (high - low)
    } else {
        0.0
    };
    let level =
        |x: u32, y: u32, channel: u32| u8::from_f64((image.get(x, y, channel) - low) * factor);
    let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
    for ty in 0..height {
        let y = (u64::from(ty) * u64::from(image.height()) / u64::from(height)) as u32;
        for tx in 0..width {
            let x = (u64::from(tx) * u64::from(image.width()) / u64::from(width)) as u32;
            let first = level(x, y, 0);
            let (g, b) = if image.channels() >= 3 {
                (level(x, y, 1), level(x, y, 2))
            } else {
                (first, first)
            };
            pixels.extend_from_slice(&[first, g, b, 255]);
        }
    }
    Rgba {
        width,
        height,
        pixels,
    }
}

/// The minimum, maximum, mean, and standard deviation of every channel, in channel order.
pub fn statistics(image: &Image) -> Vec<ChannelStats> {
    let channels = image.channels() as usize;
    let count = (image.width() as usize * image.height() as usize) as f64;
    let mut sums = vec![0.0; channels];
    let mut squares = vec![0.0; channels];
    let mut minima = vec![f64::INFINITY; channels];
    let mut maxima = vec![f64::NEG_INFINITY; channels];
    dispatch_image!(image, buf => {
        for pixel in buf.as_slice().chunks_exact(channels) {
            for (channel, value) in pixel.iter().enumerate() {
                let value = value.to_f64();
                sums[channel] += value;
                squares[channel] += value * value;
                minima[channel] = minima[channel].min(value);
                maxima[channel] = maxima[channel].max(value);
            }
        }
    });
    (0..channels)
        .map(|channel| {
            let mean = sums[channel] / count;
            ChannelStats {
                min: minima[channel],
                max: maxima[channel],
                mean,
                std_dev: (squares[channel] / count - mean * mean).max(0.0).sqrt(),
            }
        })
        .collect()
}

/// Counts the samples of `channel` in `bins` equal-width bins between the channel's minimum and
/// maximum. When every sample is equal, they all land in the first bin.
///
/// Panics when `channel` is out of range or `bins` is zero.
pub fn histogram(image: &Image, channel: u32, bins: usize) -> Histogram {
    assert!(channel < image.channels(), "channel is out of range");
    assert!(bins > 0, "a histogram needs at least one bin");
    let channels = image.channels() as usize;
    let channel = channel as usize;
    let mut counts = vec![0u32; bins];
    dispatch_image!(image, buf => {
        let samples = || buf.as_slice()[channel..].iter().step_by(channels).map(|v| v.to_f64());
        let low = samples().fold(f64::INFINITY, f64::min);
        let high = samples().fold(f64::NEG_INFINITY, f64::max);
        let width = (high - low) / bins as f64;
        for value in samples() {
            let bin = if width > 0.0 {
                (((value - low) / width) as usize).min(bins - 1)
            } else {
                0
            };
            counts[bin] += 1;
        }
        Histogram { counts, range: (low, high) }
    })
}

fn full_display_range(image: &Image) -> (f64, f64) {
    match image.sample_type() {
        SampleType::U8 => (0.0, u8::MAX as f64),
        SampleType::U16 => (0.0, u16::MAX as f64),
        SampleType::U32 => (0.0, u32::MAX as f64),
        SampleType::I8 => (i8::MIN as f64, i8::MAX as f64),
        SampleType::I16 => (i16::MIN as f64, i16::MAX as f64),
        SampleType::I32 => (i32::MIN as f64, i32::MAX as f64),
        SampleType::F32 | SampleType::F64 => image.finite_sample_range().unwrap_or((0.0, 1.0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gray(width: u32, height: u32, values: Vec<u8>) -> Image {
        Image::new(width, height, 1, values).unwrap()
    }

    #[test]
    fn full_range_keeps_u8_levels_and_expands_gray_to_rgb() {
        let rgba = to_rgba(&gray(2, 1, vec![0, 200]), DisplayRange::Full);

        assert_eq!((rgba.width, rgba.height), (2, 1));
        assert_eq!(rgba.pixels, [0, 0, 0, 255, 200, 200, 200, 255]);
    }

    #[test]
    fn auto_range_stretches_the_data_and_survives_a_constant_image() {
        let stretched = to_rgba(&gray(2, 1, vec![100, 150]), DisplayRange::Auto);
        let constant = to_rgba(&gray(2, 1, vec![100, 100]), DisplayRange::Auto);

        assert_eq!(stretched.pixels, [0, 0, 0, 255, 255, 255, 255, 255]);
        assert_eq!(constant.pixels, [100, 100, 100, 255, 100, 100, 100, 255]);
    }

    #[test]
    fn color_images_keep_their_channels_and_drop_alpha() {
        let image = Image::new(1, 1, 4, vec![10u8, 20, 30, 0]).unwrap();

        assert_eq!(
            to_rgba(&image, DisplayRange::Full).pixels,
            [10, 20, 30, 255]
        );
    }

    #[test]
    fn signed_and_float_samples_map_through_their_own_ranges() {
        let signed = Image::new(2, 1, 1, vec![i8::MIN, i8::MAX]).unwrap();
        let float = Image::new(3, 1, 1, vec![-1.0f32, 0.5, 2.0]).unwrap();

        let signed = to_rgba(&signed, DisplayRange::Full);
        let float = to_rgba(&float, DisplayRange::Full);

        assert_eq!((signed.pixels[0], signed.pixels[4]), (0, 255));
        assert_eq!(
            (float.pixels[0], float.pixels[4], float.pixels[8]),
            (0, 128, 255)
        );
    }

    #[test]
    fn floating_point_display_uses_observed_tiff_like_values() {
        let image = Image::new(3, 1, 1, vec![100.0f32, 250.0, 400.0]).unwrap();

        assert_eq!(
            to_rgba(&image, DisplayRange::Full).pixels,
            [0, 0, 0, 255, 128, 128, 128, 255, 255, 255, 255, 255]
        );
        assert_eq!(thumbnail(&image, 3), to_rgba(&image, DisplayRange::Full));
    }

    #[test]
    fn a_thumbnail_fits_the_requested_side_and_samples_the_source() {
        let image = Image::new(8, 4, 1, (0..32u8).map(|v| v * 8).collect::<Vec<_>>()).unwrap();

        let small = thumbnail(&image, 4);
        let same = thumbnail(&image, 100);

        assert_eq!((small.width, small.height), (4, 2));
        assert_eq!(small.pixels.len(), 4 * 2 * 4);
        assert_eq!(small.pixels[0], 0);
        assert_eq!(small.pixels[4], 16);
        assert_eq!((same.width, same.height), (8, 4));
        assert_eq!(same, to_rgba(&image, DisplayRange::Full));
    }

    #[test]
    fn statistics_summarize_each_channel() {
        let image = Image::new(2, 1, 2, vec![0u8, 10, 4, 10]).unwrap();

        let stats = statistics(&image);

        assert_eq!(stats.len(), 2);
        assert_eq!(
            (stats[0].min, stats[0].max, stats[0].mean, stats[0].std_dev),
            (0.0, 4.0, 2.0, 2.0)
        );
        assert_eq!(stats[1].std_dev, 0.0);
        assert_eq!(stats[1].mean, 10.0);
    }

    #[test]
    fn a_histogram_bins_between_the_minimum_and_the_maximum() {
        let image = gray(4, 1, vec![0, 1, 9, 10]);

        let histogram = histogram(&image, 0, 2);

        assert_eq!(histogram.counts, [2, 2]);
        assert_eq!(histogram.range, (0.0, 10.0));
    }

    #[test]
    fn a_constant_channel_fills_the_first_bin() {
        let image = gray(3, 1, vec![7, 7, 7]);

        assert_eq!(histogram(&image, 0, 4).counts, [3, 0, 0, 0]);
    }
}
