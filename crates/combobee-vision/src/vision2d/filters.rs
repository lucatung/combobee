//! Spatial filters over an [`Image`].
//!
//! Every filter processes each channel independently and returns a new image with the same
//! dimensions, channel count, and sample type as its input. Neighborhoods are square and clamped to
//! the image, so border pixels see the edge sample repeated, and values are computed in `f64` then
//! converted back with the image's own rounding and saturation.
//!
//! The filters are pure and keep no state, so they may run concurrently on different images. They
//! are CPU bound, so do not call them from a thread that drives agent turns.

use std::error::Error;
use std::fmt;

use crate::image::Image;

/// Why a filter could not run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FilterError {
    /// The neighborhood radius was zero, which would make the filter copy its input.
    ZeroRadius,
    /// The standard deviation was not finite and greater than zero.
    InvalidSigma,
}

impl fmt::Display for FilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroRadius => write!(f, "filter radius must be at least 1"),
            Self::InvalidSigma => {
                write!(f, "standard deviation must be finite and greater than 0")
            }
        }
    }
}

impl Error for FilterError {}

/// Replaces each sample with the mean of its `(2 * radius + 1) × (2 * radius + 1)` neighborhood.
///
/// Uses an integral image, so the cost does not grow with the radius. Fails with
/// [`FilterError::ZeroRadius`] when `radius` is zero.
pub fn mean(image: &Image, radius: u32) -> Result<Image, FilterError> {
    if radius == 0 {
        return Err(FilterError::ZeroRadius);
    }
    let width = image.width() as usize;
    let height = image.height() as usize;
    let radius = (radius as usize).min(width.max(height));
    let planes = image
        .channel_planes()
        .iter()
        .map(|plane| box_mean(plane, width, height, radius))
        .collect();
    Ok(image.with_channel_planes(planes))
}

/// Replaces each sample with the median of its `(2 * radius + 1) × (2 * radius + 1)` neighborhood.
///
/// At the border, where the clamped neighborhood can have an even number of samples, the upper
/// median is used. Fails with [`FilterError::ZeroRadius`] when `radius` is zero.
pub fn median(image: &Image, radius: u32) -> Result<Image, FilterError> {
    if radius == 0 {
        return Err(FilterError::ZeroRadius);
    }
    let width = image.width() as usize;
    let height = image.height() as usize;
    let radius = (radius as usize).min(width.max(height));
    let planes = image
        .channel_planes()
        .iter()
        .map(|plane| medians(plane, width, height, radius))
        .collect();
    Ok(image.with_channel_planes(planes))
}

/// Applies a separable Gaussian blur with standard deviation `sigma` in pixels.
///
/// The kernel extends three standard deviations on each side, clipped to the image. Fails with
/// [`FilterError::InvalidSigma`] when `sigma` is not finite and greater than zero.
pub fn gaussian(image: &Image, sigma: f64) -> Result<Image, FilterError> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(FilterError::InvalidSigma);
    }
    let width = image.width() as usize;
    let height = image.height() as usize;
    let radius = ((3.0 * sigma).ceil() as usize).clamp(1, width.max(height));
    let weights = gaussian_weights(sigma, radius);
    let planes = image
        .channel_planes()
        .iter()
        .map(|plane| gaussian_plane(plane, width, height, &weights))
        .collect();
    Ok(image.with_channel_planes(planes))
}

fn box_mean(plane: &[f64], width: usize, height: usize, radius: usize) -> Vec<f64> {
    let stride = width + 1;
    let mut integral = vec![0.0; stride * (height + 1)];
    for y in 0..height {
        let mut row_sum = 0.0;
        for x in 0..width {
            row_sum += plane[y * width + x];
            integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + row_sum;
        }
    }

    let mut out = vec![0.0; width * height];
    for y in 0..height {
        let top = y.saturating_sub(radius);
        let bottom = (y + radius).min(height - 1);
        for x in 0..width {
            let left = x.saturating_sub(radius);
            let right = (x + radius).min(width - 1);
            let sum = integral[(bottom + 1) * stride + right + 1]
                - integral[top * stride + right + 1]
                - integral[(bottom + 1) * stride + left]
                + integral[top * stride + left];
            let count = (bottom - top + 1) * (right - left + 1);
            out[y * width + x] = sum / count as f64;
        }
    }
    out
}

fn medians(plane: &[f64], width: usize, height: usize, radius: usize) -> Vec<f64> {
    let mut window = Vec::with_capacity((2 * radius + 1) * (2 * radius + 1));
    let mut out = vec![0.0; width * height];
    for y in 0..height {
        let top = y.saturating_sub(radius);
        let bottom = (y + radius).min(height - 1);
        for x in 0..width {
            let left = x.saturating_sub(radius);
            let right = (x + radius).min(width - 1);
            window.clear();
            for row in top..=bottom {
                window.extend_from_slice(&plane[row * width + left..=row * width + right]);
            }
            let middle = window.len() / 2;
            let (_, median, _) = window.select_nth_unstable_by(middle, |a, b| a.total_cmp(b));
            out[y * width + x] = *median;
        }
    }
    out
}

fn gaussian_weights(sigma: f64, radius: usize) -> Vec<f64> {
    let mut weights: Vec<f64> = (0..=2 * radius)
        .map(|index| {
            let offset = index as f64 - radius as f64;
            (-0.5 * (offset / sigma).powi(2)).exp()
        })
        .collect();
    let sum: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= sum;
    }
    weights
}

fn gaussian_plane(plane: &[f64], width: usize, height: usize, weights: &[f64]) -> Vec<f64> {
    let radius = weights.len() / 2;
    let mut horizontal = vec![0.0; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut sum = 0.0;
            for (offset, &weight) in weights.iter().enumerate() {
                let sample = (x as isize + offset as isize - radius as isize)
                    .clamp(0, width as isize - 1) as usize;
                sum += plane[y * width + sample] * weight;
            }
            horizontal[y * width + x] = sum;
        }
    }

    let mut out = vec![0.0; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut sum = 0.0;
            for (offset, &weight) in weights.iter().enumerate() {
                let row = (y as isize + offset as isize - radius as isize)
                    .clamp(0, height as isize - 1) as usize;
                sum += horizontal[row * width + x] * weight;
            }
            out[y * width + x] = sum;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::SampleType;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn mean_averages_the_clamped_neighborhood_at_every_pixel() {
        let mut image = Image::zeros(3, 3, 1, SampleType::U8).unwrap();
        image.set(1, 1, 0, 255.0);
        let blurred = mean(&image, 1).unwrap();
        assert_eq!(blurred.sample_type(), SampleType::U8);
        // Corners average 4 samples, edges 6, and the center 9: 255/4, 255/6, and 255/9.
        assert_eq!(
            blurred.samples().as_u8().unwrap(),
            &[64, 43, 64, 43, 28, 43, 64, 43, 64]
        );
    }

    #[test]
    fn mean_of_a_uniform_image_is_that_value() {
        let image = Image::new(5, 4, 1, vec![10u8; 20]).unwrap();
        assert_eq!(
            mean(&image, 3).unwrap().samples().as_u8().unwrap(),
            &[10; 20]
        );
    }

    #[test]
    fn mean_keeps_floating_point_averages_exact() {
        let image = Image::new(2, 1, 1, vec![0.0f64, 1.0]).unwrap();
        let averaged = mean(&image, 1).unwrap();
        assert_eq!(averaged.samples().as_f64().unwrap(), &[0.5, 0.5]);
    }

    #[test]
    fn median_removes_an_isolated_outlier() {
        let mut image = Image::new(5, 5, 1, vec![10u8; 25]).unwrap();
        image.set(2, 2, 0, 255.0);
        let denoised = median(&image, 1).unwrap();
        assert_eq!(denoised.samples().as_u8().unwrap(), &[10; 25]);
    }

    #[test]
    fn median_of_distinct_values_picks_the_middle() {
        let image = Image::new(3, 3, 1, vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
        let filtered = median(&image, 1).unwrap();
        // Border windows hold 4 or 6 samples and take the upper median; the center holds 9.
        assert_eq!(
            filtered.samples().as_u8().unwrap(),
            &[4, 4, 5, 5, 5, 6, 7, 7, 8]
        );
    }

    #[test]
    fn gaussian_preserves_uniform_images_and_energy() {
        let uniform = Image::new(9, 9, 1, vec![100.0f64; 81]).unwrap();
        for value in gaussian(&uniform, 1.0).unwrap().samples().as_f64().unwrap() {
            assert_close(*value, 100.0);
        }

        let mut impulse = Image::zeros(9, 9, 1, SampleType::F64).unwrap();
        impulse.set(4, 4, 0, 255.0);
        let blurred = gaussian(&impulse, 1.0).unwrap();
        let samples = blurred.samples().as_f64().unwrap();
        assert_close(samples.iter().sum::<f64>(), 255.0);
        assert!(blurred.get(4, 4, 0) < 255.0);
        assert_close(blurred.get(3, 4, 0), blurred.get(5, 4, 0));
        assert_close(blurred.get(4, 3, 0), blurred.get(4, 5, 0));
        assert!(blurred.get(4, 4, 0) > blurred.get(3, 4, 0));
    }

    #[test]
    fn filters_keep_channels_independent() {
        let mut image = Image::zeros(2, 2, 3, SampleType::U8).unwrap();
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            image.set(x, y, 0, 10.0);
            image.set(x, y, 1, 20.0);
            image.set(x, y, 2, 30.0);
        }
        for filtered in [
            mean(&image, 1).unwrap(),
            median(&image, 1).unwrap(),
            gaussian(&image, 0.5).unwrap(),
        ] {
            assert_eq!(filtered.channels(), 3);
            for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                assert_eq!(filtered.get(x, y, 0), 10.0);
                assert_eq!(filtered.get(x, y, 1), 20.0);
                assert_eq!(filtered.get(x, y, 2), 30.0);
            }
        }
    }

    #[test]
    fn signed_samples_keep_their_sign() {
        let image = Image::new(3, 1, 1, vec![-30i16, 0, 30]).unwrap();
        assert_eq!(
            mean(&image, 1).unwrap().samples().as_i16().unwrap(),
            &[-15, 0, 15]
        );

        let mut noisy = Image::new(3, 3, 1, vec![-20i16; 9]).unwrap();
        noisy.set(1, 1, 0, 100.0);
        assert_eq!(
            median(&noisy, 1).unwrap().samples().as_i16().unwrap(),
            &[-20; 9]
        );
    }

    #[test]
    fn filters_accept_any_sample_type_and_dimensions() {
        let image = Image::new(1, 1, 1, vec![42u32]).unwrap();
        assert_eq!(mean(&image, 4).unwrap().get(0, 0, 0), 42.0);
        assert_eq!(median(&image, 4).unwrap().get(0, 0, 0), 42.0);
        assert_eq!(gaussian(&image, 0.1).unwrap().get(0, 0, 0), 42.0);

        let wide = Image::zeros(40, 3, 2, SampleType::U32).unwrap();
        assert_eq!(
            mean(&wide, 100).unwrap().samples().as_u32().unwrap(),
            &[0; 240]
        );
        assert_eq!(
            median(&wide, 100).unwrap().samples().as_u32().unwrap(),
            &[0; 240]
        );
    }

    #[test]
    fn rejects_invalid_parameters() {
        let image = Image::new(1, 1, 1, vec![0u8]).unwrap();
        assert_eq!(mean(&image, 0).unwrap_err(), FilterError::ZeroRadius);
        assert_eq!(median(&image, 0).unwrap_err(), FilterError::ZeroRadius);
        assert_eq!(
            gaussian(&image, 0.0).unwrap_err(),
            FilterError::InvalidSigma
        );
        assert_eq!(
            gaussian(&image, f64::NAN).unwrap_err(),
            FilterError::InvalidSigma
        );
        assert_eq!(
            gaussian(&image, f64::INFINITY).unwrap_err(),
            FilterError::InvalidSigma
        );
    }
}
