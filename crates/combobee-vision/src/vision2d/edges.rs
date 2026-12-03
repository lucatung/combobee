//! Edge detection, gradient filters, bilateral smoothing, and sharpening over [`Image`].
//!
//! Gradient and edge detectors convert multi-channel images to grayscale (BT.709) first, while
//! [`bilateral`] and [`unsharp_mask`] preserve the input image's channel count and sample type.

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;

use crate::color::{GrayscaleStandard, grayscale};
use crate::filters;
use crate::image::Image;

/// Why an edge or gradient filter could not run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EdgeError {
    InvalidParam(String),
}

impl fmt::Display for EdgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(message) => f.write_str(message),
        }
    }
}

impl Error for EdgeError {}

/// Edge-preserving bilateral filter over each channel independently.
///
/// # Errors
///
/// Fails when `radius` is zero or either sigma is not finite and positive.
pub fn bilateral(
    image: &Image,
    radius: u32,
    sigma_space: f64,
    sigma_color: f64,
) -> Result<Image, EdgeError> {
    if radius == 0 {
        return Err(EdgeError::InvalidParam(
            "bilateral radius must be at least 1".into(),
        ));
    }
    if !sigma_space.is_finite() || sigma_space <= 0.0 {
        return Err(EdgeError::InvalidParam(
            "sigma_space must be finite and greater than 0".into(),
        ));
    }
    if !sigma_color.is_finite() || sigma_color <= 0.0 {
        return Err(EdgeError::InvalidParam(
            "sigma_color must be finite and greater than 0".into(),
        ));
    }
    let width = image.width() as usize;
    let height = image.height() as usize;
    let r = (radius as usize).min(width.max(height));
    let inv_2_space = -0.5 / (sigma_space * sigma_space);
    let inv_2_color = -0.5 / (sigma_color * sigma_color);
    let side = 2 * r + 1;
    let mut spatial = vec![0.0; side * side];
    for dy in 0..side {
        let oy = dy as isize - r as isize;
        for dx in 0..side {
            let ox = dx as isize - r as isize;
            spatial[dy * side + dx] = ((ox * ox + oy * oy) as f64 * inv_2_space).exp();
        }
    }
    let planes = image
        .channel_planes()
        .into_iter()
        .map(|plane| {
            let mut out = vec![0.0; width * height];
            for y in 0..height {
                for x in 0..width {
                    let center = plane[y * width + x];
                    let mut sum = 0.0;
                    let mut weight_sum = 0.0;
                    for dy in 0..side {
                        let sy = (y as isize + dy as isize - r as isize)
                            .clamp(0, height as isize - 1)
                            as usize;
                        for dx in 0..side {
                            let sx = (x as isize + dx as isize - r as isize)
                                .clamp(0, width as isize - 1)
                                as usize;
                            let val = plane[sy * width + sx];
                            let diff = val - center;
                            let w = spatial[dy * side + dx] * (diff * diff * inv_2_color).exp();
                            sum += val * w;
                            weight_sum += w;
                        }
                    }
                    out[y * width + x] = sum / weight_sum;
                }
            }
            out
        })
        .collect();
    Ok(image.with_channel_planes(planes))
}

/// Computes Sobel gradient magnitude and orientation (in degrees `[0, 360)`) as single-channel
/// `f32` images.
///
/// # Errors
///
/// Fails if the input cannot be converted to grayscale.
pub fn sobel(image: &Image) -> Result<(Image, Image), EdgeError> {
    gradient_pair(image, [1.0, 2.0, 1.0], [-1.0, 0.0, 1.0])
}

/// Computes Scharr gradient magnitude and orientation (in degrees `[0, 360)`) as single-channel
/// `f32` images.
///
/// # Errors
///
/// Fails if the input cannot be converted to grayscale.
pub fn scharr(image: &Image) -> Result<(Image, Image), EdgeError> {
    gradient_pair(image, [3.0, 10.0, 3.0], [-1.0, 0.0, 1.0])
}

/// Computes a discrete 3×3 Laplacian response as a single-channel `f32` image.
///
/// # Errors
///
/// Fails if the input cannot be converted to grayscale.
pub fn laplacian(image: &Image, eight_connected: bool) -> Result<Image, EdgeError> {
    let gray = to_gray_plane(image)?;
    let width = image.width() as usize;
    let height = image.height() as usize;
    let mut out = vec![0.0f32; width * height];
    let sample = |x: isize, y: isize| -> f64 {
        let sx = x.clamp(0, width as isize - 1) as usize;
        let sy = y.clamp(0, height as isize - 1) as usize;
        gray[sy * width + sx]
    };
    for y in 0..height as isize {
        for x in 0..width as isize {
            let center = sample(x, y);
            let card = sample(x - 1, y) + sample(x + 1, y) + sample(x, y - 1) + sample(x, y + 1);
            let response = if eight_connected {
                let diag = sample(x - 1, y - 1)
                    + sample(x + 1, y - 1)
                    + sample(x - 1, y + 1)
                    + sample(x + 1, y + 1);
                card + diag - 8.0 * center
            } else {
                card - 4.0 * center
            };
            out[y as usize * width + x as usize] = response as f32;
        }
    }
    Ok(Image::new(image.width(), image.height(), 1, out).expect("dimensions match source image"))
}

/// Sharpens an image using unsharp masking: `src + amount * (src - gaussian(src, sigma))`.
///
/// # Errors
///
/// Fails when `sigma` is invalid or `amount` is not finite.
pub fn unsharp_mask(image: &Image, sigma: f64, amount: f64) -> Result<Image, EdgeError> {
    if !amount.is_finite() {
        return Err(EdgeError::InvalidParam(
            "unsharp mask amount must be finite".into(),
        ));
    }
    let blurred = filters::gaussian(image, sigma)
        .map_err(|error| EdgeError::InvalidParam(error.to_string()))?;
    let src_planes = image.channel_planes();
    let blur_planes = blurred.channel_planes();
    let planes = src_planes
        .into_iter()
        .zip(blur_planes)
        .map(|(src, blur)| {
            src.into_iter()
                .zip(blur)
                .map(|(s, b)| s + amount * (s - b))
                .collect()
        })
        .collect();
    Ok(image.with_channel_planes(planes))
}

/// Detects edges using the Canny pipeline: Gaussian smoothing, Sobel gradients, 4-direction
/// non-maximum suppression, and BFS hysteresis thresholding.
///
/// Returns a single-channel `u8` image where edge pixels are `255` and background is `0`.
///
/// # Errors
///
/// Fails when `sigma` is invalid or thresholds are non-finite / negative / inverted.
pub fn canny(
    image: &Image,
    sigma: f64,
    low_threshold: f64,
    high_threshold: f64,
) -> Result<Image, EdgeError> {
    if !low_threshold.is_finite()
        || !high_threshold.is_finite()
        || low_threshold < 0.0
        || high_threshold < low_threshold
    {
        return Err(EdgeError::InvalidParam(
            "Canny thresholds must be finite with 0 <= low <= high".into(),
        ));
    }
    let gray = grayscale(image, GrayscaleStandard::Bt709)
        .map_err(|error| EdgeError::InvalidParam(error.to_string()))?;
    let smoothed = filters::gaussian(&gray, sigma)
        .map_err(|error| EdgeError::InvalidParam(error.to_string()))?;
    let plane = smoothed
        .channel_planes()
        .into_iter()
        .next()
        .unwrap_or_default();
    let width = image.width() as usize;
    let height = image.height() as usize;
    let (gx, gy) = separable_gradients(&plane, width, height, [1.0, 2.0, 1.0], [-1.0, 0.0, 1.0]);

    let mut mag = vec![0.0; width * height];
    let mut angle = vec![0.0; width * height];
    for i in 0..width * height {
        mag[i] = gx[i].hypot(gy[i]);
        let mut deg = gy[i].atan2(gx[i]).to_degrees();
        if deg < 0.0 {
            deg += 180.0;
        }
        angle[i] = deg;
    }

    // 4-direction non-maximum suppression.
    let mut nms = vec![0.0; width * height];
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let idx = y * width + x;
            let m = mag[idx];
            if m < low_threshold {
                continue;
            }
            let a = angle[idx];
            let (p, q) = if !(22.5..157.5).contains(&a) {
                (mag[idx - 1], mag[idx + 1])
            } else if a < 67.5 {
                (mag[(y - 1) * width + x - 1], mag[(y + 1) * width + x + 1])
            } else if a < 112.5 {
                (mag[(y - 1) * width + x], mag[(y + 1) * width + x])
            } else {
                (mag[(y - 1) * width + x + 1], mag[(y + 1) * width + x - 1])
            };
            if m >= p && m >= q {
                nms[idx] = m;
            }
        }
    }

    // Hysteresis edge tracking via BFS from strong edges.
    let mut edges = vec![0u8; width * height];
    let mut queue = VecDeque::new();
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let idx = y * width + x;
            if nms[idx] >= high_threshold {
                edges[idx] = 255;
                queue.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = queue.pop_front() {
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && nx < width as isize && ny >= 0 && ny < height as isize {
                    let nidx = ny as usize * width + nx as usize;
                    if edges[nidx] == 0 && nms[nidx] >= low_threshold {
                        edges[nidx] = 255;
                        queue.push_back((nx as usize, ny as usize));
                    }
                }
            }
        }
    }

    Ok(Image::new(image.width(), image.height(), 1, edges).expect("dimensions match source image"))
}

pub(crate) fn separable_gradients(
    plane: &[f64],
    width: usize,
    height: usize,
    smooth: [f64; 3],
    deriv: [f64; 3],
) -> (Vec<f64>, Vec<f64>) {
    let gx = convolve_separable_3x3(plane, width, height, deriv, smooth);
    let gy = convolve_separable_3x3(plane, width, height, smooth, deriv);
    (gx, gy)
}

fn gradient_pair(
    image: &Image,
    smooth: [f64; 3],
    deriv: [f64; 3],
) -> Result<(Image, Image), EdgeError> {
    let gray = to_gray_plane(image)?;
    let width = image.width() as usize;
    let height = image.height() as usize;
    let (gx, gy) = separable_gradients(&gray, width, height, smooth, deriv);
    let mut mag = Vec::with_capacity(width * height);
    let mut ang = Vec::with_capacity(width * height);
    for i in 0..width * height {
        mag.push(gx[i].hypot(gy[i]) as f32);
        let mut deg = gy[i].atan2(gx[i]).to_degrees();
        if deg < 0.0 {
            deg += 360.0;
        }
        ang.push(deg as f32);
    }
    let mag_img =
        Image::new(image.width(), image.height(), 1, mag).expect("dimensions match source image");
    let ang_img =
        Image::new(image.width(), image.height(), 1, ang).expect("dimensions match source image");
    Ok((mag_img, ang_img))
}

fn convolve_separable_3x3(
    plane: &[f64],
    width: usize,
    height: usize,
    kx: [f64; 3],
    ky: [f64; 3],
) -> Vec<f64> {
    let mut horiz = vec![0.0; width * height];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(width - 1);
            horiz[row + x] =
                plane[row + xm1] * kx[0] + plane[row + x] * kx[1] + plane[row + xp1] * kx[2];
        }
    }
    let mut out = vec![0.0; width * height];
    for y in 0..height {
        let ym1 = y.saturating_sub(1) * width;
        let y0 = y * width;
        let yp1 = (y + 1).min(height - 1) * width;
        for x in 0..width {
            out[y0 + x] = horiz[ym1 + x] * ky[0] + horiz[y0 + x] * ky[1] + horiz[yp1 + x] * ky[2];
        }
    }
    out
}

fn to_gray_plane(image: &Image) -> Result<Vec<f64>, EdgeError> {
    let gray = grayscale(image, GrayscaleStandard::Bt709)
        .map_err(|error| EdgeError::InvalidParam(error.to_string()))?;
    Ok(gray.channel_planes().into_iter().next().unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sobel_highlights_a_vertical_step_edge() {
        let mut data = vec![0u8; 8 * 8];
        for y in 0..8 {
            for x in 4..8 {
                data[y * 8 + x] = 200;
            }
        }
        let img = Image::new(8, 8, 1, data).unwrap();
        let (mag, ang) = sobel(&img).unwrap();
        assert!(mag.get(4, 4, 0) > 400.0);
        assert_eq!(mag.get(0, 4, 0), 0.0);
        assert!(ang.get(4, 4, 0).abs() < 1.0 || (ang.get(4, 4, 0) - 360.0).abs() < 1.0);
    }

    #[test]
    fn canny_detects_the_boundary_of_a_bright_square() {
        let mut data = vec![0u8; 24 * 24];
        for y in 6..18 {
            for x in 6..18 {
                data[y * 24 + x] = 255;
            }
        }
        let img = Image::new(24, 24, 1, data).unwrap();
        let edges = canny(&img, 1.0, 50.0, 150.0).unwrap();
        let edge_count = edges
            .samples()
            .as_u8()
            .unwrap()
            .iter()
            .filter(|&&v| v == 255)
            .count();
        assert!(edge_count > 20);
        // Interior of the square should have no edges.
        assert_eq!(edges.get(12, 12, 0), 0.0);
    }

    #[test]
    fn bilateral_preserves_a_sharp_step_edge() {
        let mut data = vec![0u8; 9 * 9];
        for y in 0..9 {
            for x in 5..9 {
                data[y * 9 + x] = 200;
            }
        }
        let img = Image::new(9, 9, 1, data).unwrap();
        let out = bilateral(&img, 2, 2.0, 15.0).unwrap();
        assert!(out.get(4, 4, 0) < 5.0);
        assert!(out.get(5, 4, 0) > 195.0);
    }
}
