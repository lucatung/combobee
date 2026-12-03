//! Binary and grayscale morphological operations over [`Image`].
//!
//! Rectangular (`Box`) structuring elements use separable 1D monotonic-deque sliding min/max so
//! runtime is `O(1)` amortized per pixel regardless of radius. `Cross` and `Disk` elements use a
//! precomputed offset list.

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;

use crate::image::Image;

/// The shape of a morphological structuring element.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum StructuringElement {
    #[default]
    Box,
    Cross,
    Disk,
}

/// Why a morphological operation could not run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MorphError {
    ZeroRadius,
}

impl fmt::Display for MorphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroRadius => write!(f, "morphology radius must be at least 1"),
        }
    }
}

impl Error for MorphError {}

/// Morphological erosion (local minimum over the structuring element).
///
/// # Errors
///
/// Fails with [`MorphError::ZeroRadius`] when `radius` is zero.
pub fn erode(image: &Image, radius: u32, shape: StructuringElement) -> Result<Image, MorphError> {
    morph_extrema(image, radius, shape, false)
}

/// Morphological dilation (local maximum over the structuring element).
///
/// # Errors
///
/// Fails with [`MorphError::ZeroRadius`] when `radius` is zero.
pub fn dilate(image: &Image, radius: u32, shape: StructuringElement) -> Result<Image, MorphError> {
    morph_extrema(image, radius, shape, true)
}

/// Morphological opening (`dilate(erode(image))`), which removes small bright features.
pub fn open(image: &Image, radius: u32, shape: StructuringElement) -> Result<Image, MorphError> {
    let eroded = erode(image, radius, shape)?;
    dilate(&eroded, radius, shape)
}

/// Morphological closing (`erode(dilate(image))`), which fills small dark holes.
pub fn close(image: &Image, radius: u32, shape: StructuringElement) -> Result<Image, MorphError> {
    let dilated = dilate(image, radius, shape)?;
    erode(&dilated, radius, shape)
}

/// Morphological gradient (`dilate(image) - erode(image)`).
pub fn gradient(
    image: &Image,
    radius: u32,
    shape: StructuringElement,
) -> Result<Image, MorphError> {
    let d = dilate(image, radius, shape)?;
    let e = erode(image, radius, shape)?;
    Ok(subtract_planes(image, &d, &e))
}

/// White top-hat (`image - open(image)`), isolating bright features smaller than the element.
pub fn top_hat(image: &Image, radius: u32, shape: StructuringElement) -> Result<Image, MorphError> {
    let opened = open(image, radius, shape)?;
    Ok(subtract_planes(image, image, &opened))
}

/// Black hat (`close(image) - image`), isolating dark features smaller than the element.
pub fn black_hat(
    image: &Image,
    radius: u32,
    shape: StructuringElement,
) -> Result<Image, MorphError> {
    let closed = close(image, radius, shape)?;
    Ok(subtract_planes(image, &closed, image))
}

fn subtract_planes(template: &Image, a: &Image, b: &Image) -> Image {
    let planes = a
        .channel_planes()
        .into_iter()
        .zip(b.channel_planes())
        .map(|(pa, pb)| pa.into_iter().zip(pb).map(|(x, y)| x - y).collect())
        .collect();
    template.with_channel_planes(planes)
}

fn morph_extrema(
    image: &Image,
    radius: u32,
    shape: StructuringElement,
    is_max: bool,
) -> Result<Image, MorphError> {
    if radius == 0 {
        return Err(MorphError::ZeroRadius);
    }
    let width = image.width() as usize;
    let height = image.height() as usize;
    let r = (radius as usize).min(width.max(height));
    let planes = match shape {
        StructuringElement::Box => image
            .channel_planes()
            .into_iter()
            .map(|plane| separable_box_extrema(&plane, width, height, r, is_max))
            .collect(),
        StructuringElement::Cross | StructuringElement::Disk => {
            let offsets = element_offsets(r as isize, shape);
            image
                .channel_planes()
                .into_iter()
                .map(|plane| offset_extrema(&plane, width, height, &offsets, is_max))
                .collect()
        }
    };
    Ok(image.with_channel_planes(planes))
}

fn element_offsets(radius: isize, shape: StructuringElement) -> Vec<(isize, isize)> {
    let mut offsets = Vec::new();
    let r2 = radius * radius;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let include = match shape {
                StructuringElement::Box => true,
                StructuringElement::Cross => dx == 0 || dy == 0,
                StructuringElement::Disk => dx * dx + dy * dy <= r2,
            };
            if include {
                offsets.push((dx, dy));
            }
        }
    }
    offsets
}

fn offset_extrema(
    plane: &[f64],
    width: usize,
    height: usize,
    offsets: &[(isize, isize)],
    is_max: bool,
) -> Vec<f64> {
    let mut out = vec![0.0; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut best = if is_max {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            for &(dx, dy) in offsets {
                let sx = (x as isize + dx).clamp(0, width as isize - 1) as usize;
                let sy = (y as isize + dy).clamp(0, height as isize - 1) as usize;
                let v = plane[sy * width + sx];
                if (is_max && v > best) || (!is_max && v < best) {
                    best = v;
                }
            }
            out[y * width + x] = best;
        }
    }
    out
}

/// Separable 1D monotonic-deque sliding min/max (O(1) amortized per sample).
fn separable_box_extrema(
    plane: &[f64],
    width: usize,
    height: usize,
    radius: usize,
    is_max: bool,
) -> Vec<f64> {
    let mut horiz = vec![0.0; width * height];
    let mut deque: VecDeque<(usize, f64)> = VecDeque::with_capacity(2 * radius + 2);
    let mut line = Vec::with_capacity(width.max(height));

    for y in 0..height {
        let row = &plane[y * width..(y + 1) * width];
        sliding_1d(
            row,
            radius,
            is_max,
            &mut deque,
            &mut horiz[y * width..(y + 1) * width],
        );
    }

    let mut out = vec![0.0; width * height];
    let mut col_out = vec![0.0; height];
    for x in 0..width {
        line.clear();
        for y in 0..height {
            line.push(horiz[y * width + x]);
        }
        sliding_1d(&line, radius, is_max, &mut deque, &mut col_out);
        for y in 0..height {
            out[y * width + x] = col_out[y];
        }
    }
    out
}

fn sliding_1d(
    input: &[f64],
    radius: usize,
    is_max: bool,
    deque: &mut VecDeque<(usize, f64)>,
    output: &mut [f64],
) {
    let n = input.len();
    deque.clear();
    let initial_end = radius.min(n - 1);
    for (i, &v) in input.iter().enumerate().take(initial_end + 1) {
        push_mono(deque, i, v, is_max);
    }
    for (i, slot) in output.iter_mut().enumerate() {
        let right = i + radius;
        if right > initial_end && right < n {
            push_mono(deque, right, input[right], is_max);
        }
        let left = i.saturating_sub(radius);
        while let Some(&(idx, _)) = deque.front() {
            if idx < left {
                deque.pop_front();
            } else {
                break;
            }
        }
        *slot = deque.front().expect("window is non-empty").1;
    }
}

fn push_mono(deque: &mut VecDeque<(usize, f64)>, idx: usize, val: f64, is_max: bool) {
    while let Some(&(_, back)) = deque.back() {
        if (is_max && back <= val) || (!is_max && back >= val) {
            deque.pop_back();
        } else {
            break;
        }
    }
    deque.push_back((idx, val));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_removes_isolated_speckle_and_preserves_large_block() {
        let mut data = vec![0u8; 11 * 11];
        data[11 + 1] = 255; // 1px noise
        for y in 4..9 {
            for x in 4..9 {
                data[y * 11 + x] = 255;
            }
        }
        let img = Image::new(11, 11, 1, data).unwrap();
        let opened = open(&img, 1, StructuringElement::Box).unwrap();
        assert_eq!(opened.get(1, 1, 0), 0.0);
        assert_eq!(opened.get(6, 6, 0), 255.0);
    }

    #[test]
    fn close_fills_single_pixel_hole() {
        let mut data = vec![255u8; 7 * 7];
        data[3 * 7 + 3] = 0;
        let img = Image::new(7, 7, 1, data).unwrap();
        let closed = close(&img, 1, StructuringElement::Cross).unwrap();
        assert_eq!(closed.get(3, 3, 0), 255.0);
    }
}
