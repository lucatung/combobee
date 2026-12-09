//! Geometric transforms, ROI cropping, resampling, and lens undistortion over [`Image`].

use std::error::Error;
use std::fmt;

use crate::dispatch_image;
use crate::image::Image;

/// Resampling kernel used by geometric transforms.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Interpolation {
    Nearest,
    #[default]
    Bilinear,
    Bicubic,
}

/// Why a geometric transform could not run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GeometryError {
    InvalidParam(String),
    OutOfBounds(String),
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(message) | Self::OutOfBounds(message) => f.write_str(message),
        }
    }
}

impl Error for GeometryError {}

/// Extracts a rectangular region of interest `(x, y, width, height)`.
///
/// # Errors
///
/// Fails when `width` or `height` is zero or the region extends outside the image.
pub fn crop(
    image: &Image,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Result<Image, GeometryError> {
    if width == 0 || height == 0 {
        return Err(GeometryError::InvalidParam(
            "crop width and height must be at least 1".into(),
        ));
    }
    if x.saturating_add(width) > image.width() || y.saturating_add(height) > image.height() {
        return Err(GeometryError::OutOfBounds(format!(
            "crop ({x}, {y}, {width}×{height}) exceeds image size {}×{}",
            image.width(),
            image.height()
        )));
    }
    dispatch_image!(image, buf => {
        let region = buf.roi(x, y, width, height).expect("the region was checked to fit");
        Ok(region.to_buf().into())
    })
}

/// Resizes an image to `width × height` using `interpolation`.
///
/// # Errors
///
/// Fails when `width` or `height` is zero.
pub fn resize(
    image: &Image,
    width: u32,
    height: u32,
    interpolation: Interpolation,
) -> Result<Image, GeometryError> {
    if width == 0 || height == 0 {
        return Err(GeometryError::InvalidParam(
            "resize width and height must be at least 1".into(),
        ));
    }
    let src_w = image.width() as usize;
    let src_h = image.height() as usize;
    let dst_w = width as usize;
    let dst_h = height as usize;
    let sx = src_w as f64 / dst_w as f64;
    let sy = src_h as f64 / dst_h as f64;

    let planes = image.channel_planes();
    let out_planes: Vec<Vec<f64>> = planes
        .iter()
        .map(|plane| {
            let mut out = vec![0.0; dst_w * dst_h];
            for dy in 0..dst_h {
                let y = (dy as f64 + 0.5) * sy - 0.5;
                for dx in 0..dst_w {
                    let x = (dx as f64 + 0.5) * sx - 0.5;
                    out[dy * dst_w + dx] = sample_plane(plane, src_w, src_h, x, y, interpolation);
                }
            }
            out
        })
        .collect();
    Ok(
        Image::from_channel_planes(width, height, image.sample_type(), &out_planes)
            .expect("every output plane covers the output image"),
    )
}

/// Flips an image horizontally and/or vertically.
pub fn flip(image: &Image, horizontal: bool, vertical: bool) -> Image {
    if !horizontal && !vertical {
        return image.clone();
    }
    dispatch_image!(image, buf: T => {
        let channels = buf.channels() as usize;
        let mut samples: Vec<T> = Vec::with_capacity(buf.as_slice().len());
        let push = |row: &[T]| {
            if !horizontal {
                samples.extend_from_slice(row);
                return;
            }
            match channels {
                1 => push_mirrored::<T, 1>(row, &mut samples),
                2 => push_mirrored::<T, 2>(row, &mut samples),
                3 => push_mirrored::<T, 3>(row, &mut samples),
                4 => push_mirrored::<T, 4>(row, &mut samples),
                _ => row
                    .chunks_exact(channels)
                    .rev()
                    .for_each(|pixel| samples.extend_from_slice(pixel)),
            }
        };
        if vertical {
            buf.rows().rev().for_each(push);
        } else {
            buf.rows().for_each(push);
        }
        Image::new(buf.width(), buf.height(), buf.channels(), samples)
            .expect("a flip keeps the extents of its input")
    })
}

/// Rotates an image counter-clockwise around its center by `angle_deg` degrees, keeping the same
/// canvas size. Pixels mapped outside the source become zero.
///
/// # Errors
///
/// Fails when `angle_deg` is not finite.
pub fn rotate(
    image: &Image,
    angle_deg: f64,
    interpolation: Interpolation,
) -> Result<Image, GeometryError> {
    if !angle_deg.is_finite() {
        return Err(GeometryError::InvalidParam(
            "rotation angle must be finite".into(),
        ));
    }
    let rad = angle_deg.to_radians();
    let cos = rad.cos();
    let sin = rad.sin();
    let cx = (image.width() as f64 - 1.0) * 0.5;
    let cy = (image.height() as f64 - 1.0) * 0.5;
    // In image coordinates (x right, y down), counter-clockwise forward rotation is
    // x' - cx = (x - cx)*cos + (y - cy)*sin, y' - cy = -(x - cx)*sin + (y - cy)*cos.
    // Its inverse mapping from destination (dx, dy) to source (sx, sy) is:
    // sx = dx*cos - dy*sin + tx, sy = dx*sin + dy*cos + ty.
    let tx = cx - cos * cx + sin * cy;
    let ty = cy - sin * cx - cos * cy;
    affine_inverse(
        image,
        [cos, -sin, tx, sin, cos, ty],
        image.width(),
        image.height(),
        interpolation,
    )
}

/// Warps `image` using a 2×3 forward affine matrix `[a, b, tx, c, d, ty]` (`x' = a*x + b*y + tx`,
/// `y' = c*x + d*y + ty`) into an output of `width × height`.
///
/// # Errors
///
/// Fails when the matrix is singular or non-finite, or `width`/`height` is zero.
pub fn affine(
    image: &Image,
    matrix: [f64; 6],
    width: u32,
    height: u32,
    interpolation: Interpolation,
) -> Result<Image, GeometryError> {
    if width == 0 || height == 0 {
        return Err(GeometryError::InvalidParam(
            "output width and height must be at least 1".into(),
        ));
    }
    if !matrix.iter().all(|v| v.is_finite()) {
        return Err(GeometryError::InvalidParam(
            "affine matrix entries must be finite".into(),
        ));
    }
    let [a, b, tx, c, d, ty] = matrix;
    let det = a * d - b * c;
    if det.abs() < 1e-12 {
        return Err(GeometryError::InvalidParam(
            "affine matrix is singular".into(),
        ));
    }
    let inv_det = 1.0 / det;
    let ia = d * inv_det;
    let ib = -b * inv_det;
    let ic = -c * inv_det;
    let id = a * inv_det;
    let itx = -(ia * tx + ib * ty);
    let ity = -(ic * tx + id * ty);
    affine_inverse(
        image,
        [ia, ib, itx, ic, id, ity],
        width,
        height,
        interpolation,
    )
}

/// Rigidly aligns a detected object pose `(src_x, src_y, src_angle_deg)` in `image` to a
/// canonical reference pose `(ref_x, ref_y, ref_angle_deg)` in an output canvas of
/// `width × height`.
///
/// Angles follow the same image-coordinate clockwise convention as
/// [`ShapeTemplate`](crate::template_match::ShapeTemplate): a feature offset `(dx, dy)` in the
/// reference frame maps to `(src_x + dx*cos(δ) - dy*sin(δ), src_y + dx*sin(δ) + dy*cos(δ))` in
/// the source image, where `δ = src_angle_deg - ref_angle_deg`.
///
/// # Errors
///
/// Fails when `width` or `height` is zero or any pose coordinate or angle is non-finite.
#[allow(clippy::too_many_arguments)]
pub fn align_rigid(
    image: &Image,
    src_x: f64,
    src_y: f64,
    src_angle_deg: f64,
    ref_x: f64,
    ref_y: f64,
    ref_angle_deg: f64,
    width: u32,
    height: u32,
    interpolation: Interpolation,
) -> Result<Image, GeometryError> {
    if width == 0 || height == 0 {
        return Err(GeometryError::InvalidParam(
            "output width and height must be at least 1".into(),
        ));
    }
    if ![src_x, src_y, src_angle_deg, ref_x, ref_y, ref_angle_deg]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(GeometryError::InvalidParam(
            "alignment pose values must be finite".into(),
        ));
    }
    let delta = (src_angle_deg - ref_angle_deg).to_radians();
    let cos = delta.cos();
    let sin = delta.sin();
    // Inverse mapping from destination (px, py) to source (sx, sy):
    // sx = src_x + (px - ref_x)*cos - (py - ref_y)*sin
    // sy = src_y + (px - ref_x)*sin + (py - ref_y)*cos
    let itx = src_x - ref_x * cos + ref_y * sin;
    let ity = src_y - ref_x * sin - ref_y * cos;
    affine_inverse(
        image,
        [cos, -sin, itx, sin, cos, ity],
        width,
        height,
        interpolation,
    )
}

/// Removes radial (`k1`, `k2`) and tangential (`p1`, `p2`) lens distortion using the
/// Brown-Conrady camera model with bilinear resampling.
///
/// # Errors
///
/// Fails when `fx` or `fy` is non-positive or any parameter is non-finite.
#[allow(clippy::too_many_arguments)]
pub fn undistort(
    image: &Image,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    k1: f64,
    k2: f64,
    p1: f64,
    p2: f64,
) -> Result<Image, GeometryError> {
    if ![fx, fy, cx, cy, k1, k2, p1, p2]
        .iter()
        .all(|v| v.is_finite())
        || fx <= 0.0
        || fy <= 0.0
    {
        return Err(GeometryError::InvalidParam(
            "camera intrinsics must be finite with fx > 0 and fy > 0".into(),
        ));
    }
    let w = image.width() as usize;
    let h = image.height() as usize;
    let planes = image.channel_planes();
    let out_planes: Vec<Vec<f64>> = planes
        .iter()
        .map(|plane| {
            let mut out = vec![0.0; w * h];
            for v in 0..h {
                let y = (v as f64 - cy) / fy;
                for u in 0..w {
                    let x = (u as f64 - cx) / fx;
                    let r2 = x * x + y * y;
                    let radial = 1.0 + k1 * r2 + k2 * r2 * r2;
                    let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
                    let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
                    let su = fx * xd + cx;
                    let sv = fy * yd + cy;
                    if su >= 0.0 && su <= (w - 1) as f64 && sv >= 0.0 && sv <= (h - 1) as f64 {
                        out[v * w + u] = sample_plane(plane, w, h, su, sv, Interpolation::Bilinear);
                    }
                }
            }
            out
        })
        .collect();
    Ok(Image::from_channel_planes(
        image.width(),
        image.height(),
        image.sample_type(),
        &out_planes,
    )
    .expect("every output plane covers the output image"))
}

/// Appends the pixels of `row`, `N` samples each, in reverse order. Knowing the pixel size at
/// compile time turns each pixel copy into a few moves instead of a `memcpy` call.
fn push_mirrored<T: Copy, const N: usize>(row: &[T], out: &mut Vec<T>) {
    out.extend(row.as_chunks::<N>().0.iter().rev().flatten());
}

fn affine_inverse(
    image: &Image,
    inv: [f64; 6],
    width: u32,
    height: u32,
    interpolation: Interpolation,
) -> Result<Image, GeometryError> {
    let src_w = image.width() as usize;
    let src_h = image.height() as usize;
    let dst_w = width as usize;
    let dst_h = height as usize;
    let [ia, ib, itx, ic, id, ity] = inv;
    let planes = image.channel_planes();
    let out_planes: Vec<Vec<f64>> = planes
        .iter()
        .map(|plane| {
            let mut out = vec![0.0; dst_w * dst_h];
            for dy in 0..dst_h {
                let y = dy as f64;
                for dx in 0..dst_w {
                    let x = dx as f64;
                    let sx = ia * x + ib * y + itx;
                    let sy = ic * x + id * y + ity;
                    if sx >= 0.0
                        && sx <= (src_w - 1) as f64
                        && sy >= 0.0
                        && sy <= (src_h - 1) as f64
                    {
                        out[dy * dst_w + dx] =
                            sample_plane(plane, src_w, src_h, sx, sy, interpolation);
                    }
                }
            }
            out
        })
        .collect();
    Ok(
        Image::from_channel_planes(width, height, image.sample_type(), &out_planes)
            .expect("every output plane covers the output image"),
    )
}

fn sample_plane(
    plane: &[f64],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    interp: Interpolation,
) -> f64 {
    let at = |ix: isize, iy: isize| -> f64 {
        let cx = ix.clamp(0, width as isize - 1) as usize;
        let cy = iy.clamp(0, height as isize - 1) as usize;
        plane[cy * width + cx]
    };
    match interp {
        Interpolation::Nearest => at(x.round() as isize, y.round() as isize),
        Interpolation::Bilinear => {
            let x0 = x.floor() as isize;
            let y0 = y.floor() as isize;
            let fx = x - x0 as f64;
            let fy = y - y0 as f64;
            let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
            let bot = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
            top * (1.0 - fy) + bot * fy
        }
        Interpolation::Bicubic => {
            let x0 = x.floor() as isize;
            let y0 = y.floor() as isize;
            let fx = x - x0 as f64;
            let fy = y - y0 as f64;
            let mut sum = 0.0;
            for j in -1..=2 {
                let wy = catmull_rom(fy - j as f64);
                let mut row = 0.0;
                for i in -1..=2 {
                    row += at(x0 + i, y0 + j) * catmull_rom(fx - i as f64);
                }
                sum += row * wy;
            }
            sum
        }
    }
}

fn catmull_rom(t: f64) -> f64 {
    let a = t.abs();
    if a <= 1.0 {
        1.5 * a * a * a - 2.5 * a * a + 1.0
    } else if a < 2.0 {
        -0.5 * a * a * a + 2.5 * a * a - 4.0 * a + 2.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_and_flip_preserve_expected_pixels() {
        let img = Image::new(4, 2, 1, vec![1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let cropped = crop(&img, 1, 0, 2, 2).unwrap();
        assert_eq!(cropped.as_slice::<u8>().unwrap(), &[2, 3, 6, 7]);
        let flipped = flip(&cropped, true, true);
        assert_eq!(flipped.as_slice::<u8>().unwrap(), &[7, 6, 3, 2]);
    }

    #[test]
    fn horizontal_flip_keeps_channels_of_each_pixel_together() {
        for channels in [3u32, 5] {
            let samples: Vec<u16> = (0..2 * channels as u16).collect();
            let img = Image::new(2, 1, channels, samples.clone()).unwrap();
            let (left, right) = samples.split_at(channels as usize);
            let flipped = flip(&img, true, false);
            assert_eq!(flipped.as_slice::<u16>().unwrap(), [right, left].concat());
        }
    }

    #[test]
    fn resize_scales_uniform_image_cleanly() {
        let img = Image::new(4, 4, 1, vec![120u8; 16]).unwrap();
        for interp in [
            Interpolation::Nearest,
            Interpolation::Bilinear,
            Interpolation::Bicubic,
        ] {
            let out = resize(&img, 10, 6, interp).unwrap();
            assert_eq!((out.width(), out.height()), (10, 6));
            assert!(out.as_slice::<u8>().unwrap().iter().all(|&v| v == 120));
        }
    }

    #[test]
    fn rotate_90_moves_right_side_to_top_counter_clockwise() {
        // 3x3 image with a bright pixel on the right-center (x=2, y=1).
        let mut data = vec![0u8; 9];
        data[5] = 255;
        let img = Image::new(3, 3, 1, data).unwrap();
        let rotated = rotate(&img, 90.0, Interpolation::Nearest).unwrap();
        // 90° CCW around center (1, 1) maps (2, 1) -> (1, 0).
        assert_eq!(rotated.get(1, 0, 0), 255.0);
        assert_eq!(rotated.get(1, 2, 0), 0.0);
    }

    #[test]
    fn zero_distortion_undistort_is_identity() {
        let data: Vec<u8> = (0..64).map(|i| (i * 3) as u8).collect();
        let img = Image::new(8, 8, 1, data).unwrap();
        let out = undistort(&img, 500.0, 500.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0).unwrap();
        assert_eq!(out, img);
    }

    #[test]
    fn align_rigid_restores_translated_and_rotated_object_to_reference_pose() {
        // Place an L-shaped marker centered at (12, 10) rotated +90° clockwise in image coords:
        // Reference feature (+2, 0) lands at (12, 12); center (0, 0) is at (12, 10).
        let mut img = Image::zeros(24, 24, 1, crate::image::SampleType::U8).unwrap();
        img.set(12, 10, 0, 200.0);
        img.set(12, 12, 0, 255.0);

        let aligned = align_rigid(
            &img,
            12.0,
            10.0,
            90.0,
            6.0,
            6.0,
            0.0,
            13,
            13,
            Interpolation::Nearest,
        )
        .unwrap();

        assert_eq!(aligned.get(6, 6, 0), 200.0);
        assert_eq!(aligned.get(8, 6, 0), 255.0);
    }
}
