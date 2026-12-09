//! Shape-based quantized gradient template matching (LINE-2D style).
//!
//! Learns sparse quantized gradient orientation keypoints from a template image and matches them
//! against a target image over an optional rotation range. Gradient orientations in `[0, 360)` are
//! quantized into 16 directional bins stored as a `u16` bitmask, spread spatially by bitwise OR
//! across a configurable neighborhood, and scored with a cosine-similarity lookup table.

use std::error::Error;
use std::fmt;

use crate::color::{GrayscaleStandard, grayscale};
use crate::edges::separable_gradients;
use crate::filters;
use crate::image::Image;

const NUM_BINS: usize = 16;

/// One learned gradient feature relative to the template center.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeFeature {
    pub dx: f64,
    pub dy: f64,
    /// Quantized orientation bin in `0..16`.
    pub bin: u8,
}

/// Parameters controlling template learning and matching.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchParams {
    /// Minimum Sobel gradient magnitude to accept an edge pixel.
    pub grad_threshold: f64,
    /// Neighborhood radius used to spread quantized orientations in the target image.
    pub spread_radius: u32,
    /// Maximum number of edge keypoints retained from the template.
    pub max_features: usize,
    /// Minimum rotation angle in degrees.
    pub angle_min_deg: f64,
    /// Maximum rotation angle in degrees.
    pub angle_max_deg: f64,
    /// Rotation step in degrees.
    pub angle_step_deg: f64,
    /// Minimum match score in `[0.0, 1.0]`.
    pub min_score: f64,
    /// Maximum number of detections to return after non-maximum suppression.
    pub max_matches: usize,
    /// Ignore gradient polarity (`|cos|` instead of `cos`).
    pub ignore_polarity: bool,
}

impl Default for MatchParams {
    fn default() -> Self {
        Self {
            grad_threshold: 30.0,
            spread_radius: 2,
            max_features: 128,
            angle_min_deg: 0.0,
            angle_max_deg: 0.0,
            angle_step_deg: 5.0,
            min_score: 0.65,
            max_matches: 10,
            ignore_polarity: true,
        }
    }
}

/// A detected instance of a [`ShapeTemplate`] in a search image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeMatch {
    /// Center X coordinate in the search image.
    pub center_x: f64,
    /// Center Y coordinate in the search image.
    pub center_y: f64,
    /// Matched rotation angle in degrees.
    pub angle_deg: f64,
    /// Normalized similarity score in `[0.0, 1.0]`.
    pub score: f64,
}

/// Why template learning or matching failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MatchError {
    InvalidParam(String),
    NoFeatures,
}

impl fmt::Display for MatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(message) => f.write_str(message),
            Self::NoFeatures => write!(f, "template contains no gradient features above threshold"),
        }
    }
}

impl Error for MatchError {}

/// A learned shape template composed of quantized gradient keypoints.
#[derive(Clone, Debug)]
pub struct ShapeTemplate {
    width: u32,
    height: u32,
    features: Vec<ShapeFeature>,
    orientations: Vec<f64>,
}

impl ShapeTemplate {
    /// Extracts quantized gradient keypoints from `template` after Gaussian smoothing and
    /// 4-direction non-maximum suppression.
    ///
    /// # Errors
    ///
    /// Fails when `grad_threshold` is invalid, `max_features == 0`, or no edge pixels exceed
    /// `grad_threshold`.
    pub fn learn(
        template: &Image,
        grad_threshold: f64,
        max_features: usize,
    ) -> Result<Self, MatchError> {
        if !grad_threshold.is_finite() || grad_threshold <= 0.0 {
            return Err(MatchError::InvalidParam(
                "grad_threshold must be finite and greater than 0".into(),
            ));
        }
        if max_features == 0 {
            return Err(MatchError::InvalidParam(
                "max_features must be at least 1".into(),
            ));
        }
        let (mag, ori) = extract_gradients(template)?;
        let w = template.width() as usize;
        let h = template.height() as usize;
        let cx = (w as f64 - 1.0) * 0.5;
        let cy = (h as f64 - 1.0) * 0.5;

        let mut candidates: Vec<(f64, ShapeFeature, f64)> = Vec::new();
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let idx = y * w + x;
                let m = mag[idx];
                if m < grad_threshold {
                    continue;
                }
                let a = ori[idx] % 180.0;
                let (p, q) = if !(22.5..157.5).contains(&a) {
                    (mag[idx - 1], mag[idx + 1])
                } else if a < 67.5 {
                    (mag[(y - 1) * w + x - 1], mag[(y + 1) * w + x + 1])
                } else if a < 112.5 {
                    (mag[(y - 1) * w + x], mag[(y + 1) * w + x])
                } else {
                    (mag[(y - 1) * w + x + 1], mag[(y + 1) * w + x - 1])
                };
                if m >= p && m >= q {
                    candidates.push((
                        m,
                        ShapeFeature {
                            dx: x as f64 - cx,
                            dy: y as f64 - cy,
                            bin: quantize_angle(ori[idx]),
                        },
                        ori[idx],
                    ));
                }
            }
        }
        if candidates.is_empty() {
            return Err(MatchError::NoFeatures);
        }

        // Keep the strongest features, spatially thinned so keypoints cover the whole template.
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        let selected: Vec<(ShapeFeature, f64)> = if candidates.len() <= max_features {
            candidates.into_iter().map(|(_, f, o)| (f, o)).collect()
        } else {
            let min_dist = ((candidates.len() as f64 / max_features as f64).sqrt()).max(1.0);
            let min_dist2 = min_dist * min_dist;
            let mut chosen = Vec::with_capacity(max_features);
            let mut deferred = Vec::new();
            for (_, feature, orientation) in candidates {
                let feat = (feature, orientation);
                let too_close = chosen.iter().any(|(c, _): &(ShapeFeature, f64)| {
                    let dx = c.dx - feat.0.dx;
                    let dy = c.dy - feat.0.dy;
                    dx * dx + dy * dy < min_dist2
                });
                if !too_close {
                    chosen.push(feat);
                    if chosen.len() == max_features {
                        break;
                    }
                } else {
                    deferred.push(feat);
                }
            }
            if chosen.len() < max_features {
                chosen.extend(deferred.into_iter().take(max_features - chosen.len()));
            }
            chosen
        };
        let (features, orientations) = selected.into_iter().unzip();

        Ok(Self {
            width: template.width(),
            height: template.height(),
            features,
            orientations,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn features(&self) -> &[ShapeFeature] {
        &self.features
    }

    /// Searches `target` for instances of this template under `params`, then refines retained
    /// candidates to subpixel positions and sub-step angles. Matches are sorted by descending
    /// score after spatial non-maximum suppression.
    ///
    /// # Errors
    ///
    /// Fails when `params` contains invalid thresholds or angle step.
    pub fn match_image(
        &self,
        target: &Image,
        params: MatchParams,
    ) -> Result<Vec<ShapeMatch>, MatchError> {
        validate_params(&params)?;
        if params.max_matches == 0 {
            return Ok(Vec::new());
        }
        let w = target.width() as usize;
        let h = target.height() as usize;
        let (mag, ori) = extract_gradients(target)?;

        let mut quantized = vec![0u16; w * h];
        for i in 0..w * h {
            if mag[i] >= params.grad_threshold {
                quantized[i] = 1u16 << quantize_angle(ori[i]);
            }
        }
        let spread = spread_orientations(&quantized, w, h, params.spread_radius as usize);

        // Precompute similarity LUT: sim_lut[bin][bit] = similarity between template bin and target bit.
        let mut cos_table = [[0.0f32; NUM_BINS]; NUM_BINS];
        for (b, row) in cos_table.iter_mut().enumerate() {
            for (k, cell) in row.iter_mut().enumerate() {
                let diff = (b as f64 - k as f64) * (2.0 * std::f64::consts::PI / NUM_BINS as f64);
                let c = diff.cos();
                *cell = if params.ignore_polarity {
                    c.abs() as f32
                } else {
                    c.max(0.0) as f32
                };
            }
        }

        // Precompute 16 response maps (one per template bin): combine spread response (0.85) with
        // exact unspread response (0.15) so plateaus around the true center peak cleanly at the
        // exact aligned position.
        let mut response_maps = vec![vec![0.0f32; w * h]; NUM_BINS];
        for i in 0..w * h {
            let spread_mask = spread[i];
            if spread_mask == 0 {
                continue;
            }
            let exact_mask = quantized[i];
            for bin in 0..NUM_BINS {
                let spread_best = max_mask_similarity(spread_mask, &cos_table[bin]);
                let exact_best = if exact_mask != 0 {
                    max_mask_similarity(exact_mask, &cos_table[bin])
                } else {
                    0.0
                };
                response_maps[bin][i] = 0.85 * spread_best + 0.15 * exact_best;
            }
        }

        let mut angles = Vec::new();
        let mut a = params.angle_min_deg;
        while a <= params.angle_max_deg + 1e-9 {
            angles.push(a);
            if params.angle_min_deg == params.angle_max_deg {
                break;
            }
            a += params.angle_step_deg;
        }

        let inv_n = 1.0 / self.features.len() as f32;
        let min_score = params.min_score as f32;
        let mut raw_matches = Vec::new();

        for angle_deg in angles {
            let rad = angle_deg.to_radians();
            let cos = rad.cos();
            let sin = rad.sin();
            let bin_shift = ((angle_deg / 360.0) * NUM_BINS as f64).round() as isize;

            let mut rotated: Vec<(isize, isize, usize)> = Vec::with_capacity(self.features.len());
            let (mut min_dx, mut max_dx) = (isize::MAX, isize::MIN);
            let (mut min_dy, mut max_dy) = (isize::MAX, isize::MIN);
            for f in &self.features {
                let rdx = (f.dx * cos - f.dy * sin).round() as isize;
                let rdy = (f.dx * sin + f.dy * cos).round() as isize;
                let rbin = (f.bin as isize + bin_shift).rem_euclid(NUM_BINS as isize) as usize;
                min_dx = min_dx.min(rdx);
                max_dx = max_dx.max(rdx);
                min_dy = min_dy.min(rdy);
                max_dy = max_dy.max(rdy);
                rotated.push((rdx, rdy, rbin));
            }

            let y_start = (-min_dy).max(0) as usize;
            let y_end = (h as isize - 1 - max_dy).min(h as isize - 1);
            let x_start = (-min_dx).max(0) as usize;
            let x_end = (w as isize - 1 - max_dx).min(w as isize - 1);
            if y_end < y_start as isize || x_end < x_start as isize {
                continue;
            }

            for cy in y_start..=y_end as usize {
                for cx in x_start..=x_end as usize {
                    let mut sum = 0.0f32;
                    for &(rdx, rdy, rbin) in &rotated {
                        let px = (cx as isize + rdx) as usize;
                        let py = (cy as isize + rdy) as usize;
                        sum += response_maps[rbin][py * w + px];
                    }
                    let score = sum * inv_n;
                    if score >= min_score {
                        raw_matches.push(ShapeMatch {
                            center_x: cx as f64,
                            center_y: cy as f64,
                            angle_deg,
                            score: score as f64,
                        });
                    }
                }
            }
        }

        // Spatial non-maximum suppression.
        raw_matches.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut kept =
            suppress_overlapping(raw_matches, self.width, self.height, params.max_matches);
        drop(response_maps);
        let mut gradient_x = Vec::with_capacity(w * h);
        let mut gradient_y = Vec::with_capacity(w * h);
        for (&magnitude, &orientation) in mag.iter().zip(&ori) {
            let (sin, cos) = orientation.to_radians().sin_cos();
            gradient_x.push(magnitude * cos);
            gradient_y.push(magnitude * sin);
        }
        for candidate in &mut kept {
            *candidate = refine_match(self, *candidate, &gradient_x, &gradient_y, w, h, params);
        }
        kept.retain(|candidate| candidate.score >= params.min_score);
        kept.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(suppress_overlapping(
            kept,
            self.width,
            self.height,
            params.max_matches,
        ))
    }
}

/// Convenience helper: learns a [`ShapeTemplate`] from `template` and matches it in `target`.
pub fn match_shape(
    target: &Image,
    template: &Image,
    params: MatchParams,
) -> Result<Vec<ShapeMatch>, MatchError> {
    let model = ShapeTemplate::learn(template, params.grad_threshold, params.max_features)?;
    model.match_image(target, params)
}

fn validate_params(params: &MatchParams) -> Result<(), MatchError> {
    if !params.grad_threshold.is_finite() || params.grad_threshold <= 0.0 {
        return Err(MatchError::InvalidParam(
            "grad_threshold must be finite and greater than 0".into(),
        ));
    }
    if !params.min_score.is_finite() || !(0.0..=1.0).contains(&params.min_score) {
        return Err(MatchError::InvalidParam(
            "min_score must be in [0.0, 1.0]".into(),
        ));
    }
    if !params.angle_min_deg.is_finite()
        || !params.angle_max_deg.is_finite()
        || params.angle_min_deg > params.angle_max_deg
    {
        return Err(MatchError::InvalidParam(
            "angle range must be finite with angle_min <= angle_max".into(),
        ));
    }
    if params.angle_min_deg < params.angle_max_deg
        && (!params.angle_step_deg.is_finite() || params.angle_step_deg <= 0.0)
    {
        return Err(MatchError::InvalidParam(
            "angle_step_deg must be finite and greater than 0".into(),
        ));
    }
    Ok(())
}

fn template_match_overlap(width: u32, height: u32, first: ShapeMatch, second: ShapeMatch) -> f64 {
    let first = match_bounds(width, height, first);
    let second = match_bounds(width, height, second);
    let overlap_width = (first[2].min(second[2]) - first[0].max(second[0])).max(0.0);
    let overlap_height = (first[3].min(second[3]) - first[1].max(second[1])).max(0.0);
    let intersection = overlap_width * overlap_height;
    let first_area = (first[2] - first[0]) * (first[3] - first[1]);
    let second_area = (second[2] - second[0]) * (second[3] - second[1]);
    intersection / first_area.min(second_area)
}

fn suppress_overlapping(
    matches: impl IntoIterator<Item = ShapeMatch>,
    width: u32,
    height: u32,
    max_matches: usize,
) -> Vec<ShapeMatch> {
    let mut kept = Vec::new();
    if max_matches == 0 {
        return kept;
    }
    for candidate in matches {
        let overlaps = kept
            .iter()
            .any(|other| template_match_overlap(width, height, *other, candidate) >= 0.25);
        if !overlaps {
            kept.push(candidate);
            if kept.len() >= max_matches {
                break;
            }
        }
    }
    kept
}

fn match_bounds(width: u32, height: u32, candidate: ShapeMatch) -> [f64; 4] {
    let (sin, cos) = candidate.angle_deg.to_radians().sin_cos();
    let half_width = (width as f64 * cos.abs() + height as f64 * sin.abs()) * 0.5;
    let half_height = (width as f64 * sin.abs() + height as f64 * cos.abs()) * 0.5;
    [
        candidate.center_x - half_width,
        candidate.center_y - half_height,
        candidate.center_x + half_width,
        candidate.center_y + half_height,
    ]
}

fn refine_match(
    template: &ShapeTemplate,
    candidate: ShapeMatch,
    gradient_x: &[f64],
    gradient_y: &[f64],
    width: usize,
    height: usize,
    params: MatchParams,
) -> ShapeMatch {
    let angle_radius = params.angle_step_deg.max(0.0);
    let angle_min = params.angle_min_deg.max(candidate.angle_deg - angle_radius);
    let angle_max = params.angle_max_deg.min(candidate.angle_deg + angle_radius);
    let x_min = (candidate.center_x - 2.0).max(0.0);
    let x_max = (candidate.center_x + 2.0).min((width - 1) as f64);
    let y_min = (candidate.center_y - 2.0).max(0.0);
    let y_max = (candidate.center_y + 2.0).min((height - 1) as f64);
    let score = |x, y, angle| {
        pose_score(
            (&template.features, &template.orientations),
            x,
            y,
            angle,
            (gradient_x, gradient_y),
            (width, height),
            params,
        )
    };
    let (mut x, mut y, mut angle_deg) =
        (candidate.center_x, candidate.center_y, candidate.angle_deg);
    let mut steps = [1.0, 1.0, angle_radius];
    for _ in 0..7 {
        let (mut best_pose, mut best_score) = ((x, y, angle_deg), score(x, y, angle_deg));
        for x_offset in [-steps[0], 0.0, steps[0]] {
            for y_offset in [-steps[1], 0.0, steps[1]] {
                for angle_offset in [-steps[2], 0.0, steps[2]] {
                    let pose = (
                        (x + x_offset).clamp(x_min, x_max),
                        (y + y_offset).clamp(y_min, y_max),
                        (angle_deg + angle_offset).clamp(angle_min, angle_max),
                    );
                    let candidate_score = score(pose.0, pose.1, pose.2);
                    if candidate_score > best_score {
                        (best_pose, best_score) = (pose, candidate_score);
                    }
                }
            }
        }
        (x, y, angle_deg) = best_pose;
        steps = steps.map(|step| step * 0.5);
    }

    ShapeMatch {
        center_x: x,
        center_y: y,
        angle_deg,
        score: score(x, y, angle_deg),
    }
}

fn pose_score(
    model: (&[ShapeFeature], &[f64]),
    x: f64,
    y: f64,
    angle_deg: f64,
    gradients: (&[f64], &[f64]),
    dimensions: (usize, usize),
    params: MatchParams,
) -> f64 {
    let (features, orientations) = model;
    let (gradient_x, gradient_y) = gradients;
    let (width, height) = dimensions;
    let (sin, cos) = angle_deg.to_radians().sin_cos();
    let mut sum = 0.0;
    for (feature, orientation) in features.iter().zip(orientations) {
        let px = x + feature.dx * cos - feature.dy * sin;
        let py = y + feature.dx * sin + feature.dy * cos;
        if px < 0.0 || py < 0.0 || px > (width - 1) as f64 || py > (height - 1) as f64 {
            return 0.0;
        }
        let gx = bilinear_sample(gradient_x, width, height, px, py);
        let gy = bilinear_sample(gradient_y, width, height, px, py);
        let magnitude = gx.hypot(gy);
        if magnitude == 0.0 {
            continue;
        }
        let expected = (orientation + angle_deg).to_radians();
        let similarity = (gx * expected.cos() + gy * expected.sin()) / magnitude;
        let similarity = if params.ignore_polarity {
            similarity.abs()
        } else {
            similarity.max(0.0)
        };
        sum += similarity * (magnitude / params.grad_threshold).clamp(0.0, 1.0);
    }
    sum / features.len() as f64
}

fn bilinear_sample(map: &[f64], width: usize, height: usize, x: f64, y: f64) -> f64 {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = x - x0 as f64;
    let ty = y - y0 as f64;
    let top = map[y0 * width + x0] * (1.0 - tx) + map[y0 * width + x1] * tx;
    let bottom = map[y1 * width + x0] * (1.0 - tx) + map[y1 * width + x1] * tx;
    top * (1.0 - ty) + bottom * ty
}

fn extract_gradients(image: &Image) -> Result<(Vec<f64>, Vec<f64>), MatchError> {
    let gray = grayscale(image, GrayscaleStandard::Bt709)
        .map_err(|error| MatchError::InvalidParam(error.to_string()))?;
    let smoothed = filters::gaussian(&gray, 1.0)
        .map_err(|error| MatchError::InvalidParam(error.to_string()))?;
    let plane = smoothed
        .channel_planes()
        .into_iter()
        .next()
        .unwrap_or_default();
    let w = image.width() as usize;
    let h = image.height() as usize;
    let (gx, gy) = separable_gradients(&plane, w, h, [1.0, 2.0, 1.0], [-1.0, 0.0, 1.0]);
    let mut mag = Vec::with_capacity(w * h);
    let mut ori = Vec::with_capacity(w * h);
    for i in 0..w * h {
        mag.push(gx[i].hypot(gy[i]));
        let mut deg = gy[i].atan2(gx[i]).to_degrees();
        if deg < 0.0 {
            deg += 360.0;
        }
        ori.push(deg);
    }
    Ok((mag, ori))
}

fn max_mask_similarity(mut mask: u16, row: &[f32; NUM_BINS]) -> f32 {
    let mut best = 0.0f32;
    while mask != 0 {
        let k = mask.trailing_zeros() as usize;
        let s = row[k];
        if s > best {
            best = s;
        }
        mask &= mask - 1;
    }
    best
}

fn quantize_angle(deg: f64) -> u8 {
    (((deg.rem_euclid(360.0)) / 360.0) * NUM_BINS as f64).floor() as u8 % NUM_BINS as u8
}

/// Separable bitwise-OR spreading across `(2 * radius + 1)` square neighborhood.
fn spread_orientations(src: &[u16], w: usize, h: usize, radius: usize) -> Vec<u16> {
    if radius == 0 {
        return src.to_vec();
    }
    let mut horiz = vec![0u16; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let left = x.saturating_sub(radius);
            let right = (x + radius).min(w - 1);
            let mut acc = 0u16;
            for sx in left..=right {
                acc |= src[row + sx];
            }
            horiz[row + x] = acc;
        }
    }
    let mut out = vec![0u16; w * h];
    for y in 0..h {
        let top = y.saturating_sub(radius);
        let bottom = (y + radius).min(h - 1);
        for x in 0..w {
            let mut acc = 0u16;
            for sy in top..=bottom {
                acc |= horiz[sy * w + x];
            }
            out[y * w + x] = acc;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw_box(buf: &mut [u8], w: usize, x0: usize, y0: usize, bw: usize, bh: usize) {
        for y in y0..y0 + bh {
            for x in x0..x0 + bw {
                buf[y * w + x] = 220;
            }
        }
    }

    #[test]
    fn shape_template_locates_matching_rectangle_in_scene() {
        let mut tpl_buf = vec![20u8; 20 * 20];
        draw_box(&mut tpl_buf, 20, 4, 5, 12, 10);
        let tpl = Image::new(20, 20, 1, tpl_buf).unwrap();

        let mut scene_buf = vec![20u8; 64 * 64];
        draw_box(&mut scene_buf, 64, 30, 22, 12, 10);
        let scene = Image::new(64, 64, 1, scene_buf).unwrap();

        let matches = match_shape(&scene, &tpl, MatchParams::default()).unwrap();
        assert!(!matches.is_empty());
        let best = matches[0];
        // Center of [30..42, 22..32] is ~(35.5, 26.5).
        assert!((best.center_x - 35.5).abs() <= 2.0, "x={}", best.center_x);
        assert!((best.center_y - 26.5).abs() <= 2.0, "y={}", best.center_y);
        assert!(best.score > 0.85, "score={}", best.score);
        assert!(
            matches
                .iter()
                .all(|candidate| candidate.score >= MatchParams::default().min_score)
        );
    }

    #[test]
    fn shape_template_refines_fractional_translation() {
        let mut tpl_buf = vec![20u8; 20 * 20];
        draw_box(&mut tpl_buf, 20, 4, 5, 12, 10);
        let tpl = Image::new(20, 20, 1, tpl_buf).unwrap();
        let scene = crate::geometry::affine(
            &tpl,
            [1.0, 0.0, 20.35, 0.0, 1.0, 17.65],
            64,
            64,
            crate::geometry::Interpolation::Bilinear,
        )
        .unwrap();

        let best = match_shape(&scene, &tpl, MatchParams::default()).unwrap()[0];
        assert!((best.center_x - 29.85).abs() < 0.15, "x={}", best.center_x);
        assert!((best.center_y - 27.15).abs() < 0.15, "y={}", best.center_y);
        assert!(best.angle_deg.abs() < 1e-9, "angle={}", best.angle_deg);
    }

    #[test]
    fn shape_template_refines_rotation_between_coarse_steps() {
        let mut tpl_buf = vec![20u8; 48 * 48];
        draw_box(&mut tpl_buf, 48, 10, 11, 28, 26);
        let tpl = Image::new(48, 48, 1, tpl_buf).unwrap();
        let expected_angle = 13.4;
        let scene = crate::geometry::rotate(
            &tpl,
            -expected_angle,
            crate::geometry::Interpolation::Bilinear,
        )
        .unwrap();
        let params = MatchParams {
            angle_min_deg: 0.0,
            angle_max_deg: 20.0,
            angle_step_deg: 5.0,
            ..MatchParams::default()
        };

        let best = match_shape(&scene, &tpl, params).unwrap()[0];
        assert!(
            (best.angle_deg - expected_angle).abs() < 0.5,
            "angle={}",
            best.angle_deg
        );
        assert!((best.center_x - 23.5).abs() < 0.5, "x={}", best.center_x);
        assert!((best.center_y - 23.5).abs() < 0.5, "y={}", best.center_y);
    }

    #[test]
    fn non_maximum_suppression_uses_template_overlap() {
        let match_at = |x, y, score| ShapeMatch {
            center_x: x,
            center_y: y,
            angle_deg: 0.0,
            score,
        };
        let matches = [
            match_at(367.5, 179.5, 1.0),
            match_at(302.0, 108.0, 0.8),
            match_at(700.0, 179.5, 0.7),
        ];

        let kept = suppress_overlapping(matches, 250, 200, 10);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].center_x, 367.5);
        assert_eq!(kept[1].center_x, 700.0);
    }
}
