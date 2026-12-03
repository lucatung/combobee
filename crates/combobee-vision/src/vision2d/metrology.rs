//! 2D geometric metrology: line fitting, circle fitting, and sub-pixel 1D caliper edge gauging.

use std::error::Error;
use std::fmt;

use crate::color::{GrayscaleStandard, grayscale};
use crate::image::Image;

/// Fitting strategy for 2D geometric primitives.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FitMethod {
    LeastSquares,
    #[default]
    Ransac,
}

/// Edge transition polarity accepted by [`caliper_edges`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EdgePolarity {
    #[default]
    Any,
    DarkToLight,
    LightToDark,
}

/// Why a metrology operation could not run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MetrologyError {
    InvalidParam(String),
    InsufficientPoints(String),
}

impl fmt::Display for MetrologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(message) | Self::InsufficientPoints(message) => f.write_str(message),
        }
    }
}

impl Error for MetrologyError {}

/// Fitted 2D line represented by a point on the line, unit direction, and unit normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineFit {
    pub point: [f64; 2],
    pub direction: [f64; 2],
    pub normal: [f64; 2],
    /// Line direction angle in degrees `(-90, 90]`.
    pub angle_deg: f64,
    /// Root-mean-square orthogonal residual over inliers.
    pub rmse: f64,
    /// Maximum orthogonal residual over inliers.
    pub max_error: f64,
    pub inlier_count: usize,
    pub total_points: usize,
}

/// Fitted 2D circle with radial residual and roundness metrics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircleFit {
    pub cx: f64,
    pub cy: f64,
    pub radius: f64,
    pub diameter: f64,
    /// Root-mean-square radial residual `|dist - radius|` over inliers.
    pub rmse: f64,
    /// Maximum radial residual over inliers.
    pub max_error: f64,
    /// `max_radius - min_radius` across inliers.
    pub roundness: f64,
    pub inlier_count: usize,
    pub total_points: usize,
}

/// Parameters controlling 1D projection caliper edge gauging.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaliperParams {
    /// Center X of the caliper scan region in image coordinates.
    pub cx: f64,
    /// Center Y of the caliper scan region in image coordinates.
    pub cy: f64,
    /// Scan length along the caliper direction in pixels (must be >= 3).
    pub length: f64,
    /// Projection averaging width perpendicular to the scan direction in pixels (must be >= 1).
    pub width: f64,
    /// Scan direction angle in degrees (0 = +X, 90 = +Y).
    pub angle_deg: f64,
    /// 1D Gaussian smoothing sigma in pixels (0 disables smoothing).
    pub sigma: f64,
    /// Minimum absolute first-derivative edge contrast.
    pub min_contrast: f64,
    pub polarity: EdgePolarity,
    /// Maximum number of strongest edges to retain.
    pub max_edges: usize,
}

impl Default for CaliperParams {
    fn default() -> Self {
        Self {
            cx: 64.0,
            cy: 64.0,
            length: 64.0,
            width: 8.0,
            angle_deg: 0.0,
            sigma: 1.0,
            min_contrast: 15.0,
            polarity: EdgePolarity::Any,
            max_edges: 2,
        }
    }
}

/// One sub-pixel edge detected along a caliper scan line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaliperEdge {
    /// Signed offset along the scan axis from `(cx, cy)` in pixels.
    pub position: f64,
    /// Sub-pixel X coordinate in the image.
    pub x: f64,
    /// Sub-pixel Y coordinate in the image.
    pub y: f64,
    /// Signed edge derivative strength (`> 0` for dark-to-light, `< 0` for light-to-dark).
    pub strength: f64,
    pub dark_to_light: bool,
}

/// Output of [`caliper_edges`], ordered by `position` ascending along the scan axis.
#[derive(Clone, Debug, PartialEq)]
pub struct CaliperResult {
    pub edges: Vec<CaliperEdge>,
    /// Distance between the first and last detected edges when at least two edges are found.
    pub width: Option<f64>,
    /// Midpoint between the first and last detected edges when at least two edges are found.
    pub center: Option<[f64; 2]>,
}

/// Fits a 2D line to `points` using orthogonal total least squares or RANSAC + TLS refit.
///
/// # Errors
///
/// Fails when fewer than 2 points are provided, points are degenerate/coincident, or parameters
/// are invalid.
pub fn fit_line(
    points: &[[f64; 2]],
    method: FitMethod,
    inlier_threshold: f64,
    iterations: usize,
) -> Result<LineFit, MetrologyError> {
    if points.len() < 2 {
        return Err(MetrologyError::InsufficientPoints(
            "line fitting requires at least 2 points".into(),
        ));
    }
    if !points.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
        return Err(MetrologyError::InvalidParam(
            "all input points must be finite".into(),
        ));
    }
    if method == FitMethod::Ransac {
        if !inlier_threshold.is_finite() || inlier_threshold <= 0.0 {
            return Err(MetrologyError::InvalidParam(
                "inlier_threshold must be finite and greater than 0".into(),
            ));
        }
        if iterations == 0 {
            return Err(MetrologyError::InvalidParam(
                "iterations must be at least 1".into(),
            ));
        }
    }

    let inliers: Vec<[f64; 2]> = match method {
        FitMethod::LeastSquares => points.to_vec(),
        FitMethod::Ransac => {
            let mut rng = Lcg::new(0x5EED_11CE_CAFE_BABEu64);
            let mut best_indices: Vec<usize> = Vec::new();
            let mut best_error_sum = f64::INFINITY;
            let n = points.len();
            for _ in 0..iterations {
                let i = rng.next_usize(n);
                let mut j = rng.next_usize(n - 1);
                if j >= i {
                    j += 1;
                }
                let p0 = points[i];
                let p1 = points[j];
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let len = dx.hypot(dy);
                if len < 1e-9 {
                    continue;
                }
                let nx = -dy / len;
                let ny = dx / len;
                let mut current = Vec::new();
                let mut err_sum = 0.0;
                for (idx, p) in points.iter().enumerate() {
                    let d = ((p[0] - p0[0]) * nx + (p[1] - p0[1]) * ny).abs();
                    if d <= inlier_threshold {
                        current.push(idx);
                        err_sum += d;
                    }
                }
                if current.len() > best_indices.len()
                    || (current.len() == best_indices.len() && err_sum < best_error_sum)
                {
                    best_indices = current;
                    best_error_sum = err_sum;
                }
            }
            if best_indices.len() < 2 {
                return Err(MetrologyError::InsufficientPoints(
                    "RANSAC could not find a valid line with at least 2 inliers".into(),
                ));
            }
            best_indices.into_iter().map(|idx| points[idx]).collect()
        }
    };

    let TlsLine {
        point,
        direction,
        normal,
    } = fit_line_tls(&inliers)?;
    let (rmse, max_error) = line_residuals(&inliers, point, normal);
    let angle_deg = direction[1].atan2(direction[0]).to_degrees();
    Ok(LineFit {
        point,
        direction,
        normal,
        angle_deg,
        rmse,
        max_error,
        inlier_count: inliers.len(),
        total_points: points.len(),
    })
}

/// Fits a 2D circle to `points` using Kasa algebraic least squares or RANSAC + least-squares refit.
///
/// # Errors
///
/// Fails when fewer than 3 points are provided, points are collinear, or parameters are invalid.
pub fn fit_circle(
    points: &[[f64; 2]],
    method: FitMethod,
    inlier_threshold: f64,
    iterations: usize,
) -> Result<CircleFit, MetrologyError> {
    if points.len() < 3 {
        return Err(MetrologyError::InsufficientPoints(
            "circle fitting requires at least 3 points".into(),
        ));
    }
    if !points.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
        return Err(MetrologyError::InvalidParam(
            "all input points must be finite".into(),
        ));
    }
    if method == FitMethod::Ransac {
        if !inlier_threshold.is_finite() || inlier_threshold <= 0.0 {
            return Err(MetrologyError::InvalidParam(
                "inlier_threshold must be finite and greater than 0".into(),
            ));
        }
        if iterations == 0 {
            return Err(MetrologyError::InvalidParam(
                "iterations must be at least 1".into(),
            ));
        }
    }

    let inliers: Vec<[f64; 2]> = match method {
        FitMethod::LeastSquares => points.to_vec(),
        FitMethod::Ransac => {
            let mut rng = Lcg::new(0xC1AC_1E00_1234_5678u64);
            let mut best_indices: Vec<usize> = Vec::new();
            let mut best_error_sum = f64::INFINITY;
            let n = points.len();
            for _ in 0..iterations {
                let i = rng.next_usize(n);
                let mut j = rng.next_usize(n - 1);
                if j >= i {
                    j += 1;
                }
                let mut k = rng.next_usize(n - 2);
                let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                if k >= lo {
                    k += 1;
                }
                if k >= hi {
                    k += 1;
                }
                let Some((cx, cy, r)) = circumcircle(points[i], points[j], points[k]) else {
                    continue;
                };
                let mut current = Vec::new();
                let mut err_sum = 0.0;
                for (idx, p) in points.iter().enumerate() {
                    let d = ((p[0] - cx).hypot(p[1] - cy) - r).abs();
                    if d <= inlier_threshold {
                        current.push(idx);
                        err_sum += d;
                    }
                }
                if current.len() > best_indices.len()
                    || (current.len() == best_indices.len() && err_sum < best_error_sum)
                {
                    best_indices = current;
                    best_error_sum = err_sum;
                }
            }
            if best_indices.len() < 3 {
                return Err(MetrologyError::InsufficientPoints(
                    "RANSAC could not find a valid circle with at least 3 inliers".into(),
                ));
            }
            best_indices.into_iter().map(|idx| points[idx]).collect()
        }
    };

    let (cx, cy, radius) = fit_circle_kasa(&inliers)?;
    let mut sum_sq = 0.0;
    let mut max_err = 0.0f64;
    let mut min_r = f64::INFINITY;
    let mut max_r = 0.0f64;
    for p in &inliers {
        let r = (p[0] - cx).hypot(p[1] - cy);
        let err = (r - radius).abs();
        sum_sq += err * err;
        max_err = max_err.max(err);
        min_r = min_r.min(r);
        max_r = max_r.max(r);
    }
    let rmse = (sum_sq / inliers.len() as f64).sqrt();
    let roundness = (max_r - min_r).max(0.0);
    Ok(CircleFit {
        cx,
        cy,
        radius,
        diameter: 2.0 * radius,
        rmse,
        max_error: max_err,
        roundness,
        inlier_count: inliers.len(),
        total_points: points.len(),
    })
}

/// Detects sub-pixel edges along a 1D projection caliper strip on `image`.
///
/// # Errors
///
/// Fails when caliper dimensions, sigma, contrast, or angle are invalid.
pub fn caliper_edges(
    image: &Image,
    params: CaliperParams,
) -> Result<CaliperResult, MetrologyError> {
    if ![
        params.cx,
        params.cy,
        params.length,
        params.width,
        params.angle_deg,
        params.sigma,
        params.min_contrast,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(MetrologyError::InvalidParam(
            "caliper parameters must be finite".into(),
        ));
    }
    if params.length < 3.0 {
        return Err(MetrologyError::InvalidParam(
            "caliper length must be at least 3 pixels".into(),
        ));
    }
    if params.width < 1.0 {
        return Err(MetrologyError::InvalidParam(
            "caliper width must be at least 1 pixel".into(),
        ));
    }
    if params.sigma < 0.0 {
        return Err(MetrologyError::InvalidParam(
            "caliper sigma must be non-negative".into(),
        ));
    }
    if params.min_contrast < 0.0 {
        return Err(MetrologyError::InvalidParam(
            "min_contrast must be non-negative".into(),
        ));
    }
    if params.max_edges == 0 {
        return Err(MetrologyError::InvalidParam(
            "max_edges must be at least 1".into(),
        ));
    }

    let gray = if image.channels() >= 3 {
        grayscale(image, GrayscaleStandard::Bt709)
            .map_err(|e| MetrologyError::InvalidParam(e.to_string()))?
    } else {
        image.clone()
    };
    let plane = gray.channel_planes().into_iter().next().unwrap_or_default();
    let w = gray.width() as usize;
    let h = gray.height() as usize;

    let rad = params.angle_deg.to_radians();
    let ux = rad.cos();
    let uy = rad.sin();
    let vx = -uy;
    let vy = ux;

    let steps = params.length.round().max(3.0) as usize;
    let proj_steps = params.width.round().max(1.0) as usize;
    let half_u = (steps as f64 - 1.0) * 0.5;
    let half_v = (proj_steps as f64 - 1.0) * 0.5;

    let mut profile = vec![0.0; steps];
    for (i, slot) in profile.iter_mut().enumerate() {
        let u = i as f64 - half_u;
        let mut acc = 0.0;
        for j in 0..proj_steps {
            let v = j as f64 - half_v;
            let sx = params.cx + u * ux + v * vx;
            let sy = params.cy + u * uy + v * vy;
            acc += sample_bilinear_clamped(&plane, w, h, sx, sy);
        }
        *slot = acc / proj_steps as f64;
    }

    let smoothed = if params.sigma > 0.0 {
        gaussian_1d(&profile, params.sigma)
    } else {
        profile
    };

    let mut deriv = vec![0.0; steps];
    for i in 1..steps - 1 {
        deriv[i] = 0.5 * (smoothed[i + 1] - smoothed[i - 1]);
    }

    let mut edges = Vec::new();
    for i in 1..steps - 1 {
        let d = deriv[i];
        let abs_d = d.abs();
        if abs_d < params.min_contrast {
            continue;
        }
        let polarity_ok = match params.polarity {
            EdgePolarity::Any => true,
            EdgePolarity::DarkToLight => d > 0.0,
            EdgePolarity::LightToDark => d < 0.0,
        };
        if !polarity_ok {
            continue;
        }
        let is_peak = if d > 0.0 {
            d >= deriv[i - 1] && d > deriv[i + 1]
        } else {
            d <= deriv[i - 1] && d < deriv[i + 1]
        };
        if !is_peak {
            continue;
        }
        // Parabolic sub-pixel peak refinement.
        let denom = deriv[i - 1] - 2.0 * d + deriv[i + 1];
        let offset = if denom.abs() > 1e-12 {
            (0.5 * (deriv[i - 1] - deriv[i + 1]) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let pos = (i as f64 + offset) - half_u;
        edges.push(CaliperEdge {
            position: pos,
            x: params.cx + pos * ux,
            y: params.cy + pos * uy,
            strength: d,
            dark_to_light: d > 0.0,
        });
    }

    edges.sort_by(|a, b| b.strength.abs().total_cmp(&a.strength.abs()));
    edges.truncate(params.max_edges);
    edges.sort_by(|a, b| a.position.total_cmp(&b.position));

    let (width, center) = if edges.len() >= 2 {
        let first = edges.first().unwrap();
        let last = edges.last().unwrap();
        (
            Some((last.position - first.position).abs()),
            Some([0.5 * (first.x + last.x), 0.5 * (first.y + last.y)]),
        )
    } else {
        (None, None)
    };

    Ok(CaliperResult {
        edges,
        width,
        center,
    })
}

struct TlsLine {
    point: [f64; 2],
    direction: [f64; 2],
    normal: [f64; 2],
}

fn fit_line_tls(points: &[[f64; 2]]) -> Result<TlsLine, MetrologyError> {
    let n = points.len() as f64;
    let mx = points.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = points.iter().map(|p| p[1]).sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for p in points {
        let dx = p[0] - mx;
        let dy = p[1] - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    if sxx + syy < 1e-12 {
        return Err(MetrologyError::InsufficientPoints(
            "points are coincident; cannot fit a line".into(),
        ));
    }
    let angle = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let mut dx = angle.cos();
    let mut dy = angle.sin();
    if dx < 0.0 || (dx.abs() < 1e-12 && dy < 0.0) {
        dx = -dx;
        dy = -dy;
    }
    let normal = [-dy, dx];
    Ok(TlsLine {
        point: [mx, my],
        direction: [dx, dy],
        normal,
    })
}

fn line_residuals(points: &[[f64; 2]], origin: [f64; 2], normal: [f64; 2]) -> (f64, f64) {
    let mut sum_sq = 0.0;
    let mut max_err = 0.0f64;
    for p in points {
        let d = ((p[0] - origin[0]) * normal[0] + (p[1] - origin[1]) * normal[1]).abs();
        sum_sq += d * d;
        max_err = max_err.max(d);
    }
    ((sum_sq / points.len() as f64).sqrt(), max_err)
}

fn circumcircle(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> Option<(f64, f64, f64)> {
    let ax = p0[0];
    let ay = p0[1];
    let bx = p1[0];
    let by = p1[1];
    let cx = p2[0];
    let cy = p2[1];
    let d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if d.abs() < 1e-9 {
        return None;
    }
    let a2 = ax * ax + ay * ay;
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    let ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d;
    let uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d;
    let r = (ax - ux).hypot(ay - uy);
    if r.is_finite() && r > 0.0 {
        Some((ux, uy, r))
    } else {
        None
    }
}

fn fit_circle_kasa(points: &[[f64; 2]]) -> Result<(f64, f64, f64), MetrologyError> {
    let n = points.len() as f64;
    let mx = points.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = points.iter().map(|p| p[1]).sum::<f64>() / n;
    let mut suu = 0.0;
    let mut svv = 0.0;
    let mut suv = 0.0;
    let mut suuu = 0.0;
    let mut svvv = 0.0;
    let mut suvv = 0.0;
    let mut svuu = 0.0;
    for p in points {
        let u = p[0] - mx;
        let v = p[1] - my;
        let uu = u * u;
        let vv = v * v;
        suu += uu;
        svv += vv;
        suv += u * v;
        suuu += uu * u;
        svvv += vv * v;
        suvv += u * vv;
        svuu += v * uu;
    }
    let det = suu * svv - suv * suv;
    if det.abs() < 1e-12 {
        return Err(MetrologyError::InsufficientPoints(
            "points are collinear; cannot fit a circle".into(),
        ));
    }
    let rhs1 = 0.5 * (suuu + suvv);
    let rhs2 = 0.5 * (svvv + svuu);
    let uc = (rhs1 * svv - rhs2 * suv) / det;
    let vc = (suu * rhs2 - suv * rhs1) / det;
    let r2 = uc * uc + vc * vc + (suu + svv) / n;
    if !r2.is_finite() || r2 <= 0.0 {
        return Err(MetrologyError::InsufficientPoints(
            "degenerate circle fit".into(),
        ));
    }
    Ok((mx + uc, my + vc, r2.sqrt()))
}

fn sample_bilinear_clamped(plane: &[f64], w: usize, h: usize, x: f64, y: f64) -> f64 {
    let x = x.clamp(0.0, (w - 1) as f64);
    let y = y.clamp(0.0, (h - 1) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let top = plane[y0 * w + x0] * (1.0 - fx) + plane[y0 * w + x1] * fx;
    let bot = plane[y1 * w + x0] * (1.0 - fx) + plane[y1 * w + x1] * fx;
    top * (1.0 - fy) + bot * fy
}

fn gaussian_1d(signal: &[f64], sigma: f64) -> Vec<f64> {
    let radius = (sigma * 3.0).ceil() as isize;
    if radius <= 0 {
        return signal.to_vec();
    }
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let denom = 2.0 * sigma * sigma;
    let mut sum = 0.0;
    for k in -radius..=radius {
        let w = (-(k * k) as f64 / denom).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }
    let n = signal.len() as isize;
    let mut out = vec![0.0; signal.len()];
    for (i, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (ki, &w) in kernel.iter().enumerate() {
            let idx = (i as isize + ki as isize - radius).clamp(0, n - 1) as usize;
            acc += signal[idx] * w;
        }
        *slot = acc;
    }
    out
}

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::SampleType;

    #[test]
    fn fit_line_recovers_slope_with_outliers_via_ransac() {
        let mut pts: Vec<[f64; 2]> = (0..20).map(|i| [i as f64, 2.0 * i as f64 + 5.0]).collect();
        pts.push([5.0, 100.0]);
        pts.push([15.0, -40.0]);

        let fit = fit_line(&pts, FitMethod::Ransac, 0.5, 200).unwrap();
        assert_eq!(fit.inlier_count, 20);
        assert!(fit.rmse < 1e-9);
        let expected_angle = (2.0f64).atan2(1.0).to_degrees();
        assert!((fit.angle_deg - expected_angle).abs() < 1e-6);
    }

    #[test]
    fn fit_circle_recovers_center_and_radius_with_outliers() {
        let mut pts = Vec::new();
        for i in 0..36 {
            let theta = (i as f64) * std::f64::consts::TAU / 36.0;
            pts.push([50.0 + 20.0 * theta.cos(), 30.0 + 20.0 * theta.sin()]);
        }
        pts.push([0.0, 0.0]);
        pts.push([120.0, 90.0]);

        let fit = fit_circle(&pts, FitMethod::Ransac, 0.5, 300).unwrap();
        assert_eq!(fit.inlier_count, 36);
        assert!((fit.cx - 50.0).abs() < 1e-6);
        assert!((fit.cy - 30.0).abs() < 1e-6);
        assert!((fit.radius - 20.0).abs() < 1e-6);
        assert!(fit.roundness < 1e-6);
    }

    #[test]
    fn caliper_measures_bright_bar_width_accurately() {
        let mut img = Image::zeros(80, 40, 1, SampleType::U8).unwrap();
        for y in 0..40 {
            for x in 20..50 {
                img.set(x, y, 0, 220.0);
            }
        }
        let res = caliper_edges(
            &img,
            CaliperParams {
                cx: 35.0,
                cy: 20.0,
                length: 60.0,
                width: 10.0,
                angle_deg: 0.0,
                sigma: 1.0,
                min_contrast: 20.0,
                polarity: EdgePolarity::Any,
                max_edges: 2,
            },
        )
        .unwrap();

        assert_eq!(res.edges.len(), 2);
        assert!(res.edges[0].dark_to_light);
        assert!(!res.edges[1].dark_to_light);
        let width = res.width.unwrap();
        assert!(
            (width - 30.0).abs() < 0.5,
            "expected width ~30, got {width}"
        );
    }
}
