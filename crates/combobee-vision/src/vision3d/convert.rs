//! Conversions between 2D [`Image`]s (depth maps, 2.5D heightmaps) and 3D [`PointCloud`]s.

use std::error::Error;
use std::fmt;

use crate::image::Image;
use crate::point_cloud::PointCloud;

/// How multiple 3D points falling into the same 2D pixel cell are combined by
/// [`cloud_to_heightmap`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ProjectionMode {
    #[default]
    Mean,
    Min,
    Max,
    Count,
}

/// Why a 2D ↔ 3D conversion failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Convert3dError {
    InvalidParam(String),
    SizeMismatch(String),
    EmptyCloud,
}

impl fmt::Display for Convert3dError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(m) | Self::SizeMismatch(m) => f.write_str(m),
            Self::EmptyCloud => write!(f, "point cloud is empty"),
        }
    }
}

impl Error for Convert3dError {}

/// Back-projects a 2D depth image into a 3D [`PointCloud`] using a pinhole camera model:
/// `Z = depth * depth_scale`, `X = (u - cx) * Z / fx`, `Y = (v - cy) * Z / fy`.
///
/// Pixels with `Z <= 0` or outside `[min_depth, max_depth]` are skipped. When `color` is provided,
/// its dimensions must match `depth` and its first three channels (or grayscale replicated to RGB)
/// are attached as per-point RGB colors.
#[allow(clippy::too_many_arguments)]
pub fn depth_to_cloud(
    depth: &Image,
    color: Option<&Image>,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    depth_scale: f64,
    min_depth: f64,
    max_depth: f64,
) -> Result<PointCloud, Convert3dError> {
    if ![fx, fy, cx, cy, depth_scale, min_depth, max_depth]
        .iter()
        .all(|v| v.is_finite())
        || fx <= 0.0
        || fy <= 0.0
        || depth_scale <= 0.0
        || min_depth > max_depth
    {
        return Err(Convert3dError::InvalidParam(
            "camera intrinsics and depth range must be finite and positive".into(),
        ));
    }
    if let Some(c) = color
        && (c.width() != depth.width() || c.height() != depth.height())
    {
        return Err(Convert3dError::SizeMismatch(format!(
            "color image {}×{} does not match depth image {}×{}",
            c.width(),
            c.height(),
            depth.width(),
            depth.height()
        )));
    }

    let w = depth.width() as usize;
    let h = depth.height() as usize;
    let plane = depth
        .channel_planes()
        .into_iter()
        .next()
        .unwrap_or_default();
    let color_planes = color.map(Image::channel_planes);

    let mut positions = Vec::with_capacity(w * h);
    let mut colors = color.map(|_| Vec::with_capacity(w * h));

    for v in 0..h {
        for u in 0..w {
            let idx = v * w + u;
            let z = plane[idx] * depth_scale;
            if !z.is_finite() || z <= 0.0 || z < min_depth || z > max_depth {
                continue;
            }
            let x = (u as f64 - cx) * z / fx;
            let y = (v as f64 - cy) * z / fy;
            positions.push([x as f32, y as f32, z as f32]);
            if let (Some(out_c), Some(cp)) = (colors.as_mut(), color_planes.as_ref()) {
                let r = cp[0][idx].round().clamp(0.0, 255.0) as u8;
                let (g, b) = if cp.len() >= 3 {
                    (
                        cp[1][idx].round().clamp(0.0, 255.0) as u8,
                        cp[2][idx].round().clamp(0.0, 255.0) as u8,
                    )
                } else {
                    (r, r)
                };
                out_c.push([r, g, b]);
            }
        }
    }

    Ok(PointCloud {
        positions,
        normals: None,
        colors,
        intensities: None,
        organized: None,
    })
}

/// Converts a 2.5D orthographic heightmap image (e.g. laser line profiler scan) into a 3D
/// [`PointCloud`]: `X = u * dx`, `Y = v * dy`, `Z = sample * dz + z_offset`.
pub fn heightmap_to_cloud(
    heightmap: &Image,
    dx: f64,
    dy: f64,
    dz: f64,
    z_offset: f64,
    min_z: f64,
    max_z: f64,
) -> Result<PointCloud, Convert3dError> {
    if ![dx, dy, dz, z_offset, min_z, max_z]
        .iter()
        .all(|v| v.is_finite())
        || dx <= 0.0
        || dy <= 0.0
        || min_z > max_z
    {
        return Err(Convert3dError::InvalidParam(
            "heightmap spacing must be positive and z range must be valid".into(),
        ));
    }
    let w = heightmap.width() as usize;
    let h = heightmap.height() as usize;
    let plane = heightmap
        .channel_planes()
        .into_iter()
        .next()
        .unwrap_or_default();
    let mut positions = Vec::with_capacity(w * h);
    let mut intensities = Vec::with_capacity(w * h);
    for v in 0..h {
        for u in 0..w {
            let z = plane[v * w + u] * dz + z_offset;
            if !z.is_finite() || z < min_z || z > max_z {
                continue;
            }
            positions.push([(u as f64 * dx) as f32, (v as f64 * dy) as f32, z as f32]);
            intensities.push(z as f32);
        }
    }
    Ok(PointCloud {
        positions,
        normals: None,
        colors: None,
        intensities: Some(intensities),
        organized: None,
    })
}

/// Orthographically projects a 3D [`PointCloud`] onto the XY plane as a single-channel `f32`
/// `width × height` heightmap image.
pub fn cloud_to_heightmap(
    cloud: &PointCloud,
    width: u32,
    height: u32,
    mode: ProjectionMode,
) -> Result<Image, Convert3dError> {
    if width == 0 || height == 0 {
        return Err(Convert3dError::InvalidParam(
            "heightmap width and height must be at least 1".into(),
        ));
    }
    let bounds = cloud.bounds().ok_or(Convert3dError::EmptyCloud)?;
    let w = width as usize;
    let h = height as usize;
    let span_x = (bounds.max[0] - bounds.min[0]).max(1e-6);
    let span_y = (bounds.max[1] - bounds.min[1]).max(1e-6);

    let mut acc = vec![0.0f64; w * h];
    let mut counts = vec![0u32; w * h];
    if mode == ProjectionMode::Min {
        acc.fill(f64::INFINITY);
    } else if mode == ProjectionMode::Max {
        acc.fill(f64::NEG_INFINITY);
    }

    for p in &cloud.positions {
        let u = (((p[0] - bounds.min[0]) / span_x) * (w - 1) as f32)
            .round()
            .clamp(0.0, (w - 1) as f32) as usize;
        let v = (((p[1] - bounds.min[1]) / span_y) * (h - 1) as f32)
            .round()
            .clamp(0.0, (h - 1) as f32) as usize;
        let idx = v * w + u;
        let z = p[2] as f64;
        counts[idx] += 1;
        match mode {
            ProjectionMode::Mean => acc[idx] += z,
            ProjectionMode::Min => {
                if z < acc[idx] {
                    acc[idx] = z;
                }
            }
            ProjectionMode::Max => {
                if z > acc[idx] {
                    acc[idx] = z;
                }
            }
            ProjectionMode::Count => {}
        }
    }

    let mut out = vec![0.0f32; w * h];
    for i in 0..w * h {
        let c = counts[i];
        out[i] = match mode {
            ProjectionMode::Count => c as f32,
            ProjectionMode::Mean => {
                if c > 0 {
                    (acc[i] / c as f64) as f32
                } else {
                    0.0
                }
            }
            ProjectionMode::Min | ProjectionMode::Max => {
                if c > 0 {
                    acc[i] as f32
                } else {
                    0.0
                }
            }
        };
    }

    Ok(Image::new(width, height, 1, out).expect("dimensions are valid"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heightmap_round_trips_through_point_cloud() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let img = Image::new(2, 2, 1, data).unwrap();
        let cloud = heightmap_to_cloud(&img, 1.0, 1.0, 1.0, 0.0, -10.0, 10.0).unwrap();
        assert_eq!(cloud.len(), 4);
        let back = cloud_to_heightmap(&cloud, 2, 2, ProjectionMode::Mean).unwrap();
        assert_eq!(back.samples().as_f32().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn depth_to_cloud_back_projects_principal_point_on_z_axis() {
        let depth = Image::new(3, 3, 1, vec![1000u16; 9]).unwrap();
        let cloud = depth_to_cloud(&depth, None, 500.0, 500.0, 1.0, 1.0, 0.001, 0.1, 10.0).unwrap();
        assert_eq!(cloud.len(), 9);
        // Center pixel (u=1, v=1) maps to (0, 0, 1.0).
        assert_eq!(cloud.positions[4], [0.0, 0.0, 1.0]);
    }
}
