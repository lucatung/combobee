//! Point cloud filtering, downsampling, rigid transforms, and PCA normal estimation.

use std::collections::HashMap;

use crate::vision3d::math::{
    Aabb3, KdTree3, dot3, jacobi_eigen_3x3, normalize3, rotation_from_euler_deg, scale3,
};
use crate::vision3d::point_cloud::PointCloud;

use super::{CloudOpError, apply_rt};

/// Keeps points inside (or outside when `invert` is true) the axis-aligned box `[min, max]`.
pub fn crop_box(
    cloud: &PointCloud,
    min: [f32; 3],
    max: [f32; 3],
    invert: bool,
) -> Result<PointCloud, CloudOpError> {
    for k in 0..3 {
        if !min[k].is_finite() || !max[k].is_finite() || min[k] > max[k] {
            return Err(CloudOpError::InvalidParam(
                "crop box bounds must be finite with min <= max".into(),
            ));
        }
    }
    let aabb = Aabb3 { min, max };
    let indices: Vec<usize> = cloud
        .positions
        .iter()
        .enumerate()
        .filter(|&(_, &p)| aabb.contains(p) != invert)
        .map(|(i, _)| i)
        .collect();
    Ok(cloud.select(&indices))
}

/// Downsamples `cloud` by replacing all points in each `voxel_size³` cell with their centroid
/// (also averaging normals, colors, and intensities when present).
pub fn voxel_downsample(cloud: &PointCloud, voxel_size: f32) -> Result<PointCloud, CloudOpError> {
    if !voxel_size.is_finite() || voxel_size <= 0.0 {
        return Err(CloudOpError::InvalidParam(
            "voxel_size must be finite and greater than 0".into(),
        ));
    }
    if cloud.is_empty() {
        return Ok(PointCloud::default());
    }
    let inv = 1.0 / voxel_size;
    let has_n = cloud.normals.is_some();
    let has_c = cloud.colors.is_some();
    let has_i = cloud.intensities.is_some();

    struct Acc {
        pos: [f64; 3],
        norm: [f64; 3],
        col: [f64; 3],
        intensity: f64,
        count: usize,
    }

    let mut cells: HashMap<(i64, i64, i64), Acc> = HashMap::new();
    for idx in 0..cloud.len() {
        let p = cloud.positions[idx];
        let key = (
            (p[0] * inv).floor() as i64,
            (p[1] * inv).floor() as i64,
            (p[2] * inv).floor() as i64,
        );
        let entry = cells.entry(key).or_insert(Acc {
            pos: [0.0; 3],
            norm: [0.0; 3],
            col: [0.0; 3],
            intensity: 0.0,
            count: 0,
        });
        entry.pos[0] += p[0] as f64;
        entry.pos[1] += p[1] as f64;
        entry.pos[2] += p[2] as f64;
        if let Some(ns) = &cloud.normals {
            entry.norm[0] += ns[idx][0] as f64;
            entry.norm[1] += ns[idx][1] as f64;
            entry.norm[2] += ns[idx][2] as f64;
        }
        if let Some(cs) = &cloud.colors {
            entry.col[0] += cs[idx][0] as f64;
            entry.col[1] += cs[idx][1] as f64;
            entry.col[2] += cs[idx][2] as f64;
        }
        if let Some(ints) = &cloud.intensities {
            entry.intensity += ints[idx] as f64;
        }
        entry.count += 1;
    }

    let mut keys: Vec<_> = cells.keys().copied().collect();
    keys.sort_unstable();

    let mut positions = Vec::with_capacity(keys.len());
    let mut normals = has_n.then(|| Vec::with_capacity(keys.len()));
    let mut colors = has_c.then(|| Vec::with_capacity(keys.len()));
    let mut intensities = has_i.then(|| Vec::with_capacity(keys.len()));

    for key in keys {
        let acc = &cells[&key];
        let inv_c = 1.0 / acc.count as f64;
        positions.push([
            (acc.pos[0] * inv_c) as f32,
            (acc.pos[1] * inv_c) as f32,
            (acc.pos[2] * inv_c) as f32,
        ]);
        if let Some(arr) = normals.as_mut() {
            let n = normalize3(acc.norm);
            arr.push([n[0] as f32, n[1] as f32, n[2] as f32]);
        }
        if let Some(arr) = colors.as_mut() {
            arr.push([
                (acc.col[0] * inv_c).round().clamp(0.0, 255.0) as u8,
                (acc.col[1] * inv_c).round().clamp(0.0, 255.0) as u8,
                (acc.col[2] * inv_c).round().clamp(0.0, 255.0) as u8,
            ]);
        }
        if let Some(arr) = intensities.as_mut() {
            arr.push((acc.intensity * inv_c) as f32);
        }
    }

    Ok(PointCloud {
        positions,
        normals,
        colors,
        intensities,
        organized: None,
    })
}

/// Statistical Outlier Removal (SOR): removes points whose mean distance to their `k_neighbors`
/// nearest neighbors exceeds `global_mean + std_ratio * global_std`.
pub fn statistical_outlier_removal(
    cloud: &PointCloud,
    k_neighbors: usize,
    std_ratio: f64,
) -> Result<PointCloud, CloudOpError> {
    if k_neighbors == 0 {
        return Err(CloudOpError::InvalidParam(
            "k_neighbors must be at least 1".into(),
        ));
    }
    if !std_ratio.is_finite() || std_ratio <= 0.0 {
        return Err(CloudOpError::InvalidParam(
            "std_ratio must be finite and greater than 0".into(),
        ));
    }
    if cloud.len() <= 1 {
        return Ok(cloud.clone());
    }
    let tree = KdTree3::build(&cloud.positions);
    let query_k = (k_neighbors + 1).min(cloud.len());
    let mut mean_dists = Vec::with_capacity(cloud.len());

    for (i, &p) in cloud.positions.iter().enumerate() {
        let neighbors = tree.nearest_k(p, query_k);
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for (idx, d2) in neighbors {
            if idx != i {
                sum += (d2 as f64).sqrt();
                cnt += 1;
            }
        }
        mean_dists.push(if cnt > 0 { sum / cnt as f64 } else { 0.0 });
    }

    let n = mean_dists.len() as f64;
    let global_mean = mean_dists.iter().sum::<f64>() / n;
    let variance = mean_dists
        .iter()
        .map(|&d| (d - global_mean).powi(2))
        .sum::<f64>()
        / n;
    let threshold = global_mean + std_ratio * variance.sqrt();

    let indices: Vec<usize> = mean_dists
        .iter()
        .enumerate()
        .filter(|&(_, &d)| d <= threshold)
        .map(|(i, _)| i)
        .collect();
    Ok(cloud.select(&indices))
}

/// Radius Outlier Removal (ROR): keeps points that have at least `min_neighbors` other points
/// within `radius`.
pub fn radius_outlier_removal(
    cloud: &PointCloud,
    radius: f32,
    min_neighbors: usize,
) -> Result<PointCloud, CloudOpError> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err(CloudOpError::InvalidParam(
            "radius must be finite and greater than 0".into(),
        ));
    }
    if cloud.is_empty() {
        return Ok(PointCloud::default());
    }
    let tree = KdTree3::build(&cloud.positions);
    let indices: Vec<usize> = cloud
        .positions
        .iter()
        .enumerate()
        .filter(|&(_, &p)| tree.within_radius(p, radius).len() > min_neighbors)
        .map(|(i, _)| i)
        .collect();
    Ok(cloud.select(&indices))
}

/// Applies a rigid 6-DoF transform (Euler XYZ rotation in degrees + translation) to positions and
/// normals.
pub fn transform_cloud(
    cloud: &PointCloud,
    translation: [f64; 3],
    rx_deg: f64,
    ry_deg: f64,
    rz_deg: f64,
) -> Result<PointCloud, CloudOpError> {
    if !translation.iter().all(|v| v.is_finite())
        || ![rx_deg, ry_deg, rz_deg].iter().all(|v| v.is_finite())
    {
        return Err(CloudOpError::InvalidParam(
            "transform parameters must be finite".into(),
        ));
    }
    let r = rotation_from_euler_deg(rx_deg, ry_deg, rz_deg);
    Ok(apply_rt(cloud, &r, translation))
}

/// Estimates unit surface normals for every point via local k-NN PCA (`jacobi_eigen_3x3`) and
/// orients each normal consistently toward `viewpoint`.
pub fn estimate_normals(
    cloud: &PointCloud,
    k_neighbors: usize,
    viewpoint: [f32; 3],
) -> Result<PointCloud, CloudOpError> {
    if k_neighbors < 3 {
        return Err(CloudOpError::InvalidParam(
            "k_neighbors for normal estimation must be at least 3".into(),
        ));
    }
    if cloud.len() < 3 {
        return Err(CloudOpError::EmptyCloud);
    }
    let tree = KdTree3::build(&cloud.positions);
    let k = k_neighbors.min(cloud.len());
    let mut normals = Vec::with_capacity(cloud.len());

    for &p in &cloud.positions {
        let nbrs = tree.nearest_k(p, k);
        let mut mean = [0.0; 3];
        for &(idx, _) in &nbrs {
            let q = cloud.positions[idx];
            mean[0] += q[0] as f64;
            mean[1] += q[1] as f64;
            mean[2] += q[2] as f64;
        }
        mean = scale3(mean, 1.0 / nbrs.len().max(1) as f64);

        let mut cov = [[0.0; 3]; 3];
        for &(idx, _) in &nbrs {
            let q = cloud.positions[idx];
            let d = [
                q[0] as f64 - mean[0],
                q[1] as f64 - mean[1],
                q[2] as f64 - mean[2],
            ];
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] += d[r] * d[c];
                }
            }
        }
        let (_, evecs) = jacobi_eigen_3x3(&cov);
        let mut n = [evecs[0][0], evecs[1][0], evecs[2][0]];
        let to_view = [
            viewpoint[0] as f64 - p[0] as f64,
            viewpoint[1] as f64 - p[1] as f64,
            viewpoint[2] as f64 - p[2] as f64,
        ];
        if dot3(n, to_view) < 0.0 {
            n = scale3(n, -1.0);
        }
        normals.push([n[0] as f32, n[1] as f32, n[2] as f32]);
    }

    let mut out = cloud.clone();
    out.normals = Some(normals);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision3d::point_cloud::{SyntheticShape, synthetic};

    #[test]
    fn voxel_downsample_and_sor_clean_a_noisy_cloud() {
        let mut cloud = synthetic(SyntheticShape::Plane, 400, 10.0, 0.01, 1);
        cloud.positions.push([100.0, 100.0, 100.0]);
        if let Some(ns) = cloud.normals.as_mut() {
            ns.push([0.0, 0.0, 1.0]);
        }
        let cleaned = statistical_outlier_removal(&cloud, 8, 2.0).unwrap();
        assert!(cleaned.len() < cloud.len());
        assert!(cleaned.bounds().unwrap().max[0] < 10.0);

        let down = voxel_downsample(&cleaned, 1.0).unwrap();
        assert!(down.len() < cleaned.len());
    }
}
