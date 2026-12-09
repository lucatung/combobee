//! Primitive fitting (RANSAC plane and sphere) and Euclidean clustering.

use std::collections::VecDeque;

use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};

use crate::vision3d::math::{
    Aabb3, KdTree3, add3, cross3, det3, dot3, jacobi_eigen_3x3, norm3, normalize3, scale3,
    solve_linear_dense, sub3,
};
use crate::vision3d::point_cloud::PointCloud;

use super::{CloudOpError, ClusterInfo, PlaneModel, SphereModel, to_f64};

/// Fits a dominant plane to `cloud` using 3-point RANSAC followed by PCA least-squares refit on
/// the inlier set. Returns `(PlaneModel, inliers, outliers)`.
pub fn fit_plane_ransac(
    cloud: &PointCloud,
    distance_threshold: f64,
    max_iterations: usize,
    seed: u64,
) -> Result<(PlaneModel, PointCloud, PointCloud), CloudOpError> {
    if cloud.len() < 3 {
        return Err(CloudOpError::EmptyCloud);
    }
    if !distance_threshold.is_finite() || distance_threshold <= 0.0 {
        return Err(CloudOpError::InvalidParam(
            "distance_threshold must be finite and greater than 0".into(),
        ));
    }
    if max_iterations == 0 {
        return Err(CloudOpError::InvalidParam(
            "max_iterations must be at least 1".into(),
        ));
    }

    let n = cloud.len();
    let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(0xA076_1D64_78BD_642F));
    let mut best_inliers = 0usize;
    let mut best_plane: Option<([f64; 3], f64)> = None;

    for _ in 0..max_iterations {
        let i0 = rng.random_range(0..n);
        let i1 = rng.random_range(0..n);
        let i2 = rng.random_range(0..n);
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let p0 = to_f64(cloud.positions[i0]);
        let p1 = to_f64(cloud.positions[i1]);
        let p2 = to_f64(cloud.positions[i2]);
        let normal = cross3(sub3(p1, p0), sub3(p2, p0));
        let len = norm3(normal);
        if len < 1e-10 {
            continue;
        }
        let normal = scale3(normal, 1.0 / len);
        let d = -dot3(normal, p0);

        let count = cloud
            .positions
            .iter()
            .filter(|&&p| (dot3(normal, to_f64(p)) + d).abs() <= distance_threshold)
            .count();
        if count > best_inliers {
            best_inliers = count;
            best_plane = Some((normal, d));
        }
    }

    let (init_n, init_d) = best_plane.ok_or_else(|| {
        CloudOpError::FittingFailed("could not find a non-degenerate plane".into())
    })?;

    let inlier_idx: Vec<usize> = cloud
        .positions
        .iter()
        .enumerate()
        .filter(|&(_, &p)| (dot3(init_n, to_f64(p)) + init_d).abs() <= distance_threshold)
        .map(|(i, _)| i)
        .collect();

    let (mut normal, mut d) = refit_plane_pca(&cloud.positions, &inlier_idx);
    if normal[2] < 0.0 {
        normal = scale3(normal, -1.0);
        d = -d;
    }

    let mut final_inliers = Vec::with_capacity(inlier_idx.len());
    let mut final_outliers = Vec::new();
    let mut sq_err = 0.0;
    for (i, &p) in cloud.positions.iter().enumerate() {
        let dist = dot3(normal, to_f64(p)) + d;
        if dist.abs() <= distance_threshold {
            final_inliers.push(i);
            sq_err += dist * dist;
        } else {
            final_outliers.push(i);
        }
    }
    let rmse = if final_inliers.is_empty() {
        0.0
    } else {
        (sq_err / final_inliers.len() as f64).sqrt()
    };

    Ok((
        PlaneModel { normal, d, rmse },
        cloud.select(&final_inliers),
        cloud.select(&final_outliers),
    ))
}

/// Fits a dominant sphere to `cloud` using 4-point RANSAC followed by algebraic least-squares
/// refit on the inlier set. Returns `(SphereModel, inliers, outliers)`.
pub fn fit_sphere_ransac(
    cloud: &PointCloud,
    distance_threshold: f64,
    max_iterations: usize,
    seed: u64,
) -> Result<(SphereModel, PointCloud, PointCloud), CloudOpError> {
    if cloud.len() < 4 {
        return Err(CloudOpError::EmptyCloud);
    }
    if !distance_threshold.is_finite() || distance_threshold <= 0.0 {
        return Err(CloudOpError::InvalidParam(
            "distance_threshold must be finite and greater than 0".into(),
        ));
    }
    if max_iterations == 0 {
        return Err(CloudOpError::InvalidParam(
            "max_iterations must be at least 1".into(),
        ));
    }

    let n = cloud.len();
    let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(0xE703_7ED1_A0B4_28DB));
    let mut best_count = 0usize;
    let mut best_model: Option<([f64; 3], f64)> = None;

    for _ in 0..max_iterations {
        let i0 = rng.random_range(0..n);
        let i1 = rng.random_range(0..n);
        let i2 = rng.random_range(0..n);
        let i3 = rng.random_range(0..n);
        if i0 == i1 || i0 == i2 || i0 == i3 || i1 == i2 || i1 == i3 || i2 == i3 {
            continue;
        }
        let Some((center, radius)) = sphere_from_4_points(
            to_f64(cloud.positions[i0]),
            to_f64(cloud.positions[i1]),
            to_f64(cloud.positions[i2]),
            to_f64(cloud.positions[i3]),
        ) else {
            continue;
        };
        let count = cloud
            .positions
            .iter()
            .filter(|&&p| (norm3(sub3(to_f64(p), center)) - radius).abs() <= distance_threshold)
            .count();
        if count > best_count {
            best_count = count;
            best_model = Some((center, radius));
        }
    }

    let (init_center, init_radius) =
        best_model.ok_or_else(|| CloudOpError::FittingFailed("could not fit a sphere".into()))?;

    let init_inliers: Vec<usize> = cloud
        .positions
        .iter()
        .enumerate()
        .filter(|&(_, &p)| {
            (norm3(sub3(to_f64(p), init_center)) - init_radius).abs() <= distance_threshold
        })
        .map(|(i, _)| i)
        .collect();

    let (center, radius) =
        refit_sphere_ls(&cloud.positions, &init_inliers).unwrap_or((init_center, init_radius));

    let mut inliers = Vec::with_capacity(init_inliers.len());
    let mut outliers = Vec::new();
    let mut sq_err = 0.0;
    for (i, &p) in cloud.positions.iter().enumerate() {
        let err = norm3(sub3(to_f64(p), center)) - radius;
        if err.abs() <= distance_threshold {
            inliers.push(i);
            sq_err += err * err;
        } else {
            outliers.push(i);
        }
    }
    let rmse = if inliers.is_empty() {
        0.0
    } else {
        (sq_err / inliers.len() as f64).sqrt()
    };
    Ok((
        SphereModel {
            center,
            radius,
            rmse,
        },
        cloud.select(&inliers),
        cloud.select(&outliers),
    ))
}

/// Extracts Euclidean clusters via BFS over the `tolerance`-radius neighbor graph.
///
/// Returns `(labeled_cloud, clusters)` where `labeled_cloud` keeps points belonging to valid
/// clusters (`min_size <= len <= max_size`) and stores their 1-based cluster ID in `intensities`.
pub fn euclidean_clusters(
    cloud: &PointCloud,
    tolerance: f32,
    min_size: usize,
    max_size: usize,
) -> Result<(PointCloud, Vec<ClusterInfo>), CloudOpError> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(CloudOpError::InvalidParam(
            "cluster tolerance must be finite and greater than 0".into(),
        ));
    }
    if cloud.is_empty() {
        return Ok((PointCloud::default(), Vec::new()));
    }
    let tree = KdTree3::build(&cloud.positions);
    let mut visited = vec![false; cloud.len()];
    let mut queue = VecDeque::new();
    let mut kept_indices = Vec::new();
    let mut kept_labels = Vec::new();
    let mut clusters = Vec::new();

    for i in 0..cloud.len() {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        queue.push_back(i);
        let mut members = Vec::new();
        while let Some(cur) = queue.pop_front() {
            members.push(cur);
            for (nbr, _) in tree.within_radius(cloud.positions[cur], tolerance) {
                if !visited[nbr] {
                    visited[nbr] = true;
                    queue.push_back(nbr);
                }
            }
        }
        if members.len() >= min_size && members.len() <= max_size {
            let id = (clusters.len() + 1) as u32;
            let pts: Vec<[f32; 3]> = members.iter().map(|&idx| cloud.positions[idx]).collect();
            let bounds = Aabb3::from_points(&pts).unwrap();
            let mut sum = [0.0f64; 3];
            for &p in &pts {
                sum[0] += p[0] as f64;
                sum[1] += p[1] as f64;
                sum[2] += p[2] as f64;
            }
            let inv = 1.0 / pts.len() as f64;
            clusters.push(ClusterInfo {
                id,
                point_count: pts.len(),
                centroid: [
                    (sum[0] * inv) as f32,
                    (sum[1] * inv) as f32,
                    (sum[2] * inv) as f32,
                ],
                bounds,
            });
            for idx in members {
                kept_indices.push(idx);
                kept_labels.push(id as f32);
            }
        }
    }

    let mut labeled = cloud.select(&kept_indices);
    labeled.intensities = Some(kept_labels);
    Ok((labeled, clusters))
}

fn refit_plane_pca(points: &[[f32; 3]], indices: &[usize]) -> ([f64; 3], f64) {
    let mut mean = [0.0; 3];
    for &i in indices {
        mean = add3(mean, to_f64(points[i]));
    }
    mean = scale3(mean, 1.0 / indices.len().max(1) as f64);
    let mut cov = [[0.0; 3]; 3];
    for &i in indices {
        let d = sub3(to_f64(points[i]), mean);
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }
    let (_, evecs) = jacobi_eigen_3x3(&cov);
    let normal = normalize3([evecs[0][0], evecs[1][0], evecs[2][0]]);
    let d = -dot3(normal, mean);
    (normal, d)
}

/// Algebraic least-squares sphere refit solving `2 * p · c + k = ||p||^2` where
/// `k = r^2 - ||c||^2`.
fn refit_sphere_ls(points: &[[f32; 3]], indices: &[usize]) -> Option<([f64; 3], f64)> {
    if indices.len() < 4 {
        return None;
    }
    let mut ata = [0.0f64; 16];
    let mut atb = [0.0f64; 4];
    for &idx in indices {
        let p = to_f64(points[idx]);
        let row = [2.0 * p[0], 2.0 * p[1], 2.0 * p[2], 1.0];
        let b = dot3(p, p);
        for r in 0..4 {
            atb[r] += row[r] * b;
            for c in 0..4 {
                ata[r * 4 + c] += row[r] * row[c];
            }
        }
    }
    let sol = solve_linear_dense(&ata, &atb, 4)?;
    let center = [sol[0], sol[1], sol[2]];
    let r2 = sol[3] + dot3(center, center);
    if !r2.is_finite() || r2 <= 1e-12 {
        return None;
    }
    Some((center, r2.sqrt()))
}

fn sphere_from_4_points(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
) -> Option<([f64; 3], f64)> {
    let p0_sq = dot3(p0, p0);
    let rows = [sub3(p1, p0), sub3(p2, p0), sub3(p3, p0)];
    let rhs = [
        0.5 * (dot3(p1, p1) - p0_sq),
        0.5 * (dot3(p2, p2) - p0_sq),
        0.5 * (dot3(p3, p3) - p0_sq),
    ];
    let det = det3(&rows);
    if det.abs() < 1e-10 {
        return None;
    }
    let cx = det3(&[
        [rhs[0], rows[0][1], rows[0][2]],
        [rhs[1], rows[1][1], rows[1][2]],
        [rhs[2], rows[2][1], rows[2][2]],
    ]) / det;
    let cy = det3(&[
        [rows[0][0], rhs[0], rows[0][2]],
        [rows[1][0], rhs[1], rows[1][2]],
        [rows[2][0], rhs[2], rows[2][2]],
    ]) / det;
    let cz = det3(&[
        [rows[0][0], rows[0][1], rhs[0]],
        [rows[1][0], rows[1][1], rhs[1]],
        [rows[2][0], rows[2][1], rhs[2]],
    ]) / det;
    let center = [cx, cy, cz];
    let radius = norm3(sub3(p0, center));
    if !radius.is_finite() || radius <= 1e-6 {
        return None;
    }
    Some((center, radius))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision3d::point_cloud::{SyntheticShape, synthetic};

    #[test]
    fn ransac_plane_fits_z_zero_plane_and_separates_outliers() {
        let mut cloud = synthetic(SyntheticShape::Plane, 300, 10.0, 0.01, 7);
        for k in 0..20 {
            cloud.positions.push([k as f32 * 0.2, 0.0, 5.0]);
            if let Some(ns) = cloud.normals.as_mut() {
                ns.push([0.0, 0.0, 1.0]);
            }
        }
        let (model, inliers, outliers) = fit_plane_ransac(&cloud, 0.1, 200, 1).unwrap();
        assert!((model.normal[2].abs() - 1.0).abs() < 0.02);
        assert!(model.rmse < 0.05);
        assert_eq!(inliers.len(), 300);
        assert_eq!(outliers.len(), 20);
    }

    #[test]
    fn ransac_sphere_refits_noisy_sphere_accurately() {
        let cloud = synthetic(SyntheticShape::Sphere, 400, 10.0, 0.02, 11);
        let (model, inliers, _) = fit_sphere_ransac(&cloud, 0.2, 200, 3).unwrap();
        assert!((model.radius - 5.0).abs() < 0.05, "radius={}", model.radius);
        assert!(norm3(model.center) < 0.05, "center={:?}", model.center);
        assert!(inliers.len() > 380);
    }

    #[test]
    fn euclidean_clusters_separates_two_blobs() {
        let mut pts = Vec::new();
        for x in 0..5 {
            for y in 0..5 {
                pts.push([x as f32 * 0.2, y as f32 * 0.2, 0.0]);
                pts.push([10.0 + x as f32 * 0.2, y as f32 * 0.2, 0.0]);
            }
        }
        let cloud = PointCloud::new(pts);
        let (labeled, clusters) = euclidean_clusters(&cloud, 0.5, 5, 1000).unwrap();
        assert_eq!(clusters.len(), 2);
        assert_eq!(labeled.len(), 50);
    }
}
