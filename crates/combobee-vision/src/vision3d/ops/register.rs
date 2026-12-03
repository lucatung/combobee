//! Point cloud registration (ICP) and deviation distance maps.

use crate::vision3d::math::{
    KdTree3, add3, cross3, dot3, kabsch_rigid, mul_mat3, mul_mat3_vec, norm3,
    rotation_from_euler_deg, scale3, solve_linear_6x6, sub3,
};
use crate::vision3d::point_cloud::PointCloud;

use super::{CloudOpError, DeviationStats, IcpMode, IcpResult, apply_rt, estimate_normals, to_f64};

/// Registers `source` onto `target` using Point-to-Point (Kabsch-Umeyama SVD) or Point-to-Plane
/// (linearized 6-DoF Gauss-Newton) Iterative Closest Point (ICP).
///
/// # Errors
///
/// Fails with [`CloudOpError::FittingFailed`] if fewer than 3 correspondences are found within
/// `max_correspondence_dist` on the first iteration.
pub fn icp(
    source: &PointCloud,
    target: &PointCloud,
    mode: IcpMode,
    max_iterations: usize,
    max_correspondence_dist: f32,
    tolerance: f64,
) -> Result<IcpResult, CloudOpError> {
    if source.is_empty() || target.is_empty() {
        return Err(CloudOpError::EmptyCloud);
    }
    if max_iterations == 0 || !max_correspondence_dist.is_finite() || max_correspondence_dist <= 0.0
    {
        return Err(CloudOpError::InvalidParam(
            "ICP max_iterations and max_correspondence_dist must be positive".into(),
        ));
    }

    let target_with_normals;
    let target_ref = if mode == IcpMode::PointToPlane && target.normals.is_none() {
        target_with_normals = estimate_normals(target, 12.min(target.len()), [0.0, 0.0, 1e6])?;
        &target_with_normals
    } else {
        target
    };

    let tree = KdTree3::build(&target_ref.positions);
    let max_d2 = max_correspondence_dist * max_correspondence_dist;

    let mut total_r = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut total_t = [0.0; 3];
    let mut current_pts = source.positions.clone();
    let mut prev_rmse = f64::INFINITY;
    let mut last_rmse = 0.0;
    let mut iters = 0usize;
    let mut matched_any = false;

    for iter in 0..max_iterations {
        iters = iter + 1;
        let mut src_corr = Vec::new();
        let mut dst_corr = Vec::new();
        let mut dst_norm = Vec::new();
        let mut sq_sum = 0.0;

        for &p in &current_pts {
            if let Some((idx, d2)) = tree.nearest_one(p)
                && d2 <= max_d2
            {
                src_corr.push(p);
                dst_corr.push(target_ref.positions[idx]);
                if let Some(ns) = &target_ref.normals {
                    dst_norm.push(ns[idx]);
                }
                sq_sum += d2 as f64;
            }
        }
        if src_corr.len() < 3 {
            if !matched_any {
                return Err(CloudOpError::FittingFailed(
                    "ICP found fewer than 3 correspondences within max_correspondence_dist".into(),
                ));
            }
            break;
        }
        matched_any = true;
        last_rmse = (sq_sum / src_corr.len() as f64).sqrt();

        let (step_r, step_t) = match mode {
            IcpMode::PointToPoint => kabsch_rigid(&src_corr, &dst_corr),
            IcpMode::PointToPlane => point_to_plane_step(&src_corr, &dst_corr, &dst_norm)
                .unwrap_or_else(|| kabsch_rigid(&src_corr, &dst_corr)),
        };

        total_r = mul_mat3(&step_r, &total_r);
        total_t = add3(mul_mat3_vec(&step_r, total_t), step_t);

        for p in &mut current_pts {
            let q = add3(mul_mat3_vec(&step_r, to_f64(*p)), step_t);
            *p = [q[0] as f32, q[1] as f32, q[2] as f32];
        }

        if (prev_rmse - last_rmse).abs() < tolerance {
            break;
        }
        prev_rmse = last_rmse;
    }

    let aligned = apply_rt(source, &total_r, total_t);
    Ok(IcpResult {
        rotation: total_r,
        translation: total_t,
        rmse: last_rmse,
        iterations: iters,
        aligned,
    })
}

/// Computes signed distances from every point in `cloud` to the plane `dot(normal, p) + d = 0`,
/// storing the signed distance in `intensities`. Both `normal` and `d` are normalized by
/// `||normal||` so non-unit plane equations yield true Euclidean distances.
pub fn distance_to_plane(
    cloud: &PointCloud,
    normal: [f64; 3],
    d: f64,
) -> Result<(PointCloud, DeviationStats), CloudOpError> {
    if cloud.is_empty() {
        return Err(CloudOpError::EmptyCloud);
    }
    let len = norm3(normal);
    if !len.is_finite() || len < 1e-9 || !d.is_finite() {
        return Err(CloudOpError::InvalidParam(
            "plane normal must be finite and non-zero, and d must be finite".into(),
        ));
    }
    let inv_len = 1.0 / len;
    let n = scale3(normal, inv_len);
    let d_norm = d * inv_len;
    let dists: Vec<f32> = cloud
        .positions
        .iter()
        .map(|&p| (dot3(n, to_f64(p)) + d_norm) as f32)
        .collect();
    let stats = deviation_stats(&dists);
    let mut out = cloud.clone();
    out.intensities = Some(dists);
    Ok((out, stats))
}

/// Computes Euclidean nearest-neighbor distance from every point in `source` to `target`,
/// storing the distances in `source.intensities`.
pub fn distance_to_cloud(
    source: &PointCloud,
    target: &PointCloud,
) -> Result<(PointCloud, DeviationStats), CloudOpError> {
    if source.is_empty() || target.is_empty() {
        return Err(CloudOpError::EmptyCloud);
    }
    let tree = KdTree3::build(&target.positions);
    let dists: Vec<f32> = source
        .positions
        .iter()
        .map(|&p| tree.nearest_one(p).map_or(0.0, |(_, d2)| d2.sqrt()))
        .collect();
    let stats = deviation_stats(&dists);
    let mut out = source.clone();
    out.intensities = Some(dists);
    Ok((out, stats))
}

fn point_to_plane_step(
    src: &[[f32; 3]],
    dst: &[[f32; 3]],
    normals: &[[f32; 3]],
) -> Option<([[f64; 3]; 3], [f64; 3])> {
    let mut ata = [[0.0; 6]; 6];
    let mut atb = [0.0; 6];
    for i in 0..src.len() {
        let p = to_f64(src[i]);
        let q = to_f64(dst[i]);
        let n = to_f64(normals[i]);
        let c = cross3(p, n);
        let a = [c[0], c[1], c[2], n[0], n[1], n[2]];
        let b = dot3(sub3(q, p), n);
        for r in 0..6 {
            atb[r] += a[r] * b;
            for col in 0..6 {
                ata[r][col] += a[r] * a[col];
            }
        }
    }
    for (i, row) in ata.iter_mut().enumerate() {
        row[i] += 1e-6;
    }
    let x = solve_linear_6x6(&ata, &atb)?;
    let r = rotation_from_euler_deg(x[0].to_degrees(), x[1].to_degrees(), x[2].to_degrees());
    let t = [x[3], x[4], x[5]];
    Some((r, t))
}

fn deviation_stats(dists: &[f32]) -> DeviationStats {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut sum = 0.0;
    let mut sq = 0.0;
    for &d in dists {
        let v = d as f64;
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        sum += v;
        sq += v * v;
    }
    let n = dists.len().max(1) as f64;
    DeviationStats {
        min,
        max,
        mean: sum / n,
        rmse: (sq / n).sqrt(),
        span: max - min,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision3d::ops::transform_cloud;
    use crate::vision3d::point_cloud::{SyntheticShape, synthetic};

    #[test]
    fn icp_aligns_shifted_and_rotated_box_and_fails_when_disjoint() {
        let target = synthetic(SyntheticShape::Box, 400, 10.0, 0.0, 3);
        let source = transform_cloud(&target, [0.4, -0.3, 0.2], 4.0, -3.0, 5.0).unwrap();
        let res = icp(&source, &target, IcpMode::PointToPoint, 40, 2.0, 1e-5).unwrap();
        assert!(res.rmse < 0.2, "icp rmse={}", res.rmse);

        let far = transform_cloud(&target, [500.0, 0.0, 0.0], 0.0, 0.0, 0.0).unwrap();
        assert!(matches!(
            icp(&far, &target, IcpMode::PointToPoint, 10, 1.0, 1e-5),
            Err(CloudOpError::FittingFailed(_))
        ));
    }

    #[test]
    fn distance_to_plane_normalizes_both_normal_and_offset() {
        let cloud = PointCloud::new(vec![[0.0, 0.0, 2.0], [0.0, 0.0, 5.0]]);
        // Plane 2z - 4 = 0 is z = 2, so distances are 0 and 3.
        let (out, stats) = distance_to_plane(&cloud, [0.0, 0.0, 2.0], -4.0).unwrap();
        let ints = out.intensities.unwrap();
        assert!((ints[0] - 0.0).abs() < 1e-5);
        assert!((ints[1] - 3.0).abs() < 1e-5);
        assert!((stats.max - 3.0).abs() < 1e-5);
    }
}
