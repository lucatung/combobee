//! Planar homography, Rodrigues conversions, Zhang's closed-form initialization, and
//! Levenberg-Marquardt nonlinear camera calibration.

use crate::vision3d::math::{
    cross3, mul_mat3, mul_mat3_vec, norm3, scale3, smallest_eigenvector_sym, solve_linear_dense,
};

use super::{BoardGeometry, CalibError, CalibResult, CameraModel, Checkerboard};

/// Converts a Rodrigues rotation vector `[wx, wy, wz]` into a 3×3 rotation matrix.
pub fn rodrigues(rvec: [f64; 3]) -> [[f64; 3]; 3] {
    let [wx, wy, wz] = rvec;
    let theta = (wx * wx + wy * wy + wz * wz).sqrt();
    if theta < 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let c = theta.cos();
    let s = theta.sin();
    let t = 1.0 - c;
    let nx = wx / theta;
    let ny = wy / theta;
    let nz = wz / theta;
    [
        [c + nx * nx * t, nx * ny * t - nz * s, nx * nz * t + ny * s],
        [ny * nx * t + nz * s, c + ny * ny * t, ny * nz * t - nx * s],
        [nz * nx * t - ny * s, nz * ny * t + nx * s, c + nz * nz * t],
    ]
}

/// Converts a 3×3 rotation matrix into a Rodrigues angle-axis vector `[wx, wy, wz]`.
pub fn mat_to_rodrigues(r: &[[f64; 3]; 3]) -> [f64; 3] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let cos_th = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
    let theta = cos_th.acos();
    if theta.abs() < 1e-10 {
        return [0.0, 0.0, 0.0];
    }
    let s = theta.sin();
    if (std::f64::consts::PI - theta).abs() < 1e-5 || s.abs() < 1e-5 {
        // Near 180°: R + I = 2 * n * n^T; extract axis from the column with largest diagonal entry.
        let d0 = ((r[0][0] + 1.0) * 0.5).max(0.0);
        let d1 = ((r[1][1] + 1.0) * 0.5).max(0.0);
        let d2 = ((r[2][2] + 1.0) * 0.5).max(0.0);
        let axis = if d0 >= d1 && d0 >= d2 {
            let x = d0.sqrt();
            if x < 1e-12 {
                [1.0, 0.0, 0.0]
            } else {
                [
                    x,
                    (r[0][1] + r[1][0]) / (4.0 * x),
                    (r[0][2] + r[2][0]) / (4.0 * x),
                ]
            }
        } else if d1 >= d2 {
            let y = d1.sqrt();
            if y < 1e-12 {
                [0.0, 1.0, 0.0]
            } else {
                [
                    (r[0][1] + r[1][0]) / (4.0 * y),
                    y,
                    (r[1][2] + r[2][1]) / (4.0 * y),
                ]
            }
        } else {
            let z = d2.sqrt();
            if z < 1e-12 {
                [0.0, 0.0, 1.0]
            } else {
                [
                    (r[0][2] + r[2][0]) / (4.0 * z),
                    (r[1][2] + r[2][1]) / (4.0 * z),
                    z,
                ]
            }
        };
        let len = norm3(axis).max(1e-12);
        return scale3(axis, theta / len);
    }
    let scale = theta / (2.0 * s);
    [
        scale * (r[2][1] - r[1][2]),
        scale * (r[0][2] - r[2][0]),
        scale * (r[1][0] - r[0][1]),
    ]
}

/// Projects a planar world point `(xw, yw, 0)` to pixel coordinates `[u, v]`.
pub fn project_point(
    xw: f64,
    yw: f64,
    rvec: [f64; 3],
    tvec: [f64; 3],
    cam: &CameraModel,
) -> [f64; 2] {
    let r = rodrigues(rvec);
    let xc = r[0][0] * xw + r[0][1] * yw + tvec[0];
    let yc = r[1][0] * xw + r[1][1] * yw + tvec[1];
    let zc = r[2][0] * xw + r[2][1] * yw + tvec[2];
    if zc.abs() < 1e-12 {
        return [0.0, 0.0];
    }
    let x = xc / zc;
    let y = yc / zc;
    let r2 = x * x + y * y;
    let radial = 1.0 + cam.k1 * r2 + cam.k2 * r2 * r2;
    let xp = x * radial + 2.0 * cam.p1 * x * y + cam.p2 * (r2 + 2.0 * x * x);
    let yp = y * radial + cam.p1 * (r2 + 2.0 * y * y) + 2.0 * cam.p2 * x * y;
    [cam.fx * xp + cam.cx, cam.fy * yp + cam.cy]
}

/// Computes a planar homography `H` (`[u, v, 1]^T ~ H * [xw, yw, 1]^T`) via normalized DLT.
pub fn compute_homography(world: &[[f64; 2]], image: &[[f64; 2]]) -> Option<[[f64; 3]; 3]> {
    let n = world.len();
    if n < 4 || image.len() != n {
        return None;
    }
    let (wn, ts) = normalize_2d(world);
    let (imn, td) = normalize_2d(image);

    let mut ata = [[0.0; 9]; 9];
    for i in 0..n {
        let (sx, sy) = (wn[i][0], wn[i][1]);
        let (dx, dy) = (imn[i][0], imn[i][1]);
        let r0 = [sx, sy, 1.0, 0.0, 0.0, 0.0, -dx * sx, -dx * sy, -dx];
        let r1 = [0.0, 0.0, 0.0, sx, sy, 1.0, -dy * sx, -dy * sy, -dy];
        for r in [r0, r1] {
            for a in 0..9 {
                for b in 0..9 {
                    ata[a][b] += r[a] * r[b];
                }
            }
        }
    }

    let h = smallest_eigenvector_sym(&ata)?;
    let hn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]];
    let td_inv = [
        [1.0 / td[0][0], 0.0, -td[0][2] / td[0][0]],
        [0.0, 1.0 / td[1][1], -td[1][2] / td[1][1]],
        [0.0, 0.0, 1.0],
    ];
    let mut h_mat = mul_mat3(&td_inv, &mul_mat3(&hn, &ts));
    if h_mat[2][2].abs() > 1e-12 {
        let inv = 1.0 / h_mat[2][2];
        for row in &mut h_mat {
            for v in row {
                *v *= inv;
            }
        }
    }
    Some(h_mat)
}

/// Calibrates camera intrinsics, distortion, and per-view extrinsics from 3+ checkerboard views
/// using Zhang's method followed by Levenberg-Marquardt nonlinear refinement.
///
/// # Errors
///
/// Fails when fewer than 3 views are provided, square dimensions are non-positive, or the linear
/// initialization is degenerate.
pub fn calibrate_camera(
    boards: &[Checkerboard],
    geom: BoardGeometry,
) -> Result<CalibResult, CalibError> {
    if boards.len() < 3 {
        return Err(CalibError::NotEnoughViews);
    }
    if !geom.square_width.is_finite()
        || !geom.square_height.is_finite()
        || geom.square_width <= 0.0
        || geom.square_height <= 0.0
    {
        return Err(CalibError::InvalidParam(
            "square_width and square_height must be finite and positive".into(),
        ));
    }

    let mut homographies = Vec::with_capacity(boards.len());
    let mut world_sets = Vec::with_capacity(boards.len());
    let mut image_sets = Vec::with_capacity(boards.len());

    for board in boards {
        let mut world = Vec::new();
        let mut image = Vec::new();
        for row in &board.cells {
            for pt in row {
                world.push([
                    pt.grid_col as f64 * geom.square_width,
                    pt.grid_row as f64 * geom.square_height,
                ]);
                image.push([pt.x, pt.y]);
            }
        }
        let h = compute_homography(&world, &image)
            .ok_or_else(|| CalibError::CalibrationFailed("homography estimation failed".into()))?;
        homographies.push(h);
        world_sets.push(world);
        image_sets.push(image);
    }

    // Zhang's V * b = 0 system (6 unknowns) solved via V^T V smallest eigenvector.
    let mut vtv = [[0.0; 6]; 6];
    for h in &homographies {
        let v01 = v_row(h, 0, 1);
        let v00 = v_row(h, 0, 0);
        let v11 = v_row(h, 1, 1);
        let diff = [
            v00[0] - v11[0],
            v00[1] - v11[1],
            v00[2] - v11[2],
            v00[3] - v11[3],
            v00[4] - v11[4],
            v00[5] - v11[5],
        ];
        for r in [v01, diff] {
            for a in 0..6 {
                for b in 0..6 {
                    vtv[a][b] += r[a] * r[b];
                }
            }
        }
    }

    let mut b = smallest_eigenvector_sym(&vtv)
        .ok_or_else(|| CalibError::CalibrationFailed("failed to solve intrinsics".into()))?;
    if b[0] < 0.0 {
        for v in &mut b {
            *v = -*v;
        }
    }
    let mut cam = extract_initial_intrinsics(&b).ok_or_else(|| {
        CalibError::CalibrationFailed("degenerate views: cannot extract initial intrinsics".into())
    })?;

    let k_inv = [
        [1.0 / cam.fx, 0.0, -cam.cx / cam.fx],
        [0.0, 1.0 / cam.fy, -cam.cy / cam.fy],
        [0.0, 0.0, 1.0],
    ];
    let mut rvecs = Vec::with_capacity(boards.len());
    let mut tvecs = Vec::with_capacity(boards.len());
    for h in &homographies {
        let h0 = [h[0][0], h[1][0], h[2][0]];
        let h1 = [h[0][1], h[1][1], h[2][1]];
        let h2 = [h[0][2], h[1][2], h[2][2]];
        let kh0 = mul_mat3_vec(&k_inv, h0);
        let kh1 = mul_mat3_vec(&k_inv, h1);
        let kh2 = mul_mat3_vec(&k_inv, h2);
        let lambda = 1.0 / (norm3(kh0) * 0.5 + norm3(kh1) * 0.5).max(1e-12);
        let mut r0 = scale3(kh0, lambda);
        let mut r1 = scale3(kh1, lambda);
        let mut t = scale3(kh2, lambda);
        if t[2] < 0.0 {
            r0 = scale3(r0, -1.0);
            r1 = scale3(r1, -1.0);
            t = scale3(t, -1.0);
        }
        let r2 = cross3(r0, r1);
        let r_raw = [
            [r0[0], r1[0], r2[0]],
            [r0[1], r1[1], r2[1]],
            [r0[2], r1[2], r2[2]],
        ];
        let r_ortho = orthonormalize_so3(&r_raw);
        rvecs.push(mat_to_rodrigues(&r_ortho));
        tvecs.push(t);
    }

    refine_lm(&world_sets, &image_sets, &mut cam, &mut rvecs, &mut tvecs);

    let mut rms_per_image = Vec::with_capacity(boards.len());
    let mut total_sq = 0.0;
    let mut total_pts = 0usize;
    for i in 0..boards.len() {
        let mut img_sq = 0.0;
        for (w, im) in world_sets[i].iter().zip(&image_sets[i]) {
            let p = project_point(w[0], w[1], rvecs[i], tvecs[i], &cam);
            let dx = p[0] - im[0];
            let dy = p[1] - im[1];
            img_sq += dx * dx + dy * dy;
        }
        let n = world_sets[i].len();
        rms_per_image.push((img_sq / n as f64).sqrt());
        total_sq += img_sq;
        total_pts += n;
    }

    Ok(CalibResult {
        camera: cam,
        rms_error: (total_sq / total_pts as f64).sqrt(),
        rms_per_image,
        rvecs,
        tvecs,
    })
}

fn normalize_2d(pts: &[[f64; 2]]) -> (Vec<[f64; 2]>, [[f64; 3]; 3]) {
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let mean_dist = pts
        .iter()
        .map(|p| (p[0] - mx).hypot(p[1] - my))
        .sum::<f64>()
        / n;
    let scale = if mean_dist > 1e-12 {
        std::f64::consts::SQRT_2 / mean_dist
    } else {
        1.0
    };
    let norm = pts
        .iter()
        .map(|p| [(p[0] - mx) * scale, (p[1] - my) * scale])
        .collect();
    let t = [
        [scale, 0.0, -scale * mx],
        [0.0, scale, -scale * my],
        [0.0, 0.0, 1.0],
    ];
    (norm, t)
}

fn v_row(h: &[[f64; 3]; 3], i: usize, j: usize) -> [f64; 6] {
    let (h0p, h1p, h2p) = (h[0][i], h[1][i], h[2][i]);
    let (h0q, h1q, h2q) = (h[0][j], h[1][j], h[2][j]);
    [
        h0p * h0q,
        h0p * h1q + h1p * h0q,
        h1p * h1q,
        h2p * h0q + h0p * h2q,
        h2p * h1q + h1p * h2q,
        h2p * h2q,
    ]
}

fn extract_initial_intrinsics(b: &[f64; 6]) -> Option<CameraModel> {
    let (b11, b12, b22, b13, b23, b33) = (b[0], b[1], b[2], b[3], b[4], b[5]);
    let denom = b11 * b22 - b12 * b12;
    if b11 <= 0.0 || denom <= 0.0 {
        return None;
    }
    let cy = (b12 * b13 - b11 * b23) / denom;
    let lambda = b33 - (b13 * b13 + cy * (b12 * b13 - b11 * b23)) / b11;
    if lambda <= 0.0 {
        return None;
    }
    let fx = (lambda / b11).sqrt();
    let fy = (lambda * b11 / denom).sqrt();
    let skew = -b12 * fx * fx * fy / lambda;
    let cx = skew * cy / fy - b13 * fx * fx / lambda;
    if ![fx, fy, cx, cy].iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(CameraModel {
        fx,
        fy,
        cx,
        cy,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    })
}

fn orthonormalize_so3(r: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c0 = [r[0][0], r[1][0], r[2][0]];
    let c1 = [r[0][1], r[1][1], r[2][1]];
    let u0 = scale3(c0, 1.0 / norm3(c0).max(1e-12));
    let dot = u0[0] * c1[0] + u0[1] * c1[1] + u0[2] * c1[2];
    let orth1 = [
        c1[0] - dot * u0[0],
        c1[1] - dot * u0[1],
        c1[2] - dot * u0[2],
    ];
    let u1 = scale3(orth1, 1.0 / norm3(orth1).max(1e-12));
    let u2 = cross3(u0, u1);
    [
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ]
}

fn refine_lm(
    world_sets: &[Vec<[f64; 2]>],
    image_sets: &[Vec<[f64; 2]>],
    cam: &mut CameraModel,
    rvecs: &mut [[f64; 3]],
    tvecs: &mut [[f64; 3]],
) {
    let n_views = world_sets.len();
    let n_params = 8 + 6 * n_views;
    let mut params = pack_params(cam, rvecs, tvecs);
    let mut lambda = 1e-3;
    let mut cost = residual_cost(world_sets, image_sets, &params);

    for _ in 0..30 {
        let mut jtj = vec![0.0; n_params * n_params];
        let mut jtr = vec![0.0; n_params];
        let eps = 1e-6;

        let base_res = residuals(world_sets, image_sets, &params);
        let n_res = base_res.len();
        let mut jac_col = vec![0.0; n_res];
        let mut cols = Vec::with_capacity(n_params);
        for p in 0..n_params {
            let orig = params[p];
            let step = eps * orig.abs().max(1.0);
            params[p] = orig + step;
            let pert = residuals(world_sets, image_sets, &params);
            params[p] = orig;
            for k in 0..n_res {
                jac_col[k] = (pert[k] - base_res[k]) / step;
            }
            cols.push(jac_col.clone());
        }

        for a in 0..n_params {
            let mut sum_r = 0.0;
            for k in 0..n_res {
                sum_r += cols[a][k] * base_res[k];
            }
            jtr[a] = -sum_r;
            for b in a..n_params {
                let s: f64 = cols[a].iter().zip(&cols[b]).map(|(x, y)| x * y).sum();
                jtj[a * n_params + b] = s;
                jtj[b * n_params + a] = s;
            }
        }
        for a in 0..n_params {
            jtj[a * n_params + a] *= 1.0 + lambda;
            jtj[a * n_params + a] += lambda * 1e-6;
        }

        let Some(delta) = solve_linear_dense(&jtj, &jtr, n_params) else {
            lambda *= 10.0;
            continue;
        };
        let cand: Vec<f64> = params.iter().zip(&delta).map(|(p, d)| p + d).collect();
        let cand_cost = residual_cost(world_sets, image_sets, &cand);
        if cand_cost < cost {
            let improvement = cost - cand_cost;
            params = cand;
            cost = cand_cost;
            lambda = (lambda * 0.3).max(1e-9);
            if improvement < 1e-10 {
                break;
            }
        } else {
            lambda *= 5.0;
        }
    }

    unpack_params(&params, cam, rvecs, tvecs);
}

fn pack_params(cam: &CameraModel, rvecs: &[[f64; 3]], tvecs: &[[f64; 3]]) -> Vec<f64> {
    let mut p = vec![
        cam.fx, cam.fy, cam.cx, cam.cy, cam.k1, cam.k2, cam.p1, cam.p2,
    ];
    for i in 0..rvecs.len() {
        p.extend_from_slice(&rvecs[i]);
        p.extend_from_slice(&tvecs[i]);
    }
    p
}

fn unpack_params(p: &[f64], cam: &mut CameraModel, rvecs: &mut [[f64; 3]], tvecs: &mut [[f64; 3]]) {
    cam.fx = p[0];
    cam.fy = p[1];
    cam.cx = p[2];
    cam.cy = p[3];
    cam.k1 = p[4];
    cam.k2 = p[5];
    cam.p1 = p[6];
    cam.p2 = p[7];
    for i in 0..rvecs.len() {
        let base = 8 + i * 6;
        rvecs[i] = [p[base], p[base + 1], p[base + 2]];
        tvecs[i] = [p[base + 3], p[base + 4], p[base + 5]];
    }
}

fn residuals(world_sets: &[Vec<[f64; 2]>], image_sets: &[Vec<[f64; 2]>], p: &[f64]) -> Vec<f64> {
    let cam = CameraModel {
        fx: p[0],
        fy: p[1],
        cx: p[2],
        cy: p[3],
        k1: p[4],
        k2: p[5],
        p1: p[6],
        p2: p[7],
    };
    let mut res = Vec::new();
    for i in 0..world_sets.len() {
        let base = 8 + i * 6;
        let rvec = [p[base], p[base + 1], p[base + 2]];
        let tvec = [p[base + 3], p[base + 4], p[base + 5]];
        for (w, im) in world_sets[i].iter().zip(&image_sets[i]) {
            let proj = project_point(w[0], w[1], rvec, tvec, &cam);
            res.push(proj[0] - im[0]);
            res.push(proj[1] - im[1]);
        }
    }
    res
}

fn residual_cost(world_sets: &[Vec<[f64; 2]>], image_sets: &[Vec<[f64; 2]>], p: &[f64]) -> f64 {
    residuals(world_sets, image_sets, p)
        .into_iter()
        .map(|r| r * r)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision2d::calibration::GridPoint;

    #[test]
    fn mat_to_rodrigues_handles_180_degree_rotations_around_any_axis() {
        for axis in [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.6, 0.8, 0.0],
        ] {
            let rvec = scale3(axis, std::f64::consts::PI);
            let r = rodrigues(rvec);
            let recovered = mat_to_rodrigues(&r);
            let r_back = rodrigues(recovered);
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (r[i][j] - r_back[i][j]).abs() < 1e-6,
                        "mismatch for axis {axis:?}: {r:?} vs {r_back:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn calibrate_camera_recovers_synthetic_intrinsics_and_distortion() {
        let gt = CameraModel {
            fx: 620.0,
            fy: 615.0,
            cx: 320.0,
            cy: 240.0,
            k1: -0.12,
            k2: 0.03,
            p1: 0.001,
            p2: -0.001,
        };
        let geom = BoardGeometry {
            square_width: 20.0,
            square_height: 20.0,
        };
        let poses = [
            ([0.25, -0.15, 0.05], [-50.0, -40.0, 420.0]),
            ([-0.20, 0.28, -0.10], [-45.0, -35.0, 460.0]),
            ([0.15, 0.22, 0.30], [-60.0, -30.0, 390.0]),
            ([-0.28, -0.18, 0.15], [-40.0, -50.0, 440.0]),
        ];

        let mut boards = Vec::new();
        for (rvec, tvec) in poses {
            let mut cells = Vec::new();
            for r in 0..5 {
                let mut row = Vec::new();
                for c in 0..6 {
                    let pt = project_point(
                        c as f64 * geom.square_width,
                        r as f64 * geom.square_height,
                        rvec,
                        tvec,
                        &gt,
                    );
                    row.push(GridPoint {
                        grid_col: c,
                        grid_row: r,
                        x: pt[0],
                        y: pt[1],
                    });
                }
                cells.push(row);
            }
            boards.push(Checkerboard { cells });
        }

        let result = calibrate_camera(&boards, geom).unwrap();
        assert!(result.rms_error < 1e-2, "rms={}", result.rms_error);
        assert!((result.camera.fx - gt.fx).abs() < 1.0);
        assert!((result.camera.fy - gt.fy).abs() < 1.0);
        assert!((result.camera.cx - gt.cx).abs() < 1.0);
        assert!((result.camera.cy - gt.cy).abs() < 1.0);
        assert!((result.camera.k1 - gt.k1).abs() < 0.01);
    }
}
