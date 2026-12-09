//! 3D math primitives, rigid-transform solvers, and a 3D k-d tree wrapper.
//!
//! Uses [`kiddo::ImmutableKdTree`] for high-performance nearest-neighbor and radius search, while
//! keeping 3×3 Jacobi eigendecomposition, Kabsch-Umeyama SVD alignment, and 6×6 dense linear
//! solves self-contained.

use std::num::NonZeroUsize;

use kiddo::{ImmutableKdTree, SquaredEuclidean};

/// Axis-aligned 3D bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb3 {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb3 {
    /// Computes the bounding box of `points`, or `None` when empty.
    pub fn from_points(points: &[[f32; 3]]) -> Option<Self> {
        let first = *points.first()?;
        let mut min = first;
        let mut max = first;
        for &p in &points[1..] {
            for k in 0..3 {
                if p[k] < min[k] {
                    min[k] = p[k];
                }
                if p[k] > max[k] {
                    max[k] = p[k];
                }
            }
        }
        Some(Self { min, max })
    }

    pub fn center(&self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    pub fn extents(&self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    pub fn contains(&self, p: [f32; 3]) -> bool {
        p[0] >= self.min[0]
            && p[0] <= self.max[0]
            && p[1] >= self.min[1]
            && p[1] <= self.max[1]
            && p[2] >= self.min[2]
            && p[2] <= self.max[2]
    }
}

/// High-performance 3D spatial index backed by `kiddo::ImmutableKdTree`.
pub struct KdTree3 {
    tree: Option<ImmutableKdTree<f32, 3>>,
    len: usize,
}

impl KdTree3 {
    /// Builds a balanced k-d tree from `points`. If `points` is empty or cannot be indexed (for
    /// example due to non-finite coordinates), returns an empty tree with `len() == 0`.
    pub fn build(points: &[[f32; 3]]) -> Self {
        let tree = if points.is_empty() || points.iter().any(|p| !p.iter().all(|v| v.is_finite())) {
            None
        } else {
            ImmutableKdTree::new_from_slice(points).ok()
        };
        let len = if tree.is_some() { points.len() } else { 0 };
        Self { tree, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `(point_index, squared_distance)` for the closest point to `query`.
    pub fn nearest_one(&self, query: [f32; 3]) -> Option<(usize, f32)> {
        let tree = self.tree.as_ref()?;
        let nn = tree
            .query(&query)
            .nearest_one::<SquaredEuclidean<f32>>()
            .execute();
        Some((nn.item as usize, nn.distance))
    }

    /// Returns up to `k` nearest neighbors as `(point_index, squared_distance)` sorted by distance.
    pub fn nearest_k(&self, query: [f32; 3], k: usize) -> Vec<(usize, f32)> {
        let Some(tree) = self.tree.as_ref() else {
            return Vec::new();
        };
        let Some(k) = NonZeroUsize::new(k.min(self.len)) else {
            return Vec::new();
        };
        tree.query(&query)
            .nearest_n::<SquaredEuclidean<f32>>(k)
            .execute()
            .into_iter()
            .map(|nn| (nn.item as usize, nn.distance))
            .collect()
    }

    /// Returns all points within Euclidean `radius` of `query` as `(point_index, squared_distance)`.
    pub fn within_radius(&self, query: [f32; 3], radius: f32) -> Vec<(usize, f32)> {
        let Some(tree) = self.tree.as_ref() else {
            return Vec::new();
        };
        if radius < 0.0 {
            return Vec::new();
        }
        let r2 = radius * radius;
        tree.query(&query)
            .within::<SquaredEuclidean<f32>>(r2)
            .unsorted()
            .execute()
            .into_iter()
            .map(|nn| (nn.item as usize, nn.distance))
            .collect()
    }
}

pub fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

pub fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-12 {
        scale3(a, 1.0 / n)
    } else {
        [0.0, 0.0, 0.0]
    }
}

pub fn mul_mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

pub fn mul_mat3_vec(a: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

pub fn transpose3(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

pub fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Builds a 3×3 rotation matrix from intrinsic ZYX / extrinsic XYZ Euler angles in degrees
/// (`Rz(yaw) * Ry(pitch) * Rx(roll)`).
pub fn rotation_from_euler_deg(rx_deg: f64, ry_deg: f64, rz_deg: f64) -> [[f64; 3]; 3] {
    let (sx, cx) = rx_deg.to_radians().sin_cos();
    let (sy, cy) = ry_deg.to_radians().sin_cos();
    let (sz, cz) = rz_deg.to_radians().sin_cos();
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

/// Jacobi eigendecomposition of a symmetric 3×3 matrix.
///
/// Returns `(eigenvalues, eigenvectors)` sorted in ascending eigenvalue order, where column `k` of
/// `eigenvectors` (`[eigenvectors[0][k], eigenvectors[1][k], eigenvectors[2][k]]`) is the unit
/// eigenvector for `eigenvalues[k]`.
#[allow(clippy::needless_range_loop)]
pub fn jacobi_eigen_3x3(sym: &[[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a = *sym;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..64 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-13 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..3 {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
        for row in &mut v {
            let rkp = row[p];
            let rkq = row[q];
            row[p] = c * rkp - s * rkq;
            row[q] = s * rkp + c * rkq;
        }
    }

    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let vals = [
        a[order[0]][order[0]],
        a[order[1]][order[1]],
        a[order[2]][order[2]],
    ];
    let mut vecs = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            vecs[row][col] = v[row][order[col]];
        }
    }
    (vals, vecs)
}

/// Computes the optimal 3D rigid transform `(R, t)` minimizing `sum ||R * src[i] + t - dst[i]||^2`
/// via Kabsch-Umeyama SVD alignment (with reflection guard `det(R) = +1`).
pub fn kabsch_rigid(src: &[[f32; 3]], dst: &[[f32; 3]]) -> ([[f64; 3]; 3], [f64; 3]) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return (
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
        );
    }
    let inv_n = 1.0 / n as f64;
    let mut ms = [0.0; 3];
    let mut md = [0.0; 3];
    for i in 0..n {
        for k in 0..3 {
            ms[k] += src[i][k] as f64;
            md[k] += dst[i][k] as f64;
        }
    }
    ms = scale3(ms, inv_n);
    md = scale3(md, inv_n);

    // Cross-covariance H = sum (dst_i - md) * (src_i - ms)^T
    let mut h = [[0.0; 3]; 3];
    for i in 0..n {
        let ps = [
            src[i][0] as f64 - ms[0],
            src[i][1] as f64 - ms[1],
            src[i][2] as f64 - ms[2],
        ];
        let pd = [
            dst[i][0] as f64 - md[0],
            dst[i][1] as f64 - md[1],
            dst[i][2] as f64 - md[2],
        ];
        for r in 0..3 {
            for c in 0..3 {
                h[r][c] += pd[r] * ps[c];
            }
        }
    }

    // SVD of H = U * S * V^T via eigendecomposition of H^T * H = V * S^2 * V^T.
    let ht = transpose3(&h);
    let hth = mul_mat3(&ht, &h);
    let (evals, v_asc) = jacobi_eigen_3x3(&hth);
    // Reverse to descending singular-value order.
    let mut v = [[0.0; 3]; 3];
    let mut s = [0.0; 3];
    for col in 0..3 {
        let src_col = 2 - col;
        s[col] = evals[src_col].max(0.0).sqrt();
        for row in 0..3 {
            v[row][col] = v_asc[row][src_col];
        }
    }
    // Ensure right-handed V.
    if det3(&v) < 0.0 {
        for row in &mut v {
            row[2] = -row[2];
        }
    }

    let mut u_cols = [[0.0; 3]; 3];
    let mut valid = 0usize;
    for col in 0..3 {
        if s[col] > 1e-10 {
            let vcol = [v[0][col], v[1][col], v[2][col]];
            u_cols[col] = scale3(mul_mat3_vec(&h, vcol), 1.0 / s[col]);
            valid += 1;
        }
    }
    if valid == 0 {
        let t = sub3(md, ms);
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t);
    }
    if valid == 1 {
        let u0 = normalize3(u_cols[0]);
        let trial = if u0[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let u1 = normalize3(cross3(u0, trial));
        let u2 = cross3(u0, u1);
        u_cols = [u0, u1, u2];
    } else if valid == 2 {
        let u0 = normalize3(u_cols[0]);
        let u1 = normalize3(sub3(u_cols[1], scale3(u0, dot3(u0, u_cols[1]))));
        let u2 = cross3(u0, u1);
        u_cols = [u0, u1, u2];
    }
    let mut u = [
        [u_cols[0][0], u_cols[1][0], u_cols[2][0]],
        [u_cols[0][1], u_cols[1][1], u_cols[2][1]],
        [u_cols[0][2], u_cols[1][2], u_cols[2][2]],
    ];
    let mut r = mul_mat3(&u, &transpose3(&v));
    if det3(&r) < 0.0 {
        for row in &mut u {
            row[2] = -row[2];
        }
        r = mul_mat3(&u, &transpose3(&v));
    }
    let t = sub3(md, mul_mat3_vec(&r, ms));
    (r, t)
}

/// Solves a 6×6 linear system `A * x = b` via Gaussian elimination with partial pivoting.
#[allow(clippy::needless_range_loop)]
pub fn solve_linear_6x6(a: &[[f64; 6]; 6], b: &[f64; 6]) -> Option<[f64; 6]> {
    let mut flat = [0.0; 36];
    for r in 0..6 {
        flat[r * 6..(r + 1) * 6].copy_from_slice(&a[r]);
    }
    let sol = solve_linear_dense(&flat, b, 6)?;
    Some([sol[0], sol[1], sol[2], sol[3], sol[4], sol[5]])
}

/// Solves an `n × n` dense linear system `A * x = b` via Gaussian elimination with partial
/// pivoting, where `a` is stored in row-major order.
pub fn solve_linear_dense(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 || a.len() != n * n || b.len() != n {
        return None;
    }
    let mut mat = a.to_vec();
    let mut rhs = b.to_vec();
    for col in 0..n {
        let mut pivot = col;
        let mut max_v = mat[col * n + col].abs();
        for row in (col + 1)..n {
            let v = mat[row * n + col].abs();
            if v > max_v {
                max_v = v;
                pivot = row;
            }
        }
        if max_v < 1e-14 {
            return None;
        }
        if pivot != col {
            for k in col..n {
                mat.swap(col * n + k, pivot * n + k);
            }
            rhs.swap(col, pivot);
        }
        let diag = mat[col * n + col];
        for row in (col + 1)..n {
            let factor = mat[row * n + col] / diag;
            for k in col..n {
                mat[row * n + k] -= factor * mat[col * n + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut sum = rhs[row];
        for k in (row + 1)..n {
            sum -= mat[row * n + k] * x[k];
        }
        x[row] = sum / mat[row * n + row];
    }
    Some(x)
}

/// Jacobi symmetric eigensolver returning the eigenvector corresponding to the smallest
/// eigenvalue of an `N × N` symmetric matrix.
#[allow(clippy::needless_range_loop)]
pub fn smallest_eigenvector_sym<const N: usize>(mat: &[[f64; N]; N]) -> Option<[f64; N]> {
    if N == 0 {
        return None;
    }
    let mut a = *mat;
    let mut v = [[0.0; N]; N];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..(50 * N * N) {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0;
        for i in 0..N {
            for j in (i + 1)..N {
                if a[i][j].abs() > max_off {
                    max_off = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-13 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..N {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
        for row in &mut v {
            let rkp = row[p];
            let rkq = row[q];
            row[p] = c * rkp - s * rkq;
            row[q] = s * rkp + c * rkq;
        }
    }
    let mut best = 0;
    for i in 1..N {
        if a[i][i] < a[best][best] {
            best = i;
        }
    }
    let mut vec = [0.0; N];
    for i in 0..N {
        vec[i] = v[i][best];
    }
    Some(vec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kdtree_finds_exact_nearest_and_radius_neighbors() {
        let pts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
        let tree = KdTree3::build(&pts);
        let (idx, d2) = tree.nearest_one([0.9, 0.0, 0.0]).unwrap();
        assert_eq!(idx, 1);
        assert!((d2 - 0.01).abs() < 1e-5);
        let in_r = tree.within_radius([0.5, 0.0, 0.0], 0.6);
        assert_eq!(in_r.len(), 2);
    }

    #[test]
    fn kabsch_recovers_known_rigid_transform() {
        let src = [
            [0.0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
            [1.0, 1.0, 1.0],
        ];
        let r_gt = rotation_from_euler_deg(15.0, -25.0, 40.0);
        let t_gt = [3.0, -2.0, 5.0];
        let dst: Vec<[f32; 3]> = src
            .iter()
            .map(|p| {
                let q = add3(
                    mul_mat3_vec(&r_gt, [p[0] as f64, p[1] as f64, p[2] as f64]),
                    t_gt,
                );
                [q[0] as f32, q[1] as f32, q[2] as f32]
            })
            .collect();
        let (r, t) = kabsch_rigid(&src, &dst);
        for i in 0..3 {
            assert!((t[i] - t_gt[i]).abs() < 1e-4);
            for j in 0..3 {
                assert!((r[i][j] - r_gt[i][j]).abs() < 1e-4);
            }
        }
    }
}
