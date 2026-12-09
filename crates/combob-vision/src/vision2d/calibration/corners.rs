//! Saddle-point checkerboard corner detection and grid growing.

use crate::image::Image;
use crate::vision2d::color::{GrayscaleStandard, grayscale};
use crate::vision2d::filters;

use super::{CalibError, Checkerboard, GridPoint};

/// Detects saddle-point checkerboard corners in `image` using Gaussian smoothing (`sigma`),
/// negative Hessian determinant (`Lxy^2 - Lxx * Lyy`), block NMS, and sub-pixel quadratic
/// refinement.
///
/// # Errors
///
/// Fails when `sigma` is invalid or `image` cannot be converted to grayscale.
pub fn detect_corners(image: &Image, sigma: f64) -> Result<Vec<[f64; 2]>, CalibError> {
    let gray = grayscale(image, GrayscaleStandard::Bt709)
        .map_err(|e| CalibError::InvalidParam(e.to_string()))?;
    let smoothed =
        filters::gaussian(&gray, sigma).map_err(|e| CalibError::InvalidParam(e.to_string()))?;
    let plane = smoothed
        .channel_planes()
        .into_iter()
        .next()
        .unwrap_or_default();
    let w = image.width() as usize;
    let h = image.height() as usize;
    if w < 5 || h < 5 {
        return Ok(Vec::new());
    }

    // Saddle response: positive where det(H) < 0 (checkerboard X-junctions).
    let mut saddle = vec![0.0; w * h];
    let mut max_resp = 0.0f64;
    for r in 1..h - 1 {
        for c in 1..w - 1 {
            let v11 = plane[(r - 1) * w + c - 1];
            let v12 = plane[(r - 1) * w + c];
            let v13 = plane[(r - 1) * w + c + 1];
            let v21 = plane[r * w + c - 1];
            let v22 = plane[r * w + c];
            let v23 = plane[r * w + c + 1];
            let v31 = plane[(r + 1) * w + c - 1];
            let v32 = plane[(r + 1) * w + c];
            let v33 = plane[(r + 1) * w + c + 1];

            let lxx = v21 - 2.0 * v22 + v23;
            let lyy = v12 - 2.0 * v22 + v32;
            let lxy = 0.25 * (v13 - v11 + v31 - v33);
            let det = lxx * lyy - lxy * lxy;
            if det < 0.0 {
                let s = -det;
                saddle[r * w + c] = s;
                if s > max_resp {
                    max_resp = s;
                }
            }
        }
    }
    if max_resp <= 1e-9 {
        return Ok(Vec::new());
    }

    let thresh = max_resp * 0.05;
    let block = ((w.min(h) / 40).max(3)) | 1;
    let mut corners = Vec::new();

    for br in (1..h - 1).step_by(block) {
        let er = (br + block).min(h - 1);
        for bc in (1..w - 1).step_by(block) {
            let ec = (bc + block).min(w - 1);
            let mut best = thresh;
            let mut best_rc = None;
            for r in br..er {
                for c in bc..ec {
                    let val = saddle[r * w + c];
                    if val > best {
                        best = val;
                        best_rc = Some((r, c));
                    }
                }
            }
            if let Some((r, c)) = best_rc {
                // Verify 3x3 local maximum.
                let mut is_max = true;
                'check: for dr in -1isize..=1 {
                    for dc in -1isize..=1 {
                        if dr == 0 && dc == 0 {
                            continue;
                        }
                        if saddle[(r as isize + dr) as usize * w + (c as isize + dc) as usize]
                            > best
                        {
                            is_max = false;
                            break 'check;
                        }
                    }
                }
                if is_max {
                    corners.push(refine_peak(&saddle, w, h, r, c));
                }
            }
        }
    }
    Ok(filter_checkerboard_corners(&plane, w, h, corners))
}

/// Attempts to assemble a regular `rows × cols` checkerboard grid from detected corner points.
pub fn grow_checkerboard(corners: &[[f64; 2]], rows: usize, cols: usize) -> Option<Checkerboard> {
    if rows < 2 || cols < 2 || corners.len() < rows * cols {
        return None;
    }
    let median_distance = median_nearest_distance(corners)?;
    let seeds = find_grid_seeds(corners, median_distance * 2.0);
    let mut best_grid = None;
    let mut best_error = f64::INFINITY;
    for target in [(rows, cols), (cols, rows)]
        .into_iter()
        .take(if rows == cols { 1 } else { 2 })
    {
        for seed in seeds.iter().take(256) {
            let mut used = vec![false; corners.len()];
            let mut grid = vec![vec![seed[0], seed[1]], vec![seed[2], seed[3]]];
            for &index in seed {
                used[index] = true;
            }
            if grow_grid(
                &mut grid,
                corners,
                &mut used,
                median_distance,
                target.0,
                target.1,
            ) {
                if target != (rows, cols) {
                    grid = transpose_grid(grid);
                }
                let error = grid_homography_rms(&grid, corners);
                if error < best_error {
                    best_error = error;
                    best_grid = Some(grid);
                }
            }
        }
    }
    best_grid.map(|mut grid| {
        orient_grid(&mut grid, corners);
        index_grid(grid, corners)
    })
}

/// Detects corners and attempts to assemble a `rows × cols` checkerboard from `image`.
pub fn detect_checkerboard(
    image: &Image,
    sigma: f64,
    rows: usize,
    cols: usize,
) -> Result<(Vec<[f64; 2]>, Option<Checkerboard>), CalibError> {
    let corners = detect_corners(image, sigma)?;
    let board = grow_checkerboard(&corners, rows, cols);
    Ok((corners, board))
}

fn refine_peak(r_map: &[f64], w: usize, h: usize, r: usize, c: usize) -> [f64; 2] {
    if r == 0 || c == 0 || r + 1 >= h || c + 1 >= w {
        return [c as f64, r as f64];
    }
    let center = r_map[r * w + c];
    let dx = 0.5 * (r_map[r * w + c + 1] - r_map[r * w + c - 1]);
    let dy = 0.5 * (r_map[(r + 1) * w + c] - r_map[(r - 1) * w + c]);
    let dxx = r_map[r * w + c + 1] - 2.0 * center + r_map[r * w + c - 1];
    let dyy = r_map[(r + 1) * w + c] - 2.0 * center + r_map[(r - 1) * w + c];
    let dxy = 0.25
        * (r_map[(r + 1) * w + c + 1] - r_map[(r + 1) * w + c - 1] - r_map[(r - 1) * w + c + 1]
            + r_map[(r - 1) * w + c - 1]);
    let det = dxx * dyy - dxy * dxy;
    if det.abs() < 1e-10 {
        return [c as f64, r as f64];
    }
    let ox = (-dyy * dx + dxy * dy) / det;
    let oy = (dxy * dx - dxx * dy) / det;
    if ox.abs() >= 1.0 || oy.abs() >= 1.0 {
        return [c as f64, r as f64];
    }
    [c as f64 + ox, r as f64 + oy]
}

fn filter_checkerboard_corners(
    plane: &[f64],
    width: usize,
    height: usize,
    corners: Vec<[f64; 2]>,
) -> Vec<[f64; 2]> {
    const RADIUS: f64 = 8.0;
    const DIAGONAL: f64 = RADIUS * std::f64::consts::FRAC_1_SQRT_2;

    corners
        .into_iter()
        .filter(|corner| {
            let [cx, cy] = *corner;
            if cx < RADIUS
                || cy < RADIUS
                || cx + RADIUS >= width as f64 - 1.0
                || cy + RADIUS >= height as f64 - 1.0
            {
                return false;
            }

            let north_west = sample_bilinear(plane, width, cx - DIAGONAL, cy - DIAGONAL);
            let north_east = sample_bilinear(plane, width, cx + DIAGONAL, cy - DIAGONAL);
            let south_west = sample_bilinear(plane, width, cx - DIAGONAL, cy + DIAGONAL);
            let south_east = sample_bilinear(plane, width, cx + DIAGONAL, cy + DIAGONAL);
            let contrast = ((north_west + south_east) - (north_east + south_west)).abs();
            let within = (north_west - south_east).abs() + (north_east - south_west).abs();
            contrast > (within * 2.0).max(10.0)
        })
        .collect()
}

fn sample_bilinear(plane: &[f64], width: usize, x: f64, y: f64) -> f64 {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    let top = plane[y0 * width + x0] * (1.0 - fx) + plane[y0 * width + x1] * fx;
    let bottom = plane[y1 * width + x0] * (1.0 - fx) + plane[y1 * width + x1] * fx;
    top * (1.0 - fy) + bottom * fy
}

fn median_nearest_distance(corners: &[[f64; 2]]) -> Option<f64> {
    if corners.len() < 2 {
        return None;
    }
    let mut distances: Vec<_> = corners
        .iter()
        .enumerate()
        .map(|(i, point)| {
            corners
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, other)| point_distance(*point, *other))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    distances.sort_by(f64::total_cmp);
    let median = distances[distances.len() / 2];
    (median > 1e-6).then_some(median)
}

fn find_grid_seeds(corners: &[[f64; 2]], tolerance: f64) -> Vec<[usize; 4]> {
    let mut seeds = Vec::new();
    for (center_index, &center) in corners.iter().enumerate() {
        let neighbors = nearest_indices(corners, center_index, 8);
        for a in 0..neighbors.len() {
            for b in a + 1..neighbors.len() {
                let first = neighbors[a];
                let second = neighbors[b];
                let v1 = subtract(corners[first], center);
                let v2 = subtract(corners[second], center);
                let len1 = vector_len(v1);
                let len2 = vector_len(v2);
                let ratio = len1 / len2;
                if !(0.3..=3.0).contains(&ratio) {
                    continue;
                }
                let cosine = (v1[0] * v2[0] + v1[1] * v2[1]) / (len1 * len2);
                if cosine.abs() > std::f64::consts::FRAC_1_SQRT_2 {
                    continue;
                }
                let prediction = [center[0] + v1[0] + v2[0], center[1] + v1[1] + v2[1]];
                let Some((fourth, distance)) =
                    nearest(corners, &[], prediction, tolerance, |index| {
                        index == center_index || index == first || index == second
                    })
                else {
                    continue;
                };
                let score = (cosine.abs() / std::f64::consts::FRAC_1_SQRT_2)
                    + (1.0 - ratio).abs()
                    + distance / tolerance;
                seeds.push((score, [center_index, first, second, fourth]));
            }
        }
    }
    seeds.sort_by(|a, b| a.0.total_cmp(&b.0));
    seeds.into_iter().map(|(_, seed)| seed).collect()
}

fn nearest_indices(corners: &[[f64; 2]], center: usize, count: usize) -> Vec<usize> {
    let mut neighbors: Vec<_> = (0..corners.len())
        .filter(|&index| index != center)
        .map(|index| (point_distance(corners[center], corners[index]), index))
        .collect();
    neighbors.sort_by(|a, b| a.0.total_cmp(&b.0));
    neighbors
        .into_iter()
        .take(count)
        .map(|(_, index)| index)
        .collect()
}

fn grow_grid(
    grid: &mut Vec<Vec<usize>>,
    corners: &[[f64; 2]],
    used: &mut [bool],
    base_tolerance: f64,
    target_rows: usize,
    target_cols: usize,
) -> bool {
    for _ in 0..(target_rows + target_cols) * 2 {
        if grid.len() == target_rows && grid[0].len() == target_cols {
            return true;
        }
        let mut grew = false;
        if grid[0].len() < target_cols {
            let grew_right = grow_edge(grid, corners, used, base_tolerance, Edge::Right);
            grew |= grew_right;
            if grid[0].len() < target_cols && !grew_right {
                grew |= grow_edge(grid, corners, used, base_tolerance, Edge::Left);
            }
        }
        if grid.len() < target_rows {
            let grew_down = grow_edge(grid, corners, used, base_tolerance, Edge::Down);
            grew |= grew_down;
            if grid.len() < target_rows && !grew_down {
                grew |= grow_edge(grid, corners, used, base_tolerance, Edge::Up);
            }
        }
        if !grew {
            break;
        }
    }
    grid.len() == target_rows && grid[0].len() == target_cols
}

#[derive(Clone, Copy)]
enum Edge {
    Right,
    Left,
    Down,
    Up,
}

fn grow_edge(
    grid: &mut Vec<Vec<usize>>,
    corners: &[[f64; 2]],
    used: &mut [bool],
    base_tolerance: f64,
    edge: Edge,
) -> bool {
    let line_count = match edge {
        Edge::Right | Edge::Left => grid.len(),
        Edge::Down | Edge::Up => grid[0].len(),
    };
    let mut added = Vec::with_capacity(line_count);
    for line in 0..line_count {
        let indices = match edge {
            Edge::Right => grid[line].to_vec(),
            Edge::Left => grid[line].iter().rev().copied().collect(),
            Edge::Down => grid.iter().map(|row| row[line]).collect(),
            Edge::Up => grid.iter().rev().map(|row| row[line]).collect(),
        };
        let prediction = predict_next(&indices, corners);
        let last = corners[*indices.last().expect("a seed line always has two points")];
        let tolerance = base_tolerance.max(point_distance(last, prediction) * 0.6);
        let Some((index, _)) = nearest(corners, used, prediction, tolerance, |_| false) else {
            for index in added {
                used[index] = false;
            }
            return false;
        };
        used[index] = true;
        added.push(index);
    }

    match edge {
        Edge::Right => {
            for (row, index) in grid.iter_mut().zip(added) {
                row.push(index);
            }
        }
        Edge::Left => {
            for (row, index) in grid.iter_mut().zip(added) {
                row.insert(0, index);
            }
        }
        Edge::Down => grid.push(added),
        Edge::Up => grid.insert(0, added),
    }
    true
}

fn predict_next(indices: &[usize], corners: &[[f64; 2]]) -> [f64; 2] {
    let len = indices.len();
    if len >= 3 {
        let p0 = corners[indices[len - 3]];
        let p1 = corners[indices[len - 2]];
        let p2 = corners[indices[len - 1]];
        return [
            p0[0] - 3.0 * p1[0] + 3.0 * p2[0],
            p0[1] - 3.0 * p1[1] + 3.0 * p2[1],
        ];
    }
    [
        2.0 * corners[indices[len - 1]][0] - corners[indices[len - 2]][0],
        2.0 * corners[indices[len - 1]][1] - corners[indices[len - 2]][1],
    ]
}

fn nearest(
    corners: &[[f64; 2]],
    used: &[bool],
    target: [f64; 2],
    tolerance: f64,
    excluded: impl Fn(usize) -> bool,
) -> Option<(usize, f64)> {
    corners
        .iter()
        .enumerate()
        .filter(|(index, _)| !excluded(*index) && !used.get(*index).copied().unwrap_or(false))
        .map(|(index, &point)| (index, point_distance(point, target)))
        .filter(|(_, distance)| *distance < tolerance)
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

fn transpose_grid(grid: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    (0..grid[0].len())
        .map(|column| grid.iter().map(|row| row[column]).collect())
        .collect()
}

fn orient_grid(grid: &mut Vec<Vec<usize>>, corners: &[[f64; 2]]) {
    let horizontal: f64 = grid
        .iter()
        .map(|row| corners[*row.last().expect("grid has columns")][0] - corners[row[0]][0])
        .sum();
    if horizontal < 0.0 {
        for row in &mut *grid {
            row.reverse();
        }
    }
    let vertical: f64 = (0..grid[0].len())
        .map(|column| {
            corners[grid.last().expect("grid has rows")[column]][1] - corners[grid[0][column]][1]
        })
        .sum();
    if vertical < 0.0 {
        grid.reverse();
    }
}

fn index_grid(grid: Vec<Vec<usize>>, corners: &[[f64; 2]]) -> Checkerboard {
    let cells = grid
        .into_iter()
        .enumerate()
        .map(|(row, indices)| {
            indices
                .into_iter()
                .enumerate()
                .map(|(col, index)| GridPoint {
                    grid_col: col as i32,
                    grid_row: row as i32,
                    x: corners[index][0],
                    y: corners[index][1],
                })
                .collect()
        })
        .collect();
    Checkerboard { cells }
}

fn grid_homography_rms(grid: &[Vec<usize>], corners: &[[f64; 2]]) -> f64 {
    let world: Vec<_> = grid
        .iter()
        .enumerate()
        .flat_map(|(row, indices)| {
            indices
                .iter()
                .enumerate()
                .map(move |(col, _)| [col as f64, row as f64])
        })
        .collect();
    let image: Vec<_> = grid.iter().flatten().map(|&index| corners[index]).collect();
    let Some(homography) = super::compute_homography(&world, &image) else {
        return f64::INFINITY;
    };
    let error = world
        .iter()
        .zip(&image)
        .map(|(world, image)| {
            let x = homography[0][0] * world[0] + homography[0][1] * world[1] + homography[0][2];
            let y = homography[1][0] * world[0] + homography[1][1] * world[1] + homography[1][2];
            let w = homography[2][0] * world[0] + homography[2][1] * world[1] + homography[2][2];
            if w.abs() < 1e-12 {
                return f64::INFINITY;
            }
            (x / w - image[0]).powi(2) + (y / w - image[1]).powi(2)
        })
        .sum::<f64>()
        / world.len() as f64;
    error.sqrt()
}

fn point_distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn subtract(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn vector_len(vector: [f64; 2]) -> f64 {
    vector[0].hypot(vector[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_checkerboard_finds_synthetic_grid_corners() {
        let sq = 16usize;
        let w = 5 * sq + 20;
        let h = 4 * sq + 20;
        let mut buf = vec![128u8; w * h];
        for y in 0..4 * sq {
            for x in 0..5 * sq {
                let dark = ((x / sq) + (y / sq)).is_multiple_of(2);
                buf[(y + 10) * w + (x + 10)] = if dark { 20 } else { 235 };
            }
        }
        let img = Image::new(w as u32, h as u32, 1, buf).unwrap();
        let (corners, board) = detect_checkerboard(&img, 1.5, 3, 4).unwrap();
        assert!(corners.len() >= 12, "found only {} corners", corners.len());
        let board = board.expect("checkerboard grid should be assembled");
        assert_eq!((board.num_rows(), board.num_cols()), (3, 4));
    }

    #[test]
    fn grow_checkerboard_tracks_a_perspective_grid_among_distractors() {
        let rows = 6;
        let cols = 9;
        let project = |col: f64, row: f64| {
            let denominator = 1.0 + 0.018 * col - 0.006 * row;
            [
                (32.0 * col + 4.0 * row + 80.0) / denominator,
                (2.0 * col + 30.0 * row + 60.0) / denominator,
            ]
        };
        let mut corners: Vec<_> = (0..rows)
            .flat_map(|row| (0..cols).map(move |col| project(col as f64, row as f64)))
            .collect();
        corners.extend((0..60).map(|i| {
            [
                24.0 + ((i * 43) % 410) as f64,
                31.0 + ((i * 71) % 290) as f64,
            ]
        }));

        let board = grow_checkerboard(&corners, rows, cols).expect("perspective grid");
        assert_eq!((board.num_rows(), board.num_cols()), (rows, cols));
        for (row, row_points) in board.cells.iter().enumerate() {
            for (col, actual) in row_points.iter().enumerate() {
                let expected = project(col as f64, row as f64);
                assert!(point_distance(expected, [actual.x, actual.y]) < 1e-6);
            }
        }
    }
}
