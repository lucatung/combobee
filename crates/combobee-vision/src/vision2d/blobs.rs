//! Connected-component labeling, blob feature extraction, and contour simplification over binary
//! [`Image`] masks.
//!
//! Any non-zero pixel in the first channel of the input image is treated as foreground.

use std::collections::BTreeMap;

use crate::image::Image;

/// Pixel neighborhood connectivity for connected-component analysis.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Connectivity {
    Four,
    #[default]
    Eight,
}

/// Geometric and shape features of one connected foreground blob.
#[derive(Clone, Debug, PartialEq)]
pub struct Blob {
    pub label: u32,
    pub area: u32,
    /// Approximate boundary perimeter in pixels (count of foreground pixels with a 4-neighbor in
    /// the background or on the image border).
    pub perimeter: f64,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub bbox_x: u32,
    pub bbox_y: u32,
    pub bbox_width: u32,
    pub bbox_height: u32,
    /// Principal axis orientation in degrees `[-90, 90]`.
    pub orientation_deg: f64,
    /// Equivalent ellipse major axis length (`4 * sqrt(lambda_max)`).
    pub major_axis: f64,
    /// Equivalent ellipse minor axis length (`4 * sqrt(lambda_min)`).
    pub minor_axis: f64,
    /// `4 * pi * area / perimeter^2`, clamped to `[0, 1]`.
    pub circularity: f64,
    /// `bbox_width / bbox_height`.
    pub aspect_ratio: f64,
}

/// A traced boundary polygon for one connected foreground component.
#[derive(Clone, Debug, PartialEq)]
pub struct Contour {
    pub label: u32,
    pub points: Vec<[f64; 2]>,
}

/// Labels connected foreground regions using two-pass Union-Find with path compression.
///
/// Returns `(label_image, component_count)` where `label_image` is a single-channel `u32` image
/// (`0` = background, `1..=component_count` = foreground components).
pub fn connected_components(mask: &Image, connectivity: Connectivity) -> (Image, u32) {
    let w = mask.width() as usize;
    let h = mask.height() as usize;
    let plane = mask.channel_planes().into_iter().next().unwrap_or_default();
    let fg: Vec<bool> = plane.into_iter().map(|v| v != 0.0).collect();

    let mut labels = vec![0u32; w * h];
    let mut parent = vec![0u32]; // 1-indexed labels; 0 unused.

    for y in 0..h {
        for x in 0..w {
            if !fg[y * w + x] {
                continue;
            }
            let mut neighbors = [0u32; 4];
            let mut n_count = 0usize;
            if x > 0 && labels[y * w + x - 1] != 0 {
                neighbors[n_count] = labels[y * w + x - 1];
                n_count += 1;
            }
            if y > 0 && labels[(y - 1) * w + x] != 0 {
                neighbors[n_count] = labels[(y - 1) * w + x];
                n_count += 1;
            }
            if connectivity == Connectivity::Eight && y > 0 {
                if x > 0 && labels[(y - 1) * w + x - 1] != 0 {
                    neighbors[n_count] = labels[(y - 1) * w + x - 1];
                    n_count += 1;
                }
                if x + 1 < w && labels[(y - 1) * w + x + 1] != 0 {
                    neighbors[n_count] = labels[(y - 1) * w + x + 1];
                    n_count += 1;
                }
            }
            if n_count == 0 {
                let next = parent.len() as u32;
                parent.push(next);
                labels[y * w + x] = next;
            } else {
                let mut root = uf_find(&mut parent, neighbors[0]);
                for &other in &neighbors[1..n_count] {
                    root = uf_union(&mut parent, root, other);
                }
                labels[y * w + x] = root;
            }
        }
    }

    let mut remap = vec![0u32; parent.len()];
    let mut count = 0u32;
    for label in &mut labels {
        if *label != 0 {
            let root = uf_find(&mut parent, *label) as usize;
            if remap[root] == 0 {
                count += 1;
                remap[root] = count;
            }
            *label = remap[root];
        }
    }

    let out =
        Image::new(mask.width(), mask.height(), 1, labels).expect("dimensions match source image");
    (out, count)
}

/// Extracts geometric features for every connected blob whose pixel area lies within
/// `[min_area, max_area]` (inclusive).
pub fn extract_blobs(
    mask: &Image,
    connectivity: Connectivity,
    min_area: u32,
    max_area: u32,
) -> Vec<Blob> {
    let (label_img, count) = connected_components(mask, connectivity);
    if count == 0 {
        return Vec::new();
    }
    let w = mask.width() as usize;
    let h = mask.height() as usize;
    let labels = label_img.samples().as_u32().expect("u32 label image");

    #[derive(Default)]
    struct Acc {
        area: u32,
        perimeter: u32,
        sum_x: f64,
        sum_y: f64,
        sum_xx: f64,
        sum_yy: f64,
        sum_xy: f64,
        min_x: u32,
        min_y: u32,
        max_x: u32,
        max_y: u32,
    }

    let mut accs: BTreeMap<u32, Acc> = BTreeMap::new();
    for y in 0..h {
        for x in 0..w {
            let label = labels[y * w + x];
            if label == 0 {
                continue;
            }
            let is_border = x == 0
                || y == 0
                || x + 1 == w
                || y + 1 == h
                || labels[y * w + x - 1] != label
                || labels[y * w + x + 1] != label
                || labels[(y - 1) * w + x] != label
                || labels[(y + 1) * w + x] != label;
            let fx = x as f64;
            let fy = y as f64;
            let entry = accs.entry(label).or_insert_with(|| Acc {
                min_x: x as u32,
                min_y: y as u32,
                max_x: x as u32,
                max_y: y as u32,
                ..Acc::default()
            });
            entry.area += 1;
            if is_border {
                entry.perimeter += 1;
            }
            entry.sum_x += fx;
            entry.sum_y += fy;
            entry.sum_xx += fx * fx;
            entry.sum_yy += fy * fy;
            entry.sum_xy += fx * fy;
            entry.min_x = entry.min_x.min(x as u32);
            entry.min_y = entry.min_y.min(y as u32);
            entry.max_x = entry.max_x.max(x as u32);
            entry.max_y = entry.max_y.max(y as u32);
        }
    }

    accs.into_iter()
        .filter(|(_, acc)| acc.area >= min_area && acc.area <= max_area)
        .map(|(label, acc)| {
            let n = acc.area as f64;
            let cx = acc.sum_x / n;
            let cy = acc.sum_y / n;
            let mu20 = (acc.sum_xx / n - cx * cx).max(0.0);
            let mu02 = (acc.sum_yy / n - cy * cy).max(0.0);
            let mu11 = acc.sum_xy / n - cx * cy;

            // Eigenvalues of 2x2 covariance matrix [[mu20, mu11], [mu11, mu02]].
            let trace = mu20 + mu02;
            let diff = mu20 - mu02;
            let disc = (diff * diff + 4.0 * mu11 * mu11).sqrt();
            let lambda_max = ((trace + disc) * 0.5).max(0.0);
            let lambda_min = ((trace - disc) * 0.5).max(0.0);
            let orientation_deg = 0.5 * (2.0 * mu11).atan2(diff).to_degrees();

            let bbox_w = acc.max_x - acc.min_x + 1;
            let bbox_h = acc.max_y - acc.min_y + 1;
            let perim = (acc.perimeter as f64).max(1.0);
            let circularity = (4.0 * std::f64::consts::PI * n / (perim * perim)).clamp(0.0, 1.0);

            Blob {
                label,
                area: acc.area,
                perimeter: perim,
                centroid_x: cx,
                centroid_y: cy,
                bbox_x: acc.min_x,
                bbox_y: acc.min_y,
                bbox_width: bbox_w,
                bbox_height: bbox_h,
                orientation_deg,
                major_axis: 4.0 * lambda_max.sqrt(),
                minor_axis: 4.0 * lambda_min.sqrt(),
                circularity,
                aspect_ratio: bbox_w as f64 / bbox_h as f64,
            }
        })
        .collect()
}

/// Traces outer boundary contours for each connected component using Moore-Neighbor tracing,
/// optionally simplified by Douglas-Peucker when `epsilon > 0.0`.
pub fn find_contours(mask: &Image, connectivity: Connectivity, epsilon: f64) -> Vec<Contour> {
    let (label_img, count) = connected_components(mask, connectivity);
    if count == 0 {
        return Vec::new();
    }
    let w = mask.width() as usize;
    let h = mask.height() as usize;
    let labels = label_img.samples().as_u32().expect("u32 label image");
    let mut first_pixel: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
    for y in 0..h {
        for x in 0..w {
            let label = labels[y * w + x];
            if label != 0 {
                first_pixel.entry(label).or_insert((x, y));
            }
        }
    }

    first_pixel
        .into_iter()
        .map(|(label, start)| {
            let traced = moore_trace(labels, w, h, label, start);
            let points = if epsilon > 0.0 && traced.len() > 2 {
                approx_closed_dp(&traced, epsilon)
            } else {
                traced
            };
            Contour { label, points }
        })
        .collect()
}

fn approx_closed_dp(points: &[[f64; 2]], epsilon: f64) -> Vec<[f64; 2]> {
    if points.len() <= 3 || epsilon <= 0.0 {
        return points.to_vec();
    }
    let start = points[0];
    let mut farthest = 1;
    let mut max_d2 = -1.0;
    for (i, &p) in points.iter().enumerate().skip(1) {
        let dx = p[0] - start[0];
        let dy = p[1] - start[1];
        let d2 = dx * dx + dy * dy;
        if d2 > max_d2 {
            max_d2 = d2;
            farthest = i;
        }
    }
    let mut first_half = approx_poly_dp(&points[..=farthest], epsilon);
    let mut second_chain = Vec::with_capacity(points.len() - farthest + 1);
    second_chain.extend_from_slice(&points[farthest..]);
    second_chain.push(start);
    let mut second_half = approx_poly_dp(&second_chain, epsilon);
    first_half.pop();
    second_half.pop();
    first_half.extend(second_half);
    first_half
}

/// Simplifies a polyline using the Ramer-Douglas-Peucker algorithm.
pub fn approx_poly_dp(points: &[[f64; 2]], epsilon: f64) -> Vec<[f64; 2]> {
    if points.len() <= 2 || epsilon <= 0.0 {
        return points.to_vec();
    }
    let first = points[0];
    let last = *points.last().unwrap();
    let mut max_dist = -1.0;
    let mut split = 0usize;
    for (i, &p) in points.iter().enumerate().skip(1).take(points.len() - 2) {
        let d = point_segment_distance(p, first, last);
        if d > max_dist {
            max_dist = d;
            split = i;
        }
    }
    if max_dist > epsilon {
        let mut left = approx_poly_dp(&points[..=split], epsilon);
        let right = approx_poly_dp(&points[split..], epsilon);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![first, last]
    }
}

fn moore_trace(
    labels: &[u32],
    w: usize,
    h: usize,
    label: u32,
    start: (usize, usize),
) -> Vec<[f64; 2]> {
    // 8-neighbors clockwise starting from West.
    const DIRS: [(isize, isize); 8] = [
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
    ];
    let mut points = vec![[start.0 as f64, start.1 as f64]];
    let mut cur = start;
    // Start came from scanning left-to-right, top-to-bottom, so West (dir 0) is guaranteed outside.
    const INITIAL_ENTER_DIR: usize = 0;
    let mut enter_dir = INITIAL_ENTER_DIR;
    let mut first_step: Option<((usize, usize), usize)> = None;
    let max_steps = (w * h * 4).max(16);
    for _ in 0..max_steps {
        let mut found = None;
        for step in 0..8 {
            let dir = (enter_dir + step) % 8;
            let nx = cur.0 as isize + DIRS[dir].0;
            let ny = cur.1 as isize + DIRS[dir].1;
            if nx >= 0
                && nx < w as isize
                && ny >= 0
                && ny < h as isize
                && labels[ny as usize * w + nx as usize] == label
            {
                found = Some(((nx as usize, ny as usize), dir));
                break;
            }
        }
        let Some((next, dir)) = found else {
            break;
        };
        let next_enter = (dir + 5) % 8;
        // Jacob's stopping criterion: stop when we re-enter the first transition from `start`.
        if let Some((first_next, first_enter)) = first_step {
            if cur == start && next == first_next && next_enter == first_enter {
                points.pop();
                break;
            }
        } else {
            first_step = Some((next, next_enter));
        }
        points.push([next.0 as f64, next.1 as f64]);
        cur = next;
        enter_dir = next_enter;
    }
    points
}

fn point_segment_distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-12 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    let proj_x = a[0] + t * dx;
    let proj_y = a[1] + t * dy;
    (p[0] - proj_x).hypot(p[1] - proj_y)
}

fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

fn uf_union(parent: &mut [u32], a: u32, b: u32) -> u32 {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra == rb {
        return ra;
    }
    let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
    parent[hi as usize] = lo;
    lo
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connected_components_and_blobs_measure_two_squares() {
        let mut data = vec![0u8; 16 * 16];
        for y in 1..4 {
            for x in 1..4 {
                data[y * 16 + x] = 255;
            }
        }
        for y in 8..13 {
            for x in 8..13 {
                data[y * 16 + x] = 255;
            }
        }
        let mask = Image::new(16, 16, 1, data).unwrap();
        let (_, count) = connected_components(&mask, Connectivity::Eight);
        assert_eq!(count, 2);

        let blobs = extract_blobs(&mask, Connectivity::Eight, 1, u32::MAX);
        assert_eq!(blobs.len(), 2);
        assert_eq!(blobs[0].area, 9);
        assert!((blobs[0].centroid_x - 2.0).abs() < 1e-6);
        assert_eq!(blobs[1].area, 25);
        assert!((blobs[1].centroid_x - 10.0).abs() < 1e-6);
    }

    #[test]
    fn contours_and_douglas_peucker_simplify_a_rectangle() {
        let mut data = vec![0u8; 12 * 12];
        for y in 3..9 {
            for x in 2..10 {
                data[y * 12 + x] = 255;
            }
        }
        let mask = Image::new(12, 12, 1, data).unwrap();
        let contours = find_contours(&mask, Connectivity::Eight, 0.5);
        assert_eq!(contours.len(), 1);
        assert!(contours[0].points.len() >= 4 && contours[0].points.len() <= 6);
    }
}
