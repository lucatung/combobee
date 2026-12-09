//! Pure-Rust point cloud file I/O for PLY (ASCII & binary little-endian), PCD (ASCII & binary),
//! and XYZ/CSV formats.

use std::error::Error;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::Path;

use crate::point_cloud::PointCloud;

/// Why reading or writing a point cloud file failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CloudIoError {
    Io(String),
    UnsupportedFormat(String),
    Malformed(String),
}

impl fmt::Display for CloudIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m) | Self::UnsupportedFormat(m) | Self::Malformed(m) => f.write_str(m),
        }
    }
}

impl Error for CloudIoError {}

/// Loads a [`PointCloud`] from `.ply`, `.pcd`, `.xyz`, or `.csv` based on the file extension.
pub fn load_cloud(path: impl AsRef<Path>) -> Result<PointCloud, CloudIoError> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let bytes = fs::read(path).map_err(|e| CloudIoError::Io(e.to_string()))?;
    match ext.as_str() {
        "ply" => read_ply(&bytes),
        "pcd" => read_pcd(&bytes),
        "xyz" | "csv" | "txt" => {
            let text =
                std::str::from_utf8(&bytes).map_err(|e| CloudIoError::Malformed(e.to_string()))?;
            read_xyz(text)
        }
        other => Err(CloudIoError::UnsupportedFormat(format!(
            "unsupported point cloud extension \".{other}\" (expected .ply, .pcd, .xyz, or .csv)"
        ))),
    }
}

/// Saves `cloud` to `.ply`, `.pcd`, `.xyz`, or `.csv` based on the file extension.
pub fn save_cloud(cloud: &PointCloud, path: impl AsRef<Path>) -> Result<(), CloudIoError> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let bytes = match ext.as_str() {
        "ply" => write_ply_binary(cloud),
        "pcd" => write_pcd_ascii(cloud).into_bytes(),
        "csv" => write_csv(cloud).into_bytes(),
        "xyz" | "txt" => write_xyz(cloud).into_bytes(),
        other => {
            return Err(CloudIoError::UnsupportedFormat(format!(
                "unsupported point cloud extension \".{other}\" (expected .ply, .pcd, .xyz, or .csv)"
            )));
        }
    };
    fs::write(path, bytes).map_err(|e| CloudIoError::Io(e.to_string()))
}

/// Parses an ASCII or binary little-endian PLY buffer.
pub fn read_ply(bytes: &[u8]) -> Result<PointCloud, CloudIoError> {
    // Parse header line-by-line from the beginning so we never scan into binary payload bytes.
    let mut pos = 0usize;
    let mut header_end = None;
    let mut body_start = 0usize;
    while pos < bytes.len() {
        let nl = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(bytes.len(), |i| pos + i);
        let line_end = if nl > pos && bytes[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        };
        let line = std::str::from_utf8(&bytes[pos..line_end])
            .map_err(|e| CloudIoError::Malformed(e.to_string()))?;
        let next_pos = (nl + 1).min(bytes.len());
        if line.trim() == "end_header" {
            header_end = Some(pos);
            body_start = next_pos;
            break;
        }
        pos = next_pos;
    }
    let header_end =
        header_end.ok_or_else(|| CloudIoError::Malformed("missing PLY end_header".into()))?;
    let header = std::str::from_utf8(&bytes[..header_end])
        .map_err(|e| CloudIoError::Malformed(e.to_string()))?;
    let body = &bytes[body_start..];

    let mut binary_le = false;
    let mut ascii = false;
    let mut in_vertex = false;
    let mut seen_any_element = false;
    let mut vertex_count = 0usize;
    let mut props: Vec<(String, String)> = Vec::new();

    for line in header.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "format" if parts.len() >= 2 => match parts[1] {
                "ascii" => ascii = true,
                "binary_little_endian" => binary_le = true,
                other => {
                    return Err(CloudIoError::UnsupportedFormat(format!(
                        "unsupported PLY format {other}"
                    )));
                }
            },
            "element" if parts.len() >= 3 => {
                if parts[1] == "vertex" {
                    if seen_any_element {
                        return Err(CloudIoError::UnsupportedFormat(
                            "PLY element vertex must appear before other elements".into(),
                        ));
                    }
                    in_vertex = true;
                    vertex_count = parts[2]
                        .parse()
                        .map_err(|_| CloudIoError::Malformed("invalid vertex count".into()))?;
                } else {
                    in_vertex = false;
                }
                seen_any_element = true;
            }
            "property" if in_vertex && parts.len() >= 3 && parts[1] != "list" => {
                props.push((parts[1].to_owned(), parts[2].to_owned()));
            }
            _ => {}
        }
    }

    let ix = prop_index(&props, "x")
        .ok_or_else(|| CloudIoError::Malformed("PLY missing x property".into()))?;
    let iy = prop_index(&props, "y")
        .ok_or_else(|| CloudIoError::Malformed("PLY missing y property".into()))?;
    let iz = prop_index(&props, "z")
        .ok_or_else(|| CloudIoError::Malformed("PLY missing z property".into()))?;
    let inx = prop_index(&props, "nx");
    let iny = prop_index(&props, "ny");
    let inz = prop_index(&props, "nz");
    let ir = prop_index(&props, "red").or_else(|| prop_index(&props, "r"));
    let ig = prop_index(&props, "green").or_else(|| prop_index(&props, "g"));
    let ib = prop_index(&props, "blue").or_else(|| prop_index(&props, "b"));
    let ii = prop_index(&props, "intensity");

    let has_normals = inx.is_some() && iny.is_some() && inz.is_some();
    let has_colors = ir.is_some() && ig.is_some() && ib.is_some();

    let mut positions = Vec::with_capacity(vertex_count);
    let mut normals = has_normals.then(|| Vec::with_capacity(vertex_count));
    let mut colors = has_colors.then(|| Vec::with_capacity(vertex_count));
    let mut intensities = ii.map(|_| Vec::with_capacity(vertex_count));

    if ascii {
        let text = std::str::from_utf8(body).map_err(|e| CloudIoError::Malformed(e.to_string()))?;
        let mut parsed = 0usize;
        for line in text.lines() {
            if parsed >= vertex_count {
                break;
            }
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.is_empty() {
                continue;
            }
            if toks.len() < props.len() {
                continue;
            }
            parsed += 1;
            let parse_f = |idx: usize| -> Result<f32, CloudIoError> {
                toks[idx]
                    .parse::<f32>()
                    .map_err(|_| CloudIoError::Malformed("invalid float in PLY".into()))
            };
            let p = [parse_f(ix)?, parse_f(iy)?, parse_f(iz)?];
            if !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            positions.push(p);
            if let Some(arr) = normals.as_mut() {
                arr.push([
                    parse_f(inx.unwrap())?,
                    parse_f(iny.unwrap())?,
                    parse_f(inz.unwrap())?,
                ]);
            }
            if let Some(arr) = colors.as_mut() {
                arr.push([
                    parse_f(ir.unwrap())?.clamp(0.0, 255.0) as u8,
                    parse_f(ig.unwrap())?.clamp(0.0, 255.0) as u8,
                    parse_f(ib.unwrap())?.clamp(0.0, 255.0) as u8,
                ]);
            }
            if let Some(arr) = intensities.as_mut() {
                arr.push(parse_f(ii.unwrap())?);
            }
        }
    } else if binary_le {
        let mut cursor = 0usize;
        let mut values = vec![0.0f64; props.len()];
        for _ in 0..vertex_count {
            for (p_idx, (ty, _)) in props.iter().enumerate() {
                values[p_idx] = read_ply_scalar(body, &mut cursor, ty)?;
            }
            let p = [values[ix] as f32, values[iy] as f32, values[iz] as f32];
            if !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            positions.push(p);
            if let Some(arr) = normals.as_mut() {
                arr.push([
                    values[inx.unwrap()] as f32,
                    values[iny.unwrap()] as f32,
                    values[inz.unwrap()] as f32,
                ]);
            }
            if let Some(arr) = colors.as_mut() {
                arr.push([
                    values[ir.unwrap()].clamp(0.0, 255.0) as u8,
                    values[ig.unwrap()].clamp(0.0, 255.0) as u8,
                    values[ib.unwrap()].clamp(0.0, 255.0) as u8,
                ]);
            }
            if let Some(arr) = intensities.as_mut() {
                arr.push(values[ii.unwrap()] as f32);
            }
        }
    } else {
        return Err(CloudIoError::Malformed("missing PLY format line".into()));
    }

    Ok(PointCloud {
        positions,
        normals,
        colors,
        intensities,
        organized: None,
    })
}

/// Serializes `cloud` to a binary little-endian PLY buffer.
pub fn write_ply_binary(cloud: &PointCloud) -> Vec<u8> {
    let mut out = Vec::new();
    let _ = writeln!(out, "ply");
    let _ = writeln!(out, "format binary_little_endian 1.0");
    let _ = writeln!(out, "element vertex {}", cloud.len());
    let _ = writeln!(out, "property float x");
    let _ = writeln!(out, "property float y");
    let _ = writeln!(out, "property float z");
    if cloud.normals.is_some() {
        let _ = writeln!(out, "property float nx");
        let _ = writeln!(out, "property float ny");
        let _ = writeln!(out, "property float nz");
    }
    if cloud.colors.is_some() {
        let _ = writeln!(out, "property uchar red");
        let _ = writeln!(out, "property uchar green");
        let _ = writeln!(out, "property uchar blue");
    }
    if cloud.intensities.is_some() {
        let _ = writeln!(out, "property float intensity");
    }
    let _ = writeln!(out, "end_header");

    for i in 0..cloud.len() {
        let p = cloud.positions[i];
        out.extend_from_slice(&p[0].to_le_bytes());
        out.extend_from_slice(&p[1].to_le_bytes());
        out.extend_from_slice(&p[2].to_le_bytes());
        if let Some(normals) = &cloud.normals {
            let n = normals[i];
            out.extend_from_slice(&n[0].to_le_bytes());
            out.extend_from_slice(&n[1].to_le_bytes());
            out.extend_from_slice(&n[2].to_le_bytes());
        }
        if let Some(colors) = &cloud.colors {
            out.extend_from_slice(&colors[i]);
        }
        if let Some(intensities) = &cloud.intensities {
            out.extend_from_slice(&intensities[i].to_le_bytes());
        }
    }
    out
}

/// Parses an ASCII or uncompressed binary PCD buffer.
pub fn read_pcd(bytes: &[u8]) -> Result<PointCloud, CloudIoError> {
    let mut pos = 0usize;
    let mut fields: Vec<String> = Vec::new();
    let mut sizes: Vec<usize> = Vec::new();
    let mut types: Vec<char> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    let mut count = 0usize;
    let mut data_mode = String::new();

    while pos < bytes.len() {
        let nl = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(bytes.len(), |i| pos + i);
        let line = std::str::from_utf8(&bytes[pos..nl])
            .map_err(|e| CloudIoError::Malformed(e.to_string()))?
            .trim();
        pos = (nl + 1).min(bytes.len());
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "FIELDS" => fields = parts[1..].iter().map(|s| (*s).to_owned()).collect(),
            "SIZE" => {
                sizes = parts[1..]
                    .iter()
                    .map(|s| s.parse::<usize>().unwrap_or(4))
                    .collect();
            }
            "TYPE" => {
                types = parts[1..]
                    .iter()
                    .map(|s| s.chars().next().unwrap_or('F'))
                    .collect();
            }
            "COUNT" => {
                counts = parts[1..]
                    .iter()
                    .map(|s| s.parse::<usize>().unwrap_or(1).max(1))
                    .collect();
            }
            "POINTS" if parts.len() >= 2 => {
                count = parts[1].parse().unwrap_or(0);
            }
            "DATA" if parts.len() >= 2 => {
                data_mode = parts[1].to_ascii_lowercase();
                break;
            }
            _ => {}
        }
    }

    // Expand COUNT into flat scalar slots so multi-element fields keep indices aligned.
    let mut field_offsets = Vec::with_capacity(fields.len());
    let mut total_scalars = 0usize;
    for i in 0..fields.len() {
        field_offsets.push(total_scalars);
        total_scalars += *counts.get(i).unwrap_or(&1);
    }

    let field_slot = |name: &str| -> Option<usize> {
        fields
            .iter()
            .position(|f| f == name)
            .map(|i| field_offsets[i])
    };
    let ix =
        field_slot("x").ok_or_else(|| CloudIoError::Malformed("PCD missing x field".into()))?;
    let iy =
        field_slot("y").ok_or_else(|| CloudIoError::Malformed("PCD missing y field".into()))?;
    let iz =
        field_slot("z").ok_or_else(|| CloudIoError::Malformed("PCD missing z field".into()))?;
    let inx = field_slot("normal_x");
    let iny = field_slot("normal_y");
    let inz = field_slot("normal_z");
    let irgb = fields.iter().position(|f| f == "rgb" || f == "rgba");
    let ii = field_slot("intensity");

    let has_normals = inx.is_some() && iny.is_some() && inz.is_some();
    let mut positions = Vec::with_capacity(count);
    let mut normals = has_normals.then(|| Vec::with_capacity(count));
    let mut colors = irgb.map(|_| Vec::with_capacity(count));
    let mut intensities = ii.map(|_| Vec::with_capacity(count));
    let body = &bytes[pos..];

    match data_mode.as_str() {
        "ascii" => {
            let text =
                std::str::from_utf8(body).map_err(|e| CloudIoError::Malformed(e.to_string()))?;
            for line in text.lines() {
                let toks: Vec<&str> = line.split_whitespace().collect();
                if toks.len() < total_scalars {
                    continue;
                }
                let x: f32 = toks[ix].parse().unwrap_or(f32::NAN);
                let y: f32 = toks[iy].parse().unwrap_or(f32::NAN);
                let z: f32 = toks[iz].parse().unwrap_or(f32::NAN);
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    positions.push([x, y, z]);
                    if let Some(arr) = normals.as_mut() {
                        arr.push([
                            toks[inx.unwrap()].parse().unwrap_or(0.0),
                            toks[iny.unwrap()].parse().unwrap_or(0.0),
                            toks[inz.unwrap()].parse().unwrap_or(0.0),
                        ]);
                    }
                    if let (Some(arr), Some(rgb_field)) = (colors.as_mut(), irgb) {
                        let slot = field_offsets[rgb_field];
                        let ty = *types.get(rgb_field).unwrap_or(&'U');
                        let packed = if ty == 'F' {
                            toks[slot].parse::<f32>().unwrap_or(0.0).to_bits()
                        } else {
                            toks[slot].parse::<u32>().unwrap_or(0)
                        };
                        arr.push([
                            ((packed >> 16) & 0xFF) as u8,
                            ((packed >> 8) & 0xFF) as u8,
                            (packed & 0xFF) as u8,
                        ]);
                    }
                    if let Some(arr) = intensities.as_mut() {
                        arr.push(toks[ii.unwrap()].parse().unwrap_or(0.0));
                    }
                }
            }
        }
        "binary" => {
            let mut cursor = 0usize;
            let mut row = vec![0.0f64; total_scalars];
            let mut rgb_bits = 0u32;
            for _ in 0..count {
                let mut slot_idx = 0usize;
                for f_idx in 0..fields.len() {
                    let sz = *sizes.get(f_idx).unwrap_or(&4);
                    let ty = *types.get(f_idx).unwrap_or(&'F');
                    let cnt = *counts.get(f_idx).unwrap_or(&1);
                    for c in 0..cnt {
                        if irgb == Some(f_idx) && c == 0 && sz == 4 {
                            if cursor + 4 > body.len() {
                                return Err(CloudIoError::Malformed(
                                    "unexpected EOF in binary PCD".into(),
                                ));
                            }
                            rgb_bits =
                                u32::from_le_bytes(body[cursor..cursor + 4].try_into().unwrap());
                            cursor += 4;
                            row[slot_idx] = rgb_bits as f64;
                        } else {
                            row[slot_idx] = read_pcd_scalar(body, &mut cursor, ty, sz)?;
                        }
                        slot_idx += 1;
                    }
                }
                let p = [row[ix] as f32, row[iy] as f32, row[iz] as f32];
                if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                    positions.push(p);
                    if let Some(arr) = normals.as_mut() {
                        arr.push([
                            row[inx.unwrap()] as f32,
                            row[iny.unwrap()] as f32,
                            row[inz.unwrap()] as f32,
                        ]);
                    }
                    if let Some(arr) = colors.as_mut() {
                        arr.push([
                            ((rgb_bits >> 16) & 0xFF) as u8,
                            ((rgb_bits >> 8) & 0xFF) as u8,
                            (rgb_bits & 0xFF) as u8,
                        ]);
                    }
                    if let Some(arr) = intensities.as_mut() {
                        arr.push(row[ii.unwrap()] as f32);
                    }
                }
            }
        }
        other => {
            return Err(CloudIoError::UnsupportedFormat(format!(
                "unsupported PCD DATA mode \"{other}\""
            )));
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

/// Serializes `cloud` to an ASCII PCD string, preserving normals, packed RGB colors, and
/// intensities when present.
pub fn write_pcd_ascii(cloud: &PointCloud) -> String {
    let mut fields = vec!["x", "y", "z"];
    let mut sizes = vec!["4", "4", "4"];
    let mut types = vec!["F", "F", "F"];
    let mut counts = vec!["1", "1", "1"];
    if cloud.normals.is_some() {
        fields.extend(["normal_x", "normal_y", "normal_z"]);
        sizes.extend(["4", "4", "4"]);
        types.extend(["F", "F", "F"]);
        counts.extend(["1", "1", "1"]);
    }
    if cloud.colors.is_some() {
        fields.push("rgb");
        sizes.push("4");
        types.push("U");
        counts.push("1");
    }
    if cloud.intensities.is_some() {
        fields.push("intensity");
        sizes.push("4");
        types.push("F");
        counts.push("1");
    }

    let mut out = String::new();
    out.push_str("# .PCD v0.7 - Point Cloud Data file format\n");
    out.push_str("VERSION 0.7\n");
    out.push_str(&format!("FIELDS {}\n", fields.join(" ")));
    out.push_str(&format!("SIZE {}\n", sizes.join(" ")));
    out.push_str(&format!("TYPE {}\n", types.join(" ")));
    out.push_str(&format!("COUNT {}\n", counts.join(" ")));
    out.push_str(&format!(
        "WIDTH {}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {}\nDATA ascii\n",
        cloud.len(),
        cloud.len()
    ));
    for i in 0..cloud.len() {
        let p = cloud.positions[i];
        out.push_str(&format!("{} {} {}", p[0], p[1], p[2]));
        if let Some(normals) = &cloud.normals {
            let n = normals[i];
            out.push_str(&format!(" {} {} {}", n[0], n[1], n[2]));
        }
        if let Some(colors) = &cloud.colors {
            let c = colors[i];
            let packed = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
            out.push_str(&format!(" {packed}"));
        }
        if let Some(intensities) = &cloud.intensities {
            out.push_str(&format!(" {}", intensities[i]));
        }
        out.push('\n');
    }
    out
}

/// Parses whitespace- or comma-separated `x y z [intensity]` or `x y z r g b` text.
pub fn read_xyz(text: &str) -> Result<PointCloud, CloudIoError> {
    let mut positions = Vec::new();
    let mut colors: Option<Vec<[u8; 3]>> = None;
    let mut intensities: Option<Vec<f32>> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let toks: Vec<&str> = trimmed
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|s| !s.is_empty())
            .collect();
        if toks.len() < 3 {
            continue;
        }
        let Ok(x) = toks[0].parse::<f32>() else {
            continue; // skip CSV header row
        };
        let Ok(y) = toks[1].parse::<f32>() else {
            continue;
        };
        let Ok(z) = toks[2].parse::<f32>() else {
            continue;
        };
        positions.push([x, y, z]);
        if toks.len() >= 6 {
            let r = toks[3].parse::<f32>().unwrap_or(0.0).clamp(0.0, 255.0) as u8;
            let g = toks[4].parse::<f32>().unwrap_or(0.0).clamp(0.0, 255.0) as u8;
            let b = toks[5].parse::<f32>().unwrap_or(0.0).clamp(0.0, 255.0) as u8;
            colors.get_or_insert_with(Vec::new).push([r, g, b]);
        } else if toks.len() == 4 {
            let v = toks[3].parse::<f32>().unwrap_or(0.0);
            intensities.get_or_insert_with(Vec::new).push(v);
        }
    }
    if let Some(c) = &colors
        && c.len() != positions.len()
    {
        colors = None;
    }
    if let Some(i) = &intensities
        && i.len() != positions.len()
    {
        intensities = None;
    }
    Ok(PointCloud {
        positions,
        normals: None,
        colors,
        intensities,
        organized: None,
    })
}

/// Serializes `cloud` to whitespace-separated XYZ text.
pub fn write_xyz(cloud: &PointCloud) -> String {
    let mut out = String::new();
    for i in 0..cloud.len() {
        let p = cloud.positions[i];
        if let Some(colors) = &cloud.colors {
            let c = colors[i];
            out.push_str(&format!(
                "{} {} {} {} {} {}\n",
                p[0], p[1], p[2], c[0], c[1], c[2]
            ));
        } else if let Some(intensities) = &cloud.intensities {
            out.push_str(&format!("{} {} {} {}\n", p[0], p[1], p[2], intensities[i]));
        } else {
            out.push_str(&format!("{} {} {}\n", p[0], p[1], p[2]));
        }
    }
    out
}

/// Serializes `cloud` to comma-separated CSV text.
pub fn write_csv(cloud: &PointCloud) -> String {
    let mut out = String::new();
    if cloud.colors.is_some() {
        out.push_str("x,y,z,r,g,b\n");
    } else if cloud.intensities.is_some() {
        out.push_str("x,y,z,intensity\n");
    } else {
        out.push_str("x,y,z\n");
    }
    for i in 0..cloud.len() {
        let p = cloud.positions[i];
        if let Some(colors) = &cloud.colors {
            let c = colors[i];
            out.push_str(&format!(
                "{},{},{},{},{},{}\n",
                p[0], p[1], p[2], c[0], c[1], c[2]
            ));
        } else if let Some(intensities) = &cloud.intensities {
            out.push_str(&format!("{},{},{},{}\n", p[0], p[1], p[2], intensities[i]));
        } else {
            out.push_str(&format!("{},{},{}\n", p[0], p[1], p[2]));
        }
    }
    out
}

fn prop_index(props: &[(String, String)], name: &str) -> Option<usize> {
    props.iter().position(|(_, n)| n == name)
}

fn read_ply_scalar(buf: &[u8], cursor: &mut usize, ty: &str) -> Result<f64, CloudIoError> {
    let take = |n: usize, cursor: &mut usize| -> Result<&[u8], CloudIoError> {
        if *cursor + n > buf.len() {
            return Err(CloudIoError::Malformed(
                "unexpected EOF in binary PLY".into(),
            ));
        }
        let slice = &buf[*cursor..*cursor + n];
        *cursor += n;
        Ok(slice)
    };
    Ok(match ty {
        "float" | "float32" => f32::from_le_bytes(take(4, cursor)?.try_into().unwrap()) as f64,
        "double" | "float64" => f64::from_le_bytes(take(8, cursor)?.try_into().unwrap()),
        "uchar" | "uint8" => take(1, cursor)?[0] as f64,
        "char" | "int8" => (take(1, cursor)?[0] as i8) as f64,
        "ushort" | "uint16" => u16::from_le_bytes(take(2, cursor)?.try_into().unwrap()) as f64,
        "short" | "int16" => i16::from_le_bytes(take(2, cursor)?.try_into().unwrap()) as f64,
        "uint" | "uint32" => u32::from_le_bytes(take(4, cursor)?.try_into().unwrap()) as f64,
        "int" | "int32" => i32::from_le_bytes(take(4, cursor)?.try_into().unwrap()) as f64,
        other => {
            return Err(CloudIoError::UnsupportedFormat(format!(
                "unsupported PLY scalar type {other}"
            )));
        }
    })
}

fn read_pcd_scalar(
    buf: &[u8],
    cursor: &mut usize,
    ty: char,
    size: usize,
) -> Result<f64, CloudIoError> {
    if *cursor + size > buf.len() {
        return Err(CloudIoError::Malformed(
            "unexpected EOF in binary PCD".into(),
        ));
    }
    let s = &buf[*cursor..*cursor + size];
    *cursor += size;
    Ok(match (ty, size) {
        ('F', 4) => f32::from_le_bytes(s.try_into().unwrap()) as f64,
        ('F', 8) => f64::from_le_bytes(s.try_into().unwrap()),
        ('U', 1) => s[0] as f64,
        ('U', 2) => u16::from_le_bytes(s.try_into().unwrap()) as f64,
        ('U', 4) => u32::from_le_bytes(s.try_into().unwrap()) as f64,
        ('I', 1) => (s[0] as i8) as f64,
        ('I', 2) => i16::from_le_bytes(s.try_into().unwrap()) as f64,
        ('I', 4) => i32::from_le_bytes(s.try_into().unwrap()) as f64,
        _ => 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ply_pcd_and_xyz_round_trip_point_cloud() {
        let cloud = PointCloud {
            positions: vec![[1.0, 2.0, 3.0], [-0.5, 4.25, 0.0]],
            normals: Some(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
            colors: Some(vec![[255, 10, 20], [0, 128, 255]]),
            intensities: Some(vec![0.5, 1.5]),
            organized: None,
        };
        let ply = read_ply(&write_ply_binary(&cloud)).unwrap();
        assert_eq!(ply, cloud);

        let pcd = read_pcd(write_pcd_ascii(&cloud).as_bytes()).unwrap();
        assert_eq!(pcd.positions, cloud.positions);
        assert_eq!(pcd.intensities, cloud.intensities);

        let xyz = read_xyz(&write_xyz(&cloud)).unwrap();
        assert_eq!(xyz.positions, cloud.positions);
        assert_eq!(xyz.colors, cloud.colors);
    }
}
