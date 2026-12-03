//! Planar checkerboard detection and Zhang's camera calibration (pure Rust).
//!
//! - [`detect_corners`], [`grow_checkerboard`], and [`detect_checkerboard`]: Hessian saddle-point
//!   corner detection with block NMS, sub-pixel quadratic refinement, and grid growing.
//! - [`calibrate_camera`], [`compute_homography`], [`rodrigues`], [`mat_to_rodrigues`], and
//!   [`project_point`]: normalized DLT homographies, Zhang's closed-form intrinsics and extrinsics,
//!   and Levenberg-Marquardt nonlinear refinement of `[fx, fy, cx, cy, k1, k2, p1, p2]`.

mod corners;
mod solver;

use std::error::Error;
use std::fmt;

pub use corners::{detect_checkerboard, detect_corners, grow_checkerboard};
pub use solver::{
    calibrate_camera, compute_homography, mat_to_rodrigues, project_point, rodrigues,
};

/// Physical size of one checkerboard square (e.g. in millimeters).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoardGeometry {
    pub square_width: f64,
    pub square_height: f64,
}

/// Pinhole + Brown-Conrady distortion camera model.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CameraModel {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
    pub p1: f64,
    pub p2: f64,
}

/// A detected checkerboard corner with its `(col, row)` grid coordinates and sub-pixel `(x, y)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridPoint {
    pub grid_col: i32,
    pub grid_row: i32,
    pub x: f64,
    pub y: f64,
}

/// A detected checkerboard grid of interior corners (`rows × cols`).
#[derive(Clone, Debug, PartialEq)]
pub struct Checkerboard {
    pub cells: Vec<Vec<GridPoint>>,
}

impl Checkerboard {
    pub fn num_rows(&self) -> usize {
        self.cells.len()
    }

    pub fn num_cols(&self) -> usize {
        self.cells.first().map_or(0, Vec::len)
    }
}

/// Output of [`calibrate_camera`].
#[derive(Clone, Debug, PartialEq)]
pub struct CalibResult {
    pub camera: CameraModel,
    pub rms_error: f64,
    pub rms_per_image: Vec<f64>,
    pub rvecs: Vec<[f64; 3]>,
    pub tvecs: Vec<[f64; 3]>,
}

/// Why corner detection or camera calibration failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CalibError {
    InvalidParam(String),
    NotEnoughViews,
    CalibrationFailed(String),
}

impl fmt::Display for CalibError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam(msg) | Self::CalibrationFailed(msg) => f.write_str(msg),
            Self::NotEnoughViews => write!(f, "at least 3 checkerboard views are required"),
        }
    }
}

impl Error for CalibError {}
