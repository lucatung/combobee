//! Core 3D point cloud filtering, normal estimation, segmentation, primitive fitting, ICP
//! registration, and deviation inspection algorithms.

mod filter;
mod fitting;
mod register;

use std::error::Error;
use std::fmt;

use crate::vision3d::math::{Aabb3, add3, mul_mat3_vec, normalize3};
use crate::vision3d::point_cloud::PointCloud;

pub use filter::{
    crop_box, estimate_normals, radius_outlier_removal, statistical_outlier_removal,
    transform_cloud, voxel_downsample,
};
pub use fitting::{euclidean_clusters, fit_plane_ransac, fit_sphere_ransac};
pub use register::{distance_to_cloud, distance_to_plane, icp};

/// Why a 3D point cloud operation failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CloudOpError {
    EmptyCloud,
    InvalidParam(String),
    FittingFailed(String),
}

impl fmt::Display for CloudOpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyCloud => write!(f, "point cloud is empty"),
            Self::InvalidParam(m) | Self::FittingFailed(m) => f.write_str(m),
        }
    }
}

impl Error for CloudOpError {}

/// Fitted plane `dot(normal, p) + d = 0` with unit `normal`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneModel {
    pub normal: [f64; 3],
    pub d: f64,
    pub rmse: f64,
}

/// Fitted sphere `||p - center|| = radius`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereModel {
    pub center: [f64; 3],
    pub radius: f64,
    pub rmse: f64,
}

/// Summary statistics for one Euclidean cluster.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterInfo {
    pub id: u32,
    pub point_count: usize,
    pub centroid: [f32; 3],
    pub bounds: Aabb3,
}

/// ICP error metric.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum IcpMode {
    #[default]
    PointToPoint,
    PointToPlane,
}

/// Result of ICP rigid registration.
#[derive(Clone, Debug)]
pub struct IcpResult {
    pub rotation: [[f64; 3]; 3],
    pub translation: [f64; 3],
    pub rmse: f64,
    pub iterations: usize,
    pub aligned: PointCloud,
}

/// Summary statistics for signed or unsigned deviation distances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviationStats {
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub rmse: f64,
    pub span: f64,
}

pub(super) fn to_f64(p: [f32; 3]) -> [f64; 3] {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

pub(super) fn apply_rt(cloud: &PointCloud, r: &[[f64; 3]; 3], t: [f64; 3]) -> PointCloud {
    let positions = cloud
        .positions
        .iter()
        .map(|&p| {
            let q = add3(mul_mat3_vec(r, to_f64(p)), t);
            [q[0] as f32, q[1] as f32, q[2] as f32]
        })
        .collect();
    let normals = cloud.normals.as_ref().map(|ns| {
        ns.iter()
            .map(|&n| {
                let q = normalize3(mul_mat3_vec(r, to_f64(n)));
                [q[0] as f32, q[1] as f32, q[2] as f32]
            })
            .collect()
    });
    PointCloud {
        positions,
        normals,
        colors: cloud.colors.clone(),
        intensities: cloud.intensities.clone(),
        organized: cloud.organized,
    }
}
