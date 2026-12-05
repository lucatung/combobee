//! 2D ↔ 3D conversion and 3D point cloud processing operators.

use std::sync::Arc;

use combobee_utils::i18n::LocalizedText;

use combobee_vision::cloud_ops::{self, IcpMode};
use combobee_vision::convert_3d::{self, ProjectionMode};

use crate::data::{MetricValue, Metrics, Payload, PortDef, PortType, Table};
use crate::operator::{Behavior, Category, Operator, OptionDef, ParamDef, ParamKind, Params};

use super::{CLOUD_IN, CLOUD_OUT, input_cloud, input_image, input_metrics, required_metric_f64};

const PROJECTION_MODES: [OptionDef; 4] = [
    OptionDef::new("mean", "均值"),
    OptionDef::new("min", "最小值"),
    OptionDef::new("max", "最大值"),
    OptionDef::new("count", "计数"),
];
const ICP_MODES: [OptionDef; 2] = [
    OptionDef::new("point_to_point", "点到点"),
    OptionDef::new("point_to_plane", "点到面"),
];

const TWO_CLOUDS_IN: [PortDef; 2] = [
    PortDef::new("source", "Source", "源点云", PortType::PointCloud),
    PortDef::new("target", "Target", "目标点云", PortType::PointCloud),
];
const CLOUD_AND_PLANE_IN: [PortDef; 2] = [
    PortDef::new("cloud", "Cloud", "点云", PortType::PointCloud),
    PortDef::new("plane", "Plane", "平面", PortType::Metrics),
];
const FIT_OUT: [PortDef; 3] = [
    PortDef::new("inliers", "Inliers", "内点", PortType::PointCloud),
    PortDef::new("outliers", "Outliers", "离群点", PortType::PointCloud),
    PortDef::new("model", "Model", "模型", PortType::Metrics),
];
const CLUSTERS_OUT: [PortDef; 3] = [
    PortDef::new("labeled", "Labeled", "标记点云", PortType::PointCloud),
    PortDef::new("clusters", "Clusters", "聚类", PortType::Table),
    PortDef::new("summary", "Summary", "摘要", PortType::Metrics),
];
const CLOUD_AND_METRICS_OUT: [PortDef; 2] = [
    PortDef::new("cloud", "Cloud", "点云", PortType::PointCloud),
    PortDef::new("metrics", "Metrics", "指标", PortType::Metrics),
];
const DEPTH_IN: [PortDef; 1] = [PortDef::new("depth", "Depth", "深度", PortType::Image)];
const DEPTH_COLOR_IN: [PortDef; 2] = [
    PortDef::new("depth", "Depth", "深度", PortType::Image),
    PortDef::new("color", "Color", "彩色图", PortType::Image),
];
const HEIGHTMAP_IN: [PortDef; 1] = [PortDef::new(
    "heightmap",
    "Heightmap",
    "高度图",
    PortType::Image,
)];
const HEIGHTMAP_OUT: [PortDef; 1] = [PortDef::new(
    "heightmap",
    "Heightmap",
    "高度图",
    PortType::Image,
)];

const DEPTH_PARAMS: [ParamDef; 7] = [
    ParamDef {
        name: "fx",
        label: LocalizedText::new("fx", "fx"),
        description: LocalizedText::new("Focal length X in pixels.", "X 方向焦距，单位为像素。"),
        kind: ParamKind::Float {
            min: 1.0,
            max: 1e6,
            default: 500.0,
        },
    },
    ParamDef {
        name: "fy",
        label: LocalizedText::new("fy", "fy"),
        description: LocalizedText::new("Focal length Y in pixels.", "Y 方向焦距，单位为像素。"),
        kind: ParamKind::Float {
            min: 1.0,
            max: 1e6,
            default: 500.0,
        },
    },
    ParamDef {
        name: "cx",
        label: LocalizedText::new("cx", "cx"),
        description: LocalizedText::new(
            "Principal point X in pixels.",
            "主点的 X 坐标，单位为像素。",
        ),
        kind: ParamKind::Float {
            min: -1e5,
            max: 1e5,
            default: 128.0,
        },
    },
    ParamDef {
        name: "cy",
        label: LocalizedText::new("cy", "cy"),
        description: LocalizedText::new(
            "Principal point Y in pixels.",
            "主点的 Y 坐标，单位为像素。",
        ),
        kind: ParamKind::Float {
            min: -1e5,
            max: 1e5,
            default: 128.0,
        },
    },
    ParamDef {
        name: "depth_scale",
        label: LocalizedText::new("Depth scale", "深度比例"),
        description: LocalizedText::new(
            "Multiplier converting raw pixel samples into world units.",
            "将原始像素采样值转换为世界单位的倍率。",
        ),
        kind: ParamKind::Float {
            min: 1e-6,
            max: 1e6,
            default: 0.001,
        },
    },
    ParamDef {
        name: "min_depth",
        label: LocalizedText::new("Min depth", "最小深度"),
        description: LocalizedText::new("Minimum valid Z value.", "有效的最小 Z 值。"),
        kind: ParamKind::Float {
            min: 0.0,
            max: 1e6,
            default: 0.01,
        },
    },
    ParamDef {
        name: "max_depth",
        label: LocalizedText::new("Max depth", "最大深度"),
        description: LocalizedText::new("Maximum valid Z value.", "有效的最大 Z 值。"),
        kind: ParamKind::Float {
            min: 0.01,
            max: 1e7,
            default: 100.0,
        },
    },
];

pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "convert.depth_to_cloud",
        title: LocalizedText::new("Depth to cloud", "深度图转点云"),
        category: Category::Convert,
        description: LocalizedText::new(
            "Back-projects a 2D depth image into a 3D point cloud using pinhole intrinsics.",
            "使用针孔内参将二维深度图反投影为三维点云。",
        ),
        inputs: &DEPTH_IN,
        outputs: &CLOUD_OUT,
        params: &DEPTH_PARAMS,
        behavior: Behavior::Transform(run_depth_to_cloud),
    },
    Operator {
        id: "convert.depth_color_to_cloud",
        title: LocalizedText::new("RGB-D to cloud", "RGB-D 转点云"),
        category: Category::Convert,
        description: LocalizedText::new(
            "Back-projects a depth image and aligned color image into a colored 3D point cloud.",
            "将深度图和对齐的彩色图反投影为带颜色的三维点云。",
        ),
        inputs: &DEPTH_COLOR_IN,
        outputs: &CLOUD_OUT,
        params: &DEPTH_PARAMS,
        behavior: Behavior::Transform(run_depth_color_to_cloud),
    },
    Operator {
        id: "convert.heightmap_to_cloud",
        title: LocalizedText::new("Heightmap to cloud", "高度图转点云"),
        category: Category::Convert,
        description: LocalizedText::new(
            "Converts a 2.5D orthographic heightmap image into a 3D point cloud.",
            "将 2.5D 正射高度图图像转换为三维点云。",
        ),
        inputs: &HEIGHTMAP_IN,
        outputs: &CLOUD_OUT,
        params: &[
            ParamDef {
                name: "dx",
                label: LocalizedText::new("Spacing X", "X 间距"),
                description: LocalizedText::new(
                    "World distance per horizontal pixel.",
                    "每个水平像素对应的实际距离。",
                ),
                kind: ParamKind::Float {
                    min: 1e-5,
                    max: 1e5,
                    default: 0.1,
                },
            },
            ParamDef {
                name: "dy",
                label: LocalizedText::new("Spacing Y", "Y 间距"),
                description: LocalizedText::new(
                    "World distance per vertical pixel.",
                    "每个垂直像素对应的实际距离。",
                ),
                kind: ParamKind::Float {
                    min: 1e-5,
                    max: 1e5,
                    default: 0.1,
                },
            },
            ParamDef {
                name: "dz",
                label: LocalizedText::new("Scale Z", "Z 缩放"),
                description: LocalizedText::new(
                    "Multiplier converting sample values to Z height.",
                    "将采样值转换为 Z 高度的倍率。",
                ),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 0.05,
                },
            },
            ParamDef {
                name: "z_offset",
                label: LocalizedText::new("Offset Z", "Z 偏移"),
                description: LocalizedText::new(
                    "Constant Z offset added after scaling.",
                    "缩放后添加的固定 Z 偏移量。",
                ),
                kind: ParamKind::Float {
                    min: -1e6,
                    max: 1e6,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "min_z",
                label: LocalizedText::new("Min Z", "最小 Z"),
                description: LocalizedText::new("Lower Z filter bound.", "Z 过滤下限。"),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: -1e6,
                },
            },
            ParamDef {
                name: "max_z",
                label: LocalizedText::new("Max Z", "最大 Z"),
                description: LocalizedText::new("Upper Z filter bound.", "Z 过滤上限。"),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: 1e6,
                },
            },
        ],
        behavior: Behavior::Transform(run_heightmap_to_cloud),
    },
    Operator {
        id: "convert.cloud_to_heightmap",
        title: LocalizedText::new("Cloud to heightmap", "点云转高度图"),
        category: Category::Convert,
        description: LocalizedText::new(
            "Projects a 3D point cloud onto an orthographic 2D f32 heightmap image.",
            "将三维点云投影为正射二维 f32 高度图图像。",
        ),
        inputs: &CLOUD_IN,
        outputs: &HEIGHTMAP_OUT,
        params: &[
            ParamDef {
                name: "width",
                label: LocalizedText::new("Width", "宽度"),
                description: LocalizedText::new(
                    "Output image width in pixels.",
                    "输出图像宽度，单位为像素。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 4096,
                    default: 256,
                },
            },
            ParamDef {
                name: "height",
                label: LocalizedText::new("Height", "高度"),
                description: LocalizedText::new(
                    "Output image height in pixels.",
                    "输出图像高度，单位为像素。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 4096,
                    default: 256,
                },
            },
            ParamDef {
                name: "mode",
                label: LocalizedText::new("Mode", "模式"),
                description: LocalizedText::new(
                    "Per-cell Z aggregation mode.",
                    "每个栅格单元的 Z 聚合模式。",
                ),
                kind: ParamKind::Choice(&PROJECTION_MODES, "mean"),
            },
        ],
        behavior: Behavior::Transform(run_cloud_to_heightmap),
    },
    // --- Milestone 3: Core 3D Point Cloud Operators ---
    Operator {
        id: "cloud.crop_box",
        title: LocalizedText::new("3D crop box", "三维裁剪框"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Keeps points inside (or outside) an axis-aligned 3D bounding box.",
            "保留轴对齐三维包围盒内（或外）的点。",
        ),
        inputs: &CLOUD_IN,
        outputs: &CLOUD_OUT,
        params: &[
            ParamDef {
                name: "min_x",
                label: LocalizedText::new("Min X", "最小 X"),
                description: LocalizedText::new("Minimum X coordinate.", "最小 X 坐标。"),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: -10.0,
                },
            },
            ParamDef {
                name: "min_y",
                label: LocalizedText::new("Min Y", "最小 Y"),
                description: LocalizedText::new("Minimum Y coordinate.", "最小 Y 坐标。"),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: -10.0,
                },
            },
            ParamDef {
                name: "min_z",
                label: LocalizedText::new("Min Z", "最小 Z"),
                description: LocalizedText::new("Minimum Z coordinate.", "最小 Z 坐标。"),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: -10.0,
                },
            },
            ParamDef {
                name: "max_x",
                label: LocalizedText::new("Max X", "最大 X"),
                description: LocalizedText::new("Maximum X coordinate.", "最大 X 坐标。"),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: 10.0,
                },
            },
            ParamDef {
                name: "max_y",
                label: LocalizedText::new("Max Y", "最大 Y"),
                description: LocalizedText::new("Maximum Y coordinate.", "最大 Y 坐标。"),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: 10.0,
                },
            },
            ParamDef {
                name: "max_z",
                label: LocalizedText::new("Max Z", "最大 Z"),
                description: LocalizedText::new("Maximum Z coordinate.", "最大 Z 坐标。"),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: 10.0,
                },
            },
            ParamDef {
                name: "invert",
                label: LocalizedText::new("Invert", "反转"),
                description: LocalizedText::new(
                    "Keep points outside the box instead of inside.",
                    "保留包围盒外而非内部的点。",
                ),
                kind: ParamKind::Bool(false),
            },
        ],
        behavior: Behavior::Transform(run_crop_box),
    },
    Operator {
        id: "cloud.voxel_downsample",
        title: LocalizedText::new("Voxel downsample", "体素降采样"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Downsamples a point cloud by centroid averaging inside each voxel cube.",
            "在每个体素立方体内按质心平均对点云降采样。",
        ),
        inputs: &CLOUD_IN,
        outputs: &CLOUD_OUT,
        params: &[ParamDef {
            name: "voxel_size",
            label: LocalizedText::new("Voxel size", "体素大小"),
            description: LocalizedText::new(
                "Edge length of each cubic voxel.",
                "每个立方体体素的边长。",
            ),
            kind: ParamKind::Float {
                min: 1e-4,
                max: 1e5,
                default: 0.25,
            },
        }],
        behavior: Behavior::Transform(run_voxel_downsample),
    },
    Operator {
        id: "cloud.sor_filter",
        title: LocalizedText::new("Statistical outlier removal", "统计滤波去离群点"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Removes points whose mean k-NN distance exceeds mean + std_ratio * std.",
            "去除平均 k 近邻距离超过 mean + std_ratio * std 的点。",
        ),
        inputs: &CLOUD_IN,
        outputs: &CLOUD_OUT,
        params: &[
            ParamDef {
                name: "k_neighbors",
                label: LocalizedText::new("Neighbors", "邻点数"),
                description: LocalizedText::new(
                    "Number of nearest neighbors evaluated per point.",
                    "每个点参与计算的最近邻点数。",
                ),
                kind: ParamKind::Int {
                    min: 2,
                    max: 256,
                    default: 16,
                },
            },
            ParamDef {
                name: "std_ratio",
                label: LocalizedText::new("Std ratio", "标准差倍率"),
                description: LocalizedText::new(
                    "Standard-deviation multiplier for the outlier threshold.",
                    "离群点阈值使用的标准差倍率。",
                ),
                kind: ParamKind::Float {
                    min: 0.1,
                    max: 10.0,
                    default: 2.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_sor_filter),
    },
    Operator {
        id: "cloud.ror_filter",
        title: LocalizedText::new("Radius outlier removal", "半径滤波去离群点"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Removes points that have fewer than min_neighbors points within radius.",
            "去除半径内邻近点少于 min_neighbors 个的点。",
        ),
        inputs: &CLOUD_IN,
        outputs: &CLOUD_OUT,
        params: &[
            ParamDef {
                name: "radius",
                label: LocalizedText::new("Radius", "半径"),
                description: LocalizedText::new("Search sphere radius.", "搜索球体半径。"),
                kind: ParamKind::Float {
                    min: 1e-4,
                    max: 1e5,
                    default: 0.5,
                },
            },
            ParamDef {
                name: "min_neighbors",
                label: LocalizedText::new("Min neighbors", "最少邻点"),
                description: LocalizedText::new(
                    "Minimum neighbor count required to keep a point.",
                    "保留一个点所需的最少邻点数。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 1000,
                    default: 4,
                },
            },
        ],
        behavior: Behavior::Transform(run_ror_filter),
    },
    Operator {
        id: "cloud.transform",
        title: LocalizedText::new("Transform cloud", "点云变换"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Applies a 6-DoF rigid Euler rotation (degrees) and translation.",
            "对点云应用六自由度刚性欧拉旋转（度）和平移。",
        ),
        inputs: &CLOUD_IN,
        outputs: &CLOUD_OUT,
        params: &[
            ParamDef {
                name: "tx",
                label: LocalizedText::new("Translate X", "X 平移"),
                description: LocalizedText::new("Translation along X.", "沿 X 轴平移。"),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "ty",
                label: LocalizedText::new("Translate Y", "Y 平移"),
                description: LocalizedText::new("Translation along Y.", "沿 Y 轴平移。"),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "tz",
                label: LocalizedText::new("Translate Z", "Z 平移"),
                description: LocalizedText::new("Translation along Z.", "沿 Z 轴平移。"),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "rx_deg",
                label: LocalizedText::new("Roll X (deg)", "X 轴横滚（度）"),
                description: LocalizedText::new(
                    "Rotation around X in degrees.",
                    "绕 X 轴旋转，单位为度。",
                ),
                kind: ParamKind::Float {
                    min: -360.0,
                    max: 360.0,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "ry_deg",
                label: LocalizedText::new("Pitch Y (deg)", "Y 轴俯仰（度）"),
                description: LocalizedText::new(
                    "Rotation around Y in degrees.",
                    "绕 Y 轴旋转，单位为度。",
                ),
                kind: ParamKind::Float {
                    min: -360.0,
                    max: 360.0,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "rz_deg",
                label: LocalizedText::new("Yaw Z (deg)", "Z 轴偏航（度）"),
                description: LocalizedText::new(
                    "Rotation around Z in degrees.",
                    "绕 Z 轴旋转，单位为度。",
                ),
                kind: ParamKind::Float {
                    min: -360.0,
                    max: 360.0,
                    default: 0.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_transform_cloud),
    },
    Operator {
        id: "cloud.estimate_normals",
        title: LocalizedText::new("Estimate normals", "估计法线"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Estimates oriented unit surface normals using local k-NN PCA.",
            "使用局部 k 近邻 PCA 估计带方向的单位表面法线。",
        ),
        inputs: &CLOUD_IN,
        outputs: &CLOUD_OUT,
        params: &[
            ParamDef {
                name: "k_neighbors",
                label: LocalizedText::new("Neighbors", "邻点数"),
                description: LocalizedText::new(
                    "k-NN neighborhood size for PCA.",
                    "PCA 使用的 k 近邻数量。",
                ),
                kind: ParamKind::Int {
                    min: 3,
                    max: 128,
                    default: 16,
                },
            },
            ParamDef {
                name: "view_x",
                label: LocalizedText::new("View X", "视点 X"),
                description: LocalizedText::new(
                    "Viewpoint X for consistent normal orientation.",
                    "用于统一法线方向的视点 X 坐标。",
                ),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "view_y",
                label: LocalizedText::new("View Y", "视点 Y"),
                description: LocalizedText::new(
                    "Viewpoint Y for consistent normal orientation.",
                    "用于统一法线方向的视点 Y 坐标。",
                ),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "view_z",
                label: LocalizedText::new("View Z", "视点 Z"),
                description: LocalizedText::new(
                    "Viewpoint Z for consistent normal orientation.",
                    "用于统一法线方向的视点 Z 坐标。",
                ),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: 1000.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_estimate_normals),
    },
    Operator {
        id: "cloud.fit_plane",
        title: LocalizedText::new("RANSAC plane fit", "RANSAC 平面拟合"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Fits a dominant plane with RANSAC + PCA refit, outputting inliers, outliers, and plane metrics.",
            "用 RANSAC 加 PCA 重拟合主平面，输出内点、离群点和平面指标。",
        ),
        inputs: &CLOUD_IN,
        outputs: &FIT_OUT,
        params: &[
            ParamDef {
                name: "distance_threshold",
                label: LocalizedText::new("Threshold", "阈值"),
                description: LocalizedText::new(
                    "Maximum point-to-plane distance for inliers.",
                    "内点允许的最大点到面距离。",
                ),
                kind: ParamKind::Float {
                    min: 1e-5,
                    max: 1e4,
                    default: 0.1,
                },
            },
            ParamDef {
                name: "max_iterations",
                label: LocalizedText::new("Iterations", "迭代次数"),
                description: LocalizedText::new("RANSAC hypothesis count.", "RANSAC 假设数量。"),
                kind: ParamKind::Int {
                    min: 10,
                    max: 20_000,
                    default: 300,
                },
            },
            ParamDef {
                name: "seed",
                label: LocalizedText::new("Seed", "随机种子"),
                description: LocalizedText::new(
                    "Deterministic RANSAC seed.",
                    "确定性的 RANSAC 随机种子。",
                ),
                kind: ParamKind::Int {
                    min: 0,
                    max: u32::MAX as i64,
                    default: 1,
                },
            },
        ],
        behavior: Behavior::Transform(run_fit_plane),
    },
    Operator {
        id: "cloud.fit_sphere",
        title: LocalizedText::new("RANSAC sphere fit", "RANSAC 球体拟合"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Fits a dominant sphere with 4-point RANSAC, outputting inliers, outliers, and sphere metrics.",
            "用四点 RANSAC 拟合主球体，输出内点、离群点和球体指标。",
        ),
        inputs: &CLOUD_IN,
        outputs: &FIT_OUT,
        params: &[
            ParamDef {
                name: "distance_threshold",
                label: LocalizedText::new("Threshold", "阈值"),
                description: LocalizedText::new(
                    "Maximum radial error for inliers.",
                    "内点允许的最大径向误差。",
                ),
                kind: ParamKind::Float {
                    min: 1e-5,
                    max: 1e4,
                    default: 0.1,
                },
            },
            ParamDef {
                name: "max_iterations",
                label: LocalizedText::new("Iterations", "迭代次数"),
                description: LocalizedText::new("RANSAC hypothesis count.", "RANSAC 假设数量。"),
                kind: ParamKind::Int {
                    min: 10,
                    max: 20_000,
                    default: 400,
                },
            },
            ParamDef {
                name: "seed",
                label: LocalizedText::new("Seed", "随机种子"),
                description: LocalizedText::new(
                    "Deterministic RANSAC seed.",
                    "确定性的 RANSAC 随机种子。",
                ),
                kind: ParamKind::Int {
                    min: 0,
                    max: u32::MAX as i64,
                    default: 1,
                },
            },
        ],
        behavior: Behavior::Transform(run_fit_sphere),
    },
    Operator {
        id: "cloud.euclidean_clusters",
        title: LocalizedText::new("Euclidean clusters", "欧几里得聚类"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Segments a point cloud into connected Euclidean clusters.",
            "将点云分割为连通的欧几里得聚类。",
        ),
        inputs: &CLOUD_IN,
        outputs: &CLUSTERS_OUT,
        params: &[
            ParamDef {
                name: "tolerance",
                label: LocalizedText::new("Tolerance", "容差"),
                description: LocalizedText::new(
                    "Maximum neighbor distance within a cluster.",
                    "聚类内允许的最大邻点距离。",
                ),
                kind: ParamKind::Float {
                    min: 1e-4,
                    max: 1e4,
                    default: 0.5,
                },
            },
            ParamDef {
                name: "min_size",
                label: LocalizedText::new("Min points", "最少点数"),
                description: LocalizedText::new(
                    "Minimum points required for a cluster.",
                    "形成聚类所需的最少点数。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 10_000_000,
                    default: 20,
                },
            },
            ParamDef {
                name: "max_size",
                label: LocalizedText::new("Max points", "最大点数"),
                description: LocalizedText::new(
                    "Maximum points allowed in a cluster.",
                    "单个聚类允许的最大点数。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 10_000_000,
                    default: 1_000_000,
                },
            },
        ],
        behavior: Behavior::Transform(run_euclidean_clusters),
    },
    Operator {
        id: "cloud.icp",
        title: LocalizedText::new("ICP registration", "ICP 配准"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Aligns a source point cloud onto a target cloud using point-to-point or point-to-plane ICP.",
            "使用点到点或点到面 ICP 将源点云对齐到目标点云。",
        ),
        inputs: &TWO_CLOUDS_IN,
        outputs: &CLOUD_AND_METRICS_OUT,
        params: &[
            ParamDef {
                name: "mode",
                label: LocalizedText::new("Mode", "模式"),
                description: LocalizedText::new("ICP error metric.", "ICP 误差度量方式。"),
                kind: ParamKind::Choice(&ICP_MODES, "point_to_point"),
            },
            ParamDef {
                name: "max_iterations",
                label: LocalizedText::new("Iterations", "迭代次数"),
                description: LocalizedText::new("Maximum ICP iterations.", "ICP 最大迭代次数。"),
                kind: ParamKind::Int {
                    min: 1,
                    max: 500,
                    default: 40,
                },
            },
            ParamDef {
                name: "max_distance",
                label: LocalizedText::new("Max distance", "最大距离"),
                description: LocalizedText::new(
                    "Maximum correspondence search distance.",
                    "最大对应点搜索距离。",
                ),
                kind: ParamKind::Float {
                    min: 1e-4,
                    max: 1e5,
                    default: 2.0,
                },
            },
            ParamDef {
                name: "tolerance",
                label: LocalizedText::new("Tolerance", "容差"),
                description: LocalizedText::new(
                    "Convergence RMSE delta threshold.",
                    "均方根误差变化量的收敛阈值。",
                ),
                kind: ParamKind::Float {
                    min: 1e-9,
                    max: 10.0,
                    default: 1e-5,
                },
            },
        ],
        behavior: Behavior::Transform(run_icp),
    },
    Operator {
        id: "cloud.distance_to_plane",
        title: LocalizedText::new("Distance to plane", "到平面距离"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Computes signed point-to-plane deviation (flatness/coplanarity) stored as intensity.",
            "计算带符号的点到平面偏差（平整度/共面性），存为强度。",
        ),
        inputs: &CLOUD_IN,
        outputs: &CLOUD_AND_METRICS_OUT,
        params: &[
            ParamDef {
                name: "nx",
                label: LocalizedText::new("Normal X", "法线 X"),
                description: LocalizedText::new("Plane normal X.", "平面法线的 X 分量。"),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "ny",
                label: LocalizedText::new("Normal Y", "法线 Y"),
                description: LocalizedText::new("Plane normal Y.", "平面法线的 Y 分量。"),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "nz",
                label: LocalizedText::new("Normal Z", "法线 Z"),
                description: LocalizedText::new("Plane normal Z.", "平面法线的 Z 分量。"),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 1.0,
                },
            },
            ParamDef {
                name: "d",
                label: LocalizedText::new("Offset d", "偏移量 d"),
                description: LocalizedText::new(
                    "Plane equation offset (n·p + d = 0).",
                    "平面方程偏移量（n·p + d = 0）。",
                ),
                kind: ParamKind::Float {
                    min: -1e7,
                    max: 1e7,
                    default: 0.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_distance_to_plane),
    },
    Operator {
        id: "cloud.distance_to_fitted_plane",
        title: LocalizedText::new("Distance to fitted plane", "到拟合平面距离"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Computes signed point-to-plane deviation using the plane Metrics output of cloud.fit_plane.",
            "使用 cloud.fit_plane 的平面 Metrics 输出计算带符号的点到平面偏差。",
        ),
        inputs: &CLOUD_AND_PLANE_IN,
        outputs: &CLOUD_AND_METRICS_OUT,
        params: &[],
        behavior: Behavior::Transform(run_distance_to_fitted_plane),
    },
    Operator {
        id: "cloud.distance_to_cloud",
        title: LocalizedText::new("Distance to cloud", "到点云距离"),
        category: Category::PointCloud,
        description: LocalizedText::new(
            "Computes nearest-neighbor deviation from source cloud to reference target cloud.",
            "计算源点云到参考目标点云的最近邻偏差。",
        ),
        inputs: &TWO_CLOUDS_IN,
        outputs: &CLOUD_AND_METRICS_OUT,
        params: &[],
        behavior: Behavior::Transform(run_distance_to_cloud),
    },
];

fn run_depth_to_cloud(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let pc = convert_3d::depth_to_cloud(
        input_image(inputs, 0)?,
        None,
        params.float("fx"),
        params.float("fy"),
        params.float("cx"),
        params.float("cy"),
        params.float("depth_scale"),
        params.float("min_depth"),
        params.float("max_depth"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::PointCloud(Arc::new(pc))])
}

fn run_depth_color_to_cloud(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let pc = convert_3d::depth_to_cloud(
        input_image(inputs, 0)?,
        Some(input_image(inputs, 1)?),
        params.float("fx"),
        params.float("fy"),
        params.float("cx"),
        params.float("cy"),
        params.float("depth_scale"),
        params.float("min_depth"),
        params.float("max_depth"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::PointCloud(Arc::new(pc))])
}

fn run_heightmap_to_cloud(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let pc = convert_3d::heightmap_to_cloud(
        input_image(inputs, 0)?,
        params.float("dx"),
        params.float("dy"),
        params.float("dz"),
        params.float("z_offset"),
        params.float("min_z"),
        params.float("max_z"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::PointCloud(Arc::new(pc))])
}

fn run_cloud_to_heightmap(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let mode = match params.text("mode") {
        "min" => ProjectionMode::Min,
        "max" => ProjectionMode::Max,
        "count" => ProjectionMode::Count,
        _ => ProjectionMode::Mean,
    };
    let out = convert_3d::cloud_to_heightmap(
        input_cloud(inputs, 0)?,
        params.int("width") as u32,
        params.int("height") as u32,
        mode,
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_crop_box(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = cloud_ops::crop_box(
        input_cloud(inputs, 0)?,
        [
            params.float("min_x") as f32,
            params.float("min_y") as f32,
            params.float("min_z") as f32,
        ],
        [
            params.float("max_x") as f32,
            params.float("max_y") as f32,
            params.float("max_z") as f32,
        ],
        params.bool("invert"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::PointCloud(Arc::new(out))])
}

fn run_voxel_downsample(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out =
        cloud_ops::voxel_downsample(input_cloud(inputs, 0)?, params.float("voxel_size") as f32)
            .map_err(|e| e.to_string())?;
    Ok(vec![Payload::PointCloud(Arc::new(out))])
}

fn run_sor_filter(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = cloud_ops::statistical_outlier_removal(
        input_cloud(inputs, 0)?,
        params.int("k_neighbors") as usize,
        params.float("std_ratio"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::PointCloud(Arc::new(out))])
}

fn run_ror_filter(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = cloud_ops::radius_outlier_removal(
        input_cloud(inputs, 0)?,
        params.float("radius") as f32,
        params.int("min_neighbors") as usize,
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::PointCloud(Arc::new(out))])
}

fn run_transform_cloud(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = cloud_ops::transform_cloud(
        input_cloud(inputs, 0)?,
        [params.float("tx"), params.float("ty"), params.float("tz")],
        params.float("rx_deg"),
        params.float("ry_deg"),
        params.float("rz_deg"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::PointCloud(Arc::new(out))])
}

fn run_estimate_normals(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = cloud_ops::estimate_normals(
        input_cloud(inputs, 0)?,
        params.int("k_neighbors") as usize,
        [
            params.float("view_x") as f32,
            params.float("view_y") as f32,
            params.float("view_z") as f32,
        ],
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::PointCloud(Arc::new(out))])
}

fn run_fit_plane(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let (model, inliers, outliers) = cloud_ops::fit_plane_ransac(
        input_cloud(inputs, 0)?,
        params.float("distance_threshold"),
        params.int("max_iterations") as usize,
        params.int("seed") as u64,
    )
    .map_err(|e| e.to_string())?;
    let mut metrics = Metrics::new();
    metrics.insert("nx", MetricValue::Float(model.normal[0]));
    metrics.insert("ny", MetricValue::Float(model.normal[1]));
    metrics.insert("nz", MetricValue::Float(model.normal[2]));
    metrics.insert("d", MetricValue::Float(model.d));
    metrics.insert("rmse", MetricValue::Float(model.rmse));
    metrics.insert("inlier_count", MetricValue::Int(inliers.len() as i64));
    metrics.insert("outlier_count", MetricValue::Int(outliers.len() as i64));
    Ok(vec![
        Payload::PointCloud(Arc::new(inliers)),
        Payload::PointCloud(Arc::new(outliers)),
        Payload::Metrics(Arc::new(metrics)),
    ])
}

fn run_fit_sphere(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let (model, inliers, outliers) = cloud_ops::fit_sphere_ransac(
        input_cloud(inputs, 0)?,
        params.float("distance_threshold"),
        params.int("max_iterations") as usize,
        params.int("seed") as u64,
    )
    .map_err(|e| e.to_string())?;
    let mut metrics = Metrics::new();
    metrics.insert("cx", MetricValue::Float(model.center[0]));
    metrics.insert("cy", MetricValue::Float(model.center[1]));
    metrics.insert("cz", MetricValue::Float(model.center[2]));
    metrics.insert("radius", MetricValue::Float(model.radius));
    metrics.insert("rmse", MetricValue::Float(model.rmse));
    metrics.insert("inlier_count", MetricValue::Int(inliers.len() as i64));
    metrics.insert("outlier_count", MetricValue::Int(outliers.len() as i64));
    Ok(vec![
        Payload::PointCloud(Arc::new(inliers)),
        Payload::PointCloud(Arc::new(outliers)),
        Payload::Metrics(Arc::new(metrics)),
    ])
}

fn run_euclidean_clusters(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let (labeled, clusters) = cloud_ops::euclidean_clusters(
        input_cloud(inputs, 0)?,
        params.float("tolerance") as f32,
        params.int("min_size") as usize,
        params.int("max_size") as usize,
    )
    .map_err(|e| e.to_string())?;
    let mut table = Table::new([
        "id", "points", "cx", "cy", "cz", "span_x", "span_y", "span_z",
    ]);
    for c in &clusters {
        let ext = c.bounds.extents();
        table.push_row(vec![
            MetricValue::Int(c.id as i64),
            MetricValue::Int(c.point_count as i64),
            MetricValue::Float(c.centroid[0] as f64),
            MetricValue::Float(c.centroid[1] as f64),
            MetricValue::Float(c.centroid[2] as f64),
            MetricValue::Float(ext[0] as f64),
            MetricValue::Float(ext[1] as f64),
            MetricValue::Float(ext[2] as f64),
        ]);
    }
    let mut summary = Metrics::new();
    summary.insert("cluster_count", MetricValue::Int(clusters.len() as i64));
    summary.insert("clustered_points", MetricValue::Int(labeled.len() as i64));
    Ok(vec![
        Payload::PointCloud(Arc::new(labeled)),
        Payload::Table(Arc::new(table)),
        Payload::Metrics(Arc::new(summary)),
    ])
}

fn run_icp(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let mode = match params.text("mode") {
        "point_to_plane" => IcpMode::PointToPlane,
        _ => IcpMode::PointToPoint,
    };
    let res = cloud_ops::icp(
        input_cloud(inputs, 0)?,
        input_cloud(inputs, 1)?,
        mode,
        params.int("max_iterations") as usize,
        params.float("max_distance") as f32,
        params.float("tolerance"),
    )
    .map_err(|e| e.to_string())?;
    let mut metrics = Metrics::new();
    metrics.insert("rmse", MetricValue::Float(res.rmse));
    metrics.insert("iterations", MetricValue::Int(res.iterations as i64));
    metrics.insert("tx", MetricValue::Float(res.translation[0]));
    metrics.insert("ty", MetricValue::Float(res.translation[1]));
    metrics.insert("tz", MetricValue::Float(res.translation[2]));
    for (r, row) in res.rotation.iter().enumerate() {
        for (c, value) in row.iter().enumerate() {
            metrics.insert(format!("r{r}{c}"), MetricValue::Float(*value));
        }
    }
    Ok(vec![
        Payload::PointCloud(Arc::new(res.aligned)),
        Payload::Metrics(Arc::new(metrics)),
    ])
}

fn run_distance_to_plane(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let (out, stats) = cloud_ops::distance_to_plane(
        input_cloud(inputs, 0)?,
        [params.float("nx"), params.float("ny"), params.float("nz")],
        params.float("d"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![
        Payload::PointCloud(Arc::new(out)),
        Payload::Metrics(Arc::new(deviation_metrics(stats))),
    ])
}

fn run_distance_to_fitted_plane(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let plane = input_metrics(inputs, 1)?;
    let normal = [
        required_metric_f64(plane, "nx")?,
        required_metric_f64(plane, "ny")?,
        required_metric_f64(plane, "nz")?,
    ];
    let d = required_metric_f64(plane, "d")?;
    let (out, stats) = cloud_ops::distance_to_plane(input_cloud(inputs, 0)?, normal, d)
        .map_err(|e| e.to_string())?;
    Ok(vec![
        Payload::PointCloud(Arc::new(out)),
        Payload::Metrics(Arc::new(deviation_metrics(stats))),
    ])
}

fn run_distance_to_cloud(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let (out, stats) =
        cloud_ops::distance_to_cloud(input_cloud(inputs, 0)?, input_cloud(inputs, 1)?)
            .map_err(|e| e.to_string())?;
    Ok(vec![
        Payload::PointCloud(Arc::new(out)),
        Payload::Metrics(Arc::new(deviation_metrics(stats))),
    ])
}

fn deviation_metrics(stats: cloud_ops::DeviationStats) -> Metrics {
    let mut m = Metrics::new();
    m.insert("min", MetricValue::Float(stats.min));
    m.insert("max", MetricValue::Float(stats.max));
    m.insert("mean", MetricValue::Float(stats.mean));
    m.insert("rmse", MetricValue::Float(stats.rmse));
    m.insert("span", MetricValue::Float(stats.span));
    m
}
