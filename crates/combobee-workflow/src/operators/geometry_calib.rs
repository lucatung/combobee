//! Geometric transforms, lens undistortion, and planar camera calibration operators.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use combobee_utils::lt;
use combobee_vision::calibration::{self, BoardGeometry};
use combobee_vision::geometry::{self, Interpolation};
use combobee_vision::io;

use crate::data::{
    AnnotatedImage, ImageEdit, MetricValue, Metrics, Payload, PortDef, PortType, Table,
};
use crate::operator::{
    Behavior, Category, Operator, OptionDef, ParamDef, ParamKind, Params, PathKind,
};

use super::{
    IMAGE_IN, IMAGE_OUT, TABLE_AND_METRICS_OUT, input_image, input_image_arc, input_metrics,
    metric_as_f64, required_metric_f64,
};

const INTERPOLATIONS: [OptionDef; 3] = [
    OptionDef::new("nearest", "最近邻"),
    OptionDef::new("bilinear", "双线性"),
    OptionDef::new("bicubic", "双三次"),
];
const IMAGE_AND_CAMERA_IN: [PortDef; 2] = [
    PortDef::new("image", "Image", "图像", PortType::Image),
    PortDef::new("camera", "Camera", "相机", PortType::Metrics),
];
const IMAGE_AND_POSE_IN: [PortDef; 2] = [
    PortDef::new("image", "Image", "图像", PortType::Image),
    PortDef::new("pose", "Pose", "位姿", PortType::Any),
];
const IMAGE_AND_TRANSFORM_OUT: [PortDef; 2] = [
    PortDef::new("image", "Image", "图像", PortType::Image),
    PortDef::new("transform", "Transform", "变换", PortType::Metrics),
];

pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "geom.crop",
        title: lt!("Crop ROI", "裁剪 ROI"),
        category: Category::Geometry,
        description: lt!(
            "Extracts a rectangular region of interest.",
            "提取矩形感兴趣区域。"
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "x",
                label: lt!("X", "X"),
                description: lt!("Left coordinate in pixels.", "左侧坐标，单位为像素。"),
                kind: ParamKind::Int {
                    min: 0,
                    max: 65536,
                    default: 0,
                },
            },
            ParamDef {
                name: "y",
                label: lt!("Y", "Y"),
                description: lt!("Top coordinate in pixels.", "顶部坐标，单位为像素。"),
                kind: ParamKind::Int {
                    min: 0,
                    max: 65536,
                    default: 0,
                },
            },
            ParamDef {
                name: "width",
                label: lt!("Width", "宽度"),
                description: lt!("ROI width in pixels.", "ROI 宽度，单位为像素。"),
                kind: ParamKind::Int {
                    min: 1,
                    max: 65536,
                    default: 128,
                },
            },
            ParamDef {
                name: "height",
                label: lt!("Height", "高度"),
                description: lt!("ROI height in pixels.", "ROI 高度，单位为像素。"),
                kind: ParamKind::Int {
                    min: 1,
                    max: 65536,
                    default: 128,
                },
            },
        ],
        behavior: Behavior::Transform(run_crop),
    },
    Operator {
        id: "geom.resize",
        title: lt!("Resize", "缩放"),
        category: Category::Geometry,
        description: lt!(
            "Resizes an image with nearest, bilinear, or bicubic interpolation.",
            "使用最近邻、双线性或双三次插值缩放图像。"
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "width",
                label: lt!("Width", "宽度"),
                description: lt!("Output width in pixels.", "输出宽度，单位为像素。"),
                kind: ParamKind::Int {
                    min: 1,
                    max: 16384,
                    default: 256,
                },
            },
            ParamDef {
                name: "height",
                label: lt!("Height", "高度"),
                description: lt!("Output height in pixels.", "输出高度，单位为像素。"),
                kind: ParamKind::Int {
                    min: 1,
                    max: 16384,
                    default: 256,
                },
            },
            ParamDef {
                name: "interpolation",
                label: lt!("Interpolation", "插值方式"),
                description: lt!("Resampling kernel.", "重采样核。"),
                kind: ParamKind::Choice(&INTERPOLATIONS, "bilinear"),
            },
        ],
        behavior: Behavior::Transform(run_resize),
    },
    Operator {
        id: "geom.flip",
        title: lt!("Flip", "翻转"),
        category: Category::Geometry,
        description: lt!(
            "Flips an image horizontally and/or vertically.",
            "水平和/或垂直翻转图像。"
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "horizontal",
                label: lt!("Horizontal", "水平翻转"),
                description: lt!("Mirror left-to-right.", "左右镜像。"),
                kind: ParamKind::Bool(true),
            },
            ParamDef {
                name: "vertical",
                label: lt!("Vertical", "垂直翻转"),
                description: lt!("Mirror top-to-bottom.", "上下镜像。"),
                kind: ParamKind::Bool(false),
            },
        ],
        behavior: Behavior::Transform(run_flip),
    },
    Operator {
        id: "geom.rotate",
        title: lt!("Rotate", "旋转"),
        category: Category::Geometry,
        description: lt!(
            "Rotates an image counter-clockwise around its center.",
            "围绕图像中心逆时针旋转图像。"
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "angle_deg",
                label: lt!("Angle (deg)", "角度（度）"),
                description: lt!(
                    "Counter-clockwise rotation in degrees.",
                    "逆时针旋转角度，单位为度。"
                ),
                kind: ParamKind::Float {
                    min: -360.0,
                    max: 360.0,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "interpolation",
                label: lt!("Interpolation", "插值方式"),
                description: lt!("Resampling kernel.", "重采样核。"),
                kind: ParamKind::Choice(&INTERPOLATIONS, "bilinear"),
            },
        ],
        behavior: Behavior::Transform(run_rotate),
    },
    Operator {
        id: "geom.affine",
        title: lt!("Affine warp", "仿射变换"),
        category: Category::Geometry,
        description: lt!(
            "Warps an image by a 2×3 forward affine matrix [a, b, tx; c, d, ty].",
            "按 2×3 正向仿射矩阵 [a, b, tx; c, d, ty] 变换图像。"
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "a",
                label: lt!("a (m00)", "a (m00)"),
                description: lt!("X scale / cosine term.", "X 缩放 / 余弦项。"),
                kind: ParamKind::Float {
                    min: -1e4,
                    max: 1e4,
                    default: 1.0,
                },
            },
            ParamDef {
                name: "b",
                label: lt!("b (m01)", "b (m01)"),
                description: lt!("X shear / -sine term.", "X 剪切 / 负正弦项。"),
                kind: ParamKind::Float {
                    min: -1e4,
                    max: 1e4,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "tx",
                label: lt!("tx", "tx"),
                description: lt!(
                    "Horizontal translation in pixels.",
                    "水平平移量，单位为像素。"
                ),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "c",
                label: lt!("c (m10)", "c (m10)"),
                description: lt!("Y shear / sine term.", "Y 剪切 / 正弦项。"),
                kind: ParamKind::Float {
                    min: -1e4,
                    max: 1e4,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "d",
                label: lt!("d (m11)", "d (m11)"),
                description: lt!("Y scale / cosine term.", "Y 缩放 / 余弦项。"),
                kind: ParamKind::Float {
                    min: -1e4,
                    max: 1e4,
                    default: 1.0,
                },
            },
            ParamDef {
                name: "ty",
                label: lt!("ty", "ty"),
                description: lt!(
                    "Vertical translation in pixels.",
                    "垂直平移量，单位为像素。"
                ),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "width",
                label: lt!("Width", "宽度"),
                description: lt!(
                    "Output width in pixels (0 keeps input width).",
                    "输出宽度，单位为像素；0 表示保持输入宽度。"
                ),
                kind: ParamKind::Int {
                    min: 0,
                    max: 16384,
                    default: 0,
                },
            },
            ParamDef {
                name: "height",
                label: lt!("Height", "高度"),
                description: lt!(
                    "Output height in pixels (0 keeps input height).",
                    "输出高度，单位为像素；0 表示保持输入高度。"
                ),
                kind: ParamKind::Int {
                    min: 0,
                    max: 16384,
                    default: 0,
                },
            },
            ParamDef {
                name: "interpolation",
                label: lt!("Interpolation", "插值方式"),
                description: lt!("Resampling kernel.", "重采样核。"),
                kind: ParamKind::Choice(&INTERPOLATIONS, "bilinear"),
            },
        ],
        behavior: Behavior::Transform(run_affine),
    },
    Operator {
        id: "geom.align",
        title: lt!("Coordinate align", "坐标对齐"),
        category: Category::Geometry,
        description: lt!(
            "Rigidly aligns an image to a canonical reference frame using a detected pose from template matching, blobs, or a loop item.",
            "根据模板匹配、连通域或循环项检测到的位姿，将图像刚性对齐到标准参考坐标系。"
        ),
        inputs: &IMAGE_AND_POSE_IN,
        outputs: &IMAGE_AND_TRANSFORM_OUT,
        params: &[
            ParamDef {
                name: "match_index",
                label: lt!("Match index", "匹配索引"),
                description: lt!(
                    "Zero-based row index when pose input is a Table.",
                    "当位姿输入为表格时的从零开始行索引。"
                ),
                kind: ParamKind::Int {
                    min: 0,
                    max: 1000,
                    default: 0,
                },
            },
            ParamDef {
                name: "use_image_center",
                label: lt!("Align to center", "对齐到中心"),
                description: lt!(
                    "Place the matched pose at the output image center instead of (ref_x, ref_y).",
                    "将匹配位姿对齐到输出图像中心，而非 (ref_x, ref_y)。"
                ),
                kind: ParamKind::Bool(true),
            },
            ParamDef {
                name: "ref_x",
                label: lt!("Ref X", "参考 X"),
                description: lt!(
                    "Target X coordinate in pixels (used when Align to center is off).",
                    "目标 X 坐标（像素，关闭“对齐到中心”时生效）。"
                ),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "ref_y",
                label: lt!("Ref Y", "参考 Y"),
                description: lt!(
                    "Target Y coordinate in pixels (used when Align to center is off).",
                    "目标 Y 坐标（像素，关闭“对齐到中心”时生效）。"
                ),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "ref_angle_deg",
                label: lt!("Ref angle (deg)", "参考角度 (度)"),
                description: lt!(
                    "Target orientation angle in degrees.",
                    "目标方向角度，单位为度。"
                ),
                kind: ParamKind::Float {
                    min: -360.0,
                    max: 360.0,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "width",
                label: lt!("Width", "宽度"),
                description: lt!(
                    "Output width in pixels (0 keeps input width).",
                    "输出宽度，单位为像素；0 表示保持输入宽度。"
                ),
                kind: ParamKind::Int {
                    min: 0,
                    max: 16384,
                    default: 0,
                },
            },
            ParamDef {
                name: "height",
                label: lt!("Height", "高度"),
                description: lt!(
                    "Output height in pixels (0 keeps input height).",
                    "输出高度，单位为像素；0 表示保持输入高度。"
                ),
                kind: ParamKind::Int {
                    min: 0,
                    max: 16384,
                    default: 0,
                },
            },
            ParamDef {
                name: "interpolation",
                label: lt!("Interpolation", "插值方式"),
                description: lt!("Resampling kernel.", "重采样核。"),
                kind: ParamKind::Choice(&INTERPOLATIONS, "bilinear"),
            },
            ParamDef {
                name: "fail_on_no_match",
                label: lt!("Fail if missing", "无匹配时报错"),
                description: lt!(
                    "Fail the node when no match row exists; otherwise pass through unaligned.",
                    "无匹配行时报错失败；否则直接透传未对齐图像。"
                ),
                kind: ParamKind::Bool(false),
            },
        ],
        behavior: Behavior::Transform(run_align),
    },
    Operator {
        id: "geom.undistort",
        title: lt!("Undistort", "去畸变"),
        category: Category::Geometry,
        description: lt!(
            "Removes Brown-Conrady radial and tangential lens distortion.",
            "去除径向和切向镜头畸变。"
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "fx",
                label: lt!("fx", "fx"),
                description: lt!("Focal length X in pixels.", "X 方向焦距，单位为像素。"),
                kind: ParamKind::Float {
                    min: 1.0,
                    max: 1e6,
                    default: 500.0,
                },
            },
            ParamDef {
                name: "fy",
                label: lt!("fy", "fy"),
                description: lt!("Focal length Y in pixels.", "Y 方向焦距，单位为像素。"),
                kind: ParamKind::Float {
                    min: 1.0,
                    max: 1e6,
                    default: 500.0,
                },
            },
            ParamDef {
                name: "cx",
                label: lt!("cx", "cx"),
                description: lt!(
                    "Principal point X in pixels.",
                    "主点的 X 坐标，单位为像素。"
                ),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 128.0,
                },
            },
            ParamDef {
                name: "cy",
                label: lt!("cy", "cy"),
                description: lt!(
                    "Principal point Y in pixels.",
                    "主点的 Y 坐标，单位为像素。"
                ),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 128.0,
                },
            },
            ParamDef {
                name: "k1",
                label: lt!("k1", "k1"),
                description: lt!("First radial distortion coefficient.", "第一径向畸变系数。"),
                kind: ParamKind::Float {
                    min: -10.0,
                    max: 10.0,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "k2",
                label: lt!("k2", "k2"),
                description: lt!(
                    "Second radial distortion coefficient.",
                    "第二径向畸变系数。"
                ),
                kind: ParamKind::Float {
                    min: -10.0,
                    max: 10.0,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "p1",
                label: lt!("p1", "p1"),
                description: lt!(
                    "First tangential distortion coefficient.",
                    "第一切向畸变系数。"
                ),
                kind: ParamKind::Float {
                    min: -10.0,
                    max: 10.0,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "p2",
                label: lt!("p2", "p2"),
                description: lt!(
                    "Second tangential distortion coefficient.",
                    "第二切向畸变系数。"
                ),
                kind: ParamKind::Float {
                    min: -10.0,
                    max: 10.0,
                    default: 0.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_undistort),
    },
    Operator {
        id: "geom.undistort_calibrated",
        title: lt!("Undistort from calibration", "按标定去畸变"),
        category: Category::Geometry,
        description: lt!(
            "Removes lens distortion using camera intrinsics Metrics produced by calib.calibrate_camera.",
            "使用 calib.calibrate_camera 生成的相机内参 Metrics 去除镜头畸变。"
        ),
        inputs: &IMAGE_AND_CAMERA_IN,
        outputs: &IMAGE_OUT,
        params: &[],
        behavior: Behavior::Transform(run_undistort_calibrated),
    },
    Operator {
        id: "calib.detect_checkerboard",
        title: lt!("Detect checkerboard", "检测棋盘格"),
        category: Category::Geometry,
        description: lt!(
            "Detects checkerboard saddle corners and assembles a calibration grid.",
            "检测棋盘格角点并生长成棋盘格。"
        ),
        inputs: &IMAGE_IN,
        outputs: &TABLE_AND_METRICS_OUT,
        params: &[
            ParamDef {
                name: "sigma",
                label: lt!("Sigma", "标准差"),
                description: lt!(
                    "Gaussian smoothing sigma before Hessian detection.",
                    "Hessian 检测前高斯平滑的标准差。"
                ),
                kind: ParamKind::Float {
                    min: 0.5,
                    max: 8.0,
                    default: 1.5,
                },
            },
            ParamDef {
                name: "rows",
                label: lt!("Rows", "行数"),
                description: lt!("Interior corner rows.", "内部角点行数。"),
                kind: ParamKind::Int {
                    min: 2,
                    max: 64,
                    default: 6,
                },
            },
            ParamDef {
                name: "cols",
                label: lt!("Cols", "列数"),
                description: lt!("Interior corner columns.", "内部角点列数。"),
                kind: ParamKind::Int {
                    min: 2,
                    max: 64,
                    default: 8,
                },
            },
        ],
        behavior: Behavior::Transform(run_detect_checkerboard),
    },
    Operator {
        id: "calib.calibrate_camera",
        title: lt!("Calibrate camera", "相机标定"),
        category: Category::Geometry,
        description: lt!(
            "Calibrates pinhole intrinsics and Brown-Conrady distortion from a folder of 3+ checkerboard images.",
            "从包含 3 张以上棋盘格图像的文件夹标定针孔内参和畸变。"
        ),
        inputs: &[],
        outputs: &TABLE_AND_METRICS_OUT,
        params: &[
            ParamDef {
                name: "path",
                label: lt!("Folder", "文件夹"),
                description: lt!(
                    "Folder containing 3 or more checkerboard PNG/JPEG images.",
                    "包含至少 3 张棋盘格 PNG/JPEG 图像的文件夹。"
                ),
                kind: ParamKind::Path(PathKind::Folder),
            },
            ParamDef {
                name: "rows",
                label: lt!("Rows", "行数"),
                description: lt!("Interior corner rows.", "内部角点行数。"),
                kind: ParamKind::Int {
                    min: 2,
                    max: 64,
                    default: 6,
                },
            },
            ParamDef {
                name: "cols",
                label: lt!("Cols", "列数"),
                description: lt!("Interior corner columns.", "内部角点列数。"),
                kind: ParamKind::Int {
                    min: 2,
                    max: 64,
                    default: 8,
                },
            },
            ParamDef {
                name: "square_width",
                label: lt!("Square width", "方格宽度"),
                description: lt!(
                    "Physical width of one checkerboard square (e.g. mm).",
                    "一个棋盘格方格的实际宽度，例如毫米。"
                ),
                kind: ParamKind::Float {
                    min: 0.01,
                    max: 10_000.0,
                    default: 20.0,
                },
            },
            ParamDef {
                name: "square_height",
                label: lt!("Square height", "方格高度"),
                description: lt!(
                    "Physical height of one checkerboard square (e.g. mm).",
                    "一个棋盘格方格的实际高度，例如毫米。"
                ),
                kind: ParamKind::Float {
                    min: 0.01,
                    max: 10_000.0,
                    default: 20.0,
                },
            },
            ParamDef {
                name: "sigma",
                label: lt!("Sigma", "标准差"),
                description: lt!(
                    "Gaussian smoothing sigma for corner detection.",
                    "角点检测使用的高斯平滑标准差。"
                ),
                kind: ParamKind::Float {
                    min: 0.5,
                    max: 8.0,
                    default: 1.5,
                },
            },
        ],
        behavior: Behavior::Transform(run_calibrate_camera),
    },
];

fn parse_interp(params: &Params) -> Interpolation {
    match params.text("interpolation") {
        "nearest" => Interpolation::Nearest,
        "bicubic" => Interpolation::Bicubic,
        _ => Interpolation::Bilinear,
    }
}

fn run_crop(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let input = input_image_arc(inputs, 0)?;
    let out = geometry::crop(
        input,
        params.int("x") as u32,
        params.int("y") as u32,
        params.int("width") as u32,
        params.int("height") as u32,
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::AnnotatedImage(Arc::new(
        AnnotatedImage::new(Arc::new(out), [])
            .with_inspector_image(Arc::clone(input))
            .with_edit(ImageEdit::Rectangle {
                x_param: "x",
                y_param: "y",
                width_param: "width",
                height_param: "height",
            }),
    ))])
}

fn run_resize(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = geometry::resize(
        input_image(inputs, 0)?,
        params.int("width") as u32,
        params.int("height") as u32,
        parse_interp(params),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_flip(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = geometry::flip(
        input_image(inputs, 0)?,
        params.bool("horizontal"),
        params.bool("vertical"),
    );
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_rotate(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = geometry::rotate(
        input_image(inputs, 0)?,
        params.float("angle_deg"),
        parse_interp(params),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

struct Pose2D {
    x: f64,
    y: f64,
    angle_deg: f64,
    score: Option<f64>,
}

fn extract_pose(payload: &Payload, match_index: usize) -> Result<Option<Pose2D>, String> {
    match payload {
        Payload::Table(table) => {
            let Some(row) = table.rows().get(match_index) else {
                return Ok(None);
            };
            let cols = table.columns();
            let col_val = |names: &[&str]| -> Option<f64> {
                for &name in names {
                    if let Some(idx) = cols.iter().position(|c| c == name)
                        && let Some(v) = metric_as_f64(&row[idx])
                    {
                        return Some(v);
                    }
                }
                None
            };
            let x = col_val(&["x", "cx", "center_x", "px"])
                .ok_or_else(|| "pose table missing x/cx column".to_owned())?;
            let y = col_val(&["y", "cy", "center_y", "py"])
                .ok_or_else(|| "pose table missing y/cy column".to_owned())?;
            let angle_deg = col_val(&["angle_deg", "angle"]).unwrap_or(0.0);
            let score = col_val(&["score"]);
            Ok(Some(Pose2D {
                x,
                y,
                angle_deg,
                score,
            }))
        }
        Payload::Metrics(metrics) => {
            let get = |names: &[&str]| -> Option<f64> {
                for &name in names {
                    if let Some(v) = metrics.get(name).and_then(metric_as_f64) {
                        return Some(v);
                    }
                }
                None
            };
            let x = get(&["x", "cx", "center_x", "px"])
                .ok_or_else(|| "pose metrics missing x/cx key".to_owned())?;
            let y = get(&["y", "cy", "center_y", "py"])
                .ok_or_else(|| "pose metrics missing y/cy key".to_owned())?;
            let angle_deg = get(&["angle_deg", "angle"]).unwrap_or(0.0);
            let score = get(&["score"]);
            Ok(Some(Pose2D {
                x,
                y,
                angle_deg,
                score,
            }))
        }
        other => Err(format!(
            "pose input must be a Table or Metrics payload, got {}",
            other.kind()
        )),
    }
}

fn run_align(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let image_arc = input_image_arc(inputs, 0)?;
    let pose_payload = inputs
        .get(1)
        .copied()
        .ok_or_else(|| "input 1 is missing".to_owned())?;
    let match_index = params.int("match_index") as usize;
    let out_w = match params.int("width") {
        0 => image_arc.width(),
        w => w as u32,
    };
    let out_h = match params.int("height") {
        0 => image_arc.height(),
        h => h as u32,
    };
    let (ref_x, ref_y) = if params.bool("use_image_center") {
        ((out_w as f64 - 1.0) * 0.5, (out_h as f64 - 1.0) * 0.5)
    } else {
        (params.float("ref_x"), params.float("ref_y"))
    };
    let ref_angle_deg = params.float("ref_angle_deg");

    let Some(Pose2D {
        x: src_x,
        y: src_y,
        angle_deg: src_angle_deg,
        score,
    }) = extract_pose(pose_payload, match_index)?
    else {
        if params.bool("fail_on_no_match") {
            return Err(format!("no match found at index {match_index}"));
        }
        let mut transform = Metrics::new();
        transform.insert("aligned", MetricValue::Bool(false));
        transform.insert("ref_x", MetricValue::Float(ref_x));
        transform.insert("ref_y", MetricValue::Float(ref_y));
        transform.insert("ref_angle_deg", MetricValue::Float(ref_angle_deg));
        return Ok(vec![
            Payload::Image(Arc::clone(image_arc)),
            Payload::Metrics(Arc::new(transform)),
        ]);
    };

    let aligned = geometry::align_rigid(
        image_arc,
        src_x,
        src_y,
        src_angle_deg,
        ref_x,
        ref_y,
        ref_angle_deg,
        out_w,
        out_h,
        parse_interp(params),
    )
    .map_err(|e| e.to_string())?;

    let mut transform = Metrics::new();
    transform.insert("aligned", MetricValue::Bool(true));
    transform.insert("src_x", MetricValue::Float(src_x));
    transform.insert("src_y", MetricValue::Float(src_y));
    transform.insert("src_angle_deg", MetricValue::Float(src_angle_deg));
    transform.insert("ref_x", MetricValue::Float(ref_x));
    transform.insert("ref_y", MetricValue::Float(ref_y));
    transform.insert("ref_angle_deg", MetricValue::Float(ref_angle_deg));
    transform.insert("dx", MetricValue::Float(ref_x - src_x));
    transform.insert("dy", MetricValue::Float(ref_y - src_y));
    transform.insert(
        "d_angle_deg",
        MetricValue::Float(ref_angle_deg - src_angle_deg),
    );
    if let Some(s) = score {
        transform.insert("score", MetricValue::Float(s));
    }
    Ok(vec![
        Payload::Image(Arc::new(aligned)),
        Payload::Metrics(Arc::new(transform)),
    ])
}

fn run_affine(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let image = input_image(inputs, 0)?;
    let w = params.int("width") as u32;
    let h = params.int("height") as u32;
    let out_w = if w == 0 { image.width() } else { w };
    let out_h = if h == 0 { image.height() } else { h };
    let mat = [
        params.float("a"),
        params.float("b"),
        params.float("tx"),
        params.float("c"),
        params.float("d"),
        params.float("ty"),
    ];
    let out = geometry::affine(image, mat, out_w, out_h, parse_interp(params))
        .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_undistort(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = geometry::undistort(
        input_image(inputs, 0)?,
        params.float("fx"),
        params.float("fy"),
        params.float("cx"),
        params.float("cy"),
        params.float("k1"),
        params.float("k2"),
        params.float("p1"),
        params.float("p2"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_undistort_calibrated(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let image = input_image(inputs, 0)?;
    let cam = input_metrics(inputs, 1)?;
    let out = geometry::undistort(
        image,
        required_metric_f64(cam, "fx")?,
        required_metric_f64(cam, "fy")?,
        required_metric_f64(cam, "cx")?,
        required_metric_f64(cam, "cy")?,
        required_metric_f64(cam, "k1")?,
        required_metric_f64(cam, "k2")?,
        required_metric_f64(cam, "p1")?,
        required_metric_f64(cam, "p2")?,
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_detect_checkerboard(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let rows = params.int("rows") as usize;
    let cols = params.int("cols") as usize;
    let (corners, board) = calibration::detect_checkerboard(
        input_image(inputs, 0)?,
        params.float("sigma"),
        rows,
        cols,
    )
    .map_err(|e| e.to_string())?;
    let mut table = Table::new(["row", "col", "x", "y"]);
    let board_found = board.is_some();
    if let Some(board) = board {
        for r in &board.cells {
            for pt in r {
                table.push_row(vec![
                    MetricValue::Int(pt.grid_row as i64),
                    MetricValue::Int(pt.grid_col as i64),
                    MetricValue::Float(pt.x),
                    MetricValue::Float(pt.y),
                ]);
            }
        }
    } else {
        for (i, pt) in corners.iter().enumerate() {
            table.push_row(vec![
                MetricValue::Int(-1),
                MetricValue::Int(i as i64),
                MetricValue::Float(pt[0]),
                MetricValue::Float(pt[1]),
            ]);
        }
    }
    let mut summary = Metrics::new();
    summary.insert("corner_count", MetricValue::Int(corners.len() as i64));
    summary.insert("board_found", MetricValue::Bool(board_found));
    summary.insert("rows", MetricValue::Int(rows as i64));
    summary.insert("cols", MetricValue::Int(cols as i64));
    Ok(vec![
        Payload::Table(Arc::new(table)),
        Payload::Metrics(Arc::new(summary)),
    ])
}

fn run_calibrate_camera(params: &Params, _: &[&Payload]) -> Result<Vec<Payload>, String> {
    let dir_str = params.text("path").trim();
    if dir_str.is_empty() {
        return Err("choose a folder containing 3 or more checkerboard images".into());
    }
    let dir = Path::new(dir_str);
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("failed to read calibration folder {dir_str}: {e}"))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .map(str::to_ascii_lowercase)
                    .is_some_and(|ext| matches!(ext.as_str(), "png" | "jpg" | "jpeg"))
        })
        .collect();
    files.sort();
    if files.len() < 3 {
        return Err(format!(
            "found only {} image(s) in {dir_str}; at least 3 checkerboard views are required",
            files.len()
        ));
    }

    let rows = params.int("rows") as usize;
    let cols = params.int("cols") as usize;
    let sigma = params.float("sigma");
    let mut boards = Vec::new();
    let mut used_names = Vec::new();

    for path in &files {
        let image = io::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (_, board) = calibration::detect_checkerboard(&image, sigma, rows, cols)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some(board) = board {
            boards.push(board);
            used_names.push(
                path.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            );
        }
    }

    let geom = BoardGeometry {
        square_width: params.float("square_width"),
        square_height: params.float("square_height"),
    };
    let result = calibration::calibrate_camera(&boards, geom).map_err(|e| e.to_string())?;

    let mut table = Table::new(["view", "file", "rms_error", "tx", "ty", "tz"]);
    for (i, ((name, &rms), tvec)) in used_names
        .iter()
        .zip(&result.rms_per_image)
        .zip(&result.tvecs)
        .enumerate()
    {
        table.push_row(vec![
            MetricValue::Int(i as i64),
            MetricValue::Text(name.clone()),
            MetricValue::Float(rms),
            MetricValue::Float(tvec[0]),
            MetricValue::Float(tvec[1]),
            MetricValue::Float(tvec[2]),
        ]);
    }

    let c = result.camera;
    let mut metrics = Metrics::new();
    metrics.insert("fx", MetricValue::Float(c.fx));
    metrics.insert("fy", MetricValue::Float(c.fy));
    metrics.insert("cx", MetricValue::Float(c.cx));
    metrics.insert("cy", MetricValue::Float(c.cy));
    metrics.insert("k1", MetricValue::Float(c.k1));
    metrics.insert("k2", MetricValue::Float(c.k2));
    metrics.insert("p1", MetricValue::Float(c.p1));
    metrics.insert("p2", MetricValue::Float(c.p2));
    metrics.insert("rms_error", MetricValue::Float(result.rms_error));
    metrics.insert("views_used", MetricValue::Int(boards.len() as i64));
    metrics.insert("images_scanned", MetricValue::Int(files.len() as i64));

    Ok(vec![
        Payload::Table(Arc::new(table)),
        Payload::Metrics(Arc::new(metrics)),
    ])
}
