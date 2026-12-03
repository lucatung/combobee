//! Spatial filtering, gradient, sharpening, and edge detection operators.

use std::sync::Arc;

use combobee_utils::lt;
use combobee_vision::{edges, filters};

use crate::data::{Payload, PortDef, PortType};
use crate::operator::{Behavior, Category, Operator, ParamDef, ParamKind, Params};

use super::{IMAGE_IN, IMAGE_OUT, input_image};

const GRADIENT_OUT: [PortDef; 2] = [
    PortDef::new("magnitude", "Magnitude", "幅值", PortType::Image),
    PortDef::new("angle", "Angle", "角度", PortType::Image),
];

pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "filter.mean",
        title: lt!("Mean filter", "均值滤波"),
        category: Category::Filter,
        description: lt!(
            "Replaces each sample with the mean of its square neighborhood.",
            "用方形邻域的均值替换每个采样值。"
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[ParamDef {
            name: "radius",
            label: lt!("Radius", "半径"),
            description: lt!(
                "Neighborhood half-size in pixels; the window is 2 * radius + 1 wide.",
                "邻域半径，单位为像素；窗口宽度为 2 × 半径 + 1。"
            ),
            kind: ParamKind::Int {
                min: 1,
                max: 64,
                default: 2,
            },
        }],
        behavior: Behavior::Transform(run_mean),
    },
    Operator {
        id: "filter.median",
        title: lt!("Median filter", "中值滤波"),
        category: Category::Filter,
        description: lt!(
            "Replaces each sample with the median of its square neighborhood, which removes speckle noise while keeping edges.",
            "用方形邻域的中值替换每个采样值，在去除椒盐噪声的同时保留边缘。"
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[ParamDef {
            name: "radius",
            label: lt!("Radius", "半径"),
            description: lt!(
                "Neighborhood half-size in pixels; the window is 2 * radius + 1 wide.",
                "邻域半径，单位为像素；窗口宽度为 2 × 半径 + 1。"
            ),
            kind: ParamKind::Int {
                min: 1,
                max: 16,
                default: 1,
            },
        }],
        behavior: Behavior::Transform(run_median),
    },
    Operator {
        id: "filter.gaussian",
        title: lt!("Gaussian filter", "高斯滤波"),
        category: Category::Filter,
        description: lt!("Blurs with a Gaussian kernel.", "使用高斯核进行模糊。"),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[ParamDef {
            name: "sigma",
            label: lt!("Sigma", "标准差"),
            description: lt!(
                "Standard deviation of the kernel in pixels.",
                "卷积核标准差，单位为像素。"
            ),
            kind: ParamKind::Float {
                min: 0.1,
                max: 32.0,
                default: 1.5,
            },
        }],
        behavior: Behavior::Transform(run_gaussian),
    },
    Operator {
        id: "filter.bilateral",
        title: lt!("Bilateral filter", "双边滤波"),
        category: Category::Filter,
        description: lt!("Edge-preserving smoothing filter.", "保边平滑滤波。"),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "radius",
                label: lt!("Radius", "半径"),
                description: lt!(
                    "Spatial neighborhood half-size in pixels.",
                    "空间邻域半径，单位为像素。"
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 16,
                    default: 2,
                },
            },
            ParamDef {
                name: "sigma_space",
                label: lt!("Sigma space", "空间标准差"),
                description: lt!(
                    "Spatial standard deviation in pixels.",
                    "空间标准差，单位为像素。"
                ),
                kind: ParamKind::Float {
                    min: 0.1,
                    max: 64.0,
                    default: 2.0,
                },
            },
            ParamDef {
                name: "sigma_color",
                label: lt!("Sigma color", "颜色标准差"),
                description: lt!("Intensity standard deviation.", "强度标准差。"),
                kind: ParamKind::Float {
                    min: 0.01,
                    max: 65535.0,
                    default: 25.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_bilateral),
    },
    Operator {
        id: "filter.sobel",
        title: lt!("Sobel gradient", "Sobel 梯度"),
        category: Category::Filter,
        description: lt!(
            "Computes Sobel gradient magnitude and orientation (degrees).",
            "计算 Sobel 梯度幅值与方向（度）。"
        ),
        inputs: &IMAGE_IN,
        outputs: &GRADIENT_OUT,
        params: &[],
        behavior: Behavior::Transform(run_sobel),
    },
    Operator {
        id: "filter.scharr",
        title: lt!("Scharr gradient", "Scharr 梯度"),
        category: Category::Filter,
        description: lt!(
            "Computes Scharr gradient magnitude and orientation (degrees).",
            "计算 Scharr 梯度幅值与方向（度）。"
        ),
        inputs: &IMAGE_IN,
        outputs: &GRADIENT_OUT,
        params: &[],
        behavior: Behavior::Transform(run_scharr),
    },
    Operator {
        id: "filter.laplacian",
        title: lt!("Laplacian", "拉普拉斯"),
        category: Category::Filter,
        description: lt!(
            "Discrete 3×3 Laplacian second-derivative response.",
            "离散 3×3 拉普拉斯二阶导数响应。"
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[ParamDef {
            name: "eight_connected",
            label: lt!("8-connected", "八连通"),
            description: lt!(
                "Include diagonal neighbors in the 3×3 kernel.",
                "在 3×3 核中包含对角邻域。"
            ),
            kind: ParamKind::Bool(false),
        }],
        behavior: Behavior::Transform(run_laplacian),
    },
    Operator {
        id: "edge.canny",
        title: lt!("Canny edges", "Canny 边缘"),
        category: Category::Filter,
        description: lt!(
            "Canny edge detector with NMS and hysteresis thresholding.",
            "带非极大值抑制和滞回阈值的 Canny 边缘检测。"
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "sigma",
                label: lt!("Sigma", "标准差"),
                description: lt!("Gaussian pre-smoothing sigma.", "高斯预平滑的标准差。"),
                kind: ParamKind::Float {
                    min: 0.1,
                    max: 16.0,
                    default: 1.4,
                },
            },
            ParamDef {
                name: "low_threshold",
                label: lt!("Low", "低阈值"),
                description: lt!(
                    "Lower hysteresis gradient threshold.",
                    "滞回阈值的梯度下限。"
                ),
                kind: ParamKind::Float {
                    min: 0.0,
                    max: 10000.0,
                    default: 40.0,
                },
            },
            ParamDef {
                name: "high_threshold",
                label: lt!("High", "高阈值"),
                description: lt!(
                    "Upper hysteresis gradient threshold.",
                    "滞回阈值的梯度上限。"
                ),
                kind: ParamKind::Float {
                    min: 0.0,
                    max: 10000.0,
                    default: 120.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_canny),
    },
];

fn run_mean(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let image = filters::mean(input_image(inputs, 0)?, params.int("radius") as u32)
        .map_err(|error| error.to_string())?;
    Ok(vec![Payload::Image(Arc::new(image))])
}

fn run_median(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let image = filters::median(input_image(inputs, 0)?, params.int("radius") as u32)
        .map_err(|error| error.to_string())?;
    Ok(vec![Payload::Image(Arc::new(image))])
}

fn run_gaussian(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let image = filters::gaussian(input_image(inputs, 0)?, params.float("sigma"))
        .map_err(|error| error.to_string())?;
    Ok(vec![Payload::Image(Arc::new(image))])
}

fn run_bilateral(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = edges::bilateral(
        input_image(inputs, 0)?,
        params.int("radius") as u32,
        params.float("sigma_space"),
        params.float("sigma_color"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_sobel(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let (mag, ang) = edges::sobel(input_image(inputs, 0)?).map_err(|e| e.to_string())?;
    Ok(vec![
        Payload::Image(Arc::new(mag)),
        Payload::Image(Arc::new(ang)),
    ])
}

fn run_scharr(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let (mag, ang) = edges::scharr(input_image(inputs, 0)?).map_err(|e| e.to_string())?;
    Ok(vec![
        Payload::Image(Arc::new(mag)),
        Payload::Image(Arc::new(ang)),
    ])
}

fn run_laplacian(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = edges::laplacian(input_image(inputs, 0)?, params.bool("eight_connected"))
        .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_canny(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = edges::canny(
        input_image(inputs, 0)?,
        params.float("sigma"),
        params.float("low_threshold"),
        params.float("high_threshold"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}
