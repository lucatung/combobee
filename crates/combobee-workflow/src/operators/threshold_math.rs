//! Thresholding, masking, image arithmetic, and blending operators.

use std::sync::Arc;

use combobee_utils::i18n::LocalizedText;

use combobee_vision::arith::{self, BinaryOp};
use combobee_vision::threshold;

use crate::data::{MetricValue, Metrics, Payload, PortDef, PortType};
use crate::operator::{Behavior, Category, Operator, OptionDef, ParamDef, ParamKind, Params};

use super::{IMAGE_IN, IMAGE_OUT, TWO_IMAGES_IN, input_image};

const BINARY_OPS: [OptionDef; 7] = [
    OptionDef::new("add", "加法"),
    OptionDef::new("sub", "减法"),
    OptionDef::new("abs_diff", "绝对差"),
    OptionDef::new("mul", "乘法"),
    OptionDef::new("and", "与"),
    OptionDef::new("or", "或"),
    OptionDef::new("xor", "异或"),
];
const MASK_OUT: [PortDef; 1] = [PortDef::new("mask", "Mask", "掩膜", PortType::Image)];
const IMAGE_AND_MASK_IN: [PortDef; 2] = [
    PortDef::new("image", "Image", "图像", PortType::Image),
    PortDef::new("mask", "Mask", "掩膜", PortType::Image),
];
const MASK_AND_METRICS_OUT: [PortDef; 2] = [
    PortDef::new("mask", "Mask", "掩膜", PortType::Image),
    PortDef::new("metrics", "Metrics", "指标", PortType::Metrics),
];

pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "threshold.fixed",
        title: LocalizedText::new("Fixed threshold", "固定阈值"),
        category: Category::Threshold,
        description: LocalizedText::new(
            "Produces a binary u8 mask by comparing pixels against a fixed threshold.",
            "将像素与固定阈值比较，生成二值 u8 掩膜。",
        ),
        inputs: &IMAGE_IN,
        outputs: &MASK_OUT,
        params: &[
            ParamDef {
                name: "threshold",
                label: LocalizedText::new("Threshold", "阈值"),
                description: LocalizedText::new("Cutoff value.", "阈值。"),
                kind: ParamKind::Float {
                    min: -1e9,
                    max: 1e9,
                    default: 128.0,
                },
            },
            ParamDef {
                name: "invert",
                label: LocalizedText::new("Invert", "反转"),
                description: LocalizedText::new(
                    "Swap foreground and background.",
                    "交换前景和背景。",
                ),
                kind: ParamKind::Bool(false),
            },
        ],
        behavior: Behavior::Transform(run_threshold_fixed),
    },
    Operator {
        id: "threshold.otsu",
        title: LocalizedText::new("Otsu threshold", "Otsu 阈值"),
        category: Category::Threshold,
        description: LocalizedText::new(
            "Automatic global threshold maximizing between-class variance.",
            "自动全局阈值，最大化类间方差。",
        ),
        inputs: &IMAGE_IN,
        outputs: &MASK_AND_METRICS_OUT,
        params: &[ParamDef {
            name: "invert",
            label: LocalizedText::new("Invert", "反转"),
            description: LocalizedText::new("Swap foreground and background.", "交换前景和背景。"),
            kind: ParamKind::Bool(false),
        }],
        behavior: Behavior::Transform(run_threshold_otsu),
    },
    Operator {
        id: "threshold.adaptive",
        title: LocalizedText::new("Adaptive threshold", "自适应阈值"),
        category: Category::Threshold,
        description: LocalizedText::new(
            "Local-mean adaptive thresholding using an integral image.",
            "基于积分图像的局部均值自适应阈值。",
        ),
        inputs: &IMAGE_IN,
        outputs: &MASK_OUT,
        params: &[
            ParamDef {
                name: "radius",
                label: LocalizedText::new("Radius", "半径"),
                description: LocalizedText::new(
                    "Local neighborhood half-size in pixels.",
                    "局部邻域半径，单位为像素。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 128,
                    default: 7,
                },
            },
            ParamDef {
                name: "offset",
                label: LocalizedText::new("Offset", "偏移量"),
                description: LocalizedText::new(
                    "Constant subtracted from the local mean.",
                    "从局部均值中减去的固定值。",
                ),
                kind: ParamKind::Float {
                    min: -1e6,
                    max: 1e6,
                    default: 5.0,
                },
            },
            ParamDef {
                name: "invert",
                label: LocalizedText::new("Invert", "反转"),
                description: LocalizedText::new(
                    "Swap foreground and background.",
                    "交换前景和背景。",
                ),
                kind: ParamKind::Bool(false),
            },
        ],
        behavior: Behavior::Transform(run_threshold_adaptive),
    },
    Operator {
        id: "image.invert",
        title: LocalizedText::new("Invert", "反相"),
        category: Category::Threshold,
        description: LocalizedText::new(
            "Inverts image intensities relative to the sample type maximum.",
            "相对采样类型最大值反转图像强度。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[],
        behavior: Behavior::Transform(run_invert),
    },
    Operator {
        id: "image.apply_mask",
        title: LocalizedText::new("Apply mask", "应用掩膜"),
        category: Category::Threshold,
        description: LocalizedText::new(
            "Keeps pixels where the mask is non-zero and zeros all others.",
            "保留掩膜非零处的像素，其余置零。",
        ),
        inputs: &IMAGE_AND_MASK_IN,
        outputs: &IMAGE_OUT,
        params: &[],
        behavior: Behavior::Transform(run_apply_mask),
    },
    Operator {
        id: "math.binary",
        title: LocalizedText::new("Image math", "图像运算"),
        category: Category::Threshold,
        description: LocalizedText::new(
            "Per-pixel arithmetic or bitwise operation between two images.",
            "对两幅图像逐像素执行算术或位运算。",
        ),
        inputs: &TWO_IMAGES_IN,
        outputs: &IMAGE_OUT,
        params: &[ParamDef {
            name: "op",
            label: LocalizedText::new("Operation", "运算"),
            description: LocalizedText::new("Arithmetic or bitwise operator.", "算术或位运算符。"),
            kind: ParamKind::Choice(&BINARY_OPS, "abs_diff"),
        }],
        behavior: Behavior::Transform(run_binary_math),
    },
    Operator {
        id: "math.blend",
        title: LocalizedText::new("Blend", "混合"),
        category: Category::Threshold,
        description: LocalizedText::new(
            "Linearly blends two images: alpha * a + (1 - alpha) * b.",
            "线性混合两幅图像：alpha * a + (1 - alpha) * b。",
        ),
        inputs: &TWO_IMAGES_IN,
        outputs: &IMAGE_OUT,
        params: &[ParamDef {
            name: "alpha",
            label: LocalizedText::new("Alpha", "Alpha"),
            description: LocalizedText::new(
                "Weight of image A in [0, 1].",
                "图像 A 的权重，范围为 [0, 1]。",
            ),
            kind: ParamKind::Float {
                min: 0.0,
                max: 1.0,
                default: 0.5,
            },
        }],
        behavior: Behavior::Transform(run_blend),
    },
];

fn run_threshold_fixed(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = threshold::fixed(
        input_image(inputs, 0)?,
        params.float("threshold"),
        params.bool("invert"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_threshold_otsu(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let (mask, t) = threshold::otsu(input_image(inputs, 0)?, params.bool("invert"))
        .map_err(|e| e.to_string())?;
    let mut metrics = Metrics::new();
    metrics.insert("threshold", MetricValue::Float(t));
    Ok(vec![
        Payload::Image(Arc::new(mask)),
        Payload::Metrics(Arc::new(metrics)),
    ])
}

fn run_threshold_adaptive(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = threshold::adaptive(
        input_image(inputs, 0)?,
        params.int("radius") as u32,
        params.float("offset"),
        params.bool("invert"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_invert(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    Ok(vec![Payload::Image(Arc::new(threshold::invert(
        input_image(inputs, 0)?,
    )))])
}

fn run_apply_mask(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = threshold::apply_mask(input_image(inputs, 0)?, input_image(inputs, 1)?)
        .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_binary_math(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let op = match params.text("op") {
        "add" => BinaryOp::Add,
        "sub" => BinaryOp::Sub,
        "mul" => BinaryOp::Mul,
        "and" => BinaryOp::BitAnd,
        "or" => BinaryOp::BitOr,
        "xor" => BinaryOp::BitXor,
        _ => BinaryOp::AbsDiff,
    };
    let out = arith::binary(input_image(inputs, 0)?, input_image(inputs, 1)?, op)
        .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_blend(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = arith::blend(
        input_image(inputs, 0)?,
        input_image(inputs, 1)?,
        params.float("alpha"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}
