//! Color-space conversion, channel splitting/merging, and intensity adjustment operators.

use std::sync::Arc;

use combob_utils::i18n::LocalizedText;

use combob_vision::arith::{NormType, normalize};
use combob_vision::color::{self, GrayscaleStandard};

use crate::data::{Payload, PortDef, PortType};
use crate::operator::{Behavior, Category, Operator, OptionDef, ParamDef, ParamKind, Params};

use super::{IMAGE_IN, IMAGE_OUT, SAMPLE_TYPES, input_image, parse_sample_type};

const GRAYSCALE_STANDARDS: [OptionDef; 3] = [
    OptionDef::new("bt709", "BT.709"),
    OptionDef::new("bt601", "BT.601"),
    OptionDef::new("average", "算术平均"),
];
const COLOR_SPACE_CONVERSIONS: [OptionDef; 2] = [
    OptionDef::new("rgb_to_hsv", "RGB → HSV"),
    OptionDef::new("hsv_to_rgb", "HSV → RGB"),
];
const RGB_PORTS: [PortDef; 3] = [
    PortDef::new("r", "R", "R", PortType::Image),
    PortDef::new("g", "G", "G", PortType::Image),
    PortDef::new("b", "B", "B", PortType::Image),
];
const RGBA_PORTS: [PortDef; 4] = [
    PortDef::new("r", "R", "R", PortType::Image),
    PortDef::new("g", "G", "G", PortType::Image),
    PortDef::new("b", "B", "B", PortType::Image),
    PortDef::new("a", "A", "A", PortType::Image),
];

pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "color.grayscale",
        title: LocalizedText::new("Grayscale", "灰度化"),
        category: Category::Color,
        description: LocalizedText::new(
            "Converts an RGB image to single-channel grayscale.",
            "将 RGB 图像转换为单通道灰度图像。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[ParamDef {
            name: "standard",
            label: LocalizedText::new("Method", "方法"),
            description: LocalizedText::new(
                "BT.709/BT.601 luminance weights or the arithmetic RGB mean.",
                "使用 BT.709/BT.601 亮度权重或 RGB 算术平均值。",
            ),
            kind: ParamKind::Choice(&GRAYSCALE_STANDARDS, "bt709"),
        }],
        behavior: Behavior::Transform(run_grayscale),
    },
    Operator {
        id: "color.convert_space",
        title: LocalizedText::new("Convert color space", "颜色空间转换"),
        category: Category::Color,
        description: LocalizedText::new(
            "Converts between RGB and HSV, producing a 3-channel f32 image.",
            "在 RGB 与 HSV 之间转换，输出三通道 f32 图像。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[ParamDef {
            name: "conversion",
            label: LocalizedText::new("Conversion", "转换"),
            description: LocalizedText::new(
                "Source and destination color spaces.",
                "源颜色空间和目标颜色空间。",
            ),
            kind: ParamKind::Choice(&COLOR_SPACE_CONVERSIONS, "rgb_to_hsv"),
        }],
        behavior: Behavior::Transform(run_convert_color_space),
    },
    Operator {
        id: "color.split_rgb",
        title: LocalizedText::new("Split RGB", "分离 RGB"),
        category: Category::Color,
        description: LocalizedText::new(
            "Splits a 3- or 4-channel image into separate R, G, and B images.",
            "将三或四通道图像拆分为独立的 R、G、B 图像。",
        ),
        inputs: &IMAGE_IN,
        outputs: &RGB_PORTS,
        params: &[],
        behavior: Behavior::Transform(run_split_rgb),
    },
    Operator {
        id: "color.merge_rgb",
        title: LocalizedText::new("Merge RGB", "合并 RGB"),
        category: Category::Color,
        description: LocalizedText::new(
            "Merges three single-channel images into one 3-channel RGB image.",
            "将三张单通道图像合并为一张三通道 RGB 图像。",
        ),
        inputs: &RGB_PORTS,
        outputs: &IMAGE_OUT,
        params: &[],
        behavior: Behavior::Transform(run_merge_rgb),
    },
    Operator {
        id: "color.split_rgba",
        title: LocalizedText::new("Split RGBA", "分离 RGBA"),
        category: Category::Color,
        description: LocalizedText::new(
            "Splits a 4-channel image into separate R, G, B, and A images.",
            "将四通道图像拆分为独立的 R、G、B、A 图像。",
        ),
        inputs: &IMAGE_IN,
        outputs: &RGBA_PORTS,
        params: &[],
        behavior: Behavior::Transform(run_split_rgba),
    },
    Operator {
        id: "color.merge_rgba",
        title: LocalizedText::new("Merge RGBA", "合并 RGBA"),
        category: Category::Color,
        description: LocalizedText::new(
            "Merges four single-channel images into one 4-channel RGBA image.",
            "将四张单通道图像合并为一张四通道 RGBA 图像。",
        ),
        inputs: &RGBA_PORTS,
        outputs: &IMAGE_OUT,
        params: &[],
        behavior: Behavior::Transform(run_merge_rgba),
    },
    Operator {
        id: "color.extract_channel",
        title: LocalizedText::new("Extract channel", "提取通道"),
        category: Category::Color,
        description: LocalizedText::new(
            "Extracts one channel by 0-based index from any multi-channel image.",
            "按从零开始的索引从任意多通道图像中提取一个通道。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[ParamDef {
            name: "channel",
            label: LocalizedText::new("Channel", "通道"),
            description: LocalizedText::new("0-based channel index.", "从零开始的通道索引。"),
            kind: ParamKind::Int {
                min: 0,
                max: 3,
                default: 0,
            },
        }],
        behavior: Behavior::Transform(run_extract_channel),
    },
    Operator {
        id: "image.convert_type",
        title: LocalizedText::new("Convert sample type", "转换采样类型"),
        category: Category::Color,
        description: LocalizedText::new(
            "Converts every sample to the selected numeric type.",
            "将所有采样值转换为所选的数值类型。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[ParamDef {
            name: "sample_type",
            label: LocalizedText::new("Sample type", "采样类型"),
            description: LocalizedText::new("Destination sample type.", "目标采样类型。"),
            kind: ParamKind::Choice(&SAMPLE_TYPES, "f32"),
        }],
        behavior: Behavior::Transform(run_convert_type),
    },
    Operator {
        id: "image.normalize",
        title: LocalizedText::new("Normalize", "归一化"),
        category: Category::Color,
        description: LocalizedText::new(
            "Linearly rescales the image's [min, max] range to [out_min, out_max].",
            "将图像的 [min, max] 范围线性缩放到 [out_min, out_max]。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "out_min",
                label: LocalizedText::new("Min", "最小"),
                description: LocalizedText::new(
                    "Lower bound of the output range.",
                    "输出范围下限。",
                ),
                kind: ParamKind::Float {
                    min: -1e9,
                    max: 1e9,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "out_max",
                label: LocalizedText::new("Max", "最大"),
                description: LocalizedText::new(
                    "Upper bound of the output range.",
                    "输出范围上限。",
                ),
                kind: ParamKind::Float {
                    min: -1e9,
                    max: 1e9,
                    default: 255.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_normalize),
    },
    Operator {
        id: "image.gamma",
        title: LocalizedText::new("Gamma", "伽马校正"),
        category: Category::Color,
        description: LocalizedText::new(
            "Applies per-channel gamma correction.",
            "对每个通道应用伽马校正。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[ParamDef {
            name: "gamma",
            label: LocalizedText::new("Gamma", "伽马"),
            description: LocalizedText::new(
                "Exponent (< 1 brightens midtones, > 1 darkens).",
                "指数；小于 1 会提亮中间调，大于 1 会压暗中间调。",
            ),
            kind: ParamKind::Float {
                min: 0.05,
                max: 10.0,
                default: 1.0,
            },
        }],
        behavior: Behavior::Transform(run_gamma),
    },
    Operator {
        id: "image.hist_equalize",
        title: LocalizedText::new("Histogram equalize", "直方图均衡"),
        category: Category::Color,
        description: LocalizedText::new(
            "Equalizes each channel's intensity histogram.",
            "均衡每个通道的强度直方图。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[],
        behavior: Behavior::Transform(run_hist_equalize),
    },
    Operator {
        id: "image.clahe",
        title: LocalizedText::new("CLAHE", "CLAHE"),
        category: Category::Color,
        description: LocalizedText::new(
            "Contrast Limited Adaptive Histogram Equalization.",
            "限制对比度自适应直方图均衡。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "grid_x",
                label: LocalizedText::new("Tiles X", "X 分块数"),
                description: LocalizedText::new("Horizontal tile count.", "水平分块数。"),
                kind: ParamKind::Int {
                    min: 1,
                    max: 64,
                    default: 8,
                },
            },
            ParamDef {
                name: "grid_y",
                label: LocalizedText::new("Tiles Y", "Y 分块数"),
                description: LocalizedText::new("Vertical tile count.", "垂直分块数。"),
                kind: ParamKind::Int {
                    min: 1,
                    max: 64,
                    default: 8,
                },
            },
            ParamDef {
                name: "clip_limit",
                label: LocalizedText::new("Clip limit", "裁剪上限"),
                description: LocalizedText::new(
                    "Relative histogram bin clip limit.",
                    "直方图区间的相对裁剪上限。",
                ),
                kind: ParamKind::Float {
                    min: 0.1,
                    max: 40.0,
                    default: 2.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_clahe),
    },
];

fn run_grayscale(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let std = match params.text("standard") {
        "bt601" => GrayscaleStandard::Bt601,
        "average" => GrayscaleStandard::Average,
        _ => GrayscaleStandard::Bt709,
    };
    let out = color::grayscale(input_image(inputs, 0)?, std).map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_convert_color_space(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let input = input_image(inputs, 0)?;
    let out = match params.text("conversion") {
        "hsv_to_rgb" => color::hsv_to_rgb(input),
        _ => color::rgb_to_hsv(input),
    }
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_split_rgb(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let input = input_image(inputs, 0)?;
    if input.channels() < 3 {
        return Err(format!(
            "split_rgb requires at least 3 channels, got {}",
            input.channels()
        ));
    }
    let parts = color::split_channels(input);
    Ok(parts
        .into_iter()
        .take(3)
        .map(|ch| Payload::Image(Arc::new(ch)))
        .collect())
}

fn run_merge_rgb(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let r = input_image(inputs, 0)?;
    let g = input_image(inputs, 1)?;
    let b = input_image(inputs, 2)?;
    let out = color::merge_channels(&[r, g, b]).map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_split_rgba(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let input = input_image(inputs, 0)?;
    if input.channels() < 4 {
        return Err(format!(
            "split_rgba requires at least 4 channels, got {}",
            input.channels()
        ));
    }
    let parts = color::split_channels(input);
    Ok(parts
        .into_iter()
        .take(4)
        .map(|ch| Payload::Image(Arc::new(ch)))
        .collect())
}

fn run_merge_rgba(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let r = input_image(inputs, 0)?;
    let g = input_image(inputs, 1)?;
    let b = input_image(inputs, 2)?;
    let a = input_image(inputs, 3)?;
    let out = color::merge_channels(&[r, g, b, a]).map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_extract_channel(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let input = input_image(inputs, 0)?;
    let ch = params.int("channel") as usize;
    let mut parts = color::split_channels(input);
    if ch >= parts.len() {
        return Err(format!(
            "channel {ch} out of range for {}-channel image",
            parts.len()
        ));
    }
    Ok(vec![Payload::Image(Arc::new(parts.swap_remove(ch)))])
}

fn run_convert_type(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let st = parse_sample_type(params.text("sample_type"));
    Ok(vec![Payload::Image(Arc::new(
        input_image(inputs, 0)?.convert(st),
    ))])
}

fn run_normalize(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let image = input_image(inputs, 0)?;
    let out = normalize(
        image,
        params.float("out_min"),
        params.float("out_max"),
        NormType::MinMax,
        image.sample_type(),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_gamma(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out =
        color::gamma(input_image(inputs, 0)?, params.float("gamma")).map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_hist_equalize(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    Ok(vec![Payload::Image(Arc::new(color::hist_equalize(
        input_image(inputs, 0)?,
    )))])
}

fn run_clahe(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = color::clahe(
        input_image(inputs, 0)?,
        params.int("grid_x") as u32,
        params.int("grid_y") as u32,
        params.float("clip_limit"),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}
