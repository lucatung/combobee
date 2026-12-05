//! Binary and grayscale morphological operators.

use std::sync::Arc;

use combobee_utils::i18n::LocalizedText;

use combobee_vision::morphology::{self, StructuringElement};

use crate::data::Payload;
use crate::operator::{Behavior, Category, Operator, OptionDef, ParamDef, ParamKind, Params};

use super::{IMAGE_IN, IMAGE_OUT, input_image};

const MORPH_SHAPES: [OptionDef; 3] = [
    OptionDef::new("box", "方盒"),
    OptionDef::new("cross", "十字"),
    OptionDef::new("disk", "圆盘"),
];

const MORPH_PARAMS: [ParamDef; 2] = [
    ParamDef {
        name: "radius",
        label: LocalizedText::new("Radius", "半径"),
        description: LocalizedText::new(
            "Structuring element radius in pixels.",
            "结构元素半径，单位为像素。",
        ),
        kind: ParamKind::Int {
            min: 1,
            max: 64,
            default: 1,
        },
    },
    ParamDef {
        name: "shape",
        label: LocalizedText::new("Shape", "形状"),
        description: LocalizedText::new("Structuring element shape.", "结构元素形状。"),
        kind: ParamKind::Choice(&MORPH_SHAPES, "box"),
    },
];

pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "morph.erode",
        title: LocalizedText::new("Erode", "腐蚀"),
        category: Category::Morphology,
        description: LocalizedText::new(
            "Morphological erosion (local minimum).",
            "形态学腐蚀（局部最小值）。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &MORPH_PARAMS,
        behavior: Behavior::Transform(run_erode),
    },
    Operator {
        id: "morph.dilate",
        title: LocalizedText::new("Dilate", "膨胀"),
        category: Category::Morphology,
        description: LocalizedText::new(
            "Morphological dilation (local maximum).",
            "形态学膨胀（局部最大值）。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &MORPH_PARAMS,
        behavior: Behavior::Transform(run_dilate),
    },
    Operator {
        id: "morph.open",
        title: LocalizedText::new("Morph open", "开运算"),
        category: Category::Morphology,
        description: LocalizedText::new(
            "Morphological opening (erode then dilate) to remove bright noise.",
            "形态学开运算（先腐蚀后膨胀），去除高亮噪声。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &MORPH_PARAMS,
        behavior: Behavior::Transform(run_open),
    },
    Operator {
        id: "morph.close",
        title: LocalizedText::new("Morph close", "闭运算"),
        category: Category::Morphology,
        description: LocalizedText::new(
            "Morphological closing (dilate then erode) to fill dark holes.",
            "形态学闭运算（先膨胀后腐蚀），填充暗色孔洞。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &MORPH_PARAMS,
        behavior: Behavior::Transform(run_close),
    },
    Operator {
        id: "morph.gradient",
        title: LocalizedText::new("Morph gradient", "形态学梯度"),
        category: Category::Morphology,
        description: LocalizedText::new(
            "Morphological gradient (dilate minus erode).",
            "形态学梯度（膨胀减腐蚀）。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &MORPH_PARAMS,
        behavior: Behavior::Transform(run_morph_gradient),
    },
    Operator {
        id: "morph.top_hat",
        title: LocalizedText::new("Top hat", "顶帽"),
        category: Category::Morphology,
        description: LocalizedText::new(
            "White top-hat (source minus open) isolating small bright features.",
            "白顶帽（原图减开运算），分离小而亮的特征。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &MORPH_PARAMS,
        behavior: Behavior::Transform(run_top_hat),
    },
    Operator {
        id: "morph.black_hat",
        title: LocalizedText::new("Black hat", "黑帽"),
        category: Category::Morphology,
        description: LocalizedText::new(
            "Black hat (close minus source) isolating small dark features.",
            "黑帽（闭运算减原图），分离小而暗的特征。",
        ),
        inputs: &IMAGE_IN,
        outputs: &IMAGE_OUT,
        params: &MORPH_PARAMS,
        behavior: Behavior::Transform(run_black_hat),
    },
];

fn parse_morph_shape(params: &Params) -> StructuringElement {
    match params.text("shape") {
        "cross" => StructuringElement::Cross,
        "disk" => StructuringElement::Disk,
        _ => StructuringElement::Box,
    }
}

fn run_erode(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = morphology::erode(
        input_image(inputs, 0)?,
        params.int("radius") as u32,
        parse_morph_shape(params),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_dilate(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = morphology::dilate(
        input_image(inputs, 0)?,
        params.int("radius") as u32,
        parse_morph_shape(params),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_open(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = morphology::open(
        input_image(inputs, 0)?,
        params.int("radius") as u32,
        parse_morph_shape(params),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_close(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = morphology::close(
        input_image(inputs, 0)?,
        params.int("radius") as u32,
        parse_morph_shape(params),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_morph_gradient(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = morphology::gradient(
        input_image(inputs, 0)?,
        params.int("radius") as u32,
        parse_morph_shape(params),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_top_hat(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = morphology::top_hat(
        input_image(inputs, 0)?,
        params.int("radius") as u32,
        parse_morph_shape(params),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}

fn run_black_hat(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let out = morphology::black_hat(
        input_image(inputs, 0)?,
        params.int("radius") as u32,
        parse_morph_shape(params),
    )
    .map_err(|e| e.to_string())?;
    Ok(vec![Payload::Image(Arc::new(out))])
}
