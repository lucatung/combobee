//! Image and point cloud source and file-export operators.

use std::sync::Arc;

use combobee_utils::i18n::LocalizedText;

use combobee_vision::io;
use combobee_vision::point_cloud::{self, SyntheticShape};
use combobee_vision::point_cloud_io;
use combobee_vision::source::file::FileSource;
use combobee_vision::source::{ImageSource, RandomSource, SourceError};

use crate::data::Payload;
use crate::operator::{
    Behavior, Category, Operator, OptionDef, ParamDef, ParamKind, Params, PathKind,
};

use super::{
    CLOUD_IN, CLOUD_OUT, IMAGE_IN, IMAGE_OUT, SAMPLE_TYPES, input_cloud, input_image,
    parse_sample_type,
};

const SYNTHETIC_SHAPES: [OptionDef; 4] = [
    OptionDef::new("plane", "平面"),
    OptionDef::new("box", "方盒"),
    OptionDef::new("sphere", "球体"),
    OptionDef::new("cylinder", "圆柱"),
];

pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "source.random",
        title: LocalizedText::new("Random image", "随机图像"),
        category: Category::InputOutput,
        description: LocalizedText::new(
            "Endless noise images for testing. Every run produces the next frame.",
            "生成连续的噪声测试图像，每次运行输出下一帧。",
        ),
        inputs: &[],
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "width",
                label: LocalizedText::new("Width", "宽度"),
                description: LocalizedText::new("Frame width in pixels.", "帧宽度，单位为像素。"),
                kind: ParamKind::Int {
                    min: 1,
                    max: 4096,
                    default: 256,
                },
            },
            ParamDef {
                name: "height",
                label: LocalizedText::new("Height", "高度"),
                description: LocalizedText::new("Frame height in pixels.", "帧高度，单位为像素。"),
                kind: ParamKind::Int {
                    min: 1,
                    max: 4096,
                    default: 256,
                },
            },
            ParamDef {
                name: "channels",
                label: LocalizedText::new("Channels", "通道数"),
                description: LocalizedText::new(
                    "Samples per pixel: 1 gray, 3 color, 4 color with alpha.",
                    "每像素采样数：1 为灰度，3 为彩色，4 为带 Alpha 的彩色。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 4,
                    default: 3,
                },
            },
            ParamDef {
                name: "sample_type",
                label: LocalizedText::new("Sample type", "采样类型"),
                description: LocalizedText::new(
                    "Numeric type of every sample.",
                    "每个采样值的数值类型。",
                ),
                kind: ParamKind::Choice(&SAMPLE_TYPES, "u8"),
            },
            ParamDef {
                name: "seed",
                label: LocalizedText::new("Seed", "随机种子"),
                description: LocalizedText::new(
                    "Starts the noise sequence; the same seed repeats the same frames.",
                    "初始化噪声序列；相同种子会重复相同帧。",
                ),
                kind: ParamKind::Int {
                    min: 0,
                    max: u32::MAX as i64,
                    default: 1,
                },
            },
        ],
        behavior: Behavior::Source(open_random),
    },
    Operator {
        id: "source.file",
        title: LocalizedText::new("Image file", "图像文件"),
        category: Category::InputOutput,
        description: LocalizedText::new(
            "A PNG or JPEG file, or every image in a folder, one per run.",
            "读取 PNG 或 JPEG 文件，或文件夹中的每张图像，每次运行一张。",
        ),
        inputs: &[],
        outputs: &IMAGE_OUT,
        params: &[
            ParamDef {
                name: "path",
                label: LocalizedText::new("Path", "路径"),
                description: LocalizedText::new(
                    "An image file, or a folder with PNG and JPEG files.",
                    "图像文件，或包含 PNG 和 JPEG 文件的文件夹。",
                ),
                kind: ParamKind::Path(PathKind::FileOrFolder),
            },
            ParamDef {
                name: "loop",
                label: LocalizedText::new("Loop", "循环"),
                description: LocalizedText::new(
                    "Start over after the last file instead of stopping.",
                    "处理完最后一个文件后从头开始，而不是停止。",
                ),
                kind: ParamKind::Bool(true),
            },
        ],
        behavior: Behavior::Source(open_file),
    },
    Operator {
        id: "export.image",
        title: LocalizedText::new("Export image", "导出图像"),
        category: Category::InputOutput,
        description: LocalizedText::new(
            "Writes an image to a PNG or JPEG file on disk.",
            "将图像写入 PNG 或 JPEG 文件。",
        ),
        inputs: &IMAGE_IN,
        outputs: &[],
        params: &[ParamDef {
            name: "path",
            label: LocalizedText::new("Path", "路径"),
            description: LocalizedText::new(
                "Output path ending in .png, .jpg, or .jpeg.",
                "以 .png、.jpg 或 .jpeg 结尾的输出路径。",
            ),
            kind: ParamKind::Path(PathKind::SaveFile),
        }],
        behavior: Behavior::Transform(run_export_image),
    },
    Operator {
        id: "source.cloud_synthetic",
        title: LocalizedText::new("Synthetic point cloud", "合成点云"),
        category: Category::InputOutput,
        description: LocalizedText::new(
            "Generates positions for a synthetic plane, box, sphere, or cylinder point cloud with optional Gaussian noise.",
            "生成平面、立方体、球体或圆柱合成点云的位置数据，可叠加高斯噪声。",
        ),
        inputs: &[],
        outputs: &CLOUD_OUT,
        params: &[
            ParamDef {
                name: "shape",
                label: LocalizedText::new("Shape", "形状"),
                description: LocalizedText::new(
                    "Primitive geometry to sample.",
                    "要采样的基本几何体。",
                ),
                kind: ParamKind::Choice(&SYNTHETIC_SHAPES, "plane"),
            },
            ParamDef {
                name: "count",
                label: LocalizedText::new("Points", "点数"),
                description: LocalizedText::new(
                    "Number of generated 3D points.",
                    "生成的三维点数。",
                ),
                kind: ParamKind::Int {
                    min: 10,
                    max: 500_000,
                    default: 2000,
                },
            },
            ParamDef {
                name: "size",
                label: LocalizedText::new("Size", "尺寸"),
                description: LocalizedText::new(
                    "Characteristic extent of the shape.",
                    "形状的特征尺寸。",
                ),
                kind: ParamKind::Float {
                    min: 0.1,
                    max: 10_000.0,
                    default: 10.0,
                },
            },
            ParamDef {
                name: "noise_std",
                label: LocalizedText::new("Noise std", "噪声标准差"),
                description: LocalizedText::new(
                    "Standard deviation of isotropic Gaussian noise.",
                    "各向同性高斯噪声的标准差。",
                ),
                kind: ParamKind::Float {
                    min: 0.0,
                    max: 100.0,
                    default: 0.05,
                },
            },
            ParamDef {
                name: "seed",
                label: LocalizedText::new("Seed", "随机种子"),
                description: LocalizedText::new("Random seed.", "随机种子。"),
                kind: ParamKind::Int {
                    min: 0,
                    max: u32::MAX as i64,
                    default: 1,
                },
            },
        ],
        behavior: Behavior::Transform(run_cloud_synthetic),
    },
    Operator {
        id: "source.cloud_file",
        title: LocalizedText::new("Point cloud file", "点云文件"),
        category: Category::InputOutput,
        description: LocalizedText::new(
            "Loads a 3D point cloud from a PLY, PCD, XYZ, or CSV file.",
            "从 PLY、PCD、XYZ 或 CSV 文件加载三维点云。",
        ),
        inputs: &[],
        outputs: &CLOUD_OUT,
        params: &[ParamDef {
            name: "path",
            label: LocalizedText::new("Path", "路径"),
            description: LocalizedText::new(
                "Path to a .ply, .pcd, .xyz, or .csv point cloud file.",
                ".ply、.pcd、.xyz 或 .csv 点云文件的路径。",
            ),
            kind: ParamKind::Path(PathKind::File),
        }],
        behavior: Behavior::Transform(run_cloud_file_load),
    },
    Operator {
        id: "export.cloud_file",
        title: LocalizedText::new("Export point cloud", "导出点云"),
        category: Category::InputOutput,
        description: LocalizedText::new(
            "Writes a 3D point cloud to a PLY (binary), PCD (ASCII), XYZ, or CSV file.",
            "将三维点云写入 PLY（二进制）、PCD（ASCII）、XYZ 或 CSV 文件。",
        ),
        inputs: &CLOUD_IN,
        outputs: &[],
        params: &[ParamDef {
            name: "path",
            label: LocalizedText::new("Path", "路径"),
            description: LocalizedText::new(
                "Output path ending in .ply, .pcd, .xyz, or .csv.",
                "以 .ply、.pcd、.xyz 或 .csv 结尾的输出路径。",
            ),
            kind: ParamKind::Path(PathKind::SaveFile),
        }],
        behavior: Behavior::Transform(run_cloud_file_save),
    },
];

fn open_random(params: &Params) -> Result<Box<dyn ImageSource>, SourceError> {
    let sample_type = parse_sample_type(params.text("sample_type"));
    Ok(Box::new(RandomSource::new(
        params.int("width") as u32,
        params.int("height") as u32,
        params.int("channels") as u32,
        sample_type,
        params.int("seed") as u64,
    )?))
}

fn open_file(params: &Params) -> Result<Box<dyn ImageSource>, SourceError> {
    let path = params.text("path").trim();
    if path.is_empty() {
        return Err(SourceError::Invalid(
            "choose an image file or folder".into(),
        ));
    }
    Ok(Box::new(
        FileSource::open(path)?.looping(params.bool("loop")),
    ))
}

fn run_export_image(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let path = params.text("path").trim();
    if path.is_empty() {
        return Err("choose an output path ending in .png, .jpg, or .jpeg".into());
    }
    io::save(input_image(inputs, 0)?, path).map_err(|e| e.to_string())?;
    Ok(Vec::new())
}

fn run_cloud_synthetic(params: &Params, _: &[&Payload]) -> Result<Vec<Payload>, String> {
    let shape = match params.text("shape") {
        "plane" => SyntheticShape::Plane,
        "box" => SyntheticShape::Box,
        "cylinder" => SyntheticShape::Cylinder,
        _ => SyntheticShape::Sphere,
    };
    let pc = point_cloud::synthetic(
        shape,
        params.int("count") as usize,
        params.float("size") as f32,
        params.float("noise_std") as f32,
        params.int("seed") as u64,
    );
    Ok(vec![Payload::PointCloud(Arc::new(pc))])
}

fn run_cloud_file_load(params: &Params, _: &[&Payload]) -> Result<Vec<Payload>, String> {
    let path = params.text("path").trim();
    if path.is_empty() {
        return Err("choose a .ply, .pcd, .xyz, or .csv point cloud file".into());
    }
    let pc = point_cloud_io::load_cloud(path).map_err(|e| e.to_string())?;
    Ok(vec![Payload::PointCloud(Arc::new(pc))])
}

fn run_cloud_file_save(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let path = params.text("path").trim();
    if path.is_empty() {
        return Err("choose an output path ending in .ply, .pcd, .xyz, or .csv".into());
    }
    point_cloud_io::save_cloud(input_cloud(inputs, 0)?, path).map_err(|e| e.to_string())?;
    Ok(Vec::new())
}
