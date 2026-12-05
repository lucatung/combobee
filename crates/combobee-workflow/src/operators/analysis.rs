//! Blob analysis, contour tracing, and shape template matching operators.

use std::sync::Arc;

use combobee_utils::i18n::LocalizedText;

use combobee_vision::blobs::{self, Connectivity};
use combobee_vision::image::Image;
use combobee_vision::template_match::{MatchParams, ShapeMatch, ShapeTemplate};

use crate::data::{
    AnnotatedImage, ImageAnnotation, ImageAnnotationShape, MetricValue, Metrics, Payload, PortDef,
    PortType, Table,
};
use crate::operator::{
    Behavior, Category, Operator, OptionDef, ParamDef, ParamKind, Params, StatefulOp,
};

use super::input_image_arc;

const CONNECTIVITIES: [OptionDef; 2] = [OptionDef::same("8"), OptionDef::same("4")];
const MASK_IN: [PortDef; 1] = [PortDef::new("mask", "Mask", "掩膜", PortType::Image)];
const IMAGE_AND_TEMPLATE_IN: [PortDef; 2] = [
    PortDef::new("image", "Image", "图像", PortType::Image),
    PortDef::new("template", "Template", "模板", PortType::Image),
];
const ANNOTATED_ANALYSIS_OUTPUTS: [PortDef; 3] = [
    PortDef::new("table", "Table", "表格", PortType::Table),
    PortDef::new("summary", "Summary", "摘要", PortType::Metrics),
    PortDef::new("image", "Image", "图像", PortType::Image),
];
pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "analysis.blobs",
        title: LocalizedText::new("Blob analysis", "斑点分析"),
        category: Category::Analysis,
        description: LocalizedText::new(
            "Extracts blob measurements and returns an annotated mask for visual inspection.",
            "提取每个斑点的几何特征，并输出带标注的掩膜用于视觉检查。",
        ),
        inputs: &MASK_IN,
        outputs: &ANNOTATED_ANALYSIS_OUTPUTS,
        params: &[
            ParamDef {
                name: "connectivity",
                label: LocalizedText::new("Connectivity", "连通性"),
                description: LocalizedText::new(
                    "4- or 8-neighbor connectivity.",
                    "四邻域或八邻域连通性。",
                ),
                kind: ParamKind::Choice(&CONNECTIVITIES, "8"),
            },
            ParamDef {
                name: "min_area",
                label: LocalizedText::new("Min area", "最小面积"),
                description: LocalizedText::new(
                    "Minimum blob area in pixels.",
                    "最小连通域面积，单位为像素。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 100_000_000,
                    default: 10,
                },
            },
            ParamDef {
                name: "max_area",
                label: LocalizedText::new("Max area", "最大面积"),
                description: LocalizedText::new(
                    "Maximum blob area in pixels.",
                    "最大连通域面积，单位为像素。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 100_000_000,
                    default: 10_000_000,
                },
            },
        ],
        behavior: Behavior::Transform(run_blobs),
    },
    Operator {
        id: "analysis.contours",
        title: LocalizedText::new("Contours", "轮廓"),
        category: Category::Analysis,
        description: LocalizedText::new(
            "Traces outer component boundaries and returns an annotated mask for visual inspection.",
            "跟踪外层连通域边界并输出带标注的掩膜，可选 Douglas-Peucker 简化。",
        ),
        inputs: &MASK_IN,
        outputs: &ANNOTATED_ANALYSIS_OUTPUTS,
        params: &[
            ParamDef {
                name: "connectivity",
                label: LocalizedText::new("Connectivity", "连通性"),
                description: LocalizedText::new(
                    "4- or 8-neighbor connectivity.",
                    "四邻域或八邻域连通性。",
                ),
                kind: ParamKind::Choice(&CONNECTIVITIES, "8"),
            },
            ParamDef {
                name: "epsilon",
                label: LocalizedText::new("Epsilon", "简化容差"),
                description: LocalizedText::new(
                    "Douglas-Peucker simplification tolerance in pixels (0 disables).",
                    "Douglas-Peucker 简化容差，单位为像素；0 表示禁用。",
                ),
                kind: ParamKind::Float {
                    min: 0.0,
                    max: 100.0,
                    default: 1.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_contours),
    },
    Operator {
        id: "match.shape_template",
        title: LocalizedText::new("Shape template match", "形状模板匹配"),
        category: Category::Analysis,
        description: LocalizedText::new(
            "Quantized gradient shape-based template matching with structured poses and an annotated image (caches learned template across frames).",
            "基于量化梯度的形状模板匹配，输出结构化位姿和带标注的图像（跨帧缓存已学习的模板）。",
        ),
        inputs: &IMAGE_AND_TEMPLATE_IN,
        outputs: &ANNOTATED_ANALYSIS_OUTPUTS,
        params: &[
            ParamDef {
                name: "grad_threshold",
                label: LocalizedText::new("Grad threshold", "梯度阈值"),
                description: LocalizedText::new(
                    "Minimum Sobel gradient magnitude for edge keypoints.",
                    "边缘关键点所需的最小 Sobel 梯度幅值。",
                ),
                kind: ParamKind::Float {
                    min: 1.0,
                    max: 2000.0,
                    default: 30.0,
                },
            },
            ParamDef {
                name: "spread_radius",
                label: LocalizedText::new("Spread radius", "扩散半径"),
                description: LocalizedText::new(
                    "Orientation spreading radius in pixels.",
                    "方向扩散半径，单位为像素。",
                ),
                kind: ParamKind::Int {
                    min: 0,
                    max: 8,
                    default: 2,
                },
            },
            ParamDef {
                name: "max_features",
                label: LocalizedText::new("Max features", "最大特征数"),
                description: LocalizedText::new(
                    "Maximum number of template gradient keypoints.",
                    "模板梯度关键点的最大数量。",
                ),
                kind: ParamKind::Int {
                    min: 8,
                    max: 2048,
                    default: 128,
                },
            },
            ParamDef {
                name: "angle_min",
                label: LocalizedText::new("Angle min", "最小角度"),
                description: LocalizedText::new(
                    "Minimum search angle in degrees.",
                    "最小搜索角度，单位为度。",
                ),
                kind: ParamKind::Float {
                    min: -180.0,
                    max: 180.0,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "angle_max",
                label: LocalizedText::new("Angle max", "最大角度"),
                description: LocalizedText::new(
                    "Maximum search angle in degrees.",
                    "最大搜索角度，单位为度。",
                ),
                kind: ParamKind::Float {
                    min: -180.0,
                    max: 180.0,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "angle_step",
                label: LocalizedText::new("Angle step", "角度步长"),
                description: LocalizedText::new(
                    "Search angle step in degrees.",
                    "搜索角度步长，单位为度。",
                ),
                kind: ParamKind::Float {
                    min: 0.5,
                    max: 90.0,
                    default: 5.0,
                },
            },
            ParamDef {
                name: "min_score",
                label: LocalizedText::new("Min score", "最低分数"),
                description: LocalizedText::new(
                    "Minimum match score in [0, 1].",
                    "最低匹配分数，范围为 [0, 1]。",
                ),
                kind: ParamKind::Float {
                    min: 0.0,
                    max: 1.0,
                    default: 0.65,
                },
            },
            ParamDef {
                name: "max_matches",
                label: LocalizedText::new("Max matches", "最大匹配数"),
                description: LocalizedText::new(
                    "Maximum detections to report.",
                    "最多报告的检测结果数。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 100,
                    default: 10,
                },
            },
            ParamDef {
                name: "ignore_polarity",
                label: LocalizedText::new("Ignore polarity", "忽略极性"),
                description: LocalizedText::new(
                    "Treat opposite gradient directions as equivalent.",
                    "将相反的梯度方向视为等价。",
                ),
                kind: ParamKind::Bool(true),
            },
        ],
        behavior: Behavior::Stateful(open_shape_template),
    },
];

fn parse_connectivity(params: &Params) -> Connectivity {
    match params.text("connectivity") {
        "4" => Connectivity::Four,
        _ => Connectivity::Eight,
    }
}

fn run_blobs(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let mask_arc = input_image_arc(inputs, 0)?;
    let found = blobs::extract_blobs(
        mask_arc,
        parse_connectivity(params),
        params.int("min_area") as u32,
        params.int("max_area") as u32,
    );
    let mut table = Table::new([
        "label",
        "area",
        "perimeter",
        "cx",
        "cy",
        "bbox_x",
        "bbox_y",
        "bbox_w",
        "bbox_h",
        "angle_deg",
        "major_axis",
        "minor_axis",
        "circularity",
        "aspect_ratio",
    ]);
    let mut total_area = 0i64;
    let mut annotations = Vec::with_capacity(found.len() * 4);
    for b in &found {
        total_area += b.area as i64;
        table.push_row(vec![
            MetricValue::Int(b.label as i64),
            MetricValue::Int(b.area as i64),
            MetricValue::Float(b.perimeter),
            MetricValue::Float(b.centroid_x),
            MetricValue::Float(b.centroid_y),
            MetricValue::Int(b.bbox_x as i64),
            MetricValue::Int(b.bbox_y as i64),
            MetricValue::Int(b.bbox_width as i64),
            MetricValue::Int(b.bbox_height as i64),
            MetricValue::Float(b.orientation_deg),
            MetricValue::Float(b.major_axis),
            MetricValue::Float(b.minor_axis),
            MetricValue::Float(b.circularity),
            MetricValue::Float(b.aspect_ratio),
        ]);
        annotations.push(ImageAnnotation {
            shape: ImageAnnotationShape::Polygon(blob_outline(b)),
            label: None,
        });
        annotations.push(ImageAnnotation {
            shape: ImageAnnotationShape::Line(blob_axis(
                b.centroid_x,
                b.centroid_y,
                b.orientation_deg,
                b.major_axis,
            )),
            label: None,
        });
        annotations.push(ImageAnnotation {
            shape: ImageAnnotationShape::Line(blob_axis(
                b.centroid_x,
                b.centroid_y,
                b.orientation_deg + 90.0,
                b.minor_axis,
            )),
            label: None,
        });
        annotations.push(ImageAnnotation {
            shape: ImageAnnotationShape::Point([b.centroid_x, b.centroid_y]),
            label: Some(format!(
                "Blob #{}\nArea: {}\nAngle: {:.2}°",
                b.label, b.area, b.orientation_deg
            )),
        });
    }
    let mut summary = Metrics::new();
    summary.insert("blob_count", MetricValue::Int(found.len() as i64));
    summary.insert("total_area", MetricValue::Int(total_area));
    Ok(vec![
        Payload::Table(Arc::new(table)),
        Payload::Metrics(Arc::new(summary)),
        Payload::AnnotatedImage(Arc::new(AnnotatedImage::new(
            Arc::clone(mask_arc),
            annotations,
        ))),
    ])
}

fn run_contours(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let mask_arc = input_image_arc(inputs, 0)?;
    let contours = blobs::find_contours(
        mask_arc,
        parse_connectivity(params),
        params.float("epsilon"),
    );
    let mut table = Table::new(["contour_label", "vertex_index", "x", "y"]);
    let mut total_vertices = 0i64;
    let mut annotations = Vec::with_capacity(contours.len() * 2);
    for c in &contours {
        total_vertices += c.points.len() as i64;
        for (vi, pt) in c.points.iter().enumerate() {
            table.push_row(vec![
                MetricValue::Int(c.label as i64),
                MetricValue::Int(vi as i64),
                MetricValue::Float(pt[0]),
                MetricValue::Float(pt[1]),
            ]);
        }
        annotations.push(ImageAnnotation {
            shape: ImageAnnotationShape::Polygon(c.points.clone()),
            label: None,
        });
        let point = contour_center(c);
        annotations.push(ImageAnnotation {
            shape: ImageAnnotationShape::Point(point),
            label: Some(format!(
                "Contour #{}\nVertices: {}",
                c.label,
                c.points.len()
            )),
        });
    }
    let mut summary = Metrics::new();
    summary.insert("contour_count", MetricValue::Int(contours.len() as i64));
    summary.insert("total_vertices", MetricValue::Int(total_vertices));
    Ok(vec![
        Payload::Table(Arc::new(table)),
        Payload::Metrics(Arc::new(summary)),
        Payload::AnnotatedImage(Arc::new(AnnotatedImage::new(
            Arc::clone(mask_arc),
            annotations,
        ))),
    ])
}

fn blob_outline(blob: &blobs::Blob) -> Vec<[f64; 2]> {
    let left = blob.bbox_x as f64 - 0.5;
    let top = blob.bbox_y as f64 - 0.5;
    let right = left + blob.bbox_width as f64;
    let bottom = top + blob.bbox_height as f64;
    vec![[left, top], [right, top], [right, bottom], [left, bottom]]
}

fn blob_axis(center_x: f64, center_y: f64, angle_deg: f64, length: f64) -> [[f64; 2]; 2] {
    let (sin, cos) = angle_deg.to_radians().sin_cos();
    let half_dx = cos * length * 0.5;
    let half_dy = sin * length * 0.5;
    [
        [center_x - half_dx, center_y - half_dy],
        [center_x + half_dx, center_y + half_dy],
    ]
}

fn contour_center(contour: &blobs::Contour) -> [f64; 2] {
    if contour.points.is_empty() {
        return [0.0, 0.0];
    }
    let count = contour.points.len() as f64;
    let (x, y) = contour.points.iter().fold((0.0, 0.0), |sum, point| {
        (sum.0 + point[0], sum.1 + point[1])
    });
    [x / count, y / count]
}

struct CachedTemplate {
    template: Arc<Image>,
    grad_threshold: f64,
    max_features: usize,
    model: ShapeTemplate,
}

#[derive(Default)]
struct ShapeTemplateState {
    cached: Option<CachedTemplate>,
}

impl StatefulOp for ShapeTemplateState {
    fn run(&mut self, params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
        let target_arc = input_image_arc(inputs, 0)?;
        let target = target_arc.as_ref();
        let tpl_arc = input_image_arc(inputs, 1)?;
        let cfg = MatchParams {
            grad_threshold: params.float("grad_threshold"),
            spread_radius: params.int("spread_radius") as u32,
            max_features: params.int("max_features") as usize,
            angle_min_deg: params.float("angle_min"),
            angle_max_deg: params.float("angle_max"),
            angle_step_deg: params.float("angle_step"),
            min_score: params.float("min_score"),
            max_matches: params.int("max_matches") as usize,
            ignore_polarity: params.bool("ignore_polarity"),
        };

        let needs_learn = self.cached.as_ref().is_none_or(|c| {
            !Arc::ptr_eq(&c.template, tpl_arc)
                || c.grad_threshold != cfg.grad_threshold
                || c.max_features != cfg.max_features
        });
        if needs_learn {
            let model = ShapeTemplate::learn(tpl_arc, cfg.grad_threshold, cfg.max_features)
                .map_err(|e| e.to_string())?;
            self.cached = Some(CachedTemplate {
                template: Arc::clone(tpl_arc),
                grad_threshold: cfg.grad_threshold,
                max_features: cfg.max_features,
                model,
            });
        }

        let matches = self
            .cached
            .as_ref()
            .expect("template was just learned")
            .model
            .match_image(target, cfg)
            .map_err(|e| e.to_string())?;
        let mut table = Table::new([
            "center_x",
            "center_y",
            "template_top_left_x",
            "template_top_left_y",
            "angle_deg",
            "score",
        ]);
        let mut annotations = Vec::with_capacity(matches.len() * 2);
        for (index, m) in matches.iter().enumerate() {
            let [top_left_x, top_left_y] = transform_match_point(
                m,
                -((tpl_arc.width() - 1) as f64) * 0.5,
                -((tpl_arc.height() - 1) as f64) * 0.5,
            );
            table.push_row(vec![
                MetricValue::Float(m.center_x),
                MetricValue::Float(m.center_y),
                MetricValue::Float(top_left_x),
                MetricValue::Float(top_left_y),
                MetricValue::Float(m.angle_deg),
                MetricValue::Float(m.score),
            ]);
            let label = format!(
                "Match #{}\nScore: {:.4}\nAngle: {:.2}°",
                index + 1,
                m.score,
                m.angle_deg
            );
            annotations.push(ImageAnnotation {
                shape: ImageAnnotationShape::Polygon(match_outline(
                    m,
                    tpl_arc.width(),
                    tpl_arc.height(),
                )),
                label: None,
            });
            annotations.push(ImageAnnotation {
                shape: ImageAnnotationShape::Point([m.center_x, m.center_y]),
                label: Some(label),
            });
        }
        let mut summary = Metrics::new();
        summary.insert("match_count", MetricValue::Int(matches.len() as i64));
        summary.insert(
            "best_score",
            MetricValue::Float(matches.first().map_or(0.0, |m| m.score)),
        );
        Ok(vec![
            Payload::Table(Arc::new(table)),
            Payload::Metrics(Arc::new(summary)),
            Payload::AnnotatedImage(Arc::new(AnnotatedImage::new(
                Arc::clone(target_arc),
                annotations,
            ))),
        ])
    }
}

fn transform_match_point(found: &ShapeMatch, template_dx: f64, template_dy: f64) -> [f64; 2] {
    let (sin, cos) = found.angle_deg.to_radians().sin_cos();
    [
        found.center_x + template_dx * cos - template_dy * sin,
        found.center_y + template_dx * sin + template_dy * cos,
    ]
}

fn match_outline(found: &ShapeMatch, width: u32, height: u32) -> Vec<[f64; 2]> {
    let half_width = width as f64 * 0.5;
    let half_height = height as f64 * 0.5;
    vec![
        transform_match_point(found, -half_width, -half_height),
        transform_match_point(found, half_width, -half_height),
        transform_match_point(found, half_width, half_height),
        transform_match_point(found, -half_width, half_height),
    ]
}

fn open_shape_template(_: &Params) -> Result<Box<dyn StatefulOp>, String> {
    Ok(Box::new(ShapeTemplateState::default()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_top_left_is_transformed_from_match_center() {
        let found = ShapeMatch {
            center_x: 367.5,
            center_y: 179.5,
            angle_deg: 0.0,
            score: 1.0,
        };
        assert_eq!(transform_match_point(&found, -124.5, -99.5), [243.0, 80.0]);

        let quarter_turn = ShapeMatch {
            angle_deg: 90.0,
            ..found
        };
        let point = transform_match_point(&quarter_turn, -124.5, -99.5);
        assert!((point[0] - 467.0).abs() < 1e-9);
        assert!((point[1] - 55.0).abs() < 1e-9);
    }

    #[test]
    fn shape_match_keeps_structured_ports_before_annotated_image() {
        assert_eq!(ANNOTATED_ANALYSIS_OUTPUTS[0].kind, PortType::Table);
        assert_eq!(ANNOTATED_ANALYSIS_OUTPUTS[1].kind, PortType::Metrics);
        assert_eq!(ANNOTATED_ANALYSIS_OUTPUTS[2].kind, PortType::Image);
    }

    #[test]
    fn blob_analysis_emits_bbox_axes_and_center_label() {
        let mut pixels = vec![0u8; 12 * 12];
        for y in 3..8 {
            for x in 4..9 {
                pixels[y * 12 + x] = 255;
            }
        }
        let mask = Arc::new(Image::new(12, 12, 1, pixels).unwrap());
        let payload = Payload::Image(Arc::clone(&mask));
        let operator = OPERATORS
            .iter()
            .find(|operator| operator.id == "analysis.blobs")
            .unwrap();

        let outputs = run_blobs(&operator.default_params(), &[&payload]).unwrap();
        let annotated = match &outputs[2] {
            Payload::AnnotatedImage(image) => image,
            payload => panic!("expected annotated image, got {payload:?}"),
        };

        assert!(Arc::ptr_eq(annotated.image(), &mask));
        assert_eq!(annotated.annotations().len(), 4);
        assert!(matches!(
            annotated.annotations()[0].shape,
            ImageAnnotationShape::Polygon(_)
        ));
        assert!(matches!(
            annotated.annotations()[1].shape,
            ImageAnnotationShape::Line(_)
        ));
        assert!(matches!(
            annotated.annotations()[2].shape,
            ImageAnnotationShape::Line(_)
        ));
        let label = annotated.annotations()[3].label.as_deref().unwrap();
        assert!(label.starts_with("Blob #1\nArea: 25\nAngle: "));
    }

    #[test]
    fn contour_analysis_emits_labeled_boundary() {
        let mut pixels = vec![0u8; 12 * 12];
        for y in 3..8 {
            for x in 4..9 {
                pixels[y * 12 + x] = 255;
            }
        }
        let payload = Payload::Image(Arc::new(Image::new(12, 12, 1, pixels).unwrap()));
        let operator = OPERATORS
            .iter()
            .find(|operator| operator.id == "analysis.contours")
            .unwrap();

        let outputs = run_contours(&operator.default_params(), &[&payload]).unwrap();
        let annotations = outputs[2].image_annotations();
        assert_eq!(annotations.len(), 2);
        assert!(matches!(
            annotations[0].shape,
            ImageAnnotationShape::Polygon(_)
        ));
        assert!(
            annotations[1]
                .label
                .as_deref()
                .unwrap()
                .starts_with("Contour #1\nVertices: ")
        );
    }

    #[test]
    fn shape_match_emits_an_annotated_source_image() {
        let mut template_pixels = vec![20u8; 400];
        for y in 5..15 {
            for x in 4..16 {
                template_pixels[y as usize * 20 + x as usize] = 220;
            }
        }
        let mut scene_pixels = vec![20u8; 64 * 64];
        for y in 22..32 {
            for x in 30..42 {
                scene_pixels[y * 64 + x] = 220;
            }
        }
        let target = Arc::new(Image::new(64, 64, 1, scene_pixels).unwrap());
        let target_payload = Payload::Image(Arc::clone(&target));
        let template_payload =
            Payload::Image(Arc::new(Image::new(20, 20, 1, template_pixels).unwrap()));
        let operator = OPERATORS
            .iter()
            .find(|operator| operator.id == "match.shape_template")
            .unwrap();
        let mut state = ShapeTemplateState::default();

        let outputs = state
            .run(
                &operator.default_params(),
                &[&target_payload, &template_payload],
            )
            .unwrap();

        let table = outputs[0].as_table().unwrap();
        assert_eq!(
            table.columns(),
            [
                "center_x",
                "center_y",
                "template_top_left_x",
                "template_top_left_y",
                "angle_deg",
                "score",
            ]
        );
        let annotated = match &outputs[2] {
            Payload::AnnotatedImage(image) => image,
            payload => panic!("expected annotated image, got {payload:?}"),
        };
        assert!(Arc::ptr_eq(annotated.image(), &target));
        assert_eq!(annotated.annotations().len(), 2);
        assert_eq!(
            annotated.annotations()[0].label,
            None,
            "the outline itself should not duplicate the label"
        );
        let label = annotated.annotations()[1].label.as_deref().unwrap();
        assert_eq!(
            label.lines().count(),
            3,
            "match annotations should use one field per line"
        );
        assert!(label.starts_with("Match #1\nScore: "));
        assert!(label.contains("\nAngle: "));
        assert_eq!(outputs[2].kind(), PortType::Image);
    }
}
