//! 2D geometric metrology operators: line fitting, circle fitting, 1D caliper edge gauging, and
//! feature-to-feature distance measurement.

use std::sync::Arc;

use combobee_utils::i18n::LocalizedText;

use combobee_vision::metrology::{self, CaliperParams, EdgePolarity, FitMethod};

use crate::data::{MetricValue, Metrics, Payload, PortDef, PortType, Table};
use crate::operator::{Behavior, Category, Operator, OptionDef, ParamDef, ParamKind, Params};

use super::{
    IMAGE_IN, METRICS_OUT, TABLE_AND_METRICS_OUT, input_image, input_metrics, metric_as_f64,
};

const FIT_METHODS: [OptionDef; 2] = [
    OptionDef::new("ransac", "RANSAC"),
    OptionDef::new("least_squares", "最小二乘"),
];
const EDGE_POLARITIES: [OptionDef; 3] = [
    OptionDef::new("any", "任意"),
    OptionDef::new("dark_to_light", "暗到亮"),
    OptionDef::new("light_to_dark", "亮到暗"),
];

const POINTS_IN: [PortDef; 1] = [PortDef::new("points", "Points", "点集", PortType::Table)];
const TWO_METRICS_IN: [PortDef; 2] = [
    PortDef::new("a", "A", "A", PortType::Metrics),
    PortDef::new("b", "B", "B", PortType::Metrics),
];

pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "measure.fit_line",
        title: LocalizedText::new("Fit 2D line", "二维直线拟合"),
        category: Category::Analysis,
        description: LocalizedText::new(
            "Fits a 2D line to (x, y) or (cx, cy) points from a Table using RANSAC or orthogonal least squares.",
            "使用 RANSAC 或正交最小二乘对表格中的 (x, y) 或 (cx, cy) 点集拟合二维直线。",
        ),
        inputs: &POINTS_IN,
        outputs: &METRICS_OUT,
        params: &[
            ParamDef {
                name: "method",
                label: LocalizedText::new("Method", "方法"),
                description: LocalizedText::new(
                    "Fitting algorithm (ransac or least_squares).",
                    "拟合算法（ransac 或 least_squares）。",
                ),
                kind: ParamKind::Choice(&FIT_METHODS, "ransac"),
            },
            ParamDef {
                name: "inlier_threshold",
                label: LocalizedText::new("Inlier threshold", "内点阈值"),
                description: LocalizedText::new(
                    "Maximum orthogonal distance in pixels for RANSAC inliers.",
                    "RANSAC 内点允许的最大正交距离（像素）。",
                ),
                kind: ParamKind::Float {
                    min: 0.01,
                    max: 1000.0,
                    default: 2.0,
                },
            },
            ParamDef {
                name: "iterations",
                label: LocalizedText::new("Iterations", "迭代次数"),
                description: LocalizedText::new(
                    "Number of RANSAC sampling iterations.",
                    "RANSAC 采样迭代次数。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 50_000,
                    default: 200,
                },
            },
            ParamDef {
                name: "contour_label",
                label: LocalizedText::new("Label filter", "标签过滤"),
                description: LocalizedText::new(
                    "Filter rows by contour_label/label (0 uses all rows).",
                    "按 contour_label/label 过滤行（0 表示使用全部行）。",
                ),
                kind: ParamKind::Int {
                    min: 0,
                    max: 1_000_000,
                    default: 0,
                },
            },
        ],
        behavior: Behavior::Transform(run_fit_line),
    },
    Operator {
        id: "measure.fit_circle",
        title: LocalizedText::new("Fit 2D circle", "二维圆拟合"),
        category: Category::Analysis,
        description: LocalizedText::new(
            "Fits a 2D circle to (x, y) or (cx, cy) points from a Table, reporting center, radius, diameter, and roundness.",
            "对表格中的 (x, y) 或 (cx, cy) 点集拟合二维圆，输出圆心、半径、直径与圆度。",
        ),
        inputs: &POINTS_IN,
        outputs: &METRICS_OUT,
        params: &[
            ParamDef {
                name: "method",
                label: LocalizedText::new("Method", "方法"),
                description: LocalizedText::new(
                    "Fitting algorithm (ransac or least_squares).",
                    "拟合算法（ransac 或 least_squares）。",
                ),
                kind: ParamKind::Choice(&FIT_METHODS, "ransac"),
            },
            ParamDef {
                name: "inlier_threshold",
                label: LocalizedText::new("Inlier threshold", "内点阈值"),
                description: LocalizedText::new(
                    "Maximum radial distance error in pixels for RANSAC inliers.",
                    "RANSAC 内点允许的最大径向距离误差（像素）。",
                ),
                kind: ParamKind::Float {
                    min: 0.01,
                    max: 1000.0,
                    default: 2.0,
                },
            },
            ParamDef {
                name: "iterations",
                label: LocalizedText::new("Iterations", "迭代次数"),
                description: LocalizedText::new(
                    "Number of RANSAC sampling iterations.",
                    "RANSAC 采样迭代次数。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 50_000,
                    default: 300,
                },
            },
            ParamDef {
                name: "contour_label",
                label: LocalizedText::new("Label filter", "标签过滤"),
                description: LocalizedText::new(
                    "Filter rows by contour_label/label (0 uses all rows).",
                    "按 contour_label/label 过滤行（0 表示使用全部行）。",
                ),
                kind: ParamKind::Int {
                    min: 0,
                    max: 1_000_000,
                    default: 0,
                },
            },
        ],
        behavior: Behavior::Transform(run_fit_circle),
    },
    Operator {
        id: "measure.caliper",
        title: LocalizedText::new("Caliper edge gauge", "卡尺边缘测量"),
        category: Category::Analysis,
        description: LocalizedText::new(
            "Measures sub-pixel edges and edge-pair width along an oriented 1D projection strip.",
            "沿定向一维投影条带检测亚像素边缘并测量边缘间距宽度。",
        ),
        inputs: &IMAGE_IN,
        outputs: &TABLE_AND_METRICS_OUT,
        params: &[
            ParamDef {
                name: "cx",
                label: LocalizedText::new("Center X", "中心 X"),
                description: LocalizedText::new(
                    "Caliper center X in pixels.",
                    "卡尺中心 X 坐标（像素）。",
                ),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 64.0,
                },
            },
            ParamDef {
                name: "cy",
                label: LocalizedText::new("Center Y", "中心 Y"),
                description: LocalizedText::new(
                    "Caliper center Y in pixels.",
                    "卡尺中心 Y 坐标（像素）。",
                ),
                kind: ParamKind::Float {
                    min: -1e5,
                    max: 1e5,
                    default: 64.0,
                },
            },
            ParamDef {
                name: "length",
                label: LocalizedText::new("Length", "长度"),
                description: LocalizedText::new(
                    "Scan length along the caliper axis in pixels.",
                    "沿卡尺轴向的扫描长度（像素）。",
                ),
                kind: ParamKind::Float {
                    min: 3.0,
                    max: 16384.0,
                    default: 64.0,
                },
            },
            ParamDef {
                name: "width",
                label: LocalizedText::new("Projection width", "投影宽度"),
                description: LocalizedText::new(
                    "Averaging width perpendicular to the scan axis in pixels.",
                    "垂直于扫描轴向的投影平均宽度（像素）。",
                ),
                kind: ParamKind::Float {
                    min: 1.0,
                    max: 4096.0,
                    default: 8.0,
                },
            },
            ParamDef {
                name: "angle_deg",
                label: LocalizedText::new("Angle (deg)", "角度（度）"),
                description: LocalizedText::new(
                    "Scan direction in degrees (0 = +X, 90 = +Y).",
                    "扫描方向角度（度，0 = +X，90 = +Y）。",
                ),
                kind: ParamKind::Float {
                    min: -360.0,
                    max: 360.0,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "sigma",
                label: LocalizedText::new("Sigma", "标准差"),
                description: LocalizedText::new(
                    "1D Gaussian smoothing sigma (0 disables).",
                    "一维高斯平滑西格玛（0 表示禁用）。",
                ),
                kind: ParamKind::Float {
                    min: 0.0,
                    max: 20.0,
                    default: 1.0,
                },
            },
            ParamDef {
                name: "min_contrast",
                label: LocalizedText::new("Min contrast", "最小对比度"),
                description: LocalizedText::new(
                    "Minimum absolute edge gradient magnitude.",
                    "最小绝对边缘梯度幅值。",
                ),
                kind: ParamKind::Float {
                    min: 0.0,
                    max: 10_000.0,
                    default: 15.0,
                },
            },
            ParamDef {
                name: "polarity",
                label: LocalizedText::new("Polarity", "极性"),
                description: LocalizedText::new(
                    "Accepted edge transition direction.",
                    "允许的边缘跃变极性方向。",
                ),
                kind: ParamKind::Choice(&EDGE_POLARITIES, "any"),
            },
            ParamDef {
                name: "max_edges",
                label: LocalizedText::new("Max edges", "最大边缘数"),
                description: LocalizedText::new(
                    "Maximum number of strongest edges to keep.",
                    "保留的最强边缘最大数量。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 100,
                    default: 2,
                },
            },
        ],
        behavior: Behavior::Transform(run_caliper),
    },
    Operator {
        id: "measure.distance",
        title: LocalizedText::new("Measure 2D distance", "二维距离测量"),
        category: Category::Analysis,
        description: LocalizedText::new(
            "Measures distance, delta, and angle between two 2D geometric Metrics (points, circles, or lines).",
            "测量两个二维几何指标（点、圆或直线）之间的距离、位移和夹角。",
        ),
        inputs: &TWO_METRICS_IN,
        outputs: &METRICS_OUT,
        params: &[],
        behavior: Behavior::Transform(run_distance),
    },
];

fn parse_fit_method(params: &Params) -> FitMethod {
    match params.text("method") {
        "least_squares" => FitMethod::LeastSquares,
        _ => FitMethod::Ransac,
    }
}

fn extract_table_points(table: &Table, label_filter: i64) -> Result<Vec<[f64; 2]>, String> {
    let cols = table.columns();
    let x_idx = cols
        .iter()
        .position(|c| c == "x")
        .or_else(|| cols.iter().position(|c| c == "cx"))
        .ok_or_else(|| "input table missing \"x\" or \"cx\" column".to_owned())?;
    let y_idx = cols
        .iter()
        .position(|c| c == "y")
        .or_else(|| cols.iter().position(|c| c == "cy"))
        .ok_or_else(|| "input table missing \"y\" or \"cy\" column".to_owned())?;
    let label_idx = cols
        .iter()
        .position(|c| c == "contour_label")
        .or_else(|| cols.iter().position(|c| c == "label"));

    let mut pts = Vec::with_capacity(table.rows().len());
    for row in table.rows() {
        if label_filter > 0
            && let Some(lidx) = label_idx
            && metric_as_f64(&row[lidx]).map(|v| v.round() as i64) != Some(label_filter)
        {
            continue;
        }
        if let (Some(x), Some(y)) = (metric_as_f64(&row[x_idx]), metric_as_f64(&row[y_idx])) {
            pts.push([x, y]);
        }
    }
    Ok(pts)
}

fn run_fit_line(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let table = inputs
        .first()
        .and_then(|p| p.as_table())
        .ok_or_else(|| "input 0 is not a Table".to_owned())?;
    let pts = extract_table_points(table, params.int("contour_label"))?;
    let fit = metrology::fit_line(
        &pts,
        parse_fit_method(params),
        params.float("inlier_threshold"),
        params.int("iterations") as usize,
    )
    .map_err(|e| e.to_string())?;

    let mut metrics = Metrics::new();
    metrics.insert("px", MetricValue::Float(fit.point[0]));
    metrics.insert("py", MetricValue::Float(fit.point[1]));
    metrics.insert("dx", MetricValue::Float(fit.direction[0]));
    metrics.insert("dy", MetricValue::Float(fit.direction[1]));
    metrics.insert("nx", MetricValue::Float(fit.normal[0]));
    metrics.insert("ny", MetricValue::Float(fit.normal[1]));
    metrics.insert("angle_deg", MetricValue::Float(fit.angle_deg));
    metrics.insert("rmse", MetricValue::Float(fit.rmse));
    metrics.insert("max_error", MetricValue::Float(fit.max_error));
    metrics.insert("inlier_count", MetricValue::Int(fit.inlier_count as i64));
    metrics.insert("total_points", MetricValue::Int(fit.total_points as i64));
    Ok(vec![Payload::Metrics(Arc::new(metrics))])
}

fn run_fit_circle(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let table = inputs
        .first()
        .and_then(|p| p.as_table())
        .ok_or_else(|| "input 0 is not a Table".to_owned())?;
    let pts = extract_table_points(table, params.int("contour_label"))?;
    let fit = metrology::fit_circle(
        &pts,
        parse_fit_method(params),
        params.float("inlier_threshold"),
        params.int("iterations") as usize,
    )
    .map_err(|e| e.to_string())?;

    let mut metrics = Metrics::new();
    metrics.insert("cx", MetricValue::Float(fit.cx));
    metrics.insert("cy", MetricValue::Float(fit.cy));
    metrics.insert("radius", MetricValue::Float(fit.radius));
    metrics.insert("diameter", MetricValue::Float(fit.diameter));
    metrics.insert("rmse", MetricValue::Float(fit.rmse));
    metrics.insert("max_error", MetricValue::Float(fit.max_error));
    metrics.insert("roundness", MetricValue::Float(fit.roundness));
    metrics.insert("inlier_count", MetricValue::Int(fit.inlier_count as i64));
    metrics.insert("total_points", MetricValue::Int(fit.total_points as i64));
    Ok(vec![Payload::Metrics(Arc::new(metrics))])
}

fn run_caliper(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let polarity = match params.text("polarity") {
        "dark_to_light" => EdgePolarity::DarkToLight,
        "light_to_dark" => EdgePolarity::LightToDark,
        _ => EdgePolarity::Any,
    };
    let result = metrology::caliper_edges(
        input_image(inputs, 0)?,
        CaliperParams {
            cx: params.float("cx"),
            cy: params.float("cy"),
            length: params.float("length"),
            width: params.float("width"),
            angle_deg: params.float("angle_deg"),
            sigma: params.float("sigma"),
            min_contrast: params.float("min_contrast"),
            polarity,
            max_edges: params.int("max_edges") as usize,
        },
    )
    .map_err(|e| e.to_string())?;

    let mut table = Table::new(["index", "position", "x", "y", "strength", "polarity"]);
    for (idx, edge) in result.edges.iter().enumerate() {
        table.push_row(vec![
            MetricValue::Int(idx as i64),
            MetricValue::Float(edge.position),
            MetricValue::Float(edge.x),
            MetricValue::Float(edge.y),
            MetricValue::Float(edge.strength),
            MetricValue::Text(
                if edge.dark_to_light {
                    "dark_to_light"
                } else {
                    "light_to_dark"
                }
                .into(),
            ),
        ]);
    }

    let mut summary = Metrics::new();
    summary.insert("edge_count", MetricValue::Int(result.edges.len() as i64));
    if let Some(first) = result.edges.first() {
        summary.insert("first_x", MetricValue::Float(first.x));
        summary.insert("first_y", MetricValue::Float(first.y));
    }
    if let Some(last) = result.edges.last() {
        summary.insert("last_x", MetricValue::Float(last.x));
        summary.insert("last_y", MetricValue::Float(last.y));
    }
    if let Some(w) = result.width {
        summary.insert("width", MetricValue::Float(w));
    }
    if let Some(c) = result.center {
        summary.insert("center_x", MetricValue::Float(c[0]));
        summary.insert("center_y", MetricValue::Float(c[1]));
    }
    Ok(vec![
        Payload::Table(Arc::new(table)),
        Payload::Metrics(Arc::new(summary)),
    ])
}

fn read_point(metrics: &Metrics) -> Result<[f64; 2], String> {
    let get = |names: &[&str]| -> Option<f64> {
        for &name in names {
            if let Some(v) = metrics.get(name).and_then(metric_as_f64) {
                return Some(v);
            }
        }
        None
    };
    let x = get(&["cx", "center_x", "px", "x", "first_x"])
        .ok_or_else(|| "metrics missing X coordinate (cx, center_x, px, or x)".to_owned())?;
    let y = get(&["cy", "center_y", "py", "y", "first_y"])
        .ok_or_else(|| "metrics missing Y coordinate (cy, center_y, py, or y)".to_owned())?;
    Ok([x, y])
}

fn read_line_normal(metrics: &Metrics) -> Option<([f64; 2], [f64; 2])> {
    let px = metrics.get("px").and_then(metric_as_f64)?;
    let py = metrics.get("py").and_then(metric_as_f64)?;
    let nx = metrics.get("nx").and_then(metric_as_f64)?;
    let ny = metrics.get("ny").and_then(metric_as_f64)?;
    let len = nx.hypot(ny);
    if len < 1e-12 {
        return None;
    }
    Some(([px, py], [nx / len, ny / len]))
}

fn run_distance(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let a = input_metrics(inputs, 0)?;
    let b = input_metrics(inputs, 1)?;
    let pa = read_point(a)?;
    let pb = read_point(b)?;

    let dx = pb[0] - pa[0];
    let dy = pb[1] - pa[1];
    let euclidean = dx.hypot(dy);
    let angle_deg = dy.atan2(dx).to_degrees();

    let mut out = Metrics::new();
    out.insert("dx", MetricValue::Float(dx));
    out.insert("dy", MetricValue::Float(dy));
    out.insert("distance", MetricValue::Float(euclidean));
    out.insert("angle_deg", MetricValue::Float(angle_deg));

    // If both are circles, also report edge-to-edge gap.
    if let (Some(ra), Some(rb)) = (
        a.get("radius").and_then(metric_as_f64),
        b.get("radius").and_then(metric_as_f64),
    ) {
        out.insert("edge_gap", MetricValue::Float(euclidean - ra - rb));
    }

    // If either input is a fitted line, report perpendicular distance and line-to-line angle.
    match (read_line_normal(a), read_line_normal(b)) {
        (Some((la, na)), Some((lb, nb))) => {
            let perp = ((lb[0] - la[0]) * na[0] + (lb[1] - la[1]) * na[1]).abs();
            let dot = (na[0] * nb[0] + na[1] * nb[1]).abs().clamp(0.0, 1.0);
            out.insert("perpendicular_distance", MetricValue::Float(perp));
            out.insert(
                "line_angle_deg",
                MetricValue::Float(dot.acos().to_degrees()),
            );
        }
        (Some((la, na)), None) => {
            let perp = ((pb[0] - la[0]) * na[0] + (pb[1] - la[1]) * na[1]).abs();
            out.insert("perpendicular_distance", MetricValue::Float(perp));
        }
        (None, Some((lb, nb))) => {
            let perp = ((pa[0] - lb[0]) * nb[0] + (pa[1] - lb[1]) * nb[1]).abs();
            out.insert("perpendicular_distance", MetricValue::Float(perp));
        }
        (None, None) => {}
    }

    Ok(vec![Payload::Metrics(Arc::new(out))])
}
