//! Modular operator catalogue organized by domain.
//!
//! Shared port definitions and payload extraction helpers live here so every category module
//! stays concise and consistent.

mod analysis;
mod cloud;
mod color;
mod comm;
mod control;
mod filters;
mod geometry_calib;
mod metrology;
mod morphology;
mod sources;
mod stats;
mod threshold_math;

use std::sync::Arc;

use combobee_vision::image::{Image, SampleType};
use combobee_vision::point_cloud::PointCloud;

use crate::data::{MetricValue, Metrics, Payload, PortDef, PortType};
use crate::operator::{Operator, OptionDef};

pub(super) const SAMPLE_TYPES: [OptionDef; 8] = [
    OptionDef::same("u8"),
    OptionDef::same("u16"),
    OptionDef::same("u32"),
    OptionDef::same("i8"),
    OptionDef::same("i16"),
    OptionDef::same("i32"),
    OptionDef::same("f32"),
    OptionDef::same("f64"),
];
pub(super) const IMAGE_IN: [PortDef; 1] = [PortDef::new("image", "Image", "图像", PortType::Image)];
pub(super) const IMAGE_OUT: [PortDef; 1] =
    [PortDef::new("image", "Image", "图像", PortType::Image)];
pub(super) const TWO_IMAGES_IN: [PortDef; 2] = [
    PortDef::new("a", "A", "A", PortType::Image),
    PortDef::new("b", "B", "B", PortType::Image),
];
pub(super) const CLOUD_IN: [PortDef; 1] =
    [PortDef::new("cloud", "Cloud", "点云", PortType::PointCloud)];
pub(super) const CLOUD_OUT: [PortDef; 1] =
    [PortDef::new("cloud", "Cloud", "点云", PortType::PointCloud)];
pub(super) const METRICS_OUT: [PortDef; 1] = [PortDef::new(
    "metrics",
    "Metrics",
    "指标",
    PortType::Metrics,
)];
pub(super) const TABLE_AND_METRICS_OUT: [PortDef; 2] = [
    PortDef::new("table", "Table", "表格", PortType::Table),
    PortDef::new("summary", "Summary", "摘要", PortType::Metrics),
];
pub(super) const ANY_IN: [PortDef; 1] = [PortDef::new("data", "Data", "数据", PortType::Any)];

pub(crate) fn all_operators() -> Vec<Operator> {
    let mut all = Vec::new();
    all.extend_from_slice(sources::OPERATORS);
    all.extend_from_slice(color::OPERATORS);
    all.extend_from_slice(threshold_math::OPERATORS);
    all.extend_from_slice(filters::OPERATORS);
    all.extend_from_slice(morphology::OPERATORS);
    all.extend_from_slice(geometry_calib::OPERATORS);
    all.extend_from_slice(analysis::OPERATORS);
    all.extend_from_slice(metrology::OPERATORS);
    all.extend_from_slice(cloud::OPERATORS);
    all.extend_from_slice(stats::OPERATORS);
    all.extend_from_slice(control::OPERATORS);
    all.extend_from_slice(comm::OPERATORS);
    all
}

pub(super) fn input_image<'a>(
    inputs: &'a [&'a Payload],
    index: usize,
) -> Result<&'a Image, String> {
    inputs
        .get(index)
        .and_then(|p| p.as_image())
        .map(Arc::as_ref)
        .ok_or_else(|| format!("input {index} is not an image"))
}

pub(super) fn input_image_arc<'a>(
    inputs: &'a [&'a Payload],
    index: usize,
) -> Result<&'a Arc<Image>, String> {
    inputs
        .get(index)
        .and_then(|p| p.as_image())
        .ok_or_else(|| format!("input {index} is not an image"))
}

pub(super) fn input_cloud<'a>(
    inputs: &'a [&'a Payload],
    index: usize,
) -> Result<&'a PointCloud, String> {
    inputs
        .get(index)
        .and_then(|p| p.as_point_cloud())
        .map(Arc::as_ref)
        .ok_or_else(|| format!("input {index} is not a point cloud"))
}

pub(super) fn input_metrics<'a>(
    inputs: &'a [&'a Payload],
    index: usize,
) -> Result<&'a Metrics, String> {
    inputs
        .get(index)
        .and_then(|p| p.as_metrics())
        .map(Arc::as_ref)
        .ok_or_else(|| format!("input {index} is not a Metrics payload"))
}

pub(super) fn metric_as_f64(v: &MetricValue) -> Option<f64> {
    match v {
        MetricValue::Float(x) => Some(*x),
        MetricValue::Int(x) => Some(*x as f64),
        MetricValue::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        MetricValue::Text(_) => None,
    }
}

pub(super) fn required_metric_f64(metrics: &Metrics, key: &str) -> Result<f64, String> {
    let raw = metrics
        .get(key)
        .ok_or_else(|| format!("input metrics missing required key \"{key}\""))?;
    metric_as_f64(raw).ok_or_else(|| format!("metric \"{key}\" is not numeric: {raw}"))
}

pub(super) fn parse_sample_type(name: &str) -> SampleType {
    match name {
        "u8" => SampleType::U8,
        "u16" => SampleType::U16,
        "u32" => SampleType::U32,
        "i8" => SampleType::I8,
        "i16" => SampleType::I16,
        "i32" => SampleType::I32,
        "f32" => SampleType::F32,
        _ => SampleType::F64,
    }
}

#[cfg(test)]
mod tests {
    use crate::{Executor, MetricValue, NodeStatus, ParamValue, Workflow};

    #[test]
    fn newly_exposed_2d_and_3d_operators_wire_and_run_cleanly() {
        let mut wf = Workflow::new();
        let src = wf.add_node("source.random", [0.0, 0.0]).unwrap();
        wf.set_param(src, "width", ParamValue::Int(16)).unwrap();
        wf.set_param(src, "height", ParamValue::Int(16)).unwrap();
        wf.set_param(src, "channels", ParamValue::Int(4)).unwrap();

        let split = wf.add_node("color.split_rgba", [200.0, 0.0]).unwrap();
        let merge = wf.add_node("color.merge_rgba", [400.0, 0.0]).unwrap();
        let affine = wf.add_node("geom.affine", [600.0, 0.0]).unwrap();
        wf.connect(src, split, 0).unwrap();
        for p in 0..4 {
            wf.connect_ports(split, p, merge, p).unwrap();
        }
        wf.connect(merge, affine, 0).unwrap();

        let cloud = wf.add_node("source.cloud_synthetic", [0.0, 200.0]).unwrap();
        wf.set_param(cloud, "shape", ParamValue::Text("plane".into()))
            .unwrap();
        wf.set_param(cloud, "count", ParamValue::Int(200)).unwrap();
        let plane = wf.add_node("cloud.fit_plane", [200.0, 200.0]).unwrap();
        let dist = wf
            .add_node("cloud.distance_to_fitted_plane", [400.0, 200.0])
            .unwrap();
        wf.connect(cloud, plane, 0).unwrap();
        wf.connect(cloud, dist, 0).unwrap();
        wf.connect_ports(plane, 2, dist, 1).unwrap();

        let report = Executor::new().run(&wf);
        for id in [src, split, merge, affine, cloud, plane, dist] {
            assert_eq!(report.nodes[&id].status, NodeStatus::Done);
        }
        let img = report.nodes[&affine].image().unwrap();
        assert_eq!((img.width(), img.height(), img.channels()), (16, 16, 4));
        assert!(crate::operator::operator("calib.calibrate_camera").is_some());
        assert!(crate::operator::operator("geom.undistort_calibrated").is_some());
        assert!(crate::operator::operator("export.image").is_some());
    }

    #[test]
    fn ransac_operators_expose_fit_metrics_and_partitioned_clouds() {
        let mut wf = Workflow::new();
        let plane_source = wf.add_node("source.cloud_synthetic", [0.0, 0.0]).unwrap();
        wf.set_param(plane_source, "shape", ParamValue::Text("plane".into()))
            .unwrap();
        wf.set_param(plane_source, "count", ParamValue::Int(200))
            .unwrap();
        wf.set_param(plane_source, "noise_std", ParamValue::Float(0.0))
            .unwrap();
        let plane = wf.add_node("cloud.fit_plane", [200.0, 0.0]).unwrap();
        wf.connect(plane_source, plane, 0).unwrap();

        let sphere_source = wf.add_node("source.cloud_synthetic", [0.0, 200.0]).unwrap();
        wf.set_param(sphere_source, "shape", ParamValue::Text("sphere".into()))
            .unwrap();
        wf.set_param(sphere_source, "count", ParamValue::Int(400))
            .unwrap();
        wf.set_param(sphere_source, "noise_std", ParamValue::Float(0.0))
            .unwrap();
        let sphere = wf.add_node("cloud.fit_sphere", [200.0, 200.0]).unwrap();
        wf.connect(sphere_source, sphere, 0).unwrap();

        let report = Executor::new().run(&wf);
        assert!(!report.errored());

        for source in [plane_source, sphere_source] {
            let source_cloud = report.nodes[&source]
                .output(0)
                .unwrap()
                .as_point_cloud()
                .unwrap();
            assert!(source_cloud.normals.is_none());
        }

        let plane_report = &report.nodes[&plane];
        assert_eq!(plane_report.outputs.len(), 3);
        assert_eq!(
            plane_report
                .output(0)
                .unwrap()
                .as_point_cloud()
                .unwrap()
                .len(),
            200
        );
        assert!(
            plane_report
                .output(1)
                .unwrap()
                .as_point_cloud()
                .unwrap()
                .is_empty()
        );
        let plane_model = plane_report.output(2).unwrap().as_metrics().unwrap();
        assert_eq!(
            plane_model.get("inlier_count"),
            Some(&MetricValue::Int(200))
        );
        assert_eq!(plane_model.get("outlier_count"), Some(&MetricValue::Int(0)));
        assert!(metric_float(plane_model, "nx").abs() < 1e-6);
        assert!(metric_float(plane_model, "ny").abs() < 1e-6);
        assert!((metric_float(plane_model, "nz").abs() - 1.0).abs() < 1e-6);
        assert!(metric_float(plane_model, "d").abs() < 1e-6);
        assert!(metric_float(plane_model, "rmse") < 1e-6);

        let sphere_report = &report.nodes[&sphere];
        assert_eq!(sphere_report.outputs.len(), 3);
        assert_eq!(
            sphere_report
                .output(0)
                .unwrap()
                .as_point_cloud()
                .unwrap()
                .len(),
            400
        );
        assert!(
            sphere_report
                .output(1)
                .unwrap()
                .as_point_cloud()
                .unwrap()
                .is_empty()
        );
        let sphere_model = sphere_report.output(2).unwrap().as_metrics().unwrap();
        assert_eq!(
            sphere_model.get("inlier_count"),
            Some(&MetricValue::Int(400))
        );
        assert_eq!(
            sphere_model.get("outlier_count"),
            Some(&MetricValue::Int(0))
        );
        assert!(metric_float(sphere_model, "cx").abs() < 1e-5);
        assert!(metric_float(sphere_model, "cy").abs() < 1e-5);
        assert!(metric_float(sphere_model, "cz").abs() < 1e-5);
        assert!((metric_float(sphere_model, "radius") - 5.0).abs() < 1e-5);
        assert!(metric_float(sphere_model, "rmse") < 1e-5);
    }

    #[test]
    fn coordinate_alignment_and_metrology_operators_run_end_to_end() {
        let mut wf = Workflow::new();
        let src = wf.add_node("source.random", [0.0, 0.0]).unwrap();
        wf.set_param(src, "width", ParamValue::Int(64)).unwrap();
        wf.set_param(src, "height", ParamValue::Int(64)).unwrap();
        wf.set_param(src, "channels", ParamValue::Int(1)).unwrap();

        let thresh = wf.add_node("threshold.otsu", [150.0, 0.0]).unwrap();
        let blobs = wf.add_node("analysis.blobs", [300.0, 0.0]).unwrap();
        wf.set_param(blobs, "min_area", ParamValue::Int(1)).unwrap();
        let align = wf.add_node("geom.align", [450.0, 0.0]).unwrap();
        let caliper = wf.add_node("measure.caliper", [600.0, 0.0]).unwrap();
        wf.set_param(caliper, "cx", ParamValue::Float(32.0))
            .unwrap();
        wf.set_param(caliper, "cy", ParamValue::Float(32.0))
            .unwrap();
        wf.set_param(caliper, "length", ParamValue::Float(40.0))
            .unwrap();
        wf.set_param(caliper, "min_contrast", ParamValue::Float(1.0))
            .unwrap();

        let contours = wf.add_node("analysis.contours", [300.0, 150.0]).unwrap();
        let fit_line = wf.add_node("measure.fit_line", [450.0, 150.0]).unwrap();
        let fit_circle = wf.add_node("measure.fit_circle", [450.0, 260.0]).unwrap();
        let dist = wf.add_node("measure.distance", [600.0, 200.0]).unwrap();

        wf.connect(src, thresh, 0).unwrap();
        wf.connect_ports(thresh, 0, blobs, 0).unwrap();
        wf.connect(src, align, 0).unwrap();
        wf.connect_ports(blobs, 0, align, 1).unwrap();
        wf.connect_ports(align, 0, caliper, 0).unwrap();

        wf.connect_ports(thresh, 0, contours, 0).unwrap();
        wf.connect_ports(contours, 0, fit_line, 0).unwrap();
        wf.connect_ports(contours, 0, fit_circle, 0).unwrap();
        wf.connect_ports(fit_line, 0, dist, 0).unwrap();
        wf.connect_ports(fit_circle, 0, dist, 1).unwrap();

        let report = Executor::new().run(&wf);
        assert!(!report.errored());
        for id in [
            src, thresh, blobs, align, caliper, contours, fit_line, fit_circle, dist,
        ] {
            assert_eq!(report.nodes[&id].status, NodeStatus::Done);
        }
        let transform = report.nodes[&align]
            .output(1)
            .unwrap()
            .as_metrics()
            .unwrap();
        assert_eq!(transform.get("aligned"), Some(&MetricValue::Bool(true)));
        let dist_metrics = report.nodes[&dist].output(0).unwrap().as_metrics().unwrap();
        assert!(dist_metrics.get("distance").is_some());
        assert!(dist_metrics.get("perpendicular_distance").is_some());
    }

    #[test]
    fn conditional_branch_skips_inactive_path_and_merge_rejoins() {
        let mut wf = Workflow::new();
        let src = wf.add_node("source.random", [0.0, 0.0]).unwrap();
        wf.set_param(src, "width", ParamValue::Int(16)).unwrap();
        wf.set_param(src, "height", ParamValue::Int(16)).unwrap();
        let stats = wf.add_node("stats.image", [150.0, 0.0]).unwrap();
        let cond = wf.add_node("control.condition", [300.0, 0.0]).unwrap();
        wf.set_param(cond, "metric", ParamValue::Text("width".into()))
            .unwrap();
        wf.set_param(cond, "op", ParamValue::Text("==".into()))
            .unwrap();
        wf.set_param(cond, "threshold", ParamValue::Float(16.0))
            .unwrap();

        let branch = wf.add_node("control.branch", [450.0, 0.0]).unwrap();
        let on_true_op = wf.add_node("image.invert", [600.0, -80.0]).unwrap();
        let on_false_op = wf.add_node("filter.mean", [600.0, 80.0]).unwrap();
        let merge = wf.add_node("control.merge", [750.0, 0.0]).unwrap();

        wf.connect(src, stats, 0).unwrap();
        wf.connect(stats, cond, 0).unwrap();
        wf.connect(cond, branch, 0).unwrap();
        wf.connect(src, branch, 1).unwrap();
        wf.connect_ports(branch, 0, on_true_op, 0).unwrap();
        wf.connect_ports(branch, 1, on_false_op, 0).unwrap();
        wf.connect_ports(on_true_op, 0, merge, 0).unwrap();
        wf.connect_ports(on_false_op, 0, merge, 1).unwrap();

        let report = Executor::new().run(&wf);
        assert!(!report.errored());
        assert_eq!(report.nodes[&on_true_op].status, NodeStatus::Done);
        assert_eq!(report.nodes[&on_false_op].status, NodeStatus::Skipped);
        assert_eq!(report.nodes[&merge].status, NodeStatus::Done);
        assert!(report.nodes[&merge].image().is_some());
    }

    #[test]
    fn for_each_and_repeat_loops_iterate_body_and_collect_results() {
        let mut wf = Workflow::new();
        let src = wf.add_node("source.random", [0.0, 0.0]).unwrap();
        wf.set_param(src, "width", ParamValue::Int(24)).unwrap();
        wf.set_param(src, "height", ParamValue::Int(24)).unwrap();
        wf.set_param(src, "channels", ParamValue::Int(1)).unwrap();

        // Repeat loop: 4 iterations
        let repeat = wf.add_node("control.repeat", [150.0, 0.0]).unwrap();
        wf.set_param(repeat, "count", ParamValue::Int(4)).unwrap();
        let cond = wf.add_node("control.condition", [300.0, 0.0]).unwrap();
        wf.set_param(cond, "metric", ParamValue::Text("index".into()))
            .unwrap();
        wf.set_param(cond, "op", ParamValue::Text("<".into()))
            .unwrap();
        wf.set_param(cond, "threshold", ParamValue::Float(3.0))
            .unwrap();
        let loop_end = wf.add_node("control.loop_end", [450.0, 0.0]).unwrap();

        wf.connect(src, repeat, 0).unwrap();
        wf.connect_ports(repeat, 1, cond, 0).unwrap();
        wf.connect(cond, loop_end, 0).unwrap();

        // For-each loop over blobs -> align each blob -> stats.image -> loop_end
        let thresh = wf.add_node("threshold.otsu", [150.0, 200.0]).unwrap();
        let blobs = wf.add_node("analysis.blobs", [300.0, 200.0]).unwrap();
        wf.set_param(blobs, "min_area", ParamValue::Int(1)).unwrap();
        let for_each = wf.add_node("control.for_each", [450.0, 200.0]).unwrap();
        wf.set_param(for_each, "max_iterations", ParamValue::Int(3))
            .unwrap();
        let align = wf.add_node("geom.align", [600.0, 200.0]).unwrap();
        let end_blobs = wf.add_node("control.loop_end", [750.0, 200.0]).unwrap();
        wf.set_param(end_blobs, "pass_metric", ParamValue::Text("aligned".into()))
            .unwrap();

        wf.connect(src, thresh, 0).unwrap();
        wf.connect_ports(thresh, 0, blobs, 0).unwrap();
        wf.connect(src, for_each, 0).unwrap();
        wf.connect_ports(blobs, 0, for_each, 1).unwrap();
        wf.connect_ports(for_each, 0, align, 0).unwrap();
        wf.connect_ports(for_each, 1, align, 1).unwrap();
        wf.connect_ports(align, 1, end_blobs, 0).unwrap();

        let report = Executor::new().run(&wf);
        assert!(!report.errored());

        let rep_table = report.nodes[&loop_end]
            .output(0)
            .unwrap()
            .as_table()
            .unwrap();
        let rep_summary = report.nodes[&loop_end]
            .output(1)
            .unwrap()
            .as_metrics()
            .unwrap();
        assert_eq!(rep_table.rows().len(), 4);
        assert_eq!(rep_summary.get("iterations"), Some(&MetricValue::Int(4)));
        assert_eq!(rep_summary.get("pass_count"), Some(&MetricValue::Int(3)));
        assert_eq!(rep_summary.get("fail_count"), Some(&MetricValue::Int(1)));
        assert_eq!(
            rep_summary.get("all_passed"),
            Some(&MetricValue::Bool(false))
        );

        let blob_table = report.nodes[&end_blobs]
            .output(0)
            .unwrap()
            .as_table()
            .unwrap();
        let blob_summary = report.nodes[&end_blobs]
            .output(1)
            .unwrap()
            .as_metrics()
            .unwrap();
        assert!(!blob_table.rows().is_empty());
        assert!(blob_table.rows().len() <= 3);
        assert_eq!(
            blob_summary.get("all_passed"),
            Some(&MetricValue::Bool(true))
        );
    }

    #[test]
    fn every_operator_has_a_chinese_title_and_description() {
        for operator in crate::operator::operators() {
            assert!(
                !operator.title.chinese.is_empty(),
                "operator {} has an empty title",
                operator.id
            );
            assert!(
                !operator.title.chinese.contains(['(', ')', '（', '）']),
                "operator {} Chinese title must not contain parentheses: {}",
                operator.id,
                operator.title.chinese,
            );
            assert!(
                !operator.description.chinese.is_empty(),
                "operator {} has an empty description",
                operator.id
            );
        }
    }

    #[test]
    fn every_parameter_label_and_description_is_translated() {
        for operator in crate::operator::operators() {
            for parameter in operator.params {
                assert!(
                    !parameter.label.chinese.is_empty(),
                    "parameter {}.{} has no translated label for {}",
                    operator.id,
                    parameter.name,
                    parameter.label.english
                );
                assert!(
                    !parameter.description.chinese.is_empty(),
                    "parameter {}.{} has no translated description",
                    operator.id,
                    parameter.name
                );
            }
        }
    }

    #[test]
    fn every_choice_option_has_a_chinese_label() {
        for operator in crate::operator::operators() {
            for parameter in operator.params {
                if let crate::ParamKind::Choice(options, _) = parameter.kind {
                    for option in options {
                        assert!(
                            !option.label.chinese.is_empty(),
                            "choice {}.{} option {} has no Chinese display name",
                            operator.id,
                            parameter.name,
                            option.id
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_port_has_a_localized_label() {
        for operator in crate::operator::operators() {
            for port in operator.inputs.iter().chain(operator.outputs) {
                assert!(
                    !port.label.english.is_empty() && !port.label.chinese.is_empty(),
                    "port {}.{} has no localized display name",
                    operator.id,
                    port.name
                );
            }
        }
    }

    fn metric_float(metrics: &crate::Metrics, name: &str) -> f64 {
        match metrics.get(name) {
            Some(MetricValue::Float(value)) => *value,
            value => panic!("metric {name} was not a float: {value:?}"),
        }
    }
}
