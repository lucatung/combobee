//! Statistics, inspection tolerance judgment, and CSV / JSON report writer nodes.

use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use combobee_utils::i18n::LocalizedText;
use std::time::{SystemTime, UNIX_EPOCH};

use combobee_vision::preview;
use serde_json::json;

use crate::data::{MetricValue, Metrics, Payload, PortDef, PortType};
use crate::operator::{
    Behavior, Category, Operator, OptionDef, ParamDef, ParamKind, Params, PathKind,
};

use super::{
    ANY_IN, CLOUD_IN, IMAGE_IN, METRICS_OUT, input_cloud, input_image, input_metrics, metric_as_f64,
};

const JSON_MODES: [OptionDef; 2] = [
    OptionDef::new("pretty", "格式化 JSON"),
    OptionDef::new("jsonl", "JSONL"),
];

const TABLE_IN: [PortDef; 1] = [PortDef::new("table", "Table", "表格", PortType::Table)];
const METRICS_IN: [PortDef; 1] = [PortDef::new(
    "metrics",
    "Metrics",
    "指标",
    PortType::Metrics,
)];

pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "stats.image",
        title: LocalizedText::new("Image statistics", "图像统计"),
        category: Category::Statistics,
        description: LocalizedText::new(
            "Computes per-channel min, max, mean, std dev, and percentiles (p05, p50, p95).",
            "计算每个通道的最小值、最大值、均值、标准差和百分位数（p05、p50、p95）。",
        ),
        inputs: &IMAGE_IN,
        outputs: &METRICS_OUT,
        params: &[],
        behavior: Behavior::Transform(run_stats_image),
    },
    Operator {
        id: "stats.table",
        title: LocalizedText::new("Table statistics", "表格统计"),
        category: Category::Statistics,
        description: LocalizedText::new(
            "Aggregates a numeric column of a table (count, sum, min, max, mean, std, median).",
            "聚合表格的一个数值列（计数、求和、最小值、最大值、均值、标准差、中位数）。",
        ),
        inputs: &TABLE_IN,
        outputs: &METRICS_OUT,
        params: &[ParamDef {
            name: "column",
            label: LocalizedText::new("Column", "列"),
            description: LocalizedText::new(
                "Column name to summarize (leave empty for the first numeric column).",
                "要汇总的列名；留空时使用第一数值列。",
            ),
            kind: ParamKind::Text(""),
        }],
        behavior: Behavior::Transform(run_stats_table),
    },
    Operator {
        id: "stats.point_cloud",
        title: LocalizedText::new("Point cloud statistics", "点云统计"),
        category: Category::Statistics,
        description: LocalizedText::new(
            "Computes point count, AABB extents, centroid, and intensity/deviation statistics.",
            "计算点数、AABB 范围、质心以及强度/偏差统计。",
        ),
        inputs: &CLOUD_IN,
        outputs: &METRICS_OUT,
        params: &[],
        behavior: Behavior::Transform(run_stats_point_cloud),
    },
    Operator {
        id: "inspect.threshold_check",
        title: LocalizedText::new("Tolerance check", "公差判定"),
        category: Category::Statistics,
        description: LocalizedText::new(
            "Evaluates a named metric against [min, max] limits and outputs OK/NG judgment.",
            "按 [min, max] 限值评估指定指标，输出 OK/NG 判定。",
        ),
        inputs: &METRICS_IN,
        outputs: &METRICS_OUT,
        params: &[
            ParamDef {
                name: "metric",
                label: LocalizedText::new("Metric", "指标"),
                description: LocalizedText::new(
                    "Name of the metric key to evaluate.",
                    "要评估的指标键名。",
                ),
                kind: ParamKind::Text("mean"),
            },
            ParamDef {
                name: "min_limit",
                label: LocalizedText::new("Min limit", "最小限值"),
                description: LocalizedText::new(
                    "Lower specification limit (inclusive).",
                    "规格下限（包含边界）。",
                ),
                kind: ParamKind::Float {
                    min: -1e12,
                    max: 1e12,
                    default: 0.0,
                },
            },
            ParamDef {
                name: "max_limit",
                label: LocalizedText::new("Max limit", "最大限值"),
                description: LocalizedText::new(
                    "Upper specification limit (inclusive).",
                    "规格上限（包含边界）。",
                ),
                kind: ParamKind::Float {
                    min: -1e12,
                    max: 1e12,
                    default: 100.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_threshold_check),
    },
    Operator {
        id: "report.csv_writer",
        title: LocalizedText::new("CSV report writer", "CSV 报告写入"),
        category: Category::Statistics,
        description: LocalizedText::new(
            "Writes upstream Metrics or Table rows to a CSV file (append or overwrite).",
            "将上游 Metrics 或 Table 行写入 CSV 文件（追加或覆盖）。",
        ),
        inputs: &ANY_IN,
        outputs: &[],
        params: &[
            ParamDef {
                name: "path",
                label: LocalizedText::new("Path", "路径"),
                description: LocalizedText::new(
                    "Destination CSV file path.",
                    "目标 CSV 文件路径。",
                ),
                kind: ParamKind::Path(PathKind::SaveFile),
            },
            ParamDef {
                name: "append",
                label: LocalizedText::new("Append", "追加"),
                description: LocalizedText::new(
                    "Append rows to an existing CSV file instead of overwriting.",
                    "向现有 CSV 文件追加数据行，而不是覆盖。",
                ),
                kind: ParamKind::Bool(true),
            },
            ParamDef {
                name: "include_timestamp",
                label: LocalizedText::new("Timestamp", "时间戳"),
                description: LocalizedText::new(
                    "Include a unix_ms timestamp column.",
                    "包含 unix_ms 时间戳列。",
                ),
                kind: ParamKind::Bool(true),
            },
        ],
        behavior: Behavior::Transform(run_csv_writer),
    },
    Operator {
        id: "report.json_writer",
        title: LocalizedText::new("JSON report writer", "JSON 报告写入"),
        category: Category::Statistics,
        description: LocalizedText::new(
            "Writes upstream Metrics or Table to a JSON file (atomic pretty JSON or JSONL log).",
            "将上游 Metrics 或 Table 写入 JSON 文件（原子覆盖的格式化 JSON 或 JSONL 日志）。",
        ),
        inputs: &ANY_IN,
        outputs: &[],
        params: &[
            ParamDef {
                name: "path",
                label: LocalizedText::new("Path", "路径"),
                description: LocalizedText::new(
                    "Destination JSON or JSONL file path.",
                    "目标 JSON 或 JSONL 文件路径。",
                ),
                kind: ParamKind::Path(PathKind::SaveFile),
            },
            ParamDef {
                name: "mode",
                label: LocalizedText::new("Mode", "模式"),
                description: LocalizedText::new(
                    "pretty (atomic overwrite) or jsonl (append one JSON object per line).",
                    "pretty 表示原子覆盖的格式化 JSON，jsonl 表示每行追加一个 JSON 对象。",
                ),
                kind: ParamKind::Choice(&JSON_MODES, "pretty"),
            },
            ParamDef {
                name: "include_timestamp",
                label: LocalizedText::new("Timestamp", "时间戳"),
                description: LocalizedText::new(
                    "Include a unix_ms timestamp field.",
                    "包含 unix_ms 时间戳字段。",
                ),
                kind: ParamKind::Bool(true),
            },
        ],
        behavior: Behavior::Transform(run_json_writer),
    },
];

fn run_stats_image(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let image = input_image(inputs, 0)?;
    let mut metrics = Metrics::new();
    metrics.insert("width", MetricValue::Int(image.width() as i64));
    metrics.insert("height", MetricValue::Int(image.height() as i64));
    metrics.insert("channels", MetricValue::Int(image.channels() as i64));
    metrics.insert(
        "sample_type",
        MetricValue::Text(format!("{:?}", image.sample_type()).to_lowercase()),
    );
    let stats = preview::statistics(image);
    let planes = image.channel_planes();
    for (c, (st, mut plane)) in stats.into_iter().zip(planes).enumerate() {
        plane.sort_unstable_by(f64::total_cmp);
        metrics.insert(format!("c{c}_min"), MetricValue::Float(st.min));
        metrics.insert(format!("c{c}_max"), MetricValue::Float(st.max));
        metrics.insert(format!("c{c}_mean"), MetricValue::Float(st.mean));
        metrics.insert(format!("c{c}_std"), MetricValue::Float(st.std_dev));
        metrics.insert(
            format!("c{c}_p05"),
            MetricValue::Float(percentile(&plane, 0.05)),
        );
        metrics.insert(
            format!("c{c}_p50"),
            MetricValue::Float(percentile(&plane, 0.50)),
        );
        metrics.insert(
            format!("c{c}_p95"),
            MetricValue::Float(percentile(&plane, 0.95)),
        );
    }
    Ok(vec![Payload::Metrics(Arc::new(metrics))])
}

fn run_stats_table(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let table = inputs
        .first()
        .and_then(|p| p.as_table())
        .ok_or_else(|| "input is not a table".to_owned())?;
    let mut metrics = Metrics::new();
    metrics.insert("row_count", MetricValue::Int(table.rows().len() as i64));
    metrics.insert(
        "column_count",
        MetricValue::Int(table.columns().len() as i64),
    );

    let requested = params.text("column").trim();
    let col_idx = if requested.is_empty() {
        (0..table.columns().len()).find(|&col| {
            table
                .rows()
                .iter()
                .any(|row| metric_as_f64(&row[col]).is_some())
        })
    } else {
        let Some(idx) = table.columns().iter().position(|c| c == requested) else {
            return Err(format!("table has no column \"{requested}\""));
        };
        Some(idx)
    };

    if let Some(idx) = col_idx {
        let mut vals: Vec<f64> = table
            .rows()
            .iter()
            .filter_map(|row| metric_as_f64(&row[idx]))
            .collect();
        metrics.insert("column", MetricValue::Text(table.columns()[idx].clone()));
        if !vals.is_empty() {
            vals.sort_unstable_by(f64::total_cmp);
            let sum: f64 = vals.iter().sum();
            let n = vals.len() as f64;
            let mean = sum / n;
            let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
            metrics.insert("sum", MetricValue::Float(sum));
            metrics.insert("min", MetricValue::Float(vals[0]));
            metrics.insert("max", MetricValue::Float(*vals.last().unwrap()));
            metrics.insert("mean", MetricValue::Float(mean));
            metrics.insert("std", MetricValue::Float(var.sqrt()));
            metrics.insert("p50", MetricValue::Float(percentile(&vals, 0.50)));
        }
    }
    Ok(vec![Payload::Metrics(Arc::new(metrics))])
}

fn run_stats_point_cloud(_: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let cloud = input_cloud(inputs, 0)?;
    let mut metrics = Metrics::new();
    metrics.insert("point_count", MetricValue::Int(cloud.len() as i64));
    if let Some(bounds) = cloud.bounds() {
        let ext = bounds.extents();
        metrics.insert("min_x", MetricValue::Float(bounds.min[0] as f64));
        metrics.insert("min_y", MetricValue::Float(bounds.min[1] as f64));
        metrics.insert("min_z", MetricValue::Float(bounds.min[2] as f64));
        metrics.insert("max_x", MetricValue::Float(bounds.max[0] as f64));
        metrics.insert("max_y", MetricValue::Float(bounds.max[1] as f64));
        metrics.insert("max_z", MetricValue::Float(bounds.max[2] as f64));
        metrics.insert("span_x", MetricValue::Float(ext[0] as f64));
        metrics.insert("span_y", MetricValue::Float(ext[1] as f64));
        metrics.insert("span_z", MetricValue::Float(ext[2] as f64));
    }
    if let Some(c) = cloud.centroid() {
        metrics.insert("centroid_x", MetricValue::Float(c[0] as f64));
        metrics.insert("centroid_y", MetricValue::Float(c[1] as f64));
        metrics.insert("centroid_z", MetricValue::Float(c[2] as f64));
    }
    if let Some(ints) = &cloud.intensities
        && !ints.is_empty()
    {
        let mut vals: Vec<f64> = ints.iter().map(|&v| v as f64).collect();
        vals.sort_unstable_by(f64::total_cmp);
        let n = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
        let rmse = (vals.iter().map(|&v| v * v).sum::<f64>() / n).sqrt();
        metrics.insert("intensity_min", MetricValue::Float(vals[0]));
        metrics.insert("intensity_max", MetricValue::Float(*vals.last().unwrap()));
        metrics.insert("intensity_mean", MetricValue::Float(mean));
        metrics.insert("intensity_std", MetricValue::Float(var.sqrt()));
        metrics.insert("intensity_rmse", MetricValue::Float(rmse));
        metrics.insert("intensity_p95", MetricValue::Float(percentile(&vals, 0.95)));
    }
    Ok(vec![Payload::Metrics(Arc::new(metrics))])
}

fn run_threshold_check(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let incoming = input_metrics(inputs, 0)?;
    let key = params.text("metric").trim();
    if key.is_empty() {
        return Err("specify the metric name to check".into());
    }
    let min_limit = params.float("min_limit");
    let max_limit = params.float("max_limit");
    if min_limit > max_limit {
        return Err("min_limit must be <= max_limit".into());
    }
    let raw = incoming
        .get(key)
        .ok_or_else(|| format!("metric \"{key}\" was not found in input"))?;
    let val =
        metric_as_f64(raw).ok_or_else(|| format!("metric \"{key}\" is not numeric: {raw}"))?;

    let pass = val >= min_limit && val <= max_limit;
    let margin = (val - min_limit).min(max_limit - val);

    let mut out = incoming.clone();
    out.insert("checked_metric", MetricValue::Text(key.to_owned()));
    out.insert("checked_value", MetricValue::Float(val));
    out.insert("min_limit", MetricValue::Float(min_limit));
    out.insert("max_limit", MetricValue::Float(max_limit));
    out.insert("margin", MetricValue::Float(margin));
    out.insert("pass", MetricValue::Bool(pass));
    out.insert(
        "verdict",
        MetricValue::Text(if pass { "OK" } else { "NG" }.into()),
    );
    Ok(vec![Payload::Metrics(Arc::new(out))])
}

fn run_csv_writer(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let path_str = params.text("path").trim();
    if path_str.is_empty() {
        return Err("choose an output CSV path".into());
    }
    let path = Path::new(path_str);
    let append = params.bool("append");
    let include_ts = params.bool("include_timestamp");
    let ts = unix_ms();

    let (headers, rows): (Vec<String>, Vec<Vec<String>>) = match inputs.first().copied() {
        Some(Payload::Metrics(metrics)) => {
            let mut h = Vec::new();
            let mut r = Vec::new();
            if include_ts {
                h.push("unix_ms".into());
                r.push(ts.to_string());
            }
            for (k, v) in metrics.iter() {
                h.push(k.to_owned());
                r.push(v.to_string());
            }
            (h, vec![r])
        }
        Some(Payload::Table(table)) => {
            let mut h = Vec::new();
            if include_ts {
                h.push("unix_ms".into());
            }
            h.extend(table.columns().iter().cloned());
            let mut rows = Vec::with_capacity(table.rows().len());
            for row in table.rows() {
                let mut r = Vec::with_capacity(h.len());
                if include_ts {
                    r.push(ts.to_string());
                }
                r.extend(row.iter().map(ToString::to_string));
                rows.push(r);
            }
            (h, rows)
        }
        _ => {
            return Err("CSV writer accepts Metrics or Table input".into());
        }
    };

    let write_header = !append || !path.exists() || fs::metadata(path).is_ok_and(|m| m.len() == 0);
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(path)
        .map_err(|e| e.to_string())?;

    if write_header {
        writeln!(file, "{}", csv_row(&headers)).map_err(|e| e.to_string())?;
    }
    for row in &rows {
        writeln!(file, "{}", csv_row(row)).map_err(|e| e.to_string())?;
    }
    Ok(Vec::new())
}

fn run_json_writer(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let path_str = params.text("path").trim();
    if path_str.is_empty() {
        return Err("choose an output JSON path".into());
    }
    let path = Path::new(path_str);
    let mode = params.text("mode");
    let include_ts = params.bool("include_timestamp");

    let mut value = match inputs.first().copied() {
        Some(Payload::Metrics(metrics)) => json!({
            "kind": "metrics",
            "metrics": metrics.as_ref(),
        }),
        Some(Payload::Table(table)) => json!({
            "kind": "table",
            "columns": table.columns(),
            "rows": table.rows(),
        }),
        _ => return Err("JSON writer accepts Metrics or Table input".into()),
    };
    if include_ts {
        value["unix_ms"] = json!(unix_ms());
    }

    if mode == "jsonl" {
        let line = serde_json::to_string(&value).map_err(|e| e.to_string())?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        writeln!(file, "{line}").map_err(|e| e.to_string())?;
    } else {
        let mut text = serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?;
        text.push('\n');
        let mut tmp = OsString::from(path.as_os_str());
        tmp.push(".tmp");
        let tmp_path = Path::new(&tmp);
        let res = fs::write(tmp_path, text).and_then(|()| fs::rename(tmp_path, path));
        if res.is_err() {
            let _ = fs::remove_file(tmp_path);
        }
        res.map_err(|e| e.to_string())?;
    }
    Ok(Vec::new())
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx]
}

fn csv_row(fields: &[String]) -> String {
    fields
        .iter()
        .map(|f| {
            if f.contains([',', '"', '\n', '\r']) {
                format!("\"{}\"", f.replace('"', "\"\""))
            } else {
                f.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Executor, NodeStatus, ParamValue, Workflow};

    #[test]
    fn image_stats_threshold_check_and_csv_json_writers_work_end_to_end() {
        let dir = std::env::temp_dir().join("combobee-stats-test");
        let _ = fs::create_dir_all(&dir);
        let csv_path = dir.join("report.csv");
        let json_path = dir.join("report.json");
        let _ = fs::remove_file(&csv_path);
        let _ = fs::remove_file(&json_path);

        let mut wf = Workflow::new();
        let src = wf.add_node("source.random", [0.0, 0.0]).unwrap();
        let stats = wf.add_node("stats.image", [200.0, 0.0]).unwrap();
        let check = wf
            .add_node("inspect.threshold_check", [400.0, 0.0])
            .unwrap();
        let csv = wf.add_node("report.csv_writer", [600.0, 0.0]).unwrap();
        let json = wf.add_node("report.json_writer", [600.0, 120.0]).unwrap();

        wf.set_param(src, "width", ParamValue::Int(16)).unwrap();
        wf.set_param(src, "height", ParamValue::Int(16)).unwrap();
        wf.set_param(check, "metric", ParamValue::Text("c0_mean".into()))
            .unwrap();
        wf.set_param(check, "min_limit", ParamValue::Float(0.0))
            .unwrap();
        wf.set_param(check, "max_limit", ParamValue::Float(255.0))
            .unwrap();
        wf.set_param(
            csv,
            "path",
            ParamValue::Text(csv_path.display().to_string()),
        )
        .unwrap();
        wf.set_param(
            json,
            "path",
            ParamValue::Text(json_path.display().to_string()),
        )
        .unwrap();

        wf.connect(src, stats, 0).unwrap();
        wf.connect(stats, check, 0).unwrap();
        wf.connect(check, csv, 0).unwrap();
        wf.connect(check, json, 0).unwrap();

        let report = Executor::new().run(&wf);
        for id in [src, stats, check, csv, json] {
            assert_eq!(report.nodes[&id].status, NodeStatus::Done);
        }
        let checked = report.nodes[&check]
            .output(0)
            .unwrap()
            .as_metrics()
            .unwrap();
        assert_eq!(
            checked.get("verdict"),
            Some(&MetricValue::Text("OK".into()))
        );
        assert!(csv_path.exists());
        assert!(json_path.exists());
        let csv_text = fs::read_to_string(&csv_path).unwrap();
        assert!(csv_text.contains("verdict"));
        assert!(csv_text.contains("OK"));
        let _ = fs::remove_dir_all(&dir);
    }
}
