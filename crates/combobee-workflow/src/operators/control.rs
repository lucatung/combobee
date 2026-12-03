//! Logical control operators: conditions, boolean gates, conditional branching/merging, and
//! bounded loops (`for_each`, `repeat`, `loop_end`).

use std::sync::Arc;

use crate::data::{MetricValue, Metrics, Payload, PortDef, PortType};
use crate::engine::read_bool_metric;
use crate::operator::{Behavior, Category, Operator, OptionDef, ParamDef, ParamKind, Params};
use combobee_utils::lt;

use super::{METRICS_OUT, TABLE_AND_METRICS_OUT, input_metrics, metric_as_f64};

const CONDITION_OPS: [OptionDef; 8] = [
    OptionDef::new("is_true", "为真"),
    OptionDef::new("is_false", "为假"),
    OptionDef::same("=="),
    OptionDef::same("!="),
    OptionDef::same(">"),
    OptionDef::same(">="),
    OptionDef::same("<"),
    OptionDef::same("<="),
];
const LOGIC_OPS: [OptionDef; 5] = [
    OptionDef::new("and", "与"),
    OptionDef::new("or", "或"),
    OptionDef::new("xor", "异或"),
    OptionDef::new("nand", "与非"),
    OptionDef::new("nor", "或非"),
];

const METRICS_IN: [PortDef; 1] = [PortDef::new(
    "metrics",
    "Metrics",
    "指标",
    PortType::Metrics,
)];
const TWO_METRICS_IN: [PortDef; 2] = [
    PortDef::new("a", "A", "A", PortType::Metrics),
    PortDef::new("b", "B", "B", PortType::Metrics),
];
const IF_SELECT_IN: [PortDef; 3] = [
    PortDef::new("condition", "Condition", "条件", PortType::Metrics),
    PortDef::new("if_true", "If true", "为真时", PortType::Any),
    PortDef::new("if_false", "If false", "为假时", PortType::Any),
];
const ANY_OUT: [PortDef; 1] = [PortDef::new("output", "Output", "输出", PortType::Any)];
const BRANCH_IN: [PortDef; 2] = [
    PortDef::new("condition", "Condition", "条件", PortType::Metrics),
    PortDef::new("data", "Data", "数据", PortType::Any),
];
const BRANCH_OUT: [PortDef; 2] = [
    PortDef::new("on_true", "On true", "真分支", PortType::Any),
    PortDef::new("on_false", "On false", "假分支", PortType::Any),
];
const MERGE_IN: [PortDef; 2] = [
    PortDef::new("a", "A", "A", PortType::Any),
    PortDef::new("b", "B", "B", PortType::Any),
];
const FOR_EACH_IN: [PortDef; 2] = [
    PortDef::new("data", "Data", "数据", PortType::Any),
    PortDef::new("table", "Table", "表格", PortType::Table),
];
const REPEAT_IN: [PortDef; 1] = [PortDef::new("data", "Data", "数据", PortType::Any)];
const LOOP_START_OUT: [PortDef; 2] = [
    PortDef::new("data", "Data", "数据", PortType::Any),
    PortDef::new("item", "Item", "当前项", PortType::Metrics),
];
const LOOP_END_IN: [PortDef; 1] = [PortDef::new("item", "Item", "当前项", PortType::Metrics)];

pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "control.condition",
        title: lt!("Condition", "条件判断"),
        category: Category::Control,
        description: lt!(
            "Evaluates a comparison or boolean test on a named metric and outputs a boolean condition.",
            "对指定指标执行比较或布尔谓词判断，输出布尔条件结果。"
        ),
        inputs: &METRICS_IN,
        outputs: &METRICS_OUT,
        params: &[
            ParamDef {
                name: "metric",
                label: lt!("Metric", "指标"),
                description: lt!("Name of the metric key to test.", "要测试的指标键名。"),
                kind: ParamKind::Text("passed"),
            },
            ParamDef {
                name: "op",
                label: lt!("Operator", "运算符"),
                description: lt!("Comparison or boolean predicate.", "比较或布尔判断条件。"),
                kind: ParamKind::Choice(&CONDITION_OPS, "is_true"),
            },
            ParamDef {
                name: "threshold",
                label: lt!("Threshold", "阈值"),
                description: lt!(
                    "Numeric threshold used by ==, !=, >, >=, <, <=.",
                    "用于 ==、!=、>、>=、<、<= 的数值阈值。"
                ),
                kind: ParamKind::Float {
                    min: -1e12,
                    max: 1e12,
                    default: 0.0,
                },
            },
        ],
        behavior: Behavior::Transform(run_condition),
    },
    Operator {
        id: "control.logic",
        title: lt!("Logic gate", "逻辑门"),
        category: Category::Control,
        description: lt!(
            "Combines two boolean condition Metrics with AND, OR, XOR, NAND, or NOR.",
            "使用 AND、OR、XOR、NAND 或 NOR 组合两个布尔条件指标。"
        ),
        inputs: &TWO_METRICS_IN,
        outputs: &METRICS_OUT,
        params: &[
            ParamDef {
                name: "op",
                label: lt!("Gate", "逻辑门"),
                description: lt!("Boolean logic operation.", "布尔逻辑运算。"),
                kind: ParamKind::Choice(&LOGIC_OPS, "and"),
            },
            ParamDef {
                name: "metric_a",
                label: lt!("Metric A", "指标 A"),
                description: lt!(
                    "Boolean key to read from input a (falls back to passed/aligned).",
                    "从输入 a 读取的布尔键名（缺省时回退到 passed/aligned）。"
                ),
                kind: ParamKind::Text("condition"),
            },
            ParamDef {
                name: "metric_b",
                label: lt!("Metric B", "指标 B"),
                description: lt!(
                    "Boolean key to read from input b (falls back to passed/aligned).",
                    "从输入 b 读取的布尔键名（缺省时回退到 passed/aligned）。"
                ),
                kind: ParamKind::Text("condition"),
            },
        ],
        behavior: Behavior::Transform(run_logic),
    },
    Operator {
        id: "control.if_select",
        title: lt!("If select", "条件选择"),
        category: Category::Control,
        description: lt!(
            "Selects either if_true or if_false based on a boolean condition Metrics payload.",
            "根据布尔条件指标在 if_true 与 if_false 两个输入之间选择输出。"
        ),
        inputs: &IF_SELECT_IN,
        outputs: &ANY_OUT,
        params: &[ParamDef {
            name: "metric",
            label: lt!("Metric", "指标"),
            description: lt!(
                "Boolean key to read from condition (falls back to passed/aligned).",
                "从条件输入读取的布尔键名（缺省时回退到 passed/aligned）。"
            ),
            kind: ParamKind::Text("condition"),
        }],
        behavior: Behavior::Transform(run_if_select),
    },
    Operator {
        id: "control.branch",
        title: lt!("Conditional branch", "条件分支"),
        category: Category::Control,
        description: lt!(
            "Routes data to on_true or on_false; nodes connected to the inactive port are skipped without error.",
            "按条件将数据路由到 on_true 或 on_false；未激活分支上的下游节点会被跳过而不报错。"
        ),
        inputs: &BRANCH_IN,
        outputs: &BRANCH_OUT,
        params: &[ParamDef {
            name: "metric",
            label: lt!("Metric", "指标"),
            description: lt!(
                "Boolean key to read from condition (falls back to passed/aligned).",
                "从条件输入读取的布尔键名（缺省时回退到 passed/aligned）。"
            ),
            kind: ParamKind::Text("condition"),
        }],
        behavior: Behavior::Branch,
    },
    Operator {
        id: "control.merge",
        title: lt!("Merge branches", "分支合并"),
        category: Category::Control,
        description: lt!(
            "Rejoins two conditional branches by forwarding whichever input is active (not skipped).",
            "合并两条条件分支，转发处于激活状态（未被跳过）的输入。"
        ),
        inputs: &MERGE_IN,
        outputs: &ANY_OUT,
        params: &[],
        behavior: Behavior::Merge,
    },
    Operator {
        id: "control.for_each",
        title: lt!("For-each loop", "遍历循环"),
        category: Category::Control,
        description: lt!(
            "Iterates a downstream loop body (closed by control.loop_end) once per row of an input Table.",
            "按输入表格的每一行迭代执行下游循环体（由 control.loop_end 结束）。"
        ),
        inputs: &FOR_EACH_IN,
        outputs: &LOOP_START_OUT,
        params: &[ParamDef {
            name: "max_iterations",
            label: lt!("Max iterations", "最大迭代次数"),
            description: lt!(
                "Safety cap on the number of table rows iterated.",
                "遍历表格行数的安全上限。"
            ),
            kind: ParamKind::Int {
                min: 1,
                max: 10_000,
                default: 1000,
            },
        }],
        behavior: Behavior::LoopForEach,
    },
    Operator {
        id: "control.repeat",
        title: lt!("Repeat loop", "定次循环"),
        category: Category::Control,
        description: lt!(
            "Repeats a downstream loop body (closed by control.loop_end) a fixed number of times.",
            "按固定次数重复执行下游循环体（由 control.loop_end 结束）。"
        ),
        inputs: &REPEAT_IN,
        outputs: &LOOP_START_OUT,
        params: &[ParamDef {
            name: "count",
            label: lt!("Count", "次数"),
            description: lt!(
                "Number of loop iterations to execute.",
                "要执行的循环迭代次数。"
            ),
            kind: ParamKind::Int {
                min: 0,
                max: 10_000,
                default: 5,
            },
        }],
        behavior: Behavior::LoopRepeat,
    },
    Operator {
        id: "control.loop_end",
        title: lt!("Loop end", "循环结束"),
        category: Category::Control,
        description: lt!(
            "Closes a control.for_each or control.repeat loop, collecting each iteration's Metrics into a Table and summary.",
            "结束 control.for_each 或 control.repeat 循环，将每次迭代的指标汇总为表格与摘要。"
        ),
        inputs: &LOOP_END_IN,
        outputs: &TABLE_AND_METRICS_OUT,
        params: &[ParamDef {
            name: "pass_metric",
            label: lt!("Pass metric", "通过指标"),
            description: lt!(
                "Optional boolean metric key counted in pass_count / fail_count / all_passed.",
                "可选的布尔指标键名，用于统计 pass_count / fail_count / all_passed。"
            ),
            kind: ParamKind::Text("passed"),
        }],
        behavior: Behavior::LoopEnd,
    },
];

fn run_condition(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let metrics = input_metrics(inputs, 0)?;
    let key = params.text("metric").trim();
    let op = params.text("op");
    let threshold = params.float("threshold");

    let (result, numeric_value) = match op {
        "is_true" => (read_bool_metric(metrics, key)?, None),
        "is_false" => (!read_bool_metric(metrics, key)?, None),
        _ => {
            let raw = metrics
                .get(key)
                .ok_or_else(|| format!("input metrics missing key \"{key}\""))?;
            let val = metric_as_f64(raw)
                .ok_or_else(|| format!("metric \"{key}\" is not numeric: {raw}"))?;
            let passed = match op {
                "==" => (val - threshold).abs() <= 1e-12,
                "!=" => (val - threshold).abs() > 1e-12,
                ">" => val > threshold,
                ">=" => val >= threshold,
                "<" => val < threshold,
                "<=" => val <= threshold,
                _ => unreachable!("validated choice"),
            };
            (passed, Some(val))
        }
    };

    let mut out = Metrics::new();
    out.insert("condition", MetricValue::Bool(result));
    out.insert("passed", MetricValue::Bool(result));
    out.insert("metric", MetricValue::Text(key.to_owned()));
    out.insert("op", MetricValue::Text(op.to_owned()));
    if let Some(v) = numeric_value {
        out.insert("value", MetricValue::Float(v));
        out.insert("threshold", MetricValue::Float(threshold));
    }
    Ok(vec![Payload::Metrics(Arc::new(out))])
}

fn run_logic(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let a = read_bool_metric(input_metrics(inputs, 0)?, params.text("metric_a"))?;
    let b = read_bool_metric(input_metrics(inputs, 1)?, params.text("metric_b"))?;
    let res = match params.text("op") {
        "and" => a && b,
        "or" => a || b,
        "xor" => a ^ b,
        "nand" => !(a && b),
        "nor" => !(a || b),
        _ => unreachable!("validated choice"),
    };
    let mut out = Metrics::new();
    out.insert("condition", MetricValue::Bool(res));
    out.insert("passed", MetricValue::Bool(res));
    out.insert("a", MetricValue::Bool(a));
    out.insert("b", MetricValue::Bool(b));
    Ok(vec![Payload::Metrics(Arc::new(out))])
}

fn run_if_select(params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
    let cond = read_bool_metric(input_metrics(inputs, 0)?, params.text("metric"))?;
    let chosen = if cond { inputs[1] } else { inputs[2] };
    Ok(vec![chosen.clone()])
}
