//! The operator catalogue: every node type a workflow can contain.
//!
//! An [`Operator`] is a static description of a node type — identifier, typed ports, parameters,
//! and the code that runs it — and connections are type-checked against each port's
//! [`PortType`](crate::data::PortType).
//! A source wraps an [`ImageSource`] and keeps one open stream per node; a transform is a pure
//! function of its inputs and parameters; a stateful node keeps per-node state across live runs and
//! is recreated when its operator or parameters change.
//!
//! Parameters are checked when they are set (see [`ParamDef::validate`]), so running an operator
//! never meets a missing or mistyped parameter.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use combobee_vision::source::{ImageSource, SourceError};
use serde::{Deserialize, Serialize};

use super::data::{Payload, PortDef};
use super::operators::all_operators;

pub use combobee_utils::i18n::LocalizedText;

/// The group an operator belongs to, which the palette and the canvas use for ordering and color.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Category {
    InputOutput,
    Color,
    Filter,
    Threshold,
    Morphology,
    Geometry,
    Analysis,
    Convert,
    PointCloud,
    Statistics,
    Control,
    Communication,
}

impl Category {
    /// Every category, in palette order.
    pub const ALL: [Self; 12] = [
        Self::InputOutput,
        Self::Color,
        Self::Filter,
        Self::Threshold,
        Self::Morphology,
        Self::Geometry,
        Self::Analysis,
        Self::Convert,
        Self::PointCloud,
        Self::Statistics,
        Self::Control,
        Self::Communication,
    ];

    pub const fn title(self) -> LocalizedText {
        match self {
            Self::InputOutput => LocalizedText::new("Input & Output", "输入与输出"),
            Self::Color => LocalizedText::new("Color & Intensity", "颜色与亮度"),
            Self::Filter => LocalizedText::new("Filters & Edges", "滤波与边缘"),
            Self::Threshold => LocalizedText::new("Threshold & Math", "阈值与运算"),
            Self::Morphology => LocalizedText::new("Morphology", "形态学"),
            Self::Geometry => LocalizedText::new("Geometry & Calibration", "几何与标定"),
            Self::Analysis => LocalizedText::new("Analysis & Matching", "分析与匹配"),
            Self::Convert => LocalizedText::new("2D ↔ 3D", "2D/3D 转换"),
            Self::PointCloud => LocalizedText::new("Point Cloud", "点云"),
            Self::Statistics => LocalizedText::new("Statistics & Reports", "统计与报告"),
            Self::Control => LocalizedText::new("Logical Control", "逻辑控制"),
            Self::Communication => LocalizedText::new("Communication", "通信"),
        }
    }
}

/// The value of one parameter.
///
/// Serialized without a tag, so JSON `true`, `3`, `1.5`, and `"text"` map to the four variants in
/// that order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ParamValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

/// What a parameter accepts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamKind {
    Int {
        min: i64,
        max: i64,
        default: i64,
    },
    Float {
        min: f64,
        max: f64,
        default: f64,
    },
    Bool(bool),
    /// One of a fixed list of options; the second field is the default.
    Choice(&'static [OptionDef], &'static str),
    /// One of the serial devices detected by the operating system.
    SerialPort,
    /// A file or folder path, empty by default.
    Path(PathKind),
    /// A free-form text string with a default value.
    Text(&'static str),
}

/// One selectable option of a [`ParamKind::Choice`] parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptionDef {
    /// The stable value stored in the workflow document and sent to the agent.
    pub id: &'static str,
    /// The display text in each supported interface language; the English form is `id`.
    pub label: LocalizedText,
}

impl OptionDef {
    /// An option whose English display is `id` and whose Chinese display is `chinese`.
    pub const fn new(id: &'static str, chinese: &'static str) -> Self {
        Self {
            id,
            label: LocalizedText::new(id, chinese),
        }
    }

    /// An option that displays as its identifier in every language.
    pub const fn same(id: &'static str) -> Self {
        Self {
            id,
            label: LocalizedText::new(id, id),
        }
    }
}

/// The native picker used for a path parameter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PathKind {
    /// An existing file.
    File,
    /// An existing file or folder.
    FileOrFolder,
    /// An existing folder.
    Folder,
    /// A destination file, which may not exist yet.
    SaveFile,
}

/// The description of one parameter of an operator.
#[derive(Clone, Copy, Debug)]
pub struct ParamDef {
    /// The identifier used in [`Params`] and by the agent.
    pub name: &'static str,
    /// The name shown next to the widget.
    pub label: LocalizedText,
    pub description: LocalizedText,
    pub kind: ParamKind,
}

impl ParamDef {
    /// The value a new node starts with.
    pub fn default_value(&self) -> ParamValue {
        match self.kind {
            ParamKind::Int { default, .. } => ParamValue::Int(default),
            ParamKind::Float { default, .. } => ParamValue::Float(default),
            ParamKind::Bool(default) => ParamValue::Bool(default),
            ParamKind::Choice(_, default) => ParamValue::Text(default.into()),
            ParamKind::SerialPort => ParamValue::Text(String::new()),
            ParamKind::Path(_) => ParamValue::Text(String::new()),
            ParamKind::Text(default) => ParamValue::Text(default.into()),
        }
    }

    /// Checks `value` against the parameter's kind and returns it in the kind's own variant.
    ///
    /// A whole-number float is accepted for an integer and an integer for a float, because JSON
    /// does not distinguish them. Integers and floats must lie in their range, and floats must be
    /// finite.
    ///
    /// # Errors
    ///
    /// Fails with a message the user can read when the type or range is wrong, or a choice is not
    /// one of the offered names.
    pub fn validate(&self, value: ParamValue) -> Result<ParamValue, String> {
        match (self.kind, value) {
            (ParamKind::Int { min, max, .. }, ParamValue::Int(value))
                if (min..=max).contains(&value) =>
            {
                Ok(ParamValue::Int(value))
            }
            (ParamKind::Int { min, max, .. }, ParamValue::Float(value))
                if value.fract() == 0.0 && (min as f64..=max as f64).contains(&value) =>
            {
                Ok(ParamValue::Int(value as i64))
            }
            (ParamKind::Int { min, max, .. }, ParamValue::Int(_) | ParamValue::Float(_)) => {
                Err(format!(
                    "{} must be a whole number from {min} to {max}",
                    self.label.english
                ))
            }
            (ParamKind::Float { min, max, .. }, ParamValue::Float(value))
                if value.is_finite() && (min..=max).contains(&value) =>
            {
                Ok(ParamValue::Float(value))
            }
            (ParamKind::Float { min, max, .. }, ParamValue::Int(value))
                if (min..=max).contains(&(value as f64)) =>
            {
                Ok(ParamValue::Float(value as f64))
            }
            (ParamKind::Float { min, max, .. }, ParamValue::Int(_) | ParamValue::Float(_)) => {
                Err(format!(
                    "{} must be a number from {min} to {max}",
                    self.label.english
                ))
            }
            (ParamKind::Bool(_), ParamValue::Bool(value)) => Ok(ParamValue::Bool(value)),
            (ParamKind::Choice(options, _), ParamValue::Text(value))
                if options.iter().any(|option| option.id == value.as_str()) =>
            {
                Ok(ParamValue::Text(value))
            }
            (ParamKind::Choice(options, _), ParamValue::Text(_)) => Err(format!(
                "{} must be one of {}",
                self.label.english,
                options
                    .iter()
                    .map(|option| option.id)
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
            (
                ParamKind::SerialPort | ParamKind::Path(_) | ParamKind::Text(_),
                ParamValue::Text(value),
            ) => Ok(ParamValue::Text(value)),
            (_, value) => Err(format!("{} cannot be {value:?}", self.label.english)),
        }
    }
}

/// The parameter values of one node: exactly one valid value for every [`ParamDef`] of its
/// operator.
///
/// The typed getters read a value the workflow has already validated, so they panic when `name`
/// is not a parameter of the node's operator or the getter does not match its kind. That is a bug
/// in the operator's definition, not a user error.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Params(BTreeMap<String, ParamValue>);

impl Params {
    pub fn get(&self, name: &str) -> Option<&ParamValue> {
        self.0.get(name)
    }

    /// Every parameter and its value, ordered by name.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &ParamValue)> {
        self.0.iter().map(|(name, value)| (name.as_str(), value))
    }

    pub fn int(&self, name: &str) -> i64 {
        match self.0.get(name) {
            Some(ParamValue::Int(value)) => *value,
            other => panic!("parameter {name} is not an integer: {other:?}"),
        }
    }

    pub fn float(&self, name: &str) -> f64 {
        match self.0.get(name) {
            Some(ParamValue::Float(value)) => *value,
            other => panic!("parameter {name} is not a float: {other:?}"),
        }
    }

    pub fn bool(&self, name: &str) -> bool {
        match self.0.get(name) {
            Some(ParamValue::Bool(value)) => *value,
            other => panic!("parameter {name} is not a boolean: {other:?}"),
        }
    }

    pub fn text(&self, name: &str) -> &str {
        match self.0.get(name) {
            Some(ParamValue::Text(value)) => value,
            other => panic!("parameter {name} is not text: {other:?}"),
        }
    }

    /// Replaces the value of `name`, which the caller has validated against the operator.
    pub(super) fn set(&mut self, name: &str, value: ParamValue) {
        self.0.insert(name.to_owned(), value);
    }
}

pub(super) type SourceFactory = fn(&Params) -> Result<Box<dyn ImageSource>, SourceError>;

pub(super) type TransformFn = fn(&Params, &[&Payload]) -> Result<Vec<Payload>, String>;

/// Per-node state retained by [`Executor`](crate::Executor) across evaluations until the node's
/// operator or parameters change.
pub(super) trait StatefulOp: Send {
    fn run(&mut self, params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String>;
}

pub(super) type StatefulFactory = fn(&Params) -> Result<Box<dyn StatefulOp>, String>;

/// How an operator runs. Sources open an image stream once per node; stateful operators retain a
/// session or cache per node; transforms are stateless pure functions; control-flow behaviors
/// coordinate conditional branching and bounded subgraph loops inside [`Executor`](crate::Executor).
#[derive(Clone, Copy)]
pub(super) enum Behavior {
    Source(SourceFactory),
    Transform(TransformFn),
    Stateful(StatefulFactory),
    /// Routes input `data` to `on_true` (port 0) or `on_false` (port 1) based on `condition`.
    Branch,
    /// Forwards whichever of its two inputs (`a` or `b`) is active (not skipped).
    Merge,
    /// Iterates a downstream loop body once per row of an input `Table`.
    LoopForEach,
    /// Repeats a downstream loop body a fixed number of times.
    LoopRepeat,
    /// Closes a loop started by `LoopForEach` or `LoopRepeat` and collects iteration `Metrics`.
    LoopEnd,
}

/// The static description of a node type. See the [module documentation](self).
#[derive(Clone, Copy)]
pub struct Operator {
    /// A namespaced identifier such as `filter.gaussian`, used in requests and by the agent.
    pub id: &'static str,
    pub title: LocalizedText,
    pub category: Category,
    pub description: LocalizedText,
    /// The input ports, in port order. A source has none.
    pub inputs: &'static [PortDef],
    /// The output ports, in port order. A sink has none.
    pub outputs: &'static [PortDef],
    pub params: &'static [ParamDef],
    pub(super) behavior: Behavior,
}

impl Operator {
    /// Whether the operator has no inputs and produces data on its own.
    pub fn is_source(&self) -> bool {
        self.inputs.is_empty()
    }

    /// Whether the operator has no outputs (such as an exporter or communication sender).
    pub fn is_sink(&self) -> bool {
        self.outputs.is_empty()
    }

    pub fn param(&self, name: &str) -> Option<&ParamDef> {
        self.params.iter().find(|param| param.name == name)
    }

    /// The parameters a new node starts with.
    pub fn default_params(&self) -> Params {
        Params(
            self.params
                .iter()
                .map(|param| (param.name.to_owned(), param.default_value()))
                .collect(),
        )
    }
}

impl std::fmt::Debug for Operator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Operator").field("id", &self.id).finish()
    }
}

static ALL_OPERATORS: LazyLock<Vec<Operator>> = LazyLock::new(all_operators);

/// Every operator, ordered by category and then by the order the palette lists them.
pub fn operators() -> &'static [Operator] {
    &ALL_OPERATORS
}

/// The operator with identifier `id`.
pub fn operator(id: &str) -> Option<&'static Operator> {
    let current_id = match id {
        "export.image_png" => "export.image",
        _ => id,
    };
    ALL_OPERATORS
        .iter()
        .find(|operator| operator.id == current_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn param(operator: &str, name: &str) -> &'static ParamDef {
        super::operator(operator).unwrap().param(name).unwrap()
    }

    #[test]
    fn the_catalogue_has_unique_ids_and_valid_defaults() {
        let mut ids: Vec<_> = operators().iter().map(|operator| operator.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), operators().len());

        for operator in operators() {
            assert_eq!(operator.is_source(), operator.inputs.is_empty());
            assert!(
                !operator.title.english.contains(['(', ')', '（', '）']),
                "operator {} title must not contain parentheses: {}",
                operator.id,
                operator.title.english
            );
            for param in operator.params {
                let default = param.default_value();
                assert_eq!(
                    param.validate(default.clone()),
                    Ok(default),
                    "{}.{}",
                    operator.id,
                    param.name
                );
            }
        }
    }

    #[test]
    fn the_catalogue_uses_the_simplified_operator_set() {
        assert_eq!(Category::InputOutput.title().english, "Input & Output");
        assert!(
            super::operator("export.cloud_file")
                .is_some_and(|operator| { operator.category == Category::InputOutput })
        );
        assert!(super::operator("color.rgb_to_hsv").is_none());
        assert!(super::operator("color.convert_space").is_some());
        assert!(super::operator("filter.unsharp_mask").is_none());
        assert!(super::operator("analysis.connected_components").is_none());
    }

    #[test]
    fn integers_accept_whole_floats_and_reject_out_of_range_values() {
        let radius = param("filter.mean", "radius");

        assert_eq!(
            radius.validate(ParamValue::Float(3.0)),
            Ok(ParamValue::Int(3))
        );
        assert!(radius.validate(ParamValue::Float(3.5)).is_err());
        assert!(radius.validate(ParamValue::Int(0)).is_err());
        assert!(radius.validate(ParamValue::Int(65)).is_err());
        assert!(radius.validate(ParamValue::Text("3".into())).is_err());
    }

    #[test]
    fn floats_accept_integers_and_reject_non_finite_values() {
        let sigma = param("filter.gaussian", "sigma");

        assert_eq!(
            sigma.validate(ParamValue::Int(2)),
            Ok(ParamValue::Float(2.0))
        );
        assert!(sigma.validate(ParamValue::Float(f64::NAN)).is_err());
        assert!(sigma.validate(ParamValue::Float(0.0)).is_err());
    }

    #[test]
    fn choices_must_be_offered_names() {
        let sample_type = param("source.random", "sample_type");

        assert!(sample_type.validate(ParamValue::Text("f32".into())).is_ok());
        let error = sample_type
            .validate(ParamValue::Text("float".into()))
            .unwrap_err();
        assert!(error.contains("u8, u16"), "{error}");
    }

    #[test]
    fn io_parameters_declare_their_picker_kind() {
        assert_eq!(
            param("source.file", "path").kind,
            ParamKind::Path(PathKind::FileOrFolder)
        );
        assert_eq!(
            param("source.cloud_file", "path").kind,
            ParamKind::Path(PathKind::File)
        );
        assert_eq!(param("comm.serial", "port").kind, ParamKind::SerialPort);
        assert_eq!(
            param("calib.calibrate_camera", "path").kind,
            ParamKind::Path(PathKind::Folder)
        );
        assert_eq!(
            param("export.image", "path").kind,
            ParamKind::Path(PathKind::SaveFile)
        );
        assert_eq!(
            super::operator("export.image_png").unwrap().id,
            "export.image"
        );
    }

    #[test]
    fn json_values_map_to_the_matching_variant() {
        let values: Vec<ParamValue> = serde_json::from_str(r#"[true, 3, 1.5, "x"]"#).unwrap();

        assert_eq!(
            values,
            [
                ParamValue::Bool(true),
                ParamValue::Int(3),
                ParamValue::Float(1.5),
                ParamValue::Text("x".into())
            ]
        );
    }

    #[test]
    fn default_params_cover_every_parameter() {
        let operator = super::operator("source.random").unwrap();
        let params = operator.default_params();

        assert_eq!(params.iter().count(), operator.params.len());
        assert_eq!(params.int("width"), 256);
        assert_eq!(params.text("sample_type"), "u8");
    }

    #[test]
    fn a_file_source_without_a_path_explains_what_to_do() {
        let operator = super::operator("source.file").unwrap();
        let Behavior::Source(open) = operator.behavior else {
            panic!("a source");
        };

        let error = open(&operator.default_params()).err().unwrap();

        assert_eq!(
            error,
            SourceError::Invalid("choose an image file or folder".into())
        );
    }
}
