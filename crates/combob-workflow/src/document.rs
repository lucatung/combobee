//! Saving and loading a workflow as a JSON text file.
//!
//! A saved file records what a user built — the nodes with their operator, parameters, and canvas
//! position, plus the connections — but no results, so a loaded workflow has not run. Loading
//! rebuilds through the same validating methods the interface and the agent use, so unknown
//! operators, out-of-range parameters, dangling connections, and cycles are refused; a parameter
//! missing from the file keeps its default, and node identifiers are never reused after a load.
//! [`save`] writes a temporary file and renames it over the target, so a crash never leaves a
//! half-written workflow in place.

use std::collections::BTreeMap;
use std::error::Error;
use std::ffi::OsString;
use std::fmt;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::graph::{Connection, NodeId, Workflow, WorkflowError};
use super::operator::ParamValue;

/// The file extension, without the dot, of a saved workflow.
pub const EXTENSION: &str = "combob";

const FORMAT: &str = "combobee-workflow";
const VERSION: u32 = 1;

/// Why a workflow could not be saved or loaded.
#[derive(Debug)]
pub enum DocumentError {
    Io(io::Error),
    /// The text is not valid JSON or does not have the shape of a saved workflow.
    Syntax(serde_json::Error),
    /// The file is JSON, but not a ComboBee workflow.
    NotAWorkflow,
    /// The file was written by a newer version of ComboBee.
    UnsupportedVersion(u32),
    /// The file describes a workflow that [`Workflow`] refuses to build.
    Invalid(WorkflowError),
}

impl fmt::Display for DocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Syntax(error) => write!(f, "the file is damaged: {error}"),
            Self::NotAWorkflow => write!(f, "the file is not a ComboBee workflow"),
            Self::UnsupportedVersion(version) => write!(
                f,
                "the file uses format version {version}, which this version of ComboBee cannot read"
            ),
            Self::Invalid(error) => write!(f, "the workflow is invalid: {error}"),
        }
    }
}

impl Error for DocumentError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Syntax(error) => Some(error),
            Self::Invalid(error) => Some(error),
            Self::NotAWorkflow | Self::UnsupportedVersion(_) => None,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Document {
    format: String,
    version: u32,
    next_id: u64,
    nodes: Vec<NodeRecord>,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum InputRecord {
    DefaultPort(NodeId),
    Port(Connection),
}

impl From<Connection> for InputRecord {
    fn from(connection: Connection) -> Self {
        if connection.port == 0 {
            Self::DefaultPort(connection.node)
        } else {
            Self::Port(connection)
        }
    }
}

impl From<InputRecord> for Connection {
    fn from(record: InputRecord) -> Self {
        match record {
            InputRecord::DefaultPort(node) => Self::new(node, 0),
            InputRecord::Port(connection) => connection,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct NodeRecord {
    id: NodeId,
    operator: String,
    position: [f32; 2],
    #[serde(default = "enabled_by_default")]
    enabled: bool,
    #[serde(default)]
    params: BTreeMap<String, ParamValue>,
    #[serde(default)]
    inputs: Vec<Option<InputRecord>>,
}

/// Writes `workflow` to `path`, replacing the file if it exists. See the
/// [module documentation](self) for the format and the atomic replace.
///
/// # Errors
///
/// Fails with [`DocumentError::Io`] when the file cannot be written; the previous file is then
/// left as it was.
pub fn save(workflow: &Workflow, path: &Path) -> Result<(), DocumentError> {
    let mut temporary = OsString::from(path.as_os_str());
    temporary.push(".tmp");
    let temporary = Path::new(&temporary);
    let result = std::fs::write(temporary, to_json(workflow))
        .and_then(|()| std::fs::rename(temporary, path));
    if result.is_err() {
        let _ = std::fs::remove_file(temporary);
    }
    result.map_err(DocumentError::Io)
}

/// Reads and validates the workflow stored at `path`.
///
/// # Errors
///
/// Fails with [`DocumentError::Io`] when the file cannot be read, or with the errors of
/// [`from_json`].
pub fn load(path: &Path) -> Result<Workflow, DocumentError> {
    from_json(&std::fs::read_to_string(path).map_err(DocumentError::Io)?)
}

/// The text [`save`] would write for `workflow`.
pub fn to_json(workflow: &Workflow) -> String {
    let nodes = workflow
        .nodes()
        .map(|node| NodeRecord {
            id: node.id(),
            operator: node.operator().id.to_owned(),
            position: node.position(),
            enabled: node.is_enabled(),
            params: node
                .params()
                .iter()
                .map(|(name, value)| (name.to_owned(), value.clone()))
                .collect(),
            inputs: node
                .inputs()
                .iter()
                .map(|input| input.map(InputRecord::from))
                .collect(),
        })
        .collect();
    let document = Document {
        format: FORMAT.to_owned(),
        version: VERSION,
        next_id: workflow.next_id(),
        nodes,
    };
    let mut text = serde_json::to_string_pretty(&document).expect("a document always serializes");
    text.push('\n');
    text
}

/// Rebuilds a workflow from the text of a saved file. See the [module documentation](self) for
/// what is validated.
///
/// # Errors
///
/// Fails with [`DocumentError::Syntax`] for text that is not a saved workflow,
/// [`DocumentError::NotAWorkflow`] for other JSON documents,
/// [`DocumentError::UnsupportedVersion`] for files from a newer version, and
/// [`DocumentError::Invalid`] when the workflow itself is refused.
pub fn from_json(text: &str) -> Result<Workflow, DocumentError> {
    let document: Document = serde_json::from_str(text).map_err(DocumentError::Syntax)?;
    if document.format != FORMAT {
        return Err(DocumentError::NotAWorkflow);
    }
    if document.version != VERSION {
        return Err(DocumentError::UnsupportedVersion(document.version));
    }
    let mut workflow = Workflow::new();
    for record in &document.nodes {
        if !record
            .position
            .iter()
            .all(|coordinate| coordinate.is_finite())
        {
            return Err(DocumentError::Invalid(WorkflowError::InvalidParam {
                node: record.id,
                message: "the position is not a finite number".into(),
            }));
        }
        workflow
            .insert_node(record.id, &record.operator, record.position)
            .map_err(DocumentError::Invalid)?;
    }
    workflow.reserve_ids_up_to(document.next_id);
    for record in document.nodes {
        workflow
            .set_enabled(record.id, record.enabled)
            .map_err(DocumentError::Invalid)?;
        for (name, value) in record.params {
            workflow
                .set_param(record.id, &name, value)
                .map_err(DocumentError::Invalid)?;
        }
        for (port, from) in record.inputs.into_iter().enumerate() {
            if let Some(from) = from {
                let from = Connection::from(from);
                workflow
                    .connect_ports(from.node, from.port, record.id, port)
                    .map_err(DocumentError::Invalid)?;
            }
        }
    }
    workflow.clear_history();
    Ok(workflow)
}

fn enabled_by_default() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Workflow {
        let mut workflow = Workflow::new();
        let source = workflow.add_node("source.random", [80.0, 120.0]).unwrap();
        let blur = workflow.add_node("filter.gaussian", [420.5, 60.0]).unwrap();
        let median = workflow.add_node("filter.median", [760.0, 120.0]).unwrap();
        workflow.connect(source, blur, 0).unwrap();
        workflow.connect(blur, median, 0).unwrap();
        workflow
            .set_param(source, "seed", ParamValue::Int(7))
            .unwrap();
        workflow
            .set_param(blur, "sigma", ParamValue::Float(2.0))
            .unwrap();
        workflow
    }

    fn summary(workflow: &Workflow) -> Vec<String> {
        workflow
            .nodes()
            .map(|node| {
                format!(
                    "{} {} {:?} {:?} {:?} {}",
                    node.id(),
                    node.operator().id,
                    node.position(),
                    node.params(),
                    node.inputs(),
                    node.is_enabled()
                )
            })
            .collect()
    }

    #[test]
    fn a_saved_workflow_loads_back_unchanged() {
        let workflow = sample();

        let loaded = from_json(&to_json(&workflow)).unwrap();

        assert_eq!(summary(&loaded), summary(&workflow));
        assert_eq!(loaded.edges().count(), 2);
    }

    #[test]
    fn disabled_nodes_survive_saving_and_loading() {
        let mut workflow = sample();
        let node = workflow.nodes().nth(1).unwrap().id();
        workflow.set_enabled(node, false).unwrap();

        let loaded = from_json(&to_json(&workflow)).unwrap();

        assert!(!loaded.node(node).unwrap().is_enabled());
        assert_eq!(summary(&loaded), summary(&workflow));
    }

    #[test]
    fn sample_workflows_in_examples_load_and_run_to_done() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("examples");
        let entries: Vec<_> = std::fs::read_dir(&root)
            .expect("examples directory exists")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some(EXTENSION))
            .collect();
        assert!(!entries.is_empty(), "expected sample .combob workflows");
        for path in entries {
            let workflow = load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let report = crate::Executor::new().run(&workflow);
            for (id, node) in &report.nodes {
                assert_eq!(
                    node.status,
                    crate::NodeStatus::Done,
                    "{} node {id} did not succeed: {:?}",
                    path.display(),
                    node.status
                );
            }
        }
    }

    #[test]
    fn identifiers_of_removed_nodes_stay_unused_after_loading() {
        let mut workflow = sample();
        let last = workflow.nodes().last().unwrap().id();
        workflow.remove_node(last).unwrap();

        let mut loaded = from_json(&to_json(&workflow)).unwrap();

        assert_eq!(
            loaded.add_node("filter.mean", [0.0, 0.0]).unwrap(),
            NodeId(4)
        );
    }

    #[test]
    fn missing_parameters_keep_their_defaults() {
        let text = r#"{ "format": "combobee-workflow", "version": 1, "next_id": 1,
            "nodes": [{ "id": 1, "operator": "filter.mean", "position": [0, 0] }] }"#;

        let workflow = from_json(text).unwrap();

        assert_eq!(workflow.node(NodeId(1)).unwrap().params().int("radius"), 2);
        assert!(workflow.node(NodeId(1)).unwrap().is_enabled());
    }

    #[test]
    fn files_that_are_not_workflows_are_refused() {
        assert!(matches!(from_json("{"), Err(DocumentError::Syntax(_))));
        assert!(matches!(
            from_json(r#"{ "format": "other", "version": 1, "next_id": 0, "nodes": [] }"#),
            Err(DocumentError::NotAWorkflow)
        ));
        assert!(matches!(
            from_json(
                r#"{ "format": "combobee-workflow", "version": 2, "next_id": 0, "nodes": [] }"#
            ),
            Err(DocumentError::UnsupportedVersion(2))
        ));
    }

    #[test]
    fn invalid_workflows_are_refused() {
        let load = |nodes: &str| {
            from_json(&format!(
                r#"{{ "format": "combobee-workflow", "version": 1, "next_id": 9, "nodes": {nodes} }}"#
            ))
        };
        let mean = |id: u64, params: &str, inputs: &str| {
            format!(
                r#"{{ "id": {id}, "operator": "filter.mean", "position": [0, 0], "params": {params}, "inputs": {inputs} }}"#
            )
        };

        let unknown_operator = r#"[{ "id": 1, "operator": "filter.none", "position": [0, 0] }]"#;
        assert!(matches!(
            load(unknown_operator),
            Err(DocumentError::Invalid(WorkflowError::UnknownOperator(_)))
        ));
        assert!(matches!(
            load(&format!(
                "[{}, {}]",
                mean(1, "{}", "[]"),
                mean(1, "{}", "[]")
            )),
            Err(DocumentError::Invalid(WorkflowError::DuplicateNode(_)))
        ));
        assert!(matches!(
            load(&format!("[{}]", mean(1, r#"{"radius": 9999}"#, "[]"))),
            Err(DocumentError::Invalid(WorkflowError::InvalidParam { .. }))
        ));
        assert!(matches!(
            load(&format!("[{}]", mean(1, "{}", "[5]"))),
            Err(DocumentError::Invalid(WorkflowError::UnknownNode(_)))
        ));
        assert!(matches!(
            load(&format!(
                "[{}, {}]",
                mean(1, "{}", "[2]"),
                mean(2, "{}", "[1]")
            )),
            Err(DocumentError::Invalid(WorkflowError::Cycle))
        ));
    }

    #[test]
    fn saving_replaces_the_file_and_leaves_no_temporary_behind() {
        let directory = std::env::temp_dir().join(format!("combobee-save-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join(format!("flow.{EXTENSION}"));
        std::fs::write(&path, "old").unwrap();

        save(&sample(), &path).unwrap();
        let loaded = load(&path).unwrap();

        assert_eq!(summary(&loaded), summary(&sample()));
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1);
        assert!(matches!(
            save(&sample(), &directory.join("missing").join("flow")),
            Err(DocumentError::Io(_))
        ));
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
