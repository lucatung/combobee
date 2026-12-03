//! The vision workflow: the graph a user builds, the operators it is made of, and the engine that
//! runs it.
//!
//! A workflow is a graph of *operators*: sources produce images, filters transform them, and every
//! node's output stays available for inspection. The crate has no window or GPU code, so the
//! application, the agent integration, and the tests all drive the same model. See [`operator`] for
//! the node catalogue, [`graph`] for the [`Workflow`] document, [`document`] for its file format,
//! [`engine`] for the evaluator, and [`workbench`] for the piece the interface and the agent edit.
//!
//! # Typical use
//!
//! ```
//! use combobee_workflow::{Executor, NodeStatus, ParamValue, Workflow};
//!
//! let mut workflow = Workflow::new();
//! let source = workflow.add_node("source.random", [0.0, 0.0])?;
//! let blur = workflow.add_node("filter.gaussian", [240.0, 0.0])?;
//! workflow.connect(source, blur, 0)?;
//! workflow.set_param(blur, "sigma", ParamValue::Float(2.0))?;
//!
//! let report = Executor::new().run(&workflow);
//! assert_eq!(report.nodes[&blur].status, NodeStatus::Done);
//! # Ok::<(), combobee_workflow::WorkflowError>(())
//! ```

pub mod data;
pub mod document;
pub mod engine;
pub mod graph;
pub mod operator;
mod operators;
pub mod workbench;

pub use data::{
    AnnotatedImage, ImageAnnotation, ImageAnnotationShape, ImageEdit, MetricValue, Metrics,
    Payload, PortDef, PortType, Table,
};
pub use engine::{Engine, EngineState, Executor, NodeReport, NodeStatus, Report, Wake};
pub use graph::{Connection, Edge, Node, NodeId, Workflow, WorkflowError};
pub use operator::{
    Category, LocalizedText, Operator, OptionDef, ParamDef, ParamKind, ParamValue, Params, PathKind,
};
pub use workbench::Workbench;
