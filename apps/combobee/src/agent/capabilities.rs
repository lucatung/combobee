//! Declarative descriptors for the workflow operations exposed to the agent. They contain no
//! handlers; [`crate::agent::dispatch`] maps accepted requests onto the workbench.
//!
//! The limits in the schemas mirror what the workflow accepts, so most invalid proposals are
//! rejected before they reach the dispatcher, and the input types are shared with the dispatcher so
//! the schema and the parsing cannot drift apart. Nodes are referred to by the numeric identifier
//! the workflow assigned.

use combobee_agent::capability::{CapabilityDescriptor, CapabilityError, Catalogue, ContextPolicy};
use combobee_agent::schema::{JsonSchema, SchemaError, schema_for, schemars};
use combobee_workflow::operator::operators;
use serde::Deserialize;
use serde_json::{Value as Json, json};

const GRAPH_OUTPUT: &str = "Returns {\"graph\": ...} with every node (id, operator, parameters, \
                            input connections, position) and every connection.";

#[derive(Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct NoInput {}

#[derive(Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct AddNodeInput {
    /// The operator identifier, such as `filter.gaussian`.
    pub operator: String,
    /// Canvas position of the node's top-left corner. Defaults to the right of the existing nodes.
    #[schemars(inner(range(min = -100_000.0, max = 100_000.0)))]
    pub position: Option<[f32; 2]>,
}

#[derive(Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct NodeInput {
    /// The node identifier.
    #[schemars(range(min = 1))]
    pub node: u64,
}

#[derive(Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct ConnectInput {
    /// The node whose output port is the source of the connection.
    #[schemars(range(min = 1))]
    pub from: u64,
    /// The index of the sending node's output port. Defaults to 0.
    #[schemars(range(min = 0, max = 15))]
    pub from_port: Option<usize>,
    /// The node that receives the payload.
    #[schemars(range(min = 1))]
    pub to: u64,
    /// The index of the receiving node's input port. Defaults to 0.
    #[schemars(range(min = 0, max = 15))]
    pub port: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct DisconnectInput {
    #[schemars(range(min = 1))]
    pub node: u64,
    /// The index of the input port to unwire. Defaults to 0.
    #[schemars(range(min = 0, max = 15))]
    pub port: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SetParamInput {
    #[schemars(range(min = 1))]
    pub node: u64,
    /// The parameter name, as listed by `workflow.list_operators`.
    #[schemars(length(min = 1))]
    pub name: String,
    /// The value of an integer or float parameter.
    pub number: Option<f64>,
    /// The value of a choice or path parameter.
    pub text: Option<String>,
    /// The value of a boolean parameter.
    pub flag: Option<bool>,
}

/// Descriptors for every operation the application exposes, all at version `"1"`.
///
/// Every operation except `workflow.run` is instant: it completes before the host can be asked to
/// cancel it. The run cannot be interrupted either, so none reports cancellation or progress.
///
/// # Errors
///
/// Fails if an input type cannot be expressed in the portable schema subset.
pub fn descriptors() -> Result<Vec<CapabilityDescriptor>, SchemaError> {
    let mut add_node = schema_for::<AddNodeInput>()?;
    // A closed list lets the model's proposal be rejected before it reaches the application.
    add_node["properties"]["operator"]["enum"] =
        Json::Array(operators().iter().map(|op| json!(op.id)).collect());
    Ok(vec![
        CapabilityDescriptor {
            id: "workflow.list_operators".into(),
            version: "1".into(),
            description: "List every operator that can be added to the workflow. Returns \
                          {\"operators\": [...]} where each operator has an id, title, category, \
                          description, the names of its image inputs, and its parameters with \
                          their type (int, float, bool, choice, or path), range or options, and \
                          default."
                .into(),
            input_schema: schema_for::<NoInput>()?,
            ..CapabilityDescriptor::default()
        },
        CapabilityDescriptor {
            id: "workflow.get_state".into(),
            version: "1".into(),
            description: "Read the whole workflow: nodes with their parameters and connections, \
                          the engine state, and the results of the last run. Returns \
                          {\"graph\": ..., \"engine\": \"idle\"|\"running\"|\"live\", \"stale\": \
                          bool, \"last_run\": ...}; last_run is null before the first run, and \
                          stale means the workflow changed since it."
                .into(),
            input_schema: schema_for::<NoInput>()?,
            ..CapabilityDescriptor::default()
        },
        CapabilityDescriptor {
            id: "workflow.add_node".into(),
            version: "1".into(),
            description: format!(
                "Add a node of the given operator with default parameters. Returns the new \
                 node's id as {{\"node\": id}}. {GRAPH_OUTPUT}"
            ),
            input_schema: add_node,
            context_policy: ContextPolicy::LatestState,
            ..CapabilityDescriptor::default()
        },
        CapabilityDescriptor {
            id: "workflow.remove_node".into(),
            version: "1".into(),
            description: format!(
                "Remove a node and every connection that starts or ends at it. {GRAPH_OUTPUT}"
            ),
            input_schema: schema_for::<NodeInput>()?,
            context_policy: ContextPolicy::LatestState,
            ..CapabilityDescriptor::default()
        },
        CapabilityDescriptor {
            id: "workflow.connect".into(),
            version: "1".into(),
            description: format!(
                "Connect the output image of one node to an input port of another, replacing \
                 any earlier connection to that port. A connection that would form a cycle is \
                 rejected. {GRAPH_OUTPUT}"
            ),
            input_schema: schema_for::<ConnectInput>()?,
            context_policy: ContextPolicy::LatestState,
            ..CapabilityDescriptor::default()
        },
        CapabilityDescriptor {
            id: "workflow.disconnect".into(),
            version: "1".into(),
            description: format!("Remove the connection to an input port. {GRAPH_OUTPUT}"),
            input_schema: schema_for::<DisconnectInput>()?,
            context_policy: ContextPolicy::LatestState,
            ..CapabilityDescriptor::default()
        },
        CapabilityDescriptor {
            id: "workflow.set_param".into(),
            version: "1".into(),
            description: format!(
                "Set one parameter of a node. Give exactly one of number (int and float \
                 parameters), text (choice and path parameters), or flag (bool parameters). The \
                 value is checked against the parameter's range. {GRAPH_OUTPUT}"
            ),
            input_schema: schema_for::<SetParamInput>()?,
            context_policy: ContextPolicy::LatestState,
            ..CapabilityDescriptor::default()
        },
        CapabilityDescriptor {
            id: "workflow.run".into(),
            version: "1".into(),
            description: "Evaluate the workflow once; every source pulls its next frame. Waits \
                          until the engine finishes, then returns {\"run\": ...} with, for every \
                          node, its status (done, failed, blocked, or ended), a message when it \
                          did not finish, its duration in milliseconds, and for finished nodes \
                          the image size, sample type, frame index, and per-channel minimum, \
                          maximum, and mean. Rejected while a run or live mode is active."
                .into(),
            input_schema: schema_for::<NoInput>()?,
            context_policy: ContextPolicy::LatestState,
            ..CapabilityDescriptor::default()
        },
    ])
}

/// Registers [`descriptors`] in a new catalogue; fails if any descriptor is rejected.
pub fn catalogue() -> Result<Catalogue, CapabilityError> {
    let mut catalogue = Catalogue::new();
    for descriptor in descriptors()? {
        catalogue.register(descriptor)?;
    }
    Ok(catalogue)
}
