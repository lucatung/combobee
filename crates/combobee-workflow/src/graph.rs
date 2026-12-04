//! The workflow graph: nodes, the connections between them, and the rules that keep it valid.
//!
//! A connection is stored on the receiving node, so a port has at most one connection by
//! construction while an output can feed any number of ports. Every method that changes the graph
//! keeps it valid — identifiers are never reused, connections refer to existing nodes and ports,
//! the graph stays acyclic, and parameters hold validated values — and a rejected change leaves the
//! graph untouched, so the engine can evaluate any workflow without checking it first.
//!
//! [`Workflow::revision`] increases with every change that can alter what a run computes; moving a
//! node does not change it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::error::Error;
use std::fmt;

use serde::{Deserialize, Serialize};

use super::data::PortType;
use super::operator::{self, Operator, ParamValue, Params};

const HISTORY_LIMIT: usize = 100;

/// Identifies a node within one workflow. Identifiers are never reused after the node is removed.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub u64);

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Identifies one output port of a node connected to an input port of another.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Connection {
    pub node: NodeId,
    /// The index into the upstream operator's outputs.
    #[serde(default)]
    pub port: usize,
}

impl Connection {
    pub const fn new(node: NodeId, port: usize) -> Self {
        Self { node, port }
    }
}

/// One operator instance in a workflow.
#[derive(Clone, Debug)]
pub struct Node {
    id: NodeId,
    operator: &'static Operator,
    params: Params,
    position: [f32; 2],
    inputs: Vec<Option<Connection>>,
    enabled: bool,
}

impl Node {
    pub fn id(&self) -> NodeId {
        self.id
    }

    pub fn operator(&self) -> &'static Operator {
        self.operator
    }

    pub fn params(&self) -> &Params {
        &self.params
    }

    /// The top-left corner on the canvas, in canvas units.
    pub fn position(&self) -> [f32; 2] {
        self.position
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// For each input port of the operator, the upstream node and output port connected to it,
    /// if any.
    pub fn inputs(&self) -> &[Option<Connection>] {
        &self.inputs
    }
}

/// A connection from an output port of one node to an input port of another.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Edge {
    pub from: NodeId,
    /// The index into the sending operator's outputs.
    pub from_port: usize,
    pub to: NodeId,
    /// The index into the receiving operator's inputs.
    pub port: usize,
}

/// Why a change to the workflow was refused.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WorkflowError {
    UnknownOperator(String),
    UnknownNode(NodeId),
    /// The node's operator has no input port with this index.
    UnknownPort {
        node: NodeId,
        port: usize,
    },
    /// The node's operator has no output port with this index.
    UnknownOutputPort {
        node: NodeId,
        port: usize,
    },
    /// The output port's data type is not accepted by the input port.
    TypeMismatch {
        from: NodeId,
        from_port: usize,
        from_type: PortType,
        to: NodeId,
        to_port: usize,
        to_type: PortType,
    },
    UnknownParam {
        node: NodeId,
        name: String,
    },
    InvalidParam {
        node: NodeId,
        message: String,
    },
    /// A node with this identifier exists already.
    DuplicateNode(NodeId),
    /// The connection would make a node depend on itself, directly or through other nodes.
    Cycle,
}

impl fmt::Display for WorkflowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownOperator(id) => write!(f, "there is no operator {id}"),
            Self::UnknownNode(node) => write!(f, "there is no node {node}"),
            Self::UnknownPort { node, port } => {
                write!(f, "node {node} has no input port {port}")
            }
            Self::UnknownOutputPort { node, port } => {
                write!(f, "node {node} has no output port {port}")
            }
            Self::TypeMismatch {
                from,
                from_port,
                from_type,
                to,
                to_port,
                to_type,
            } => write!(
                f,
                "cannot connect node {from} output {from_port} ({from_type}) to node {to} input {to_port} ({to_type})"
            ),
            Self::UnknownParam { node, name } => {
                write!(f, "node {node} has no parameter {name}")
            }
            Self::InvalidParam { node, message } => write!(f, "node {node}: {message}"),
            Self::DuplicateNode(node) => write!(f, "node {node} exists already"),
            Self::Cycle => write!(f, "the connection would create a cycle"),
        }
    }
}

impl Error for WorkflowError {}

/// A graph of operator nodes. See the [module documentation](self) for its invariants.
#[derive(Clone, Debug)]
struct Snapshot {
    nodes: BTreeMap<NodeId, Node>,
    document_id: u64,
}

#[derive(Debug, Default)]
struct Transaction {
    before: Option<Snapshot>,
    changed: bool,
}

#[derive(Debug, Default)]
struct History {
    undo: VecDeque<Snapshot>,
    redo: VecDeque<Snapshot>,
    transaction: Option<Transaction>,
}

#[derive(Debug, Default)]
pub struct Workflow {
    nodes: BTreeMap<NodeId, Node>,
    next_id: u64,
    revision: u64,
    edits: u64,
    document_id: u64,
    next_document_id: u64,
    history: History,
}

impl Clone for Workflow {
    fn clone(&self) -> Self {
        Self {
            nodes: self.nodes.clone(),
            next_id: self.next_id,
            revision: self.revision,
            edits: self.edits,
            document_id: self.document_id,
            next_document_id: self.next_document_id,
            history: History::default(),
        }
    }
}

impl Workflow {
    pub fn new() -> Self {
        Self::default()
    }

    /// Increases with every change that can alter what a run computes; see the
    /// [module documentation](self).
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Increases with every change that alters the workflow as a user would save it: everything
    /// that bumps the [revision](Self::revision), plus moving a node.
    pub fn edits(&self) -> u64 {
        self.edits
    }

    /// Identifies the current saved document state. The identifier is restored by undo and redo;
    /// edits after undoing receive a fresh value, so two different histories cannot compare equal.
    pub fn document_id(&self) -> u64 {
        self.document_id
    }

    pub fn can_undo(&self) -> bool {
        self.history.transaction.is_none() && !self.history.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        self.history.transaction.is_none() && !self.history.redo.is_empty()
    }

    /// Groups subsequent workflow edits into one undo step. Transactions may not be nested.
    ///
    /// Returns whether this call started the transaction.
    pub fn begin_edit(&mut self) -> bool {
        if self.history.transaction.is_some() {
            return false;
        }
        self.history.transaction = Some(Transaction::default());
        true
    }

    /// Finishes the active edit transaction. When its workflow stayed unchanged, no history entry
    /// is added.
    pub fn end_edit(&mut self) {
        let Some(transaction) = self.history.transaction.take() else {
            return;
        };
        if transaction.changed
            && let Some(before) = transaction.before
        {
            push_history(&mut self.history.undo, before);
        }
    }

    /// Restores the workflow before the latest edit. Returns `false` when there is nothing to undo
    /// or an edit transaction is still active.
    pub fn undo(&mut self) -> bool {
        if self.history.transaction.is_some() {
            return false;
        }
        let Some(snapshot) = self.history.undo.pop_back() else {
            return false;
        };
        let current = self.snapshot();
        push_history(&mut self.history.redo, current);
        self.restore(snapshot);
        true
    }

    /// Restores the edit most recently undone. Returns `false` when there is nothing to redo or an
    /// edit transaction is still active.
    pub fn redo(&mut self) -> bool {
        if self.history.transaction.is_some() {
            return false;
        }
        let Some(snapshot) = self.history.redo.pop_back() else {
            return false;
        };
        let current = self.snapshot();
        push_history(&mut self.history.undo, current);
        self.restore(snapshot);
        true
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(&id)
    }

    /// Every node, ordered by identifier.
    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.nodes.values()
    }

    /// Every connection, ordered by receiving node and then port.
    pub fn edges(&self) -> impl Iterator<Item = Edge> + '_ {
        self.nodes.values().flat_map(|node| {
            node.inputs
                .iter()
                .enumerate()
                .filter_map(move |(port, from)| {
                    let from = (*from)?;
                    Some(Edge {
                        from: from.node,
                        from_port: from.port,
                        to: node.id,
                        port,
                    })
                })
        })
    }

    /// Adds a node of the operator `operator_id` with default parameters at `position`.
    ///
    /// # Errors
    ///
    /// Fails with [`WorkflowError::UnknownOperator`] when no such operator exists.
    pub fn add_node(
        &mut self,
        operator_id: &str,
        position: [f32; 2],
    ) -> Result<NodeId, WorkflowError> {
        let operator = operator::operator(operator_id)
            .ok_or_else(|| WorkflowError::UnknownOperator(operator_id.to_owned()))?;
        self.record_edit();
        self.next_id += 1;
        let id = NodeId(self.next_id);
        self.nodes.insert(
            id,
            Node {
                id,
                operator,
                params: operator.default_params(),
                position,
                inputs: vec![None; operator.inputs.len()],
                enabled: true,
            },
        );
        self.touch();
        Ok(id)
    }

    /// Adds a node under a given identifier, for rebuilding a saved workflow. Later
    /// [`add_node`](Self::add_node) calls continue after the highest identifier seen so far.
    pub(super) fn insert_node(
        &mut self,
        id: NodeId,
        operator_id: &str,
        position: [f32; 2],
    ) -> Result<(), WorkflowError> {
        let operator = operator::operator(operator_id)
            .ok_or_else(|| WorkflowError::UnknownOperator(operator_id.to_owned()))?;
        if self.nodes.contains_key(&id) {
            return Err(WorkflowError::DuplicateNode(id));
        }
        self.record_edit();
        self.next_id = self.next_id.max(id.0);
        self.nodes.insert(
            id,
            Node {
                id,
                operator,
                params: operator.default_params(),
                position,
                inputs: vec![None; operator.inputs.len()],
                enabled: true,
            },
        );
        self.touch();
        Ok(())
    }

    /// Makes sure identifiers up to `id` count as used, so a rebuilt workflow keeps never
    /// reusing the identifiers of nodes that were removed before it was saved.
    pub(super) fn reserve_ids_up_to(&mut self, id: u64) {
        self.next_id = self.next_id.max(id);
    }

    /// The highest identifier handed out so far, or zero.
    pub(super) fn next_id(&self) -> u64 {
        self.next_id
    }

    /// Removes a node and every connection that starts or ends at it.
    ///
    /// # Errors
    ///
    /// Fails with [`WorkflowError::UnknownNode`] when the node does not exist.
    pub fn remove_node(&mut self, id: NodeId) -> Result<(), WorkflowError> {
        if !self.nodes.contains_key(&id) {
            return Err(WorkflowError::UnknownNode(id));
        }
        self.record_edit();
        self.nodes.remove(&id).expect("existence checked above");
        for node in self.nodes.values_mut() {
            for input in &mut node.inputs {
                if input.is_some_and(|connection| connection.node == id) {
                    *input = None;
                }
            }
        }
        self.touch();
        Ok(())
    }

    /// Connects output port 0 of `from` to input port `port` of `to`, replacing any earlier
    /// connection to that port. Connecting what is already connected changes nothing.
    ///
    /// # Errors
    ///
    /// Fails when a node or port does not exist, when the port types are incompatible, or with
    /// [`WorkflowError::Cycle`] when `to` already feeds `from` or the two are the same node.
    pub fn connect(&mut self, from: NodeId, to: NodeId, port: usize) -> Result<(), WorkflowError> {
        self.connect_ports(from, 0, to, port)
    }

    /// Connects output port `from_port` of `from` to input port `to_port` of `to`, replacing any
    /// earlier connection to `to_port`. Connecting what is already connected changes nothing.
    ///
    /// # Errors
    ///
    /// Fails when a node or port does not exist, when the port types are incompatible, or with
    /// [`WorkflowError::Cycle`] when `to` already feeds `from` or the two are the same node.
    pub fn connect_ports(
        &mut self,
        from: NodeId,
        from_port: usize,
        to: NodeId,
        to_port: usize,
    ) -> Result<(), WorkflowError> {
        self.check_connect_ports(from, from_port, to, to_port)?;
        let connection = Connection::new(from, from_port);
        if self.nodes[&to].inputs[to_port] != Some(connection) {
            self.record_edit();
            self.nodes.get_mut(&to).expect("checked above").inputs[to_port] = Some(connection);
            self.touch();
        }
        Ok(())
    }

    /// Checks whether [`connect`](Self::connect) would accept the same arguments, without
    /// changing anything.
    ///
    /// # Errors
    ///
    /// Returns the error `connect` would return.
    pub fn check_connect(
        &self,
        from: NodeId,
        to: NodeId,
        port: usize,
    ) -> Result<(), WorkflowError> {
        self.check_connect_ports(from, 0, to, port)
    }

    /// Checks whether [`connect_ports`](Self::connect_ports) would accept the same arguments,
    /// without changing anything, so an interface can show where a connection may end.
    ///
    /// # Errors
    ///
    /// Returns the error `connect_ports` would return.
    pub fn check_connect_ports(
        &self,
        from: NodeId,
        from_port: usize,
        to: NodeId,
        to_port: usize,
    ) -> Result<(), WorkflowError> {
        let source = self
            .nodes
            .get(&from)
            .ok_or(WorkflowError::UnknownNode(from))?;
        let output =
            source
                .operator
                .outputs
                .get(from_port)
                .ok_or(WorkflowError::UnknownOutputPort {
                    node: from,
                    port: from_port,
                })?;
        let target = self.nodes.get(&to).ok_or(WorkflowError::UnknownNode(to))?;
        let input = target
            .operator
            .inputs
            .get(to_port)
            .ok_or(WorkflowError::UnknownPort {
                node: to,
                port: to_port,
            })?;
        if !input.kind.accepts(output.kind) {
            return Err(WorkflowError::TypeMismatch {
                from,
                from_port,
                from_type: output.kind,
                to,
                to_port,
                to_type: input.kind,
            });
        }
        if self.feeds(to, from) {
            return Err(WorkflowError::Cycle);
        }
        Ok(())
    }

    /// Removes the connection to input port `port` of `node`. A port without a connection is
    /// left as it is.
    ///
    /// # Errors
    ///
    /// Fails when the node or the port does not exist.
    pub fn disconnect(&mut self, node: NodeId, port: usize) -> Result<(), WorkflowError> {
        let target = self
            .nodes
            .get(&node)
            .ok_or(WorkflowError::UnknownNode(node))?;
        target
            .inputs
            .get(port)
            .ok_or(WorkflowError::UnknownPort { node, port })?;
        if self.nodes[&node].inputs[port].is_some() {
            self.record_edit();
            self.nodes.get_mut(&node).expect("checked above").inputs[port] = None;
            self.touch();
        }
        Ok(())
    }

    /// Sets a parameter after validating the value with
    /// [`ParamDef::validate`](super::operator::ParamDef::validate). Setting the current value
    /// changes nothing.
    ///
    /// # Errors
    ///
    /// Fails when the node or parameter does not exist, or with
    /// [`WorkflowError::InvalidParam`] when the value is not acceptable.
    pub fn set_param(
        &mut self,
        node: NodeId,
        name: &str,
        value: ParamValue,
    ) -> Result<(), WorkflowError> {
        let definition = self
            .nodes
            .get(&node)
            .ok_or(WorkflowError::UnknownNode(node))?
            .operator
            .param(name)
            .ok_or_else(|| WorkflowError::UnknownParam {
                node,
                name: name.to_owned(),
            })?;
        let value = definition
            .validate(value)
            .map_err(|message| WorkflowError::InvalidParam { node, message })?;
        if self.nodes[&node].params.get(name) != Some(&value) {
            self.record_edit();
            self.nodes
                .get_mut(&node)
                .expect("checked above")
                .params
                .set(name, value);
            self.touch();
        }
        Ok(())
    }

    /// Moves a node on the canvas. Does not change the [revision](Self::revision), but counts as
    /// an [edit](Self::edits) when the position changes.
    ///
    /// # Errors
    ///
    /// Fails with [`WorkflowError::UnknownNode`] when the node does not exist.
    pub fn set_position(&mut self, node: NodeId, position: [f32; 2]) -> Result<(), WorkflowError> {
        if self
            .nodes
            .get(&node)
            .ok_or(WorkflowError::UnknownNode(node))?
            .position
            == position
        {
            return Ok(());
        }
        self.record_edit();
        self.nodes.get_mut(&node).expect("checked above").position = position;
        self.edits += 1;
        Ok(())
    }

    /// Enables or disables a node. Disabled nodes are saved with the workflow but skipped by the
    /// executor. Setting the current state changes nothing.
    ///
    /// # Errors
    ///
    /// Fails with [`WorkflowError::UnknownNode`] when the node does not exist.
    pub fn set_enabled(&mut self, node: NodeId, enabled: bool) -> Result<(), WorkflowError> {
        let current = self
            .nodes
            .get(&node)
            .ok_or(WorkflowError::UnknownNode(node))?;
        if current.enabled == enabled {
            return Ok(());
        }
        self.record_edit();
        self.nodes.get_mut(&node).expect("checked above").enabled = enabled;
        self.touch();
        Ok(())
    }

    /// A canvas position for a node added without one: a column to the right of every existing
    /// node, so a pipeline built step by step reads from left to right.
    pub fn next_position(&self) -> [f32; 2] {
        const FIRST: [f32; 2] = [80.0, 120.0];
        const COLUMN_SPACING: f32 = 340.0;
        self.nodes
            .values()
            .map(|node| node.position[0])
            .reduce(f32::max)
            .map_or(FIRST, |x| [x + COLUMN_SPACING, FIRST[1]])
    }

    /// The nodes in an order where every node comes after the nodes that feed it. Among nodes
    /// that are ready at the same time, the lower identifier comes first.
    pub fn order(&self) -> Vec<NodeId> {
        let mut waiting: BTreeMap<NodeId, usize> = self
            .nodes
            .values()
            .map(|node| (node.id, node.inputs.iter().flatten().count()))
            .collect();
        let mut ready: BTreeSet<NodeId> = waiting
            .iter()
            .filter(|(_, count)| **count == 0)
            .map(|(id, _)| *id)
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(id) = ready.pop_first() {
            order.push(id);
            for node in self.nodes.values() {
                let uses = node
                    .inputs
                    .iter()
                    .flatten()
                    .filter(|connection| connection.node == id)
                    .count();
                if uses > 0 {
                    let count = waiting.get_mut(&node.id).expect("every node is counted");
                    *count -= uses;
                    if *count == 0 {
                        ready.insert(node.id);
                    }
                }
            }
        }
        order
    }

    fn touch(&mut self) {
        self.revision += 1;
        self.edits += 1;
    }

    pub(crate) fn clear_history(&mut self) {
        self.document_id = 0;
        self.next_document_id = 0;
        self.history = History::default();
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            nodes: self.nodes.clone(),
            document_id: self.document_id,
        }
    }

    fn record_edit(&mut self) {
        let snapshot = self.snapshot();
        if let Some(transaction) = &mut self.history.transaction {
            if !transaction.changed {
                transaction.before = Some(snapshot);
            }
            transaction.changed = true;
        } else {
            push_history(&mut self.history.undo, snapshot);
        }
        self.history.redo.clear();
        self.next_document_id += 1;
        self.document_id = self.next_document_id;
    }

    fn restore(&mut self, snapshot: Snapshot) {
        self.nodes = snapshot.nodes;
        self.document_id = snapshot.document_id;
        self.revision += 1;
        self.edits += 1;
    }

    /// Whether the output of `source` reaches `target`, directly or through other nodes. A node
    /// reaches itself.
    fn feeds(&self, source: NodeId, target: NodeId) -> bool {
        let mut pending = vec![target];
        let mut seen = BTreeSet::new();
        while let Some(id) = pending.pop() {
            if id == source {
                return true;
            }
            if seen.insert(id) {
                pending.extend(
                    self.nodes[&id]
                        .inputs
                        .iter()
                        .flatten()
                        .map(|connection| connection.node),
                );
            }
        }

        false
    }
}

fn push_history(history: &mut VecDeque<Snapshot>, snapshot: Snapshot) {
    if history.len() == HISTORY_LIMIT {
        history.pop_front();
    }
    history.push_back(snapshot);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain() -> (Workflow, NodeId, NodeId, NodeId) {
        let mut workflow = Workflow::new();
        let source = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
        let blur = workflow.add_node("filter.gaussian", [200.0, 0.0]).unwrap();
        let median = workflow.add_node("filter.median", [400.0, 0.0]).unwrap();
        workflow.connect(source, blur, 0).unwrap();
        workflow.connect(blur, median, 0).unwrap();
        (workflow, source, blur, median)
    }

    #[test]
    fn nodes_start_with_default_parameters_and_unconnected_ports() {
        let mut workflow = Workflow::new();

        let id = workflow.add_node("filter.mean", [10.0, 20.0]).unwrap();

        let node = workflow.node(id).unwrap();
        assert_eq!(node.operator().id, "filter.mean");
        assert_eq!(node.params().int("radius"), 2);
        assert_eq!(node.position(), [10.0, 20.0]);
        assert_eq!(node.inputs(), [None]);
        assert!(node.is_enabled());
        assert_eq!(
            workflow.add_node("filter.nothing", [0.0, 0.0]),
            Err(WorkflowError::UnknownOperator("filter.nothing".into()))
        );
    }

    #[test]
    fn identifiers_are_not_reused() {
        let mut workflow = Workflow::new();
        let first = workflow.add_node("filter.mean", [0.0, 0.0]).unwrap();
        workflow.remove_node(first).unwrap();

        let second = workflow.add_node("filter.mean", [0.0, 0.0]).unwrap();

        assert_ne!(first, second);
    }

    #[test]
    fn connecting_replaces_the_previous_connection_to_a_port() {
        let (mut workflow, source, blur, _) = chain();
        let other = workflow.add_node("source.random", [0.0, 100.0]).unwrap();

        workflow.connect(other, blur, 0).unwrap();

        assert_eq!(
            workflow.node(blur).unwrap().inputs(),
            [Some(Connection::new(other, 0))]
        );
        assert_eq!(
            workflow.edges().filter(|edge| edge.from == source).count(),
            0
        );
    }

    #[test]
    fn an_output_can_feed_several_nodes() {
        let (mut workflow, source, _, _) = chain();
        let second = workflow.add_node("filter.mean", [0.0, 0.0]).unwrap();

        workflow.connect(source, second, 0).unwrap();

        assert_eq!(
            workflow.edges().filter(|edge| edge.from == source).count(),
            2
        );
    }

    #[test]
    fn cycles_and_bad_ports_are_refused_without_changing_the_graph() {
        let (mut workflow, source, blur, median) = chain();
        let revision = workflow.revision();

        assert_eq!(workflow.connect(median, blur, 0), Err(WorkflowError::Cycle));
        assert_eq!(workflow.connect(blur, blur, 0), Err(WorkflowError::Cycle));
        assert_eq!(
            workflow.connect(blur, source, 0),
            Err(WorkflowError::UnknownPort {
                node: source,
                port: 0
            })
        );
        assert_eq!(
            workflow.connect(source, blur, 1),
            Err(WorkflowError::UnknownPort {
                node: blur,
                port: 1
            })
        );
        assert_eq!(
            workflow.connect(NodeId(99), blur, 0),
            Err(WorkflowError::UnknownNode(NodeId(99)))
        );
        assert_eq!(
            workflow.connect_ports(source, 1, blur, 0),
            Err(WorkflowError::UnknownOutputPort {
                node: source,
                port: 1
            })
        );
        assert_eq!(workflow.revision(), revision);
        assert_eq!(
            workflow.node(blur).unwrap().inputs(),
            [Some(Connection::new(source, 0))]
        );
    }

    #[test]
    fn incompatible_port_types_are_refused() {
        let mut workflow = Workflow::new();
        let src = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
        let otsu = workflow.add_node("threshold.otsu", [200.0, 0.0]).unwrap();
        let blur = workflow.add_node("filter.mean", [400.0, 0.0]).unwrap();
        workflow.connect(src, otsu, 0).unwrap();
        // Port 0 of threshold.otsu is Image (mask) -> valid.
        assert!(workflow.check_connect_ports(otsu, 0, blur, 0).is_ok());
        // Port 1 of threshold.otsu is Metrics -> rejected by Image input.
        assert_eq!(
            workflow.connect_ports(otsu, 1, blur, 0),
            Err(WorkflowError::TypeMismatch {
                from: otsu,
                from_port: 1,
                from_type: PortType::Metrics,
                to: blur,
                to_port: 0,
                to_type: PortType::Image,
            })
        );
    }

    #[test]
    fn removing_a_node_removes_its_connections() {
        let (mut workflow, _, blur, median) = chain();

        workflow.remove_node(blur).unwrap();

        assert_eq!(workflow.len(), 2);
        assert_eq!(workflow.node(median).unwrap().inputs(), [None]);
        assert_eq!(workflow.edges().count(), 0);
        assert_eq!(
            workflow.remove_node(blur),
            Err(WorkflowError::UnknownNode(blur))
        );
    }

    #[test]
    fn parameters_are_validated_and_normalized() {
        let (mut workflow, _, blur, _) = chain();

        workflow
            .set_param(blur, "sigma", ParamValue::Int(3))
            .unwrap();
        assert_eq!(workflow.node(blur).unwrap().params().float("sigma"), 3.0);

        let error = workflow
            .set_param(blur, "sigma", ParamValue::Float(-1.0))
            .unwrap_err();
        assert!(matches!(error, WorkflowError::InvalidParam { node, .. } if node == blur));
        assert!(matches!(
            workflow.set_param(blur, "radius", ParamValue::Int(1)),
            Err(WorkflowError::UnknownParam { .. })
        ));
        assert_eq!(workflow.node(blur).unwrap().params().float("sigma"), 3.0);
    }

    #[test]
    fn only_changes_that_matter_to_a_run_bump_the_revision() {
        let (mut workflow, source, blur, _) = chain();
        let revision = workflow.revision();

        workflow.set_position(blur, [5.0, 5.0]).unwrap();
        workflow.connect(source, blur, 0).unwrap();
        workflow
            .set_param(blur, "sigma", ParamValue::Float(1.5))
            .unwrap();
        workflow.disconnect(blur, 0).unwrap();
        workflow.disconnect(blur, 0).unwrap();

        assert_eq!(workflow.revision(), revision + 1);
        workflow
            .set_param(blur, "sigma", ParamValue::Float(2.0))
            .unwrap();
        assert_eq!(workflow.revision(), revision + 2);
    }

    #[test]
    fn moving_a_node_is_an_edit_but_not_a_revision() {
        let (mut workflow, _, blur, _) = chain();
        let (revision, edits) = (workflow.revision(), workflow.edits());

        workflow.set_position(blur, [200.0, 0.0]).unwrap();
        assert_eq!(workflow.edits(), edits);
        workflow.set_position(blur, [5.0, 5.0]).unwrap();

        assert_eq!(workflow.edits(), edits + 1);
        assert_eq!(workflow.revision(), revision);
    }

    #[test]
    fn enabling_a_node_changes_its_run_state_and_supports_undo() {
        let mut workflow = Workflow::new();
        let node = workflow.add_node("filter.mean", [0.0, 0.0]).unwrap();
        let (revision, edits) = (workflow.revision(), workflow.edits());

        workflow.set_enabled(node, false).unwrap();
        assert!(!workflow.node(node).unwrap().is_enabled());
        assert_eq!(workflow.revision(), revision + 1);
        assert_eq!(workflow.edits(), edits + 1);

        assert!(workflow.undo());
        assert!(workflow.node(node).unwrap().is_enabled());
        assert!(workflow.redo());
        assert!(!workflow.node(node).unwrap().is_enabled());
    }

    #[test]
    fn new_nodes_are_placed_in_a_column_right_of_the_existing_ones() {
        let mut workflow = Workflow::new();
        let first = workflow.next_position();
        workflow.add_node("source.random", first).unwrap();
        let second = workflow.next_position();
        workflow.add_node("filter.mean", second).unwrap();
        let third = workflow.next_position();

        assert!(first[0] < second[0] && second[0] < third[0]);
        assert_eq!(first[1], second[1]);
    }

    #[test]
    fn edits_can_be_undone_and_redone() {
        let mut workflow = Workflow::new();
        let source = workflow.add_node("source.random", [10.0, 20.0]).unwrap();
        workflow
            .set_param(source, "width", ParamValue::Int(48))
            .unwrap();

        assert!(workflow.undo());
        assert_eq!(workflow.node(source).unwrap().params().int("width"), 256);
        assert!(workflow.redo());
        assert_eq!(workflow.node(source).unwrap().params().int("width"), 48);
        assert!(workflow.undo());
        assert!(workflow.undo());
        assert!(workflow.is_empty());
        assert!(!workflow.can_undo());
    }

    #[test]
    fn a_transaction_is_one_history_step() {
        let mut workflow = Workflow::new();
        let node = workflow.add_node("source.random", [0.0, 0.0]).unwrap();

        workflow.begin_edit();
        workflow.set_position(node, [10.0, 0.0]).unwrap();
        workflow.set_position(node, [20.0, 5.0]).unwrap();
        workflow.end_edit();

        assert!(workflow.undo());
        assert_eq!(workflow.node(node).unwrap().position(), [0.0, 0.0]);
        assert!(workflow.undo());
        assert!(workflow.is_empty());
    }

    #[test]
    fn rejected_and_unchanged_edits_do_not_enter_history() {
        let mut workflow = Workflow::new();
        let node = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
        workflow.clear_history();

        assert!(workflow.set_position(node, [0.0, 0.0]).is_ok());
        assert!(workflow.connect(node, node, 0).is_err());
        assert!(!workflow.can_undo());
    }

    #[test]
    fn a_new_edit_after_undo_does_not_reuse_ids_or_document_ids() {
        let mut workflow = Workflow::new();
        let first = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
        let first_document = workflow.document_id();
        workflow.undo();

        let second = workflow.add_node("source.random", [20.0, 0.0]).unwrap();

        assert_ne!(first, second);
        assert_ne!(first_document, workflow.document_id());
        assert!(!workflow.can_redo());
    }

    #[test]
    fn workflow_clones_are_snapshots_without_history() {
        let mut workflow = Workflow::new();
        workflow.add_node("source.random", [0.0, 0.0]).unwrap();

        let cloned = workflow.clone();

        assert!(workflow.can_undo());
        assert!(!cloned.can_undo());
    }

    #[test]
    fn order_puts_every_node_after_its_inputs() {
        let (mut workflow, source, blur, median) = chain();
        let late = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
        workflow.connect(late, blur, 0).unwrap();

        let order = workflow.order();

        assert_eq!(order.len(), 4);
        let position = |id| order.iter().position(|candidate| *candidate == id).unwrap();
        assert!(position(late) < position(blur));
        assert!(position(blur) < position(median));
        assert!(order.contains(&source));
    }
}
