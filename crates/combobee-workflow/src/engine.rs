//! Running a workflow: the [`Executor`] that evaluates a graph, and the [`Engine`] that runs it on
//! a worker thread.
//!
//! An evaluation visits the nodes in [`Workflow::order`], and the first enabled node that cannot
//! run stops it: later nodes are reported [`NodeStatus::Blocked`], and a live run ends. Disabled
//! nodes and their dependents are [`NodeStatus::Skipped`] without stopping the rest of the run. An
//! ended source is not an error; it blocks its dependents while independent branches still run.
//! The executor keeps one open source per source node between evaluations, reopening it when its
//! operator or parameters change.
//!
//! The engine evaluates on its own worker thread and its methods only queue a command, so the UI
//! thread never waits. Uncollected reports are replaced rather than queued, so live mode drops
//! frames instead of falling behind.

use std::any::Any;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use combobee_vision::image::Image;
use combobee_vision::preview::{self, Rgba};
use combobee_vision::source::ImageSource;

use super::data::{MetricValue, Metrics, Payload, Table};
use super::graph::{Node, NodeId, Workflow};
use super::operator::{Behavior, Params, SourceFactory, StatefulFactory, StatefulOp, TransformFn};

/// The longer side of the thumbnails stored in reports, in pixels.
pub const THUMBNAIL_SIDE: u32 = 192;

/// Called from the worker thread whenever a report is ready, so it must be cheap and thread-safe.
pub type Wake = Arc<dyn Fn() + Send + Sync>;

/// What happened to one node in an evaluation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NodeStatus {
    /// The node produced its outputs.
    Done,
    /// The node ran and failed, with a message for the user.
    Failed(String),
    /// The node could not run because of its inputs, with the reason.
    Blocked(String),
    /// The node was skipped because an upstream conditional branch was inactive or a loop ran
    /// zero iterations.
    Skipped,
    /// The source has no more frames.
    Ended,
}

/// The outcome of one node in one evaluation.
#[derive(Clone, Debug)]
pub struct NodeReport {
    pub status: NodeStatus,
    /// How long the node took; zero for a blocked or skipped node.
    pub duration: Duration,
    /// The index of the frame a source node pulled.
    pub frame: Option<u64>,
    /// The outputs in port order, populated when the status is [`NodeStatus::Done`].
    pub outputs: Vec<Payload>,
    /// Output port indices suppressed on this run (e.g. an untaken branch of `control.branch`).
    pub inactive_outputs: Vec<usize>,
    /// A small display copy of the first image output, at most [`THUMBNAIL_SIDE`] pixels on its
    /// longer side.
    pub thumbnail: Option<Arc<Rgba>>,
}

impl NodeReport {
    /// Returns whether output port `port` is present and active on this run.
    pub fn is_output_active(&self, port: usize) -> bool {
        port < self.outputs.len() && !self.inactive_outputs.contains(&port)
    }

    /// Returns the active output payload at `port`, if present.
    pub fn output(&self, port: usize) -> Option<&Payload> {
        if self.inactive_outputs.contains(&port) {
            return None;
        }
        self.outputs.get(port)
    }

    /// Returns the first active image output produced by this node, if any.
    pub fn image(&self) -> Option<&Arc<Image>> {
        self.outputs
            .iter()
            .enumerate()
            .filter(|(port, _)| !self.inactive_outputs.contains(port))
            .find_map(|(_, payload)| payload.as_image())
    }
}

/// The result of evaluating a whole workflow.
#[derive(Clone, Debug)]
pub struct Report {
    /// Counts evaluations of one executor, starting at 1.
    pub sequence: u64,
    /// The [`Workflow::revision`] of the workflow snapshot that produced this report.
    pub revision: u64,
    /// Identifies the [`run_once`](Engine::run_once) call that produced the report; `None` for a
    /// live evaluation.
    pub ticket: Option<u64>,
    pub live: bool,
    pub elapsed: Duration,
    /// One entry for every node of the evaluated workflow.
    pub nodes: BTreeMap<NodeId, NodeReport>,
}

impl Report {
    /// Whether any source has run out of frames.
    pub fn ended(&self) -> bool {
        self.nodes
            .values()
            .any(|node| node.status == NodeStatus::Ended)
    }

    /// Whether some node failed or could not run, so the evaluation stopped early.
    pub fn errored(&self) -> bool {
        self.nodes
            .values()
            .any(|node| matches!(node.status, NodeStatus::Failed(_) | NodeStatus::Blocked(_)))
    }
}

struct OpenSource {
    operator: &'static str,
    params: Params,
    source: Box<dyn ImageSource>,
}

struct OpenState {
    operator: &'static str,
    params: Params,
    state: Box<dyn StatefulOp>,
}

enum Outcome {
    Outputs(Vec<Payload>, Option<u64>, Vec<usize>),
    Failed(String),
    Blocked(String),
    Skipped,
    Ended,
}

enum InputFetch<'a> {
    Ready(Vec<&'a Payload>),
    Skipped,
    Blocked(String),
}

struct LoopRegion {
    start: NodeId,
    end: NodeId,
    body: Vec<NodeId>,
}

struct LoopContext {
    data: Payload,
    items: Vec<Metrics>,
}

/// Evaluates workflows and owns the sources and stateful operator sessions they keep open. See
/// the [module documentation](self).
#[derive(Default)]
pub struct Executor {
    sources: BTreeMap<NodeId, OpenSource>,
    states: BTreeMap<NodeId, OpenState>,
    sequence: u64,
}

impl Executor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluates every node of `workflow` once. Blocks until all operators finish.
    ///
    /// The evaluation stops at the first enabled node that fails or cannot run: the nodes after it
    /// in the order are not run and are reported [`NodeStatus::Blocked`] with the reason. Disabled
    /// nodes and inactive conditional branches are reported [`NodeStatus::Skipped`] without
    /// halting the run. The report's `ticket` is `None` and `live` is false; the caller sets them.
    pub fn run(&mut self, workflow: &Workflow) -> Report {
        let started = Instant::now();
        self.sequence += 1;
        self.sources.retain(|id, open| {
            workflow.node(*id).is_some_and(|node| {
                node.operator().id == open.operator && *node.params() == open.params
            })
        });
        self.states.retain(|id, open| {
            workflow.node(*id).is_some_and(|node| {
                node.operator().id == open.operator && *node.params() == open.params
            })
        });

        let order = workflow.order();
        let regions = find_loop_regions(workflow, &order);
        let region_by_end: BTreeMap<NodeId, usize> = regions
            .iter()
            .enumerate()
            .map(|(idx, r)| (r.end, idx))
            .collect();
        let paired_starts: BTreeSet<NodeId> = regions.iter().map(|r| r.start).collect();
        let deferred_body: BTreeSet<NodeId> = regions
            .iter()
            .flat_map(|r| r.body.iter().copied())
            .collect();

        let mut nodes: BTreeMap<NodeId, NodeReport> = BTreeMap::new();
        let mut pending_loops: BTreeMap<NodeId, LoopContext> = BTreeMap::new();
        // Set when a node fails or is blocked, with the reason the rest of the order did not run.
        let mut stopped: Option<String> = None;

        for id in order {
            if deferred_body.contains(&id) {
                continue;
            }
            let node = workflow.node(id).expect("the order lists existing nodes");
            if let Some(reason) = &stopped {
                if let Some(&region_idx) = region_by_end.get(&id) {
                    for &body_id in &regions[region_idx].body {
                        nodes.insert(
                            body_id,
                            without_output(NodeStatus::Blocked(reason.clone()), Duration::ZERO),
                        );
                    }
                }
                nodes.insert(
                    id,
                    without_output(NodeStatus::Blocked(reason.clone()), Duration::ZERO),
                );
                continue;
            }

            if let Some(&region_idx) = region_by_end.get(&id) {
                let region = &regions[region_idx];
                self.run_loop_region(
                    workflow,
                    region,
                    &mut nodes,
                    &mut pending_loops,
                    &mut stopped,
                );
                continue;
            }

            if paired_starts.contains(&id) {
                let node_started = Instant::now();
                let (outcome, ctx) = if node.is_enabled() {
                    prepare_loop_start(node, &nodes)
                } else {
                    (Outcome::Skipped, None)
                };
                let duration = match &outcome {
                    Outcome::Blocked(_) | Outcome::Skipped => Duration::ZERO,
                    _ => node_started.elapsed(),
                };
                let entry = node_report(outcome, duration);
                if let Some(ctx) = ctx {
                    pending_loops.insert(id, ctx);
                }
                if let NodeStatus::Failed(_) | NodeStatus::Blocked(_) = entry.status {
                    stopped = Some(format!(
                        "not run: the evaluation stopped after \"{}\" could not run",
                        node.operator().title.english
                    ));
                }
                nodes.insert(id, entry);
                continue;
            }

            let entry = self.eval_node(node, &nodes);
            if let NodeStatus::Failed(_) | NodeStatus::Blocked(_) = entry.status {
                stopped = Some(format!(
                    "not run: the evaluation stopped after \"{}\" could not run",
                    node.operator().title.english
                ));
            }
            nodes.insert(id, entry);
        }

        Report {
            sequence: self.sequence,
            revision: workflow.revision(),
            ticket: None,
            live: false,
            elapsed: started.elapsed(),
            nodes,
        }
    }

    fn eval_node(&mut self, node: &Node, done: &BTreeMap<NodeId, NodeReport>) -> NodeReport {
        let node_started = Instant::now();
        if !node.is_enabled() {
            return node_report(Outcome::Skipped, Duration::ZERO);
        }
        let outcome = match node.operator().behavior {
            Behavior::Source(open) => self.pull(node, open),
            Behavior::Transform(run) => transform(node, run, done),
            Behavior::Stateful(open) => self.run_stateful(node, open, done),
            Behavior::Branch => eval_branch(node, done),
            Behavior::Merge => eval_merge(node, done),
            Behavior::LoopForEach | Behavior::LoopRepeat => eval_unpaired_loop_start(node, done),
            Behavior::LoopEnd => eval_unpaired_loop_end(node, done),
        };
        let duration = match &outcome {
            Outcome::Blocked(_) | Outcome::Skipped => Duration::ZERO,
            _ => node_started.elapsed(),
        };
        node_report(outcome, duration)
    }

    fn run_loop_region(
        &mut self,
        workflow: &Workflow,
        region: &LoopRegion,
        nodes: &mut BTreeMap<NodeId, NodeReport>,
        pending_loops: &mut BTreeMap<NodeId, LoopContext>,
        stopped: &mut Option<String>,
    ) {
        let end_node = workflow
            .node(region.end)
            .expect("loop end node exists in workflow");
        let Some(ctx) = pending_loops.remove(&region.start) else {
            let start_status = nodes
                .get(&region.start)
                .map(|r| &r.status)
                .cloned()
                .unwrap_or(NodeStatus::Skipped);
            let propagated = match start_status {
                NodeStatus::Skipped => NodeStatus::Skipped,
                NodeStatus::Ended => NodeStatus::Blocked("upstream loop source ended".into()),
                NodeStatus::Failed(msg) | NodeStatus::Blocked(msg) => NodeStatus::Blocked(msg),
                NodeStatus::Done => NodeStatus::Skipped,
            };
            for &body_id in &region.body {
                nodes.insert(body_id, without_output(propagated.clone(), Duration::ZERO));
            }
            nodes.insert(
                region.end,
                without_output(propagated.clone(), Duration::ZERO),
            );
            if let NodeStatus::Blocked(reason) = propagated {
                *stopped = Some(reason);
            }
            return;
        };

        let loop_started = Instant::now();
        let total_iterations = ctx.items.len();

        if total_iterations == 0 {
            for &body_id in &region.body {
                nodes.insert(body_id, without_output(NodeStatus::Skipped, Duration::ZERO));
            }
            if !end_node.is_enabled() {
                nodes.insert(
                    region.end,
                    without_output(NodeStatus::Skipped, Duration::ZERO),
                );
                return;
            }
            let (table, summary) =
                build_loop_end_outputs(&[], 0, 0, end_node.params().text("pass_metric"));
            let outcome = validate_outputs(
                end_node,
                vec![
                    Payload::Table(Arc::new(table)),
                    Payload::Metrics(Arc::new(summary)),
                ],
            );
            nodes.insert(region.end, node_report(outcome, loop_started.elapsed()));
            return;
        }

        let mut body_durations: BTreeMap<NodeId, Duration> = BTreeMap::new();
        let mut collected_rows: Vec<(usize, Metrics)> = Vec::new();
        let mut skipped_count: usize = 0;

        for (iter_idx, item_metrics) in ctx.items.into_iter().enumerate() {
            let start_report = node_report(
                Outcome::Outputs(
                    vec![ctx.data.clone(), Payload::Metrics(Arc::new(item_metrics))],
                    None,
                    Vec::new(),
                ),
                nodes
                    .get(&region.start)
                    .map_or(Duration::ZERO, |r| r.duration),
            );
            nodes.insert(region.start, start_report);

            let mut iter_stopped: Option<String> = None;
            for &body_id in &region.body {
                let body_node = workflow
                    .node(body_id)
                    .expect("loop body node exists in workflow");
                if let Some(reason) = &iter_stopped {
                    nodes.insert(
                        body_id,
                        without_output(NodeStatus::Blocked(reason.clone()), Duration::ZERO),
                    );
                    continue;
                }
                let mut report = self.eval_node(body_node, nodes);
                let total_dur = body_durations.entry(body_id).or_insert(Duration::ZERO);
                *total_dur += report.duration;
                report.duration = *total_dur;
                if let NodeStatus::Failed(_) | NodeStatus::Blocked(_) = report.status {
                    iter_stopped = Some(format!(
                        "not run: the evaluation stopped after \"{}\" could not run",
                        body_node.operator().title.english
                    ));
                }
                nodes.insert(body_id, report);
            }

            if let Some(reason) = iter_stopped {
                nodes.insert(
                    region.end,
                    without_output(NodeStatus::Blocked(reason.clone()), Duration::ZERO),
                );
                *stopped = Some(reason);
                return;
            }

            if !end_node.is_enabled() {
                continue;
            }

            match collect_inputs(end_node, nodes) {
                InputFetch::Ready(inputs) => {
                    let Some(metrics) = inputs.first().and_then(|p| p.as_metrics()) else {
                        let msg = "loop end input \"item\" is not a Metrics payload".to_owned();
                        nodes.insert(
                            region.end,
                            without_output(NodeStatus::Failed(msg), loop_started.elapsed()),
                        );
                        *stopped = Some(format!(
                            "not run: the evaluation stopped after \"{}\" could not run",
                            end_node.operator().title.english
                        ));
                        return;
                    };
                    collected_rows.push((iter_idx, (**metrics).clone()));
                }
                InputFetch::Skipped => {
                    skipped_count += 1;
                }
                InputFetch::Blocked(reason) => {
                    nodes.insert(
                        region.end,
                        without_output(NodeStatus::Blocked(reason), Duration::ZERO),
                    );
                    *stopped = Some(format!(
                        "not run: the evaluation stopped after \"{}\" could not run",
                        end_node.operator().title.english
                    ));
                    return;
                }
            }
        }

        if !end_node.is_enabled() {
            nodes.insert(
                region.end,
                without_output(NodeStatus::Skipped, Duration::ZERO),
            );
            return;
        }
        let (table, summary) = build_loop_end_outputs(
            &collected_rows,
            total_iterations,
            skipped_count,
            end_node.params().text("pass_metric"),
        );
        let outcome = validate_outputs(
            end_node,
            vec![
                Payload::Table(Arc::new(table)),
                Payload::Metrics(Arc::new(summary)),
            ],
        );
        nodes.insert(region.end, node_report(outcome, loop_started.elapsed()));
    }

    fn pull(&mut self, node: &Node, open: SourceFactory) -> Outcome {
        let open_source = match self.sources.entry(node.id()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => match open(node.params()) {
                Ok(source) => entry.insert(OpenSource {
                    operator: node.operator().id,
                    params: node.params().clone(),
                    source,
                }),
                Err(error) => return Outcome::Failed(error.to_string()),
            },
        };
        match panic::catch_unwind(AssertUnwindSafe(|| open_source.source.next_frame())) {
            Ok(Ok(Some(frame))) => Outcome::Outputs(
                vec![Payload::Image(Arc::new(frame.image))],
                Some(frame.index),
                Vec::new(),
            ),
            Ok(Ok(None)) => Outcome::Ended,
            Ok(Err(error)) => Outcome::Failed(error.to_string()),
            Err(payload) => {
                self.sources.remove(&node.id());
                Outcome::Failed(panic_message(payload.as_ref()))
            }
        }
    }

    fn run_stateful(
        &mut self,
        node: &Node,
        open: StatefulFactory,
        done: &BTreeMap<NodeId, NodeReport>,
    ) -> Outcome {
        let inputs = match collect_inputs(node, done) {
            InputFetch::Ready(inputs) => inputs,
            InputFetch::Skipped => return Outcome::Skipped,
            InputFetch::Blocked(reason) => return Outcome::Blocked(reason),
        };
        let open_state = match self.states.entry(node.id()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => match open(node.params()) {
                Ok(state) => entry.insert(OpenState {
                    operator: node.operator().id,
                    params: node.params().clone(),
                    state,
                }),
                Err(message) => return Outcome::Failed(message),
            },
        };
        match panic::catch_unwind(AssertUnwindSafe(|| {
            open_state.state.run(node.params(), &inputs)
        })) {
            Ok(Ok(outputs)) => validate_outputs(node, outputs),
            Ok(Err(message)) => Outcome::Failed(message),
            Err(payload) => {
                self.states.remove(&node.id());
                Outcome::Failed(panic_message(payload.as_ref()))
            }
        }
    }
}

fn collect_inputs<'a>(node: &Node, done: &'a BTreeMap<NodeId, NodeReport>) -> InputFetch<'a> {
    let mut inputs = Vec::with_capacity(node.inputs().len());
    for (port, upstream) in node.inputs().iter().enumerate() {
        let port_def = node.operator().inputs[port];
        let Some(connection) = upstream else {
            return InputFetch::Blocked(format!("input \"{}\" is not connected", port_def.name));
        };
        let Some(up_report) = done.get(&connection.node) else {
            return InputFetch::Blocked(format!("input \"{}\" has no output", port_def.name));
        };
        if up_report.status == NodeStatus::Skipped
            || (up_report.status == NodeStatus::Done
                && !up_report.is_output_active(connection.port))
        {
            return InputFetch::Skipped;
        }
        match up_report.output(connection.port) {
            Some(payload) => inputs.push(payload),
            None => {
                return InputFetch::Blocked(format!("input \"{}\" has no output", port_def.name));
            }
        }
    }
    InputFetch::Ready(inputs)
}

fn eval_branch(node: &Node, done: &BTreeMap<NodeId, NodeReport>) -> Outcome {
    let inputs = match collect_inputs(node, done) {
        InputFetch::Ready(inputs) => inputs,
        InputFetch::Skipped => return Outcome::Skipped,
        InputFetch::Blocked(reason) => return Outcome::Blocked(reason),
    };
    let Some(cond_metrics) = inputs[0].as_metrics() else {
        return Outcome::Failed("input \"condition\" is not a Metrics payload".into());
    };
    let cond = match read_bool_metric(cond_metrics, node.params().text("metric")) {
        Ok(b) => b,
        Err(msg) => return Outcome::Failed(msg),
    };
    let data = inputs[1].clone();
    let inactive = if cond { vec![1] } else { vec![0] };
    Outcome::Outputs(vec![data.clone(), data], None, inactive)
}

fn eval_merge(node: &Node, done: &BTreeMap<NodeId, NodeReport>) -> Outcome {
    let mut active: Option<Payload> = None;
    let mut saw_skipped = false;
    for (port, upstream) in node.inputs().iter().enumerate() {
        let port_def = node.operator().inputs[port];
        let Some(connection) = upstream else {
            return Outcome::Blocked(format!("input \"{}\" is not connected", port_def.name));
        };
        let Some(up_report) = done.get(&connection.node) else {
            return Outcome::Blocked(format!("input \"{}\" has no output", port_def.name));
        };
        if up_report.status == NodeStatus::Skipped
            || (up_report.status == NodeStatus::Done
                && !up_report.is_output_active(connection.port))
        {
            saw_skipped = true;
            continue;
        }
        if let Some(payload) = up_report.output(connection.port) {
            if active.is_none() {
                active = Some(payload.clone());
            }
        } else {
            return Outcome::Blocked(format!("input \"{}\" has no output", port_def.name));
        }
    }
    match active {
        Some(payload) => Outcome::Outputs(vec![payload], None, Vec::new()),
        None if saw_skipped => Outcome::Skipped,
        None => Outcome::Blocked("no active input for merge".into()),
    }
}

fn build_loop_items(node: &Node, inputs: &[&Payload]) -> Result<(Payload, Vec<Metrics>), String> {
    let data = inputs[0].clone();
    match node.operator().behavior {
        Behavior::LoopForEach => {
            let table = inputs
                .get(1)
                .and_then(|p| p.as_table())
                .ok_or_else(|| "input \"table\" is not a Table payload".to_owned())?;
            let limit = node.params().int("max_iterations").max(0) as usize;
            let count = table.rows().len().min(limit);
            let mut items = Vec::with_capacity(count);
            for (i, row) in table.rows().iter().take(count).enumerate() {
                let mut m = Metrics::new();
                m.insert("index", MetricValue::Int(i as i64));
                m.insert("count", MetricValue::Int(count as i64));
                m.insert("is_first", MetricValue::Bool(i == 0));
                m.insert("is_last", MetricValue::Bool(i + 1 == count));
                for (col, val) in table.columns().iter().zip(row.iter()) {
                    m.insert(col.clone(), val.clone());
                }
                items.push(m);
            }
            Ok((data, items))
        }
        Behavior::LoopRepeat => {
            let count = node.params().int("count").max(0) as usize;
            let mut items = Vec::with_capacity(count);
            for i in 0..count {
                let mut m = Metrics::new();
                m.insert("index", MetricValue::Int(i as i64));
                m.insert("count", MetricValue::Int(count as i64));
                m.insert("is_first", MetricValue::Bool(i == 0));
                m.insert("is_last", MetricValue::Bool(i + 1 == count));
                items.push(m);
            }
            Ok((data, items))
        }
        _ => Err("node is not a loop start operator".into()),
    }
}

fn prepare_loop_start(
    node: &Node,
    done: &BTreeMap<NodeId, NodeReport>,
) -> (Outcome, Option<LoopContext>) {
    let inputs = match collect_inputs(node, done) {
        InputFetch::Ready(inputs) => inputs,
        InputFetch::Skipped => return (Outcome::Skipped, None),
        InputFetch::Blocked(reason) => return (Outcome::Blocked(reason), None),
    };
    match build_loop_items(node, &inputs) {
        Ok((data, items)) => {
            let preview_item = items.first().cloned().unwrap_or_else(|| {
                let mut m = Metrics::new();
                m.insert("index", MetricValue::Int(-1));
                m.insert("count", MetricValue::Int(0));
                m
            });
            (
                Outcome::Outputs(
                    vec![data.clone(), Payload::Metrics(Arc::new(preview_item))],
                    None,
                    Vec::new(),
                ),
                Some(LoopContext { data, items }),
            )
        }
        Err(msg) => (Outcome::Failed(msg), None),
    }
}

fn eval_unpaired_loop_start(node: &Node, done: &BTreeMap<NodeId, NodeReport>) -> Outcome {
    let inputs = match collect_inputs(node, done) {
        InputFetch::Ready(inputs) => inputs,
        InputFetch::Skipped => return Outcome::Skipped,
        InputFetch::Blocked(reason) => return Outcome::Blocked(reason),
    };
    match build_loop_items(node, &inputs) {
        Ok((data, items)) => {
            let Some(first) = items.into_iter().next() else {
                return Outcome::Skipped;
            };
            Outcome::Outputs(
                vec![data, Payload::Metrics(Arc::new(first))],
                None,
                Vec::new(),
            )
        }
        Err(msg) => Outcome::Failed(msg),
    }
}

fn eval_unpaired_loop_end(node: &Node, done: &BTreeMap<NodeId, NodeReport>) -> Outcome {
    let inputs = match collect_inputs(node, done) {
        InputFetch::Ready(inputs) => inputs,
        InputFetch::Skipped => return Outcome::Skipped,
        InputFetch::Blocked(reason) => return Outcome::Blocked(reason),
    };
    let Some(metrics) = inputs.first().and_then(|p| p.as_metrics()) else {
        return Outcome::Failed("loop end input \"item\" is not a Metrics payload".into());
    };
    let (table, summary) = build_loop_end_outputs(
        &[(0, (**metrics).clone())],
        1,
        0,
        node.params().text("pass_metric"),
    );
    validate_outputs(
        node,
        vec![
            Payload::Table(Arc::new(table)),
            Payload::Metrics(Arc::new(summary)),
        ],
    )
}

fn build_loop_end_outputs(
    rows: &[(usize, Metrics)],
    total_iterations: usize,
    skipped_count: usize,
    pass_metric: &str,
) -> (Table, Metrics) {
    let mut keys: BTreeSet<String> = BTreeSet::new();
    for (_, m) in rows {
        for (k, _) in m.iter() {
            keys.insert(k.to_owned());
        }
    }
    let mut columns = Vec::with_capacity(1 + keys.len());
    columns.push("iteration".to_owned());
    columns.extend(keys.iter().cloned());

    let mut table = Table::new(columns);
    let mut pass_count = 0i64;
    let mut fail_count = 0i64;
    let pass_key = pass_metric.trim();
    for (iter_idx, m) in rows {
        let mut row = Vec::with_capacity(1 + keys.len());
        row.push(MetricValue::Int(*iter_idx as i64));
        for k in &keys {
            row.push(
                m.get(k)
                    .cloned()
                    .unwrap_or_else(|| MetricValue::Text(String::new())),
            );
        }
        table.push_row(row);
        if !pass_key.is_empty()
            && let Some(val) = m.get(pass_key)
        {
            match val {
                MetricValue::Bool(true) => pass_count += 1,
                MetricValue::Bool(false) => fail_count += 1,
                MetricValue::Int(v) => {
                    if *v != 0 {
                        pass_count += 1;
                    } else {
                        fail_count += 1;
                    }
                }
                MetricValue::Float(v) => {
                    if *v != 0.0 {
                        pass_count += 1;
                    } else {
                        fail_count += 1;
                    }
                }
                MetricValue::Text(_) => {}
            }
        }
    }

    let mut summary = Metrics::new();
    summary.insert("iterations", MetricValue::Int(total_iterations as i64));
    summary.insert("collected_count", MetricValue::Int(rows.len() as i64));
    summary.insert("skipped_count", MetricValue::Int(skipped_count as i64));
    summary.insert("pass_count", MetricValue::Int(pass_count));
    summary.insert("fail_count", MetricValue::Int(fail_count));
    summary.insert("all_passed", MetricValue::Bool(fail_count == 0));
    (table, summary)
}

fn find_loop_regions(workflow: &Workflow, order: &[NodeId]) -> Vec<LoopRegion> {
    let mut forward: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    let mut backward: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for &id in order {
        let node = workflow.node(id).expect("order lists existing nodes");
        for conn in node.inputs().iter().flatten() {
            forward.entry(conn.node).or_default().push(id);
            backward.entry(id).or_default().push(conn.node);
        }
    }

    let mut regions = Vec::new();
    for &end_id in order {
        let end_node = workflow.node(end_id).expect("order lists existing nodes");
        if !matches!(end_node.operator().behavior, Behavior::LoopEnd) {
            continue;
        }
        let ancestors = reachable(end_id, &backward);
        let start_id = order.iter().rev().copied().find(|&cand| {
            ancestors.contains(&cand)
                && matches!(
                    workflow.node(cand).unwrap().operator().behavior,
                    Behavior::LoopForEach | Behavior::LoopRepeat
                )
        });
        let Some(start) = start_id else {
            continue;
        };
        let descendants = reachable(start, &forward);
        let body: Vec<NodeId> = order
            .iter()
            .copied()
            .filter(|&id| {
                id != start && id != end_id && descendants.contains(&id) && ancestors.contains(&id)
            })
            .collect();
        regions.push(LoopRegion {
            start,
            end: end_id,
            body,
        });
    }
    regions
}

fn reachable(start: NodeId, adj: &BTreeMap<NodeId, Vec<NodeId>>) -> BTreeSet<NodeId> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![start];
    while let Some(cur) = stack.pop() {
        if let Some(nexts) = adj.get(&cur) {
            for &next in nexts {
                if visited.insert(next) {
                    stack.push(next);
                }
            }
        }
    }
    visited
}

pub(crate) fn read_bool_metric(metrics: &Metrics, key: &str) -> Result<bool, String> {
    let key = key.trim();
    let raw = metrics
        .get(key)
        .or_else(|| {
            if key == "condition" {
                metrics.get("passed").or_else(|| metrics.get("aligned"))
            } else {
                None
            }
        })
        .ok_or_else(|| format!("input metrics missing boolean key \"{key}\""))?;
    match raw {
        MetricValue::Bool(b) => Ok(*b),
        MetricValue::Int(i) => Ok(*i != 0),
        MetricValue::Float(f) => Ok(*f != 0.0),
        MetricValue::Text(s) => match s.to_ascii_lowercase().as_str() {
            "true" | "ok" | "pass" | "passed" | "1" => Ok(true),
            "false" | "ng" | "fail" | "failed" | "0" => Ok(false),
            _ => Err(format!("metric \"{key}\" is not boolean: {raw}")),
        },
    }
}

fn validate_outputs(node: &Node, outputs: Vec<Payload>) -> Outcome {
    let expected = node.operator().outputs;
    if outputs.len() != expected.len() {
        return Outcome::Failed(format!(
            "operator produced {} output(s), expected {}",
            outputs.len(),
            expected.len()
        ));
    }
    for (index, (payload, port_def)) in outputs.iter().zip(expected).enumerate() {
        if !port_def.kind.accepts(payload.kind()) {
            return Outcome::Failed(format!(
                "output {index} (\"{}\") produced {}, expected {}",
                port_def.name,
                payload.kind(),
                port_def.kind
            ));
        }
    }
    Outcome::Outputs(outputs, None, Vec::new())
}

fn transform(node: &Node, run: TransformFn, done: &BTreeMap<NodeId, NodeReport>) -> Outcome {
    let inputs = match collect_inputs(node, done) {
        InputFetch::Ready(inputs) => inputs,
        InputFetch::Skipped => return Outcome::Skipped,
        InputFetch::Blocked(reason) => return Outcome::Blocked(reason),
    };
    match panic::catch_unwind(AssertUnwindSafe(|| run(node.params(), &inputs))) {
        Ok(Ok(outputs)) => validate_outputs(node, outputs),
        Ok(Err(message)) => Outcome::Failed(message),
        Err(payload) => Outcome::Failed(panic_message(payload.as_ref())),
    }
}

fn node_report(outcome: Outcome, duration: Duration) -> NodeReport {
    match outcome {
        Outcome::Outputs(outputs, frame, inactive_outputs) => {
            let thumbnail = outputs
                .iter()
                .enumerate()
                .filter(|(port, _)| !inactive_outputs.contains(port))
                .find_map(|(_, payload)| payload.as_image())
                .map(|image| Arc::new(preview::thumbnail(image, THUMBNAIL_SIDE)));
            NodeReport {
                status: NodeStatus::Done,
                duration,
                frame,
                outputs,
                inactive_outputs,
                thumbnail,
            }
        }
        Outcome::Failed(message) => without_output(NodeStatus::Failed(message), duration),
        Outcome::Blocked(message) => without_output(NodeStatus::Blocked(message), duration),
        Outcome::Skipped => without_output(NodeStatus::Skipped, duration),
        Outcome::Ended => without_output(NodeStatus::Ended, duration),
    }
}

fn without_output(status: NodeStatus, duration: Duration) -> NodeReport {
    NodeReport {
        status,
        duration,
        frame: None,
        outputs: Vec::new(),
        inactive_outputs: Vec::new(),
        thumbnail: None,
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    let detail = payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned());
    match detail {
        Some(detail) => format!("the operator panicked: {detail}"),
        None => "the operator panicked".into(),
    }
}

enum Command {
    Run { workflow: Workflow, ticket: u64 },
    StartLive { workflow: Workflow },
    Update(Workflow),
    StopLive,
    Shutdown,
}

struct Shared {
    mailbox: Mutex<Option<Report>>,
    /// Run-once commands queued or running.
    pending: AtomicUsize,
    live: AtomicBool,
    shutdown: AtomicBool,
    wake: Wake,
}

impl Shared {
    fn mailbox(&self) -> MutexGuard<'_, Option<Report>> {
        self.mailbox.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn publish(&self, mut report: Report) {
        {
            let mut slot = self.mailbox();
            // A newer report may replace an uncollected one, but not the ticket of a requested
            // run, which a caller is waiting for.
            if report.ticket.is_none()
                && let Some(previous) = slot.as_ref()
            {
                report.ticket = previous.ticket;
            }
            *slot = Some(report);
        }
        (self.wake)();
    }
}

/// What the engine is doing right now.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EngineState {
    Idle,
    /// A run requested with [`Engine::run_once`] has not finished.
    Running,
    Live,
}

/// Runs workflows on a worker thread. See the [module documentation](self).
///
/// Dropping the engine stops the worker after its current evaluation and waits for it.
pub struct Engine {
    commands: mpsc::Sender<Command>,
    shared: Arc<Shared>,
    tickets: u64,
    worker: Option<JoinHandle<()>>,
}

impl Engine {
    /// Starts the worker thread. `wake` is called from it whenever a report is ready.
    pub fn new(wake: Wake) -> Self {
        let (commands, receiver) = mpsc::channel();
        let shared = Arc::new(Shared {
            mailbox: Mutex::new(None),
            pending: AtomicUsize::new(0),
            live: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            wake,
        });
        let worker = std::thread::Builder::new()
            .name("combobee-engine".into())
            .spawn({
                let shared = shared.clone();
                move || work(receiver, &shared)
            })
            .expect("the operating system can start a thread");
        Self {
            commands,
            shared,
            tickets: 0,
            worker: Some(worker),
        }
    }

    pub fn state(&self) -> EngineState {
        if self.shared.live.load(Ordering::Acquire) {
            EngineState::Live
        } else if self.shared.pending.load(Ordering::Acquire) > 0 {
            EngineState::Running
        } else {
            EngineState::Idle
        }
    }

    /// Evaluates a snapshot of `workflow` once and returns the ticket its report will carry.
    pub fn run_once(&mut self, workflow: Workflow) -> u64 {
        self.tickets += 1;
        let ticket = self.tickets;
        self.shared.pending.fetch_add(1, Ordering::AcqRel);
        self.send(Command::Run { workflow, ticket });
        ticket
    }

    /// Starts evaluating snapshots of `workflow` repeatedly, as fast as evaluation allows.
    /// Replaces an earlier live run.
    pub fn start_live(&mut self, workflow: Workflow) {
        self.shared.live.store(true, Ordering::Release);
        self.send(Command::StartLive { workflow });
    }

    /// Replaces the workflow of a live run; takes effect from the next evaluation. Does nothing
    /// when the engine is not live.
    pub fn update(&mut self, workflow: Workflow) {
        if self.shared.live.load(Ordering::Acquire) {
            self.send(Command::Update(workflow));
        }
    }

    /// Stops a live run after its current evaluation.
    pub fn stop_live(&mut self) {
        self.shared.live.store(false, Ordering::Release);
        self.send(Command::StopLive);
    }

    /// Collects the newest report that has not been collected yet. Never blocks.
    pub fn take(&self) -> Option<Report> {
        self.shared.mailbox().take()
    }

    fn send(&self, command: Command) {
        let _ = self.commands.send(command);
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.send(Command::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

struct Live {
    workflow: Workflow,
}

fn work(commands: mpsc::Receiver<Command>, shared: &Shared) {
    let mut executor = Executor::new();
    let mut live: Option<Live> = None;
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        if live.is_some() {
            // Drain all queued commands before the next live frame so rapid `Update` calls
            // coalesce onto the latest workflow instead of evaluating every intermediate snapshot.
            loop {
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                match commands.try_recv() {
                    Ok(command) => {
                        if !apply_command(command, &mut executor, &mut live, shared) {
                            return;
                        }
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => return,
                }
            }
            let Some(current) = live.as_mut() else {
                continue;
            };
            let mut report = executor.run(&current.workflow);
            report.live = true;
            // A source that ends, or a node that cannot run, stops a live run by itself.
            let finished = report.ended() || report.errored();
            if finished {
                shared.live.store(false, Ordering::Release);
                live = None;
            }
            shared.publish(report);
        } else {
            let Ok(command) = commands.recv() else {
                return;
            };
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            if !apply_command(command, &mut executor, &mut live, shared) {
                return;
            }
        }
    }
}

fn apply_command(
    command: Command,
    executor: &mut Executor,
    live: &mut Option<Live>,
    shared: &Shared,
) -> bool {
    match command {
        Command::Shutdown => return false,
        Command::Run { workflow, ticket } => {
            let mut report = executor.run(&workflow);
            report.ticket = Some(ticket);
            shared.publish(report);
            shared.pending.fetch_sub(1, Ordering::AcqRel);
        }
        Command::StartLive { workflow } => {
            shared.live.store(true, Ordering::Release);
            *live = Some(Live { workflow });
        }
        Command::Update(workflow) => {
            if let Some(live) = live.as_mut() {
                live.workflow = workflow;
            }
        }
        Command::StopLive => {
            shared.live.store(false, Ordering::Release);
            *live = None;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;

    use super::*;
    use crate::operator::ParamValue;
    use combobee_vision::io;

    /// A random source feeding a Gaussian blur.
    fn pipeline() -> (Workflow, NodeId, NodeId) {
        let mut workflow = Workflow::new();
        let source = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
        let blur = workflow.add_node("filter.gaussian", [200.0, 0.0]).unwrap();
        workflow.connect(source, blur, 0).unwrap();
        workflow
            .set_param(source, "width", ParamValue::Int(16))
            .unwrap();
        workflow
            .set_param(source, "height", ParamValue::Int(12))
            .unwrap();
        (workflow, source, blur)
    }

    fn wait_for(engine: &Engine, accept: impl Fn(&Report) -> bool) -> Report {
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if let Some(report) = engine.take()
                && accept(&report)
            {
                return report;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("no matching report arrived");
    }

    #[test]
    fn a_run_produces_an_image_for_every_connected_node() {
        let (workflow, source, blur) = pipeline();

        let report = Executor::new().run(&workflow);

        for id in [source, blur] {
            let node = &report.nodes[&id];
            assert_eq!(node.status, NodeStatus::Done);
            let image = node.image().unwrap();
            assert_eq!((image.width(), image.height()), (16, 12));
            let thumbnail = node.thumbnail.as_ref().unwrap();
            assert_eq!((thumbnail.width, thumbnail.height), (16, 12));
        }
        assert_eq!(report.nodes[&source].frame, Some(0));
        assert_eq!(report.nodes[&blur].frame, None);
    }

    #[test]
    fn multi_output_2d_pipeline_produces_image_table_and_metrics() {
        let mut workflow = Workflow::new();
        let source = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
        let gray = workflow.add_node("color.grayscale", [200.0, 0.0]).unwrap();
        let otsu = workflow.add_node("threshold.otsu", [400.0, 0.0]).unwrap();
        let blobs = workflow.add_node("analysis.blobs", [600.0, 0.0]).unwrap();
        workflow
            .set_param(source, "width", ParamValue::Int(32))
            .unwrap();
        workflow
            .set_param(source, "height", ParamValue::Int(24))
            .unwrap();
        workflow.connect(source, gray, 0).unwrap();
        workflow.connect(gray, otsu, 0).unwrap();
        workflow.connect_ports(otsu, 0, blobs, 0).unwrap();

        let report = Executor::new().run(&workflow);
        assert_eq!(report.nodes[&otsu].status, NodeStatus::Done);
        assert_eq!(report.nodes[&otsu].outputs.len(), 2);
        assert!(report.nodes[&otsu].output(0).unwrap().as_image().is_some());
        assert!(
            report.nodes[&otsu]
                .output(1)
                .unwrap()
                .as_metrics()
                .is_some()
        );

        assert_eq!(report.nodes[&blobs].status, NodeStatus::Done);
        assert!(report.nodes[&blobs].output(0).unwrap().as_table().is_some());
        assert!(
            report.nodes[&blobs]
                .output(1)
                .unwrap()
                .as_metrics()
                .is_some()
        );
    }

    #[test]
    fn sources_keep_their_place_between_runs_until_their_parameters_change() {
        let (mut workflow, source, _) = pipeline();
        let mut executor = Executor::new();

        let first = executor.run(&workflow);
        let second = executor.run(&workflow);
        workflow
            .set_param(source, "seed", ParamValue::Int(7))
            .unwrap();
        let third = executor.run(&workflow);

        assert_eq!(first.nodes[&source].frame, Some(0));
        assert_eq!(second.nodes[&source].frame, Some(1));
        assert_eq!(third.nodes[&source].frame, Some(0));
        assert_eq!((first.sequence, third.sequence), (1, 3));
        assert_ne!(first.nodes[&source].image(), second.nodes[&source].image());
    }

    #[test]
    fn an_unconnected_input_stops_the_run_and_skips_the_rest() {
        let (mut workflow, source, blur) = pipeline();
        let lonely = workflow.add_node("filter.mean", [0.0, 100.0]).unwrap();
        let after = workflow.add_node("filter.mean", [0.0, 200.0]).unwrap();

        let report = Executor::new().run(&workflow);

        assert_eq!(report.nodes[&source].status, NodeStatus::Done);
        assert_eq!(report.nodes[&blur].status, NodeStatus::Done);
        assert_eq!(
            report.nodes[&lonely].status,
            NodeStatus::Blocked("input \"image\" is not connected".into())
        );
        assert_eq!(report.nodes[&lonely].duration, Duration::ZERO);
        assert!(matches!(
            report.nodes[&after].status,
            NodeStatus::Blocked(ref message) if message.contains("stopped")
        ));
        assert!(report.errored());
    }

    #[test]
    fn disabling_an_invalid_node_allows_independent_branches_to_run() {
        let (mut workflow, source, blur) = pipeline();
        let disabled = workflow.add_node("filter.mean", [0.0, 100.0]).unwrap();
        let dependent = workflow.add_node("filter.mean", [200.0, 100.0]).unwrap();
        let independent = workflow.add_node("source.random", [400.0, 100.0]).unwrap();
        workflow.connect(disabled, dependent, 0).unwrap();
        workflow.set_enabled(disabled, false).unwrap();

        let report = Executor::new().run(&workflow);

        assert_eq!(report.nodes[&source].status, NodeStatus::Done);
        assert_eq!(report.nodes[&blur].status, NodeStatus::Done);
        assert_eq!(report.nodes[&disabled].status, NodeStatus::Skipped);
        assert_eq!(report.nodes[&dependent].status, NodeStatus::Skipped);
        assert_eq!(report.nodes[&independent].status, NodeStatus::Done);
        assert!(!report.errored());
    }

    #[test]
    fn a_disabled_loop_end_is_skipped_for_nonempty_and_empty_loops() {
        let mut workflow = Workflow::new();
        let source = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
        let repeat = workflow.add_node("control.repeat", [200.0, 0.0]).unwrap();
        let condition = workflow
            .add_node("control.condition", [400.0, 0.0])
            .unwrap();
        let end = workflow.add_node("control.loop_end", [600.0, 0.0]).unwrap();
        workflow.connect(source, repeat, 0).unwrap();
        workflow.connect_ports(repeat, 1, condition, 0).unwrap();
        workflow.connect(condition, end, 0).unwrap();
        workflow
            .set_param(repeat, "count", ParamValue::Int(2))
            .unwrap();
        workflow
            .set_param(condition, "metric", ParamValue::Text("index".to_owned()))
            .unwrap();
        workflow
            .set_param(condition, "op", ParamValue::Text("<".to_owned()))
            .unwrap();
        workflow
            .set_param(condition, "threshold", ParamValue::Float(2.0))
            .unwrap();
        workflow.set_enabled(end, false).unwrap();

        let report = Executor::new().run(&workflow);
        assert_eq!(report.nodes[&condition].status, NodeStatus::Done);
        assert_eq!(report.nodes[&end].status, NodeStatus::Skipped);
        assert!(!report.errored());

        workflow
            .set_param(repeat, "count", ParamValue::Int(0))
            .unwrap();
        let report = Executor::new().run(&workflow);
        assert_eq!(report.nodes[&condition].status, NodeStatus::Skipped);
        assert_eq!(report.nodes[&end].status, NodeStatus::Skipped);
        assert!(!report.errored());
    }

    #[test]
    fn a_failure_stops_the_run_and_explains_itself() {
        let (mut workflow, _, blur) = pipeline();
        let file = workflow.add_node("source.file", [0.0, 200.0]).unwrap();
        let after = workflow.add_node("filter.mean", [200.0, 200.0]).unwrap();
        workflow.connect(file, after, 0).unwrap();

        let report = Executor::new().run(&workflow);

        assert_eq!(
            report.nodes[&file].status,
            NodeStatus::Failed("choose an image file or folder".into())
        );
        assert!(matches!(
            report.nodes[&after].status,
            NodeStatus::Blocked(_)
        ));
        // The Gaussian blur is before the failure in the evaluation order, so it still ran.
        assert_eq!(report.nodes[&blur].status, NodeStatus::Done);
    }

    #[test]
    fn a_failure_skips_every_node_after_it_in_the_order() {
        let mut workflow = Workflow::new();
        let random = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
        let blur = workflow.add_node("filter.gaussian", [200.0, 0.0]).unwrap();
        workflow.connect(random, blur, 0).unwrap();
        let file = workflow.add_node("source.file", [400.0, 0.0]).unwrap();
        let late = workflow.add_node("source.random", [600.0, 0.0]).unwrap();

        let report = Executor::new().run(&workflow);

        assert!(matches!(report.nodes[&file].status, NodeStatus::Failed(_)));
        assert!(matches!(
            report.nodes[&late].status,
            NodeStatus::Blocked(ref message) if message.contains("stopped")
        ));
        assert!(report.errored());
    }

    #[test]
    fn a_live_run_stops_by_itself_when_a_node_fails() {
        let mut workflow = Workflow::new();
        workflow.add_node("source.file", [0.0, 0.0]).unwrap();
        let mut engine = Engine::new(Arc::new(|| {}));

        engine.start_live(workflow);
        let failed = wait_for(&engine, |report| report.errored());

        assert!(failed.live);
        let deadline = Instant::now() + Duration::from_secs(10);
        while engine.state() != EngineState::Idle {
            assert!(Instant::now() < deadline, "live mode kept running");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(engine.take().is_none());
    }

    #[test]
    fn a_live_run_stops_by_itself_when_an_input_is_not_connected() {
        // A single filter without any input cannot run at all, so live mode ends after its first
        // evaluation instead of spinning.
        let mut workflow = Workflow::new();
        workflow.add_node("filter.mean", [0.0, 0.0]).unwrap();
        let mut engine = Engine::new(Arc::new(|| {}));

        engine.start_live(workflow);
        let blocked = wait_for(&engine, |report| report.errored());

        assert!(blocked.live);
        let deadline = Instant::now() + Duration::from_secs(10);
        while engine.state() != EngineState::Idle {
            assert!(Instant::now() < deadline, "live mode kept running");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(engine.take().is_none());
    }

    #[test]
    fn a_source_that_ends_blocks_its_dependents_and_marks_the_report() {
        let directory =
            std::env::temp_dir().join(format!("combobee-engine-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("one.png");
        let image = Image::new(4, 4, 3, vec![0u8; 48]).unwrap();
        io::save_png(&image, &path).unwrap();
        let mut workflow = Workflow::new();
        let file = workflow.add_node("source.file", [0.0, 0.0]).unwrap();
        let blur = workflow.add_node("filter.mean", [200.0, 0.0]).unwrap();
        workflow.connect(file, blur, 0).unwrap();
        workflow
            .set_param(file, "path", ParamValue::Text(path.display().to_string()))
            .unwrap();
        workflow
            .set_param(file, "loop", ParamValue::Bool(false))
            .unwrap();
        let mut executor = Executor::new();

        let first = executor.run(&workflow);
        let second = executor.run(&workflow);
        std::fs::remove_dir_all(&directory).unwrap();

        assert!(!first.ended());
        assert_eq!(first.nodes[&blur].status, NodeStatus::Done);
        assert!(second.ended());
        assert_eq!(second.nodes[&file].status, NodeStatus::Ended);
        assert!(matches!(second.nodes[&blur].status, NodeStatus::Blocked(_)));
    }

    #[test]
    fn the_engine_runs_once_off_thread_and_wakes_the_caller() {
        let wakes = Arc::new(AtomicU32::new(0));
        let counter = wakes.clone();
        let mut engine = Engine::new(Arc::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        }));
        let (workflow, _, blur) = pipeline();

        let ticket = engine.run_once(workflow);
        let report = wait_for(&engine, |_| true);

        assert_eq!(report.ticket, Some(ticket));
        assert!(!report.live);
        assert_eq!(report.nodes[&blur].status, NodeStatus::Done);
        assert!(wakes.load(Ordering::Relaxed) >= 1);
        assert_eq!(engine.state(), EngineState::Idle);
        assert!(engine.take().is_none());
    }

    #[test]
    fn a_requested_run_keeps_its_ticket_when_a_newer_report_replaces_it() {
        let shared = Shared {
            mailbox: Mutex::new(None),
            pending: AtomicUsize::new(0),
            live: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            wake: Arc::new(|| {}),
        };
        let (workflow, _, _) = pipeline();
        let mut executor = Executor::new();
        let mut requested = executor.run(&workflow);
        requested.ticket = Some(5);

        shared.publish(requested);
        shared.publish(executor.run(&workflow));

        let report = shared.mailbox().take().unwrap();
        assert_eq!(report.ticket, Some(5));
        assert_eq!(report.sequence, 2);
    }

    #[test]
    fn live_mode_evaluates_repeatedly_until_stopped_and_picks_up_edits() {
        let mut engine = Engine::new(Arc::new(|| {}));
        let (mut workflow, source, blur) = pipeline();

        engine.start_live(workflow.clone());
        assert_eq!(engine.state(), EngineState::Live);
        let first = wait_for(&engine, |report| report.live);
        let later = wait_for(&engine, |report| report.sequence > first.sequence);
        assert!(later.live && later.ticket.is_none());

        workflow
            .set_param(blur, "sigma", ParamValue::Float(3.0))
            .unwrap();
        workflow
            .set_param(source, "width", ParamValue::Int(8))
            .unwrap();
        engine.update(workflow);
        let edited = wait_for(&engine, |report| {
            report.nodes[&blur].image().unwrap().width() == 8
        });
        assert!(edited.live && edited.ticket.is_none());

        engine.stop_live();
        assert_eq!(engine.state(), EngineState::Idle);
    }

    #[test]
    fn live_mode_coalesces_queued_updates_before_evaluating() {
        let mut engine = Engine::new(Arc::new(|| {}));
        let (mut workflow, source, _) = pipeline();

        engine.start_live(workflow.clone());
        for width in [20, 24, 28, 32] {
            workflow
                .set_param(source, "width", ParamValue::Int(width))
                .unwrap();
            engine.update(workflow.clone());
        }
        let target_revision = workflow.revision();
        let report = wait_for(&engine, |report| report.revision == target_revision);
        assert!(report.live);
        assert_eq!(report.nodes[&source].image().unwrap().width(), 32);

        engine.stop_live();
    }

    #[test]
    fn a_live_run_stops_by_itself_when_a_source_ends() {
        let directory =
            std::env::temp_dir().join(format!("combobee-engine-live-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("one.png");
        let image = Image::new(4, 4, 3, vec![0u8; 48]).unwrap();
        io::save_png(&image, &path).unwrap();
        let mut workflow = Workflow::new();
        let file = workflow.add_node("source.file", [0.0, 0.0]).unwrap();
        workflow
            .set_param(file, "path", ParamValue::Text(path.display().to_string()))
            .unwrap();
        workflow
            .set_param(file, "loop", ParamValue::Bool(false))
            .unwrap();
        let mut engine = Engine::new(Arc::new(|| {}));

        engine.start_live(workflow);
        let ended = wait_for(&engine, |report| report.ended());
        std::fs::remove_dir_all(&directory).unwrap();

        assert!(ended.live);
        assert_eq!(engine.state(), EngineState::Idle);
    }
}
