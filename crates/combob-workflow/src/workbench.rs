//! The workbench: one workflow together with the engine that runs it and the latest results.
//!
//! The interface and the agent dispatcher both edit the same [`Workflow`] through
//! [`workflow_mut`](Workbench::workflow_mut), so a change made by either shows up for the other, in
//! one undo history. The owner calls [`poll`](Workbench::poll) once per frame on the thread that
//! edits the workflow: it forwards edits to a live run and collects the newest report, so the
//! workbench never blocks. A report describes the workflow as it was when the run started and stays
//! [stale](Workbench::is_stale) until a run that includes later edits finishes.

use super::engine::{Engine, EngineState, Report, Wake};
use super::graph::Workflow;

/// A workflow, its engine, and the newest report. See the [module documentation](self).
pub struct Workbench {
    workflow: Workflow,
    engine: Engine,
    report: Option<Report>,
    /// The workflow revision the engine was last given.
    sent_revision: u64,
    /// The workflow revision the current report was computed from.
    report_revision: u64,
}

impl Workbench {
    /// Creates a workbench around `workflow` and starts the engine's worker thread. `wake` is
    /// called from that thread when a report is ready.
    pub fn new(mut workflow: Workflow, wake: Wake) -> Self {
        workflow.clear_history();
        Self {
            sent_revision: workflow.revision(),
            report_revision: workflow.revision(),
            workflow,
            engine: Engine::new(wake),
            report: None,
        }
    }

    pub fn workflow(&self) -> &Workflow {
        &self.workflow
    }

    pub fn workflow_mut(&mut self) -> &mut Workflow {
        &mut self.workflow
    }

    pub fn undo(&mut self) -> bool {
        self.workflow.undo()
    }

    pub fn redo(&mut self) -> bool {
        self.workflow.redo()
    }

    /// The newest report collected by [`poll`](Self::poll), if any run has finished.
    pub fn report(&self) -> Option<&Report> {
        self.report.as_ref()
    }

    pub fn state(&self) -> EngineState {
        self.engine.state()
    }

    /// Whether the workflow changed since the run that produced [`report`](Self::report).
    pub fn is_stale(&self) -> bool {
        self.report.is_some() && self.workflow.revision() != self.report_revision
    }

    /// Evaluates the workflow once on the worker thread and returns the ticket its report will
    /// carry. Pulls the next frame from every source.
    pub fn run_once(&mut self) -> u64 {
        self.sent_revision = self.workflow.revision();
        self.engine.run_once(self.workflow.clone())
    }

    /// Evaluates the workflow repeatedly, as fast as evaluation allows, until
    /// [`stop_live`](Self::stop_live) or until a source ends.
    pub fn start_live(&mut self) {
        self.sent_revision = self.workflow.revision();
        self.engine.start_live(self.workflow.clone());
    }

    pub fn stop_live(&mut self) {
        self.engine.stop_live();
    }

    /// Forwards edits to a live run and collects the newest report. Returns whether a new report
    /// arrived, which replaces [`report`](Self::report).
    pub fn poll(&mut self) -> bool {
        if self.engine.state() == EngineState::Live
            && self.workflow.revision() != self.sent_revision
        {
            self.sent_revision = self.workflow.revision();
            self.engine.update(self.workflow.clone());
        }
        let Some(report) = self.engine.take() else {
            return false;
        };
        self.report_revision = report.revision;
        self.report = Some(report);
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::engine::NodeStatus;
    use crate::operator::ParamValue;

    fn bench() -> Workbench {
        let mut workflow = Workflow::new();
        let source = workflow.add_node("source.random", [80.0, 120.0]).unwrap();
        let median = workflow.add_node("filter.median", [420.0, 60.0]).unwrap();
        let gaussian = workflow
            .add_node("filter.gaussian", [760.0, 120.0])
            .unwrap();
        workflow.connect(source, median, 0).unwrap();
        workflow.connect(median, gaussian, 0).unwrap();
        Workbench::new(workflow, Arc::new(|| {}))
    }

    fn wait_for_report(bench: &mut Workbench) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !bench.poll() {
            assert!(Instant::now() < deadline, "no report arrived");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn a_connected_chain_runs_to_done() {
        let mut bench = bench();
        assert_eq!(bench.workflow().len(), 3);
        assert_eq!(bench.workflow().edges().count(), 2);

        let ticket = bench.run_once();
        wait_for_report(&mut bench);

        let report = bench.report().unwrap();
        assert_eq!(report.ticket, Some(ticket));
        assert!(
            report
                .nodes
                .values()
                .all(|node| node.status == NodeStatus::Done)
        );
    }

    #[test]
    fn a_report_goes_stale_after_an_edit_and_fresh_after_the_next_run() {
        let mut bench = bench();
        assert!(!bench.is_stale());
        bench.run_once();
        wait_for_report(&mut bench);
        assert!(!bench.is_stale());

        let node = bench.workflow().nodes().last().unwrap().id();
        bench
            .workflow_mut()
            .set_param(node, "sigma", ParamValue::Float(4.0))
            .unwrap();
        assert!(bench.is_stale());

        bench.run_once();
        wait_for_report(&mut bench);
        assert!(!bench.is_stale());
    }

    #[test]
    fn edits_reach_a_live_run_on_the_next_poll() {
        let mut bench = bench();
        let source = bench.workflow().nodes().next().unwrap().id();
        bench.start_live();
        wait_for_report(&mut bench);

        bench
            .workflow_mut()
            .set_param(source, "width", ParamValue::Int(40))
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            bench.poll();
            let width = bench
                .report()
                .and_then(|report| Some(report.nodes[&source].image()?.width()));
            if width == Some(40) {
                break;
            }
            assert!(Instant::now() < deadline, "the edit never arrived");
            std::thread::sleep(Duration::from_millis(2));
        }
        bench.stop_live();
        assert_ne!(bench.state(), EngineState::Live);
    }
}
