//! ComboBee desktop application logic, independent of the window and GPU lifecycle.
//!
//! [`agent`] is the ComboBee integration that exposes the application to an agent, and the workflow
//! it edits is the [`combobee_workflow`] crate. The `combobee` binary adds the window, renderer, and
//! egui panels on top, so these application contracts can be tested headlessly.

pub mod agent;
pub mod config;
