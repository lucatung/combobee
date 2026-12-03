//! Host-mediated agent orchestration for the ComboBee vision platform, with bundled model providers.
//!
//! The host describes selected operations as declarative [`capability`] descriptors; the model
//! proposes [`CapabilityRequest`](broker::CapabilityRequest)s against them, ComboBee validates and
//! publishes each one, and the host decides whether and how to execute it and reports the outcome.
//! ComboBee never executes host code and never owns host state. Start at [`runtime`]; [`agent`]
//! explains how a turn runs, and [`providers`] covers the bundled adapters.

pub mod agent;
pub mod broker;
pub mod cancellation;
pub mod capability;
pub mod context;
pub mod event;
pub mod model;
pub mod providers;
pub mod queue;
pub mod runtime;
pub mod schema;
pub mod session;
pub mod time;

mod compaction;
mod wake;
