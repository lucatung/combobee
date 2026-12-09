//! The ComboBee agent integration for the application: descriptors, dispatch, and the agent host.
//!
//! The agent is one part of the platform, so it talks to the application the same way it talks to
//! any host. [`capabilities`] declares what the agent may propose, [`dispatch`] maps accepted
//! requests onto the application's own operations, and [`host`] owns the runtime, the session, and
//! the provider connection.

pub mod capabilities;
pub mod dispatch;
pub mod host;
