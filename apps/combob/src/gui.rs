//! The desktop application: window loop, GPU renderer, and egui panels.
//!
//! `app` owns the window and runs each frame, `render` draws the egui output with wgpu, and
//! `workspace` lays out the panels around the node `canvas`. Only the binary uses this module.

mod app;
mod canvas;
pub(crate) mod chat;
mod cloud_view;
mod dialogs;
mod files;
mod fonts;
mod icon;
mod inspector;
mod palette;
pub(crate) mod render;
mod settings;
mod theme;
mod widgets;
mod workspace;

pub(crate) use app::{App, UserEvent};
pub(crate) use workspace::Workspace;
