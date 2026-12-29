//! taggui-rs GUI library: the application modules, shared by the `tag-gui`
//! binary (`main.rs`) and by the unit tests.

mod ai_compare;
pub mod app;
mod chains;
mod compare;
mod convert;
pub mod crashlog;
mod extras;
pub mod layout;
pub mod logging;
mod panels;
mod power;
pub mod presets;
mod runner;
mod settings_dialog;
mod tag_list;
mod vllm_managed;
mod vllm_server;
