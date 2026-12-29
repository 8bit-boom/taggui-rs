//! tg-caption: captioning backends for taggui-rs. Port of the
//! Python fork's auto-captioning: OpenAI-compatible endpoint, local GGUF
//! models via llama.cpp mtmd, and WD Tagger via ONNX Runtime.

pub mod ai_compare;
pub mod catalog;
pub mod client;
pub mod gpu;
pub mod hf;
pub mod local;
pub mod prefetch;
pub mod presets;
pub mod prompt_templates;
pub mod wd_tagger;
