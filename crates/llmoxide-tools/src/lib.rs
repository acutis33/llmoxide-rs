//! Typed tools layer built on top of `llmoxide`.
//!
//! This crate focuses on:
//! - Defining tools with typed args/results.
//! - Converting tool definitions into `llmoxide::ToolSpec` schemas.
//! - Executing tool calls returned by providers and sending tool results back.

mod registry;
mod runner;

pub use crate::registry::{ToolMeta, ToolRegistry};
pub use crate::runner::{
    RunConfig, ToolRunner, ToolRunnerStream, ToolRunnerStreamText, ToolRunnerText,
    tools_stream_debug_enabled,
};
