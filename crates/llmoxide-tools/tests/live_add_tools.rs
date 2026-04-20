//! Opt-in tool-calling integration tests for all providers that support `ToolSpec` in llmoxide.
//!
//! ```bash
//! cargo test -p llmoxide-tools --test live_add_tools -- --ignored --nocapture
//! ```
//!
//! Includes **`live_openai_add_tool_stream`** and **`live_anthropic_add_tool_stream`**
//! (`run_with_tools_stream_text` + OpenAI / Anthropic).

use llmoxide::Event;
use llmoxide_tools::{RunConfig, ToolMeta, ToolRegistry, ToolRunnerStreamText, ToolRunnerText};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::error::Error;

fn env(name: &str) -> Option<String> {
    let v = std::env::var(name).ok()?;
    if v.trim().is_empty() { None } else { Some(v) }
}

const ADD_PROMPT: &str = "Use the add tool to compute 19 + 23. Reply with the number only.";

#[derive(Debug, Clone, Deserialize, JsonSchema)]
struct AddArgs {
    a: i64,
    b: i64,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
struct AddResult {
    sum: i64,
}

fn make_registry() -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    tools.register::<AddArgs, AddResult, _, _>(
        ToolMeta::new("add").description("Add two integers."),
        |args| async move {
            Ok(AddResult {
                sum: args.a + args.b,
            })
        },
    );
    tools
}

fn assert_answer_contains_42(out: &str) {
    assert!(
        out.contains("42"),
        "expected output to contain 42, got: {out:?}"
    );
}

#[tokio::test]
#[ignore]
async fn live_openai_add_tool() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("OPENAI_API_KEY") else {
        eprintln!("skipping: OPENAI_API_KEY not set");
        return Ok(());
    };

    let tools = make_registry();
    let resp = llmoxide::openai(key)
        .run_with_tools_text(ADD_PROMPT, &tools, RunConfig { max_rounds: 4 })
        .await?;

    assert_answer_contains_42(&resp.text().unwrap_or_default());
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_openai_add_tool_stream() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("OPENAI_API_KEY") else {
        eprintln!("skipping: OPENAI_API_KEY not set");
        return Ok(());
    };

    let mut tool_events = 0usize;
    let mut text_delta_events = 0usize;
    let mut completed_events = 0usize;

    let tools = make_registry();
    let mut on_event = |ev: Event| match ev {
        Event::ToolCall(_) => tool_events += 1,
        Event::TextDelta(t) => {
            if !t.is_empty() {
                text_delta_events += 1;
            }
        }
        Event::Completed(_) => completed_events += 1,
    };

    let resp = llmoxide::openai(key)
        .run_with_tools_stream_text(
            ADD_PROMPT,
            &tools,
            RunConfig { max_rounds: 4 },
            &mut on_event,
        )
        .await?;

    assert_answer_contains_42(&resp.text().unwrap_or_default());
    assert!(
        tool_events >= 1,
        "expected >=1 ToolCall stream event, got {tool_events}"
    );
    assert!(
        text_delta_events >= 1,
        "expected >=1 non-empty TextDelta event, got {text_delta_events}"
    );
    assert_eq!(
        completed_events, 1,
        "expected exactly one Completed from the runner, got {completed_events}"
    );

    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_anthropic_add_tool_stream() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("ANTHROPIC_API_KEY") else {
        eprintln!("skipping: ANTHROPIC_API_KEY not set");
        return Ok(());
    };

    let mut tool_events = 0usize;
    let mut text_delta_events = 0usize;
    let mut completed_events = 0usize;

    let tools = make_registry();
    let mut on_event = |ev: Event| match ev {
        Event::ToolCall(_) => tool_events += 1,
        Event::TextDelta(t) => {
            if !t.is_empty() {
                text_delta_events += 1;
            }
        }
        Event::Completed(_) => completed_events += 1,
    };

    let resp = llmoxide::anthropic(key)
        .run_with_tools_stream_text(
            ADD_PROMPT,
            &tools,
            RunConfig { max_rounds: 4 },
            &mut on_event,
        )
        .await?;

    assert_answer_contains_42(&resp.text().unwrap_or_default());
    assert!(
        tool_events >= 1,
        "expected >=1 ToolCall stream event, got {tool_events}"
    );
    assert!(
        text_delta_events >= 1,
        "expected >=1 non-empty TextDelta event, got {text_delta_events}"
    );
    assert_eq!(
        completed_events, 1,
        "expected exactly one Completed from the runner, got {completed_events}"
    );

    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_anthropic_add_tool() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("ANTHROPIC_API_KEY") else {
        eprintln!("skipping: ANTHROPIC_API_KEY not set");
        return Ok(());
    };

    let tools = make_registry();
    let resp = llmoxide::anthropic(key)
        .run_with_tools_text(ADD_PROMPT, &tools, RunConfig { max_rounds: 4 })
        .await?;

    assert_answer_contains_42(&resp.text().unwrap_or_default());
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_gemini_add_tool() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("GEMINI_API_KEY") else {
        eprintln!("skipping: GEMINI_API_KEY not set");
        return Ok(());
    };

    let tools = make_registry();
    let resp = llmoxide::gemini(key)
        .run_with_tools_text(ADD_PROMPT, &tools, RunConfig { max_rounds: 4 })
        .await?;

    assert_answer_contains_42(&resp.text().unwrap_or_default());
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_ollama_add_tool() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let enabled = env("LLMOXIDE_TEST_OLLAMA").is_some() || env("OLLAMA_HOST").is_some();
    if !enabled {
        eprintln!("skipping: set LLMOXIDE_TEST_OLLAMA=1 (or OLLAMA_HOST=...)");
        return Ok(());
    }

    let host = env("OLLAMA_HOST").unwrap_or_else(|| "http://localhost:11434".to_string());
    let tools = make_registry();
    let resp = llmoxide::ollama_at(host)
        .run_with_tools_text(ADD_PROMPT, &tools, RunConfig { max_rounds: 4 })
        .await?;

    assert_answer_contains_42(&resp.text().unwrap_or_default());
    Ok(())
}
