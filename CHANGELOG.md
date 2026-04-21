# Changelog

All notable changes to this project will be documented in this file.

This project follows [Semantic Versioning](https://semver.org/).

## Unreleased

### Added

- **`ContentPart` variants** for forward-compatible multimodal and reasoning content:
  - `ImageUrl`, `ImageBase64` (provider mapping varies; Ollama user turns use base64 `images`).
  - `Thinking` (mapped to native thinking blocks on Anthropic where applicable).
  - `Citation` (opaque JSON; response-time detail can also live in `Response.metadata`).
- **`Message::text_content`** includes `Text` and `Thinking`; images, citations, and tool parts are
  omitted from this “plain text” view.

## 0.1.0

- Initial public release of **llmoxide**.

### Added

- **Multi-provider client** with a small shared surface for:
  - OpenAI
  - Anthropic
  - Gemini
  - Ollama
- **Non-streaming** calls returning a normalized `Response` (`Response::text()`).
- **Streaming** calls with normalized SSE events (`Event::TextDelta`, `Event::ToolCall`,
  `Event::Completed`).
- **Tools / function calling support**:
  - Provider adapters map tool calls into normalized `ToolCall`.
  - `llmoxide-tools` crate provides `ToolRegistry` + a tool execution loop (`run_with_tools_text`,
    `run_with_tools_stream_text`).
- **CLI** (`llmoxide-cli`) with `send`, `stream`, `chat`, and `models` commands.
- **Debugging aids**:
  - `LLMOXIDE_DEBUG_TOOLS_STREAM=1` enables tool-runner streaming diagnostics.
  - `LLMOXIDE_DEBUG_ANTHROPIC_STREAM=1` enables Anthropic SSE parsing diagnostics (also enabled by
    `LLMOXIDE_DEBUG_TOOLS_STREAM=1`).
- **Test coverage** for streaming assembly and tool-call parsing (plus opt-in live tests behind
  `#[ignore]`).

