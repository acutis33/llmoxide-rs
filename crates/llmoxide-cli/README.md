## llmoxide-cli

Command-line interface for [`llmoxide`](https://crates.io/crates/llmoxide).

### Install

```bash
cargo install llmoxide-cli
```

### Usage

Set the provider key in your environment, then run:

```bash
ANTHROPIC_API_KEY=... llmoxide -a send "Write a haiku about Rust."
OPENAI_API_KEY=... llmoxide -o stream "Write a haiku about Rust."
GEMINI_API_KEY=... llmoxide -g send "Write a haiku about Rust."
llmoxide -l send "Write a haiku about Rust."
```

See `llmoxide --help` for commands like `chat` and `models`, plus flags like `--model`.

