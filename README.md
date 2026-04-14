## llmoxide

Rust SDK for **OpenAI**, **Anthropic**, **Gemini**, and **Ollama** with a small, shared surface:
non-streaming and streaming calls, plus normalized SSE `Event`s.

Lower-level types (`Client`, `ResponseRequest`, chat sessions, and the like) are documented in
Rustdoc (`cargo doc --open` in this repo); this page only shows the shortest path.

### Dependencies

```toml
[dependencies]
llmoxide = "0.1"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

### Usage

Crate-root helpers return a `Prompt` handle. **`.send`**, **`.stream`**, and **`.list_models`**
work on every provider the same way.

**OpenAI**

`send`:

```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = std::env::var("OPENAI_API_KEY")?;
    let resp = llmoxide::openai(&key).send("Write a haiku about Rust.").await?;
    if let Some(t) = resp.text() {
        println!("{t}");
    }
    Ok(())
}
```

`stream`:

```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = std::env::var("OPENAI_API_KEY")?;
    llmoxide::openai(&key)
        .stream("Write a haiku about Rust.", |ev| {
            if let llmoxide::Event::TextDelta(t) = ev {
                print!("{t}");
            }
        })
        .await?;
    Ok(())
}
```

**Anthropic**

```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = std::env::var("ANTHROPIC_API_KEY")?;
    let resp = llmoxide::anthropic(&key).send("Write a haiku about Rust.").await?;
    if let Some(t) = resp.text() {
        println!("{t}");
    }
    Ok(())
}
```

**Gemini**

```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = std::env::var("GEMINI_API_KEY")?;
    let resp = llmoxide::gemini(&key).send("Write a haiku about Rust.").await?;
    if let Some(t) = resp.text() {
        println!("{t}");
    }
    Ok(())
}
```

**Ollama** (default `http://localhost:11434`)

```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let resp = llmoxide::ollama().send("Write a haiku about Rust.").await?;
    if let Some(t) = resp.text() {
        println!("{t}");
    }
    Ok(())
}
```

**Ollama** (custom base URL)

```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let resp = llmoxide::ollama_at("http://127.0.0.1:11434")
        .send("Write a haiku about Rust.")
        .await?;
    if let Some(t) = resp.text() {
        println!("{t}");
    }
    Ok(())
}
```

**List models**

```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = std::env::var("OPENAI_API_KEY")?;
    let _models = llmoxide::openai(&key).list_models().await?;
    Ok(())
}
```

Chain `.model("model-id")` or `.max_output_tokens(n)` before `.send` / `.stream` when you need
them. With the default `new_auto()` behavior, the first model from the provider list is used when
you do not set `.model`; if that does not match your account (for example some Anthropic setups),
set `.model("…")` explicitly or pick an id from `.list_models().await`.

### CLI

Binary name: **`llmoxide`** (package **`llmoxide-cli`**).

```bash
cargo install llmoxide-cli
```

Examples (`-o` OpenAI, `-a` Anthropic, `-g` Gemini, `-l` Ollama):

```bash
ANTHROPIC_API_KEY=... llmoxide -a chat
OPENAI_API_KEY=... llmoxide -o send "Write a haiku about Rust."
OPENAI_API_KEY=... llmoxide -o stream "Write a haiku about Rust."
ANTHROPIC_API_KEY=... llmoxide -a send "Write a haiku about Rust."
GEMINI_API_KEY=... llmoxide -g send "Write a haiku about Rust."
llmoxide -l send "Write a haiku about Rust."
```

See `llmoxide --help` for `stream`, `chat`, `models`, and flags like `--model` and `--ollama-host`.

### Live integration tests (local keys)

Opt-in network tests (`#[ignore]`). Use a local `.env` (see `.env.example`), then:

```bash
cargo test --test live_providers -- --ignored --nocapture
```
