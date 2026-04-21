use llmoxide::{Client, ClientConfig, ContentPart, Event, Message, ResponseRequest, Role};
use std::error::Error;

fn env(name: &str) -> Option<String> {
    let v = std::env::var(name).ok()?;
    if v.trim().is_empty() { None } else { Some(v) }
}

fn text_from_parts(parts: &[ContentPart]) -> String {
    parts
        .iter()
        .map(|p| match p {
            ContentPart::Text(t) => t.to_string(),
            ContentPart::Thinking { text, .. } => text.clone(),
            ContentPart::ToolCall { .. } => "".to_string(),
            ContentPart::ToolResult { content, .. } => content.to_string(),
            ContentPart::ImageUrl { .. }
            | ContentPart::ImageBase64 { .. }
            | ContentPart::Citation { .. } => "".to_string(),
            _ => "".to_string(),
        })
        .collect::<Vec<String>>()
        .join("")
}

async fn smoke_send(client: &Client) -> Result<String, Box<dyn Error>> {
    let req = ResponseRequest::new_auto().push_message(Message::text(
        Role::User,
        "Reply with a single short sentence.",
    ));
    let resp = client.send(req).await?;
    Ok(text_from_parts(&resp.message.content))
}

async fn smoke_stream(client: &Client) -> Result<(usize, bool), Box<dyn Error>> {
    let req = ResponseRequest::new_auto().push_message(Message::text(
        Role::User,
        "Stream back a short reply (a few words).",
    ));
    let mut deltas = 0usize;
    let mut completed = false;
    let _final = client
        .stream(req, |ev| match ev {
            Event::TextDelta(t) if !t.is_empty() => {
                deltas += 1;
            }
            Event::TextDelta(_) => {}
            Event::ToolCall(_call) => {}
            Event::Completed(_) => {
                completed = true;
            }
            _ => {}
        })
        .await?;
    Ok((deltas, completed))
}

#[tokio::test]
#[ignore]
async fn live_openai_send() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("OPENAI_API_KEY") else {
        eprintln!("skipping: OPENAI_API_KEY not set");
        return Ok(());
    };
    let client = Client::new(ClientConfig::openai(key));
    let out = smoke_send(&client).await?;
    assert!(!out.trim().is_empty());
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_openai_stream() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("OPENAI_API_KEY") else {
        eprintln!("skipping: OPENAI_API_KEY not set");
        return Ok(());
    };
    let client = Client::new(ClientConfig::openai(key));
    let (deltas, completed) = smoke_stream(&client).await?;
    assert!(deltas > 0);
    assert!(completed);
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_openai_list_models() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("OPENAI_API_KEY") else {
        eprintln!("skipping: OPENAI_API_KEY not set");
        return Ok(());
    };
    let client = Client::new(ClientConfig::openai(key));
    let models = client.list_models().await?;
    assert!(!models.is_empty());
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_anthropic_send() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("ANTHROPIC_API_KEY") else {
        eprintln!("skipping: ANTHROPIC_API_KEY not set");
        return Ok(());
    };
    let client = Client::new(ClientConfig::anthropic(key));
    let out = smoke_send(&client).await?;
    assert!(!out.trim().is_empty());
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_anthropic_stream() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("ANTHROPIC_API_KEY") else {
        eprintln!("skipping: ANTHROPIC_API_KEY not set");
        return Ok(());
    };
    let client = Client::new(ClientConfig::anthropic(key));
    let (deltas, completed) = smoke_stream(&client).await?;
    assert!(deltas > 0);
    assert!(completed);
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_anthropic_list_models() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("ANTHROPIC_API_KEY") else {
        eprintln!("skipping: ANTHROPIC_API_KEY not set");
        return Ok(());
    };
    let client = Client::new(ClientConfig::anthropic(key));
    let models = client.list_models().await?;
    assert!(!models.is_empty());
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_gemini_send() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("GEMINI_API_KEY") else {
        eprintln!("skipping: GEMINI_API_KEY not set");
        return Ok(());
    };
    let client = Client::new(ClientConfig::gemini(key));
    let out = smoke_send(&client).await?;
    assert!(!out.trim().is_empty());
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_gemini_stream() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("GEMINI_API_KEY") else {
        eprintln!("skipping: GEMINI_API_KEY not set");
        return Ok(());
    };
    let client = Client::new(ClientConfig::gemini(key));
    let (deltas, completed) = smoke_stream(&client).await?;
    assert!(deltas > 0);
    assert!(completed);
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_gemini_list_models() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let Some(key) = env("GEMINI_API_KEY") else {
        eprintln!("skipping: GEMINI_API_KEY not set");
        return Ok(());
    };
    let client = Client::new(ClientConfig::gemini(key));
    let models = client.list_models().await?;
    assert!(!models.is_empty());
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_ollama_send() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let enabled = env("LLMOXIDE_TEST_OLLAMA").is_some() || env("OLLAMA_HOST").is_some();
    if !enabled {
        eprintln!("skipping: set LLMOXIDE_TEST_OLLAMA=1 (or OLLAMA_HOST=...)");
        return Ok(());
    }
    let host = env("OLLAMA_HOST").unwrap_or_else(|| "http://localhost:11434".to_string());
    let client = Client::new(ClientConfig::ollama(host));
    let out = smoke_send(&client).await?;
    assert!(!out.trim().is_empty());
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_ollama_stream() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let enabled = env("LLMOXIDE_TEST_OLLAMA").is_some() || env("OLLAMA_HOST").is_some();
    if !enabled {
        eprintln!("skipping: set LLMOXIDE_TEST_OLLAMA=1 (or OLLAMA_HOST=...)");
        return Ok(());
    }
    let host = env("OLLAMA_HOST").unwrap_or_else(|| "http://localhost:11434".to_string());
    let client = Client::new(ClientConfig::ollama(host));
    let (deltas, completed) = smoke_stream(&client).await?;
    assert!(deltas > 0);
    assert!(completed);
    Ok(())
}

#[tokio::test]
#[ignore]
async fn live_ollama_list_models() -> Result<(), Box<dyn Error>> {
    let _ = dotenvy::dotenv();
    let enabled = env("LLMOXIDE_TEST_OLLAMA").is_some() || env("OLLAMA_HOST").is_some();
    if !enabled {
        eprintln!("skipping: set LLMOXIDE_TEST_OLLAMA=1 (or OLLAMA_HOST=...)");
        return Ok(());
    }
    let host = env("OLLAMA_HOST").unwrap_or_else(|| "http://localhost:11434".to_string());
    let client = Client::new(ClientConfig::ollama(host));
    let models = client.list_models().await?;
    assert!(!models.is_empty());
    Ok(())
}
