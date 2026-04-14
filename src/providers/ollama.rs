use crate::error::{Error, Result};
use crate::providers::{ListModels, ProviderApi, ProviderClient};
use crate::types::{
    ContentPart, DEFAULT_OLLAMA_MODEL, Event, Message, Model, ModelInfo, Provider, Response,
    ResponseRequest, Role,
};
use futures_util::StreamExt;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaTag>,
}

#[derive(Debug, Deserialize)]
struct OllamaTag {
    name: String,
    #[serde(default)]
    modified_at: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    message: OllamaMessage,
}

#[derive(Debug, Deserialize)]
struct OllamaChatStreamChunk {
    #[serde(default)]
    message: Option<OllamaMessage>,
    #[serde(default)]
    done: bool,
}

#[derive(Debug, Deserialize)]
struct OllamaMessage {
    #[allow(dead_code)]
    role: String,
    content: String,
}

#[derive(Debug, Clone, Copy)]
pub struct OllamaProvider;

#[derive(Debug, Clone)]
pub struct OllamaApi {
    base_url: String,
}

impl OllamaApi {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
        }
    }
}

impl OllamaProvider {
    fn tags_url(base_url: &str) -> String {
        format!("{}/api/tags", base_url.trim_end_matches('/'))
    }

    fn chat_url(base_url: &str) -> String {
        format!("{}/api/chat", base_url.trim_end_matches('/'))
    }

    fn messages_from_messages(messages: &[Message]) -> Vec<serde_json::Value> {
        messages
            .iter()
            .filter_map(|m| {
                let role = match m.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "assistant",
                };
                let text = m
                    .content
                    .iter()
                    .map(|p| match p {
                        ContentPart::Text(t) => t.to_string(),
                        ContentPart::ToolResult { content, .. } => content.to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join("");
                if text.is_empty() {
                    return None;
                }
                Some(serde_json::json!({ "role": role, "content": text }))
            })
            .collect()
    }

    async fn resolve_model(http: &reqwest::Client, base_url: &str) -> String {
        match ListModels::list_models(&OllamaProvider, http, "", base_url).await {
            Ok(models) => models
                .first()
                .map(|m| m.id.clone())
                .unwrap_or_else(|| DEFAULT_OLLAMA_MODEL.to_string()),
            Err(_) => DEFAULT_OLLAMA_MODEL.to_string(),
        }
    }
}

#[async_trait::async_trait(?Send)]
impl ProviderApi for OllamaApi {
    fn provider(&self) -> Provider {
        Provider::Ollama
    }

    async fn send(&self, http: &reqwest::Client, req: ResponseRequest) -> Result<Response> {
        OllamaProvider.send(http, "", &self.base_url, req).await
    }

    async fn stream(
        &self,
        http: &reqwest::Client,
        req: ResponseRequest,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Response> {
        OllamaProvider
            .stream(http, "", &self.base_url, req, on_event)
            .await
    }

    async fn list_models(&self, http: &reqwest::Client) -> Result<Vec<ModelInfo>> {
        OllamaProvider.list_models(http, "", &self.base_url).await
    }
}

impl ListModels for OllamaProvider {
    fn list_models(
        &self,
        http: &reqwest::Client,
        _api_key: &str,
        base_url: &str,
    ) -> impl std::future::Future<Output = Result<Vec<ModelInfo>>> + Send {
        let url = Self::tags_url(base_url);
        let http = http.clone();
        async move {
            let resp = http.get(url).send().await?;
            let status = resp.status();
            let text = resp.text().await?;
            if !status.is_success() {
                return Err(Error::Api {
                    provider: Provider::Ollama,
                    status: status.as_u16(),
                    body: text,
                });
            }

            let parsed: OllamaTagsResponse = serde_json::from_str(&text)?;
            Ok(parsed
                .models
                .into_iter()
                .map(|m| ModelInfo {
                    id: m.name,
                    display_name: None,
                    provider: Provider::Ollama,
                    created_at: m.modified_at,
                    max_input_tokens: None,
                    max_output_tokens: None,
                })
                .collect())
        }
    }
}

impl ProviderClient for OllamaProvider {
    async fn send(
        &self,
        http: &reqwest::Client,
        _api_key: &str,
        base_url: &str,
        req: ResponseRequest,
    ) -> Result<Response> {
        // Ollama tool/function calling is not currently modeled in llmoxide.
        // Ignore req.tools for now.
        let model = match req.model {
            Some(m) => m.0,
            None => Self::resolve_model(http, base_url).await,
        };

        let url = Self::chat_url(base_url);
        let messages = Self::messages_from_messages(&req.messages);

        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "stream": false,
        });
        if let Some(max) = req.max_output_tokens {
            body["options"] = serde_json::json!({ "num_predict": max });
        }

        let resp = http.post(url).json(&body).send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(Error::Api {
                provider: Provider::Ollama,
                status: status.as_u16(),
                body: text,
            });
        }

        let parsed: OllamaChatResponse = serde_json::from_str(&text)?;
        Ok(Response {
            model: Model::new(body["model"].as_str().unwrap_or(DEFAULT_OLLAMA_MODEL)),
            message: Message::text(Role::Assistant, parsed.message.content),
            tool_calls: Vec::new(),
        })
    }

    async fn stream<F>(
        &self,
        http: &reqwest::Client,
        _api_key: &str,
        base_url: &str,
        req: ResponseRequest,
        on_event: &mut F,
    ) -> Result<Response>
    where
        F: FnMut(Event) + ?Sized,
    {
        // Ollama tool/function calling is not currently modeled in llmoxide.
        // Ignore req.tools for now.
        let model = match req.model {
            Some(m) => m.0,
            None => Self::resolve_model(http, base_url).await,
        };

        let url = Self::chat_url(base_url);
        let messages = Self::messages_from_messages(&req.messages);

        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "stream": true,
        });
        if let Some(max) = req.max_output_tokens {
            body["options"] = serde_json::json!({ "num_predict": max });
        }

        let resp = http.post(url).json(&body).send().await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await?;
            return Err(Error::Api {
                provider: Provider::Ollama,
                status: status.as_u16(),
                body: text,
            });
        }

        let mut out = String::new();
        let mut buf = String::new();
        let mut bytes = resp.bytes_stream();
        while let Some(chunk) = bytes.next().await {
            let chunk = chunk?;
            buf.push_str(&String::from_utf8_lossy(&chunk));

            while let Some(idx) = buf.find('\n') {
                let line = buf[..idx].trim().to_string();
                buf.drain(..idx + 1);
                if line.is_empty() {
                    continue;
                }

                let parsed: OllamaChatStreamChunk = match serde_json::from_str(&line) {
                    Ok(v) => v,
                    Err(_) => continue,
                };

                if let Some(msg) = parsed.message
                    && !msg.content.is_empty()
                {
                    out.push_str(&msg.content);
                    on_event(Event::TextDelta(msg.content));
                }

                if parsed.done {
                    break;
                }
            }
        }

        let resp = Response {
            model: Model::new(body["model"].as_str().unwrap_or(DEFAULT_OLLAMA_MODEL)),
            message: Message::text(Role::Assistant, out),
            tool_calls: Vec::new(),
        };
        on_event(Event::Completed(resp.clone()));
        Ok(resp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tags_response_into_model_info() {
        let json = r#"
        {
          "models": [
            { "name": "llama3.1", "modified_at": "2026-01-01T00:00:00Z" }
          ]
        }
        "#;

        let parsed: OllamaTagsResponse = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.models.len(), 1);
        assert_eq!(parsed.models[0].name, "llama3.1");
    }

    #[test]
    fn parses_stream_chunk_delta() {
        let json = r#"{ "message": { "role": "assistant", "content": "hi" }, "done": false }"#;
        let parsed: OllamaChatStreamChunk = serde_json::from_str(json).unwrap();
        assert!(!parsed.done);
        assert_eq!(parsed.message.unwrap().content, "hi");
    }
}
