use crate::registry::ToolRegistry;
use async_trait::async_trait;
use llmoxide::{Client, Message, Prompt, Response, ResponseRequest, Role};

#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    #[error("unknown tool: {tool}")]
    UnknownTool { tool: String },

    #[error("invalid arguments for tool {tool}: {details}")]
    InvalidArguments { tool: String, details: String },

    #[error("tool handler error for {tool}: {details}")]
    Handler { tool: String, details: String },

    #[error("provider returned tool call without id for {tool}")]
    MissingCallId { tool: String },
}

#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Maximum number of tool rounds (model -> tools -> model ...).
    pub max_rounds: usize,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self { max_rounds: 8 }
    }
}

#[async_trait(?Send)]
pub trait ToolRunner {
    async fn run_with_tools(
        &self,
        req: ResponseRequest,
        tools: &ToolRegistry,
        cfg: RunConfig,
    ) -> Result<Response, llmoxide::Error>;
}

#[async_trait(?Send)]
pub trait ToolRunnerText {
    async fn run_with_tools_text(
        &self,
        prompt: impl Into<String> + Send,
        tools: &ToolRegistry,
        cfg: RunConfig,
    ) -> Result<Response, llmoxide::Error>;
}

#[async_trait(?Send)]
impl ToolRunner for Client {
    async fn run_with_tools(
        &self,
        mut req: ResponseRequest,
        tools: &ToolRegistry,
        cfg: RunConfig,
    ) -> Result<Response, llmoxide::Error> {
        // Attach schemas once; providers will ignore if unsupported.
        req = req.tools(tools.specs());
        let mut history = req.messages;

        for _round in 0..cfg.max_rounds {
            let req_round = ResponseRequest {
                model: req.model.clone(),
                messages: history.clone(),
                max_output_tokens: req.max_output_tokens,
                tools: req.tools.clone(),
            };
            let resp = self.send(req_round).await?;

            if resp.tool_calls.is_empty() {
                return Ok(resp);
            }

            let mut tool_messages: Vec<Message> = Vec::with_capacity(resp.tool_calls.len());

            for call in &resp.tool_calls {
                let call_id = call.id.clone().ok_or_else(|| {
                    llmoxide::Error::InvalidInput(
                        ToolError::MissingCallId {
                            tool: call.name.clone(),
                        }
                        .to_string()
                        .into(),
                    )
                })?;
                let (_name, out) = tools.dispatch(call).await.map_err(|e| {
                    // Map tool-layer errors into llmoxide::Error::InvalidInput for now.
                    llmoxide::Error::InvalidInput(e.to_string().into())
                })?;
                history.push(Message::tool_call(
                    call_id.clone(),
                    call.name.clone(),
                    call.arguments.clone(),
                ));
                tool_messages.push(Message::tool_result_named(call_id, call.name.clone(), out));
            }

            history.extend(tool_messages);
        }

        // If we hit the round limit, do one final call without executing tools.
        let final_req = ResponseRequest {
            model: req.model,
            messages: history,
            max_output_tokens: req.max_output_tokens,
            tools: req.tools,
        };
        self.send(final_req).await
    }
}

#[async_trait(?Send)]
impl ToolRunnerText for Client {
    async fn run_with_tools_text(
        &self,
        prompt: impl Into<String> + Send,
        tools: &ToolRegistry,
        cfg: RunConfig,
    ) -> Result<Response, llmoxide::Error> {
        let req = ResponseRequest::new_auto().push_message(Message::text(Role::User, prompt));
        self.run_with_tools(req, tools, cfg).await
    }
}

#[async_trait(?Send)]
impl ToolRunnerText for Prompt {
    async fn run_with_tools_text(
        &self,
        prompt: impl Into<String> + Send,
        tools: &ToolRegistry,
        cfg: RunConfig,
    ) -> Result<Response, llmoxide::Error> {
        self.client().run_with_tools_text(prompt, tools, cfg).await
    }
}
