use std::time::Duration;

use anyhow::{Context, Result, bail};
use tracing::{info, warn};

use crate::{
    ChatMessage, LlmProvider, LlmResponse, LlmTiming, PowerMode, Tool, ToolCall, ToolCallFunction,
};

const MAX_RETRIES: u32 = 2;
const RETRY_DELAY_SECS: u64 = 2;

/// LlmProvider backed by the OpenAI chat completions API.
pub struct OpenAiProvider {
    api_key: String,
    client: reqwest::Client,
    power_mode: PowerMode,
}

impl OpenAiProvider {
    pub fn new(api_key: String) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self {
            api_key,
            client,
            power_mode: PowerMode::Normal,
        })
    }

    pub fn with_power_mode(mut self, mode: PowerMode) -> Self {
        self.power_mode = mode;
        self
    }

    pub fn set_power_mode(&mut self, mode: PowerMode) {
        self.power_mode = mode;
    }

    /// Convert internal ChatMessage list to OpenAI JSON messages array.
    fn to_openai_messages(messages: &[ChatMessage]) -> Vec<serde_json::Value> {
        messages
            .iter()
            .map(|m| {
                let mut msg = serde_json::json!({
                    "role": m.role,
                    "content": m.content,
                });
                // Include tool_calls for assistant messages that made tool calls
                if let Some(ref tcs) = m.tool_calls {
                    let openai_tcs: Vec<serde_json::Value> = tcs
                        .iter()
                        .map(|tc| {
                            serde_json::json!({
                                "id": tc.id.as_deref().unwrap_or(""),
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments.to_string(),
                                }
                            })
                        })
                        .collect();
                    msg["tool_calls"] = serde_json::Value::Array(openai_tcs);
                }
                // Include tool_call_id for tool result messages
                if let Some(ref id) = m.tool_call_id {
                    msg["tool_call_id"] = serde_json::Value::String(id.clone());
                }
                msg
            })
            .collect()
    }

    /// Convert internal Tool list to OpenAI tools JSON array.
    fn to_openai_tools(tools: &[Tool]) -> Vec<serde_json::Value> {
        tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": t.function.name,
                        "description": t.function.description,
                        "parameters": t.function.parameters,
                    }
                })
            })
            .collect()
    }

    /// Parse tool calls from an OpenAI response message.
    fn parse_tool_calls(message: &serde_json::Value) -> Vec<ToolCall> {
        let Some(tcs) = message["tool_calls"].as_array() else {
            return vec![];
        };
        tcs.iter()
            .map(|tc| {
                let id = tc["id"].as_str().map(|s| s.to_string());
                let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                let args_str = tc["function"]["arguments"].as_str().unwrap_or("{}");
                let arguments: serde_json::Value =
                    serde_json::from_str(args_str).unwrap_or_default();
                ToolCall {
                    id,
                    function: ToolCallFunction { name, arguments },
                }
            })
            .collect()
    }

    /// Send a request to the OpenAI API with retry logic.
    async fn send_request(&self, body: &serde_json::Value) -> Result<serde_json::Value> {
        let mut last_err = None;
        for attempt in 0..=MAX_RETRIES {
            let result = self
                .client
                .post("https://api.openai.com/v1/chat/completions")
                .bearer_auth(&self.api_key)
                .json(body)
                .send()
                .await;

            let resp = match result {
                Ok(r) => r,
                Err(e) => {
                    last_err = Some(format!("failed to reach OpenAI API: {e}"));
                    if attempt < MAX_RETRIES {
                        warn!(attempt = attempt + 1, error = %e, "OpenAI request failed, retrying");
                        tokio::time::sleep(Duration::from_secs(RETRY_DELAY_SECS)).await;
                    }
                    continue;
                }
            };

            if resp.status() == reqwest::StatusCode::INTERNAL_SERVER_ERROR {
                let body_text = resp.text().await.unwrap_or_default();
                last_err = Some(format!("OpenAI API returned status 500: {body_text}"));
                if attempt < MAX_RETRIES {
                    warn!(attempt = attempt + 1, "OpenAI got HTTP 500, retrying");
                    tokio::time::sleep(Duration::from_secs(RETRY_DELAY_SECS)).await;
                }
                continue;
            }

            if !resp.status().is_success() {
                let status = resp.status();
                let body_text = resp.text().await.unwrap_or_default();
                bail!("OpenAI API returned status {}: {}", status, body_text);
            }

            let json: serde_json::Value = resp
                .json()
                .await
                .context("failed to parse OpenAI response")?;

            // Check for API-level errors
            if let Some(err) = json.get("error") {
                let msg = err["message"].as_str().unwrap_or("unknown API error");
                bail!("OpenAI API error: {msg}");
            }

            return Ok(json);
        }

        bail!(
            "{}",
            last_err.unwrap_or_else(|| "OpenAI request failed".to_string())
        )
    }
}

impl LlmProvider for OpenAiProvider {
    async fn ensure_ready(&self, _model: &str) -> Result<()> {
        // OpenAI is a hosted service — nothing to start.
        Ok(())
    }

    async fn chat(
        &self,
        model: &str,
        messages: Vec<ChatMessage>,
        max_tokens: Option<u32>,
        think: Option<bool>,
    ) -> Result<(String, LlmTiming)> {
        let start = std::time::Instant::now();
        let openai_msgs = Self::to_openai_messages(&messages);
        let mut body = serde_json::json!({
            "model": model,
            "messages": openai_msgs,
        });
        if let Some(cap) = max_tokens {
            body["max_completion_tokens"] = serde_json::json!(self.power_mode.cap(cap));
        }
        // Disable reasoning for models that support it (GPT-5+) when think=false.
        // Without this, reasoning models exhaust max_completion_tokens on internal
        // reasoning tokens, leaving nothing for visible content.
        if think == Some(false) {
            body["reasoning_effort"] = serde_json::json!("none");
        } else if model.starts_with("gpt-5") || model.starts_with("o1") || model.starts_with("o3") {
            let effort = match self.power_mode {
                PowerMode::ExtraFast => "low",
                PowerMode::Fast | PowerMode::Normal => "medium",
                PowerMode::Intense | PowerMode::ExtraIntense => "high",
            };
            body["reasoning_effort"] = serde_json::json!(effort);
        }

        info!(
            model,
            ?max_tokens,
            ?think,
            message_count = messages.len(),
            "openai: chat"
        );
        let json = self.send_request(&body).await?;

        info!(model, response = %json, "openai: chat raw response");

        let content = json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();

        if content.is_empty() {
            warn!(
                model,
                finish_reason = json["choices"][0]["finish_reason"]
                    .as_str()
                    .unwrap_or("unknown"),
                "openai: chat returned empty content"
            );
        }

        let elapsed_ms = start.elapsed().as_millis() as u64;
        let prompt_tokens = json["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as u32;
        let completion_tokens = json["usage"]["completion_tokens"].as_u64().unwrap_or(0) as u32;
        let timing = LlmTiming {
            total_duration_ns: elapsed_ms * 1_000_000,
            prompt_eval_count: prompt_tokens,
            eval_count: completion_tokens,
            ..Default::default()
        };
        info!(
            model,
            elapsed_ms,
            reply_len = content.len(),
            prompt_tokens,
            completion_tokens,
            "openai: chat complete"
        );
        Ok((content, timing))
    }

    async fn chat_with_tools(
        &self,
        model: &str,
        messages: Vec<ChatMessage>,
        tools: Vec<Tool>,
        max_tokens: Option<u32>,
    ) -> Result<(LlmResponse, LlmTiming)> {
        let start = std::time::Instant::now();
        let openai_msgs = Self::to_openai_messages(&messages);
        let openai_tools = Self::to_openai_tools(&tools);

        let mut body = serde_json::json!({
            "model": model,
            "messages": openai_msgs,
            "tools": openai_tools,
        });
        // Honoured here too, though nothing on this path is fitting a local
        // window: a caller that asked for a shorter reply asked the question
        // of the backend, not of Ollama.
        if let Some(max_tokens) = max_tokens {
            body["max_tokens"] = serde_json::json!(max_tokens);
        }

        info!(
            model,
            message_count = messages.len(),
            tool_count = tools.len(),
            "openai: chat_with_tools"
        );
        let json = self.send_request(&body).await?;

        info!(model, response = %json, "openai: chat_with_tools raw response");

        let choice = &json["choices"][0];
        let message = &choice["message"];
        let finish_reason = choice["finish_reason"].as_str().unwrap_or("");

        let elapsed_ms = start.elapsed().as_millis() as u64;
        let prompt_tokens = json["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as u32;
        let completion_tokens = json["usage"]["completion_tokens"].as_u64().unwrap_or(0) as u32;
        let timing = LlmTiming {
            total_duration_ns: elapsed_ms * 1_000_000,
            prompt_eval_count: prompt_tokens,
            eval_count: completion_tokens,
            ..Default::default()
        };

        if finish_reason == "tool_calls" {
            let tool_calls = Self::parse_tool_calls(message);
            if !tool_calls.is_empty() {
                info!(
                    model,
                    elapsed_ms,
                    prompt_tokens,
                    completion_tokens,
                    tool_call_count = tool_calls.len(),
                    "openai: chat_with_tools returned tool calls"
                );
                return Ok((LlmResponse::ToolCalls(tool_calls), timing));
            }
        }

        let content = message["content"].as_str().unwrap_or("").to_string();
        info!(
            model,
            elapsed_ms,
            reply_len = content.len(),
            prompt_tokens,
            completion_tokens,
            "openai: chat_with_tools returned text"
        );
        Ok((LlmResponse::Text(content), timing))
    }

    fn context_window(&self, _model: &str) -> u32 {
        // OpenAI models have large context windows; return u32::MAX
        // to signal "unlimited" — let the API handle truncation.
        u32::MAX
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ToolFunction;

    #[test]
    fn test_to_openai_messages_simple() {
        let msgs = vec![
            ChatMessage::new("system", "You are helpful"),
            ChatMessage::new("user", "Hello"),
        ];
        let openai = OpenAiProvider::to_openai_messages(&msgs);
        assert_eq!(openai.len(), 2);
        assert_eq!(openai[0]["role"], "system");
        assert_eq!(openai[0]["content"], "You are helpful");
        assert_eq!(openai[1]["role"], "user");
        // No tool_calls or tool_call_id keys
        assert!(openai[0].get("tool_calls").is_none());
        assert!(openai[0].get("tool_call_id").is_none());
    }

    #[test]
    fn test_to_openai_messages_tool_result() {
        let msg = ChatMessage {
            role: "tool".to_string(),
            content: "result output".to_string(),
            tool_calls: None,
            tool_call_id: Some("call_abc123".to_string()),
        };
        let openai = OpenAiProvider::to_openai_messages(&[msg]);
        assert_eq!(openai[0]["role"], "tool");
        assert_eq!(openai[0]["tool_call_id"], "call_abc123");
    }

    #[test]
    fn test_to_openai_tools() {
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: ToolFunction {
                name: "run_command".to_string(),
                description: "Execute a shell command".to_string(),
                parameters: serde_json::json!({"type": "object"}),
            },
        }];
        let openai = OpenAiProvider::to_openai_tools(&tools);
        assert_eq!(openai.len(), 1);
        assert_eq!(openai[0]["type"], "function");
        assert_eq!(openai[0]["function"]["name"], "run_command");
    }

    #[test]
    fn test_parse_tool_calls() {
        let message = serde_json::json!({
            "tool_calls": [{
                "id": "call_abc",
                "type": "function",
                "function": {
                    "name": "run_command",
                    "arguments": "{\"command\": \"ls\"}"
                }
            }]
        });
        let tcs = OpenAiProvider::parse_tool_calls(&message);
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].id.as_deref(), Some("call_abc"));
        assert_eq!(tcs[0].function.name, "run_command");
        assert_eq!(tcs[0].function.arguments["command"], "ls");
    }

    #[test]
    fn test_parse_tool_calls_empty() {
        let message = serde_json::json!({"content": "hello"});
        let tcs = OpenAiProvider::parse_tool_calls(&message);
        assert!(tcs.is_empty());
    }
}
