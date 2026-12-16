//! moulinette's view of alexd: the transport is `client::Client`, and what is
//! kept here is moulinette's own policy -- retries, its long timeout, and the
//! projection of stream events its reports are written against.

use anyhow::{Result, bail};

pub use api::{ChatAnswer, Conversation, ExecResult, Message as HistoryMessage};

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum AgentEvent {
    Classification {
        delegate: bool,
        elapsed_ms: f64,
    },
    ToolCall {
        iteration: usize,
        command: String,
    },
    ToolResult {
        iteration: usize,
        exit_code: i32,
        output: String,
    },
    PlannerStart,
    PlanStep {
        step: usize,
        description: String,
    },
    PlanStepComplete {
        step: usize,
        elapsed_ms: f64,
    },
    LlmCall {
        role: String,
        prompt_tokens: u32,
        completion_tokens: u32,
        elapsed_ms: f64,
    },
    Reply {
        content: String,
        conversation_id: i64,
        elapsed_ms: u64,
    },
    Error {
        message: String,
    },
    /// An agent decided it had nothing useful to add this round.
    Passed {
        agent: String,
    },
    /// A message was persisted, by the human or by an agent.
    Message {
        role: String,
        agent: Option<String>,
        content: String,
    },
    Other(String),
}

/// Compact, stable representation used by exercise event assertions.
pub fn event_summary(event: &AgentEvent) -> String {
    match event {
        AgentEvent::Classification { delegate, .. } => {
            format!("classification:delegate={delegate}")
        }
        AgentEvent::ToolCall { command, .. } => format!("tool_call:{command}"),
        AgentEvent::ToolResult {
            exit_code, output, ..
        } => format!("tool_result:exit={exit_code}:{output}"),
        AgentEvent::PlannerStart => "planner_start".to_string(),
        AgentEvent::Passed { agent } => format!("passed:{agent}"),
        // The author matters more than the text: these assertions are about
        // who spoke, which is the whole question in a conversation with
        // several agents.
        AgentEvent::Message {
            role,
            agent,
            content,
        } => format!(
            "message:{role}:{}:{content}",
            agent.as_deref().unwrap_or("humain")
        ),
        AgentEvent::PlanStep { description, .. } => format!("plan_step:{description}"),
        AgentEvent::PlanStepComplete { .. } => "plan_step_complete".to_string(),
        AgentEvent::LlmCall { role, .. } => format!("llm_call:{role}"),
        AgentEvent::Reply { .. } => "reply".to_string(),
        AgentEvent::Error { message } => format!("error:{message}"),
        AgentEvent::Other(value) => format!("other:{value}"),
    }
}

pub struct Client {
    inner: client::Client,
}

impl Client {
    pub fn new(base_url: &str) -> Self {
        let http = client::auth::builder()
            .timeout(std::time::Duration::from_secs(900))
            .build()
            .expect("failed to build HTTP client");
        Self {
            inner: client::Client::with_http(base_url, http),
        }
    }

    /// Set the coding agent's context cap on the daemon, before the run.
    ///
    /// Global rather than per-conversation, so it has to go through
    /// `/config` — and it has to succeed. A suite that silently ran at the
    /// daemon's previous window would produce a report whose header names the
    /// window that was actually applied, which is right, but the operator
    /// asked for a different one and would not learn that until comparing.
    pub async fn set_coding_agent_max_ctx(&self, value: u32) -> Result<()> {
        self.inner
            .update_config(&api::UpdateConfigRequest {
                max_llm_steps: None,
                coding_agent_max_ctx: Some(value),
                max_agent_rounds: None,
            })
            .await
    }

    /// The daemon's version, or `None` when it cannot be read.
    ///
    /// `None` is deliberately not an answer: the caller compares two versions
    /// and a failed read is not evidence that they differ. A daemon that is
    /// down will be reported by the next request that needs it.
    pub async fn daemon_version(&self) -> Option<String> {
        self.inner.version().await
    }

    pub async fn status(&self) -> Result<serde_json::Value> {
        self.inner.status().await
    }

    /// Create a conversation and seat nobody in particular.
    ///
    /// `agent_id` used to be passed here, defaulting to 1 — so every exercise
    /// seated `command` before the first message, and the suite measured a
    /// system where the right agent had already been chosen for it. The daemon
    /// seats only `alex`, whose job is to work out who should answer; leaving
    /// it to do that is the difference between testing the agents and testing
    /// the dispatch.
    ///
    /// An exercise that genuinely is about one agent still names it with
    /// `agent_names`, which replaces the whole list.
    pub async fn create_conversation(
        &self,
        title: &str,
        backend: Option<&str>,
        model: Option<&str>,
        max_planner_depth: Option<u32>,
    ) -> Result<Conversation> {
        let request = api::CreateConversationRequest {
            title: Some(title.to_string()),
            path: None,
            backend: backend.map(str::to_string),
            model: model.map(str::to_string),
            system_prompt: None,
            agent_id: None,
            max_planner_depth,
            image: None,
            task_id: None,
        };
        let mut attempt = 0;
        loop {
            match self.inner.create_conversation(&request).await {
                Ok(conversation) => return Ok(conversation),
                Err(e) if attempt < 2 && e.downcast_ref::<client::HttpError>().is_some() => {
                    eprintln!("{e}, retrying in 2s...");
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    attempt += 1;
                }
                Err(e) => return Err(e),
            }
        }
    }

    #[allow(dead_code)]
    pub async fn chat(&self, content: &str, conversation_id: i64) -> Result<ChatAnswer> {
        self.inner
            .chat(&api::ChatRequest {
                content: content.to_string(),
                conversation_id: Some(conversation_id),
                timeout_secs: None,
                cancel_on_disconnect: false,
            })
            .await
    }

    pub async fn agent_exec(
        &self,
        conversation_id: i64,
        command: &str,
        timeout_secs: Option<u64>,
    ) -> Result<ExecResult> {
        self.inner
            .agent_exec(
                conversation_id,
                &api::AgentExecRequest {
                    command: command.to_string(),
                    working_dir: None,
                    timeout_secs,
                },
            )
            .await
    }

    pub async fn trace(&self, conversation_id: i64) -> Option<serde_json::Value> {
        self.inner.trace(conversation_id).await
    }

    pub async fn history(&self, conversation_id: i64) -> Result<Vec<HistoryMessage>> {
        self.inner.history(Some(conversation_id), 100).await
    }

    /// Send a chat request and collect SSE events incrementally into a shared
    /// vec.  Because each chunk is pushed as it arrives, events already
    /// collected survive if the caller cancels this future (e.g. on timeout).
    pub async fn chat_stream_into(
        &self,
        content: &str,
        conversation_id: i64,
        timeout_secs: Option<u64>,
        events: &std::sync::Mutex<Vec<AgentEvent>>,
    ) -> Result<()> {
        let request = api::ChatRequest {
            content: content.to_string(),
            conversation_id: Some(conversation_id),
            timeout_secs,
            cancel_on_disconnect: false,
        };
        self.inner
            .chat_stream(&request, |data| {
                events.lock().unwrap().push(parse_sse_event(data));
            })
            .await
    }

    pub async fn list_conversations(&self) -> Result<Vec<Conversation>> {
        self.inner.list_conversations().await
    }

    /// Replace a conversation's participant list.
    ///
    /// `create_conversation` takes one agent because that is what almost every
    /// exercise needs; an exercise about several agents answering each other
    /// sets the list afterwards.
    pub async fn set_conversation_agents(&self, id: i64, agent_ids: &[i64]) -> Result<()> {
        self.inner.set_conversation_agents(id, agent_ids).await
    }

    /// Every agent's id and name, for turning a message author into a name.
    pub async fn agent_names(&self) -> Result<std::collections::HashMap<i64, String>> {
        Ok(self
            .inner
            .list_agents()
            .await?
            .into_iter()
            .map(|a| (a.id, a.name))
            .collect())
    }

    /// Agent ids by name, for an exercise that names its participants.
    ///
    /// Ids are database-specific: `6` is the archivist on this daemon and
    /// something else on a fresh one, so an exercise written with numbers
    /// silently seats the wrong agents rather than failing. Names are what the
    /// exercise actually means.
    pub async fn agent_ids_by_name(&self, names: &[String]) -> Result<Vec<i64>> {
        let agents = self.inner.list_agents().await?;
        let mut ids = Vec::with_capacity(names.len());
        for name in names {
            match agents.iter().find(|a| &a.name == name) {
                Some(a) => ids.push(a.id),
                None => bail!(
                    "no agent named {name:?} on this daemon; it has: {}",
                    agents
                        .iter()
                        .map(|a| a.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            }
        }
        Ok(ids)
    }

    pub async fn delete_conversation(&self, id: i64) -> Result<()> {
        self.inner.delete_conversation(id).await
    }

    /// Ask the daemon to stop whatever this conversation is doing.
    ///
    /// Cooperative: the turn finishes the inference it is in and reports the
    /// work it did. Without it an abandoned exercise kept running server-side
    /// — the next exercise then queued behind an inference nobody was waiting
    /// for, and a timeout cost the run twice.
    pub async fn cancel_turn(&self, conversation_id: i64) -> Result<()> {
        self.inner.cancel_turn(conversation_id).await
    }

    pub async fn agent_stop(&self, conversation_id: i64) -> Result<()> {
        self.inner.agent_stop(conversation_id).await
    }
}

/// Project one stream payload onto the events reports are written against.
///
/// Anything else -- an event moulinette does not project, one this build does
/// not know, or a payload that does not parse -- is kept raw in `Other`, so a
/// report still shows what the daemon sent.
fn parse_sse_event(data: &str) -> AgentEvent {
    use api::ChatStreamEvent as E;
    match client::parse_event(data) {
        Ok(E::Classification {
            delegate,
            elapsed_ms,
            ..
        }) => AgentEvent::Classification {
            delegate,
            elapsed_ms,
        },
        Ok(E::ToolCall { iteration, command }) => AgentEvent::ToolCall { iteration, command },
        Ok(E::ToolResult {
            iteration,
            exit_code,
            output,
        }) => AgentEvent::ToolResult {
            iteration,
            exit_code,
            output,
        },
        Ok(E::PlannerStart) => AgentEvent::PlannerStart,
        Ok(E::Passed { agent }) => AgentEvent::Passed { agent },
        Ok(E::Message {
            role,
            agent,
            content,
            ..
        }) => AgentEvent::Message {
            role,
            agent,
            content,
        },
        Ok(E::PlanStep { step, description }) => AgentEvent::PlanStep { step, description },
        Ok(E::PlanStepComplete { step, elapsed_ms }) => {
            AgentEvent::PlanStepComplete { step, elapsed_ms }
        }
        Ok(E::LlmCall {
            role,
            prompt_tokens,
            completion_tokens,
            elapsed_ms,
        }) => AgentEvent::LlmCall {
            role,
            prompt_tokens,
            completion_tokens,
            elapsed_ms,
        },
        Ok(E::Reply {
            content,
            conversation_id,
            elapsed_ms,
        }) => AgentEvent::Reply {
            content,
            conversation_id,
            elapsed_ms,
        },
        Ok(E::Error { message }) => AgentEvent::Error { message },
        _ => AgentEvent::Other(data.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_projected_event_keeps_its_fields() {
        let event =
            parse_sse_event(r#"{"type":"tool_result","iteration":2,"exit_code":1,"output":"x"}"#);
        assert_eq!(event_summary(&event), "tool_result:exit=1:x");
    }

    #[test]
    fn an_event_moulinette_does_not_project_is_kept_raw() {
        let raw = r#"{"type":"inference_started","agent":"a","model":"m","conversation_id":1}"#;
        assert_eq!(event_summary(&parse_sse_event(raw)), format!("other:{raw}"));
        let unknown = r#"{"type":"from_the_future"}"#;
        assert_eq!(
            event_summary(&parse_sse_event(unknown)),
            format!("other:{unknown}")
        );
    }
}
