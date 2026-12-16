//! Sending a message and getting a reply, synchronously or in one shot.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct ChatRequest {
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    /// Opt-in for evaluation clients: closing /chat/stream cancels the turn.
    /// Ordinary chat clients retain the existing background-completion behavior.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cancel_on_disconnect: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct HistoryParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<i64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct InferRequest {
    pub prompt: String,
    /// Defaults to the daemon's own default model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Optional system prompt. There is no persona here by default: a caller
    /// that wants one says so, rather than inheriting a conversation's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Reasoning. **Off unless asked for**, which is the opposite of the
    /// model's own default and deliberate.
    ///
    /// Measured against the deployed daemon on "capitale de la France ?":
    /// thinking on took 33.7 s, spent all 1024 tokens of budget and returned an
    /// *empty* string; off took 262 ms and returned "Paris". This is the same
    /// failure the coding agent hit -- 89% of its empty responses were thinking
    /// budget exhaustion -- and it bites harder here, because a single-shot
    /// endpoint has no second turn in which to recover.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub think: Option<bool>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(default)]
pub struct InferResponse {
    pub model: String,
    pub response: String,
    pub elapsed_ms: u64,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

/// The answer to `POST /chat`: everything written in the conversation during
/// the turn, as one reply.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(default)]
pub struct ChatResponse {
    pub reply: String,
    pub conversation_id: i64,
    pub elapsed_ms: u64,
}

/// The answer to a `!command`, from `POST /conversations/:id/shell` or from
/// `POST /chat` when the message opens with `!`.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ShellResponse {
    pub conversation_id: i64,
    /// The console block, command and output, as the conversation stores it.
    pub transcript: String,
    pub exit_code: i32,
    #[serde(default)]
    pub elapsed_ms: u64,
}

/// What `POST /chat` answers: a reply, or the transcript of a shell command.
///
/// Two shapes on one route because `!` is routed to the container. A client
/// that expected `reply` alone failed with `missing field reply` on the one
/// free way to look inside a container -- a parse error on a response that had
/// worked perfectly. The shell shape comes first because it is the one with a
/// field the other lacks; the reply shape tolerates anything.
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum ChatAnswer {
    Shell(ShellResponse),
    Reply(ChatResponse),
}
