//! Conversations, their messages, their participants and their tasks.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct CreateConversationRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Bind this conversation to a workspace path — a Hugo page bundle
    /// directory, or the file for a single-file post.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_planner_depth: Option<u32>,
    /// Container image for this conversation, or absent for no container.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// The Continuity task this conversation is for.
    ///
    /// Settable here as well as through `PATCH`, so a client that creates a
    /// conversation *for* a task binds it in one call rather than creating an
    /// unbound one and racing its own second request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct UpdateConversationRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<i64>,
    /// The Continuity task this conversation is for.
    ///
    /// `Some("")` unbinds. A conversation that wandered off its task should
    /// stop claiming it rather than keep an objective nobody is working on,
    /// and the empty string is how a client says so without a second route.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct SetConversationAgentsRequest {
    /// The complete participant list. Empty means nobody, which is how a
    /// conversation is returned to plain chat without deleting anything.
    pub agent_ids: Vec<i64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct PostMessageRequest {
    pub content: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(default)]
pub struct PostMessageResponse {
    pub message_id: i64,
    pub conversation_id: i64,
    /// True when a turn was already in flight, so this message will be answered
    /// by that runner's next pass rather than by one started here.
    pub queued: bool,
    /// Agents an `@mention` pulled into the conversation, so a client can say
    /// so rather than leaving a new name to appear in the banner unexplained.
    pub invited: Vec<String>,
}

/// Request body of `POST /conversations/:id/shell`.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct ShellRequest {
    /// The command line, written without the `!`. A leading one is tolerated
    /// and stripped, because the notation is what a person types.
    pub command: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub working_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ByPathParams {
    pub path: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ByTaskParams {
    pub task_id: String,
}

/// A conversation as `GET /conversations` and its siblings return it.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(default)]
pub struct Conversation {
    pub id: i64,
    pub title: String,
    /// The workspace path this conversation is bound to, if any.
    pub path: Option<String>,
    pub backend: String,
    /// Only a fallback for an agent that declares no model of its own.
    pub model: String,
    pub system_prompt: Option<String>,
    /// The container image, or `null` for a conversation without one.
    pub image: Option<String>,
    /// The container's current directory, `null` when no container is running.
    pub working_dir: Option<String>,
    pub max_planner_depth: i32,
    pub created_at: String,
    pub updated_at: String,
}

/// One message of a conversation's history.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(default)]
pub struct Message {
    pub id: i64,
    pub conversation_id: i64,
    pub user: String,
    pub role: String,
    pub content: String,
    pub metadata: Option<String>,
    /// The agent that wrote it, `null` for the human.
    pub agent_id: Option<i64>,
    pub created_at: String,
}

/// A task carried by a conversation: what is to be done, and the check that
/// proves it was.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(default)]
pub struct ConversationTask {
    pub id: i64,
    pub conversation_id: i64,
    /// `turn` or `conversation`.
    pub scope: String,
    pub title: String,
    pub details: Option<String>,
    pub check_command: String,
    pub check_tool: Option<String>,
    pub check_args: Option<String>,
    pub expected_output: Option<String>,
    /// `open`, `proven`, `abandoned` or `answered`.
    pub status: String,
    pub created_by: String,
    pub assigned_to: Option<String>,
    pub created_at: String,
    pub proven_at: Option<String>,
    /// `task` or `question`. A row from before the column existed is a task,
    /// not a blank kind that would fall through every arm of a match.
    #[serde(default = "default_kind")]
    pub kind: String,
    /// The answer to a question, once there is one.
    pub answer: Option<String>,
}

fn default_kind() -> String {
    "task".to_string()
}
