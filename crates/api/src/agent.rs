//! Agents: creating and tuning them, and running a command in their container.

use serde::{Deserialize, Serialize};

use crate::ListOrCsv;

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct CreateAgentRequest {
    pub name: String,
    /// Whether this agent is available for routing. Defaults to enabled.
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// Accepted and ignored: the container belongs to the conversation, so an
    /// agent has no image to declare. Kept in the shape rather than rejected so
    /// a client that still sends one gets an agent instead of a 422.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// Which provider a model names is read off the name, so there is nothing
    /// to declare. Accepted and ignored for the same reason as `image`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// The agent's persona, in the first person.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// The models this agent may run on, best first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ListOrCsv>,
    /// One line saying what this agent is for, in the third person, shown to
    /// its fellow participants so they can decide whether to address it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// The exact tool set. Absent means none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<ListOrCsv>,
}

fn default_enabled() -> bool {
    true
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct UpdateAgentRequest {
    /// Enable or disable this agent without deleting it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// The models this agent may run on, best first. Replaces the whole list.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<ListOrCsv>,
    /// Inference power mode: extra-fast, fast, normal, intense or extra-intense.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_mode: Option<String>,
    /// One line saying what this agent is for, in the third person.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// The agent's persona, in the first person. Iterating on this is the main
    /// way an agent is tuned, so it has to be changeable without recreating the
    /// row.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// The exact tool set. Replaces the whole list; `[]` means no tools.
    ///
    /// Validated here rather than at run time: a typo should fail the request
    /// that made it, not silently leave an agent unable to work. There is no
    /// `"-"` sentinel any more — it existed because `NULL` meant the full
    /// coding set, and the set is always explicit now.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<ListOrCsv>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct AgentExecRequest {
    pub command: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub working_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct AttachAgentRequest {
    pub container: String,
    pub port: u16,
}

/// An agent as `GET /agents` returns it.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(default)]
pub struct Agent {
    pub id: i64,
    pub name: String,
    pub enabled: bool,
    /// The persona, in the first person.
    pub prompt: String,
    /// The models this agent may run on, best first.
    pub model: Vec<String>,
    /// An agent served before power modes existed runs at `normal`.
    #[serde(default = "default_power_mode")]
    pub power_mode: String,
    /// One line describing the agent, in the third person.
    pub summary: String,
    /// Exactly the tools this agent may call.
    pub tools: Vec<String>,
    /// What finishing a turn means for this agent.
    pub completion_rule: String,
    pub created_at: String,
}

/// The outcome of `POST /agents/:id/exec`.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(default)]
pub struct ExecResult {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
    pub timed_out: bool,
}

fn default_power_mode() -> String {
    "normal".to_string()
}
