//! Runtime settings and the inference pool.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct UpdateConfigRequest {
    /// LLM steps a single agent attempt may spend. Must be > 0.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_llm_steps: Option<usize>,
    /// Cap on the num_ctx sent to Ollama for the coding agent, which also
    /// moves the compaction trigger with it. Must be >= 4096.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coding_agent_max_ctx: Option<u32>,
    /// Rounds of agent activity one user message may open. Must be > 0.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_agent_rounds: Option<usize>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct TierQuery {
    /// Defaults to the daemon's own default model, which is what the coding
    /// loop runs and therefore what the ladder is paid for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct OllamaEndpointUpdate {
    pub enabled: bool,
}
