mod behavior;
#[cfg(test)]
mod behavior_tests;
mod context;
pub mod selfapi;
#[cfg(test)]
mod skill_tests;
mod skills;

pub mod trace;

use http::StatusCode;

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::{broadcast, mpsc};
use tracing::{debug, info, warn};

use api::{ChatRequest, ChatStreamEvent};
use behavior::{AttemptEvidence, ExplorationGuard, task_context};
use container::AgentManager;
use llm::{
    LlmProvider, LlmResponse, LlmTiming, OllamaManager, OllamaProvider, Tool, ToolCall,
    ToolFunction, estimate_tokens_from_bytes, minimal_num_ctx, openai::OpenAiProvider,
};
use store::Database;
use tools::redirect::{REDIRECTABLE_TOOLS, SCRATCH_ROOT};
use tools::{truncate_for_model, truncate_str};

mod budget;
mod cancel;
mod checks;
mod compaction;
mod conversation;
mod intent;
mod prompts;
mod settings;
mod tasks;
mod tool_loop;
mod toolset;
mod turn;
mod workspace;
mod xml_calls;

pub use budget::*;
pub use cancel::*;
pub(crate) use checks::*;
pub(crate) use compaction::*;
pub use conversation::*;
pub use intent::*;
pub use prompts::*;
pub use settings::*;
pub use tasks::*;
pub(crate) use tool_loop::*;
pub use toolset::*;
pub use turn::*;
pub use workspace::*;
pub(crate) use xml_calls::*;

#[cfg(test)]
mod test_support;

/// Everything a turn needs: the store, the inference pool, the containers, and
/// the per-conversation state that keeps turns single-flight and observable.
///
/// What the HTTP daemon adds on top -- the infrastructure snapshot, its own
/// start time -- lives in `alexd::AppState`, which holds one of these.
#[derive(Clone)]
pub struct Engine {
    pub api_key: Option<String>,
    pub ollama: OllamaManager,
    pub agent: AgentManager,
    pub db: Database,
    /// Skip the synthesis LLM call after coding agent completes.
    pub skip_synthesis: bool,
    /// Per-conversation broadcast channels for SSE event subscription.
    pub event_buses: Arc<Mutex<HashMap<i64, broadcast::Sender<ChatStreamEvent>>>>,
    /// Conversations with a turn runner in flight, and how to wait for one.
    ///
    /// Single-flight per conversation: a message posted mid-inference is stored
    /// and left for the running runner to pick up, rather than starting a
    /// second turn that would answer the same history twice and fight the first
    /// one for the GPU.
    ///
    /// The `Notify` is what lets `POST /chat` stay synchronous: it waits for
    /// the runner to finish the turn rather than for one agent's reply, which
    /// is the only definition that still means anything once a turn can hold
    /// several speakers.
    pub turns: Arc<Mutex<HashMap<i64, Arc<tokio::sync::Notify>>>>,
    /// Set once SIGTERM arrives: finish what is running, take nothing new.
    ///
    /// In the state and not in a `static` because the integration tests run
    /// several daemons in one process, in parallel. A global would have one
    /// test's shutdown refuse another test's turn, and the failure would look
    /// like a flake.
    pub draining: Arc<std::sync::atomic::AtomicBool>,
}

// ---------------------------------------------------------------------------
// BackendInstance — dispatch enum implementing LlmProvider
// ---------------------------------------------------------------------------

enum BackendInstance {
    Ollama {
        provider: OllamaProvider,
        event_tx: Option<broadcast::Sender<ChatStreamEvent>>,
        conversation_id: i64,
        agent: String,
        power_mode: llm::PowerMode,
    },
    OpenAi(OpenAiProvider),
}

impl BackendInstance {
    fn set_power_mode(&mut self, mode: llm::PowerMode) {
        match self {
            Self::Ollama {
                provider,
                power_mode,
                ..
            } => {
                provider.power_mode = mode;
                *power_mode = mode;
            }
            Self::OpenAi(provider) => provider.set_power_mode(mode),
        }
    }
}

impl LlmProvider for BackendInstance {
    async fn ensure_ready(&self, model: &str) -> anyhow::Result<()> {
        match self {
            Self::Ollama { provider: p, .. } => p.ensure_ready(model).await,
            Self::OpenAi(p) => p.ensure_ready(model).await,
        }
    }

    async fn chat(
        &self,
        model: &str,
        messages: Vec<llm::ChatMessage>,
        max_tokens: Option<u32>,
        think: Option<bool>,
    ) -> anyhow::Result<(String, LlmTiming)> {
        match self {
            Self::Ollama {
                provider: p,
                event_tx,
                conversation_id,
                agent,
                ..
            } => {
                let started = Instant::now();
                emit_inference_event(
                    event_tx,
                    ChatStreamEvent::InferenceQueued {
                        agent: agent.clone(),
                        model: model.to_string(),
                        conversation_id: *conversation_id,
                    },
                );
                if p.manager.inference_queue_depth() > 0 {
                    emit_inference_event(
                        event_tx,
                        ChatStreamEvent::InferenceBlocked {
                            agent: agent.clone(),
                            model: model.to_string(),
                            conversation_id: *conversation_id,
                            queue_depth: p.manager.inference_queue_depth(),
                        },
                    );
                }
                emit_inference_event(
                    event_tx,
                    ChatStreamEvent::InferenceStarted {
                        agent: agent.clone(),
                        model: model.to_string(),
                        conversation_id: *conversation_id,
                    },
                );
                // Kept so a refused window can be retried on a smaller one.
                // The clone costs a copy of the prompt against the price of an
                // inference, and without it every path that is not a coding
                // loop dies on the refusal: six of the twenty-one failures in
                // the 2026-09-26 03h50 run were turns that never ran at all.
                let retry_from = messages.clone();
                let result = match p.chat(model, messages, max_tokens, think).await {
                    Err(error) => {
                        match chat_retry_messages(
                            retry_from,
                            &error,
                            max_tokens,
                            *conversation_id,
                            event_tx,
                        ) {
                            Some(smaller) => p.chat(model, smaller, max_tokens, think).await,
                            None => Err(error),
                        }
                    }
                    landed => landed,
                };
                emit_inference_event(
                    event_tx,
                    ChatStreamEvent::InferenceFinished {
                        agent: agent.clone(),
                        model: model.to_string(),
                        conversation_id: *conversation_id,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        success: result.is_ok(),
                        endpoint: result
                            .as_ref()
                            .map(|(_, timing)| timing.endpoint.clone())
                            .unwrap_or_default(),
                        queue_ms: result
                            .as_ref()
                            .map_or(0, |(_, timing)| timing.queue_ns / 1_000_000),
                        load_ms: result
                            .as_ref()
                            .map_or(0, |(_, timing)| timing.load_duration_ns / 1_000_000),
                        inference_ms: result
                            .as_ref()
                            .map_or(0, |(_, timing)| timing.inference_ns() / 1_000_000),
                    },
                );
                result
            }
            Self::OpenAi(p) => p.chat(model, messages, max_tokens, think).await,
        }
    }

    async fn chat_with_tools(
        &self,
        model: &str,
        messages: Vec<llm::ChatMessage>,
        tools: Vec<Tool>,
        max_tokens: Option<u32>,
    ) -> anyhow::Result<(LlmResponse, LlmTiming)> {
        match self {
            Self::Ollama {
                provider: p,
                event_tx,
                conversation_id,
                agent,
                ..
            } => {
                let started = Instant::now();
                emit_inference_event(
                    event_tx,
                    ChatStreamEvent::InferenceQueued {
                        agent: agent.clone(),
                        model: model.to_string(),
                        conversation_id: *conversation_id,
                    },
                );
                if p.manager.inference_queue_depth() > 0 {
                    emit_inference_event(
                        event_tx,
                        ChatStreamEvent::InferenceBlocked {
                            agent: agent.clone(),
                            model: model.to_string(),
                            conversation_id: *conversation_id,
                            queue_depth: p.manager.inference_queue_depth(),
                        },
                    );
                }
                emit_inference_event(
                    event_tx,
                    ChatStreamEvent::InferenceStarted {
                        agent: agent.clone(),
                        model: model.to_string(),
                        conversation_id: *conversation_id,
                    },
                );
                let result = p.chat_with_tools(model, messages, tools, max_tokens).await;
                emit_inference_event(
                    event_tx,
                    ChatStreamEvent::InferenceFinished {
                        agent: agent.clone(),
                        model: model.to_string(),
                        conversation_id: *conversation_id,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        success: result.is_ok(),
                        endpoint: result
                            .as_ref()
                            .map(|(_, timing)| timing.endpoint.clone())
                            .unwrap_or_default(),
                        queue_ms: result
                            .as_ref()
                            .map_or(0, |(_, timing)| timing.queue_ns / 1_000_000),
                        load_ms: result
                            .as_ref()
                            .map_or(0, |(_, timing)| timing.load_duration_ns / 1_000_000),
                        inference_ms: result
                            .as_ref()
                            .map_or(0, |(_, timing)| timing.inference_ns() / 1_000_000),
                    },
                );
                result
            }
            Self::OpenAi(p) => p.chat_with_tools(model, messages, tools, max_tokens).await,
        }
    }

    fn context_window(&self, model: &str) -> u32 {
        match self {
            Self::Ollama { provider: p, .. } => p.context_window(model),
            Self::OpenAi(p) => p.context_window(model),
        }
    }
}

impl Engine {
    /// An engine with no turn running and no subscriber.
    pub fn new(
        api_key: Option<String>,
        ollama: OllamaManager,
        agent: AgentManager,
        db: Database,
        skip_synthesis: bool,
    ) -> Self {
        Self {
            api_key,
            ollama,
            agent,
            db,
            skip_synthesis,
            event_buses: Arc::new(Mutex::new(HashMap::new())),
            turns: Arc::new(Mutex::new(HashMap::new())),
            draining: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Engine {
    /// Resolve the LLM backend for a conversation.
    /// The provider for a given backend name.
    ///
    /// Takes the name rather than the conversation: the backend belongs to
    /// whoever is speaking now that an agent declares its own. A conversation
    /// holding one provider forced every participant onto it.
    fn resolve_backend(&self, backend: &str) -> Result<BackendInstance, (StatusCode, String)> {
        match backend {
            "ollama" => Ok(BackendInstance::Ollama {
                provider: OllamaProvider::new(self.ollama.clone()),
                event_tx: None,
                conversation_id: 0,
                agent: "unknown".to_string(),
                power_mode: llm::PowerMode::Normal,
            }),
            _ => {
                // OpenAI or any other API-key-based backend
                let api_key = self.api_key.clone().ok_or_else(|| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "OpenAI API key not configured".to_string(),
                    )
                })?;
                OpenAiProvider::new(api_key)
                    .map(BackendInstance::OpenAi)
                    .map_err(|e| {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Failed to create OpenAI provider: {e}"),
                        )
                    })
            }
        }
    }
}

/// What one turn produced, as the round runner sees it.
///
/// Not the wire type: `api::ChatResponse` is what `POST /chat` answers, and
/// `failed` never leaves the daemon.
pub struct TurnReply {
    pub reply: String,
    pub conversation_id: i64,
    pub elapsed_ms: u64,
    /// A failed agent must wake Alex immediately, in the same round.
    pub failed: bool,
}

type EventTx = Option<mpsc::UnboundedSender<ChatStreamEvent>>;

fn emit_inference_event(tx: &Option<broadcast::Sender<ChatStreamEvent>>, event: ChatStreamEvent) {
    if let Some(sender) = tx {
        let _ = sender.send(event);
    }
}

pub fn emit(tx: &EventTx, event: ChatStreamEvent) {
    if let Some(sender) = tx {
        let _ = sender.send(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    /// A question is a task, and that is what makes it order work.
    ///
    /// The point of sharing `conversation_tasks` rather than taking a table of
    /// its own: `after` can park a plan behind a question, and the existing
    /// `tasks_unblocked_by` releases it when the answer lands. Nothing in the
    /// conveyor had to learn about questions.
    #[tokio::test]
    async fn an_answered_question_releases_what_waited_on_it() {
        let db = store::Database::init(":memory:").await.expect("db");
        let conv = db
            .create_conversation("q", "ollama", "m", None, None, None, None)
            .await
            .expect("conversation");

        let question = db
            .add_conversation_task(store::NewConversationTask {
                conversation_id: conv.id,
                scope: store::TASK_SCOPE_CONVERSATION,
                title: "is /workspace/alex already a clone?",
                details: None,
                check_command: "",
                check_tool: None,
                check_args: None,
                expected_output: None,
                created_by: "lawrence",
                assigned_to: Some("command"),
                kind: store::TASK_KIND_QUESTION,
            })
            .await
            .expect("ask");
        let plan = db
            .add_conversation_task(store::NewConversationTask {
                conversation_id: conv.id,
                scope: store::TASK_SCOPE_CONVERSATION,
                title: "clone it",
                details: None,
                check_command: "",
                check_tool: None,
                check_args: None,
                expected_output: None,
                created_by: "lawrence",
                assigned_to: Some("command"),
                kind: store::TASK_KIND_TASK,
            })
            .await
            .expect("plan");
        db.block_conversation_task(plan.id, question.id)
            .await
            .expect("after");

        // Held back while the question is open: this is what stops lawrence
        // planning a clone of a repository that is already there.
        let actionable = db
            .actionable_conversation_tasks(conv.id)
            .await
            .expect("actionable");
        assert!(
            !actionable.iter().any(|t| t.id == plan.id),
            "the plan ran before its question was answered"
        );

        assert!(
            db.answer_conversation_question(question.id, "yes, on main")
                .await
                .expect("answer")
        );
        // A second answer does not overwrite the first.
        assert!(
            !db.answer_conversation_question(question.id, "no")
                .await
                .expect("second answer")
        );

        let unblocked = db.tasks_unblocked_by(question.id).await.expect("unblocked");
        assert!(
            unblocked.iter().any(|t| t.id == plan.id),
            "the answer did not release the plan"
        );
        let stored = db
            .list_conversation_tasks(conv.id)
            .await
            .expect("list")
            .into_iter()
            .find(|t| t.id == question.id)
            .expect("the question");
        assert_eq!(stored.status, store::TASK_STATUS_ANSWERED);
        assert_eq!(stored.answer.as_deref(), Some("yes, on main"));
    }

    /// Both halves of a declaration reach the wire under the names the clients
    /// match on.
    ///
    /// The TUI and the Android app each re-declare this enum rather than share
    /// it — one as a Rust twin, one as string comparisons — so a variant named
    /// here and matched there is only connected by this convention. A rename
    /// compiles on both sides and silently stops rendering.
    #[test]
    fn a_declared_task_reaches_the_wire_by_name() {
        let declared = serde_json::to_value(ChatStreamEvent::TaskDeclared {
            title: "Fix imports for wiki-extract tests".to_string(),
            check: "cd /workspace/wiki_extract && python3 -m pytest -q".to_string(),
            expected: Some("3 passed".to_string()),
            baseline_passed: false,
        })
        .expect("serialise");
        assert_eq!(declared["type"], "task_declared");
        assert_eq!(declared["title"], "Fix imports for wiki-extract tests");
        assert_eq!(declared["baseline_passed"], false);
        assert_eq!(declared["expected"], "3 passed");

        // Absent rather than null when the exit code decides: a client
        // matching on the key must not read "no expectation" as an empty one.
        let bare = serde_json::to_value(ChatStreamEvent::TaskDeclared {
            title: "t".to_string(),
            check: "test -f /w/x".to_string(),
            expected: None,
            baseline_passed: false,
        })
        .expect("serialise");
        assert!(bare.get("expected").is_none(), "{bare}");

        let proven = serde_json::to_value(ChatStreamEvent::TaskProven {
            title: "Fix imports for wiki-extract tests".to_string(),
            check: "pytest -q".to_string(),
        })
        .expect("serialise");
        assert_eq!(proven["type"], "task_proven");
        assert_eq!(proven["check"], "pytest -q");
    }

    /// The gate stops what writes, not what looks.
    ///
    /// `changes_state` counts a listing as an action, which is right for "can
    /// this agent act at all" and wrong here: `cd` and `ls` are how an agent
    /// finds its bearings, and gating them makes it declare before it can
    /// look. 12_git_clone_push declared seven times on 2026-10-02 without ever
    /// cloning, after its first `cd` was refused.
    #[test]
    fn the_declaration_gate_lets_an_agent_look_first() {
        use store::AgentTool;
        for looking in [AgentTool::Cd, AgentTool::Ls, AgentTool::ReadFile] {
            assert!(!looking.writes(), "{looking:?} only looks");
        }
        for writing in [
            AgentTool::WriteFile,
            AgentTool::EditFile,
            AgentTool::RunCommand,
            // A directory is small, but an agent that made one has started.
            AgentTool::Mkdir,
            AgentTool::Git,
        ] {
            assert!(writing.writes(), "{writing:?} leaves something behind");
        }
    }

    /// The flag the refusal names has to reach the container.
    ///
    /// The guard lives in command-agent, the flag comes from the model, and
    /// three layers sit in between. On 2026-09-21 none of them carried it:
    /// the schema advertised `allow_delete`, the refusal said to set it, the
    /// model set it, and the daemon dropped it — so the same edit was refused
    /// three times in a row with the same advice. This asserts the request
    /// that leaves the daemon still has it.
    #[test]
    fn an_edit_request_carries_allow_delete() {
        let req = container::api::EditFileRequest {
            path: "/workspace/x.kt".to_string(),
            start_line: 1,
            end_line: 28,
            new_content: "shorter".to_string(),
            if_sha: "9b6659ca".to_string(),
            allow_delete: true,
        };
        let wire = serde_json::to_value(&req).expect("serialise");
        assert_eq!(wire["allow_delete"], serde_json::json!(true));
    }

    /// Absent in the tool call means false, which is the guard standing.
    #[test]
    fn an_absent_flag_reads_as_false() {
        let args = serde_json::json!({"path": "/workspace/x.kt"});
        let allow = args
            .get("allow_delete")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        assert!(!allow);
    }

    /// The inversion itself: an agent that says nothing about completion is
    /// finished when it has answered.
    #[test]
    fn replied_is_the_default_and_demands_nothing() {
        assert!(!Replied.needs_action());
        assert!(!Replied.needs_write());
        assert_eq!(store::CompletionRule::parse(""), Replied);
    }

    /// Writing is acting, so the write rule implies the action one.
    #[test]
    fn the_write_rule_implies_the_action_rule() {
        assert!(MustWriteTarget.needs_action());
        assert!(Acted.needs_action());
        assert!(!Acted.needs_write());
    }

    /// Only the tools that change something count as acting.
    #[test]
    fn read_only_tools_are_not_actions() {
        use store::AgentTool;
        for t in [
            AgentTool::ReadFile,
            AgentTool::FindBlock,
            AgentTool::VaultSearch,
            AgentTool::VaultRead,
            AgentTool::VaultList,
            AgentTool::ServiceStatus,
            AgentTool::InfraReport,
            AgentTool::GpuStatus,
            AgentTool::SkillLookup,
            AgentTool::SkillLoad,
            AgentTool::FinishTask,
        ] {
            assert!(!t.changes_state(), "{} only reads", t.as_str());
        }
        for t in [
            AgentTool::RunCommand,
            AgentTool::WriteFile,
            AgentTool::EditFile,
            AgentTool::Continuity,
        ] {
            assert!(t.changes_state(), "{} can change something", t.as_str());
        }
    }

    /// veilleur's own tool set, end to end.
    #[test]
    fn the_veilleur_tool_set_cannot_act() {
        let tools = store::AgentTool::parse_list("gpu_status,infra_report,service_status");
        assert_eq!(tools.len(), 3);
        assert!(!tools.iter().any(|t| t.changes_state()));
    }

    #[test]
    fn a_second_quote_cannot_land_on_the_first_ones_output() {
        let mut first = q(1, "web_fetch", "RFC 1918 ...");
        first.output = Some("/scratch/rfc.txt".to_string());
        let quotes = vec![first, q(2, "question", "ma propre paraphrase")];
        assert!(output_is_taken(&quotes, "/scratch/rfc.txt"));
        assert!(!output_is_taken(&quotes, "/scratch/autre.txt"));
    }

    /// Rewriting the path a quote already owns, from that same quote, is not
    /// what the guard is for -- it only looks at the ones before.
    #[test]
    fn a_quote_does_not_block_its_own_output() {
        let mut only = q(1, "web_fetch", "RFC 1918 ...");
        only.output = Some("/scratch/rfc.txt".to_string());
        assert!(!output_is_taken(&[only], "/scratch/rfc.txt"));
    }

    /// The tool set is the allowlist: an agent may run exactly the binaries
    /// its row names, and there is no second list to keep in step.
    #[test]
    fn each_binary_tool_names_its_program() {
        use store::AgentTool;
        assert_eq!(AgentTool::Cargo.binary(), Some("cargo"));
        assert_eq!(AgentTool::Go.binary(), Some("go"));
        assert_eq!(AgentTool::Gradle.binary(), Some("gradle"));
        assert_eq!(AgentTool::Git.binary(), Some("git"));
        // And a tool that runs no program says so rather than guessing one.
        assert_eq!(AgentTool::ReadFile.binary(), None);
        assert_eq!(AgentTool::RunCommand.binary(), None);
    }

    /// The binary comes from the tool name, never from the arguments — which
    /// is the whole guarantee. Whatever a model writes in `args`, `argv[0]`
    /// is fixed.
    #[test]
    fn the_program_cannot_be_chosen_by_the_arguments() {
        use store::AgentTool;
        for tool in AgentTool::ALL {
            if let Some(bin) = tool.binary() {
                assert_eq!(
                    bin,
                    tool.as_str(),
                    "the tool must be named after the program it runs"
                );
            }
        }
    }

    #[test]
    fn an_agent_holding_only_conversation_task_still_cannot_act() {
        // The narration guard asks an agent that answered in prose to act.
        // `alex` and `lawrence` decide who answers and say so; writing the
        // conversation's own task list does not make prose the wrong
        // deliverable, and on 2026-10-06 flipping this killed `01_write_file`
        // — alex called its one tool until the loop detector stopped the turn.
        assert!(!store::AgentTool::ConversationTask.changes_state());
        assert!(!store::AgentTool::ConversationTask.writes());
        // It still runs in the daemon, like the other conversation-scoped tools.
        assert!(!store::AgentTool::ConversationTask.runs_in_container());
        // And the tools that really do leave something behind are untouched.
        assert!(store::AgentTool::WriteFile.changes_state());
        assert!(store::AgentTool::Continuity.changes_state());
    }
}
