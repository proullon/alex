//! Alex, looking at itself.
//!
//! Measured need: across 146 Claude Code transcripts (2026-08-22 to
//! 2026-10-10) there are roughly a thousand `curl` calls to `127.0.0.1:8080`
//! -- `agent/status` 192, `conversations` 147, `status` 146, `metrics` 129,
//! `agents` 68, `trace` 54. That is the daemon being asked what it is doing,
//! and no agent could ask: `veilleur` and `ordonnanceur` can see the host and
//! the GPU, but nothing could see Alex.
//!
//! **No HTTP, and no token.** The obvious implementation is a request to
//! `127.0.0.1:8080`, which would be this process calling itself: a second
//! connection, a bearer token the tool would have to hold, and a deadlock the
//! first time a handler waited on the turn that made the call. The state is
//! right here, so the tool reads it directly -- the database for agents and
//! conversations, the process-wide trace store for turns.
//!
//! A consequence worth stating: this tool cannot be wrong about the running
//! configuration the way a document can. `alex status` is the source of truth
//! precisely because rows and atomics drift from anything written in a repo,
//! and this reads the same rows.
//!
//! Read-only, daemon-side, no container. There is deliberately no action that
//! changes a setting or starts a turn: an agent that could reconfigure the
//! daemon it runs in has a failure mode nobody wants to debug.

use llm::{Tool, ToolCall, ToolFunction};
use store::Database;

/// Conversations listed before the tool stops. The daemon had 40 on
/// 2026-10-10 and that number only grows; a model does not need all of them to
/// find the one it is looking for.
pub const MAX_CONVERSATIONS: usize = 25;

/// Turns rendered by `trace`. A trace holds every iteration of a turn, and a
/// long one is the case where it matters -- so the *last* this many, not the
/// first: a failure is at the end.
pub const MAX_TURNS: usize = 12;

pub const MAX_OUTPUT_CHARS: usize = 8000;

pub fn alexd_api_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "alexd_api".to_string(),
            description: "Read Alex's own running state -- this is Alex looking at itself, not at the host. `status` gives the daemon version, the live settings and every agent with its model and tools; it is the answer to \"what is actually configured\", which drifts from anything written down. `agents` is the same list with each agent's summary and whether it is enabled. `conversations` lists the recent conversations with their ids. `trace` is the one that explains a failure: it replays a conversation's last turns, with each model call, each tool call, its arguments, its exit code and how long it took -- and it counts repeated tool calls, which is what distinguishes an agent doing more work from one going in circles.\n\nRead-only: nothing here can change a setting, start a turn or restart anything. When asked why a turn failed, read the trace before offering an explanation; the trace is evidence and a recollection is not.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "agents", "conversations", "trace"],
                        "description": "What to read. trace takes an optional conversation id; the rest take nothing."
                    },
                    "conversation": {
                        "type": "integer",
                        "description": "Conversation id, for action=trace. Omit for the conversation this call is being made in."
                    }
                },
                "required": ["action"]
            }),
        },
    }
}

pub async fn execute_alexd_api(
    db: &Database,
    conversation_id: i64,
    tc: &ToolCall,
) -> (String, i32) {
    let action = tc
        .function
        .arguments
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim();

    let output = match action {
        "status" => status(db).await,
        "agents" => agents(db).await,
        "conversations" => conversations(db).await,
        "trace" => {
            let wanted = tc
                .function
                .arguments
                .get("conversation")
                .and_then(|v| v.as_i64())
                .unwrap_or(conversation_id);
            trace(wanted)
        }
        other => {
            return (
                format!(
                    "Error: unknown action {other:?}. Use status, agents, conversations or trace."
                ),
                -1,
            );
        }
    };
    (crate::truncate_for_model(&output, MAX_OUTPUT_CHARS), 0)
}

async fn status(db: &Database) -> String {
    let agents = db.list_agents().await.unwrap_or_default();
    let enabled = agents.iter().filter(|a| a.enabled).count();
    format!(
        "alexd {}\n\
         default model: {}\n\
         max LLM steps per turn: {}\n\
         coding agent context: {} tokens\n\
         max tool calls per turn: {}\n\
         agents: {} configured, {} enabled, {} disabled\n",
        env!("CARGO_PKG_VERSION"),
        crate::DEFAULT_MODEL,
        crate::max_llm_steps(),
        llm::coding_agent_max_ctx(),
        crate::MAX_TOOL_CALLS,
        agents.len(),
        enabled,
        agents.len() - enabled,
    )
}

async fn agents(db: &Database) -> String {
    let agents = match db.list_agents().await {
        Ok(agents) => agents,
        Err(e) => return format!("Error reading the agent table: {e}"),
    };
    if agents.is_empty() {
        return "No agents are configured.".to_string();
    }
    // Disabled agents are listed and marked rather than hidden: "why did
    // nobody answer" is answered by the row being off, and a tool that hid it
    // would make that unanswerable. 17 of 32 were off on 2026-10-10.
    let mut out = String::new();
    for agent in &agents {
        out.push_str(&format!(
            "{} {} [{}]\n  model: {}\n  tools: {}\n",
            if agent.enabled { "on " } else { "off" },
            agent.name,
            agent.id,
            if agent.model.is_empty() {
                "(default)".to_string()
            } else {
                agent.model.join(", ")
            },
            if agent.tools.is_empty() {
                "(none)".to_string()
            } else {
                store::AgentTool::join(&agent.tools)
            },
        ));
        if !agent.summary.is_empty() {
            out.push_str(&format!("  {}\n", agent.summary));
        }
    }
    out
}

async fn conversations(db: &Database) -> String {
    let conversations = match db.list_conversations().await {
        Ok(conversations) => conversations,
        Err(e) => return format!("Error reading the conversation table: {e}"),
    };
    if conversations.is_empty() {
        return "No conversations.".to_string();
    }
    let total = conversations.len();
    let mut out = format!("{total} conversations, most recent first:\n");
    for conversation in conversations.iter().take(MAX_CONVERSATIONS) {
        out.push_str(&format!("  {}\t{}\n", conversation.id, conversation.title));
    }
    if total > MAX_CONVERSATIONS {
        out.push_str(&format!(
            "  ... {} older, not shown.\n",
            total - MAX_CONVERSATIONS
        ));
    }
    out
}

fn trace(conversation_id: i64) -> String {
    let Some(trace) = crate::trace::get(conversation_id) else {
        // A missing trace is not a failure: the store is in-memory and bounded,
        // so a conversation that has not run since the daemon started has none.
        // Saying which stops a model concluding the conversation does not exist.
        return format!(
            "No trace for conversation {conversation_id}. The trace store is in memory and \
             holds only conversations that have run since the daemon last started -- this is \
             not evidence that the conversation is missing or that nothing happened."
        );
    };
    let summary = trace.summary();
    let mut out = format!(
        "conversation {conversation_id}: {} turns, {} tool calls ({} repeated), \
         {} ms in the model, {} ms in tools, peak prompt {} tokens of {}\n",
        summary["turns"],
        summary["tool_calls"],
        summary["repeated_tool_calls"],
        summary["llm_ms"],
        summary["tool_ms"],
        summary["max_prompt_tokens"],
        summary["ctx_window"],
    );
    // The last turns, not the first: a turn fails at the end, and a trace long
    // enough to need cutting is exactly the one being read for a failure.
    let skipped = trace.turns.len().saturating_sub(MAX_TURNS);
    if skipped > 0 {
        out.push_str(&format!("... {skipped} earlier turns not shown\n"));
    }
    for turn in trace.turns.iter().skip(skipped) {
        out.push_str(&format!(
            "\niteration {} ({}, {} ms, prompt {} tokens)\n",
            turn.iteration, turn.model, turn.duration_ms, turn.prompt_tokens
        ));
        for call in &turn.tool_calls {
            out.push_str(&format!(
                "  {} {} -> exit {} in {} ms\n",
                call.name,
                compact(&call.arguments),
                call.exit_code,
                call.duration_ms.round(),
            ));
        }
        if let Some(text) = &turn.text {
            // A turn with text and no tool call is the narration failure, and
            // seeing the text is how it gets recognised. Capped hard: this is
            // one line of a trace, not the reply.
            out.push_str(&format!("  said: {}\n", first_line(text, 200)));
        }
    }
    out
}

/// Tool arguments on one line.
///
/// Full, not truncated, for the same reason `TracedToolCall::arguments` keeps
/// them: a cut path or query is precisely the thing that cannot be diagnosed
/// afterwards. The output cap above bounds the whole rendering.
fn compact(arguments: &serde_json::Value) -> String {
    match arguments.as_object() {
        Some(object) if !object.is_empty() => object
            .iter()
            .map(|(key, value)| match value.as_str() {
                Some(text) => format!("{key}={text}"),
                None => format!("{key}={value}"),
            })
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

fn first_line(text: &str, max: usize) -> String {
    let line = text.lines().next().unwrap_or_default();
    if line.chars().count() <= max {
        return line.to_string();
    }
    let cut: String = line.chars().take(max).collect();
    format!("{cut}…")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{TracedToolCall, TracedTurn};

    fn call(name: &str, arguments: serde_json::Value, exit_code: i32) -> TracedToolCall {
        TracedToolCall {
            name: name.to_string(),
            arguments,
            output: "x".to_string(),
            output_truncated: false,
            output_chars: 1,
            exit_code,
            duration_ms: 12.0,
        }
    }

    fn turn(iteration: u32, tool_calls: Vec<TracedToolCall>, text: Option<&str>) -> TracedTurn {
        TracedTurn {
            iteration,
            model: "qwen3.5:9b".to_string(),
            ctx_window: 16384,
            prompt_tokens: 2048,
            eval_tokens: 64,
            duration_ms: 900.0,
            text: text.map(str::to_string),
            tool_calls,
        }
    }

    /// The trace is read to explain a failure, and a failure is at the END of a
    /// turn. Showing the first N would reliably cut off the part being looked
    /// for, which is the whole reason this tool exists.
    #[test]
    fn a_long_trace_keeps_its_last_turns_and_says_what_it_dropped() {
        let id = 991_001;
        for i in 0..(MAX_TURNS as u32 + 5) {
            crate::trace::push_turn(
                id,
                turn(
                    i,
                    vec![call("ls", serde_json::json!({"path": "/w"}), 0)],
                    None,
                ),
            );
        }
        let out = trace(id);
        assert!(out.contains("5 earlier turns not shown"), "{out}");
        assert!(
            out.contains(&format!("iteration {}", MAX_TURNS + 4)),
            "the last turn must be there: {out}"
        );
        assert!(!out.contains("iteration 0\n"), "{out}");
    }

    /// An absent trace must not read as an absent conversation: the store is
    /// in-memory, so a restart empties it, and a model told "not found" would
    /// go on to report that the conversation does not exist.
    #[test]
    fn a_missing_trace_says_why_rather_than_denying_the_conversation() {
        let out = trace(777_777);
        assert!(out.contains("in memory"), "{out}");
        assert!(out.contains("not evidence"), "{out}");
    }

    /// Repeated calls are the measure that distinguishes work from a loop, so
    /// the rendering has to carry it where a reader will see it -- the summary
    /// line, not somewhere further down.
    #[test]
    fn the_summary_line_carries_the_repeat_count() {
        let id = 991_002;
        let repeated = serde_json::json!({"path": "/workspace"});
        crate::trace::push_turn(
            id,
            turn(
                1,
                vec![
                    call("ls", repeated.clone(), 0),
                    call("ls", repeated.clone(), 0),
                    call("ls", repeated, 0),
                ],
                None,
            ),
        );
        let out = trace(id);
        let first = out.lines().next().unwrap_or_default();
        assert!(first.contains("3 tool calls (2 repeated)"), "{first}");
    }

    /// A turn with prose and no tool call is the narration failure. Recognising
    /// it from a trace means seeing the text, so it is rendered -- bounded to
    /// one line, because this is a trace and not the reply.
    #[test]
    fn a_turn_that_only_talked_shows_what_it_said_on_one_line() {
        let id = 991_003;
        crate::trace::push_turn(
            id,
            turn(
                1,
                vec![],
                Some(&format!("I will now run cargo test\n{}", "x".repeat(500))),
            ),
        );
        let out = trace(id);
        assert!(out.contains("said: I will now run cargo test"), "{out}");
        assert!(
            !out.contains("xxxxx"),
            "the second line must not be there: {out}"
        );
    }

    /// Arguments are never cut: a truncated path or query is exactly what
    /// cannot be diagnosed later, and that is why the trace store keeps them
    /// whole too.
    #[test]
    fn arguments_are_rendered_whole_and_flat() {
        let rendered = compact(&serde_json::json!({
            "path": "/workspace/alex/alexd/src/lib.rs",
            "line_begin": 1
        }));
        assert_eq!(
            rendered,
            "line_begin=1 path=/workspace/alex/alexd/src/lib.rs"
        );
        assert_eq!(compact(&serde_json::json!({})), "");
    }
}
