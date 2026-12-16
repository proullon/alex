//! Full per-conversation record of what the agent actually did.
//!
//! Written because every conclusion about agent behaviour in this project has
//! so far been drawn by grepping logs whose `result_preview` is truncated at
//! 200 characters — and several of those conclusions were wrong. A 976 KB tool
//! result looked like a 60-character preview; a repeated call looked like
//! progress; "the model invented an id" turned out three times to be the model
//! reading a real one. The logs cannot answer "what did it actually get back",
//! so they cannot answer why it did what it did.
//!
//! This records, per conversation: every inference with its context window and
//! duration, and every tool call with its full arguments, its full output and
//! its duration. Nothing truncated except by an explicit cap.
//!
//! **In memory, not on disk.** alexd runs as `User=alex` with
//! `ProtectSystem=strict`, so a trace file under `/var/lib/alex` would be
//! unreadable by moulinette, which runs as the user. Going through
//! `GET /conversations/:id/trace` reuses the bearer-token boundary that already
//! exists instead of inventing a second one.

use serde::Serialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Conversations kept. Older ones are evicted oldest-first.
///
/// A benchmark run creates dozens of conversations and a trace can reach
/// megabytes, so this is bounded on purpose: the traces are for reading
/// immediately after a run, not an archive.
const MAX_CONVERSATIONS: usize = 64;

/// Cap on one tool output. Generous, because the point is to see what the model
/// saw — a 976 KB result is exactly the kind of thing that must not be hidden —
/// but not unbounded.
const MAX_OUTPUT_CHARS: usize = 200_000;

#[derive(Debug, Clone, Serialize)]
pub struct TracedToolCall {
    pub name: String,
    /// Full arguments as the model emitted them. Never truncated: an argument
    /// is small, and a truncated path or query is precisely what cannot be
    /// diagnosed afterwards.
    pub arguments: serde_json::Value,
    /// Full execution output, capped at MAX_OUTPUT_CHARS.
    pub output: String,
    /// True when the output hit the cap, so a reader never mistakes a truncated
    /// result for a complete one.
    pub output_truncated: bool,
    pub output_chars: usize,
    pub exit_code: i32,
    pub duration_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TracedTurn {
    pub iteration: u32,
    pub model: String,
    /// The num_ctx actually sent to Ollama for this call, which is the variable
    /// under test when comparing context sizes.
    pub ctx_window: u32,
    /// Tokens Ollama reports having evaluated for the prompt. Compared against
    /// `ctx_window` this says how full the window really was.
    pub prompt_tokens: u32,
    pub eval_tokens: u32,
    pub duration_ms: f64,
    /// The assistant's text when it produced no tool call, capped.
    pub text: Option<String>,
    pub tool_calls: Vec<TracedToolCall>,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct ConversationTrace {
    pub conversation_id: i64,
    pub turns: Vec<TracedTurn>,
}

impl ConversationTrace {
    /// Totals, so a reader does not have to sum the turns to compare two runs.
    pub fn summary(&self) -> serde_json::Value {
        let llm_ms: f64 = self.turns.iter().map(|t| t.duration_ms).sum();
        let tool_ms: f64 = self
            .turns
            .iter()
            .flat_map(|t| t.tool_calls.iter())
            .map(|c| c.duration_ms)
            .sum();
        let calls: usize = self.turns.iter().map(|t| t.tool_calls.len()).sum();
        // Repeated (name, arguments) within this conversation: the measure that
        // distinguishes an agent doing more work from one going in circles.
        let mut seen = std::collections::HashSet::new();
        let mut repeats = 0usize;
        for c in self.turns.iter().flat_map(|t| t.tool_calls.iter()) {
            if !seen.insert((c.name.clone(), c.arguments.to_string())) {
                repeats += 1;
            }
        }
        serde_json::json!({
            "turns": self.turns.len(),
            "tool_calls": calls,
            "repeated_tool_calls": repeats,
            "llm_ms": llm_ms.round(),
            "tool_ms": tool_ms.round(),
            "max_prompt_tokens": self.turns.iter().map(|t| t.prompt_tokens).max().unwrap_or(0),
            "ctx_window": self.turns.first().map(|t| t.ctx_window).unwrap_or(0),
        })
    }
}

/// Process-wide store, bounded.
#[derive(Clone, Default)]
pub struct TraceStore {
    inner: Arc<Mutex<HashMap<i64, ConversationTrace>>>,
    order: Arc<Mutex<Vec<i64>>>,
}

impl TraceStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Start (or restart) a turn record. Returns the turn index.
    pub fn push_turn(&self, conversation_id: i64, turn: TracedTurn) {
        let Ok(mut map) = self.inner.lock() else {
            return;
        };
        let Ok(mut order) = self.order.lock() else {
            return;
        };
        if !map.contains_key(&conversation_id) {
            order.push(conversation_id);
            while order.len() > MAX_CONVERSATIONS {
                let oldest = order.remove(0);
                map.remove(&oldest);
            }
        }
        map.entry(conversation_id)
            .or_insert_with(|| ConversationTrace {
                conversation_id,
                turns: Vec::new(),
            })
            .turns
            .push(turn);
    }

    /// Attach a tool call to the most recent turn of this conversation.
    pub fn push_tool_call(&self, conversation_id: i64, call: TracedToolCall) {
        let Ok(mut map) = self.inner.lock() else {
            return;
        };
        if let Some(t) = map.get_mut(&conversation_id)
            && let Some(last) = t.turns.last_mut()
        {
            last.tool_calls.push(call);
        }
    }

    pub fn get(&self, conversation_id: i64) -> Option<ConversationTrace> {
        self.inner.lock().ok()?.get(&conversation_id).cloned()
    }
}

/// Cap an output and say whether it was capped.
pub fn cap_output(s: &str) -> (String, bool, usize) {
    let n = s.chars().count();
    if n <= MAX_OUTPUT_CHARS {
        (s.to_string(), false, n)
    } else {
        (s.chars().take(MAX_OUTPUT_CHARS).collect(), true, n)
    }
}

/// Process-wide store.
///
/// Global rather than threaded through AppState, for the same reason the
/// metrics counters are: the agent loops take a dozen parameters already, and a
/// diagnostic that requires changing every signature to switch on is a
/// diagnostic nobody switches on.
pub static TRACES: std::sync::LazyLock<TraceStore> = std::sync::LazyLock::new(TraceStore::new);

pub fn push_turn(conversation_id: i64, turn: TracedTurn) {
    TRACES.push_turn(conversation_id, turn);
}

pub fn push_tool_call(conversation_id: i64, call: TracedToolCall) {
    TRACES.push_tool_call(conversation_id, call);
}

pub fn get(conversation_id: i64) -> Option<ConversationTrace> {
    TRACES.get(conversation_id)
}
