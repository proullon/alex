pub mod api;
pub mod docker;
pub mod metrics;
pub mod openai;
pub mod pool;

pub use pool::{OllamaEndpointConfig, OllamaEndpointStatus, OllamaPool};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use tracing::{error, info, warn};

// Agent tool call token cap.
//
// Kept low because it is added to `needed` below, so every token reserved here
// is a token of window the call must carry — and a wider window is KV cache,
// which on a 24B already short of VRAM is the scarce thing. It is a cap, not a
// target: a reply that ends at 40 tokens costs the same whatever this says, so
// the only calls that pay for a wider cap are the ones that would otherwise be
// cut.
//
// Not sized from the tool set. Giving `write_file` a wider cap than
// `run_command` would be right today and unexplainable in a fortnight: the
// constant would be correct for a reason nobody remembers, and the next tool
// added would silently get the wrong one.
//
// Raised from 1024 to 4096 on 2026-09-21, which reverses the bargain the
// paragraph above struck. The old one was "keep the first attempt cheap and
// pay 4096 only on the retry, when truncation is detected" — and it is a real
// saving, because this number is added to the window arithmetic: a prompt of
// ~2400 tokens plus ~2100 of tool definitions plus 1024 lands on the 8192
// tier, and plus 4096 lands on 16384. Every call now reserves twice the
// window.
//
// It is raised anyway because the detection was not catching everything: a
// retry costs a whole extra inference when it fires, and a truncated tool call
// that is not detected costs the turn. Paying a window tier on every call is
// the cheaper of the two, and it is the one that fails visibly.
pub const AGENT_TOOL_NUM_PREDICT_CAP: u32 = 1024;

/// The smallest reply budget this system already trusts.
///
/// Where the pool's own `num_predict` reduction stops when it runs out of
/// endpoints, so a caller shrinking a request to fit a rung has the same
/// floor rather than a second opinion. Below it is `IRREDUCIBLE_NUM_PREDICT`,
/// which exists to be protected and not to be aimed at.
pub const REDUCED_NUM_PREDICT: u32 = 512;

// The floor for the second attempt, after the first came back cut.
//
// Measured 2026-09-19: a `write_file` carrying 67 lines of Rust encodes to
// ~934 tokens of JSON, which fits 1024 only if the model emits nothing before
// the call — and it habitually emits a sentence first.
//
// 4096 since 2026-10-02, when the whole distribution was looked at rather than
// one example. Over a 55-exercise run, by tool:
//
// | tool | median | p90 | p99 | max |
// |---|---|---|---|---|
// | `write_file` | 208 | 1441 | 2824 | **2879** |
// | `edit_file` | 178 | 672 | 1237 | 1237 |
// | `run_command` | 55 | 159 | 568 | 568 |
//
// `write_file` is the only long tail, and it is long: nine writes in ten fit
// easily and the tenth does not. At 2048 the retry could not cover its own
// worst case, which is why 2 of 36 retries still came back cut — a second
// attempt that cannot fit the work is a second truncation.
const AGENT_TOOL_NUM_PREDICT_RETRY: u32 = 4096;

/// The cap for a second attempt after the first came back cut.
///
/// A floor, not a ceiling. This was `AGENT_TOOL_NUM_PREDICT_RETRY.min(cap * 2)`
/// until 2026-10-02, which is backwards: with a first attempt at 1024 it
/// retried at 2048, under the 2879 tokens the largest observed `write_file`
/// needed. The retry was shaped to stay *near* what it retried, when the whole
/// point is to clear it.
///
/// Doubling is kept as the lower bound, so a first attempt already above the
/// floor still gets a strictly wider second one. A retry that cannot differ
/// from what it retries is not a retry.
fn retry_num_predict(cap: u32) -> u32 {
    AGENT_TOOL_NUM_PREDICT_RETRY.max(cap.saturating_mul(2))
}

/// An Ollama model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    pub size: u64,
}

/// A chat message for the Ollama API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// OpenAI tool result correlation ID. Ollama ignores this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    /// Create a simple text message (no tool calls, no tool_call_id).
    pub fn new(role: &str, content: &str) -> Self {
        Self {
            role: role.to_string(),
            content: content.to_string(),
            tool_calls: None,
            tool_call_id: None,
        }
    }
}

/// A tool call from the assistant.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// OpenAI assigns IDs to tool calls; Ollama does not.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: serde_json::Value,
}

/// Tool definition for function calling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: ToolFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunction {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

/// Unified LLM response — either plain text or tool calls.
#[derive(Debug)]
pub enum LlmResponse {
    Text(String),
    ToolCalls(Vec<ToolCall>),
}

/// Timing data extracted from the Ollama API response.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LlmTiming {
    pub total_duration_ns: u64,
    pub load_duration_ns: u64,
    pub prompt_eval_count: u32,
    pub prompt_eval_duration_ns: u64,
    pub eval_count: u32,
    pub eval_duration_ns: u64,
    /// The `num_ctx` actually sent with this call.
    ///
    /// Ollama does not echo it back, so it is filled in by the provider that
    /// chose it rather than parsed from the response. Zero means the backend
    /// does not expose a window (OpenAI), not that the window was zero.
    #[serde(default)]
    pub num_ctx: u32,
    /// The model stopped because it reached `num_predict`, not because it had
    /// finished.
    ///
    /// The reply is cut mid-sentence, and a cut tool call is not a tool call:
    /// it fails to parse and the turn is rejected with nothing executed.
    #[serde(default)]
    pub truncated: bool,
    /// How long this call waited for a GPU slot, before any request was sent.
    ///
    /// Not part of Ollama's own timings, which start when the request arrives:
    /// the wait happens in this pool. Measured because the three costs answer
    /// different questions — a queue says the fleet is too small, a load says
    /// the window keeps changing, and an inference says the model is slow —
    /// and one wall-clock figure could not tell them apart.
    #[serde(default)]
    pub queue_ns: u64,
    /// The worker that answered.
    ///
    /// Filled in by the provider that chose it, like `num_ctx`: the response
    /// body says nothing about where it came from. Empty means a backend with
    /// no pool behind it (OpenAI), not an unknown worker.
    #[serde(default)]
    pub endpoint: String,
}

impl LlmTiming {
    pub fn total_ms(&self) -> f64 {
        self.total_duration_ns as f64 / 1_000_000.0
    }

    pub fn eval_ms(&self) -> f64 {
        self.eval_duration_ns as f64 / 1_000_000.0
    }

    /// Fold an earlier attempt of the same call into this one.
    ///
    /// `chat_with_tools` runs a second inference when the first is cut at the
    /// `num_predict` ceiling, and reported only the second: a TUI line read
    /// `finished in 9325ms [queue 0 · load 98 · infer 2176]`, seven seconds
    /// short, because the attempt before it was invisible. The wall clock
    /// covers every attempt, so the split has to as well.
    ///
    /// `num_ctx`, `endpoint` and `truncated` stay the later attempt's: they
    /// describe the call that produced the answer, not the one that was
    /// thrown away.
    pub fn accumulate(&mut self, earlier: &LlmTiming) {
        self.queue_ns += earlier.queue_ns;
        self.total_duration_ns += earlier.total_duration_ns;
        self.load_duration_ns += earlier.load_duration_ns;
        self.prompt_eval_count += earlier.prompt_eval_count;
        self.prompt_eval_duration_ns += earlier.prompt_eval_duration_ns;
        self.eval_count += earlier.eval_count;
        self.eval_duration_ns += earlier.eval_duration_ns;
    }

    /// Prompt evaluation plus generation: the model working, with the load it
    /// needed first taken out.
    pub fn inference_ns(&self) -> u64 {
        self.total_duration_ns.saturating_sub(self.load_duration_ns)
    }

    pub fn tokens_per_second(&self) -> f64 {
        if self.eval_duration_ns == 0 {
            return 0.0;
        }
        self.eval_count as f64 / (self.eval_duration_ns as f64 / 1_000_000_000.0)
    }
}

/// Default context window when model is not in the catalog.
pub const DEFAULT_CONTEXT_WINDOW: u32 = 4096;

/// Return the context window size (in tokens) for a known Ollama model.
/// Unknown models get `DEFAULT_CONTEXT_WINDOW`.
pub fn context_window(model: &str) -> u32 {
    let base = model.strip_suffix(":latest").unwrap_or(model);
    match base {
        "qwen3:0.6b" | "qwen3:1.7b" | "qwen3:4b" => 32_768,
        "qwen3:8b" | "qwen3:14b" | "qwen3:30b" | "qwen3:32b" | "qwen3:235b" | "qwen3.5:3b"
        | "qwen3.5:4b" | "qwen3.5:9b" | "qwen3.5:14b" | "qwen3.5:32b" | "qwen3.5:72b" => 128_000,
        "llama3.1" | "llama3.1:8b" | "llama3.1:70b" | "llama3.1:405b" => 128_000,
        "llama3" | "llama3:8b" | "llama3:70b" => 8_192,
        "mistral" | "mistral:7b" => 32_768,
        "mixtral" | "mixtral:8x7b" | "mixtral:8x22b" => 32_768,
        "gemma3" | "gemma3:1b" | "gemma3:4b" | "gemma3:12b" | "gemma3:27b" => 128_000,
        "gemma2" | "gemma2:9b" | "gemma2:27b" => 8_192,
        "phi3" | "phi3:mini" | "phi3:medium" => 128_000,
        "deepseek-r1" | "deepseek-r1:7b" | "deepseek-r1:14b" => 65_536,
        "devstral" | "devstral:24b" => 128_000,
        _ => DEFAULT_CONTEXT_WINDOW,
    }
}

/// Cap on the num_ctx sent to Ollama for the coding agent.
///
/// 16384 was chosen when the coding agent was devstral:24b, 14.3 GB of a 16 GB
/// card, where a larger KV cache meant OOM. The agent is qwen3.5:9b now, 6.6 GB,
/// and the model itself advertises 262144.
///
/// Measured on the RX 7600 XT, 2026-09-13, resident size reported by Ollama:
///
///   num_ctx    VRAM     headroom
///    16384     9.1 GB    6.9 GB
///    32768     9.9 GB    6.1 GB
///    65536    11.3 GB    4.7 GB
///   131072    14.4 GB    1.6 GB, and 2.5 GB spills to CPU
///
/// So the KV cache costs about 0.8 GB per 16k. 131072 is refused by arithmetic,
/// not by policy: `size` exceeds `size_vram` and the overflow runs on CPU,
/// which is precisely what made devstral slow.
///
/// **32768, not 65536, since 2026-09-29.** The cap is what `minimal_num_ctx`
/// falls back to when no rung fits, so it is a real window that gets loaded —
/// and a fifth window outside the ladder, on no worker's account. Measured that
/// afternoon: tower held `{qwen3.5:9b, 65536}` at 11.8 GB against its 8 GB of
/// dedicated VRAM, every call on it ran past two minutes, and eighteen requests
/// queued behind the one worker that had it. The prompt-fill measurements say
/// the room is not wanted either: 1672 real calls never passed 71% of their
/// window and sat at 18% to 30% on the day.
pub const DEFAULT_CODING_AGENT_MAX_CTX: u32 = 32_768;

/// Smallest cap that still means anything. `minimal_num_ctx` picks from a tier
/// table whose first rung is 4096; a cap below that collapses the table and
/// every call runs at a window too small to hold the tool definitions alone.
pub const MIN_CODING_AGENT_MAX_CTX: u32 = 4_096;

/// Live value behind [`coding_agent_max_ctx`].
///
/// An atomic rather than a const because the window is the variable under
/// study: comparing 16k, 32k and 64k means changing it between runs, and a
/// constant would make each measurement a rebuild and a redeploy — which is
/// how the last set of context conclusions came to be drawn from a single
/// configuration.
static CODING_AGENT_MAX_CTX: AtomicU32 = AtomicU32::new(DEFAULT_CODING_AGENT_MAX_CTX);

/// Current cap on the num_ctx sent to Ollama for the coding agent.
pub fn coding_agent_max_ctx() -> u32 {
    CODING_AGENT_MAX_CTX.load(Ordering::Relaxed)
}

/// Set the cap. Values below [`MIN_CODING_AGENT_MAX_CTX`] are ignored; the
/// previous value stays in force and is returned.
pub fn set_coding_agent_max_ctx(value: u32) -> u32 {
    // Clamped to the largest rung, because the cap is what `minimal_num_ctx`
    // falls back to when none holds the prompt — so a cap above the ladder is
    // a window outside it, on no worker's account and in no assignment. The
    // constant was lowered to 32768 on 2026-09-29 and the daemon came up at
    // 65536 anyway: a `PATCH /config` from some earlier day was still in
    // `preferences` and restored over it, so the fleet spent the afternoon
    // loading a window nothing had planned for.
    let ceiling = *CONTEXT_TIERS.last().expect("a ladder has rungs");
    if value >= MIN_CODING_AGENT_MAX_CTX {
        CODING_AGENT_MAX_CTX.store(value.min(ceiling), Ordering::Relaxed);
    }
    coding_agent_max_ctx()
}

/// Target context budget for coding agent message compaction.
/// When estimated tokens exceed 75% of this, older iterations are summarized.
/// Equal to the cap — the token estimator accounts for tool definitions and
/// tool_call arguments, so this should match the actual Ollama num_ctx.
///
/// It follows the cap deliberately: raising the window without raising the
/// compaction trigger would summarise messages that now fit, which would
/// measure the summariser rather than the window.
pub fn coding_agent_compact_ctx() -> u32 {
    coding_agent_max_ctx()
}

/// Divisor applied to the context window to bound one whole-file `read_file`.
///
/// Reference model for the overhead calibration below: qwen3.5:9b, 6.6 GB of
/// weights, the model every measurement in this file was taken on.
pub const OVERHEAD_REFERENCE_WEIGHTS: u64 = 6_600_000_000;

/// KV cache per token, as a fraction of the model's own weights.
///
/// Measured on the RX 7600 XT, 2026-09-13, resident size against num_ctx:
/// 16384 -> 9.1 GB, 32768 -> 9.9, 65536 -> 11.3, 131072 -> 14.4, for 6.6 GB of
/// weights. The steps are a steady ~0.8 GB per 16k tokens, i.e. 52428 bytes per
/// token, which over the reference weights is the ratio below.
///
/// Expressed per byte of weights rather than absolutely because the KV cache
/// scales with the model: charging a 1.7B model what a 9B one costs would say a
/// 4 GB card cannot hold `host`, which it plainly does.
pub const KV_RATIO_PER_TOKEN: f64 = 52_428.0 / OVERHEAD_REFERENCE_WEIGHTS as f64;

/// Compute buffers and context that do not scale with the window, again as a
/// fraction of weights: 9.1 GB resident at 16k for 6.6 GB of weights leaves
/// ~1.7 GB once its 0.8 GB of KV is taken out.
pub const FIXED_OVERHEAD_RATIO: f64 = 0.2766;

/// VRAM a model needs beyond its own weights, for a given window.
///
/// `num_ctx` is the window *this request* asked for, not the cap. Passing
/// `None` falls back to [`coding_agent_max_ctx`], for callers sizing a worker
/// rather than placing a call.
///
/// Charging every request the cap is what this used to do, and it decided
/// placement: on 2026-09-28 laptop held qwen3.5:9b (6.59 GB) and answered in
/// 41ms, yet took no call of the run. At the cap the model costs 11.8 GB, over
/// its ~9.7 GB ceiling, so `roomy` was false -- and `roomy` is the first sort
/// key, so it ranked last behind every other worker on every scan. The calls
/// actually being made asked for 8192, where the same model costs 8.8 GB and
/// fits. The capacity question is about `{weights, num_ctx}`, exactly as
/// residency is about `{model, num_ctx}`.
///
/// **This is calibrated on one model.** Architectures differ in how much KV
/// they need per token -- grouped-query attention changes it several-fold -- so
/// treat the result as an estimate and override it per worker with
/// `max_model_bytes` where it is wrong.
pub fn inference_headroom_bytes(model_weights: u64, num_ctx: Option<u32>) -> u64 {
    let window = num_ctx.unwrap_or_else(coding_agent_max_ctx);
    let ratio = FIXED_OVERHEAD_RATIO + f64::from(window) * KV_RATIO_PER_TOKEN;
    (model_weights as f64 * ratio) as u64
}

/// 5, i.e. a fifth of the window. One file may be a substantial part of what
/// the agent is looking at, but never so much that a single read leaves no room
/// for the task, the tool definitions and the iterations already accumulated.
pub const READ_FILE_CTX_DIVISOR: u32 = 5;

/// Largest file `read_file` returns whole, in characters.
///
/// Derived from the live window rather than fixed. It was a hardcoded 2000
/// characters — about 750 tokens — which the trace of 2026-09-14 showed
/// refusing 41% of all reads across three runs, the smallest refused file being
/// 2016 characters. The agent then worked around it with `run_command cat`,
/// which its own system prompt forbids, and re-read the same file up to six
/// times per exercise. A read limit that ignores the window is a limit that
/// goes stale every time the window moves, and this one had: the window went
/// 16384 then 65536 while the 2000 stayed put.
pub fn read_file_max_chars() -> usize {
    read_file_max_chars_for(coding_agent_max_ctx())
}

/// What a file costs per character, for sizing a read.
///
/// Deliberately **not** `estimate_tokens_from_bytes`. That one picks a context
/// tier, where being short sends a request the tier cannot hold, so it carries
/// a safety margin and charges 2.13 chars per token. Sizing a read is the
/// opposite trade: charging more than a file costs buys nothing and hands the
/// agent less of it.
///
/// 5/2 is the median of the ratio measured on 2026-09-26 -- 2.48 chars per
/// token against the provider's own `prompt_eval_count` -- rather than the p99
/// that the tier estimator has to clear.
///
/// The two were one constant until 2026-09-27, and the tier fix of 0.24.77
/// therefore cut the read budget by a fifth as a side effect it had no reason
/// to have: 8_736 characters at a 16k window became 6_988. In the run that
/// followed, `edit_success` fell from 72% to 52% and `find_block` calls went
/// up ninefold -- an agent patching what it has not fully seen.
const READ_FILE_CHARS_PER_TOKEN: (usize, usize) = (5, 2);

/// The same budget for an explicit window. Split out so it can be tested
/// without touching the process-global cap, which other tests also set.
pub fn read_file_max_chars_for(window: u32) -> usize {
    let budget_tokens = window / READ_FILE_CTX_DIVISOR;
    let (chars, tokens) = READ_FILE_CHARS_PER_TOKEN;
    (budget_tokens as usize) * chars / tokens
}

/// Tokens a file of `chars` characters is expected to cost, on the same scale
/// the read budget is sized with. Only meaningful for file content; anything
/// that has to fit a context window goes through `estimate_tokens_from_bytes`.
pub fn read_file_tokens_for_chars(chars: usize) -> usize {
    let (c, t) = READ_FILE_CHARS_PER_TOKEN;
    chars * t / c
}

/// The largest number of characters that still estimates under `tokens`.
///
/// The inverse of `estimate_tokens_from_bytes`, written once. Two places used
/// to spell it out by hand and one of them went stale when the ratio moved.
pub fn chars_that_fit(tokens: u32) -> usize {
    // Same 15/32 as the estimator, inverted, in u64 so the multiply cannot
    // overflow before the divide.
    ((u64::from(tokens) * 32) / 15) as usize
}

/// Convert byte count to rough token estimate (~2.13 chars per token).
///
/// This has to be an over-estimate: it is what decides whether a request fits
/// a context tier, and an under-estimate sends a request the tier cannot hold
/// while reporting nothing to compact.
///
/// It was 3/8 -- 2.67 chars per token -- against an older measurement of +45%
/// drift at 4 chars/token. On 2026-09-26, 94 requests logged with the
/// provider's own `prompt_eval_count` came in under the estimate **94 times out
/// of 94**: mean 7.6% low, and 12% once a conversation is full of tool output,
/// where the ratio is worse than in a bare system prompt (5.4% at two messages
/// against 9.6% past twelve). A context measured at 7527 was 8295 in fact, so
/// it was sent 103 tokens over an 8192 tier with no compaction triggered.
///
/// 15/32 clears the worst of the 109 distinct samples, which needed 0.4540,
/// with about 3% to spare. Deliberately not the mean (0.406) nor the p95
/// (0.4373): a constant that holds for most requests is one that is short for
/// the rest, and being short is the whole failure this exists to prevent.
/// Over-estimating costs a compaction fired slightly early and a smaller
/// `read_file` budget; under-estimating costs a request the tier rejects.
pub fn estimate_tokens_from_bytes(bytes: usize) -> u32 {
    // u64 throughout: `bytes * 15` overflows a u32 at 286 MB, and the caller
    // sums whole conversations.
    ((bytes as u64) * 15 / 32).min(u32::MAX as u64) as u32
}

/// Estimate the input side of an Ollama chat request.  This deliberately
/// includes tool schemas: they are part of the prompt even though they are
/// sent in a separate JSON field.
pub fn estimate_chat_prompt_tokens(messages: &[ChatMessage], tools: Option<&[Tool]>) -> u32 {
    // Serialize each item so role names, escaping and tool-call arguments are
    // accounted for as well as the visible content.  This is intentionally a
    // conservative estimate: underestimating here defeats the hard check.
    let message_bytes: usize = messages
        .iter()
        .map(|message| serde_json::to_vec(message).map_or(0, |json| json.len() + 8))
        .sum();
    let tool_bytes: usize = tools
        .unwrap_or(&[])
        .iter()
        .map(|tool| serde_json::to_vec(tool).map_or(0, |json| json.len() + 8))
        .sum();
    // Include the enclosing arrays and request fields which are not part of
    // an individual message/tool object.
    estimate_tokens_from_bytes(message_bytes + tool_bytes + 64)
}

/// Keep the most recent conversation messages while making an input fit the
/// prompt budget. System instructions are retained; older non-system messages
/// are discarded first. The returned messages keep their original order.
pub fn truncate_messages_for_context(
    messages: &[ChatMessage],
    tools: Option<&[Tool]>,
    max_prompt_tokens: u32,
) -> Vec<ChatMessage> {
    if estimate_chat_prompt_tokens(messages, tools) <= max_prompt_tokens {
        return messages.to_vec();
    }

    let mut kept = Vec::new();
    let mut selected = vec![false; messages.len()];
    // System prompts are instructions, not conversational history. Keep them
    // even when removing old turns; a later hard-check will reject the request
    // only if the instructions themselves cannot fit.
    for (index, message) in messages.iter().enumerate() {
        if message.role == "system" {
            selected[index] = true;
            kept.push(message.clone());
        }
    }

    // Walk backwards so the newest user/tool exchanges win the budget.
    for index in (0..messages.len()).rev() {
        if selected[index] {
            continue;
        }
        let mut candidate = kept.clone();
        candidate.push(messages[index].clone());
        if estimate_chat_prompt_tokens(&candidate, tools) <= max_prompt_tokens {
            selected[index] = true;
            kept = candidate;
        }
    }

    // Restore the original order after selecting the newest messages.
    let mut result = messages
        .iter()
        .enumerate()
        .filter(|(index, _)| selected[*index])
        .map(|(_, message)| message.clone())
        .collect::<Vec<_>>();

    // A single oversized latest message cannot be removed without losing the
    // current request. Keep its suffix, which contains the most recent
    // instructions, and leave the API hard-check as the final guard.
    if result.is_empty() && !messages.is_empty() {
        let mut latest = messages.last().cloned().unwrap();
        // Through the estimator rather than an inverse written out here. This
        // was `* 8 / 3`, the inverse of the 3/8 ratio as it stood before
        // 2026-09-27; the ratio moved to 15/32 that day and this copy did not,
        // so the suffix it kept was about a quarter too large and went back
        // over the window for the API hard-check to catch.
        let chars = chars_that_fit(max_prompt_tokens).saturating_sub(64);
        let suffix = latest.content.chars().rev().take(chars).collect::<String>();
        latest.content = format!(
            "[earlier context truncated]\n{}",
            suffix.chars().rev().collect::<String>()
        );
        result.push(latest);
    }
    result
}

/// Pick the smallest `num_ctx` tier that fits `needed_tokens`.
/// Tiers: 4K → 8K → 16K → 32K → model max.
///
/// **The caller passes the whole requirement** — prompt, tool definitions and
/// the room the reply needs. This used to take the input size alone and double
/// it, the doubling standing in for "the reply and any tool-call overhead".
///
/// That proxy fails exactly where it matters. Doubling the *messages* does not
/// cover the *tools*: measured 2026-09-19, the eight coding tools estimate at
/// 2121 tokens, so a 750-token prompt asked for 1500 and needed 750 + 2121 +
/// 1024 = 3895. Short prompt with a fat tool set is the common case at the
/// start of a turn, and it is the one the doubling underserves — which is how
/// devstral:24b came to run in a 4096 window while `coding_agent_max_ctx` was
/// 65536.
/// The context windows this pool asks for, smallest first.
///
/// Public because it was written down twice — here and in the daemon's
/// compaction — and two copies of a ladder are two ladders the day one of them
/// grows a rung.
pub const CONTEXT_TIERS: [u32; 4] = [4_096, 8_192, 16_384, 32_768];

/// The ladder actually in use, which may be shorter than the one above.
///
/// Ollama keys a loaded runner by model, so a worker holds one window of a
/// model and the fleet can keep exactly as many windows resident as it has
/// workers. Four rungs on two workers means two of them reload on every call.
/// `set_context_tiers` narrows the ladder to what the fleet can hold; until it
/// is called, and on any deployment that never calls it, this is the constant.
static ACTIVE_TIERS: std::sync::OnceLock<std::sync::RwLock<Vec<u32>>> = std::sync::OnceLock::new();

fn active_tiers() -> &'static std::sync::RwLock<Vec<u32>> {
    ACTIVE_TIERS.get_or_init(|| std::sync::RwLock::new(CONTEXT_TIERS.to_vec()))
}

/// Serialises the tests that read or write the ladder.
///
/// It is process-wide mutable state and `cargo test` is parallel, so a test
/// that narrows it races every test that reads it. Five green runs are not the
/// absence of a race, they are its absence that time.
#[cfg(test)]
pub(crate) static TIER_TEST_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Take the guard, ignoring a previous test's panic.
#[cfg(test)]
pub(crate) fn tier_test_guard() -> std::sync::MutexGuard<'static, ()> {
    TIER_TEST_GUARD.lock().unwrap_or_else(|p| p.into_inner())
}

/// The rungs in use, ascending. Never empty.
pub fn context_tiers() -> Vec<u32> {
    active_tiers()
        .read()
        .map(|t| t.clone())
        .unwrap_or_else(|_| CONTEXT_TIERS.to_vec())
}

/// Narrow the ladder to what a fleet can hold.
///
/// Refused rather than applied when it would leave fewer than two rungs: a
/// single rung is not a ladder, and anything above it falls through to the
/// model's own maximum -- 65536 where the largest rung is 32768, which is the
/// opposite of the saving this is for.
pub fn set_context_tiers(mut tiers: Vec<u32>) -> Vec<u32> {
    tiers.sort_unstable();
    tiers.dedup();
    if tiers.len() < 2 {
        return context_tiers();
    }
    if let Ok(mut active) = active_tiers().write() {
        *active = tiers.clone();
    }
    tiers
}

/// Which rungs to keep when the fleet can hold `sustainable` of them.
///
/// **The largest ones, in order**, one per worker the fleet can sustain. A
/// fourth GPU unlocks 4096, a third unlocks 8192, and with two the ladder is
/// `[16384, 32768]`.
///
/// This kept the *extremes* until 2026-10-01 -- the cheapest window and the
/// one covering the largest prompts -- on the reasoning that range beats the
/// middle. The traffic says otherwise. Measured that day over 1052 calls on a
/// two-worker fleet with `[4096, 32768]`:
///
/// | rung | calls | share |
/// |---|---|---|
/// | 4096 | 99 | 9.4% |
/// | 32768 | 953 | **90.6%** |
///
/// and 95.6% of calls filled under *half* the window they were given, 63.1%
/// under a quarter. They were not at 32768 because they needed it: a prompt of
/// five thousand tokens does not fit 4096, and the only larger rung on offer
/// was the top one. So a whole worker sat on a rung serving 9% of the traffic
/// while the other took everything else.
///
/// Keeping the top rungs instead puts the bulk of the traffic on a window it
/// actually needs, and leaves the expensive one for the prompts that are
/// genuinely large.
///
/// A rung no worker can hold is simply not assigned -- `tier_capacity`
/// descends past it -- so this is the ladder the fleet *may* use, not a
/// promise that every rung has a home.
///
/// Never fewer than two, and never more than the ladder has.
pub fn adaptive_tiers(sustainable: usize) -> Vec<u32> {
    let keep = sustainable.clamp(2, CONTEXT_TIERS.len());
    let mut chosen: Vec<u32> = CONTEXT_TIERS.iter().rev().take(keep).copied().collect();
    chosen.sort_unstable();
    chosen
}

pub fn minimal_num_ctx(needed_tokens: u32, model_max: u32) -> u32 {
    let needed = needed_tokens.max(512);
    for tier in context_tiers() {
        if needed <= tier && tier <= model_max {
            return tier;
        }
    }
    model_max
}

/// Default Docker image for Ollama.
pub const DEFAULT_IMAGE: &str = "ollama/ollama:latest";

/// Default container name.
pub const DEFAULT_CONTAINER_NAME: &str = "alex-ollama";

/// Default host port mapped to Ollama's 11434.
pub const DEFAULT_HOST_PORT: u16 = 11434;

/// User-visible inference speed/reasoning policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PowerMode {
    ExtraFast,
    Fast,
    Normal,
    Intense,
    ExtraIntense,
}

impl PowerMode {
    pub const ALL: [&'static str; 5] = ["extra-fast", "fast", "normal", "intense", "extra-intense"];

    pub fn parse(value: &str) -> Self {
        match value {
            "extra-fast" => Self::ExtraFast,
            "fast" => Self::Fast,
            "intense" => Self::Intense,
            "extra-intense" => Self::ExtraIntense,
            _ => Self::Normal,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExtraFast => "extra-fast",
            Self::Fast => "fast",
            Self::Normal => "normal",
            Self::Intense => "intense",
            Self::ExtraIntense => "extra-intense",
        }
    }

    /// Scale the normal output budget without ever exceeding the caller cap.
    pub fn cap(self, normal: u32) -> u32 {
        let target = match self {
            Self::ExtraFast => normal / 2,
            Self::Fast => normal * 3 / 4,
            Self::Normal => normal,
            Self::Intense => normal * 3 / 2,
            Self::ExtraIntense => normal * 2,
        };
        target.max(128).min(normal.max(128) * 2)
    }

    pub fn downgrade(self) -> Self {
        match self {
            Self::ExtraIntense => Self::Intense,
            Self::Intense => Self::Normal,
            Self::Normal => Self::Fast,
            Self::Fast => Self::ExtraFast,
            Self::ExtraFast => Self::ExtraFast,
        }
    }
}

/// Default host for the Ollama HTTP API.
pub const DEFAULT_HOST: &str = "127.0.0.1";

/// High-level manager for an Ollama instance.
///
/// Local by default, where it can also start the Docker container. Pointed at
/// another machine it becomes a plain HTTP client: alexd cannot start a
/// container it does not host, so lifecycle management is the remote owner's
/// problem and `ensure_running` degrades to a reachability check.
#[derive(Clone)]
pub struct OllamaManager {
    container_name: String,
    image: String,
    host: String,
    host_port: u16,
    pool: Option<Arc<OllamaPool>>,
    endpoint_override: Option<String>,
}

/// How often to retry the ladder while the model's weight is still unknown.
///
/// The monitor reads `/api/tags` every ten seconds, so this converges in about
/// as long. It is not the steady-state cadence: once the weight is known the
/// loop settles onto the interval it was given.
const TIER_WARMUP_RETRY: std::time::Duration = std::time::Duration::from_secs(2);

impl OllamaManager {
    pub fn new(container_name: &str, image: &str, host_port: u16) -> Self {
        Self {
            container_name: container_name.to_string(),
            image: image.to_string(),
            host: DEFAULT_HOST.to_string(),
            host_port,
            pool: None,
            endpoint_override: None,
        }
    }

    /// Point this manager at another Ollama endpoint.
    ///
    /// Accepts `host`, `host:port`, or a full `http://host:port` URL, so an
    /// agent's configured value can be written the obvious way.
    pub fn with_endpoint(mut self, endpoint: &str) -> Self {
        let trimmed = endpoint
            .trim()
            .trim_end_matches('/')
            .trim_start_matches("http://")
            .trim_start_matches("https://");
        match trimmed.rsplit_once(':') {
            Some((h, p)) if p.chars().all(|c| c.is_ascii_digit()) && !p.is_empty() => {
                self.host = h.to_string();
                if let Ok(port) = p.parse() {
                    self.host_port = port;
                }
            }
            _ => self.host = trimmed.to_string(),
        }
        self.endpoint_override = Some(self.base_url());
        self
    }

    /// Configure remote workers. An empty list keeps the single local endpoint.
    pub fn with_endpoints(mut self, endpoints: Vec<OllamaEndpointConfig>) -> Self {
        if !endpoints.is_empty() {
            self.pool = Some(Arc::new(OllamaPool::new(endpoints)));
        }
        self
    }

    /// Start background `/api/ps` telemetry for configured workers.
    pub fn start_pool_monitor(&self) {
        if let Some(pool) = &self.pool {
            pool.start_monitor();
        }
    }

    /// Keep the context ladder matched to the fleet, for as long as the daemon
    /// runs.
    ///
    /// Not a startup step. A worker goes down, is disabled through
    /// `PATCH /ollama/endpoints/:name`, or comes back, and the number of
    /// windows the fleet can hold resident changes with it — a ladder fixed at
    /// boot would be wrong from the first outage until the next restart.
    ///
    /// Spawned rather than awaited, because it needs the model's weight and
    /// that arrives with the monitor's first `/api/tags`. Until then the ladder
    /// is the compiled-in one, which is the behaviour every deployment had.
    ///
    /// Logged only when it changes: a line every five minutes saying nothing
    /// happened is a line nobody reads when something does.
    pub fn track_fleet_tiers(&self, model: &str, every: std::time::Duration) {
        let Some(pool) = self.pool.clone() else {
            return;
        };
        let model = model.to_string();
        tokio::spawn(async move {
            let mut last: Option<Vec<u32>> = None;
            loop {
                let Some(tiers) = pool.apply_adaptive_tiers(&model).await else {
                    // The model's weight is not known yet: it arrives with the
                    // monitor's first `/api/tags`, a few seconds in. Retrying
                    // on the five-minute cadence meant a daemon spent its first
                    // five minutes on the compiled-in ladder — long enough for
                    // a moulinette run to start under one ladder and continue
                    // under another, which is two configurations in one
                    // measurement.
                    tokio::time::sleep(TIER_WARMUP_RETRY).await;
                    continue;
                };
                if last.as_ref() != Some(&tiers) {
                    tracing::info!(
                        model,
                        ?tiers,
                        "context ladder matched to what the fleet can hold"
                    );
                    last = Some(tiers);
                }
                tokio::time::sleep(every).await;
            }
        });
    }

    /// Current in-memory worker table.
    pub async fn endpoint_statuses(&self) -> Vec<OllamaEndpointStatus> {
        match &self.pool {
            Some(pool) => pool.statuses().await,
            None => Vec::new(),
        }
    }

    /// How many context tiers this fleet can keep resident. Diagnostic only.
    pub async fn tier_capacity(&self, model: &str) -> Option<pool::TierCapacity> {
        match &self.pool {
            Some(pool) => Some(pool.tier_capacity(model).await),
            None => None,
        }
    }

    /// Enable or disable a configured endpoint for new inference requests.
    pub fn set_endpoint_enabled(&self, name: &str, enabled: bool) -> bool {
        self.pool
            .as_ref()
            .is_some_and(|pool| pool.set_endpoint_enabled(name, enabled))
    }

    /// Current number of requests waiting for a GPU slot in the endpoint pool.
    pub fn inference_queue_depth(&self) -> usize {
        self.pool.as_ref().map_or(0, |pool| pool.queue_depth())
    }

    /// True when this manager talks to an Ollama on this machine, and may
    /// therefore manage the container.
    pub fn is_local(&self) -> bool {
        matches!(self.host.as_str(), "127.0.0.1" | "localhost" | "::1")
    }

    /// Base URL for the Ollama HTTP API.
    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.host_port)
    }

    /// Ensure Ollama is reachable. If the API is already responding
    /// (e.g. native install), skip Docker entirely. Otherwise fall back
    /// to starting a Docker container.
    pub async fn ensure_running(&self) -> Result<()> {
        info!("ensuring Ollama is running");
        if let Some(pool) = &self.pool {
            return pool.ensure_running(self.endpoint_override.as_deref()).await;
        }
        // Already reachable — nothing to do
        if self.is_api_ready().await {
            return Ok(());
        }

        // A remote Ollama is not ours to start. Say so plainly rather than
        // trying to docker-run a container on this machine and confusing the
        // failure with a local one.
        if !self.is_local() {
            anyhow::bail!(
                "Ollama at {} is not reachable, and it is not local so it cannot be started from here",
                self.base_url()
            );
        }

        // Fall back to Docker
        if !docker::is_running(&self.container_name).await? {
            docker::pull(&self.image).await?;
            docker::start(&self.container_name, &self.image, self.host_port).await?;
        }
        self.wait_ready(30).await
    }

    /// Check if the Ollama API responds right now.
    async fn is_api_ready(&self) -> bool {
        let url = format!("{}/api/tags", self.base_url());
        reqwest::get(&url)
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
    }

    /// Poll the Ollama API until it responds or timeout (in seconds).
    async fn wait_ready(&self, timeout_secs: u64) -> Result<()> {
        let url = format!("{}/api/tags", self.base_url());
        let client = reqwest::Client::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(timeout_secs);

        while std::time::Instant::now() < deadline {
            if let Ok(resp) = client.get(&url).send().await
                && resp.status().is_success()
            {
                return Ok(());
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
        anyhow::bail!("Ollama API not ready after {timeout_secs}s")
    }

    /// Ensure a model is available locally, pulling it if necessary.
    pub async fn ensure_model(&self, model: &str) -> Result<()> {
        info!(model, "ensuring model is available");
        if let Some(pool) = &self.pool {
            return pool
                .ensure_model(self.endpoint_override.as_deref(), model)
                .await;
        }
        let models = self.list_models().await?;
        let needed = if model.contains(':') {
            model.to_string()
        } else {
            format!("{model}:latest")
        };
        if models.iter().any(|m| m.name == needed) {
            return Ok(());
        }
        self.pull_model(model).await
    }

    /// Stop the Ollama container.
    pub async fn stop(&self) -> Result<()> {
        docker::stop(&self.container_name).await
    }

    /// Remove the Ollama container.
    pub async fn remove(&self) -> Result<()> {
        docker::remove(&self.container_name).await
    }

    /// List models available in the running Ollama instance.
    pub async fn list_models(&self) -> Result<Vec<Model>> {
        api::list_models(&self.base_url()).await
    }

    /// Pull a model into the running Ollama instance.
    pub async fn pull_model(&self, model: &str) -> Result<()> {
        info!(model, "pulling model");
        api::pull_model(&self.base_url(), model).await
    }

    /// Send a chat request to the Ollama instance (simple text response).
    /// Pass `ChatOptions` to control context window, GPU layers, etc.
    pub async fn chat(
        &self,
        model: &str,
        messages: Vec<ChatMessage>,
        options: Option<api::ChatOptions>,
        think: Option<bool>,
    ) -> Result<(String, LlmTiming)> {
        info!(
            model,
            message_count = messages.len(),
            ?options,
            ?think,
            "chat"
        );
        if let Some(pool) = &self.pool {
            return pool
                .chat(
                    self.endpoint_override.as_deref(),
                    model,
                    messages,
                    options,
                    think,
                )
                .await;
        }
        api::chat(&self.base_url(), model, messages, options, think).await
    }

    /// Send a chat request with optional tools, returning LlmResponse.
    /// Pass `ChatOptions` to control context window, GPU layers, etc.
    pub async fn chat_with_tools(
        &self,
        model: &str,
        messages: Vec<ChatMessage>,
        tools: Option<Vec<Tool>>,
        options: Option<api::ChatOptions>,
    ) -> Result<(LlmResponse, LlmTiming)> {
        info!(
            model,
            message_count = messages.len(),
            tool_count = tools.as_ref().map_or(0, |t| t.len()),
            ?options,
            "chat_with_tools"
        );
        if let Some(pool) = &self.pool {
            return pool
                .chat_with_tools(
                    self.endpoint_override.as_deref(),
                    model,
                    messages,
                    tools,
                    options,
                )
                .await;
        }
        api::chat_with_tools(&self.base_url(), model, messages, tools, options).await
    }
}

impl Default for OllamaManager {
    fn default() -> Self {
        Self::new(DEFAULT_CONTAINER_NAME, DEFAULT_IMAGE, DEFAULT_HOST_PORT)
    }
}

// ---------------------------------------------------------------------------
// LlmProvider trait — backend-agnostic LLM abstraction
// ---------------------------------------------------------------------------

/// Backend-agnostic interface for LLM completions.
pub trait LlmProvider: Send + Sync {
    /// Ensure backend is ready (Ollama: ensure_running + ensure_model. OpenAI: no-op).
    fn ensure_ready(&self, model: &str) -> impl std::future::Future<Output = Result<()>> + Send;

    /// Plain text completion. Pass `max_tokens` to cap output length.
    /// Pass `think` to control reasoning: `Some(false)` disables, `None` = model default.
    fn chat(
        &self,
        model: &str,
        messages: Vec<ChatMessage>,
        max_tokens: Option<u32>,
        think: Option<bool>,
    ) -> impl std::future::Future<Output = Result<(String, LlmTiming)>> + Send;

    /// Completion with tool definitions. Returns Text or ToolCalls.
    ///
    /// `max_tokens` caps the reply and, through it, the window: the provider
    /// sizes `num_ctx` from the prompt plus this cap, so a smaller cap is a
    /// smaller rung. `None` takes the agent default.
    ///
    /// It is a parameter because a caller sometimes has to fit a window the
    /// pool is offering and the default cap is a quarter of the smallest one:
    /// 1024 of 4096, reserved for a reply that on a tool call is a hundred
    /// tokens. There was no way to say so before.
    fn chat_with_tools(
        &self,
        model: &str,
        messages: Vec<ChatMessage>,
        tools: Vec<Tool>,
        max_tokens: Option<u32>,
    ) -> impl std::future::Future<Output = Result<(LlmResponse, LlmTiming)>> + Send;

    /// Context window size in tokens. Returns `u32::MAX` if unlimited/unknown.
    fn context_window(&self, model: &str) -> u32;
}

// ---------------------------------------------------------------------------
// OllamaProvider — wraps OllamaManager, implements LlmProvider
// ---------------------------------------------------------------------------

/// LlmProvider backed by a local Ollama instance.
pub struct OllamaProvider {
    pub manager: OllamaManager,
    pub power_mode: PowerMode,
}

impl OllamaProvider {
    pub fn new(manager: OllamaManager) -> Self {
        Self {
            manager,
            power_mode: PowerMode::Normal,
        }
    }

    pub fn with_power_mode(manager: OllamaManager, power_mode: PowerMode) -> Self {
        Self {
            manager,
            power_mode,
        }
    }

    /// One attempt at a given `num_predict`.
    ///
    /// The window is recomputed from the cap rather than fixed, because the
    /// two are the same budget: `num_ctx` has to hold the prompt *and* what
    /// gets generated, so a wider cap that did not widen the window would buy
    /// nothing and could push the prompt out.
    #[allow(clippy::too_many_arguments)]
    async fn chat_capped(
        &self,
        model: &str,
        messages: Vec<ChatMessage>,
        tools: Vec<Tool>,
        prompt_tokens: u32,
        ctx_window: u32,
        cap: u32,
    ) -> Result<(LlmResponse, LlmTiming)> {
        let messages =
            truncate_messages_for_context(&messages, Some(&tools), ctx_window.saturating_sub(cap));
        let actual_prompt_tokens = estimate_chat_prompt_tokens(&messages, Some(&tools));
        if actual_prompt_tokens < prompt_tokens {
            warn!(
                model,
                before_tokens = prompt_tokens,
                after_tokens = actual_prompt_tokens,
                num_ctx = ctx_window,
                "truncated oldest context before inference"
            );
        }
        let num_ctx = minimal_num_ctx(actual_prompt_tokens + cap, ctx_window);
        let options = Some(api::ChatOptions {
            num_ctx: Some(num_ctx),
            num_gpu: Some(999),
            num_predict: Some(cap),
        });
        self.manager
            .chat_with_tools(model, messages, Some(tools), options)
            .await
    }
}

impl LlmProvider for OllamaProvider {
    async fn ensure_ready(&self, model: &str) -> Result<()> {
        self.manager.ensure_running().await?;
        self.manager.ensure_model(model).await
    }

    async fn chat(
        &self,
        model: &str,
        messages: Vec<ChatMessage>,
        max_tokens: Option<u32>,
        think: Option<bool>,
    ) -> Result<(String, LlmTiming)> {
        let num_predict = self.power_mode.cap(max_tokens.unwrap_or(1024));
        // Prompt plus the room the reply needs. No tools on this path.
        // Capped like the tool path, which had it and this did not. The
        // catalogue says 128000 for qwen3.5:9b, and `minimal_num_ctx` falls
        // back to whatever it is given when no rung fits — so the gate, the
        // planner and the synthesis could each ask for a 128000 window that no
        // worker in the fleet can hold.
        let ctx_window = context_window(model).min(coding_agent_max_ctx());
        let messages =
            truncate_messages_for_context(&messages, None, ctx_window.saturating_sub(num_predict));
        let prompt_tokens = estimate_chat_prompt_tokens(&messages, None);
        let num_ctx = minimal_num_ctx(prompt_tokens + num_predict, ctx_window);
        let options = Some(api::ChatOptions {
            num_ctx: Some(num_ctx),
            num_gpu: Some(999),
            num_predict: Some(num_predict),
        });
        self.manager.chat(model, messages, options, think).await
    }

    async fn chat_with_tools(
        &self,
        model: &str,
        messages: Vec<ChatMessage>,
        tools: Vec<Tool>,
        max_tokens: Option<u32>,
    ) -> Result<(LlmResponse, LlmTiming)> {
        let prompt_tokens = estimate_chat_prompt_tokens(&messages, Some(&tools));
        let ctx_window = context_window(model).min(coding_agent_max_ctx());
        let cap = max_tokens.unwrap_or(AGENT_TOOL_NUM_PREDICT_CAP);

        let (response, timing) = self
            .chat_capped(
                model,
                messages.clone(),
                tools.clone(),
                prompt_tokens,
                ctx_window,
                self.power_mode.cap(cap),
            )
            .await?;
        if !timing.truncated {
            return Ok((response, timing));
        }
        // Kept for the retry to fold in: the wall clock the caller reports
        // covers both attempts, so the breakdown has to as well.
        let first_attempt = timing;

        // A cut reply is not worth returning: a tool call missing its closing
        // brace fails to parse, the turn is rejected with nothing executed,
        // and the whole call is spent anyway. Retrying here costs one more
        // call and turns a certain failure into a likely success.
        crate::metrics::record_truncation(model, cap);
        // Loud, and with the numbers that tell the two causes apart.
        //
        // A reply cut at its ceiling produces a tool call missing its closing
        // brace: it parses to nothing, so the turn yields neither text nor an
        // action and looks, in the conversation, exactly like a model that had
        // nothing to say. That is how five such turns in a row went unnoticed
        // on 2026-09-29 until the trace was read token by token.
        //
        // `prompt_tokens` and `ctx_window` are here because they answer the
        // first question this raises. Close to the window means the request
        // was genuinely too big. Far from it -- 5072 of 16384, that day --
        // means the ceiling was lowered by the pool under load, and the fix is
        // not a smaller prompt.
        warn!(
            model,
            asked = cap,
            effective = self.power_mode.cap(cap),
            eval_count = first_attempt.eval_count,
            prompt_tokens,
            ctx_window,
            retry_cap = self.power_mode.cap(retry_num_predict(cap)),
            "reply hit the num_predict ceiling and was cut; a tool call cut \
             mid-JSON executes nothing. Retrying once with a wider cap"
        );
        let (response, mut timing) = self
            .chat_capped(
                model,
                messages,
                tools,
                prompt_tokens,
                ctx_window,
                // Never wider than twice what the caller allowed: a caller
                // that asked for a small cap did so to fit a window, and
                // doubling past it puts the retry back over the rung.
                self.power_mode.cap(retry_num_predict(cap)),
            )
            .await?;
        // Recorded under its own cap: the two series answer different
        // questions. The first says how often 1024 is too small, the second
        // whether 4096 is too small as well.
        if timing.truncated {
            crate::metrics::record_truncation(model, self.power_mode.cap(retry_num_predict(cap)));
            // The turn is lost. There is no third attempt, and what goes back
            // to the loop is an unparseable fragment that will be recorded as
            // a step that did nothing.
            //
            // At error level because nothing downstream reports it: the agent
            // loop sees an empty reply, the conversation shows a silent turn,
            // and the only other trace is a metric nobody is watching at the
            // moment it matters.
            error!(
                model,
                retry_cap = self.power_mode.cap(retry_num_predict(cap)),
                eval_count = timing.eval_count,
                prompt_tokens,
                ctx_window,
                "reply was cut at the ceiling AGAIN after retrying; this turn \
                 produces nothing. If prompt_tokens is far below ctx_window the \
                 pool lowered num_predict under load rather than the request \
                 being too large -- look at endpoint saturation, not at the prompt"
            );
        }
        // The wall clock the caller reports covers both attempts, so the
        // breakdown carries both too.
        timing.accumulate(&first_attempt);
        Ok((response, timing))
    }

    fn context_window(&self, model: &str) -> u32 {
        context_window(model)
    }
}

#[cfg(test)]
mod tests {

    /// The 2026-09-28 placement bug, in numbers: laptop holds qwen3.5:9b and
    /// answers in 41ms, but at the 65536 cap the model's footprint is over its
    /// ceiling, so `roomy` was false and it ranked behind every other worker on
    /// every scan. The calls being made asked for 8192.
    #[test]
    fn footprint_follows_the_window_the_call_asked_for() {
        // As reported by laptop's /api/tags, and its ~6 GiB card at the 1.5x
        // overcommit the pool clamps a declared ceiling to.
        let weights: u64 = 6_590_000_000;
        let ceiling: u64 = (6 * 1024 * 1024 * 1024) * 3 / 2;

        let at_cap =
            weights + inference_headroom_bytes(weights, Some(DEFAULT_CODING_AGENT_MAX_CTX));
        let at_8k = weights + inference_headroom_bytes(weights, Some(8_192));

        assert!(
            at_cap > ceiling,
            "at the cap it does not fit: {at_cap} <= {ceiling}"
        );
        assert!(at_8k <= ceiling, "at 8192 it must fit: {at_8k} > {ceiling}");
        // And the whole point: the two are not the same number.
        assert!(at_8k < at_cap);
    }

    #[test]
    fn footprint_without_a_window_falls_back_to_the_cap() {
        let weights: u64 = 6_590_000_000;
        assert_eq!(
            inference_headroom_bytes(weights, None),
            inference_headroom_bytes(weights, Some(coding_agent_max_ctx()))
        );
    }
    use super::*;

    #[test]
    fn test_default_manager() {
        let mgr = OllamaManager::default();
        assert_eq!(mgr.container_name, "alex-ollama");
        assert_eq!(mgr.image, "ollama/ollama:latest");
        assert_eq!(mgr.host_port, 11434);
        assert_eq!(mgr.base_url(), "http://127.0.0.1:11434");
    }

    #[test]
    fn test_custom_manager() {
        let mgr = OllamaManager::new("my-ollama", "ollama/ollama:0.3", 9999);
        assert_eq!(mgr.container_name, "my-ollama");
        assert_eq!(mgr.image, "ollama/ollama:0.3");
        assert_eq!(mgr.host_port, 9999);
        assert_eq!(mgr.base_url(), "http://127.0.0.1:9999");
    }

    #[test]
    fn test_chat_message_serde() {
        let msg = ChatMessage {
            role: "user".to_string(),
            content: "hello".to_string(),
            tool_calls: None,
            tool_call_id: None,
        };
        let json = serde_json::to_string(&msg).unwrap();
        let parsed: ChatMessage = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.role, "user");
        assert_eq!(parsed.content, "hello");
        // tool_calls and tool_call_id should not be serialized when None
        assert!(!json.contains("tool_calls"));
        assert!(!json.contains("tool_call_id"));
    }

    #[test]
    fn the_token_estimate_is_never_under_what_the_provider_charged() {
        // Real pairs from the moulinette run of 2026-09-26, read off the
        // daemon's own `actual_tokens` (the provider's `prompt_eval_count`)
        // beside the request size that produced them. The first six are the
        // worst of 109 distinct samples; the last two are typical.
        //
        // The old 3/8 ratio was under on every single one of the 109, which is
        // why this test is an inequality and not an approximation: the estimate
        // decides whether a request fits a tier, and one that is under sends a
        // request the tier cannot hold while reporting nothing to compact.
        for (bytes, actual) in [
            (12_853, 5_835),
            (13_016, 5_765),
            (8_128, 3_585),
            (7_960, 3_489),
            (8_232, 3_600),
            (12_456, 5_446),
            (19_890, 7_501),
            (19_413, 7_293),
        ] {
            let estimate = estimate_tokens_from_bytes(bytes);
            assert!(
                estimate >= actual,
                "{bytes} bytes estimated at {estimate} tokens, provider charged {actual}"
            );
        }
    }

    #[test]
    fn read_file_budget_follows_the_window() {
        // A fifth of the window, in tokens, converted through the project's own
        // estimator. The exact numbers matter less than the tracking: a limit
        // that does not move with the window goes stale, which is how a
        // hardcoded 2000 survived the window growing from 16384 to 65536.
        // Back near the 8_736 / 17_474 / 34_952 of before the tier estimator
        // was recalibrated: that change dropped these to 6_988 / 13_979 /
        // 27_961 for no reason of their own, because both derived from one
        // constant. They now follow `READ_FILE_CHARS_PER_TOKEN`, which is what
        // a file costs, and the tier estimator can be made as cautious as it
        // needs without taking characters away from a read.
        assert_eq!(read_file_max_chars_for(16_384), 8_190);
        assert_eq!(read_file_max_chars_for(32_768), 16_382);
        assert_eq!(read_file_max_chars_for(65_536), 32_767);
    }

    #[test]
    fn read_file_budget_admits_the_files_the_old_limit_refused() {
        // Sizes measured in the trace of the 2026-09-14 sweep: 41% of reads
        // were refused, the smallest at 2016 characters and the median at 4124
        // — both trivial next to a 16k window. The one genuine outlier, a
        // 163866-character read, must still be refused.
        for window in [16_384, 32_768, 65_536] {
            let max = read_file_max_chars_for(window);
            assert!(2_016 <= max, "the smallest refused file must now pass");
            assert!(4_124 <= max, "the median refused file must now pass");
        }
        assert!(
            163_866 > read_file_max_chars_for(16_384),
            "a 160 KB read must still be refused at 16k"
        );
        assert!(
            163_866 > read_file_max_chars_for(65_536),
            "and at 65k, where a fifth of the window is still 35 KB"
        );
    }

    /// Every inverse of the estimator goes through one function.
    ///
    /// `truncate_messages_for_context` spelled out `* 8 / 3` for its
    /// last-resort suffix. That was the inverse of the 3/8 ratio; the ratio
    /// became 15/32 on 2026-09-27 and this copy stayed behind, keeping a
    /// suffix about a quarter larger than the window it was cutting to.
    #[test]
    fn what_fits_is_the_estimator_read_backwards() {
        for tokens in [128u32, 1_000, 4_096, 65_536] {
            let chars = chars_that_fit(tokens);
            assert!(
                estimate_tokens_from_bytes(chars) <= tokens,
                "{chars} chars estimates {} tokens, over {tokens}",
                estimate_tokens_from_bytes(chars)
            );
            // And it is not needlessly small: one more character goes over.
            assert!(
                estimate_tokens_from_bytes(chars + 3) > tokens,
                "{chars} chars is too cautious for {tokens} tokens"
            );
        }
        // The old hand-written inverse was larger, which is how it overran.
        assert!(chars_that_fit(4_096) < 4_096 * 8 / 3);
    }

    /// The read budget does not move when the tier estimator gets safer.
    ///
    /// They shared one constant until 2026-09-27, so raising the estimator's
    /// margin in 0.24.77 -- a change about which context tier fits -- silently
    /// took a fifth of the characters away from every `read_file`. The two
    /// answer different questions: one must never be short, the other must
    /// never be stingy.
    #[test]
    fn the_read_budget_is_not_the_tier_estimator() {
        // A file costs less per character than the tier estimator charges,
        // because the estimator is deliberately pessimistic.
        let chars = 10_000;
        assert!(
            read_file_tokens_for_chars(chars) < estimate_tokens_from_bytes(chars) as usize,
            "the read scale should be the cheaper one: {} vs {}",
            read_file_tokens_for_chars(chars),
            estimate_tokens_from_bytes(chars)
        );

        // And the budget is sized on that cheaper scale: deriving it from the
        // estimator would give strictly fewer characters.
        for window in [16_384, 32_768, 65_536] {
            let budget = read_file_max_chars_for(window);
            let if_coupled = (window / READ_FILE_CTX_DIVISOR) as usize * 32 / 15;
            assert!(
                budget > if_coupled,
                "window {window}: {budget} is what the estimator would give ({if_coupled})"
            );
        }
    }

    #[test]
    fn read_file_budget_stays_under_its_share_of_the_window() {
        // The point of the fraction: one file can never crowd out the task,
        // the tool definitions and the iterations already accumulated.
        //
        // Measured on the scale a file actually tokenises, not with the tier
        // estimator's safety margin. Until 2026-09-27 this used that estimator,
        // which made the budget shrink whenever the margin grew -- a read
        // limit tied to a constant that exists for an unrelated decision.
        for window in [16_384, 32_768, 65_536] {
            let tokens = read_file_tokens_for_chars(read_file_max_chars_for(window));
            assert!(
                tokens <= (window / READ_FILE_CTX_DIVISOR) as usize,
                "window {window}: {tokens} tokens exceeds its fifth"
            );
        }
    }

    // `minimal_num_ctx` now takes the whole requirement — prompt, tools and the
    // room for the reply — rather than the input size doubled. These figures
    // changed with that meaning, deliberately: the argument is no longer the
    // same quantity.

    #[test]
    fn a_tiny_request_still_gets_the_smallest_tier() {
        let _guard = super::tier_test_guard();
        assert_eq!(minimal_num_ctx(100, 128_000), 4_096);
    }

    #[test]
    fn a_requirement_picks_the_first_tier_that_holds_it() {
        let _guard = super::tier_test_guard();
        assert_eq!(minimal_num_ctx(3_000, 128_000), 4_096);
        assert_eq!(minimal_num_ctx(5_000, 128_000), 8_192);
        assert_eq!(minimal_num_ctx(10_000, 128_000), 16_384);
        assert_eq!(minimal_num_ctx(20_000, 128_000), 32_768);
    }

    #[test]
    fn past_the_last_tier_it_is_the_model_maximum() {
        let _guard = super::tier_test_guard();
        assert_eq!(minimal_num_ctx(40_000, 128_000), 128_000);
    }

    #[test]
    fn a_model_smaller_than_the_first_tier_gets_its_own_maximum() {
        let _guard = super::tier_test_guard();
        assert_eq!(minimal_num_ctx(100, 2_048), 2_048);
    }

    /// The case the doubling underserved, in numbers.
    ///
    /// A short prompt with the eight coding tools: 750 tokens of messages,
    /// 2121 of tool definitions, 1024 reserved for the reply. The old rule saw
    /// 750, doubled it to 1500, and picked 4096 — which holds 3895 with 200
    /// tokens to spare, until the first file is read into the conversation.
    /// The new rule asks for 3895 and picks the same 4096, but grows honestly
    /// from there instead of waiting for the messages alone to justify it.
    #[test]
    fn the_tool_definitions_count_towards_the_window() {
        let messages = 750;
        let tools = 2_121;
        let reply = 1_024;
        assert_eq!(minimal_num_ctx(messages + tools + reply, 65_536), 4_096);

        // One 4000-token file read, and the difference shows: the old rule
        // doubled 4750 to 9500 and took 16384; the requirement is 7895.
        let with_a_file = messages + 4_000 + tools + reply;
        assert_eq!(minimal_num_ctx(with_a_file, 65_536), 8_192);
    }

    #[test]
    fn context_truncation_keeps_system_and_newest_messages() {
        let messages = vec![
            ChatMessage::new("system", "instructions"),
            ChatMessage::new("user", &"old ".repeat(500)),
            ChatMessage::new("assistant", &"middle ".repeat(500)),
            ChatMessage::new("user", "new request"),
        ];
        let result = truncate_messages_for_context(&messages, None, 100);
        assert_eq!(result.first().map(|m| m.role.as_str()), Some("system"));
        assert_eq!(
            result.last().map(|m| m.content.as_str()),
            Some("new request")
        );
        assert!(result.iter().all(|m| !m.content.starts_with("old ")));
        assert!(estimate_chat_prompt_tokens(&result, None) <= 100);
    }

    #[test]
    fn context_truncation_is_noop_when_within_budget() {
        let messages = vec![ChatMessage::new("user", "keep this")];
        let result = truncate_messages_for_context(&messages, None, 100);
        assert_eq!(result[0].content, "keep this");
    }

    #[test]
    fn test_context_window_known_models() {
        assert_eq!(context_window("qwen3:14b"), 128_000);
        assert_eq!(context_window("qwen3:0.6b"), 32_768);
        assert_eq!(context_window("llama3.1:8b"), 128_000);
        assert_eq!(context_window("llama3:8b"), 8_192);
        assert_eq!(context_window("deepseek-r1:14b"), 65_536);
    }

    #[test]
    fn test_context_window_unknown_fallback() {
        assert_eq!(
            context_window("some-custom-model:7b"),
            DEFAULT_CONTEXT_WINDOW
        );
        assert_eq!(context_window("nomodel"), DEFAULT_CONTEXT_WINDOW);
    }

    #[test]
    fn test_context_window_latest_stripping() {
        assert_eq!(context_window("qwen3:14b:latest"), 128_000);
        assert_eq!(context_window("llama3:latest"), 8_192);
        assert_eq!(context_window("mistral:latest"), 32_768);
    }

    #[test]
    fn test_model_serde() {
        let model = Model {
            name: "llama3:latest".to_string(),
            size: 4_000_000_000,
        };
        let json = serde_json::to_string(&model).unwrap();
        let parsed: Model = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.name, "llama3:latest");
        assert_eq!(parsed.size, 4_000_000_000);
    }
}

#[cfg(test)]
mod endpoint_tests {
    use super::*;

    fn mgr() -> OllamaManager {
        OllamaManager::new(DEFAULT_CONTAINER_NAME, DEFAULT_IMAGE, DEFAULT_HOST_PORT)
    }

    #[test]
    fn default_is_local() {
        let m = mgr();
        assert!(m.is_local());
        assert_eq!(m.base_url(), "http://127.0.0.1:11434");
    }

    #[test]
    fn endpoint_accepts_the_obvious_spellings() {
        // Bare host keeps the default port.
        let m = mgr().with_endpoint("server.lan");
        assert_eq!(m.base_url(), "http://server.lan:11434");
        assert!(!m.is_local());

        // host:port
        let m = mgr().with_endpoint("server.lan:11500");
        assert_eq!(m.base_url(), "http://server.lan:11500");

        // Full URL, with and without a trailing slash.
        assert_eq!(
            mgr().with_endpoint("http://desktop.lan:11434").base_url(),
            "http://desktop.lan:11434"
        );
        assert_eq!(
            mgr().with_endpoint("http://desktop.lan:11434/").base_url(),
            "http://desktop.lan:11434"
        );
        assert_eq!(
            mgr().with_endpoint("https://gpu.example:443").base_url(),
            "http://gpu.example:443"
        );

        // Surrounding whitespace, as a config field will eventually contain.
        assert_eq!(
            mgr().with_endpoint("  server.lan  ").base_url(),
            "http://server.lan:11434"
        );
    }

    #[test]
    fn loopback_spellings_still_count_as_local() {
        // These may manage the container; anything else may not.
        for h in [
            "127.0.0.1",
            "localhost",
            "127.0.0.1:11434",
            "localhost:9999",
        ] {
            assert!(mgr().with_endpoint(h).is_local(), "{h} should be local");
        }
        for h in ["server.lan", "192.0.2.199", "desktop.lan:11434"] {
            assert!(!mgr().with_endpoint(h).is_local(), "{h} should be remote");
        }
    }

    #[test]
    fn a_colon_that_is_not_a_port_is_part_of_the_host() {
        // Guard against splitting an IPv6 literal or a stray colon into a port.
        let m = mgr().with_endpoint("weird:host");
        assert_eq!(m.base_url(), "http://weird:host:11434");
    }
}

/// The manager, reachable without an `AppState`.
///
/// Same reason as `infra::current()`: the agent loops do not carry one, and
/// threading it through two loops for a read-only tool would touch a dozen
/// signatures. Installed once at startup by the code that builds it.
static CURRENT: std::sync::OnceLock<OllamaManager> = std::sync::OnceLock::new();

pub fn install_current(manager: OllamaManager) {
    let _ = CURRENT.set(manager);
}

pub fn current() -> Option<&'static OllamaManager> {
    CURRENT.get()
}

#[cfg(test)]
mod adaptive_tier_tests {
    use super::{CONTEXT_TIERS, adaptive_tiers};

    /// Two workers keep the two largest windows, not the two ends.
    ///
    /// On 2026-10-01 a two-worker fleet on `[4096, 32768]` put 90.6% of its
    /// calls on the top rung and 9.4% on the floor, while 95.6% of all calls
    /// filled under half the window they were given. The floor was not serving
    /// small work, it was too small to serve anything: a five-thousand-token
    /// prompt does not fit 4096 and had nowhere to go but 32768.
    /// The retry clears what it retries, and clears the work.
    ///
    /// It was `min(4096, cap * 2)` until 2026-10-02, which made the floor a
    /// ceiling: a first attempt at 1024 retried at 2048, under the 2879 tokens
    /// the largest `write_file` of that run needed. Two retries in 36 came
    /// back cut a second time, which is a wasted turn each.
    #[test]
    fn a_retry_is_wider_than_what_it_retries() {
        // The case that was failing: 1024 is far too small for a big write,
        // and doubling it still is.
        assert!(super::retry_num_predict(1_024) >= 2_879);

        // Already wide attempts still get a strictly wider retry: a second
        // call at the same cap is the same call and the same truncation.
        for cap in [2_048, 4_096, 8_192] {
            assert!(
                super::retry_num_predict(cap) > cap,
                "a retry at {cap} would repeat itself"
            );
        }

        // And it does not overflow on an absurd cap.
        assert!(super::retry_num_predict(u32::MAX) >= u32::MAX / 2);
    }

    #[test]
    fn two_rungs_are_the_two_largest() {
        assert_eq!(adaptive_tiers(2), vec![16_384, 32_768]);
    }

    /// Each worker added unlocks the next rung down.
    #[test]
    fn a_third_worker_unlocks_the_next_rung_down() {
        assert_eq!(adaptive_tiers(3), vec![8_192, 16_384, 32_768]);
    }

    #[test]
    fn a_fleet_that_can_hold_them_all_keeps_them_all() {
        assert_eq!(adaptive_tiers(4), CONTEXT_TIERS.to_vec());
        // And a fleet that could hold more does not invent rungs.
        assert_eq!(adaptive_tiers(9), CONTEXT_TIERS.to_vec());
    }

    /// One rung is not a ladder: everything above it would fall through to the
    /// model's own maximum, 65536 where the largest rung is 32768 — the
    /// opposite of the saving this is for.
    #[test]
    fn fewer_than_two_is_still_two() {
        assert_eq!(adaptive_tiers(1), vec![16_384, 32_768]);
        assert_eq!(adaptive_tiers(0), vec![16_384, 32_768]);
    }
}

#[cfg(test)]
mod active_tier_tests {
    use super::{CONTEXT_TIERS, context_tiers, minimal_num_ctx, set_context_tiers};

    /// The ladder is process-wide, so this test owns it and puts it back.
    #[test]
    fn narrowing_moves_what_minimal_num_ctx_answers() {
        let _guard = super::tier_test_guard();
        assert_eq!(context_tiers(), CONTEXT_TIERS.to_vec());
        // With four rungs, 5000 tokens land on 8192.
        assert_eq!(minimal_num_ctx(5_000, 65_536), 8_192);

        set_context_tiers(vec![4_096, 32_768]);
        assert_eq!(context_tiers(), vec![4_096, 32_768]);
        // With the middle gone they land on 32768, not on the model maximum.
        assert_eq!(minimal_num_ctx(5_000, 65_536), 32_768);
        // And the floor still serves what fits under it.
        assert_eq!(minimal_num_ctx(1_000, 65_536), 4_096);

        // A single rung is refused, so the ladder is unchanged by it.
        set_context_tiers(vec![8_192]);
        assert_eq!(context_tiers(), vec![4_096, 32_768]);

        set_context_tiers(CONTEXT_TIERS.to_vec());
        assert_eq!(minimal_num_ctx(5_000, 65_536), 8_192);
    }
}

#[cfg(test)]
mod timing_split_tests {
    use super::LlmTiming;

    /// Ollama's `total_duration` includes the load it needed first, so the
    /// model's own work is the difference. Reporting the total as inference
    /// time charged a reload to the model.
    #[test]
    fn inference_is_the_total_without_the_load() {
        let timing = LlmTiming {
            total_duration_ns: 30_000_000_000,
            load_duration_ns: 21_000_000_000,
            ..Default::default()
        };
        assert_eq!(timing.inference_ns(), 9_000_000_000);
    }

    /// A load longer than the total is not a negative inference.
    #[test]
    fn an_inconsistent_pair_does_not_underflow() {
        let timing = LlmTiming {
            total_duration_ns: 1,
            load_duration_ns: 500,
            ..Default::default()
        };
        assert_eq!(timing.inference_ns(), 0);
    }
}

#[cfg(test)]
mod window_cap_tests {
    use super::{
        CONTEXT_TIERS, DEFAULT_CODING_AGENT_MAX_CTX, context_window, minimal_num_ctx,
        set_context_tiers, tier_test_guard,
    };

    /// The cap is what `minimal_num_ctx` falls back to when no rung fits, so it
    /// is a real window that gets loaded — and one outside the ladder, on no
    /// worker's account. On 2026-09-29 tower held `{qwen3.5:9b, 65536}` at
    /// 11.8 GB against 8 GB of dedicated VRAM, every call ran past two minutes,
    /// and eighteen requests queued behind it.
    #[test]
    fn the_fallback_window_is_the_largest_rung_not_twice_it() {
        let _guard = tier_test_guard();
        assert_eq!(DEFAULT_CODING_AGENT_MAX_CTX, 32_768);
        assert_eq!(
            DEFAULT_CODING_AGENT_MAX_CTX,
            *CONTEXT_TIERS.last().expect("a ladder has rungs"),
            "the cap must be a rung, or it is a window nothing accounts for"
        );

        // Over the top rung, with the ladder narrowed as the fleet narrows it.
        set_context_tiers(vec![4_096, 32_768]);
        assert_eq!(
            minimal_num_ctx(40_000, DEFAULT_CODING_AGENT_MAX_CTX),
            32_768
        );
        set_context_tiers(CONTEXT_TIERS.to_vec());
    }

    /// A stored preference must not reopen the hole the constant closed.
    ///
    /// The daemon came up at 65536 on 2026-09-29 after the constant was
    /// lowered to 32768: a `PATCH /config` from some earlier day was still in
    /// `preferences` and restored over it, so the fleet spent the afternoon
    /// loading a window outside the ladder.
    #[test]
    fn a_cap_above_the_ladder_is_clamped_to_it() {
        use super::{MIN_CODING_AGENT_MAX_CTX, coding_agent_max_ctx, set_coding_agent_max_ctx};
        let _guard = tier_test_guard();
        let restore = coding_agent_max_ctx();

        assert_eq!(set_coding_agent_max_ctx(65_536), 32_768);
        assert_eq!(set_coding_agent_max_ctx(131_072), 32_768);
        // Below the top rung is a deliberate choice and is kept.
        assert_eq!(set_coding_agent_max_ctx(8_192), 8_192);
        // Below the floor is refused outright, as it always was.
        assert_eq!(
            set_coding_agent_max_ctx(MIN_CODING_AGENT_MAX_CTX - 1),
            8_192
        );

        set_coding_agent_max_ctx(restore);
    }

    /// The catalogue is not a ceiling: qwen3.5:9b advertises 128000, which no
    /// worker in this fleet can hold. Both chat paths clamp it, and one of
    /// them did not.
    #[test]
    fn the_catalogue_window_is_larger_than_anything_we_will_ask_for() {
        assert!(context_window("qwen3.5:9b") > DEFAULT_CODING_AGENT_MAX_CTX);
        assert_eq!(
            context_window("qwen3.5:9b").min(DEFAULT_CODING_AGENT_MAX_CTX),
            32_768
        );
    }
}

#[cfg(test)]
mod timing_accumulation_tests {
    use super::LlmTiming;

    fn attempt(queue: u64, total: u64, load: u64, eval: u32) -> LlmTiming {
        LlmTiming {
            queue_ns: queue,
            total_duration_ns: total,
            load_duration_ns: load,
            eval_count: eval,
            eval_duration_ns: total - load,
            ..Default::default()
        }
    }

    /// A reply cut at the ceiling is retried, and only the retry was reported:
    /// a TUI line read `finished in 9325ms [queue 0 · load 98 · infer 2176]`,
    /// seven seconds short, because the attempt before it was invisible. The
    /// wall clock covers every attempt, so the split has to as well.
    #[test]
    fn a_retry_carries_the_attempt_before_it() {
        let first = attempt(1_000, 7_000, 100, 512);
        let mut second = attempt(500, 2_300, 98, 640);
        second.accumulate(&first);

        assert_eq!(second.queue_ns, 1_500);
        assert_eq!(second.total_duration_ns, 9_300);
        assert_eq!(second.load_duration_ns, 198);
        assert_eq!(second.eval_count, 1_152);
        assert_eq!(second.inference_ns(), 9_300 - 198);
    }

    /// What describes the answer stays the later attempt's: the window it ran
    /// in, the worker that served it, and whether *it* was cut. Summing those
    /// would describe a call that never happened.
    #[test]
    fn what_describes_the_answer_is_not_summed() {
        let mut second = LlmTiming {
            num_ctx: 32_768,
            endpoint: "desktop".into(),
            truncated: false,
            ..attempt(0, 100, 0, 1)
        };
        second.accumulate(&LlmTiming {
            num_ctx: 4_096,
            endpoint: "tower".into(),
            truncated: true,
            ..attempt(0, 100, 0, 1)
        });
        assert_eq!(second.num_ctx, 32_768);
        assert_eq!(second.endpoint, "desktop");
        assert!(!second.truncated);
    }
}
