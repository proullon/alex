//! The events of `GET /conversations/:id/events` and `POST /chat/stream`.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatStreamEvent {
    /// An inference request has entered the Ollama scheduling path.
    InferenceQueued {
        agent: String,
        model: String,
        conversation_id: i64,
    },
    /// The request could not immediately obtain a capable GPU slot.
    InferenceBlocked {
        agent: String,
        model: String,
        conversation_id: i64,
        queue_depth: usize,
    },
    /// A GPU slot was acquired and the model request is being sent.
    InferenceStarted {
        agent: String,
        model: String,
        conversation_id: i64,
    },
    /// The model request has returned (successfully or with an error).
    InferenceFinished {
        agent: String,
        model: String,
        conversation_id: i64,
        elapsed_ms: u64,
        success: bool,
        /// The worker that answered, empty when none did.
        ///
        /// A minute-long inference is a question about *where*, and the answer
        /// used to be absent from the one line that reports it. Empty on a
        /// failure because the pool may have tried several workers before
        /// giving up, and naming one of them would be naming the wrong one.
        #[serde(default)]
        endpoint: String,
        /// `elapsed_ms` split into the three things it was hiding.
        ///
        /// A minute can be a queue, a model reload, or a slow model, and they
        /// call for three different fixes — a bigger fleet, a shorter context
        /// ladder, a smaller model. The total said which minute, never which
        /// cause. Zero on a failure, and on a backend that reports no timings.
        #[serde(default)]
        queue_ms: u64,
        #[serde(default)]
        load_ms: u64,
        #[serde(default)]
        inference_ms: u64,
    },
    InferenceModeChanged {
        agent: String,
        requested: String,
        applied: String,
        reason: String,
        conversation_id: i64,
    },
    WorkingDirectoryChanged {
        conversation_id: i64,
        working_dir: Option<String>,
    },
    /// The context was compacted to a window the pool could serve.
    ///
    /// Carries both rungs and both sizes because the question this answers is
    /// whether compacting was worth it: a drop from 16384 to 8192 that costs
    /// 30 messages is a different event from one that costs three, and only
    /// the numbers tell them apart.
    ContextCompacted {
        conversation_id: i64,
        /// The window the prompt was built for.
        from_tier: u32,
        /// The window the pool offered and the request now fits.
        to_tier: u32,
        tokens_before: u32,
        tokens_after: u32,
        removed_messages: u32,
        /// How many summarising inferences paid for it. Zero means the span
        /// left unrecorded, which is a loss worth seeing.
        summaries: u32,
        /// What the compaction itself cost, in wall clock.
        ///
        /// Not free and not always small: the passes that summarise spend an
        /// inference each, so this can be seconds. Reported beside the queue,
        /// the load and the model so the fourth cost of a turn is not the one
        /// nobody measures.
        #[serde(default)]
        elapsed_ms: u64,
    },
    /// Someone asked for this turn to stop.
    ///
    /// Emitted when the cancellation is signalled, not when the loop notices
    /// it: the loop finishes the inference it is in first, which can be
    /// several seconds, and a person who pressed a key needs to know it
    /// registered before then.
    TurnCancelled {
        conversation_id: i64,
        /// What asked for it: `user` or `shutdown`.
        source: String,
    },
    /// The pool refused a window, and no compaction could reach the one it
    /// offered. The turn dies here, before the model is ever asked.
    ///
    /// An event and not only a log line because this is the single condition
    /// that kills a turn without any agent doing anything wrong: the 2026-09-29
    /// 10h58 run lost 94 turns to it, and every one of them showed up in the
    /// report as an exercise that failed with one LLM call and no explanation.
    /// The client is the only place that can say "nothing was attempted".
    ContextTierUnreachable {
        conversation_id: i64,
        /// The window the prompt was built for.
        requested: u32,
        /// The largest window the pool could still serve. Everything between
        /// the two is banned or missing from the ladder.
        offered: u32,
        /// Why compaction could not bridge the gap.
        reason: String,
    },
    /// A file changed, and how.
    ///
    /// Carried as an event as well as in the conversation because a client
    /// wants to show a change as it lands, not only when the turn ends. `diff`
    /// is absent when it could not be stated honestly -- the envelope did not
    /// hold the replaced lines -- which is different from an edit that changed
    /// nothing, and a client should not draw an empty diff for it.
    FileEdited {
        conversation_id: i64,
        agent: String,
        path: String,
        sha_after: String,
        diff: Option<String>,
    },
    Classification {
        delegate: bool,
        elapsed_ms: f64,
        /// Whether a classifier actually ran.
        ///
        /// Three paths reach this event without asking a model: an agent whose
        /// tools are all daemon-side, the `do:` prefix, and any non-Ollama
        /// backend. They emitted `delegate: true, elapsed_ms: 0.0` and a client
        /// printed "Classification: YES" for a decision nobody took — the
        /// daemon claiming a step it had just logged itself skipping.
        ///
        /// Always written by the daemon; read with a default of true so an
        /// older daemon, which never skipped the step, still parses.
        #[serde(default = "default_true")]
        ran: bool,
    },
    AgentStart {
        model: String,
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
    CompletionCheck {
        complete: bool,
        reason: String,
    },
    ArtifactCheck {
        command: String,
        exit_code: i32,
        passed: bool,
    },
    /// An agent said what it is working on and what will prove it.
    ///
    /// `baseline_passed` is the check run at declaration time: true means it
    /// was already green, which is worth seeing — a check that cannot fail
    /// proves nothing, and that is only visible here, before the work.
    TaskDeclared {
        title: String,
        check: String,
        /// What the output must contain, when the agent said so. `None` means
        /// the exit code decides.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expected: Option<String>,
        baseline_passed: bool,
    },
    /// The declared check now passes, so that task is done.
    TaskProven {
        title: String,
        check: String,
    },
    Synthesis,
    PlannerStart,
    PlanStep {
        step: usize,
        description: String,
    },
    PlanStepComplete {
        step: usize,
        elapsed_ms: f64,
    },
    Reply {
        content: String,
        conversation_id: i64,
        elapsed_ms: u64,
    },
    /// Greeting synthesised for a new subscriber, naming who is hosting the
    /// conversation. Not broadcast: it is prepended to that subscriber's own
    /// stream, so it appears exactly once when a panel opens rather than
    /// notifying existing watchers every time a client reconnects.
    ///
    /// It doubles as proof the stream is live — otherwise a panel that shows
    /// nothing is indistinguishable from one that never connected.
    Joined {
        agent: String,
        message: String,
    },
    LlmCall {
        role: String,
        prompt_tokens: u32,
        completion_tokens: u32,
        elapsed_ms: f64,
    },
    BudgetExhausted {
        llm_steps_used: usize,
        tool_calls_used: usize,
        /// Which ceiling actually bound: `llm_steps`, `tool_calls`, or `both`.
        ///
        /// The two are tested in one condition, so every exhaustion came out
        /// as one undifferentiated line and the number worth arguing about was
        /// not in it. Over 2026-10-13 all 41 exhaustions went through that
        /// condition and none of them said whether 12 steps or 36 tool calls
        /// was the wall.
        limit: String,
    },
    Error {
        message: String,
    },
    /// An agent decided it had nothing useful to add this round.
    Passed {
        agent: String,
    },
    /// Which agents are busy answering right now, whenever the set changes.
    ///
    /// Sent with an empty list when the last one finishes, so a client can show
    /// "command, literary are thinking" and clear it without a timeout.
    Thinking {
        conversation_id: i64,
        agents: Vec<String>,
    },
    /// A message was persisted. Emitted for the human's own message too, so a
    /// client can post and let the stream be the single source of what the
    /// conversation contains, rather than reconciling an optimistic local echo
    /// against a reply that arrives by a different route.
    Message {
        id: i64,
        conversation_id: i64,
        role: String,
        content: String,
        /// Who wrote it: an agent's name, or `null` for the human.
        agent: Option<String>,
    },
    /// An event this build does not know, from a daemon newer than the client.
    ///
    /// Never sent. It is what lets a client keep reading a stream after the
    /// daemon grows a new event, instead of failing on the first one.
    #[serde(other)]
    Unknown,
}

fn default_true() -> bool {
    true
}
