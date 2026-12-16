//! Container-side timings, in Prometheus form.
//!
//! Counterpart to `llm::metrics`, registered into the same process-wide
//! default registry. Split from it so "is the agent slow because it thinks or
//! because it builds?" is one query rather than a log correlation. Measured
//! 2026-09-09: it thinks. Container commands were under 1% of wall clock
//! against ~86% waiting on inference, correcting a claim that had stood in
//! CLAUDE.md for months.
//!
//! Labelled by operation, because the aggregate hides everything worth seeing:
//! `run_command` averages 0.2-0.4s across hundreds of `mkdir`s and a handful of
//! `cargo build`s, and only the latter matter to a wall-clock budget.

use prometheus::{
    HistogramOpts, HistogramVec, IntCounterVec, Opts, register_histogram_vec,
    register_int_counter_vec,
};
use std::sync::LazyLock;
use std::time::Instant;

/// Shell commands inside the agent container: `run_command` and the artifact
/// check. Buckets start at 10ms because most calls are trivial, and reach past
/// the 300s in-container command timeout so a killed build is still bucketed.
static EXEC_SECONDS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_container_exec_seconds",
            "Shell commands executed inside the agent container."
        )
        .buckets(vec![0.01, 0.05, 0.25, 1.0, 5.0, 15.0, 60.0, 180.0, 300.0]),
        &["kind"]
    )
    .expect("register alex_container_exec_seconds")
});

/// read_file / write_file / edit_file / find_block, labelled by tool so a
/// pathological one is visible instead of averaged away.
static FILE_TOOL_SECONDS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_file_tool_seconds",
            "File tool calls against the agent container."
        )
        .buckets(vec![0.005, 0.02, 0.1, 0.5, 2.0, 10.0]),
        &["tool"]
    )
    .expect("register alex_file_tool_seconds")
});

/// Every tool call the agent loops execute, by tool and by outcome.
///
/// The latency histograms above answer "how long", and only for the file
/// tools. This answers "how often, and did it work" for all of them — the
/// question the traces made unavoidable on 2026-09-28, when a failing exercise
/// showed 56 repeated tool calls and nothing said how many of either side had
/// returned an error.
///
/// Two outcomes, not the exit code: `-1` and `1` are both the agent not
/// getting what it asked for, and a label that can take any integer makes a
/// series per errno.
static TOOL_CALLS: LazyLock<IntCounterVec> = LazyLock::new(|| {
    register_int_counter_vec!(
        Opts::new(
            "alex_tool_calls_total",
            "Tool calls executed by the agent loops, by tool and outcome."
        ),
        &["tool", "outcome"]
    )
    .expect("register alex_tool_calls_total")
});

/// Where an agent loop's time goes, by what the turn was for.
///
/// `alex_llm_inference_detailed_seconds` says how long an agent's calls take
/// and `alex_file_tool_seconds` how long its tools take, and neither answers
/// the question an operator actually asks: *what is this agent spending its
/// time on?* A turn costs an inference plus the tool that inference asked for,
/// and only the loop knows which tool that was.
///
/// So one observation per tool call, carrying the inference that produced it
/// and its own execution, labelled by agent, model and `kind`. Summed by kind
/// over the total, that is the share of an agent's life spent declaring,
/// finishing, reading or writing.
///
/// `kind` rather than the tool name: there are fifteen tools and four
/// questions. A new binary tool lands in `run` without anyone editing a
/// dashboard, and `declare` and `finish` are their own kinds because what they
/// cost is exactly what the mechanism added in 0.26.72 is being judged on.
static AGENT_TURN_SECONDS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_agent_turn_seconds",
            "Inference plus tool execution for one agent turn, by what the turn was for."
        )
        .buckets(vec![
            0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 300.0
        ]),
        &["agent", "model", "kind"]
    )
    .expect("register alex_agent_turn_seconds")
});

/// What a tool call is for, for the purpose of asking where time goes.
///
/// Unknown names fall in `other` rather than being dropped: a tool nobody
/// classified still spends time, and a category that silently loses it would
/// make the shares add up to less than the whole.
pub fn turn_kind(tool: &str) -> &'static str {
    match tool {
        "declare_task" => "declare",
        "finish_task" => "finish",
        "read_file" | "find_block" | "ls" | "quote" | "vault_search" | "vault_read"
        | "vault_list" => "read",
        "write_file" | "edit_file" | "mkdir" | "chmod" => "write",
        "run_command" | "cargo" | "python" | "python3" | "go" | "gradle" | "git" | "tea"
        | "make" | "cd" => "run",
        "skill_lookup" | "skill_load" => "skill",
        _ => "other",
    }
}

/// Observe one turn: the inference that asked for a tool, plus that tool.
pub fn record_agent_turn(agent: &str, model: &str, tool: &str, seconds: f64) {
    if seconds > 0.0 {
        AGENT_TURN_SECONDS
            .with_label_values(&[agent, model, turn_kind(tool)])
            .observe(seconds);
    }
}

/// Declarations an agent made in a row without anything working in between.
///
/// Observed, not enforced. Measured 2026-10-02 over 55 exercises: the ones
/// that passed declared twice, the ones that timed out declared four times and
/// up to fourteen — `28_rust_api` spent its whole 720s budget that way. Each
/// declaration costs a model turn *and* refills the task budget, so the loop
/// feeds itself and only the exercise timeout ends it.
///
/// Whether to cut a turn short on this is a judgement that wants numbers
/// first, so this counts and nothing acts on it. Bucketed because the shape is
/// the question: two in a row is an agent correcting its own check, which is
/// the mechanism working, and ten is an agent that has lost the thread.
static STERILE_DECLARATIONS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_sterile_declarations",
            "Consecutive declare_task calls with no successful tool call between them."
        )
        .buckets(vec![1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0]),
        &["outcome"]
    )
    .expect("register alex_sterile_declarations")
});

/// Observe one run of declarations that produced nothing.
///
/// `outcome` is what ended the run: `acted` when a tool finally worked,
/// `finished` when the agent completed instead, `abandoned` when the turn
/// ended first. A streak that ends in `acted` is the agent finding its way;
/// one that ends in `abandoned` is the loop this measures.
pub fn record_sterile_declarations(count: u32, outcome: &str) {
    if count > 0 {
        STERILE_DECLARATIONS
            .with_label_values(&[outcome])
            .observe(f64::from(count));
    }
}

/// Reads split by whether the conversation had already asked for exactly this.
///
/// Measured over 18 runs and 1971 reads on 2026-10-04: 810 of them (41%) were
/// a byte-identical repeat of a request already made in the same conversation.
/// It is not a symptom of failure — passes re-read at 39%, timeouts at 45% —
/// it is the normal regime, and at ~6s of inference per call it came to
/// roughly ninety minutes of model time across those runs.
///
/// The existing guard only compares two *consecutive* calls, so it sees
/// nothing as soon as an edit comes between them, which is the common case.
/// Counting first, acting later: this metric exists to size the problem and to
/// tell whether anything done about it works.
static FILE_READS: LazyLock<IntCounterVec> = LazyLock::new(|| {
    register_int_counter_vec!(
        Opts::new(
            "alex_file_reads",
            "read_file calls, split by whether the same request was already made in this conversation."
        ),
        &["agent", "kind"]
    )
    .expect("register alex_file_reads")
});

/// Count one `read_file`. `repeat` means this exact request was already made.
///
/// A ratio rather than a count is what matters, so both halves are counted:
/// `repeat / (first + repeat)` is the number, and neither label alone says
/// anything — an agent that reads more files also repeats more.
pub fn record_file_read(agent: &str, repeat: bool) {
    let kind = if repeat { "repeat" } else { "first" };
    FILE_READS.with_label_values(&[agent, kind]).inc();
}

/// Redirectable tool calls, split by whether the agent asked for a file.
///
/// `output` is offered on the tools that can print a lot — the mechanism is
/// derived from each agent's tool set by `output_redirect_prompt`, so nothing
/// in a prompt row has to teach it. What no row records is whether the agent
/// ever uses it.
///
/// It matters because of where the context goes. Over 18 runs to 2026-10-05,
/// 14375 tool calls emitted ~2.18M tokens of output, and the weight is very
/// unevenly spread: 13% of calls carry 73% of the tokens, while `write_file`
/// answers 1914 times in twenty tokens. Redirecting everything would buy a
/// turn of reading for twenty tokens; redirecting the heavy tail is the whole
/// prize. This says which half the agents are actually taking.
///
/// Only calls that *could* redirect are counted. Counting a `write_file` as
/// "not redirected" would drown the number the question is about.
static OUTPUT_REDIRECTS: LazyLock<IntCounterVec> = LazyLock::new(|| {
    register_int_counter_vec!(
        Opts::new(
            "alex_output_redirects",
            "Calls to a redirectable tool, split by whether the agent passed an output path."
        ),
        &["agent", "tool", "kind"]
    )
    .expect("register alex_output_redirects")
});

/// Count one call to a redirectable tool. `to_file` is whether `output` was set.
pub fn record_output_redirect(agent: &str, tool: &str, to_file: bool) {
    let kind = if to_file { "file" } else { "inline" };
    OUTPUT_REDIRECTS
        .with_label_values(&[agent, tool, kind])
        .inc();
}

/// Count one executed tool call. `exit_code` of 0 is the only success.
pub fn record_tool_call(tool: &str, exit_code: i32) {
    let outcome = if exit_code == 0 { "success" } else { "error" };
    TOOL_CALLS.with_label_values(&[tool, outcome]).inc();
}

/// Docker container and volume create/start/stop/remove. Apart from exec
/// because it is per-conversation overhead, not work the task asked for — and
/// it measured 4% of wall clock, larger than every build and test combined.
static LIFECYCLE_SECONDS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_container_lifecycle_seconds",
            "Docker container and volume lifecycle operations."
        )
        .buckets(vec![0.05, 0.25, 1.0, 3.0, 10.0, 30.0]),
        &["op"]
    )
    .expect("register alex_container_lifecycle_seconds")
});

/// Observes into `histogram{label}` on drop, so an early `?` still counts.
pub struct OpTimer {
    which: Which,
    label: &'static str,
    start: Instant,
}

enum Which {
    Exec,
    FileTool,
    Lifecycle,
}

impl OpTimer {
    pub fn exec(kind: &'static str) -> Self {
        Self {
            which: Which::Exec,
            label: kind,
            start: Instant::now(),
        }
    }
    pub fn file_tool(tool: &'static str) -> Self {
        Self {
            which: Which::FileTool,
            label: tool,
            start: Instant::now(),
        }
    }
    pub fn lifecycle(op: &'static str) -> Self {
        Self {
            which: Which::Lifecycle,
            label: op,
            start: Instant::now(),
        }
    }
}

impl Drop for OpTimer {
    fn drop(&mut self) {
        let secs = self.start.elapsed().as_secs_f64();
        let h = match self.which {
            Which::Exec => &*EXEC_SECONDS,
            Which::FileTool => &*FILE_TOOL_SECONDS,
            Which::Lifecycle => &*LIFECYCLE_SECONDS,
        };
        h.with_label_values(&[self.label]).observe(secs);
    }
}

#[cfg(test)]
mod turn_kind_tests {
    use super::turn_kind;

    /// Four questions, not fifteen tools.
    ///
    /// The dashboard asks what an agent spends its time on, and the answer is
    /// a handful of categories. Keyed this way, a binary tool added to an
    /// agent's row lands in `run` without anyone editing a panel.
    #[test]
    fn a_tool_is_classified_by_what_it_is_for() {
        assert_eq!(turn_kind("declare_task"), "declare");
        assert_eq!(turn_kind("finish_task"), "finish");
        for reading in ["read_file", "find_block", "ls", "quote", "vault_read"] {
            assert_eq!(turn_kind(reading), "read", "{reading}");
        }
        for writing in ["write_file", "edit_file", "mkdir"] {
            assert_eq!(turn_kind(writing), "write", "{writing}");
        }
        for running in ["run_command", "cargo", "go", "gradle", "git"] {
            assert_eq!(turn_kind(running), "run", "{running}");
        }
    }

    /// An unclassified tool still spent time.
    ///
    /// Dropping it would make the shares add up to less than the whole, which
    /// is the one thing a percentage breakdown must not do.
    #[test]
    fn an_unknown_tool_is_other_rather_than_nothing() {
        assert_eq!(turn_kind("some_tool_added_next_year"), "other");
        assert_eq!(turn_kind(""), "other");
    }
}

#[cfg(test)]
mod tool_call_tests {
    use super::record_tool_call;

    fn count(tool: &str, outcome: &str) -> u64 {
        super::TOOL_CALLS.with_label_values(&[tool, outcome]).get()
    }

    /// Two outcomes, not the exit code: -1 and 1 are both the agent not getting
    /// what it asked for, and a label that can take any integer makes a series
    /// per errno.
    #[test]
    fn only_zero_is_a_success() {
        let tool = "metrics_test_tool";
        assert_eq!(count(tool, "success"), 0);
        assert_eq!(count(tool, "error"), 0);

        record_tool_call(tool, 0);
        record_tool_call(tool, 1);
        record_tool_call(tool, -1);

        assert_eq!(count(tool, "success"), 1);
        assert_eq!(count(tool, "error"), 2);
    }
}
