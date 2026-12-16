//! Inference-side timings, in Prometheus form.
//!
//! Registered into the process-wide default registry, so `alexd` can serve them
//! at `/metrics` without the crates knowing about each other. No Prometheus
//! server is needed to read them — the text format is curl-readable — but the
//! endpoint is scrapeable the day the dormant collector on server is woken up.
//!
//! **Histograms, not means.** The first version of this module exposed a mean
//! per phase, which is the wrong statistic and nearly repeated the mistake it
//! was written to correct: `run_command` averages 0.2-0.4s, an average that
//! blends `mkdir` with `cargo build` and hides the tail entirely. Since almost
//! every failed exercise dies at the wall clock, the tail *is* the question.

use prometheus::{
    Histogram, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, IntGauge, Opts,
    register_histogram, register_histogram_vec, register_int_counter, register_int_counter_vec,
    register_int_gauge,
};
use std::sync::LazyLock;
use std::time::Instant;

/// Inference latency. Buckets span the observed range: a 1.7B chat reply lands
/// near 0.5s, a devstral agent step runs tens of seconds, and a step that hits
/// the retry path can pass 100s. The top bucket sits above the 720s exercise
/// wall so a run that died there is still bucketed rather than lost in +Inf.
static LLM_SECONDS: LazyLock<Histogram> = LazyLock::new(|| {
    register_histogram!(
        HistogramOpts::new(
            "alex_llm_inference_seconds",
            "Time blocked on an Ollama inference call, including retries."
        )
        .buckets(vec![
            0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 720.0,
        ])
    )
    .expect("register alex_llm_inference_seconds")
});

/// Model pulls, kept apart from inference: a first-use pull is minutes and
/// would otherwise read as the model being slow to think.
static MODEL_PULL_SECONDS: LazyLock<Histogram> = LazyLock::new(|| {
    register_histogram!(
        HistogramOpts::new(
            "alex_model_pull_seconds",
            "Time spent pulling a model into Ollama."
        )
        .buckets(vec![1.0, 5.0, 15.0, 60.0, 180.0, 600.0])
    )
    .expect("register alex_model_pull_seconds")
});

/// Inference latency split by model **and by the worker that served it**, so a
/// swap-heavy configuration is visible as one model's distribution shifting
/// rather than as a single blurred curve.
///
/// The endpoint label is what makes a placement question answerable. Running
/// the suite at concurrency 2 made it 34% slower in wall clock even with three
/// workers configured, and the obvious suspect is that placement gates on
/// weights, so the exercises queue on the few endpoints that can hold the
/// model. Without this label that stays a hypothesis: `count` per endpoint says
/// who actually served, and the distribution says whether it was queuing.
///
/// One endpoint is one GPU in this deployment, but `host:port` is what the code
/// knows and what distinguishes two daemons on one machine, so it is the
/// endpoint that is labelled rather than a card.
static LLM_BY_MODEL: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_inference_by_model_seconds",
            "Inference latency, labelled by model and by the endpoint that served it."
        )
        .buckets(vec![0.5, 2.0, 5.0, 15.0, 40.0, 120.0, 720.0]),
        &["model", "endpoint"]
    )
    .expect("register alex_llm_inference_by_model_seconds")
});

/// Inference latency split four ways: model, endpoint, window, and how much
/// the call was allowed to say.
///
/// **Why a fourth and a fifth label when two already exist.** The existing
/// `alex_llm_inference_by_model_seconds` answers "which worker served this
/// model, and how fast" — it is cheap and it stays. It cannot answer why two
/// calls to the same model on the same worker differ by an order of magnitude,
/// and the two knobs that explain it are the window it was given and the
/// number of tokens it was allowed to produce. A 32768-token window costs
/// prompt processing a 4096 one does not; `num_predict: 8` for the gate and
/// `num_predict: 4096` for a synthesis are not the same workload wearing the
/// same model name.
///
/// **Quantiles come from the buckets, so the buckets are the precision.**
/// `prometheus` 0.14 has no Summary — the Rust client dropped them — so p50,
/// p95 and p99 are `histogram_quantile` over these boundaries and no finer
/// than they are. Twelve of them, crowded between 1s and 64s where agent steps
/// actually live, so p95 and p99 land on a boundary rather than being
/// interpolated across a gap of hundreds of seconds. The top one sits above
/// the 720s exercise wall so a call that died there is bucketed rather than
/// lost in +Inf.
///
/// **On cardinality.** The product of the labels looks alarming — models times
/// endpoints times windows times prediction caps — but a `HistogramVec`
/// materialises a child only when it is first observed, so the series that
/// exist are the combinations that happened. In this deployment that is a few
/// dozen, not the product.
static LLM_DETAILED: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_inference_detailed_seconds",
            "Inference latency by agent, model, endpoint, num_ctx and num_predict."
        )
        .buckets(vec![
            0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 300.0, 720.0,
        ]),
        &["agent", "model", "endpoint", "num_ctx", "num_predict"]
    )
    .expect("register alex_llm_inference_detailed_seconds")
});

static CHAT_TOTAL_MS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_chat_total_ms",
            "Ollama chat total duration in milliseconds."
        )
        .buckets(vec![
            100.0, 500.0, 1_000.0, 2_500.0, 5_000.0, 10_000.0, 30_000.0, 60_000.0, 120_000.0,
            300_000.0, 600_000.0, 900_000.0
        ]),
        &["model", "endpoint"]
    )
    .expect("register alex_llm_chat_total_ms")
});

static CHAT_EVAL_MS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_chat_eval_ms",
            "Ollama generation evaluation duration in milliseconds."
        )
        .buckets(vec![
            100.0, 500.0, 1_000.0, 2_500.0, 5_000.0, 10_000.0, 30_000.0, 60_000.0, 120_000.0,
            300_000.0, 600_000.0, 900_000.0
        ]),
        &["model", "endpoint"]
    )
    .expect("register alex_llm_chat_eval_ms")
});

static CHAT_TOKENS_PER_SEC: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_chat_tokens_per_second",
            "Ollama output token rate."
        )
        .buckets(vec![0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0]),
        &["model", "endpoint"]
    )
    .expect("register alex_llm_chat_tokens_per_second")
});

static CHAT_COMPLETION_TOKENS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_chat_completion_tokens",
            "Number of tokens generated by an Ollama chat inference."
        )
        .buckets(vec![
            1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0,
            8192.0
        ]),
        &["model", "endpoint"]
    )
    .expect("register alex_llm_chat_completion_tokens")
});

static CHAT_COMPLETION_AT_PREDICT: LazyLock<IntCounterVec> = LazyLock::new(|| {
    register_int_counter_vec!(
        Opts::new(
            "alex_llm_completion_at_predict_total",
            "Chat completions whose generated token count reached num_predict."
        ),
        &["model", "endpoint", "num_predict"]
    )
    .expect("register alex_llm_completion_at_predict_total")
});

/// Time Ollama spent getting the model resident, per call.
///
/// Ollama reports `load_duration` beside the prompt and eval durations, and
/// this daemon has been parsing it into `LlmTiming` and throwing it away.
/// It is the cost of a swap: near zero when the model is already resident,
/// seconds when it had to be brought back because something else evicted it.
///
/// Buckets are fine at the bottom because "already loaded" has to be
/// distinguishable from "reloaded quickly", and that is the difference the
/// residency policy turns on.
static MODEL_LOAD_SECONDS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_model_load_seconds",
            "Ollama load_duration per call: time spent making the model resident."
        )
        .buckets(vec![
            0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 60.0
        ]),
        &["model", "endpoint"]
    )
    .expect("register alex_llm_model_load_seconds")
});

/// What share of a call went into loading rather than answering.
///
/// The ratio and not just the duration: two seconds of load is nothing on a
/// two-minute generation and is the whole story on a three-second one. This is
/// the number that says whether swapping is worth its price.
static MODEL_LOAD_SHARE: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_model_load_share",
            "Fraction of total call duration spent loading the model."
        )
        .buckets(vec![0.001, 0.01, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 0.9, 1.0]),
        &["model", "endpoint"]
    )
    .expect("register alex_llm_model_load_share")
});

/// Calls that paid a load at all, split by whether it was a real swap.
static MODEL_LOADS_TOTAL: LazyLock<prometheus::IntCounterVec> = LazyLock::new(|| {
    register_int_counter_vec!(
        Opts::new(
            "alex_llm_model_loads_total",
            "Calls by whether the model had to be loaded: resident, warm or swapped."
        ),
        &["model", "endpoint", "kind"]
    )
    .expect("register alex_llm_model_loads_total")
});

static PREDICTED_INFERENCE_SECONDS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_predicted_inference_seconds",
            "Predicted inference duration, labelled by model and endpoint."
        )
        .buckets(vec![
            0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 720.0
        ]),
        &["model", "endpoint"]
    )
    .expect("register alex_llm_predicted_inference_seconds")
});

static INFERENCE_PREDICTION_ERROR_SECONDS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_inference_prediction_error_seconds",
            "Absolute error between predicted and effective inference duration."
        )
        .buckets(vec![
            0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 720.0
        ]),
        &["model", "endpoint"]
    )
    .expect("register alex_llm_inference_prediction_error_seconds")
});

tokio::task_local! {
    /// Which agent the inferences in this scope belong to.
    ///
    /// **A task-local rather than a parameter, and the trade is worth naming.**
    /// The agent is an `alexd` concept and this crate knows nothing about it,
    /// so the name has to travel. Threading it would mean a parameter on
    /// `chat`, `chat_with_tools` and every helper between the agent loop and
    /// them — eighteen call sites, most of which pass no options at all — and
    /// each one an opportunity to forget.
    ///
    /// The scope is opened at the two agent loops and the gate, which is where
    /// every inference an agent causes begins. What that buys is that a new
    /// call added inside a loop is labelled without anyone remembering to do
    /// it; what it costs is that a call made from a task spawned out of the
    /// scope is not.
    ///
    /// Which is why the fallback is `unattributed` and not an empty string: a
    /// call whose agent was lost shows up as its own series and can be counted.
    /// A silent blank would read as "no agent involved", and those two are not
    /// the same fact.
    static CURRENT_AGENT: String;
}

/// Run `f` with every inference inside it labelled as `agent`.
pub async fn with_agent<F, T>(agent: &str, f: F) -> T
where
    F: std::future::Future<Output = T>,
{
    CURRENT_AGENT.scope(agent.to_string(), f).await
}

pub fn current_agent() -> String {
    CURRENT_AGENT
        .try_with(|a| a.clone())
        .unwrap_or_else(|_| "unattributed".to_string())
}

tokio::task_local! {
    /// The conversation an inference belongs to.
    ///
    /// Deliberately **not** a metrics label — conversation ids are unbounded
    /// and would mint a new Prometheus series per chat. It exists so the
    /// context log can carry it, which is what turns a pile of prompts into
    /// replayable trajectories: the same exchange at 5, then 12, then 47
    /// messages is the shape a compaction test is made of, and without this
    /// the records cannot be ordered or grouped at all.
    static CURRENT_CONVERSATION: i64;
}

/// Run `f` with every inference inside it tagged with `conversation_id`.
///
/// Set high — at the top of a turn — because it costs nothing to carry and
/// the helpers that compact, plan and gate all run underneath.
pub async fn with_conversation<F, T>(conversation_id: i64, f: F) -> T
where
    F: std::future::Future<Output = T>,
{
    CURRENT_CONVERSATION.scope(conversation_id, f).await
}

pub fn current_conversation() -> Option<i64> {
    CURRENT_CONVERSATION.try_with(|c| *c).ok()
}

/// A process-wide ordinal for each inference, in call order.
///
/// Timestamps are not enough to order the corpus: several agents run
/// concurrently and journald granularity puts calls in the same millisecond.
/// The sequence is what says which prompt came before which.
pub fn next_call_seq() -> u64 {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// A power-of-two floor, as a label.
///
/// One function for both `num_ctx` and `num_predict` because it is **exact**
/// for every value this system actually uses: the window tiers are 4096, 8192,
/// 16384 and 32768, and the prediction caps in use are 8, 1024 and 4096 — all
/// powers of two, all landing on themselves. Anything else, a model's own
/// maximum or a caller-supplied cap, falls to the power of two below it
/// instead of minting a label value of its own.
///
/// Bucketing rather than passing the raw number is the whole point: a label
/// whose values are unbounded turns one series into as many as there are
/// distinct integers, and the series that splits when someone changes a
/// constant is worse than no series.
fn pow2_label(value: u32) -> String {
    if value == 0 {
        // Absent, not zero: `num_predict` unset means "no cap asked for", and
        // calling that 0 would read as "asked for nothing".
        return "unset".to_string();
    }
    let floor = 1u32 << (31 - value.leading_zeros());
    floor.to_string()
}

/// Configured name for each worker URL, so a call that reaches the metrics
/// without its endpoint name is still attributed to the right machine.
///
/// The pool names every call it places, and yet on 2026-09-28 desktop appeared
/// under two labels at once -- `desktop` and `127.0.0.1:11434`, its own URL --
/// splitting its counters in half and making it look like a fourth worker
/// twice as fast as itself. Twenty calls, all from one agent, and no path in
/// the crate that omits the name was ever found. This registry makes that
/// class of bug harmless rather than requiring it to be located: whatever
/// spelling arrives, the machine is the same machine.
static ENDPOINT_NAMES: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<String, String>>,
> = std::sync::OnceLock::new();

fn endpoint_names() -> &'static std::sync::RwLock<std::collections::HashMap<String, String>> {
    ENDPOINT_NAMES.get_or_init(Default::default)
}

/// Tell the metrics which name a worker URL belongs to. Called once per
/// endpoint when the pool is built.
///
/// **Process-wide, and `OllamaPool::new` calls it.** One daemon has one pool,
/// so that is harmless in production and a hazard in tests: any test that
/// builds a pool repaints the registry for every other. Tests that assert on
/// `endpoint_label` use addresses from the documentation range (203.0.113.0/24,
/// RFC 5737) so no fixture can claim them.
pub fn register_endpoint(base_url: &str, name: &str) {
    let name = name.trim();
    if name.is_empty() {
        return;
    }
    if let Ok(mut map) = endpoint_names().write() {
        map.insert(host_port_of(base_url), name.to_string());
    }
}

/// The configured name for whatever spelling this is, or the spelling itself.
///
/// Passing a name through unchanged matters as much as resolving a URL: a
/// worker called `desktop` must not come back as `desktop:11434` because it looked
/// like a bare host.
pub fn resolve_endpoint(name_or_url: &str) -> String {
    let host_port = host_port_of(name_or_url);
    endpoint_names()
        .read()
        .ok()
        .and_then(|map| map.get(&host_port).cloned())
        .unwrap_or_else(|| name_or_url.to_string())
}

/// `host:port` from however the endpoint was spelled.
///
/// The three spellings `with_endpoint` accepts — host, host:port, full URL —
/// would otherwise become three label values for one machine, and a series
/// that splits when someone rewrites a config is worse than no series.
fn endpoint_label(base_url: &str) -> String {
    let host_port = host_port_of(base_url);
    endpoint_names()
        .read()
        .ok()
        .and_then(|map| map.get(&host_port).cloned())
        .unwrap_or(host_port)
}

fn host_port_of(base_url: &str) -> String {
    let rest = base_url
        .strip_prefix("http://")
        .or_else(|| base_url.strip_prefix("https://"))
        .unwrap_or(base_url);
    let host_port = rest.split('/').next().unwrap_or(rest);
    if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:11434")
    }
}

/// How full the prompt was in the window it was given.
///
/// **The series that would have caught the sizing bug.** Until 2026-09-19 the
/// window was chosen from the message bytes alone, ignoring the tool
/// definitions that go to the model on every call, so calls ran with a prompt
/// within ten tokens of a 4096 ceiling while `num_predict` asked for 1024 —
/// and Ollama made that room by dropping the oldest messages, silently. There
/// was no number anywhere that said so; it took reading a trace by hand.
///
/// Buckets crowd the top because that is the only part that matters. The
/// difference between 10% and 40% full is nothing; the difference between 90%
/// and 99% is whether the conversation is being truncated.
///
/// Labelled by model, because the window is chosen per model and a single
/// blurred curve would hide one model pinned at the ceiling behind four that
/// are not.
static PROMPT_FILL: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_prompt_fill_ratio",
            "Prompt tokens as a fraction of the num_ctx the call was given."
        )
        .buckets(vec![0.25, 0.5, 0.75, 0.85, 0.9, 0.95, 0.98, 1.0]),
        &["model"]
    )
    .expect("register alex_llm_prompt_fill_ratio")
});

/// The window actually sent, which is not the configured cap.
///
/// `coding_agent_max_ctx` is a ceiling; `minimal_num_ctx` picks a tier under
/// it per call. Watching the cap tells you nothing about what the calls got —
/// the whole bug was a cap of 65536 and calls at 4096. Keep the histogram
/// range wider than the current cap so raising it does not silently clamp the
/// dashboard at the old maximum.
static NUM_CTX: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_num_ctx_tokens",
            "The num_ctx actually sent with each call."
        )
        .buckets(vec![
            2048.0, 4096.0, 8192.0, 16384.0, 32768.0, 65536.0, 131072.0,
        ]),
        &["model"]
    )
    .expect("register alex_llm_num_ctx_tokens")
});

/// Replies cut short because they reached `num_predict`.
///
/// **The series that says whether the cap is set right.** A cut reply is not a
/// degraded reply: a tool call missing its closing brace fails to parse and
/// the whole turn is rejected with nothing executed, which reads in the logs
/// as the model refusing to act rather than as a budget being too small. It
/// took reading a trace by hand to find it the first time, on 2026-09-19.
///
/// Labelled by `cap` as well as by model, because the two caps answer
/// different questions. `cap="1024"` counts how often the cheap first attempt
/// is too small, which is what decides whether the default should move.
/// `cap="4096"` counts the retries that were cut too, which is the only sign
/// that the wider cap is also wrong — and those turns still fail.
static TRUNCATED: LazyLock<IntCounterVec> = LazyLock::new(|| {
    register_int_counter_vec!(
        Opts::new(
            "alex_llm_truncated_total",
            "Replies that stopped because they hit num_predict, by model and cap."
        ),
        &["model", "cap"]
    )
    .expect("register alex_llm_truncated_total")
});

/// Tool calls the model wrote as something Ollama could not parse.
///
/// Ollama answers HTTP 500 "failed to parse JSON" when the model's tool call
/// is not JSON, and the client asks again with the tools before it gives up
/// and asks without them. `outcome="retried"` counts the first kind of
/// answer, `outcome="fallback"` the second -- a turn where three attempts in
/// a row came back broken, which is no longer a sampling accident. Measured
/// over one fourteen-exercise moulinette on 2026-10-04: 104 retries, 20
/// fallbacks, with nothing to say which agent paid for them. Hence the agent
/// label: the web agent sat at a third of its calls where the roster sat at
/// 4%, and that was found by grepping a journal.
///
/// The denominator for a ratio is `alex_llm_inference_detailed_seconds_count`
/// by agent, which counts every call the same way.
static MALFORMED_TOOL_CALLS: LazyLock<IntCounterVec> = LazyLock::new(|| {
    register_int_counter_vec!(
        Opts::new(
            "alex_llm_malformed_tool_call_total",
            "Tool calls Ollama rejected as malformed JSON, by agent, model and what the client did next (retried, fallback)."
        ),
        &["agent", "model", "outcome"]
    )
    .expect("register alex_llm_malformed_tool_call_total")
});

/// One malformed tool call, and what was done about it. `outcome` is
/// `"retried"` or `"fallback"`; the agent is the one the task is running for.
pub fn record_malformed_tool_call(model: &str, outcome: &str) {
    MALFORMED_TOOL_CALLS
        .with_label_values(&[&current_agent(), model, outcome])
        .inc();
}

/// Inferences waiting for a free slot in the endpoint pool.
static INFERENCE_QUEUE: LazyLock<IntGauge> = LazyLock::new(|| {
    register_int_gauge!(
        "alex_llm_inference_queue",
        "Number of inference requests waiting for a free Ollama pool slot."
    )
    .expect("register alex_llm_inference_queue")
});

static INFERENCE_QUEUE_ENTER: LazyLock<IntCounter> = LazyLock::new(|| {
    register_int_counter!(
        "alex_llm_inference_queue_enter_total",
        "Requests that entered the Ollama inference wait queue."
    )
    .expect("register alex_llm_inference_queue_enter_total")
});

static INFERENCE_QUEUE_LEAVE: LazyLock<IntCounter> = LazyLock::new(|| {
    register_int_counter!(
        "alex_llm_inference_queue_leave_total",
        "Requests that left the Ollama inference wait queue."
    )
    .expect("register alex_llm_inference_queue_leave_total")
});

static INFERENCE_QUEUE_CANCEL: LazyLock<IntCounter> = LazyLock::new(|| {
    register_int_counter!(
        "alex_llm_inference_queue_cancel_total",
        "Queued requests cancelled before acquiring an Ollama slot."
    )
    .expect("register alex_llm_inference_queue_cancel_total")
});

/// Inference requests currently holding a pool slot.
static INFERENCE_IN_FLIGHT: LazyLock<IntGauge> = LazyLock::new(|| {
    register_int_gauge!(
        "alex_llm_inference_in_flight",
        "Number of inference requests currently running in the Ollama pool."
    )
    .expect("register alex_llm_inference_in_flight")
});

/// Publish the current pool-wide queue depth.
pub fn set_inference_queue(depth: usize) {
    INFERENCE_QUEUE.set(depth as i64);
}

pub fn record_inference_queue_enter() {
    INFERENCE_QUEUE_ENTER.inc();
}

pub fn record_inference_queue_leave() {
    INFERENCE_QUEUE_LEAVE.inc();
}

pub fn record_inference_queue_cancel() {
    INFERENCE_QUEUE_CANCEL.inc();
}

/// Publish the current number of active inferences.
pub fn set_inference_in_flight(count: usize) {
    INFERENCE_IN_FLIGHT.set(count as i64);
}

pub fn record_chat_timing(
    model: &str,
    endpoint: Option<&str>,
    total_ms: f64,
    eval_ms: f64,
    tokens_per_second: f64,
) {
    // Not "127.0.0.1:11434", which is what this defaulted to: a call that
    // arrives without an endpoint is not evidence that it went to localhost,
    // and on a box where a configured worker *is* localhost the default filed
    // it under that worker's series.
    let endpoint = endpoint
        .filter(|name| !name.trim().is_empty())
        .unwrap_or("unnamed");
    let endpoint = resolve_endpoint(endpoint);
    CHAT_TOTAL_MS
        .with_label_values(&[model, &endpoint])
        .observe(total_ms);
    CHAT_EVAL_MS
        .with_label_values(&[model, &endpoint])
        .observe(eval_ms);
    if tokens_per_second.is_finite() && tokens_per_second > 0.0 {
        CHAT_TOKENS_PER_SEC
            .with_label_values(&[model, &endpoint])
            .observe(tokens_per_second);
    }
}

/// How a call's load time reads: already there, paged in, or swapped back.
///
/// Split out so the thresholds can be argued with. 50ms is where Ollama's
/// answer stops being "nothing happened" and becomes a measurable page-in; one
/// second is where, on a single GPU, something else had to be evicted to make
/// room -- and that something pays the same price to return.
pub fn load_kind(load_seconds: f64) -> &'static str {
    if load_seconds < 0.05 {
        "resident"
    } else if load_seconds < 1.0 {
        "warm"
    } else {
        "swapped"
    }
}

/// Record what a call spent making its model resident.
///
/// `load_ns` is Ollama's own `load_duration`; `total_ns` its `total_duration`.
/// The split into three kinds is where the residency question gets answered:
///
/// - `resident`: under 50ms, the model was already there and nothing was paid;
/// - `warm`: under a second, a page-in rather than a load from disk;
/// - `swapped`: a second or more, which on one GPU means something else was
///   evicted to make room, and that something will pay to come back.
///
/// Counting the three separately matters because an average hides them: a
/// hundred resident calls and one ten-second swap average to a tenth of a
/// second, which looks like nothing and is not.
/// Time a request spent waiting for a GPU slot, before anything was sent.
///
/// Split from the inference histogram because the two say different things: a
/// queue that grows means the fleet is too small for the concurrency, while a
/// slow inference means the model or the card is. One wall-clock figure could
/// not tell them apart, and the pool's other queue metrics count depth rather
/// than duration.
static QUEUE_SECONDS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_llm_queue_seconds",
            "Wait for an inference slot, before the request is sent."
        )
        .buckets(vec![0.001, 0.01, 0.1, 0.5, 2.0, 5.0, 15.0, 60.0]),
        &["model", "endpoint"]
    )
    .expect("register alex_llm_queue_seconds")
});

/// What compacting a context cost, and whether it paid an inference for it.
///
/// The fourth cost of a turn, beside the queue, the load and the model. Not
/// small: the passes that summarise spend an inference each, so a compaction
/// can be seconds. Labelled by whether it summarised, because a compaction
/// that only dropped messages and one that paid for summaries are two
/// different prices for the same word.
static COMPACTION_SECONDS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        HistogramOpts::new(
            "alex_context_compaction_seconds",
            "Compacting a context to fit a smaller window."
        )
        .buckets(vec![0.01, 0.1, 0.5, 2.0, 5.0, 15.0, 60.0]),
        &["summarised"]
    )
    .expect("register alex_context_compaction_seconds")
});

/// Observe one compaction. `summaries` is how many inferences it paid for.
pub fn record_compaction(summaries: u32, elapsed: std::time::Duration) {
    let label = if summaries > 0 { "yes" } else { "no" };
    COMPACTION_SECONDS
        .with_label_values(&[label])
        .observe(elapsed.as_secs_f64());
}

/// Observe one wait for a slot.
pub fn record_queue_wait(model: &str, endpoint: &str, waited: std::time::Duration) {
    QUEUE_SECONDS
        .with_label_values(&[model, &resolve_endpoint(endpoint)])
        .observe(waited.as_secs_f64());
}

pub fn record_model_load(model: &str, endpoint: Option<&str>, load_ns: u64, total_ns: u64) {
    let endpoint = endpoint
        .filter(|name| !name.trim().is_empty())
        .unwrap_or("127.0.0.1:11434");
    let endpoint = if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
        endpoint_label(endpoint)
    } else {
        endpoint.to_string()
    };
    let load_seconds = load_ns as f64 / 1e9;
    MODEL_LOAD_SECONDS
        .with_label_values(&[model, &endpoint])
        .observe(load_seconds);

    // Only when there is a total to divide by: Ollama reports zero for a call
    // that failed before it ran, and a share of zero over zero is not "no
    // load", it is "no answer".
    if total_ns > 0 {
        let share = (load_ns as f64 / total_ns as f64).clamp(0.0, 1.0);
        MODEL_LOAD_SHARE
            .with_label_values(&[model, &endpoint])
            .observe(share);
    }

    let kind = load_kind(load_seconds);
    if kind == "swapped" {
        observe_cold_load(&endpoint, load_seconds);
    }

    MODEL_LOADS_TOTAL
        .with_label_values(&[model, &endpoint, kind])
        .inc();
}

/// What a cold load costs on each worker, smoothed.
///
/// Prometheus holds the distribution, but a placement decision cannot query
/// Prometheus: it needs the number in the same microsecond it is ranking
/// workers. So the swapped loads are folded into an EWMA here as they are
/// recorded.
///
/// Per endpoint, because it is not one number. Measured 2026-09-30 on a run in
/// flight: 3.5s on desktop, 16 GB and the weights close at hand, against 7.1s on
/// tower, whose 8 GB means really re-reading them. A pool that used a single
/// average would be wrong about both.
static COLD_LOAD_SECONDS: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<String, f64>>,
> = std::sync::OnceLock::new();

/// Weight of the newest sample. Slow enough that one unlucky load does not
/// move the decision, fast enough to follow a worker whose neighbours changed.
const COLD_LOAD_SMOOTHING: f64 = 0.25;

fn cold_loads() -> &'static std::sync::RwLock<std::collections::HashMap<String, f64>> {
    COLD_LOAD_SECONDS.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

fn observe_cold_load(endpoint: &str, seconds: f64) {
    if let Ok(mut map) = cold_loads().write() {
        map.entry(endpoint.to_string())
            .and_modify(|current| {
                *current = *current * (1.0 - COLD_LOAD_SMOOTHING) + seconds * COLD_LOAD_SMOOTHING
            })
            .or_insert(seconds);
    }
}

/// What a cold load is expected to cost on `endpoint`, once one has been seen.
///
/// `None` until then, and a caller must treat that as "unknown" rather than
/// "free": a worker nobody has yet had to swap is not a worker that swaps
/// cheaply, it is one that has not been asked.
pub fn cold_load_seconds(endpoint: &str) -> Option<f64> {
    let name = resolve_endpoint(endpoint);
    cold_loads().read().ok()?.get(&name).copied()
}

/// What an inference costs on each worker, smoothed the same way.
///
/// The counterpart of [`cold_load_seconds`], and it exists for the same
/// reason: the placement decision compares the two, and a comparison against a
/// constant is a comparison against whatever the fleet looked like the day the
/// constant was written.
///
/// **Keyed by `(endpoint, num_ctx)`, not by endpoint.** A worker is not one
/// speed: desktop serves qwen3.5:9b at 4096 in 3.2s and at 32768 in 20.0s, while
/// tower serves the same 32768 in 4.3s. One average per worker hides exactly
/// the difference the ladder exists to exploit, and `tier_capacity` was left
/// ranking workers by VRAM for want of anything better -- which handed the
/// large window to the 16 GB card that is slowest at it.
static INFERENCE_SECONDS_EWMA: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<(String, u32), f64>>,
> = std::sync::OnceLock::new();

fn inference_ewma() -> &'static std::sync::RwLock<std::collections::HashMap<(String, u32), f64>> {
    INFERENCE_SECONDS_EWMA.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

fn observe_inference(endpoint: &str, num_ctx: u32, seconds: f64) {
    if seconds <= 0.0 {
        return;
    }
    if let Ok(mut map) = inference_ewma().write() {
        map.entry((endpoint.to_string(), num_ctx))
            .and_modify(|current| {
                *current = *current * (1.0 - COLD_LOAD_SMOOTHING) + seconds * COLD_LOAD_SMOOTHING
            })
            .or_insert(seconds);
    }
}

/// What an inference at `num_ctx` is expected to cost on `endpoint`, once one
/// has run there at that window.
pub fn inference_seconds(endpoint: &str, num_ctx: u32) -> Option<f64> {
    let name = resolve_endpoint(endpoint);
    inference_ewma().read().ok()?.get(&(name, num_ctx)).copied()
}

/// Record one observed inference, for tests that need a measured fleet.
///
/// The real path is `LlmTimer`'s drop, which needs a call to have happened.
/// Ranking rungs by measured cost cannot be asserted without one.
#[cfg(test)]
pub(crate) fn observe_inference_for_test(endpoint: &str, num_ctx: u32, seconds: f64) {
    observe_inference(endpoint, num_ctx, seconds);
}

/// The cheapest worker measured at `num_ctx`, among `endpoints`.
///
/// `None` while nothing has run there, which a caller must read as "no
/// evidence" rather than "no difference": an unmeasured worker is not a fast
/// one.
pub fn fastest_at(endpoints: &[String], num_ctx: u32) -> Option<String> {
    let map = inference_ewma().read().ok()?;
    endpoints
        .iter()
        .filter_map(|name| {
            map.get(&(resolve_endpoint(name), num_ctx))
                .map(|secs| (*secs, name.clone()))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, name)| name)
}

/// Record a prediction alongside the effective Ollama duration. The error is
/// absolute so it remains meaningful in a histogram (under- and over-prediction
/// can be inspected by comparing the two distributions).
pub fn record_inference_prediction(
    model: &str,
    endpoint: Option<&str>,
    predicted_seconds: f64,
    effective_seconds: f64,
) {
    if !predicted_seconds.is_finite() || !effective_seconds.is_finite() {
        return;
    }
    let endpoint = endpoint
        .filter(|name| !name.trim().is_empty())
        .unwrap_or("127.0.0.1:11434");
    let endpoint = if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
        endpoint_label(endpoint)
    } else {
        endpoint.to_string()
    };
    PREDICTED_INFERENCE_SECONDS
        .with_label_values(&[model, &endpoint])
        .observe(predicted_seconds.max(0.0));
    INFERENCE_PREDICTION_ERROR_SECONDS
        .with_label_values(&[model, &endpoint])
        .observe((effective_seconds - predicted_seconds).abs());
}

/// Record the number of generated tokens, split by model and endpoint.
pub fn record_completion_tokens(model: &str, endpoint: Option<&str>, eval_count: u32) {
    let endpoint = endpoint
        .filter(|name| !name.trim().is_empty())
        .unwrap_or("127.0.0.1:11434");
    let endpoint = if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
        endpoint_label(endpoint)
    } else {
        endpoint.to_string()
    };
    CHAT_COMPLETION_TOKENS
        .with_label_values(&[model, &endpoint])
        .observe(eval_count as f64);
}

pub fn record_completion_at_predict(
    model: &str,
    endpoint: Option<&str>,
    num_predict: u32,
    eval_count: u32,
) {
    if num_predict == 0 || eval_count != num_predict {
        return;
    }
    let endpoint = endpoint
        .filter(|name| !name.trim().is_empty())
        .unwrap_or("127.0.0.1:11434");
    let endpoint = if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
        endpoint_label(endpoint)
    } else {
        endpoint.to_string()
    };
    CHAT_COMPLETION_AT_PREDICT
        .with_label_values(&[model, &endpoint, &num_predict.to_string()])
        .inc();
}

/// Count one reply cut at `cap`.
///
/// Called from the provider, which is the only place that knows which cap the
/// call was given: Ollama reports `done_reason` but never echoes the option
/// back.
pub fn record_truncation(model: &str, cap: u32) {
    TRUNCATED
        .with_label_values(&[model, &cap.to_string()])
        .inc();
}

/// Record what a finished call was given and how much of it it used.
///
/// Called from the API layer, where both numbers exist: `num_ctx` is what the
/// provider chose and `prompt_eval_count` is Ollama's own tokenisation. A zero
/// window means a backend that exposes none (OpenAI), not a window of zero, so
/// it is skipped rather than recorded as fully empty.
pub fn record_window(model: &str, num_ctx: u32, prompt_tokens: u32) {
    if num_ctx == 0 {
        return;
    }
    NUM_CTX.with_label_values(&[model]).observe(num_ctx as f64);
    PROMPT_FILL
        .with_label_values(&[model])
        .observe(prompt_tokens as f64 / num_ctx as f64);
}

/// Materialise the unlabelled series at startup, before anything has happened.
///
/// These are `LazyLock`, so nothing exists until first use — and a dashboard
/// querying a series that does not exist shows "No data", which reads exactly
/// like a broken exporter. Forcing them means `alex_llm_inference_seconds` and
/// `alex_model_pull_seconds` are on `/metrics` from boot, empty rather than
/// absent.
///
/// **The labelled ones cannot be**, and it is worth saying so rather than
/// pretending: a `HistogramVec` emits nothing at all until it has a child, and
/// a child needs label values. Inventing a placeholder model name to force one
/// would put a row of fiction in the data. So `alex_llm_prompt_fill_ratio`,
/// `alex_llm_num_ctx_tokens`, `alex_llm_inference_by_model_seconds` and
/// `alex_llm_inference_detailed_seconds` appear
/// on the first call that uses them, and a dashboard panel reading them has to
/// treat "absent" as "nothing yet".
pub fn register() {
    LazyLock::force(&LLM_SECONDS);
    LazyLock::force(&MODEL_PULL_SECONDS);
    LazyLock::force(&INFERENCE_QUEUE);
    LazyLock::force(&INFERENCE_IN_FLIGHT);
}

/// Times an inference on drop.
///
/// Drop rather than an explicit stop so an early `?` return still counts: a
/// call that spent 40s failing and retrying spent 40s, and a wall-clock budget
/// has to account for it.
pub struct LlmTimer {
    agent: String,
    model: String,
    endpoint: String,
    num_ctx: String,
    num_predict: String,
    start: Instant,
}

impl LlmTimer {
    /// `num_ctx` and `num_predict` as the call was configured, 0 for unset.
    pub fn start(model: &str, base_url: &str, num_ctx: u32, num_predict: u32) -> Self {
        Self::start_with_endpoint(model, base_url, None, num_ctx, num_predict)
    }

    /// Start a timer with the configured endpoint name, when the pool knows it.
    pub fn start_with_endpoint(
        model: &str,
        base_url: &str,
        endpoint_name: Option<&str>,
        num_ctx: u32,
        num_predict: u32,
    ) -> Self {
        Self {
            // Read at start, not at drop: a call can outlive its scope, and a
            // label resolved late would attribute it to whatever came next.
            agent: current_agent(),
            model: model.to_string(),
            endpoint: endpoint_name
                .filter(|name| !name.trim().is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| endpoint_label(base_url)),
            num_ctx: pow2_label(num_ctx),
            num_predict: pow2_label(num_predict),
            start: Instant::now(),
        }
    }
}

impl Drop for LlmTimer {
    fn drop(&mut self) {
        let secs = self.start.elapsed().as_secs_f64();
        LLM_SECONDS.observe(secs);
        LLM_BY_MODEL
            .with_label_values(&[&self.model, &self.endpoint])
            .observe(secs);
        LLM_DETAILED
            .with_label_values(&[
                &self.agent,
                &self.model,
                &self.endpoint,
                &self.num_ctx,
                &self.num_predict,
            ])
            .observe(secs);
        observe_inference(&self.endpoint, self.num_ctx.parse().unwrap_or(0), secs);
    }
}

/// Times a model pull on drop.
pub struct PullTimer(Instant);

impl PullTimer {
    pub fn start() -> Self {
        Self(Instant::now())
    }
}

impl Drop for PullTimer {
    fn drop(&mut self) {
        MODEL_PULL_SECONDS.observe(self.0.elapsed().as_secs_f64());
    }
}

#[cfg(test)]
mod tests {
    use super::{current_agent, endpoint_label, pow2_label, with_agent};

    /// The context log is harvested by grepping one line per inference, so the
    /// agent field has to be present even when no scope was opened — an empty
    /// value would make a record indistinguishable from a malformed one.
    #[tokio::test]
    async fn the_context_log_always_has_an_agent_field() {
        assert!(!current_agent().is_empty());
        let named = with_agent("rustacean", async { current_agent() }).await;
        assert_eq!(named, "rustacean");
    }

    /// Outside any scope the label is `unattributed`, not blank. A call whose
    /// agent was lost is its own series and can be counted; a blank would read
    /// as "no agent involved", and those are not the same fact.
    #[tokio::test]
    async fn a_call_outside_a_scope_is_unattributed() {
        assert_eq!(current_agent(), "unattributed");
    }

    #[tokio::test]
    async fn a_scope_names_the_agent() {
        let got = with_agent("archeologue", async { current_agent() }).await;
        assert_eq!(got, "archeologue");
    }

    /// Nesting is what the gate does inside a turn, and the inner scope wins
    /// while it is open without leaking into what follows.
    #[tokio::test]
    async fn scopes_nest_and_do_not_leak() {
        let (inner, outer) = with_agent("command", async {
            let inner = with_agent("veilleur", async { current_agent() }).await;
            (inner, current_agent())
        })
        .await;
        assert_eq!(inner, "veilleur");
        assert_eq!(outer, "command");
        assert_eq!(
            current_agent(),
            "unattributed",
            "the scope must not outlive itself"
        );
    }

    /// The documented cost: a task spawned out of the scope loses the label.
    /// Pinned by a test so the limitation is a fact rather than a memory.
    #[tokio::test]
    async fn a_spawned_task_loses_the_label() {
        let got = with_agent("coder", async {
            tokio::spawn(async { current_agent() }).await.unwrap()
        })
        .await;
        assert_eq!(got, "unattributed");
    }

    /// Exact for every value this system actually uses. The window tiers and
    /// the prediction caps are all powers of two, so the label is the number
    /// itself and not an approximation of it.
    #[test]
    fn the_values_in_use_label_themselves() {
        for v in [8u32, 1024, 4096, 8192, 16384, 32768, 65536] {
            assert_eq!(pow2_label(v), v.to_string(), "{v} should be exact");
        }
    }

    /// Anything else falls to the power of two below, so a caller-supplied cap
    /// cannot mint a label value of its own.
    #[test]
    fn other_values_fall_to_the_power_below() {
        assert_eq!(pow2_label(1000), "512");
        assert_eq!(pow2_label(5000), "4096");
        assert_eq!(pow2_label(100_000), "65536");
        assert_eq!(pow2_label(1), "1");
        assert_eq!(pow2_label(3), "2");
    }

    /// Unset is not zero. `num_predict` absent means no cap was asked for, and
    /// "0" would read as having asked for nothing.
    #[test]
    fn unset_is_not_zero() {
        assert_eq!(pow2_label(0), "unset");
    }

    /// The label set is bounded: whatever integers arrive, the number of
    /// distinct labels is the number of powers of two in range.
    #[test]
    fn the_label_set_stays_bounded() {
        use std::collections::HashSet;
        let labels: HashSet<String> = (0..200_000u32).step_by(37).map(pow2_label).collect();
        assert!(
            labels.len() <= 20,
            "an unbounded label set defeats the point: {} values",
            labels.len()
        );
    }

    /// A worker must not appear under both its name and its URL.
    ///
    /// desktop did, on 2026-09-28: 20 calls filed under `127.0.0.1:11434` beside
    /// 62 under `desktop`, halving its counters and inventing a fourth worker.
    #[test]
    fn a_registered_url_labels_as_the_worker_it_belongs_to() {
        // A port of its own, so this test cannot collide with another's
        // registration -- the registry is process-wide.
        super::register_endpoint("http://127.0.0.1:19001", "desktop-test");
        assert_eq!(endpoint_label("http://127.0.0.1:19001"), "desktop-test");
        // Every spelling of the same worker resolves too.
        assert_eq!(endpoint_label("127.0.0.1:19001"), "desktop-test");
        // And an unregistered one still gets a stable host:port series.
        assert_eq!(endpoint_label("http://127.0.0.1:19002"), "127.0.0.1:19002");
        // An empty name registers nothing rather than an empty label.
        super::register_endpoint("http://127.0.0.1:19003", "   ");
        assert_eq!(endpoint_label("http://127.0.0.1:19003"), "127.0.0.1:19003");
    }

    /// `LlmTiming.endpoint` is what the TUI prints, and it reached it without
    /// the registry: the metrics said `desktop` while the client said
    /// `127.0.0.1`. One resolver now serves both.
    #[test]
    fn a_name_survives_resolution_and_a_url_becomes_one() {
        super::register_endpoint("http://127.0.0.1:19004", "desktop-test2");
        assert_eq!(
            super::resolve_endpoint("http://127.0.0.1:19004"),
            "desktop-test2"
        );
        // A configured name must come back as itself, not as `desktop:11434`.
        assert_eq!(super::resolve_endpoint("desktop-test2"), "desktop-test2");
        // And an unknown spelling is passed through, not invented.
        assert_eq!(super::resolve_endpoint("tower"), "tower");
        assert_eq!(
            super::resolve_endpoint("http://192.0.2.99:11434"),
            "http://192.0.2.99:11434"
        );
    }

    /// The three spellings of one worker must not become three series.
    ///
    /// Addresses from the documentation range (RFC 5737): the registry is
    /// process-wide and `OllamaPool::new` writes to it, so a fixture elsewhere
    /// that happens to use 127.0.0.1:11434 renames it under this test's feet —
    /// which is exactly what a pool fixture did on 2026-09-29.
    #[test]
    fn every_spelling_of_an_endpoint_labels_the_same() {
        assert_eq!(
            endpoint_label("http://203.0.113.7:11434"),
            "203.0.113.7:11434"
        );
        assert_eq!(endpoint_label("203.0.113.7:11434"), "203.0.113.7:11434");
        // A bare host gets the default port rather than a second series.
        assert_eq!(endpoint_label("203.0.113.7"), "203.0.113.7:11434");
        assert_eq!(
            endpoint_label("https://203.0.113.8:11435/"),
            "203.0.113.8:11435"
        );
    }
}

#[cfg(test)]
mod load_kind_tests {
    use super::load_kind;

    /// The three answers a load time can give, and why they are three.
    ///
    /// An average would hide the one that matters: a hundred resident calls
    /// and one ten-second swap average to a tenth of a second, which reads as
    /// nothing and is not. The counter separates them so the residency policy
    /// has something to decide on.
    #[test]
    fn a_swap_is_not_an_average() {
        assert_eq!(load_kind(0.0), "resident");
        assert_eq!(load_kind(0.049), "resident");
        assert_eq!(load_kind(0.05), "warm");
        assert_eq!(load_kind(0.999), "warm");
        assert_eq!(load_kind(1.0), "swapped");
        assert_eq!(load_kind(14.0), "swapped");
    }
}
