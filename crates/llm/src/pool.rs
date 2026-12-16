//! Endpoint discovery, placement telemetry, and serialized inference routing.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, Notify, OwnedSemaphorePermit, Semaphore};

use crate::{ChatMessage, LlmResponse, LlmTiming, Tool, api};

// Keep a bad endpoint/model/context combination out of the pool long enough
// to avoid a retry storm. A very slow call is treated as a shadow ban: sending
// the same workload there again for a day is more useful than repeating a
// known CPU spill every few minutes.
const GPU_COMBINATION_COOLDOWN: Duration = Duration::from_secs(300);
const SHADOW_BAN_TIMEOUT: Duration = Duration::from_secs(86_400);
const GPU_COMBINATION_LATENCY_LIMIT_MS: f64 = 30_000.0;

/// Below this decode rate, the model is not running on the GPU.
///
/// The shadow ban used to fire on wall clock -- a minute, then three times the
/// forecast. That test cannot tell "this combination does not fit on this
/// card" from "this call had a lot to say", which is the one distinction the
/// mechanism exists to make, and it got it wrong in both directions: a 32768
/// window with 2048 of output is a minute of honest work on a card that has to
/// spill, and it banned that window on both workers for a day.
///
/// The decode rate answers it directly, because spilling to CPU is exactly
/// what makes a model slow *per token*. Measured on this fleet on 2026-09-30,
/// over 1342 calls of qwen3.5:9b: 39.3 tok/s on desktop, 59.9 on tower, and
/// **not one call below 20** on either. Ten is a floor nothing healthy comes
/// near and nothing spilled clears.
///
/// A long call is no longer evidence of anything. That is the point: it never
/// was.
const SHADOW_BAN_TOKENS_PER_SECOND: f64 = 10.0;

/// Generated tokens a call needs before its rate means anything.
///
/// A two-token reply divides by a decode window that is mostly the first
/// token, and reads as a rate far below what the endpoint sustains. Nothing
/// should be banned for a day on that.
const SHADOW_BAN_MIN_TOKENS: u32 = 32;

/// How far past its own forecast a call has to run before the combination gets
/// the five-minute cooldown.
///
/// The absolute limit is a floor, not a verdict: it stops a fast endpoint from
/// cooling itself over a 200ms blip, while the ratio stops a slow one from
/// being cooled for doing what it was asked. The forecast is
/// `TimingProfile::predict`, already computed for the prediction metric.
///
/// The day-long shadow ban no longer uses either -- it reads the decode rate,
/// see [`SHADOW_BAN_TOKENS_PER_SECOND`]. This pair stays because five minutes
/// is cheap enough to spend on a call that is merely slow, whatever the
/// reason.
const GPU_COMBINATION_FORECAST_RATIO: f64 = 2.0;
const MAX_POOL_RETRIES: usize = 2;
const POOL_RETRY_DELAY: Duration = Duration::from_millis(100);
// Upper bound on a single wait for a pool slot. The notification is the real
// wakeup; this only bounds the damage of a missed one, so it is long enough to
// stay invisible next to an inference (seconds to minutes) and short enough
// that a stuck waiter recovers on its own.
const QUEUE_WAIT_MAX: Duration = Duration::from_secs(1);

#[derive(Clone, Debug, Hash, Eq, PartialEq)]
struct InferenceCombination {
    endpoint: String,
    model: String,
    num_ctx: u32,
    num_predict: u32,
}

#[derive(Clone, Copy, Debug)]
struct BlockedCombination {
    until: Instant,
    shadow_ban: bool,
}

/// Whether an endpoint already has `model` in VRAM.
///
/// `loaded_model` holds one name, or several joined by commas when a worker is
/// serving more than one. Matching has to handle both, and has to match whole
/// names: `qwen3.5:4b` must not be read as resident because `qwen3.5:4b-extra`
/// happens to be loaded.
fn holds_model(loaded: Option<&str>, model: &str) -> bool {
    loaded.is_some_and(|loaded| loaded.split(',').map(str::trim).any(|name| name == model))
}

/// How well an endpoint is placed to serve `model` at `num_ctx`, higher first.
///
/// Residency is a pair, not a name. Ollama sizes the KV cache when it loads, so
/// the same model at 8192 and at 16384 are two different allocations and asking
/// for the other one reloads. That reload is what the loads metric had been
/// calling a swap: on 2026-09-28, with a single model on a pool never idle for
/// more than 72 seconds, 22% to 41% of calls still paid over a second of load --
/// because `num_ctx` changed from one call to the next 46% of the time.
///
/// Three ranks rather than a boolean:
///
/// - 2, resident *at this window*: nothing to load;
/// - 1, resident at another window: the weights are in VRAM and only the KV
///   cache is rebuilt, cheaper than a cold load but not free;
/// - 0, not there at all.
///
/// An older Ollama reports no `context_length`. That answers 1, not 2: the
/// weights are certainly there, the window is unknown, and claiming a free call
/// we cannot verify is the more expensive mistake.
/// What one worker looks like to the placement decision.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Placement {
    /// Holds this exact `{model, num_ctx}` already.
    pub resident: bool,
    /// Holds nothing at all, so loading here evicts nothing.
    pub empty: bool,
    /// A permit is available right now.
    pub free: bool,
    /// Requests already waiting for this worker, not counting this one.
    pub queued: usize,
    /// What a cold load costs here, in seconds, once one has been measured.
    /// `None` means no worker has yet had to swap on this endpoint.
    pub reload_secs: Option<f64>,
    /// What an inference costs *here*, once one has run. Per worker, because
    /// the whole point of the trade-off is that the candidate is a different
    /// machine from the resident.
    pub infer_secs: Option<f64>,
}

/// What to do with the ranked candidates.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    /// Acquire this one, by index into the ranked list.
    Take(usize),
    /// Every worth-taking worker is busy; wait for a release and rescan.
    Wait,
}

/// Which worker a request should go to, and whether it is worth waiting.
///
/// Ollama keys a loaded runner by model, so sending a request to a worker that
/// holds the same model at another window **evicts** that window. The cost of
/// placing a call is therefore not symmetric, and the order below is the cost
/// order, cheapest first:
///
/// 1. A **free resident**: no load at all.
/// 2. A **free and empty** worker: loading there destroys nothing, so it beats
///    waiting.
/// 3. Otherwise, if a resident exists but is busy, **wait for it** -- but only
///    while waiting is cheaper than the reload that going elsewhere causes.
///    See [`worth_displacing`]. This step used to wait unconditionally, and
///    that is what the run of 2026-09-30 priced: 48% of the calls at 32768
///    went to the worker assigned 4096, the queue grew to 9.65s a call against
///    6.45s of inference, and the wait became the largest single cost in the
///    pool.
/// 4. With no resident to protect, take the best free worker.
///
/// `placements` is in ranking order, so "best" is simply the first that
/// qualifies.
/// Rung indices in the order they should claim a worker: **largest first**,
/// straight down. For four rungs: 3, 2, 1, 0.
///
/// A big window costs VRAM, and VRAM is paid once when the model loads. What
/// it does not buy is speed: a prompt uses the tokens it has, not the capacity
/// reserved for it. So the roomiest rung a worker can hold is the one worth
/// giving it, and a fleet with fewer workers than rungs keeps the large
/// windows rather than a range.
///
/// Each worker added unlocks the next rung down, which is the whole rule: two
/// workers hold 32768 and 16384, a third adds 8192, a fourth 4096.
///
/// A rung no free worker can hold is skipped without being assigned, and the
/// next one down is tried -- capacity is still a hard gate, and a window that
/// does not fit anywhere simply has no home.
///
/// This claimed the extremes until 2026-10-01, `0, 3, 1, 2` and then
/// `3, 0, 2, 1`, on the reasoning that range beats the middle. The traffic
/// disagreed: on `[4096, 32768]`, 90.6% of calls went to the top rung and 9.4%
/// to the floor, while 95.6% of all calls filled under half their window. The
/// floor was not serving small work, it was too small to serve any -- a
/// five-thousand-token prompt does not fit 4096 and had nowhere to go but
/// 32768, where it reserved four times the cache it used and tied up the one
/// worker holding that rung.
fn claim_order(len: usize) -> Vec<usize> {
    // `len - 1` on an empty ladder saturates to 0 and would claim rung 0 of
    // nothing. There is no such rung.
    if len == 0 {
        return Vec::new();
    }
    (0..len).rev().collect()
}

pub(crate) fn decide(placements: &[Placement]) -> Decision {
    if let Some(i) = placements.iter().position(|p| p.resident && p.free) {
        return Decision::Take(i);
    }
    if let Some(i) = placements.iter().position(|p| p.empty && p.free) {
        return Decision::Take(i);
    }
    if let Some(resident) = placements.iter().find(|p| p.resident) {
        // The resident is busy. Going elsewhere means displacing a window on a
        // free worker, so it is worth it only against a queue deep enough --
        // and only when that worker is not so much slower that the wait was
        // the better deal.
        let elsewhere = placements
            .iter()
            .position(|p| p.free && !p.resident && !p.empty);
        return match elsewhere {
            Some(i) if worth_displacing(resident.queued, resident, &placements[i]) => {
                Decision::Take(i)
            }
            _ => Decision::Wait,
        };
    }
    match placements.iter().position(|p| p.free) {
        Some(i) => Decision::Take(i),
        None => Decision::Wait,
    }
}

/// A displaced window is paid for twice.
///
/// Taking a free worker that holds another window of the same model evicts it,
/// and with fewer workers than hot windows that window is wanted again almost
/// at once -- so the reload is charged now *and* on whoever comes back for it.
/// Hence the factor of two, which is the pessimistic assumption and the true
/// one on a two-worker fleet.
///
/// ```text
/// wait      = (queued + 1) * infer_here
/// displace  = infer_there + 2 * reload_there
/// ```
///
/// **Both sides are priced where the work would actually run.** The first
/// version of this asked only whether the wait was longer than the reload, and
/// used the *resident's* inference time for both sides. That is the one
/// mistake the comparison cannot survive, because the whole premise is that
/// the candidate is a different machine: on 2026-09-30 it billed desktop's work
/// at tower's 5.43s when desktop serves that window in 12.0s, sent a third of
/// the 32768 traffic to the slower card, and pushed the queue from 4.87s to
/// 7.86s a call.
///
/// Measured that day: tower 5.43s an inference and 7.1s a cold load, desktop
/// 12.0s and 3.5s. A queue two deep on tower is 16.3s of waiting against 19.0s
/// of going to desktop, so it waits; three deep is 21.7s and it goes. Neither
/// number appears here -- a constant would have been right for one card.
///
/// **Measure the outcome, never model the machine.** The three inputs are a
/// queue depth and two EWMAs of observed durations, and that is the whole
/// rule. A GPU's clock, its memory bandwidth, how far a window spills out of
/// VRAM, how a model's kernels land on one architecture rather than another --
/// every one of those is already inside `infer_secs`, because it is what the
/// calls actually took. Naming any of them here would replace a measurement
/// with a model: strictly worse, and the thing that rots. A card swapped, a
/// driver bumped, a different `num_ctx`, and a hardware constant is a lie
/// while an average is right again in a few calls.
///
/// So this function stays three numbers wide. If it ever needs a fourth,
/// that is a sign a measurement is missing, not that a specification is.
///
/// An unmeasured worker is never displaced onto: nobody has had to swap it,
/// which says nothing about what swapping would cost, and the ranking already
/// prefers it for anything it can serve without eviction.
const DISPLACED_WINDOW_RELOADS: f64 = 2.0;

fn worth_displacing(queued: usize, here: &Placement, there: &Placement) -> bool {
    let (Some(reload_there), Some(infer_there), Some(infer_here)) =
        (there.reload_secs, there.infer_secs, here.infer_secs)
    else {
        return false;
    };
    if infer_here <= 0.0 || infer_there <= 0.0 {
        return false;
    }
    let waiting = (queued as f64 + 1.0) * infer_here;
    let displacing = infer_there + DISPLACED_WINDOW_RELOADS * reload_there;
    waiting > displacing
}

fn residency_rank(status: &OllamaEndpointStatus, model: &str, num_ctx: Option<u32>) -> u8 {
    let entry = status.loaded_context.iter().find(|(name, _)| name == model);
    match (entry, num_ctx) {
        (None, _) => u8::from(holds_model(status.loaded_model.as_deref(), model)),
        (Some((_, Some(loaded))), Some(wanted)) if *loaded == wanted => 2,
        (Some(_), _) => 1,
    }
}

fn workload(num_ctx: u32, num_predict: u32) -> u128 {
    u128::from(num_ctx) * u128::from(num_predict)
}

/// Estimate end-to-end inference time before dispatching a request.
///
/// The estimate deliberately models the two phases separately: prompt
/// processing (prefill) scales with input tokens, while autoregressive decode
/// scales with generated tokens and the active context.  A model that does not
/// fit in VRAM receives a large CPU-offload penalty; this is the behaviour that
/// makes a nominally available endpoint unusably slow in practice.
///
/// `output_tokens` must be the expected number of generated tokens, not merely
/// the `num_predict` ceiling.  The constants are conservative batch-1 defaults
/// and are intended to be replaced by endpoint/model measurements as timing
/// samples accumulate.
pub fn predictive_inference_time(
    model_bytes: u64,
    vram_bytes: u64,
    num_ctx: u32,
    prompt_tokens: u32,
    output_tokens: u32,
) -> Duration {
    const REFERENCE_MODEL_BYTES: f64 = 6_600_000_000.0;
    const REFERENCE_PREFILL_TOKENS_PER_SECOND: f64 = 1_200.0;
    const REFERENCE_DECODE_TOKENS_PER_SECOND: f64 = 35.0;

    if model_bytes == 0 || vram_bytes == 0 {
        return Duration::ZERO;
    }

    let model_scale = (model_bytes as f64 / REFERENCE_MODEL_BYTES).clamp(0.5, 2.0);
    let fit_ratio = model_bytes as f64 / vram_bytes as f64;
    let offload_penalty = if fit_ratio <= 1.0 {
        1.0
    } else {
        // CPU/GPU split is disproportionately expensive: each additional
        // 10% beyond VRAM adds roughly one model-memory transfer worth of
        // latency. Keep this monotonic and bounded against overflow.
        (1.0 + 8.0 * (fit_ratio - 1.0)).min(100.0)
    };
    let context_penalty = 1.0 + f64::from(num_ctx) / 32_768.0;

    predictive_inference_time_with_rates(
        num_ctx,
        prompt_tokens,
        output_tokens,
        REFERENCE_PREFILL_TOKENS_PER_SECOND / (model_scale * offload_penalty),
        REFERENCE_DECODE_TOKENS_PER_SECOND / (model_scale * offload_penalty),
        context_penalty,
    )
}

fn predictive_inference_time_with_rates(
    _num_ctx: u32,
    prompt_tokens: u32,
    output_tokens: u32,
    prefill_tokens_per_second: f64,
    decode_tokens_per_second: f64,
    context_penalty: f64,
) -> Duration {
    let prefill_seconds = f64::from(prompt_tokens) / prefill_tokens_per_second.max(0.001);
    let decode_seconds =
        f64::from(output_tokens) * context_penalty / decode_tokens_per_second.max(0.001);
    Duration::from_secs_f64((prefill_seconds + decode_seconds).max(0.0))
}

/// Typical generated length before anything has been measured.
///
/// `num_predict` is a ceiling, not a forecast: on 2026-09-26 the live daemon
/// averaged 162 generated tokens over 145 calls (69 on desktop, 194 on tower)
/// while being offered ceilings of 512 to 2048. Feeding the ceiling to the
/// predictor is what made it over-estimate by 2.2x on desktop and 5.6x on tower,
/// with a mean absolute error -- 38s and 50s -- as large as the 60s threshold
/// it would have to guard.
pub const TYPICAL_OUTPUT_TOKENS: u32 = 192;

/// Generated tokens to predict for the next call on this endpoint.
///
/// Split out of the two call sites rather than repeated in both: this is the
/// line that was wrong, and a decision duplicated in two places is one that
/// can be fixed in one of them.
fn forecast_output_tokens(profile: Option<TimingProfile>, ceiling: u32) -> u32 {
    profile.map_or_else(
        || TYPICAL_OUTPUT_TOKENS.min(ceiling.max(1)),
        |profile| profile.expected_output_tokens(ceiling),
    )
}

#[derive(Clone, Copy, Debug)]
struct TimingProfile {
    prefill_tokens_per_second: f64,
    decode_tokens_per_second: f64,
    /// Generated tokens per call, smoothed. Learned like the rates above,
    /// because how much an agent actually says is a property of the endpoint's
    /// traffic and not of the ceiling its caller happens to pass.
    output_tokens: f64,
}

impl TimingProfile {
    /// What this endpoint will really generate, never more than the caller
    /// allows. A ceiling still bounds the answer, so a deliberately small
    /// `num_predict` predicts a short call rather than the learned average.
    fn expected_output_tokens(&self, ceiling: u32) -> u32 {
        (self.output_tokens.round().max(1.0) as u32).min(ceiling.max(1))
    }

    fn predict(&self, num_ctx: u32, prompt_tokens: u32, output_tokens: u32) -> Duration {
        predictive_inference_time_with_rates(
            num_ctx,
            prompt_tokens,
            output_tokens,
            self.prefill_tokens_per_second,
            self.decode_tokens_per_second,
            1.0 + f64::from(num_ctx) / 32_768.0,
        )
    }

    fn update(
        &mut self,
        prompt_tokens: u32,
        prompt_duration_ns: u64,
        output_tokens: u32,
        eval_duration_ns: u64,
    ) {
        const ALPHA: f64 = 0.2;
        if output_tokens > 0 {
            self.output_tokens =
                self.output_tokens * (1.0 - ALPHA) + f64::from(output_tokens) * ALPHA;
        }
        if prompt_tokens > 0 && prompt_duration_ns > 0 {
            let measured = f64::from(prompt_tokens) / (prompt_duration_ns as f64 / 1e9);
            self.prefill_tokens_per_second =
                self.prefill_tokens_per_second * (1.0 - ALPHA) + measured * ALPHA;
        }
        if output_tokens > 0 && eval_duration_ns > 0 {
            let measured = f64::from(output_tokens) / (eval_duration_ns as f64 / 1e9);
            self.decode_tokens_per_second =
                self.decode_tokens_per_second * (1.0 - ALPHA) + measured * ALPHA;
        }
    }
}

/// The smallest workload this pool ever asks for.
///
/// A 4096 window with 256 tokens of output is what remains once everything
/// else has been given up: the tool schemas alone cost 1500 to 2400 tokens
/// and the system prompt another 800, so nothing useful fits below it and
/// there is no smaller rung to fall back to.
pub const IRREDUCIBLE_NUM_CTX: u32 = 4_096;
pub const IRREDUCIBLE_NUM_PREDICT: u32 = 256;

/// Is this the floor, or below it?
///
/// Banning the floor is banning the pool. On 2026-09-26 the bans walked down
/// the ladder — 25 refusals at 16384 offering 8192, then 10 at 8192 offering
/// 4096 — and every one lasts a day. One more step and the offer is nothing
/// at all: a request that cannot be placed anywhere, that no compaction
/// rescues because the floor alone exceeds the window, and that stays that
/// way until tomorrow.
///
/// And it is circular. The summariser that compaction depends on runs at
/// exactly this combination: it asks for 256 tokens of output over a batch
/// capped small enough that `minimal_num_ctx` lands on 4096. Ban it and
/// compaction cannot run, so nothing can be compacted onto a smaller window,
/// so the refusals that compaction exists to answer have no answer left.
///
/// This workload runs everywhere in practice, so a failure at it is telling
/// us about the endpoint or the moment, not about the combination. Whatever
/// it is, taking the combination away does not fix it and removes the last
/// thing that works.
/// The ban to record for a failed combination, or `None` to record none.
///
/// The refusal and what it would have written live in one function so both
/// are reachable from a test. Held as an `if` at the call site, the floor
/// check was correct and nothing proved it ran — the shape that has cost this
/// codebase two regressions in a day.
fn ban_entry(combination: &InferenceCombination, cooldown: Duration) -> Option<BlockedCombination> {
    if is_irreducible(combination) {
        return None;
    }
    Some(BlockedCombination {
        until: Instant::now() + cooldown,
        shadow_ban: cooldown == SHADOW_BAN_TIMEOUT,
    })
}

/// Compared dimension by dimension, not by `workload`. The product would call
/// `16384 x 64` irreducible because it multiplies out the same, and a 16384
/// window is not a floor by any reading.
fn is_irreducible(combination: &InferenceCombination) -> bool {
    combination.num_ctx <= IRREDUCIBLE_NUM_CTX && combination.num_predict <= IRREDUCIBLE_NUM_PREDICT
}

fn shadow_ban_covers(blocked: &InferenceCombination, requested: &InferenceCombination) -> bool {
    blocked.endpoint == requested.endpoint
        && blocked.model == requested.model
        && workload(requested.num_ctx, requested.num_predict)
            >= workload(blocked.num_ctx, blocked.num_predict)
}

/// One Ollama endpoint configured in alexd's TOML inventory.
#[derive(Clone, Debug, Deserialize)]
pub struct OllamaEndpointConfig {
    pub name: String,
    /// Host, host:port, or a full HTTP(S) URL.
    pub url: String,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// Total GPU memory in bytes. When omitted, free GPU is reported as unknown.
    #[serde(default)]
    pub gpu_memory_bytes: Option<u64>,
    /// Requests per endpoint. Keep this at one when models do not fit multiple
    /// concurrent contexts in VRAM.
    #[serde(default = "default_parallelism")]
    pub max_parallel: usize,
    /// Largest *footprint* this worker may be given, in bytes: a model's
    /// weights plus [`crate::inference_headroom_bytes`]. Defaults to
    /// `gpu_memory_bytes`, i.e. the whole thing must fit in VRAM.
    ///
    /// It is separate from `gpu_memory_bytes` because partial CPU/GPU offload
    /// is sometimes deliberate: laptop runs qwen3.5:9b (6.14 GiB) on a 6 GiB
    /// card on purpose, and raising this is how that intent is stated. A worker
    /// with no entry is one where a model that does not fit has no business
    /// being sent.
    ///
    /// Name the model it is raised for, not a rounded size. This comment said
    /// "a 9.3 GB model" and that was read back as qwen3:14b (8.64 GiB), which
    /// is a different intent and a different ratio.
    #[serde(default)]
    pub max_model_bytes: Option<u64>,
}

/// How far a declared ceiling may exceed a worker's physical VRAM.
///
/// `max_model_bytes` states an intent -- "I accept some CPU offload here" --
/// but it states it as an absolute byte count, so it admits every model under
/// that count and not just the one it was raised for. laptop's entry was
/// raised to 16 GiB on a 6 GiB card to run qwen3.5:9b (6.14 GiB, 1.02x its
/// VRAM) and thereby also admitted devstral:24b (13.35 GiB, 2.22x).
///
/// Measured on 2026-09-19, `alex_llm_inference_by_model_seconds` split by
/// endpoint over nine devstral calls:
///
/// | endpoint | calls | mean  | weights vs VRAM |
/// |----------|-------|-------|-----------------|
/// | desktop  | 8     | 27.7s | 13.35 / 16 GiB  |
/// | laptop   | 1     | 215s  | 13.35 / 6 GiB   |
///
/// One call in nine went to laptop and cost as much as the other eight
/// together: 22 tokens at 0.1 tok/s, some 8 GiB of weights running on the CPU.
///
/// **This is a bound on how wrong a config entry may be, not a performance
/// model.** Two points do not describe a curve: 1.02x is deliberate and works,
/// 2.22x was measured unusable, and everything between is unknown.
///
/// It was briefly 1.8x, on the belief that the deliberate case was qwen3:14b
/// at 1.44x and that 1.5x therefore left it only 4% of room. The deliberate
/// case is qwen3.5:9b at 1.02x, so that objection was to a configuration that
/// does not exist; at 1.5x the real one uses 68% of its ceiling. The episode
/// is worth a line because the wrong premise came from the sentence above
/// naming a size instead of a model.
///
/// Tight rather than centred, because the two errors do not cost the same. Too
/// loose is a 215-second turn that looks like a slow model; too tight is a
/// startup warning and a refusal that names itself.
const MAX_WEIGHT_OVERCOMMIT: f64 = 1.5;

impl OllamaEndpointConfig {
    /// Largest model this endpoint accepts, or `None` when nothing is known
    /// about its capacity and every model has to be assumed to fit.
    ///
    /// A declared ceiling is clamped to [`MAX_WEIGHT_OVERCOMMIT`] times the
    /// physical VRAM. Without that clamp nothing ever compares a model to the
    /// card again once `max_model_bytes` is set, so an over-generous entry has
    /// no backstop -- and it fails silently, as a 215-second turn rather than
    /// as an error.
    fn model_ceiling(&self) -> Option<u64> {
        match (self.max_model_bytes, self.gpu_memory_bytes) {
            (Some(declared), Some(vram)) => {
                Some(declared.min((vram as f64 * MAX_WEIGHT_OVERCOMMIT) as u64))
            }
            // Nothing known about the card: the declared value is all there is.
            (declared, vram) => declared.or(vram),
        }
    }
}

fn default_parallelism() -> usize {
    1
}

fn default_enabled() -> bool {
    true
}

/// One rung of the context ladder, and whether the fleet can hold it.
#[derive(Clone, Debug, Serialize)]
pub struct TierFit {
    pub num_ctx: u32,
    /// Weights plus headroom at this window. `None` when the model's size is
    /// not known yet -- `/api/tags` has not been read.
    pub footprint_bytes: Option<u64>,
    /// The worker this rung would live on, or `None` if none has room left.
    pub resident_on: Option<String>,
}

/// What [`OllamaPool::tier_capacity`] answers. Diagnostic only.
#[derive(Clone, Debug, Serialize)]
pub struct TierCapacity {
    pub model: String,
    pub model_bytes: Option<u64>,
    pub configured_tiers: usize,
    /// How many rungs, counting from the smallest, the fleet can hold at once.
    /// Fewer than `configured_tiers` means the rungs above are paid for in
    /// reloads.
    pub sustainable_tiers: usize,
    pub tiers: Vec<TierFit>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct OllamaEndpointStatus {
    pub name: String,
    pub url: String,
    pub loaded_model: Option<String>,
    /// The window each loaded model is resident at, in the same order.
    pub loaded_context: Vec<(String, Option<u32>)>,
    pub free_gpu_bytes: Option<u64>,
    /// Largest footprint this endpoint accepts, so the placement rule can be
    /// read off the status rather than inferred from the config file.
    pub model_ceiling_bytes: Option<u64>,
    /// Concurrent requests this endpoint accepts.
    ///
    /// Reported for the same reason as the ceiling: it decides how much of the
    /// pool's capacity a worker is, and the only way to know it was to read
    /// infra.toml as root. Its absence here is why a session on 2026-09-28
    /// computed the pool's capacity as 2 while it was 3, and drew the
    /// utilisation figure from it.
    pub max_parallel: usize,
    pub inference_running: bool,
    pub enabled: bool,
    pub last_error: Option<String>,
}

struct Endpoint {
    config: OllamaEndpointConfig,
    base_url: String,
    slots: Arc<Semaphore>,
    running: Arc<AtomicUsize>,
    /// Requests parked waiting for *this* worker to free a permit.
    ///
    /// The pool's queue gauge is global and cannot answer the question the
    /// placement decision asks, which is about one worker: waiting behind two
    /// requests for a resident is a different trade-off from waiting behind
    /// none, and the global number is the same in both cases.
    waiting: Arc<AtomicUsize>,
    status: Arc<Mutex<OllamaEndpointStatus>>,
    enabled: Arc<std::sync::atomic::AtomicBool>,
}

/// Counts one request as waiting for a given worker, and stops counting it on
/// every exit path -- including the cancellation that a `timeout` produces.
///
/// A counter incremented and decremented by hand leaks on the path nobody
/// thought about, and a leaked waiter is worse than no counter at all: it
/// makes the pool believe a worker is contended for ever and send everything
/// elsewhere.
struct WaitingFor(Arc<AtomicUsize>);

impl WaitingFor {
    fn enter(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(Arc::clone(counter))
    }
}

impl Drop for WaitingFor {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Owns an acquired inference slot and releases both gauges even when the
/// surrounding future is cancelled.
struct InferenceLease {
    permit: Option<OwnedSemaphorePermit>,
    endpoint_running: Arc<AtomicUsize>,
    endpoint_status: Arc<Mutex<OllamaEndpointStatus>>,
    pool_in_flight: Arc<AtomicUsize>,
    changed: Arc<Notify>,
}

/// Accounts one request waiting for a semaphore.  The previous implementation
/// decremented `queued` only on the success path.  A cancelled future, a
/// permanently unavailable endpoint, or a circuit-breaker error could leave
/// the gauge elevated forever.
struct InferenceQueueLease {
    queued: bool,
    queue: Arc<AtomicUsize>,
}

impl InferenceQueueLease {
    fn new(queue: Arc<AtomicUsize>) -> Self {
        Self {
            queued: false,
            queue,
        }
    }

    fn enter(&mut self) {
        if !self.queued {
            self.queued = true;
            let depth = self.queue.fetch_add(1, Ordering::Relaxed) + 1;
            crate::metrics::set_inference_queue(depth);
            crate::metrics::record_inference_queue_enter();
            tracing::debug!(
                queue_depth = depth,
                "inference request entered GPU wait queue"
            );
        }
    }

    fn leave(&mut self) {
        if self.queued {
            self.queued = false;
            let depth = self.queue.fetch_sub(1, Ordering::Relaxed) - 1;
            crate::metrics::set_inference_queue(depth);
            crate::metrics::record_inference_queue_leave();
            tracing::debug!(queue_depth = depth, "inference request left GPU wait queue");
        }
    }
}

impl Drop for InferenceQueueLease {
    fn drop(&mut self) {
        if self.queued {
            crate::metrics::record_inference_queue_cancel();
        }
        self.leave();
    }
}

impl Drop for InferenceLease {
    fn drop(&mut self) {
        // Dropping the semaphore permit releases capacity. Keep the counters
        // in lockstep even when tokio aborts the owner before the normal
        // async release path can run.
        self.permit.take();
        let running = self.endpoint_running.fetch_sub(1, Ordering::Relaxed) - 1;
        let active = self.pool_in_flight.fetch_sub(1, Ordering::Relaxed) - 1;
        crate::metrics::set_inference_in_flight(active);
        if let Ok(mut status) = self.endpoint_status.try_lock() {
            status.inference_running = running > 0;
        }
        self.changed.notify_waiters();
    }
}

/// A live in-memory table of configured Ollama workers.
#[derive(Clone)]
pub struct OllamaPool {
    endpoints: Arc<Vec<Endpoint>>,
    changed: Arc<Notify>,
    /// Number of requests currently waiting for an endpoint semaphore.
    queued: Arc<AtomicUsize>,
    /// Number of requests currently holding an endpoint semaphore.
    in_flight: Arc<AtomicUsize>,
    /// Model name to size on disk, learned from `/api/tags` while polling.
    ///
    /// Weights only -- the KV cache sits on top of this -- so it is a lower
    /// bound on what a model needs, which is the right direction for a rule
    /// that decides whether a worker is too small.
    model_sizes: Arc<Mutex<HashMap<String, u64>>>,
    /// Which worker each `{model, num_ctx}` belongs to, from the last ladder
    /// derivation. Empty until `apply_adaptive_tiers` has run.
    ///
    /// Keyed by the pair, not by the window. It was the window alone, and the
    /// map is only filled for the default model — so a qwen3.5:4b call at 4096
    /// matched the *9b*'s worker for 4096 and went there, evicting the 9b it
    /// held. Four such calls cost tower 46% of its GPU time on 2026-09-29.
    /// Ollama keys a runner by model; so must anything that decides where one
    /// should live.
    tier_assignment: Arc<Mutex<HashMap<(String, u32), String>>>,
    blocked_combinations: Arc<Mutex<HashMap<InferenceCombination, BlockedCombination>>>,
    timing_profiles: Arc<Mutex<HashMap<(String, String), TimingProfile>>>,
}

impl OllamaPool {
    /// Number of requests currently waiting for a capable endpoint slot.
    pub fn queue_depth(&self) -> usize {
        self.queued.load(Ordering::Relaxed)
    }
}

impl OllamaPool {
    pub fn new(configs: Vec<OllamaEndpointConfig>) -> Self {
        let endpoints = configs
            .into_iter()
            .map(|config| {
                let base_url = normalize_url(&config.url);
                // Say it out loud. A clamped entry is a configuration mistake,
                // and silently correcting one leaves the file claiming
                // something the pool does not do.
                if let (Some(declared), Some(ceiling)) =
                    (config.max_model_bytes, config.model_ceiling())
                    && declared > ceiling
                {
                    tracing::warn!(
                        endpoint = %config.name,
                        declared_bytes = declared,
                        gpu_memory_bytes = ?config.gpu_memory_bytes,
                        ceiling_bytes = ceiling,
                        "max_model_bytes exceeds {MAX_WEIGHT_OVERCOMMIT}x the declared VRAM; \
                         clamped -- a model this far past the card runs on the CPU"
                    );
                }
                // So a call that reaches the metrics without its name is still
                // attributed to this worker rather than to its own URL.
                crate::metrics::register_endpoint(&base_url, &config.name);
                let status = OllamaEndpointStatus {
                    name: config.name.clone(),
                    url: base_url.clone(),
                    model_ceiling_bytes: config.model_ceiling(),
                    max_parallel: config.max_parallel.max(1),
                    ..Default::default()
                };
                let enabled = Arc::new(std::sync::atomic::AtomicBool::new(config.enabled));
                Endpoint {
                    waiting: Arc::new(AtomicUsize::new(0)),
                    slots: Arc::new(Semaphore::new(config.max_parallel.max(1))),
                    running: Arc::new(AtomicUsize::new(0)),
                    config,
                    base_url,
                    status: Arc::new(Mutex::new(status)),
                    enabled,
                }
            })
            .collect();
        Self {
            endpoints: Arc::new(endpoints),
            changed: Arc::new(Notify::new()),
            queued: Arc::new(AtomicUsize::new(0)),
            in_flight: Arc::new(AtomicUsize::new(0)),
            model_sizes: Arc::new(Mutex::new(HashMap::new())),
            tier_assignment: Arc::new(Mutex::new(HashMap::new())),
            blocked_combinations: Arc::new(Mutex::new(HashMap::new())),
            timing_profiles: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.endpoints.is_empty()
    }

    /// Start low-cost telemetry polling for loaded model and free VRAM state.
    pub fn start_monitor(&self) {
        let pool = self.clone();
        tokio::spawn(async move {
            loop {
                pool.refresh_all().await;
                tokio::time::sleep(Duration::from_secs(10)).await;
            }
        });
    }

    pub async fn statuses(&self) -> Vec<OllamaEndpointStatus> {
        let mut result = Vec::with_capacity(self.endpoints.len());
        for endpoint in self.endpoints.iter() {
            let mut status = endpoint.status.lock().await.clone();
            status.enabled = endpoint.enabled.load(Ordering::Relaxed);
            result.push(status);
        }
        result
    }

    /// Seed a model's weight for tests and for `--nocapture` demonstrations,
    /// so `tier_capacity` can be exercised without an Ollama to ask.
    #[cfg(test)]
    pub async fn insert_model_size_for_test(&self, model: &str, bytes: u64) {
        self.model_sizes
            .lock()
            .await
            .insert(model.to_string(), bytes);
    }

    /// Narrow the ladder to what this fleet can keep resident, and return it.
    ///
    /// Read once at startup and again whenever the roster changes. It needs
    /// the model's weight, which arrives with the first `/api/tags`, so a call
    /// before that leaves the ladder alone rather than narrowing it on a
    /// guess: `tier_capacity` answers 0 sustainable when the weight is
    /// unknown, and `set_context_tiers` refuses fewer than two rungs — but
    /// answering 2 by clamping would be a real narrowing built on nothing.
    pub async fn apply_adaptive_tiers(&self, model: &str) -> Option<Vec<u32>> {
        let capacity = self.tier_capacity(model).await;
        capacity.model_bytes?;
        let chosen = crate::adaptive_tiers(capacity.sustainable_tiers);
        // The allocation is not only a diagnostic: it says which worker each
        // window should live on, and the ranking follows it. Without this the
        // sort fell through to smallest-capacity-first and sent the *largest*
        // window to the *smallest* card -- tower took 88% of the 32768 calls
        // on 2026-09-29, spilling 2.1 GB past its 8 GB every time, while desktop
        // and its 16 GB served 4096.
        {
            let mut assignment = self.tier_assignment.lock().await;
            assignment.clear();
            for tier in &capacity.tiers {
                if let Some(worker) = &tier.resident_on {
                    assignment.insert((model.to_string(), tier.num_ctx), worker.clone());
                }
            }
        }
        Some(crate::set_context_tiers(chosen))
    }

    /// How many context tiers this fleet can actually keep resident.
    ///
    /// **Read-only. Nothing places a call by this.** It exists to test an
    /// analysis before acting on it: an Ollama instance is keyed by
    /// `{model, num_ctx}`, so a ladder with more rungs than the fleet can hold
    /// instances guarantees an eviction on every rung past the last. Measured
    /// on 2026-09-28 with four rungs and two workers of one instance each,
    /// tower spent 46% of its wall time loading — about 21s per reload.
    ///
    /// The allocation is first-fit over the ladder, smallest rung first: each
    /// tier takes the first worker with room left for it, and a tier that
    /// finds none is unsustainable along with every rung above it. First-fit
    /// **One rung per worker.** Ollama keys a loaded runner by model, not by
    /// `{model, num_ctx}`: measured on 2026-09-29, two *different* models sat
    /// on one worker at once, while the same model asked for at 2048 and then
    /// at 8192 left a single instance at 8192 — the second request evicted the
    /// first rather than joining it. A worker therefore holds one window of a
    /// model however much VRAM is left over, and capacity is a count of
    /// workers, not a packing of footprints.
    ///
    /// This packed footprints until that was measured, and answered 4 of 4 for
    /// qwen3.5:4b with three rungs stacked on desktop. The count was wrong and
    /// the reason it gave was wronger.
    ///
    /// **Extremes first, inwards.** With fewer workers than rungs, what the
    /// fleet should keep resident is the *range* — the cheapest rung and the
    /// one that covers the largest prompts — and only then the middle. Claiming
    /// smallest-first instead left the top rung to nobody, so every large
    /// prompt reloaded while three near-identical small windows sat resident.
    ///
    /// Each rung takes the **smallest** free worker that can hold it, not the
    /// first. A big rung only fits on a big worker, so letting a small rung
    /// take one is how a fleet ends up unable to place its largest window with
    /// capacity to spare — the same best-fit reasoning the bootstrap ranking
    /// uses.
    pub async fn tier_capacity(&self, model: &str) -> TierCapacity {
        let weights = self.model_size(model).await;
        let mut workers: Vec<(String, u64)> = Vec::new();
        for endpoint in self.endpoints.iter() {
            if !endpoint.enabled.load(Ordering::Relaxed) {
                continue;
            }
            let Some(ceiling) = endpoint.config.model_ceiling() else {
                continue;
            };
            // The same hard gate placement uses: weights alone, so a worker
            // that can never run this model is not counted as capacity.
            if weights.is_some_and(|w| w > ceiling) {
                continue;
            }
            workers.push((endpoint.config.name.clone(), ceiling));
        }
        // Smallest capacity first, so best-fit is `find` rather than a scan.
        workers.sort_by_key(|(_, ceiling)| *ceiling);
        let mut holders: Vec<Option<String>> = vec![None; crate::CONTEXT_TIERS.len()];
        let mut taken: Vec<String> = Vec::new();
        let mut sustainable = 0usize;
        for index in claim_order(crate::CONTEXT_TIERS.len()) {
            let num_ctx = crate::CONTEXT_TIERS[index];
            let Some(needed) =
                weights.map(|w| w + crate::inference_headroom_bytes(w, Some(num_ctx)))
            else {
                continue;
            };
            // Everything free that can hold this rung at all. The hard gate is
            // capacity -- a window that does not fit is not a candidate
            // however fast the card is.
            let fits: Vec<String> = workers
                .iter()
                .filter(|(name, ceiling)| !taken.contains(name) && *ceiling >= needed)
                .map(|(name, _)| name.clone())
                .collect();
            // Among those, the one measured cheapest *at this window*. VRAM
            // decides what holds; it does not decide what is fast, and until
            // 2026-10-01 this took the smallest card that fit and so handed
            // the largest window to the 16 GB desktop, which serves it in 20.0s
            // against tower's 4.3s. The ladder then had its most expensive
            // rung on its slowest worker, and `decide` spent the run correctly
            // refusing to use it -- leaving one worker for the window and a
            // 9.07s queue.
            //
            // Smallest-fit remains the answer with nothing measured: on a cold
            // fleet it is still right to leave the large cards for what only
            // they can hold.
            let chosen =
                crate::metrics::fastest_at(&fits, num_ctx).or_else(|| fits.first().cloned());
            if let Some(name) = chosen {
                taken.push(name.clone());
                holders[index] = Some(name);
                sustainable += 1;
            }
        }
        let tiers: Vec<TierFit> = crate::CONTEXT_TIERS
            .iter()
            .enumerate()
            .map(|(index, &num_ctx)| TierFit {
                num_ctx,
                footprint_bytes: weights
                    .map(|w| w + crate::inference_headroom_bytes(w, Some(num_ctx))),
                resident_on: holders[index].clone(),
            })
            .collect();
        TierCapacity {
            model: model.to_string(),
            model_bytes: weights,
            configured_tiers: crate::CONTEXT_TIERS.len(),
            sustainable_tiers: sustainable,
            tiers,
        }
    }

    pub fn set_endpoint_enabled(&self, name: &str, enabled: bool) -> bool {
        if let Some(endpoint) = self
            .endpoints
            .iter()
            .find(|endpoint| endpoint.config.name.eq_ignore_ascii_case(name))
        {
            endpoint.enabled.store(enabled, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    async fn refresh_all(&self) {
        for endpoint in self.endpoints.iter() {
            self.refresh(endpoint).await;
        }
        self.changed.notify_waiters();
    }

    async fn refresh(&self, endpoint: &Endpoint) {
        match api::running_models(&endpoint.base_url).await {
            Ok(models) => {
                let loaded_model = models.first().map(|m| {
                    if models.len() == 1 {
                        m.name.clone()
                    } else {
                        models
                            .iter()
                            .map(|m| m.name.as_str())
                            .collect::<Vec<_>>()
                            .join(",")
                    }
                });
                let used_vram = models
                    .iter()
                    .map(|model| model.size_vram)
                    .fold(0u64, u64::saturating_add);
                let free_gpu_bytes = endpoint
                    .config
                    .gpu_memory_bytes
                    .map(|total| total.saturating_sub(used_vram));
                let mut status = endpoint.status.lock().await;
                status.loaded_context = models
                    .iter()
                    .map(|m| (m.name.clone(), m.context_length))
                    .collect();
                status.loaded_model = loaded_model;
                status.free_gpu_bytes = free_gpu_bytes;
                status.last_error = None;
                drop(status);

                // Learn what each model weighs while we are already polling.
                // Placement needs a size *before* the first request to a model,
                // so it cannot wait for ensure_model_on to discover one.
                if let Ok(models) = api::list_models(&endpoint.base_url).await {
                    let mut sizes = self.model_sizes.lock().await;
                    for model in models {
                        sizes
                            .entry(model.name)
                            .and_modify(|known| *known = (*known).max(model.size))
                            .or_insert(model.size);
                    }
                }
            }
            Err(error) => {
                let mut status = endpoint.status.lock().await;
                status.last_error = Some(error.to_string());
            }
        }
    }

    /// What a model weighs, if polling has seen it.
    ///
    /// `None` means unknown, and an unknown model is allowed everywhere: a pool
    /// that refused to place a model it has never heard of would be unusable on
    /// the first request, and the monitor fills this in within ten seconds.
    async fn model_size(&self, model: &str) -> Option<u64> {
        let sizes = self.model_sizes.lock().await;
        if let Some(size) = sizes.get(model) {
            return Some(*size);
        }
        // `/api/tags` reports `qwen3.5:9b`; callers may say `qwen3.5`.
        let qualified = format!("{model}:latest");
        sizes.get(&qualified).copied()
    }

    async fn timing_profile(&self, endpoint: &str, model: &str) -> Option<TimingProfile> {
        self.timing_profiles
            .lock()
            .await
            .get(&(endpoint.to_string(), model.to_string()))
            .copied()
    }

    async fn update_timing_profile(&self, endpoint: &str, model: &str, timing: &LlmTiming) {
        if timing.prompt_eval_count == 0 && timing.eval_count == 0 {
            return;
        }
        let mut profiles = self.timing_profiles.lock().await;
        let profile = profiles
            .entry((endpoint.to_string(), model.to_string()))
            .or_insert(TimingProfile {
                prefill_tokens_per_second: 1_200.0,
                decode_tokens_per_second: 35.0,
                output_tokens: f64::from(TYPICAL_OUTPUT_TOKENS),
            });
        profile.update(
            timing.prompt_eval_count,
            timing.prompt_eval_duration_ns,
            timing.eval_count,
            timing.eval_duration_ns,
        );
    }

    async fn block_combination(
        &self,
        endpoint: &Endpoint,
        model: &str,
        options: Option<&api::ChatOptions>,
        elapsed: Duration,
        cooldown: Duration,
    ) {
        let Some(options) = options else { return };
        let combination = InferenceCombination {
            endpoint: endpoint.config.name.clone(),
            model: model.to_string(),
            num_ctx: options.num_ctx.unwrap_or_default(),
            num_predict: options.num_predict.unwrap_or_default(),
        };
        let Some(entry) = ban_entry(&combination, cooldown) else {
            tracing::warn!(
                endpoint = %combination.endpoint,
                model = %combination.model,
                num_ctx = combination.num_ctx,
                num_predict = combination.num_predict,
                elapsed_ms = elapsed.as_millis() as u64,
                "inference combination failed at the floor; not banning what there is no smaller \
                 version of"
            );
            return;
        };
        self.blocked_combinations
            .lock()
            .await
            .insert(combination.clone(), entry);
        tracing::warn!(
            endpoint = %combination.endpoint,
            model = %combination.model,
            num_ctx = combination.num_ctx,
            num_predict = combination.num_predict,
            elapsed_ms = elapsed.as_millis() as u64,
            cooldown_secs = cooldown.as_secs(),
            shadow_ban = cooldown == SHADOW_BAN_TIMEOUT,
            "inference combination disabled after GPU placement failure or excessive latency"
        );
    }

    fn candidates(&self, preferred: Option<&str>) -> Vec<&Endpoint> {
        let preferred = preferred.map(normalize_url);
        let mut candidates: Vec<_> = self
            .endpoints
            .iter()
            .filter(|e| e.enabled.load(Ordering::Relaxed))
            .filter(|e| preferred.as_deref().is_none_or(|url| url == e.base_url))
            .collect();
        candidates.sort_by_key(|e| std::cmp::Reverse(e.config.gpu_memory_bytes.unwrap_or(0)));
        candidates
    }

    /// Reserve a slot on an endpoint that can actually hold `model`.
    ///
    /// Two different questions, deliberately kept apart.
    ///
    /// **The hard limit is the weights**, against `max_model_bytes`. That is a
    /// number we read from `/api/tags`, identical on every worker, and it is
    /// what the original bug was about: capacity used to be only a sort key, so
    /// once the larger workers were busy a request fell through to whatever was
    /// free -- which is how a 6.6 GB model was started on a 4 GB card. An
    /// endpoint whose ceiling is below the weights is never chosen, even when
    /// it is the only one idle.
    ///
    /// **The full footprint is only a preference.** Weights understate what a
    /// model costs -- 6.6 GB of weights is 11.3 GB resident at a 65536 window
    /// -- so a worker where the whole thing fits is ranked ahead of one where
    /// only the weights do. It is not a constraint because the estimate is
    /// calibrated on a single model: applied as a gate it refused devstral:24b
    /// on a 16 GB card where it demonstrably ran at 14.3 GB resident,
    /// overestimating by 80% on an architecture with different attention.
    /// Ranking is where a good-but-uncertain estimate belongs.
    async fn acquire(
        &self,
        preferred: Option<&str>,
        model: &str,
    ) -> Result<(&Endpoint, OwnedSemaphorePermit)> {
        self.acquire_with_options(preferred, model, None).await
    }

    async fn acquire_with_options(
        &self,
        preferred: Option<&str>,
        model: &str,
        options: Option<&api::ChatOptions>,
    ) -> Result<(&Endpoint, OwnedSemaphorePermit)> {
        if self.endpoints.is_empty() {
            bail!("no Ollama endpoints are configured");
        }
        let weights = self.model_size(model).await;
        let assignment = self.tier_assignment.lock().await.clone();
        // The window this call asked for, not the cap: a worker that cannot
        // hold the model at 65536 may hold it comfortably at 8192, and ranking
        // it as if every call were the largest one is how laptop came to sit
        // idle behind two workers that were banning each other.
        let requested_ctx = options.and_then(|options| options.num_ctx);
        let footprint = weights.map(|w| w + crate::inference_headroom_bytes(w, requested_ctx));
        let mut queue_lease = InferenceQueueLease::new(self.queued.clone());
        loop {
            let mut candidates = Vec::new();
            let mut too_small = Vec::new();
            let mut blocked = Vec::new();
            let mut blocked_wait: Option<Duration> = None;
            for endpoint in self.candidates(preferred) {
                let combination = options.map(|options| InferenceCombination {
                    endpoint: endpoint.config.name.clone(),
                    model: model.to_string(),
                    num_ctx: options.num_ctx.unwrap_or_default(),
                    num_predict: options.num_predict.unwrap_or_default(),
                });
                if let Some(combination) = combination {
                    let mut blocked_map = self.blocked_combinations.lock().await;
                    let now = Instant::now();
                    blocked_map.retain(|_, entry| entry.until > now);
                    let blocked_match = blocked_map
                        .iter()
                        .find(|(blocked, entry)| {
                            blocked.endpoint == combination.endpoint
                                && blocked.model == combination.model
                                && (*blocked == &combination
                                    || (entry.shadow_ban
                                        && shadow_ban_covers(blocked, &combination)))
                        })
                        .map(|(blocked, entry)| {
                            (
                                entry.until,
                                blocked.num_ctx,
                                blocked.num_predict,
                                blocked.num_ctx != combination.num_ctx
                                    || blocked.num_predict != combination.num_predict,
                            )
                        });
                    if let Some((until, blocked_ctx, blocked_predict, inherited)) = blocked_match {
                        let remaining = until.saturating_duration_since(now).as_secs();
                        if inherited {
                            tracing::debug!(
                                endpoint = %endpoint.config.name,
                                model,
                                num_ctx = combination.num_ctx,
                                num_predict = combination.num_predict,
                                shadow_ctx = blocked_ctx,
                                shadow_predict = blocked_predict,
                                "endpoint skipped because workload is covered by a shadow ban"
                            );
                        }
                        blocked_wait = Some(
                            blocked_wait.map_or(until.saturating_duration_since(now), |wait| {
                                wait.min(until.saturating_duration_since(now))
                            }),
                        );
                        drop(blocked_map);
                        blocked.push(format!(
                            "{} (combination disabled, {}s remaining; ctx={}, predict={}{})",
                            endpoint.config.name,
                            remaining,
                            combination.num_ctx,
                            combination.num_predict,
                            if inherited {
                                format!(
                                    "; shadow-ban covers ctx={}, predict={}",
                                    blocked_ctx, blocked_predict
                                )
                            } else {
                                String::new()
                            }
                        ));
                        continue;
                    }
                }
                let status = endpoint.status.lock().await;
                if status.last_error.is_some() {
                    continue;
                }
                drop(status);
                let ceiling = endpoint.config.model_ceiling();
                if let (Some(weights), Some(ceiling)) = (weights, ceiling)
                    && weights > ceiling
                {
                    too_small.push((endpoint.config.name.as_str(), ceiling));
                    continue;
                }
                // Does the context fit too, or will this one spill to the CPU?
                let roomy = match (footprint, ceiling) {
                    (Some(footprint), Some(ceiling)) => footprint <= ceiling,
                    // Nothing known either way: neither preferred nor penalised.
                    _ => true,
                };
                let status = endpoint.status.lock().await;
                let available = status
                    .free_gpu_bytes
                    .or(endpoint.config.gpu_memory_bytes)
                    .unwrap_or(0);
                let resident = residency_rank(&status, model, options.and_then(|o| o.num_ctx));
                // Holds nothing at all, so loading here evicts nothing.
                let empty = status.loaded_model.is_none() && status.loaded_context.is_empty();
                // Capacity, not free VRAM: the question at bootstrap is which
                // worker this model should live on, and that is the smallest
                // one it fits in.
                let capacity = ceiling
                    .or(endpoint.config.gpu_memory_bytes)
                    .unwrap_or(u64::MAX);
                // The window this call asks for belongs to a worker, and this
                // is that worker. Above capacity in the sort, so a request
                // goes where its window lives rather than to the smallest card
                // that happens to fit it.
                let assigned = options
                    .and_then(|o| o.num_ctx)
                    .and_then(|num_ctx| assignment.get(&(model.to_string(), num_ctx)))
                    .is_some_and(|worker| *worker == endpoint.config.name);
                candidates.push((
                    endpoint, roomy, resident, assigned, capacity, available, empty,
                ));
            }
            if candidates.is_empty() {
                if options
                    .is_some_and(|value| value.num_predict.is_some_and(|predict| predict <= 512))
                    && let Some(wait) = blocked_wait
                {
                    // Before waiting out the cooldown, see whether a smaller
                    // window is free. `num_predict` has already been halved as
                    // far as it goes, so the only thing left to give is
                    // context — and the pool must not take that itself: the
                    // prompt was built for the larger window and lowering
                    // `num_ctx` under it would truncate. Say what is free and
                    // let the caller compact honestly.
                    let requested = options.and_then(|value| value.num_ctx).unwrap_or_default();
                    let predict = options
                        .and_then(|value| value.num_predict)
                        .unwrap_or_default();
                    if requested
                        > crate::context_tiers()
                            .first()
                            .copied()
                            .unwrap_or(crate::CONTEXT_TIERS[0])
                    {
                        let names: Vec<String> = self
                            .candidates(preferred)
                            .iter()
                            .map(|endpoint| endpoint.config.name.clone())
                            .collect();
                        let bans: Vec<InferenceCombination> = {
                            let map = self.blocked_combinations.lock().await;
                            let now = Instant::now();
                            map.iter()
                                .filter(|(ban, entry)| {
                                    entry.until > now && entry.shadow_ban && ban.model == model
                                })
                                .map(|(ban, _)| ban.clone())
                                .collect()
                        };
                        if let Some(largest) =
                            largest_free_tier(&bans, &names, model, requested, predict)
                        {
                            // Returned, and the caller must handle it.
                            // Returning it while nothing did cost the
                            // 2026-09-26 01h05 run 18 exercises: the turn
                            // failed without ever reaching the API, 18 of 20
                            // timeouts with zero inference calls, all after
                            // the first refusal. The handler is
                            // `chat_with_tools_compacting` in the daemon —
                            // this error is only ever an improvement while
                            // something compacts on it.
                            tracing::info!(
                                model,
                                requested,
                                largest,
                                "no endpoint free at this window; asking the caller to compact"
                            );
                            return Err(anyhow::Error::new(ContextTierUnavailable {
                                requested,
                                largest,
                            }));
                        }
                    }
                    let wait = wait.max(Duration::from_millis(50));
                    tracing::info!(
                        model,
                        wait_ms = wait.as_millis() as u64,
                        "minimum num_predict reached; waiting for inference combination cooldown"
                    );
                    tokio::time::sleep(wait).await;
                    continue;
                }
                // Distinguish "nothing is up" from "nothing is big enough":
                // they are different problems and the second one names its way
                // to the fix, which is a max_model_bytes entry or a bigger card.
                if let (Some(weights), false) = (weights, too_small.is_empty()) {
                    let rejected = too_small
                        .iter()
                        .map(|(name, ceiling)| format!("{name} (accepts {ceiling} bytes)"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let blocked = if blocked.is_empty() {
                        String::new()
                    } else {
                        format!("; temporarily excluded: {}", blocked.join(", "))
                    };
                    bail!(
                        "no Ollama endpoint accepts {model}: {weights} bytes of weights; \
                         too small: {rejected}{blocked}; reduce the model, num_ctx, or num_predict"
                    );
                }
                if !blocked.is_empty() {
                    bail!(
                        "no healthy Ollama endpoint is available for {model}; \
                         temporarily excluded: {}; reduce the model, num_ctx, or num_predict",
                        blocked.join(", ")
                    );
                }
                bail!("no healthy Ollama endpoint is available");
            }
            // Room for the context, then whoever already has the model, then
            // free VRAM.
            //
            // Residency sits above free VRAM because a swap is not a rounding
            // error: on 2026-09-28 desktop spent 37% of its inference time
            // loading, with 53% of its calls swapping a model back in at 3.94s
            // apiece, while tower answered 32 of 33 calls with the model
            // already resident at 0.20s. Sending work to the roomiest worker
            // is how a model gets evicted from the one that had it.
            //
            // It also partitions the pool without anyone declaring a policy:
            // whoever holds a model wins its calls and therefore keeps it, so
            // small workers settle on small models and the large ones are left
            // for what only they can hold.
            //
            // Still under `roomy`: a resident model that would spill to the
            // CPU is worse than loading it somewhere it fits.
            //
            // And when nobody holds it -- the bootstrap case, which decides
            // everything after it -- the smallest worker that can take it
            // wins, by capacity and not by free VRAM. Ranking by free VRAM
            // puts every first load on the largest card, which then holds a
            // small model and has to evict it the moment something large
            // arrives. Smallest-fit leaves the large workers for what only
            // they can hold, and residency keeps it there afterwards.
            //
            // Free VRAM stays as the last tiebreak, between workers of the
            // same size.
            candidates.sort_by_key(|(_, roomy, resident, assigned, capacity, available, _)| {
                (
                    std::cmp::Reverse(*roomy),
                    std::cmp::Reverse(*resident),
                    std::cmp::Reverse(*assigned),
                    *capacity,
                    std::cmp::Reverse(*available),
                )
            });
            // Register as a waiter *before* testing the permits.
            // `notify_waiters()` only wakes waiters already registered and
            // leaves no credit behind, and `notified()` only registers when
            // first polled -- i.e. at the `.await` below. A release landing
            // between the scan and that await would be lost, and since nothing
            // is running any more nobody would ever notify again: the task
            // waits for ever, its `InferenceQueueLease` is never dropped, and
            // the queue gauge stays elevated. That is how a daemon came to
            // report queue=1 with in_flight=0 on 2026-09-26, downgrading every
            // agent's power mode by one rung on an idle GPU.
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            // The order above says which worker is *best*; this says whether
            // taking a free one is better than waiting for a busy one. See
            // `decide`: a request placed on a worker holding another window of
            // the same model evicts that window, because Ollama keys a runner
            // by model.
            // Priced at the window this request actually wants: a worker is
            // not one speed, and the difference between its rungs is the
            // whole reason the ladder exists.
            let wanted_ctx = options.and_then(|o| o.num_ctx).unwrap_or(0);
            let placements: Vec<Placement> = candidates
                .iter()
                .map(|(endpoint, _, resident, _, _, _, empty)| Placement {
                    resident: *resident == 2,
                    empty: *empty,
                    free: endpoint.slots.available_permits() > 0,
                    queued: endpoint.waiting.load(Ordering::Relaxed),
                    reload_secs: crate::metrics::cold_load_seconds(&endpoint.config.name),
                    infer_secs: crate::metrics::inference_seconds(
                        &endpoint.config.name,
                        wanted_ctx,
                    ),
                })
                .collect();
            if let Decision::Take(index) = decide(&placements)
                && let Some((endpoint, ..)) = candidates.get(index)
                // `decide` read the permit count; the permit itself may have
                // gone since. Losing the race falls through to the wait below,
                // which rescans -- never to a worker the policy rejected.
                && let Ok(permit) = endpoint.slots.clone().try_acquire_owned()
            {
                queue_lease.leave();
                endpoint.running.fetch_add(1, Ordering::Relaxed);
                let active = self.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
                crate::metrics::set_inference_in_flight(active);
                let mut status = endpoint.status.lock().await;
                status.inference_running = true;
                return Ok((endpoint, permit));
            }
            // Every capable endpoint is busy: wait for a release and retry
            // rather than falling back to one that cannot hold the model.
            queue_lease.enter();
            // Counted against the worker this request is actually waiting for,
            // so the next scan can price its own wait. `WaitingFor` puts it
            // back on every path, including a cancelled future.
            let _waiting = candidates
                .iter()
                .zip(placements.iter())
                .find(|(_, placement)| placement.resident)
                .map(|((endpoint, ..), _)| WaitingFor::enter(&endpoint.waiting));
            // Belt and braces: even a lost wakeup cannot make the wait
            // permanent, the loop just rescans a second later.
            let _ = tokio::time::timeout(QUEUE_WAIT_MAX, notified).await;
        }
    }

    #[allow(dead_code)] // retained for pool-level tests; production uses InferenceLease
    async fn release(&self, endpoint: &Endpoint) {
        let running = endpoint.running.fetch_sub(1, Ordering::Relaxed) - 1;
        let active = self.in_flight.fetch_sub(1, Ordering::Relaxed) - 1;
        crate::metrics::set_inference_in_flight(active);
        let mut status = endpoint.status.lock().await;
        status.inference_running = running > 0;
        self.changed.notify_waiters();
    }

    fn lease(&self, endpoint: &Endpoint, permit: OwnedSemaphorePermit) -> InferenceLease {
        InferenceLease {
            permit: Some(permit),
            endpoint_running: endpoint.running.clone(),
            endpoint_status: endpoint.status.clone(),
            pool_in_flight: self.in_flight.clone(),
            changed: self.changed.clone(),
        }
    }

    async fn ensure_model_on(endpoint: &Endpoint, model: &str) -> Result<()> {
        let models = api::list_models(&endpoint.base_url).await?;
        let needed = if model.contains(':') {
            model.to_string()
        } else {
            format!("{model}:latest")
        };
        if !models.iter().any(|m| m.name == needed) {
            api::pull_model(&endpoint.base_url, model).await?;
        }
        Ok(())
    }

    pub async fn ensure_running(&self, preferred: Option<&str>) -> Result<()> {
        let candidates = self.candidates(preferred);
        if candidates.is_empty() {
            bail!("configured Ollama endpoint is not in the endpoint pool");
        }
        for endpoint in candidates {
            if api::running_models(&endpoint.base_url).await.is_ok()
                || reqwest::get(format!("{}/api/tags", endpoint.base_url))
                    .await
                    .is_ok_and(|response| response.status().is_success())
            {
                return Ok(());
            }
        }
        bail!("none of the configured Ollama endpoints are reachable")
    }

    pub async fn ensure_model(&self, preferred: Option<&str>, model: &str) -> Result<()> {
        let (endpoint, permit) = self.acquire(preferred, model).await?;
        let _lease = self.lease(endpoint, permit);
        let result = Self::ensure_model_on(endpoint, model).await;
        drop(_lease);
        self.refresh(endpoint).await;
        result
    }

    /// Retry transient endpoint failures at the pool level so a request can
    /// be re-queued and placed on another healthy worker.  The HTTP client
    /// already retries within one endpoint; this outer retry is deliberately
    /// separate because repeating on the same unreachable worker is useless.
    pub async fn chat(
        &self,
        preferred: Option<&str>,
        model: &str,
        messages: Vec<ChatMessage>,
        options: Option<api::ChatOptions>,
        think: Option<bool>,
    ) -> Result<(String, LlmTiming)> {
        // At the door of the pool, not at the door of an attempt: a request
        // re-queued after a transient failure waited for every attempt and for
        // the delay between them, and timing from `chat_once` would report
        // only the last one.
        let queued_at = Instant::now();
        let mut last_error = None;
        for attempt in 0..=MAX_POOL_RETRIES {
            match self
                .chat_once(
                    preferred,
                    model,
                    messages.clone(),
                    options.clone(),
                    think,
                    queued_at,
                )
                .await
            {
                Ok(result) => return Ok(result),
                Err(error)
                    if attempt < MAX_POOL_RETRIES && is_transient_inference_error(&error) =>
                {
                    tracing::warn!(
                        model,
                        attempt = attempt + 1,
                        max_retries = MAX_POOL_RETRIES,
                        error = %error,
                        "transient inference failure; re-queuing request"
                    );
                    last_error = Some(error);
                    tokio::time::sleep(POOL_RETRY_DELAY).await;
                }
                Err(error) => return Err(error),
            }
        }
        Err(last_error.expect("pool retry loop must retain its last error"))
    }

    async fn chat_once(
        &self,
        preferred: Option<&str>,
        model: &str,
        messages: Vec<ChatMessage>,
        options: Option<api::ChatOptions>,
        think: Option<bool>,
        queued_at: Instant,
    ) -> Result<(String, LlmTiming)> {
        let mut effective_options = options;
        let (endpoint, permit) = loop {
            match self
                .acquire_with_options(preferred, model, effective_options.as_ref())
                .await
            {
                Ok(value) => break value,
                Err(error) if error.to_string().contains("temporarily excluded") => {
                    let Some(current) = effective_options.as_ref() else {
                        return Err(error);
                    };
                    let Some(reduced) = reduced_options(current) else {
                        return Err(error);
                    };
                    tracing::warn!(
                        model,
                        old_num_ctx = ?current.num_ctx,
                        old_num_predict = ?current.num_predict,
                        new_num_ctx = ?reduced.num_ctx,
                        new_num_predict = ?reduced.num_predict,
                        "reducing num_predict after inference combination rejection"
                    );
                    effective_options = Some(reduced);
                }
                Err(error) => return Err(error),
            }
        };
        let options_for_key = effective_options.clone();
        let timing_profile = self.timing_profile(&endpoint.config.name, model).await;
        let prediction = self.model_size(model).await.and_then(|model_bytes| {
            endpoint.config.gpu_memory_bytes.map(|vram_bytes| {
                let options = effective_options.as_ref();
                let num_ctx = options
                    .and_then(|options| options.num_ctx)
                    .unwrap_or(crate::DEFAULT_CONTEXT_WINDOW);
                // `num_predict` is the ceiling; what gets decoded is what the
                // endpoint has been generating. Passing the ceiling here is the
                // one thing `predictive_inference_time` documents as wrong.
                let ceiling = options
                    .and_then(|options| options.num_predict)
                    .unwrap_or(crate::AGENT_TOOL_NUM_PREDICT_CAP);
                let output_tokens = forecast_output_tokens(timing_profile, ceiling);
                let prompt_tokens = crate::estimate_chat_prompt_tokens(&messages, None);
                timing_profile.map_or_else(
                    || {
                        predictive_inference_time(
                            model_bytes,
                            vram_bytes,
                            num_ctx,
                            prompt_tokens,
                            output_tokens,
                        )
                    },
                    |profile| profile.predict(num_ctx, prompt_tokens, output_tokens),
                )
            })
        });
        // Opened here, not before `acquire_with_options`: that call waits in the
        // queue, and its wait is a property of how loaded the box is, not of the
        // combination. Timing from before it charged a combination for the
        // requests ahead of it -- on 2026-09-26, with --concurrency 5 on one
        // GPU, 8192x768 was banned on all four endpoints inside four minutes
        // while being 49 of 88 offers, each ban concentrating the traffic that
        // made the next one. Model placement stays inside the window because a
        // combination that cannot fit on the GPU is exactly what this bans.
        // The wait is over: the permit is in hand and nothing else stands
        // between here and the request.
        let queue_ns = queued_at.elapsed().as_nanos() as u64;
        crate::metrics::record_queue_wait(model, &endpoint.config.name, queued_at.elapsed());
        let started = Instant::now();
        let _lease = self.lease(endpoint, permit);
        let result = async {
            Self::ensure_model_on(endpoint, model).await?;
            api::chat_with_endpoint_name(
                &endpoint.base_url,
                model,
                messages,
                effective_options,
                think,
                Some(&endpoint.config.name),
            )
            .await
        }
        .await;
        drop(_lease);
        self.refresh(endpoint).await;
        let result = result.map(|(answer, mut timing)| {
            timing.queue_ns = queue_ns;
            (answer, timing)
        });
        if let (Some(predicted), Ok((_, timing))) = (prediction, &result) {
            self.update_timing_profile(&endpoint.config.name, model, timing)
                .await;
            crate::metrics::record_inference_prediction(
                model,
                Some(&endpoint.config.name),
                predicted.as_secs_f64(),
                (timing.prompt_eval_duration_ns + timing.eval_duration_ns) as f64 / 1e9,
            );
        }
        let elapsed = started.elapsed();
        let decode = result
            .as_ref()
            .ok()
            .map(|(_, timing)| (timing.eval_count, timing.tokens_per_second()));
        if let Some(cooldown) = combination_cooldown(result.is_err(), elapsed, prediction, decode) {
            self.block_combination(endpoint, model, options_for_key.as_ref(), elapsed, cooldown)
                .await;
        }
        result
    }

    /// Tool-call variant of [`Self::chat`], with the same endpoint-level
    /// requeue policy for transient failures.
    pub async fn chat_with_tools(
        &self,
        preferred: Option<&str>,
        model: &str,
        messages: Vec<ChatMessage>,
        tools: Option<Vec<Tool>>,
        options: Option<api::ChatOptions>,
    ) -> Result<(LlmResponse, LlmTiming)> {
        // See `chat`: the door of the pool, not the door of an attempt.
        let queued_at = Instant::now();
        let mut last_error = None;
        for attempt in 0..=MAX_POOL_RETRIES {
            match self
                .chat_with_tools_once(
                    preferred,
                    model,
                    messages.clone(),
                    tools.clone(),
                    options.clone(),
                    queued_at,
                )
                .await
            {
                Ok(result) => return Ok(result),
                Err(error)
                    if attempt < MAX_POOL_RETRIES && is_transient_inference_error(&error) =>
                {
                    tracing::warn!(
                        model,
                        attempt = attempt + 1,
                        max_retries = MAX_POOL_RETRIES,
                        error = %error,
                        "transient tool inference failure; re-queuing request"
                    );
                    last_error = Some(error);
                    tokio::time::sleep(POOL_RETRY_DELAY).await;
                }
                Err(error) => return Err(error),
            }
        }
        Err(last_error.expect("pool retry loop must retain its last error"))
    }

    async fn chat_with_tools_once(
        &self,
        preferred: Option<&str>,
        model: &str,
        messages: Vec<ChatMessage>,
        tools: Option<Vec<Tool>>,
        options: Option<api::ChatOptions>,
        queued_at: Instant,
    ) -> Result<(LlmResponse, LlmTiming)> {
        let mut effective_options = options;
        let (endpoint, permit) = loop {
            match self
                .acquire_with_options(preferred, model, effective_options.as_ref())
                .await
            {
                Ok(value) => break value,
                Err(error) if error.to_string().contains("temporarily excluded") => {
                    let Some(current) = effective_options.as_ref() else {
                        return Err(error);
                    };
                    let Some(reduced) = reduced_options(current) else {
                        return Err(error);
                    };
                    tracing::warn!(
                        model,
                        old_num_ctx = ?current.num_ctx,
                        old_num_predict = ?current.num_predict,
                        new_num_ctx = ?reduced.num_ctx,
                        new_num_predict = ?reduced.num_predict,
                        "reducing inference combination after pool rejection"
                    );
                    effective_options = Some(reduced);
                }
                Err(error) => return Err(error),
            }
        };
        let options_for_key = effective_options.clone();
        let timing_profile = self.timing_profile(&endpoint.config.name, model).await;
        let prediction = self.model_size(model).await.and_then(|model_bytes| {
            endpoint.config.gpu_memory_bytes.map(|vram_bytes| {
                let options = effective_options.as_ref();
                let num_ctx = options
                    .and_then(|options| options.num_ctx)
                    .unwrap_or(crate::DEFAULT_CONTEXT_WINDOW);
                // `num_predict` is the ceiling; what gets decoded is what the
                // endpoint has been generating. Passing the ceiling here is the
                // one thing `predictive_inference_time` documents as wrong.
                let ceiling = options
                    .and_then(|options| options.num_predict)
                    .unwrap_or(crate::AGENT_TOOL_NUM_PREDICT_CAP);
                let output_tokens = forecast_output_tokens(timing_profile, ceiling);
                let prompt_tokens = crate::estimate_chat_prompt_tokens(&messages, tools.as_deref());
                timing_profile.map_or_else(
                    || {
                        predictive_inference_time(
                            model_bytes,
                            vram_bytes,
                            num_ctx,
                            prompt_tokens,
                            output_tokens,
                        )
                    },
                    |profile| profile.predict(num_ctx, prompt_tokens, output_tokens),
                )
            })
        });
        // Opened here, not before `acquire_with_options`: that call waits in the
        // queue, and its wait is a property of how loaded the box is, not of the
        // combination. Timing from before it charged a combination for the
        // requests ahead of it -- on 2026-09-26, with --concurrency 5 on one
        // GPU, 8192x768 was banned on all four endpoints inside four minutes
        // while being 49 of 88 offers, each ban concentrating the traffic that
        // made the next one. Model placement stays inside the window because a
        // combination that cannot fit on the GPU is exactly what this bans.
        // The wait is over: the permit is in hand and nothing else stands
        // between here and the request.
        let queue_ns = queued_at.elapsed().as_nanos() as u64;
        crate::metrics::record_queue_wait(model, &endpoint.config.name, queued_at.elapsed());
        let started = Instant::now();
        let _lease = self.lease(endpoint, permit);
        let result = async {
            Self::ensure_model_on(endpoint, model).await?;
            api::chat_with_tools_with_endpoint_name(
                &endpoint.base_url,
                model,
                messages,
                tools,
                effective_options,
                Some(&endpoint.config.name),
            )
            .await
        }
        .await;
        drop(_lease);
        self.refresh(endpoint).await;
        let result = result.map(|(answer, mut timing)| {
            timing.queue_ns = queue_ns;
            (answer, timing)
        });
        if let (Some(predicted), Ok((_, timing))) = (prediction, &result) {
            self.update_timing_profile(&endpoint.config.name, model, timing)
                .await;
            crate::metrics::record_inference_prediction(
                model,
                Some(&endpoint.config.name),
                predicted.as_secs_f64(),
                (timing.prompt_eval_duration_ns + timing.eval_duration_ns) as f64 / 1e9,
            );
        }
        let elapsed = started.elapsed();
        let decode = result
            .as_ref()
            .ok()
            .map(|(_, timing)| (timing.eval_count, timing.tokens_per_second()));
        if let Some(cooldown) = combination_cooldown(result.is_err(), elapsed, prediction, decode) {
            self.block_combination(endpoint, model, options_for_key.as_ref(), elapsed, cooldown)
                .await;
        }
        result
    }
}

/// Whether this call takes its combination out of rotation, and for how long.
///
/// Two questions, and they are not the same one at two thresholds.
///
/// **Does this combination fit on this card?** Answered by the decode rate,
/// and nothing else: spilling to CPU is what makes a model slow per token, so
/// a rate under [`SHADOW_BAN_TOKENS_PER_SECOND`] is the spill itself rather
/// than a symptom that might have another cause. That earns the day-long
/// shadow ban. Wall clock is no longer consulted for it, because a long call
/// is not evidence of anything.
///
/// **Is this endpoint misbehaving right now?** Answered by a failure, or by a
/// call that is slow in absolute terms *and* slow against its own forecast.
/// That earns five minutes, which is cheap enough to spend on a guess.
///
/// `decode` is `(generated tokens, tokens per second)`, absent when the call
/// failed or reported no timing. Absent means no shadow ban: an unmeasured
/// call is not a slow one.
fn combination_cooldown(
    failed: bool,
    elapsed: Duration,
    predicted: Option<Duration>,
    decode: Option<(u32, f64)>,
) -> Option<Duration> {
    if let Some((tokens, rate)) = decode
        && tokens >= SHADOW_BAN_MIN_TOKENS
        && rate < SHADOW_BAN_TOKENS_PER_SECOND
    {
        return Some(SHADOW_BAN_TIMEOUT);
    }
    let elapsed_ms = elapsed.as_secs_f64() * 1_000.0;
    let slower_than_forecast = elapsed_ms > GPU_COMBINATION_LATENCY_LIMIT_MS
        && predicted.is_none_or(|forecast| {
            elapsed.as_secs_f64() > forecast.as_secs_f64() * GPU_COMBINATION_FORECAST_RATIO
        });
    if failed || slower_than_forecast {
        Some(GPU_COMBINATION_COOLDOWN)
    } else {
        None
    }
}

/// Errors for which another endpoint may succeed without changing the
/// request. Configuration and model errors are intentionally excluded.
fn is_transient_inference_error(error: &anyhow::Error) -> bool {
    let message = error.to_string().to_ascii_lowercase();
    [
        "failed to reach ollama",
        "timed out",
        "timeout",
        "connection reset",
        "connection refused",
        "connection closed",
        "broken pipe",
        "returned status 500",
        "returned status 502",
        "returned status 503",
        "returned status 504",
        "temporarily unavailable",
    ]
    .iter()
    .any(|marker| message.contains(marker))
}

fn normalize_url(value: &str) -> String {
    let trimmed = value.trim().trim_end_matches('/');
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

/// The pool cannot place this request at the window it asked for, and a
/// smaller rung is free.
///
/// Returned instead of waiting out a cooldown. The caller owns the messages
/// and is the only one that can make them smaller honestly: the pool lowering
/// `num_ctx` by itself would truncate a prompt that was built for the larger
/// window, which is worse than the wait it avoids.
///
/// `num_predict` is halved first, down to 512, because that costs nothing.
/// This is what comes after that, and it costs a summarising inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextTierUnavailable {
    pub requested: u32,
    pub largest: u32,
}

impl std::fmt::Display for ContextTierUnavailable {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "no endpoint can serve num_ctx={} right now; the largest free rung is {};              compact the request to it and retry",
            self.requested, self.largest
        )
    }
}

impl std::error::Error for ContextTierUnavailable {}

/// The largest rung strictly below `requested` that some endpoint can serve.
///
/// A ban is keyed on `num_ctx * num_predict`, so a lower rung carries a
/// smaller workload and is not covered by the ban that blocked this one. That
/// is the whole reason a tier drop is worth asking for rather than sleeping.
///
/// Free means free *somewhere*: one endpoint with no covering ban is enough,
/// because the request only needs one. Asking every endpoint to agree would
/// keep refusing a rung that three of four could serve.
fn largest_free_tier(
    bans: &[InferenceCombination],
    endpoints: &[String],
    model: &str,
    requested: u32,
    num_predict: u32,
) -> Option<u32> {
    crate::context_tiers()
        .into_iter()
        .rev()
        .filter(|&tier| tier < requested)
        .find(|&tier| {
            endpoints.iter().any(|endpoint| {
                let candidate = InferenceCombination {
                    endpoint: endpoint.clone(),
                    model: model.to_string(),
                    num_ctx: tier,
                    num_predict,
                };
                !bans.iter().any(|ban| shadow_ban_covers(ban, &candidate))
            })
        })
}

fn reduced_options(options: &api::ChatOptions) -> Option<api::ChatOptions> {
    let mut reduced = options.clone();
    if let Some(num_predict) = reduced.num_predict.filter(|value| *value > 512) {
        reduced.num_predict = Some((num_predict / 2).max(512));
        return Some(reduced);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ban(endpoint: &str, num_ctx: u32, num_predict: u32) -> InferenceCombination {
        InferenceCombination {
            endpoint: endpoint.to_string(),
            model: "m".to_string(),
            num_ctx,
            num_predict,
        }
    }

    /// Banning the floor is banning the pool. The bans walked down the ladder
    /// on 2026-09-26 — 25 refusals at 16384 offering 8192, then 10 at 8192
    /// offering 4096 — and each one lasts a day. One more step and there is
    /// nothing to offer, no compaction rescues it, and it stays that way
    /// until tomorrow.
    #[test]
    fn the_floor_is_never_banned() {
        assert!(is_irreducible(&ban("a", 4_096, 256)));
        assert!(
            is_irreducible(&ban("a", 2_048, 8)),
            "the gate's own workload"
        );
        assert!(is_irreducible(&ban("a", 4_096, 8)));
    }

    /// Nothing is recorded for the floor, and the caller writes what this
    /// returns — so a floor check that stopped running would show up here.
    #[test]
    fn the_floor_records_no_ban() {
        assert!(ban_entry(&ban("a", 4_096, 256), SHADOW_BAN_TIMEOUT).is_none());
        assert!(ban_entry(&ban("a", 2_048, 8), GPU_COMBINATION_COOLDOWN).is_none());
        let above = ban_entry(&ban("a", 8_192, 1_024), SHADOW_BAN_TIMEOUT)
            .expect("a combination with a smaller version is bannable");
        assert!(above.shadow_ban, "a day-long cooldown is a shadow ban");
        let brief =
            ban_entry(&ban("a", 8_192, 1_024), GPU_COMBINATION_COOLDOWN).expect("still bannable");
        assert!(!brief.shadow_ban, "a short cooldown is not");
    }

    /// Everything above it stays bannable: a combination that fails and has a
    /// smaller version is exactly what the mechanism is for.
    #[test]
    fn anything_above_the_floor_is_still_bannable() {
        assert!(!is_irreducible(&ban("a", 8_192, 256)));
        assert!(!is_irreducible(&ban("a", 4_096, 1_024)));
        assert!(!is_irreducible(&ban("a", 16_384, 4_096)));
    }

    /// Dimension by dimension and not by `workload`: the product calls
    /// `16384 x 64` the same size as the floor, and a 16384 window is not a
    /// floor by any reading.
    #[test]
    fn a_wide_window_with_a_short_reply_is_not_the_floor() {
        assert_eq!(workload(16_384, 64), workload(4_096, 256));
        assert!(!is_irreducible(&ban("a", 16_384, 64)));
    }

    /// The rung immediately below a banned one is free, because a ban covers
    /// heavier workloads and not lighter ones. This is the whole premise of
    /// asking the caller to compact rather than sleeping.
    #[test]
    fn the_rung_below_a_ban_is_offered() {
        let bans = vec![ban("a", 16_384, 512)];
        let names = vec!["a".to_string()];
        assert_eq!(
            largest_free_tier(&bans, &names, "m", 16_384, 512),
            Some(8_192)
        );
    }

    /// A ban low on the ladder covers everything above it, so the offer has to
    /// drop past it rather than stopping at the first rung down.
    #[test]
    fn a_low_ban_pushes_the_offer_further_down() {
        let bans = vec![ban("a", 8_192, 512)];
        let names = vec!["a".to_string()];
        assert_eq!(
            largest_free_tier(&bans, &names, "m", 32_768, 512),
            Some(4_096)
        );
    }

    /// One endpoint is enough. Requiring every endpoint to be free would keep
    /// refusing a rung that most of the pool could serve.
    #[test]
    fn a_rung_free_on_one_endpoint_is_free() {
        let bans = vec![ban("a", 4_096, 512)];
        let names = vec!["a".to_string(), "b".to_string()];
        assert_eq!(
            largest_free_tier(&bans, &names, "m", 16_384, 512),
            Some(8_192)
        );
    }

    /// Nothing below the bottom rung, and nothing to offer when every rung is
    /// covered — the caller is told to wait rather than handed an impossible
    /// target.
    #[test]
    fn there_is_no_offer_below_the_bottom_rung() {
        let names = vec!["a".to_string()];
        assert_eq!(largest_free_tier(&[], &names, "m", 4_096, 512), None);
        let bans = vec![ban("a", 4_096, 512)];
        assert_eq!(largest_free_tier(&bans, &names, "m", 32_768, 512), None);
    }

    /// A ban on another model says nothing about this one.
    #[test]
    fn a_ban_on_another_model_does_not_narrow_the_offer() {
        let mut other = ban("a", 4_096, 512);
        other.model = "other".to_string();
        let names = vec!["a".to_string()];
        assert_eq!(
            largest_free_tier(&[other], &names, "m", 16_384, 512),
            Some(8_192)
        );
    }

    #[test]
    fn transient_endpoint_errors_are_requeued() {
        for message in [
            "failed to reach Ollama API: connection refused",
            "Ollama /api/chat returned status 500: worker unavailable",
            "request timed out",
            "connection reset by peer",
        ] {
            assert!(
                is_transient_inference_error(&anyhow::anyhow!(message)),
                "{message}"
            );
        }
    }

    #[test]
    fn permanent_inference_errors_are_not_requeued() {
        for message in [
            "Ollama /api/chat returned status 400: model does not support tools",
            "no Ollama endpoint accepts model: 123 bytes of weights",
            "context exceeds num_ctx: estimated 9000 tokens > 4096",
        ] {
            assert!(
                !is_transient_inference_error(&anyhow::anyhow!(message)),
                "{message}"
            );
        }
    }

    const GB: u64 = 1024 * 1024 * 1024;

    /// The status is what a reader has instead of root on the config file.
    #[test]
    fn the_status_reports_what_decides_placement_and_capacity() {
        let pool = OllamaPool::new(vec![
            OllamaEndpointConfig {
                name: "tower".into(),
                url: "192.0.2.126:11434".into(),
                enabled: true,
                gpu_memory_bytes: Some(8_000_000_000),
                max_model_bytes: Some(12_000_000_000),
                max_parallel: 1,
            },
            OllamaEndpointConfig {
                name: "desktop".into(),
                url: "127.0.0.1:11434".into(),
                enabled: true,
                gpu_memory_bytes: Some(17_179_869_184),
                max_model_bytes: None,
                max_parallel: 2,
            },
        ]);
        let seen: Vec<(String, Option<u64>, usize)> = pool
            .endpoints
            .iter()
            .map(|e| {
                let status = e.status.blocking_lock();
                (
                    status.name.clone(),
                    status.model_ceiling_bytes,
                    status.max_parallel,
                )
            })
            .collect();
        assert_eq!(
            seen,
            vec![
                // 12e9 is exactly 1.5x the declared VRAM, so it survives the clamp.
                ("tower".to_string(), Some(12_000_000_000), 1),
                ("desktop".to_string(), Some(17_179_869_184), 2),
            ]
        );
    }

    /// The fleet of 2026-09-28, against the ladder it was running.
    ///
    /// desktop 17.18 GB and tower 12.0 GB, qwen3.5:9b at 6.59 GB of weights:
    /// two workers of one instance each against four rungs. The two rungs
    /// above are paid for in reloads, which is what 46% of tower's wall time
    /// went to.
    #[tokio::test]
    async fn a_fleet_of_two_cannot_hold_four_rungs() {
        let pool = OllamaPool::new(vec![
            OllamaEndpointConfig {
                name: "desktop".into(),
                url: "127.0.0.1:11434".into(),
                enabled: true,
                gpu_memory_bytes: Some(17_179_869_184),
                max_model_bytes: None,
                max_parallel: 1,
            },
            OllamaEndpointConfig {
                name: "tower".into(),
                url: "192.0.2.126:11434".into(),
                enabled: true,
                gpu_memory_bytes: Some(8_000_000_000),
                max_model_bytes: Some(12_000_000_000),
                max_parallel: 1,
            },
        ]);
        pool.model_sizes
            .lock()
            .await
            .insert("qwen3.5:9b".to_string(), 6_590_000_000);

        let capacity = pool.tier_capacity("qwen3.5:9b").await;
        assert_eq!(capacity.configured_tiers, 4);
        assert_eq!(capacity.sustainable_tiers, 2, "{:#?}", capacity.tiers);
        // Largest first, straight down: 32768 picks the smallest worker that
        // still holds it (tower, 12.0 GB against desktop's 17.18), 16384 takes
        // desktop, and the two cheapest rungs have no worker left.
        //
        // The pair lost used to be the middle. It is now the bottom, because
        // the traffic says the bottom is what nobody uses: on this very fleet,
        // 90.6% of calls ran at 32768 and 9.4% at 4096, while 95.6% of all
        // calls filled under half their window. A five-thousand-token prompt
        // does not fit 4096 and had nowhere to go but the top rung.
        assert_eq!(capacity.tiers[3].resident_on.as_deref(), Some("tower"));
        assert_eq!(capacity.tiers[2].resident_on.as_deref(), Some("desktop"));
        assert_eq!(capacity.tiers[0].resident_on, None);
        assert_eq!(capacity.tiers[1].resident_on, None);
    }

    /// Best-fit matters as soon as a worker can hold some rungs and not
    /// others: a small rung taking the only big card is how a fleet ends up
    /// unable to place its largest window with capacity to spare.
    #[tokio::test]
    async fn a_small_rung_does_not_take_the_only_worker_that_fits_the_large_one() {
        let pool = OllamaPool::new(vec![
            OllamaEndpointConfig {
                name: "big".into(),
                url: "10.0.0.1:11434".into(),
                enabled: true,
                gpu_memory_bytes: Some(17_179_869_184),
                max_model_bytes: None,
                max_parallel: 1,
            },
            OllamaEndpointConfig {
                name: "small".into(),
                url: "10.0.0.2:11434".into(),
                enabled: true,
                // Holds 4096 (8.63) but not 32768 (10.14).
                gpu_memory_bytes: Some(9_000_000_000),
                max_model_bytes: None,
                max_parallel: 1,
            },
        ]);
        pool.model_sizes
            .lock()
            .await
            .insert("qwen3.5:9b".to_string(), 6_590_000_000);

        let capacity = pool.tier_capacity("qwen3.5:9b").await;
        assert_eq!(capacity.sustainable_tiers, 2, "{:#?}", capacity.tiers);
        // 32768 only fits `big`, so it takes it. 16384 (9.27 GB) is past
        // `small`'s 9.0, so that rung is skipped rather than assigned, and
        // `small` takes the largest it does hold -- 8192. Descending without
        // assigning is the whole point: a rung nobody can hold has no home,
        // and the next one down is still worth a worker.
        assert_eq!(capacity.tiers[3].resident_on.as_deref(), Some("big"));
        assert_eq!(capacity.tiers[2].resident_on, None);
        assert_eq!(capacity.tiers[1].resident_on.as_deref(), Some("small"));
        assert_eq!(capacity.tiers[0].resident_on, None);
    }

    /// A rung goes to the worker measured fastest at it, not to the smallest
    /// card that fits it.
    ///
    /// VRAM decides what *holds*; it does not decide what is *fast*. Until
    /// 2026-10-01 this took the smallest fitting card, which handed the 32768
    /// window to desktop -- 16 GB, and 20.0s a call there against tower's 4.3s
    /// on 8 GB. The ladder then had its most expensive rung on its slowest
    /// worker, `decide` spent the run correctly refusing to use it, and the
    /// fleet behaved as one worker with a 9.07s queue.
    // Held across the awaits on purpose: it is the whole test that has to be
    // serialised, not one statement of it. The guard is the only lock taken
    // here, so there is no ordering to deadlock on.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn a_rung_goes_to_the_worker_measured_fastest_at_it() {
        let _guard = crate::tier_test_guard();
        let pool = OllamaPool::new(vec![
            OllamaEndpointConfig {
                name: "slower".into(),
                url: "192.0.2.10:11434".into(),
                enabled: true,
                gpu_memory_bytes: Some(24 * GB),
                max_model_bytes: None,
                max_parallel: 1,
            },
            OllamaEndpointConfig {
                name: "faster".into(),
                url: "192.0.2.11:11434".into(),
                enabled: true,
                gpu_memory_bytes: Some(24 * GB),
                max_model_bytes: None,
                max_parallel: 1,
            },
        ]);
        pool.insert_model_size_for_test("m", 4 * GB).await;

        // Same capacity on both, so nothing but the measurement can separate
        // them: this test is about the tiebreak, not about best-fit. Cold, the
        // first that fits takes the rung, which is all the information there
        // is.
        let cold = pool.tier_capacity("m").await;
        let biggest = *crate::context_tiers().last().expect("a ladder has rungs");
        assert_eq!(
            cold.tiers
                .iter()
                .find(|t| t.num_ctx == biggest)
                .and_then(|t| t.resident_on.clone()),
            Some("slower".to_string()),
            "with nothing measured, the first worker that fits still decides"
        );

        // Now say what the calls actually cost there.
        crate::metrics::observe_inference_for_test("slower", biggest, 20.0);
        crate::metrics::observe_inference_for_test("faster", biggest, 4.3);
        let warm = pool.tier_capacity("m").await;
        assert_eq!(
            warm.tiers
                .iter()
                .find(|t| t.num_ctx == biggest)
                .and_then(|t| t.resident_on.clone()),
            Some("faster".to_string()),
            "the rung did not follow the measurement"
        );
        crate::set_context_tiers(crate::CONTEXT_TIERS.to_vec());
    }

    /// The ladder allocation is a placement rule, not a report.
    ///
    /// Without it the sort fell through to smallest-capacity-first, which is
    /// right for choosing where a *model* should live and exactly wrong for a
    /// *window*: on 2026-09-29 tower took 88% of the 32768 calls, spilling
    /// 2.1 GB past its 8 GB of dedicated VRAM every time, while desktop and its
    /// 16 GB served 4096.
    // Held across the awaits on purpose: it is the whole test that has to be
    // serialised, not one statement of it. The guard is the only lock taken
    // here, so there is no ordering to deadlock on.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn a_window_goes_to_the_worker_it_was_allocated_to() {
        // `apply_adaptive_tiers` narrows the process-wide ladder, which every
        // other tier test reads. Serialised, and put back.
        let _guard = crate::tier_test_guard();
        let pool = OllamaPool::new(vec![
            OllamaEndpointConfig {
                name: "desktop".into(),
                url: "127.0.0.1:11434".into(),
                enabled: true,
                gpu_memory_bytes: Some(17_179_869_184),
                max_model_bytes: None,
                max_parallel: 1,
            },
            OllamaEndpointConfig {
                name: "tower".into(),
                url: "192.0.2.126:11434".into(),
                enabled: true,
                gpu_memory_bytes: Some(8_000_000_000),
                max_model_bytes: Some(12_000_000_000),
                max_parallel: 1,
            },
        ]);
        pool.insert_model_size_for_test("qwen3.5:9b", 6_590_000_000)
            .await;

        // Both are roomy at 32768 -- tower's declared ceiling is 12.0 GB --
        // and the largest rung claims first, so it takes the smaller card that
        // still holds it. 16384 takes desktop.
        let capacity = pool.tier_capacity("qwen3.5:9b").await;
        assert_eq!(capacity.tiers[3].resident_on.as_deref(), Some("tower"));
        assert_eq!(capacity.tiers[2].resident_on.as_deref(), Some("desktop"));

        pool.apply_adaptive_tiers("qwen3.5:9b").await;
        let assignment = pool.tier_assignment.lock().await.clone();
        let key = |ctx: u32| ("qwen3.5:9b".to_string(), ctx);
        assert_eq!(
            assignment.get(&key(32_768)).map(String::as_str),
            Some("tower")
        );
        assert_eq!(
            assignment.get(&key(16_384)).map(String::as_str),
            Some("desktop")
        );

        // And another model's call at the same window is not this model's.
        // Keyed by the window alone, a qwen3.5:4b call at 4096 matched the 9b's
        // worker and went there, evicting the 9b it held -- four such calls
        // cost tower 46% of its GPU time on 2026-09-29.
        assert!(
            !assignment.contains_key(&("qwen3.5:4b".to_string(), 4_096)),
            "{assignment:?}"
        );

        crate::set_context_tiers(crate::CONTEXT_TIERS.to_vec());
    }

    /// Largest first, straight down.
    #[test]
    fn the_claim_order_runs_largest_first() {
        assert_eq!(super::claim_order(4), vec![3, 2, 1, 0]);
        assert_eq!(super::claim_order(5), vec![4, 3, 2, 1, 0]);
        assert_eq!(super::claim_order(1), vec![0]);
        assert!(super::claim_order(0).is_empty());
    }

    /// A worker holds one window of a model, whatever its VRAM.
    ///
    /// desktop has room for three qwen3.5:4b instances by footprint — 4.44 +
    /// 4.55 + 4.77 against a 17.18 GB ceiling — and this answered 4 of 4 while
    /// it packed them. Ollama evicts instead: the same model at a second
    /// window replaces the first. Two workers, two rungs.
    #[tokio::test]
    async fn a_worker_holds_one_window_of_a_model_not_several() {
        let pool = OllamaPool::new(vec![
            OllamaEndpointConfig {
                name: "desktop".into(),
                url: "127.0.0.1:11434".into(),
                enabled: true,
                gpu_memory_bytes: Some(17_179_869_184),
                max_model_bytes: None,
                max_parallel: 1,
            },
            OllamaEndpointConfig {
                name: "tower".into(),
                url: "192.0.2.126:11434".into(),
                enabled: true,
                gpu_memory_bytes: Some(8_000_000_000),
                max_model_bytes: Some(12_000_000_000),
                max_parallel: 1,
            },
        ]);
        pool.model_sizes
            .lock()
            .await
            .insert("qwen3.5:4b".to_string(), 3_390_000_000);

        let capacity = pool.tier_capacity("qwen3.5:4b").await;
        assert_eq!(capacity.sustainable_tiers, 2, "{:#?}", capacity.tiers);
        // Two workers, the two largest rungs, whatever room desktop has left
        // over. The largest chooses first, so it takes tower.
        assert_eq!(capacity.tiers[3].resident_on.as_deref(), Some("tower"));
        assert_eq!(capacity.tiers[2].resident_on.as_deref(), Some("desktop"));
        assert_eq!(capacity.tiers[0].resident_on, None);
        assert_eq!(capacity.tiers[1].resident_on, None);
    }

    /// A worker that cannot run the model at all is not capacity. laptop
    /// carries max_model_bytes below the 9b's weights precisely to say so.
    #[tokio::test]
    async fn a_worker_the_model_does_not_fit_is_not_counted() {
        let pool = OllamaPool::new(vec![OllamaEndpointConfig {
            name: "laptop".into(),
            url: "192.0.2.75:11434".into(),
            enabled: true,
            gpu_memory_bytes: Some(6_442_450_944),
            max_model_bytes: Some(6_000_000_000),
            max_parallel: 1,
        }]);
        pool.model_sizes
            .lock()
            .await
            .insert("qwen3.5:9b".to_string(), 6_590_000_000);

        let capacity = pool.tier_capacity("qwen3.5:9b").await;
        assert_eq!(capacity.sustainable_tiers, 0);
        assert!(capacity.tiers.iter().all(|t| t.resident_on.is_none()));
    }

    /// The day-long ban reads the decode rate and nothing else.
    ///
    /// Measured on this fleet on 2026-09-30, over 1342 calls of qwen3.5:9b:
    /// 39.3 tok/s on desktop, 59.9 on tower, and not one call below 20 on
    /// either. So a call at 35 is healthy however long it ran, and one at 6 is
    /// spilling to CPU however short.
    #[test]
    fn the_day_long_ban_reads_the_decode_rate() {
        // Two minutes of honest work at a healthy rate. The old wall-clock
        // test gave this a day and cost a run six exercises; now the worst it
        // can earn is the five-minute cooldown, and that only because it also
        // overran its forecast. Never the day.
        assert_ne!(
            combination_cooldown(
                false,
                Duration::from_secs(120),
                Some(Duration::from_secs(30)),
                Some((2_048, 35.0))
            ),
            Some(SHADOW_BAN_TIMEOUT)
        );
        // Inside its forecast, it earns nothing at all.
        assert_eq!(
            combination_cooldown(
                false,
                Duration::from_secs(120),
                Some(Duration::from_secs(90)),
                Some((2_048, 35.0))
            ),
            None
        );
        // Nine seconds, which no wall-clock floor would ever catch, at a rate
        // only a CPU spill produces.
        assert_eq!(
            combination_cooldown(false, Duration::from_secs(9), None, Some((64, 6.2))),
            Some(SHADOW_BAN_TIMEOUT)
        );
    }

    /// A rate measured over a handful of tokens is mostly the first one, and
    /// nothing gets banned for a day on that.
    #[test]
    fn too_few_tokens_to_have_measured_a_rate() {
        assert_eq!(
            combination_cooldown(
                false,
                Duration::from_secs(2),
                None,
                Some((SHADOW_BAN_MIN_TOKENS - 1, 3.0))
            ),
            None
        );
        assert_eq!(
            combination_cooldown(
                false,
                Duration::from_secs(2),
                None,
                Some((SHADOW_BAN_MIN_TOKENS, 3.0))
            ),
            Some(SHADOW_BAN_TIMEOUT)
        );
    }

    /// An unmeasured call is not a slow one. Without a rate there is no
    /// evidence of a spill, and the five-minute cooldown is what a merely slow
    /// call gets.
    #[test]
    fn no_rate_means_no_day_long_ban() {
        assert_eq!(
            combination_cooldown(false, Duration::from_secs(300), None, None),
            Some(GPU_COMBINATION_COOLDOWN)
        );
    }

    /// The five-minute cooldown still needs both tests: slow in absolute terms
    /// and slow against its own forecast. A fast endpoint having a bad moment
    /// is not a combination that does not fit.
    #[test]
    fn the_short_cooldown_is_judged_against_its_forecast() {
        let observed = Duration::from_secs(109);
        let healthy = Some((2_048, 40.0));
        assert_eq!(
            combination_cooldown(false, observed, Some(Duration::from_secs(40)), healthy),
            Some(GPU_COMBINATION_COOLDOWN)
        );
        assert_eq!(
            combination_cooldown(false, observed, Some(Duration::from_secs(80)), healthy),
            None
        );
        assert_eq!(
            combination_cooldown(
                false,
                Duration::from_millis(900),
                Some(Duration::from_millis(10)),
                healthy
            ),
            None
        );
    }

    /// A failure is still a failure, forecast or rate or neither.
    #[test]
    fn a_failed_call_is_still_taken_out_briefly() {
        assert_eq!(
            combination_cooldown(
                true,
                Duration::from_secs(1),
                Some(Duration::from_secs(60)),
                None
            ),
            Some(GPU_COMBINATION_COOLDOWN)
        );
    }

    #[test]
    fn combination_cooldown_uses_short_timeout_for_failures_and_slow_calls() {
        let healthy = Some((2_048, 40.0));
        assert_eq!(
            combination_cooldown(false, Duration::from_secs(30), None, healthy),
            None
        );
        assert_eq!(
            combination_cooldown(false, Duration::from_millis(30_001), None, healthy),
            Some(GPU_COMBINATION_COOLDOWN)
        );
        assert_eq!(
            combination_cooldown(true, Duration::from_secs(1), None, None),
            Some(GPU_COMBINATION_COOLDOWN)
        );
    }

    #[test]
    fn observed_p95_shadow_ban_workloads_are_regressions() {
        // Production observations from 2026-09-23 23:31 (five-hour window).
        // Each row is a workload that crossed the placement threshold; the
        // last column is a smaller workload which must remain eligible.
        let cases = [
            ("kids", "qwen3.5:4b", 8_192, 512, 62.4, 4_096, 512),
            ("laptop", "qwen3.5:4b", 8_192, 512, 61.6, 4_096, 512),
            ("desktop", "qwen3.5:9b", 8_192, 1_024, 115.0, 4_096, 1_024),
            ("desktop", "qwen3.5:9b", 8_192, 2_048, 102.0, 4_096, 1_024),
            ("tower", "qwen3.5:4b", 32_768, 512, 31.2, 16_384, 512),
        ];
        for (
            endpoint,
            model,
            blocked_ctx,
            blocked_predict,
            observed_p95,
            smaller_ctx,
            smaller_predict,
        ) in cases
        {
            assert!(observed_p95 > 30.0);
            let blocked = InferenceCombination {
                endpoint: endpoint.into(),
                model: model.into(),
                num_ctx: blocked_ctx,
                num_predict: blocked_predict,
            };
            let same = blocked.clone();
            let heavier = InferenceCombination {
                num_ctx: blocked_ctx.saturating_mul(2),
                num_predict: blocked_predict,
                ..blocked.clone()
            };
            let smaller = InferenceCombination {
                num_ctx: smaller_ctx,
                num_predict: smaller_predict,
                ..blocked.clone()
            };
            assert!(shadow_ban_covers(&blocked, &same));
            assert!(shadow_ban_covers(&blocked, &heavier));
            assert!(!shadow_ban_covers(&blocked, &smaller));
        }
    }

    #[tokio::test]
    async fn shadow_ban_excludes_heavier_workloads_but_not_smaller_ones() {
        let pool = OllamaPool::new(vec![
            endpoint("desktop", 16 * GB, None),
            endpoint("kids", 4 * GB, None),
        ]);
        pool.model_sizes
            .lock()
            .await
            .insert("qwen3.5:4b".to_string(), 1_000_000_000);
        pool.blocked_combinations.lock().await.insert(
            InferenceCombination {
                endpoint: "desktop".into(),
                model: "qwen3.5:4b".into(),
                num_ctx: 8_192,
                num_predict: 1_024,
            },
            BlockedCombination {
                until: Instant::now() + SHADOW_BAN_TIMEOUT,
                shadow_ban: true,
            },
        );

        let heavier = api::ChatOptions {
            num_ctx: Some(16_384),
            num_gpu: None,
            num_predict: Some(512),
        };
        // Pinned to desktop in both halves, because this is about what the ban
        // covers and not about where the pool would rather send work. It used
        // to read the answer off the ranking, which made it fail the day
        // placement changed -- a test of one rule asserting on another.
        let desktop = pool
            .endpoints
            .iter()
            .find(|e| e.config.name == "desktop")
            .map(|e| e.base_url.clone())
            .expect("desktop is in the pool");

        // Heavier than the banned combination: desktop is excluded, so pinning
        // to it leaves nothing and the call fails rather than falling back.
        assert!(
            pool.acquire_with_options(Some(&desktop), "qwen3.5:4b", Some(&heavier))
                .await
                .is_err(),
            "a shadow ban must cover anything heavier than what it banned"
        );

        // Lighter than it: still allowed on the same endpoint.
        let smaller = api::ChatOptions {
            num_ctx: Some(4_096),
            num_gpu: None,
            num_predict: Some(1_024),
        };
        let (chosen, permit) = pool
            .acquire_with_options(Some(&desktop), "qwen3.5:4b", Some(&smaller))
            .await
            .unwrap();
        assert_eq!(chosen.config.name, "desktop");
        drop(permit);
    }

    fn endpoint(name: &str, gpu: u64, ceiling: Option<u64>) -> OllamaEndpointConfig {
        OllamaEndpointConfig {
            name: name.into(),
            url: format!("{name}.lan:11434"),
            enabled: true,
            gpu_memory_bytes: Some(gpu),
            max_parallel: 1,
            max_model_bytes: ceiling,
        }
    }

    /// The reported bug: a 6.6 GB model started on a 4 GB card because capacity
    /// was only a sort key, so a request fell through to whatever was idle.
    #[tokio::test]
    async fn a_model_is_never_placed_on_a_worker_too_small_for_it() {
        let pool = OllamaPool::new(vec![
            endpoint("desktop", 16 * GB, None),
            // Partial CPU/GPU offload, stated on purpose.
            endpoint("laptop", 6 * GB, Some(16 * GB)),
            endpoint("kids", 4 * GB, None),
        ]);
        pool.model_sizes
            .lock()
            .await
            .insert("qwen3.5:9b".to_string(), 6_600_000_000);

        // Hold every capable worker; the only idle endpoint is the small one.
        let (desktop, desktop_permit) = pool.acquire(None, "qwen3.5:9b").await.unwrap();
        assert_eq!(desktop.config.name, "desktop");
        let (laptop, laptop_permit) = pool.acquire(None, "qwen3.5:9b").await.unwrap();
        assert_eq!(
            laptop.config.name, "laptop",
            "an explicit ceiling admits offload"
        );

        // Before the fix this returned `kids`. It must now wait instead.
        let waited =
            tokio::time::timeout(Duration::from_millis(150), pool.acquire(None, "qwen3.5:9b"))
                .await;
        assert!(
            waited.is_err(),
            "kids must never be chosen for a 6.6 GB model"
        );

        drop(desktop_permit);
        drop(laptop_permit);
    }

    /// A release that notifies nobody -- the permit dropped without the pool's
    /// `notify_waiters()`, which is what a lost wakeup looks like from the
    /// waiter's side -- must not strand the waiter. Before the timeout it
    /// waited for ever, and `queue_depth()` stayed at 1 on an idle pool, which
    /// downgraded every agent's power mode by one rung on every turn.
    #[tokio::test]
    async fn a_waiter_recovers_from_a_missed_notification() {
        let pool = OllamaPool::new(vec![endpoint("gpu", 16 * GB, None)]);
        let endpoint = &pool.endpoints[0];
        // Take the slot through the semaphore directly, so dropping it later
        // releases capacity without going through the pool's notify path.
        let permit = endpoint.slots.clone().try_acquire_owned().unwrap();

        let waiting_pool = pool.clone();
        // Only the outcome crosses the task boundary: the permit borrows the
        // pool it came from and cannot outlive it.
        let waiter =
            tokio::spawn(async move { waiting_pool.acquire(None, "qwen3:1.7b").await.is_ok() });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(pool.queue_depth(), 1);

        drop(permit);
        let acquired = tokio::time::timeout(QUEUE_WAIT_MAX * 3, waiter)
            .await
            .expect("the waiter must rescan on its own after a missed notification");
        assert!(acquired.unwrap());
        assert_eq!(pool.queue_depth(), 0);
    }

    #[tokio::test]
    async fn cancelling_a_waiter_removes_it_from_the_queue() {
        let pool = OllamaPool::new(vec![endpoint("gpu", 16 * GB, None)]);
        let (_, permit) = pool.acquire(None, "qwen3:1.7b").await.unwrap();

        let waiting_pool = pool.clone();
        let waiter = tokio::spawn(async move {
            let _ = waiting_pool.acquire(None, "qwen3:1.7b").await;
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(pool.queue_depth(), 1);

        waiter.abort();
        let _ = waiter.await;
        assert_eq!(pool.queue_depth(), 0);
        drop(permit);
    }

    /// The measured bug: devstral:24b served by laptop at 215 s for one call,
    /// against 27.7 s a call on desktop. laptop declares 6 GiB of VRAM and a
    /// 16 GiB ceiling -- raised for qwen3.5:9b, which at 1.02x the card is a
    /// deliberate offload -- and that ceiling also let through a model at
    /// 2.22x, which spilled some 8 GiB of weights onto the CPU.
    ///
    /// Both halves matter. Refusing devstral is the fix; keeping qwen3.5:9b is
    /// what makes it a fix rather than a ban on offload.
    #[tokio::test]
    async fn a_raised_ceiling_cannot_outrun_the_card() {
        let pool = OllamaPool::new(vec![
            endpoint("desktop", 16 * GB, None),
            endpoint("laptop", 6 * GB, Some(16 * GB)),
        ]);
        {
            let mut sizes = pool.model_sizes.lock().await;
            sizes.insert("devstral:24b".to_string(), 14_336_000_000);
            sizes.insert("qwen3.5:9b".to_string(), 6_594_474_711);
        }

        let (first, first_permit) = pool.acquire(None, "devstral:24b").await.unwrap();
        assert_eq!(first.config.name, "desktop");

        // desktop is held, and laptop must not be the fallback: waiting for a
        // 28-second slot beats a 215-second one that is free now.
        let waited = tokio::time::timeout(
            Duration::from_millis(150),
            pool.acquire(None, "devstral:24b"),
        )
        .await;
        assert!(
            waited.is_err(),
            "devstral:24b must never be placed on a 6 GiB card"
        );
        drop(first_permit);

        // The offload the ceiling was raised for still works.
        let (_, desktop_permit) = pool.acquire(None, "qwen3.5:9b").await.unwrap();
        let (offload, _permit) = pool.acquire(None, "qwen3.5:9b").await.unwrap();
        assert_eq!(
            offload.config.name, "laptop",
            "a deliberate 1.02x offload is still admitted"
        );
        drop(desktop_permit);
    }

    #[tokio::test]
    async fn a_small_model_still_uses_the_small_worker() {
        let pool = OllamaPool::new(vec![endpoint("kids", 4 * GB, None)]);
        pool.model_sizes
            .lock()
            .await
            .insert("qwen3:1.7b".to_string(), 1_400_000_000);
        let (chosen, _permit) = pool.acquire(None, "qwen3:1.7b").await.unwrap();
        assert_eq!(chosen.config.name, "kids");
    }

    /// The full footprint ranks, it does not gate. A worker whose ceiling is
    /// above the weights but below weights-plus-context still runs the model --
    /// it just goes second, because it will spill to the CPU.
    ///
    /// Gating on the footprint is what refused devstral:24b on a 16 GB card
    /// where it ran at 14.3 GB resident: the estimate is calibrated on one
    /// model and overshot by 80% on a different attention scheme.
    // Held across the awaits on purpose: it is the whole test that has to be
    // serialised, not one statement of it. The guard is the only lock taken
    // here, so there is no ordering to deadlock on.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn the_footprint_ranks_and_the_weights_gate() {
        // The cap is clamped to the ladder's top rung, so the scenario is
        // built at 32768 rather than 65536: weights 5.5 GB, footprint 8.45.
        let _guard = crate::tier_test_guard();
        crate::set_coding_agent_max_ctx(32_768);
        let pool = OllamaPool::new(vec![
            // Holds the weights (5.5 GB) but not the context (8.45).
            endpoint("tight", 8_000_000_000, None),
            // Holds everything, on a smaller card by total VRAM.
            endpoint("roomy", 7 * GB, Some(12 * GB)),
        ]);
        pool.model_sizes
            .lock()
            .await
            .insert("snug:7b".to_string(), 5_500_000_000);

        // Ranked first although `tight` reports more free VRAM.
        let (first, first_permit) = pool.acquire(None, "snug:7b").await.unwrap();
        assert_eq!(first.config.name, "roomy");

        // `tight` is still usable rather than refused: it holds the weights.
        let (second, second_permit) = pool.acquire(None, "snug:7b").await.unwrap();
        assert_eq!(second.config.name, "tight");

        drop(first_permit);
        drop(second_permit);
        crate::set_coding_agent_max_ctx(crate::DEFAULT_CODING_AGENT_MAX_CTX);
    }

    /// The 4 GB card takes the model whose weights fit and refuses the one
    /// whose weights do not -- the reported bug, decided on weights alone.
    #[tokio::test]
    async fn a_small_card_takes_a_small_model_and_refuses_a_large_one() {
        crate::set_coding_agent_max_ctx(65_536);
        let pool = OllamaPool::new(vec![endpoint("kids", 4 * GB, None)]);
        {
            let mut sizes = pool.model_sizes.lock().await;
            sizes.insert("qwen3:1.7b".to_string(), 1_400_000_000);
            sizes.insert("qwen3.5:9b".to_string(), 6_600_000_000);
        }
        let (chosen, permit) = pool.acquire(None, "qwen3:1.7b").await.unwrap();
        assert_eq!(chosen.config.name, "kids");
        drop(permit);
        pool.release(chosen).await;

        assert!(
            pool.acquire(None, "qwen3.5:9b").await.is_err(),
            "6.6 GB of weights do not fit 4 GB, margin or no margin"
        );
        crate::set_coding_agent_max_ctx(crate::DEFAULT_CODING_AGENT_MAX_CTX);
    }

    /// The case that made this a bug report, with the real numbers: devstral's
    /// weights fit desktop, so desktop must keep taking it.
    #[tokio::test]
    async fn a_large_model_is_not_refused_by_the_card_that_runs_it() {
        crate::set_coding_agent_max_ctx(65_536);
        let pool = OllamaPool::new(vec![endpoint("desktop", 16 * GB, None)]);
        pool.model_sizes
            .lock()
            .await
            .insert("devstral:24b".to_string(), 14_330_000_000);
        let (chosen, _permit) = pool.acquire(None, "devstral:24b").await.unwrap();
        assert_eq!(chosen.config.name, "desktop");
        crate::set_coding_agent_max_ctx(crate::DEFAULT_CODING_AGENT_MAX_CTX);
    }

    /// Nothing big enough is a different problem from nothing being up, and the
    /// message has to say which.
    #[tokio::test]
    async fn no_capable_worker_names_the_model_and_its_size() {
        let pool = OllamaPool::new(vec![endpoint("kids", 4 * GB, None)]);
        pool.model_sizes
            .lock()
            .await
            .insert("qwen3.5:9b".to_string(), 6_600_000_000);
        let error = match pool.acquire(None, "qwen3.5:9b").await {
            Ok(_) => panic!("a 4 GB worker must not accept a 6.6 GB model"),
            Err(e) => e.to_string(),
        };
        assert!(error.contains("qwen3.5:9b"), "{error}");
        assert!(error.contains("too small"), "{error}");
        assert!(error.contains("kids"), "{error}");
    }

    /// A model nobody has seen yet must not be refused everywhere, or the first
    /// request to a fresh pool fails before the monitor has polled once.
    #[tokio::test]
    async fn an_unknown_model_is_allowed_anywhere() {
        let pool = OllamaPool::new(vec![endpoint("kids", 4 * GB, None)]);
        let (chosen, _permit) = pool.acquire(None, "brand-new:70b").await.unwrap();
        assert_eq!(chosen.config.name, "kids");
    }

    #[test]
    fn normalizes_endpoint_spellings() {
        assert_eq!(normalize_url("gpu.lan:11434"), "http://gpu.lan:11434");
        assert_eq!(
            normalize_url("http://gpu.lan:11434/"),
            "http://gpu.lan:11434"
        );
        assert_eq!(normalize_url("https://gpu.lan:443"), "https://gpu.lan:443");
    }

    fn profile(output_tokens: f64) -> TimingProfile {
        TimingProfile {
            prefill_tokens_per_second: 1_200.0,
            decode_tokens_per_second: 35.0,
            output_tokens,
        }
    }

    #[test]
    fn the_forecast_is_what_gets_generated_and_never_more_than_the_ceiling() {
        // No measurement yet: the typical length, not the ceiling. Feeding the
        // ceiling is what made the predictor over-estimate by 2.2x to 5.6x on
        // 2026-09-26, against a real average of 162 generated tokens.
        assert_eq!(forecast_output_tokens(None, 2_048), TYPICAL_OUTPUT_TOKENS);
        // A ceiling below the typical length still binds: asking for 16 tokens
        // predicts a short call, not an average one.
        assert_eq!(forecast_output_tokens(None, 16), 16);

        // Twenty replies of 60 tokens against a 2048 ceiling.
        let mut learned = profile(f64::from(TYPICAL_OUTPUT_TOKENS));
        for _ in 0..20 {
            learned.update(3_000, 2_500_000_000, 60, 1_700_000_000);
        }
        let forecast = forecast_output_tokens(Some(learned), 2_048);
        assert!(
            (55..=70).contains(&forecast),
            "should have learned ~60 generated tokens, forecast {forecast}"
        );
        assert_eq!(forecast_output_tokens(Some(learned), 32), 32);

        // And the prediction follows: charging the ceiling costs far more than
        // charging what the endpoint actually produces.
        let honest = learned.predict(8_192, 3_000, forecast);
        let ceiling = learned.predict(8_192, 3_000, 2_048);
        assert!(
            ceiling > honest * 5,
            "ceiling {ceiling:?} should dwarf {honest:?}"
        );
    }

    #[test]
    fn predictive_inference_time_grows_with_tokens_and_context() {
        let short = predictive_inference_time(6_600_000_000, 16 * GB, 4_096, 1_000, 128);
        let long = predictive_inference_time(6_600_000_000, 16 * GB, 16_384, 1_000, 512);
        assert!(long > short);
    }

    #[test]
    fn predictive_inference_time_penalizes_cpu_offload() {
        let resident = predictive_inference_time(6_600_000_000, 16 * GB, 8_192, 1_000, 256);
        let offloaded = predictive_inference_time(6_600_000_000, 4 * GB, 8_192, 1_000, 256);
        assert!(offloaded > resident * 2);
    }

    #[test]
    fn predictive_inference_time_is_zero_without_memory_or_tokens() {
        assert_eq!(
            predictive_inference_time(0, 16 * GB, 8_192, 1_000, 256),
            Duration::ZERO
        );
        assert_eq!(
            predictive_inference_time(6_600_000_000, 16 * GB, 8_192, 0, 0),
            Duration::ZERO
        );
    }

    #[tokio::test]
    async fn initializes_one_status_row_per_endpoint() {
        let pool = OllamaPool::new(vec![OllamaEndpointConfig {
            name: "gpu".into(),
            url: "gpu.lan:11434".into(),
            enabled: true,
            gpu_memory_bytes: Some(6 * 1024 * 1024 * 1024),
            max_parallel: 1,
            max_model_bytes: None,
        }]);
        let statuses = pool.statuses().await;
        assert_eq!(statuses.len(), 1);
        assert_eq!(statuses[0].name, "gpu");
        assert_eq!(statuses[0].url, "http://gpu.lan:11434");
        assert!(!statuses[0].inference_running);
        assert_eq!(statuses[0].free_gpu_bytes, None);
    }
}

#[cfg(test)]
mod placement_tests {
    use super::holds_model;

    /// Residency is a pair: the same model at another window still reloads.
    #[test]
    fn a_window_change_is_not_a_resident_model() {
        use super::{OllamaEndpointStatus, residency_rank};
        let status = |loaded: &str, ctx: Option<u32>| OllamaEndpointStatus {
            name: "tower".into(),
            url: "tower:11434".into(),
            loaded_model: Some(loaded.to_string()),
            loaded_context: vec![(loaded.to_string(), ctx)],
            ..Default::default()
        };

        // Same model, same window: nothing to load.
        assert_eq!(
            residency_rank(&status("qwen3.5:9b", Some(8192)), "qwen3.5:9b", Some(8192)),
            2
        );
        // Same model, another window: the weights are there, the KV cache is
        // not. Better than cold, worse than free -- which is the distinction
        // the old boolean could not make, and why 46% of calls changing
        // `num_ctx` read as swaps on a pool holding one model.
        assert_eq!(
            residency_rank(&status("qwen3.5:9b", Some(8192)), "qwen3.5:9b", Some(16384)),
            1
        );
        // Another model entirely.
        assert_eq!(
            residency_rank(&status("qwen3.5:4b", Some(8192)), "qwen3.5:9b", Some(8192)),
            0
        );
        // An older Ollama reports no window: the weights are certainly there,
        // so 1 rather than a 2 we cannot verify.
        assert_eq!(
            residency_rank(&status("qwen3.5:9b", None), "qwen3.5:9b", Some(8192)),
            1
        );
    }

    #[test]
    fn residency_matches_whole_names_in_a_list() {
        assert!(holds_model(Some("qwen3.5:4b"), "qwen3.5:4b"));
        assert!(holds_model(Some("devstral:24b,qwen3.5:4b"), "qwen3.5:4b"));
        assert!(holds_model(Some("devstral:24b, qwen3.5:4b"), "qwen3.5:4b"));

        // A prefix is not the model: loading `qwen3.5:4b-instruct` does not
        // make `qwen3.5:4b` resident, and treating it as such would route work
        // to a worker that then has to load anyway.
        assert!(!holds_model(Some("qwen3.5:4b-instruct"), "qwen3.5:4b"));
        assert!(!holds_model(Some("qwen3.5:9b"), "qwen3.5:4b"));
        assert!(!holds_model(None, "qwen3.5:4b"));
        assert!(!holds_model(Some(""), "qwen3.5:4b"));
    }

    /// The ranking, as a sort key, without needing a pool.
    ///
    /// `(Reverse(roomy), Reverse(resident), capacity, Reverse(free))`, which is
    /// four decisions in order: it has to fit, then whoever has it wins, then
    /// the smallest worker that can take it, then the emptiest of equals.
    #[test]
    fn the_smallest_sufficient_worker_wins_a_first_load() {
        const GB: u64 = 1024 * 1024 * 1024;
        let key = |roomy: bool, resident: bool, capacity: u64, free: u64| {
            (
                std::cmp::Reverse(roomy),
                std::cmp::Reverse(resident),
                capacity,
                std::cmp::Reverse(free),
            )
        };

        // Bootstrap: nobody holds it. The 8 GB worker beats the 24 GB one even
        // though the large card has far more free VRAM -- which is the whole
        // point, or every first load lands on the biggest card and evicts
        // whatever the large models need.
        let small = key(true, false, 8 * GB, 2 * GB);
        let large = key(true, false, 24 * GB, 20 * GB);
        assert!(small < large);

        // Residency beats size: a large worker already holding it is better
        // than a small one that would have to load.
        let large_resident = key(true, true, 24 * GB, 4 * GB);
        assert!(large_resident < small);

        // But fitting beats residency: a resident model that would spill to
        // the CPU loses to one that fits elsewhere.
        let resident_but_spilling = key(false, true, 8 * GB, 8 * GB);
        assert!(large < resident_but_spilling);

        // Equal size and equal residency: the emptier one.
        assert!(key(true, false, 8 * GB, 6 * GB) < key(true, false, 8 * GB, GB));
    }
}

#[cfg(test)]
mod placement_decision_tests {
    use super::{Decision, Placement, decide};

    fn p(resident: bool, empty: bool, free: bool) -> Placement {
        Placement {
            resident,
            empty,
            free,
            queued: 0,
            reload_secs: None,
            infer_secs: None,
        }
    }

    /// A measured worker: its queue, what a reload costs on it, and what it
    /// takes to serve one call. All three are per worker, which is the point.
    fn q(
        resident: bool,
        empty: bool,
        free: bool,
        queued: usize,
        reload: f64,
        infer: f64,
    ) -> Placement {
        Placement {
            resident,
            empty,
            free,
            queued,
            reload_secs: Some(reload),
            infer_secs: Some(infer),
        }
    }

    /// Nothing to load, nothing to wait for.
    #[test]
    fn a_free_resident_wins_outright() {
        assert_eq!(
            decide(&[p(false, true, true), p(true, false, true)]),
            Decision::Take(1)
        );
    }

    /// Loading on a worker that holds nothing destroys nothing, so it beats
    /// queueing behind the resident one.
    #[test]
    fn a_free_empty_worker_beats_waiting() {
        assert_eq!(
            decide(&[p(true, false, false), p(false, true, true)]),
            Decision::Take(1)
        );
    }

    /// The case the policy exists for: the only free worker holds another
    /// window of the same model, and taking it evicts that window — Ollama
    /// reloads rather than keeping both. Measured 2026-09-29: a reload cost
    /// tower about 21s against roughly 6.6s of inference to wait out.
    #[test]
    fn waiting_beats_evicting_another_window() {
        assert_eq!(
            decide(&[p(true, false, false), p(false, false, true)]),
            Decision::Wait
        );
    }

    /// ...but not for ever. With a queue deep enough, the move pays.
    ///
    /// The fleet as measured on 2026-09-30: tower serves this window in 5.43s
    /// and reloads in 7.1s, desktop serves it in 12.0s and reloads in 3.5s.
    ///
    /// Waiting two deep on tower is `3 * 5.43 = 16.3s`; going to desktop is
    /// `12.0 + 2 * 3.5 = 19.0s`. So it waits. Three deep is 21.7s and it goes.
    #[test]
    fn a_deep_enough_queue_is_worth_a_reload() {
        let tower = |queued| q(true, false, false, queued, 7.1, 5.43);
        let desktop = q(false, false, true, 0, 3.5, 12.0);
        assert_eq!(decide(&[tower(2), desktop.clone()]), Decision::Wait);
        assert_eq!(decide(&[tower(3), desktop]), Decision::Take(1));
    }

    /// A worker that is slower at the work itself raises the bar, and that is
    /// the term the first version of this rule did not have.
    ///
    /// It priced both sides with the *resident's* inference time, which is the
    /// one mistake the comparison cannot survive: the whole premise is that
    /// the candidate is a different machine. Billing desktop's 12.0s at tower's
    /// 5.43s, a queue of two cleared `2 > 2 * 3.5 / 5.43` and displaced -- and
    /// on the run of 2026-09-30 that sent a third of the 32768 traffic to the
    /// card that serves it at 2.2x the cost.
    ///
    /// Same reload, same queue, twice the inference: the fast candidate is
    /// taken and the slow one is not.
    #[test]
    fn a_slower_candidate_is_not_worth_the_move() {
        let resident = q(true, false, false, 2, 7.1, 5.43);
        let fast = q(false, false, true, 0, 3.5, 5.0);
        let slow = q(false, false, true, 0, 3.5, 12.0);
        assert_eq!(decide(&[resident.clone(), fast]), Decision::Take(1));
        assert_eq!(decide(&[resident, slow]), Decision::Wait);
    }

    /// An unmeasured worker is never displaced. Nobody has had to swap on it,
    /// which says nothing about what swapping would cost, and guessing cheap
    /// is how a policy talks itself into the move it exists to prevent.
    #[test]
    fn an_unmeasured_reload_never_displaces() {
        assert_eq!(
            decide(&[
                q(true, false, false, 99, 7.1, 5.43),
                p(false, false, true) // nothing measured here
            ]),
            Decision::Wait
        );
    }

    /// Nor when the resident's own cost is unknown: the comparison needs both
    /// machines priced, and an unpriced wait is not a free one.
    #[test]
    fn an_unmeasured_inference_never_displaces() {
        let unmeasured_resident = Placement {
            resident: true,
            empty: false,
            free: false,
            queued: 99,
            reload_secs: Some(7.1),
            infer_secs: None,
        };
        assert_eq!(
            decide(&[unmeasured_resident, q(false, false, true, 0, 3.5, 5.0)]),
            Decision::Wait
        );
    }

    /// With no resident to protect there is nothing to wait for: take the best
    /// free worker, ranking order being what "best" means.
    #[test]
    fn with_nothing_resident_the_best_free_worker_is_taken() {
        assert_eq!(
            decide(&[p(false, false, false), p(false, false, true)]),
            Decision::Take(1)
        );
    }

    #[test]
    fn everything_busy_waits() {
        assert_eq!(
            decide(&[p(true, false, false), p(false, true, false)]),
            Decision::Wait
        );
        assert_eq!(decide(&[]), Decision::Wait);
    }
}

#[cfg(test)]
mod tier_capacity_demo {
    use super::{OllamaEndpointConfig, OllamaPool};

    /// Prints the ladder for the real fleet. `cargo test -p ollama
    /// show_the_fleets_ladder -- --nocapture`.
    #[tokio::test]
    async fn show_the_fleets_ladder() {
        for (model, weights, workers) in [
            (
                "qwen3.5:9b",
                6_590_000_000u64,
                vec![
                    ("desktop", 17_179_869_184u64, None),
                    ("tower", 8_000_000_000, Some(12_000_000_000u64)),
                ],
            ),
            (
                "qwen3.5:4b",
                3_390_000_000,
                vec![
                    ("desktop", 17_179_869_184, None),
                    ("laptop", 6_442_450_944, Some(6_000_000_000)),
                    ("tower", 8_000_000_000, Some(12_000_000_000)),
                ],
            ),
        ] {
            let pool = OllamaPool::new(
                workers
                    .iter()
                    .map(|(name, vram, ceiling)| OllamaEndpointConfig {
                        name: (*name).into(),
                        url: format!("{name}:11434"),
                        enabled: true,
                        gpu_memory_bytes: Some(*vram),
                        max_model_bytes: *ceiling,
                        max_parallel: 1,
                    })
                    .collect(),
            );
            pool.insert_model_size_for_test(model, weights).await;
            let capacity = pool.tier_capacity(model).await;
            println!(
                "\n{model}  weights {:.2} GB  configured {}  sustainable {}",
                weights as f64 / 1e9,
                capacity.configured_tiers,
                capacity.sustainable_tiers
            );
            for tier in &capacity.tiers {
                println!(
                    "    num_ctx {:>6} : {:5.2} GB -> {}",
                    tier.num_ctx,
                    tier.footprint_bytes.unwrap_or(0) as f64 / 1e9,
                    tier.resident_on.clone().unwrap_or_else(|| "nobody".into())
                );
            }
        }
    }
}
