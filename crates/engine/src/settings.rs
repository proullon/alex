//! Runtime knobs read on every turn and changed through PATCH /config.

/// Preference key persisting the step budget across restarts.
pub const PREF_MAX_LLM_STEPS: &str = "max_llm_steps";

/// Preference key persisting the coding agent's context cap across restarts.
pub const PREF_CODING_AGENT_MAX_CTX: &str = "coding_agent_max_ctx";

/// Preference key persisting the multi-agent round budget across restarts.
pub const PREF_MAX_AGENT_ROUNDS: &str = "max_agent_rounds";

/// Rounds of agent activity a single user message may open.
///
/// A round is one parallel wave: every participant with something unread
/// answers. Their replies are unread to the others, which is what would open
/// the next round -- for ever, without this. Three is enough for an exchange
/// (announce, question, answer) and short enough that a runaway costs minutes
/// rather than a night of GPU.
/// Waves of agent activity one turn may run.
///
/// Six since 2026-09-28, three before. Three was set when a turn was a worker
/// answering, and an orchestrator changes the arithmetic: naming somebody costs
/// a round in which no work happens. The turn that exposed it spent round one
/// on `lawrence` choosing, round two on `command` failing, and round three on
/// `lawrence` naming `rustacean` -- who was seated, addressed, and never got a
/// round to answer in. That sequence is the normal one, not a pathological
/// case, and it needs five.
///
/// Six rather than more because every round is inference on one GPU, and a
/// hand-off can still buy up to `MAX_HANDOFFS` beyond it.
pub(crate) const DEFAULT_MAX_AGENT_ROUNDS: usize = 6;

pub(crate) static MAX_AGENT_ROUNDS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(DEFAULT_MAX_AGENT_ROUNDS);

/// Current round budget.
pub fn max_agent_rounds() -> usize {
    MAX_AGENT_ROUNDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set the round budget. Zero is ignored: it would mean a conversation whose
/// agents never speak, which is what removing them from the list is for.
pub fn set_max_agent_rounds(value: usize) -> usize {
    if value > 0 {
        MAX_AGENT_ROUNDS.store(value, std::sync::atomic::Ordering::Relaxed);
    }
    max_agent_rounds()
}

/// Default step budget when nothing has configured one.
///
/// One step per agent-loop iteration, and the budget covers the whole turn:
/// the first attempt, the recovery attempt after a failure, the resumer that
/// summarises it and synthesis. A turn that retries
/// therefore has less room the second time than the first.
///
/// Raised from 25 on 2026-09-20. `archeologue` cloned a repository, ran
/// `git log -S`, found the right commit and then ran out at iteration 6 of its
/// retained attempt — it had done the work and had nothing left to say it
/// with. The user got `AGENT_FAILED` where a correct answer existed.
///
/// What changed is not the count but the price. Removing the intent classifier
/// freed exactly one step per turn, which is nothing; what it really removed
/// is a model swap — it ran qwen3.5:9b where the gate runs qwen3:8b, and on a
/// 16 GiB card also holding devstral the two could not co-reside. A step costs
/// less wall-clock than it did, so more of them fit in the same patience.
///
/// Runtime preference (`max_llm_steps`): `PATCH /config` changes it live, so
/// this is a starting point and not a verdict.
/// Keep runaway agent loops bounded well below the moulinette wall clock.
/// A task that needs more than a dozen model turns should fail with evidence,
/// rather than occupying a worker until the external timeout.
///
/// Lowered from 20 on 2026-10-12. Measured over every moulinette run of
/// October, splitting each exercise into attempts at the points where the
/// loop counter restarts, and keeping only the attempts that passed:
///
/// | cohort | n | median | p90 | p95 | <= 12 |
/// |---|---|---|---|---|---|
/// | all of October | 2093 | 5 | 17 | 23 | 84.0% |
/// | since 10-11 | 270 | **3** | **12** | 18 | **90.4%** |
///
/// The two rows are the point. `question` and `conversation_task` landed on
/// 10-11, and a turn that asks a colleague or puts work on the conversation
/// costs a fraction of one that reasons its way through alone: the median
/// passing attempt went from five steps to three. The expensive survivors are
/// not the delegating ones -- 65 passes in 4 steps, 66 in 6, 53 in 5 -- they
/// are the coding and git exercises, 30, 33, 12, 09 and 51, which are also
/// most of the timeout family.
///
/// 12 keeps nine passing attempts in ten under the current regime. It is
/// deliberately measured on the recent cohort rather than the pooled one: the
/// pooled number describes a system that no longer exists.
pub(crate) const DEFAULT_MAX_LLM_STEPS: usize = 12;

/// LLM steps a single agent attempt may spend.
///
/// Live and global rather than a const, so it can be retuned through the API
/// without a restart. It is the main lever on cost, and a direct one: measured
/// 2026-09-09, 85-87% of wall clock is spent waiting on Ollama and 0.4-0.7% on
/// container commands, builds and tests included. A step is almost entirely
/// the inference itself, not the work it triggers.
///
/// Global because `Budget::new()` is called from paths with no access to
/// Engine; it was a const before, so the scope is unchanged.
pub(crate) static MAX_LLM_STEPS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(DEFAULT_MAX_LLM_STEPS);

/// Current step budget.
pub fn max_llm_steps() -> usize {
    MAX_LLM_STEPS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set the step budget. Zero is ignored — it would make every agent attempt
/// fail before its first call.
pub fn set_max_llm_steps(value: usize) -> usize {
    if value > 0 {
        MAX_LLM_STEPS.store(value, std::sync::atomic::Ordering::Relaxed);
    }
    max_llm_steps()
}
/// The image a conversation gets when `!` needs a container and none is set.
///
/// There is one image; naming it here rather than requiring every caller to
/// supply it is what lets `!` work in a conversation nobody configured.
pub const DEFAULT_CONTAINER_IMAGE: &str = "command-agent:latest";

/// Default models per role.
/// Orchestrator: fast model for conversation and synthesis.
/// Coding agent model is set per-agent in the DB.
///
/// Back to 9B on 2026-10-12, with every agent row, after one full run on 4B.
///
/// The 4B was not the weaker of the two. On the 62 exercises the two runs
/// share, at the same concurrency, it passed 39 against 35 — and it was not
/// faster either: a median of x1.15 per exercise for the same total, more
/// iterations to converge cancelling the quicker tokens. But that run also
/// carried a week of code changes, four of them aimed at exercises it then
/// passed, so neither number can be laid at the model's door. The 4B result is
/// a reason to measure it properly, not a reason to keep it.
///
/// `GATE_MODEL` is deliberately NOT tied to these; its own comment says why.
pub const DEFAULT_MODEL: &str = "qwen3.5:9b";

/// Models `POST /infer` will run.
///
/// **This is a boundary, not a preference.** `/infer` takes a model name from
/// the caller and `ensure_model` pulls one that is missing, so without a list a
/// single request makes the daemon download arbitrary weights from the
/// internet, fill the disk and then run them. The list bounds what can be
/// pulled as much as what can be answered with.
///
/// Deliberately not reachable through `PATCH /config`, unlike the numeric
/// knobs: an agent can curl the daemon from inside its container, and widening
/// this through the same API an agent can call would defeat it. The operator
/// changes it with `ALEXD_INFER_MODELS`, which needs a restart and a shell.
/// `DEFAULT_MODEL` must be in here, and the two must not drift: `/infer` falls
/// back to it when the caller names no model, then checks the name against this
/// list. A default outside the allowlist makes every `/infer` with no model a
/// 4xx, which is what moving the default to 4B on 2026-10-11 would have done on
/// its own.
///
/// `qwen3.5:4b` stays now that the default has gone back to 9B: it is
/// installed, it ran for a day, and comparing the two is the next thing anyone
/// will want. An allowlist that forgot it would make that need a restart and a
/// shell.
pub(crate) const DEFAULT_INFER_MODELS: &[&str] = &[
    "qwen3.5:9b",
    "qwen3.5:4b",
    "qwen3:14b",
    "qwen3:8b",
    "qwen3:1.7b",
];

pub(crate) static INFER_MODELS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// The models `/infer` accepts, from `ALEXD_INFER_MODELS` or the default list.
pub fn infer_models() -> &'static [String] {
    INFER_MODELS.get_or_init(|| {
        match std::env::var("ALEXD_INFER_MODELS") {
            Ok(raw) => {
                let list: Vec<String> = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|m| !m.is_empty())
                    .map(str::to_string)
                    .collect();
                // An empty override is a configuration mistake, not a request
                // to allow nothing: fall back rather than silently disabling
                // the endpoint.
                if list.is_empty() {
                    DEFAULT_INFER_MODELS.iter().map(|m| m.to_string()).collect()
                } else {
                    list
                }
            }
            Err(_) => DEFAULT_INFER_MODELS.iter().map(|m| m.to_string()).collect(),
        }
    })
}

/// Model for the "do I have something to say?" gate.
///
/// **Not tiny.** It was `qwen3:0.6b`, chosen for latency on the assumption that
/// a yes/no question needs no capacity. Measured 2026-09-19 on twelve
/// agent/message pairs with known answers — the archivist asked about notes,
/// the blog critic asked about a paragraph, the shell agent asked to build, and
/// a bare "Merci !" that nobody should answer:
///
/// | model | correct | median |
/// |---|---|---|
/// | qwen3:0.6b | 3/12 | 97ms |
/// | qwen3:1.7b | 5/12 | 142ms |
/// | qwen3:8b | 12/12 | ~195ms |
///
/// The small models fail in one direction: they answer OUI to nearly
/// everything, including "Merci !". A gate that never closes is not a cheap
/// gate, it is no gate — and that is what the moulinette saw, a round where
/// both participants spoke because neither was filtered.
///
/// The latency argument did not survive the measurement either: about 100ms
/// separates 0.6B from 8B, against the seconds a spurious reply costs. Note the
/// medians above were taken while a moulinette run shared the GPU, so they are
/// an upper bound.
///
/// Left at 8B on 2026-10-11 when every agent and both role defaults went to
/// `qwen3.5:4b`. The residency argument above no longer holds — nothing else
/// loads an 8B now — but the accuracy one does, and it is the one that matters:
/// 4B sits between the 1.7B that scored 5/12 and the 8B that scored 12/12, and
/// has never been measured here. A gate that stops closing makes every
/// participant answer every message, which is precisely the mechanic the small
/// models are being used to test. Measure it before shrinking it.
pub(crate) const GATE_MODEL: &str = "qwen3:8b";
