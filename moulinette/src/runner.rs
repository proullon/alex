use anyhow::{Context, Result};
use base64::Engine;
use regex::Regex;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::client::{AgentEvent, Client, HistoryMessage};
use crate::exercise::ExerciseFile;
use crate::metrics::{self, ExerciseMetrics};

#[derive(Debug)]
pub enum ExerciseStatus {
    Pass,
    Fail(String),
    Flaky(String), // first run failed with this detail, retry passed
    #[allow(dead_code)]
    Skipped,
}

#[derive(Debug)]
pub struct ExerciseResult {
    pub id: String,
    pub name: String,
    pub status: ExerciseStatus,
    pub elapsed_secs: f64,
    /// `elapsed_secs` split by phase. See [`Phases`].
    pub setup_secs: f64,
    pub agent_secs: f64,
    pub validation_secs: f64,
    pub teardown_secs: f64,
    pub conversation: Vec<HistoryMessage>,
    pub events: Vec<AgentEvent>,
    pub metrics: Option<ExerciseMetrics>,
    /// The daemon's full record of this attempt. See Client::trace.
    pub trace: Option<serde_json::Value>,
    /// Which agents actually spoke, and which were named with `@`.
    ///
    /// The suite used to seat `command` itself, so this would have read
    /// "command" for every exercise and said nothing. Now that only `alex` is
    /// seated and it has to work out who should answer, who spoke *is* the
    /// result of that dispatch — and an exercise that passes with the wrong
    /// agent passed by accident.
    pub speakers: Vec<String>,
    pub mentioned: Vec<String>,
    // First run data (populated only for Flaky results)
    pub retry_first_conversation: Vec<HistoryMessage>,
    pub retry_first_events: Vec<AgentEvent>,
    pub retry_first_elapsed_secs: f64,
}

/// Fetch conversation history, returning empty vec on failure.
async fn fetch_history(client: &Client, conv_id: i64) -> Vec<HistoryMessage> {
    client.history(conv_id).await.unwrap_or_default()
}

/// Who spoke, and who was named with `@`, from the conversation itself.
///
/// Read from the history rather than the event log: an event says a turn
/// happened, the history says whose name is on the message.
fn dispatch_summary(
    conversation: &[HistoryMessage],
    names: &std::collections::HashMap<i64, String>,
) -> (Vec<String>, Vec<String>) {
    let mut speakers: Vec<String> = Vec::new();
    let mut mentioned: Vec<String> = Vec::new();
    for m in conversation {
        if m.role == "assistant"
            && let Some(id) = m.agent_id
            && let Some(name) = names.get(&id)
            && !speakers.contains(name)
        {
            speakers.push(name.clone());
        }
        // Mentions are counted in every role: a human naming an agent and an
        // agent naming one are both dispatch, and telling them apart is the
        // reader's job, not this function's.
        for name in names.values() {
            let needle = format!("@{name}");
            if m.content.contains(&needle) && !mentioned.contains(name) {
                mentioned.push(name.clone());
            }
        }
    }
    speakers.sort();
    mentioned.sort();
    (speakers, mentioned)
}

/// Conversations this process has created and not yet torn down.
///
/// A run that is interrupted, or an exercise that times out, leaves its turn
/// running on the daemon: the harness stops waiting, the daemon does not stop
/// working. The next exercise then queues behind an inference nobody is
/// waiting for, which is how one timeout costs a run twice.
static LIVE_CONVERSATIONS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<i64>>> =
    std::sync::OnceLock::new();

fn live_conversations() -> &'static std::sync::Mutex<std::collections::HashSet<i64>> {
    LIVE_CONVERSATIONS.get_or_init(Default::default)
}

/// The row for an exercise that could not run because the run stopped.
///
/// A result rather than nothing: an exercise absent from the report is
/// indistinguishable from one that was never asked for, and the one that
/// carries the error is exactly the one worth naming. Everything else is zero
/// because none of it happened.
pub fn stopped(exercise: &ExerciseFile, detail: String) -> ExerciseResult {
    ExerciseResult {
        id: exercise.exercise.id.clone(),
        name: exercise.exercise.name.clone(),
        status: ExerciseStatus::Fail(detail),
        elapsed_secs: 0.0,
        setup_secs: 0.0,
        agent_secs: 0.0,
        validation_secs: 0.0,
        teardown_secs: 0.0,
        conversation: Vec::new(),
        events: Vec::new(),
        metrics: None,
        trace: None,
        speakers: Vec::new(),
        mentioned: Vec::new(),
        retry_first_conversation: Vec::new(),
        retry_first_events: Vec::new(),
        retry_first_elapsed_secs: 0.0,
    }
}

/// Every conversation currently mid-exercise.
pub fn live_conversation_ids() -> Vec<i64> {
    live_conversations()
        .lock()
        .map(|s| s.iter().copied().collect())
        .unwrap_or_default()
}

fn mark_live(id: i64, live: bool) {
    if let Ok(mut set) = live_conversations().lock() {
        if live {
            set.insert(id);
        } else {
            set.remove(&id);
        }
    }
}

/// Where an exercise's wall clock actually goes.
///
/// `elapsed_secs` measures the whole envelope — conversation creation, setup,
/// the agent, validation, and the teardown that fetches history and stops the
/// container. On 2026-09-28 a failing exercise spent 706s of its 940s average
/// outside both inference and tool calls, and nothing said which of those
/// phases held it. A total with no breakdown cannot be acted on.
///
/// Milliseconds in atomics rather than a struct returned at the end, because
/// the agent phase is cancelled by the overall timeout: a value moved out at
/// the end would be lost exactly for the exercises worth measuring.
#[derive(Debug, Default)]
pub struct Phases {
    pub setup_ms: std::sync::atomic::AtomicU64,
    pub agent_ms: std::sync::atomic::AtomicU64,
    pub validation_ms: std::sync::atomic::AtomicU64,
    pub teardown_ms: std::sync::atomic::AtomicU64,
}

impl Phases {
    fn secs(slot: &std::sync::atomic::AtomicU64) -> f64 {
        slot.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0
    }
}

/// Charges a phase for as long as it is alive.
///
/// On `Drop` rather than at the end of the block: validation returns early
/// from half a dozen places and the agent phase is cancelled outright by the
/// overall timeout. Anything that has to be reached to be counted would not be
/// counted for the exercises that matter.
struct PhaseGuard<'a> {
    slot: &'a std::sync::atomic::AtomicU64,
    start: Instant,
}

impl<'a> PhaseGuard<'a> {
    fn new(slot: &'a std::sync::atomic::AtomicU64) -> Self {
        Self {
            slot,
            start: Instant::now(),
        }
    }
}

impl Drop for PhaseGuard<'_> {
    fn drop(&mut self) {
        self.slot.fetch_add(
            self.start.elapsed().as_millis() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

pub async fn run_exercise(
    client: &Client,
    exercise: &ExerciseFile,
    backend: Option<&str>,
    model: Option<&str>,
    exercises_dir: &Path,
    max_planner_depth: Option<u32>,
) -> Result<ExerciseResult> {
    let start = Instant::now();
    let id = &exercise.exercise.id;
    let name = &exercise.exercise.name;
    let timeout = Duration::from_secs(exercise.exercise.timeout_secs);

    // Step 1: Create conversation
    let title = format!("moulinette-{id}");
    let conv = client
        .create_conversation(&title, backend, model, max_planner_depth)
        .await?;

    // An exercise about several agents replaces the whole list -- including the
    // `alex` the daemon seated at creation, so an exercise that wants alex in
    // the room names it.
    // Names only: `load_exercise` refuses a file that seats by id.
    let named = match &exercise.exercise.agent_names {
        Some(names) => Some(client.agent_ids_by_name(names).await?),
        None => None,
    };
    if let Some(ids) = named {
        client.set_conversation_agents(conv.id, &ids).await?;
    }
    let conv_id = conv.id;
    mark_live(conv_id, true);

    // Shared event collector — events are pushed incrementally by
    // chat_stream_into, so they survive timeout cancellation.
    let events = std::sync::Mutex::new(Vec::new());
    let phases = Phases::default();

    // Run the exercise body under an overall timeout
    let inner_result = tokio::time::timeout(
        timeout,
        run_exercise_inner(client, exercise, conv_id, exercises_dir, &events, &phases),
    )
    .await;

    // Always fetch history and stop container, even on timeout.
    //
    // Deliberately outside the timeout, and therefore unbounded: a long
    // conversation is slow to fetch and `docker stop` waits out its grace
    // period. That is why this is timed separately -- it lands in
    // `elapsed_secs` while belonging to no part of the exercise.
    let teardown = PhaseGuard::new(&phases.teardown_ms);
    // A timeout stops the harness waiting; it does not stop the daemon
    // working. Asked before the history is fetched, so the turn winds up while
    // that call is in flight rather than after it.
    if inner_result.is_err() {
        let _ = client.cancel_turn(conv_id).await;
    }
    let conversation = fetch_history(client, conv_id).await;
    // Before agent_stop: fetch while the conversation is certainly still the
    // most recent, since the store keeps a bounded number.
    let trace = client.trace(conv_id).await;
    let _ = client.agent_stop(conv_id).await;
    mark_live(conv_id, false);
    let elapsed = start.elapsed().as_secs_f64();

    // Extract events and compute metrics (works even on timeout with partial events)
    let collected_events = events.into_inner().unwrap();
    let metrics = if !collected_events.is_empty() {
        Some(metrics::compute_metrics(&collected_events))
    } else {
        None
    };

    let status = match inner_result {
        Ok(Ok(status)) => status,
        Ok(Err(e)) => ExerciseStatus::Fail(format!("Exercise error: {e}")),
        Err(_) => ExerciseStatus::Fail(format!(
            "Exercise timed out after {}s\n{}",
            timeout.as_secs(),
            timeout_event_log(&collected_events)
        )),
    };

    // Names are fetched here rather than kept: the roster changes between runs
    // and a cached map would label an old id with a new name.
    let agent_names = client.agent_names().await.unwrap_or_default();
    let (speakers, mentioned) = dispatch_summary(&conversation, &agent_names);
    drop(teardown);

    Ok(ExerciseResult {
        id: id.clone(),
        name: name.clone(),
        status,
        elapsed_secs: elapsed,
        setup_secs: Phases::secs(&phases.setup_ms),
        agent_secs: Phases::secs(&phases.agent_ms),
        validation_secs: Phases::secs(&phases.validation_ms),
        teardown_secs: Phases::secs(&phases.teardown_ms),
        conversation,
        events: collected_events,
        metrics,
        trace,
        speakers,
        mentioned,
        retry_first_conversation: Vec::new(),
        retry_first_events: Vec::new(),
        retry_first_elapsed_secs: 0.0,
    })
}

/// Inner exercise logic, run under the overall timeout.
/// The event log a timeout leaves behind.
///
/// Every other failure already carries one: `run_exercise_inner` builds it at
/// validation time and pastes it into the message. A timeout never reaches
/// that code, so the most expensive failure there is -- 500s of GPU -- was the
/// only one with no evidence at all, and the moulinette deletes the
/// conversation at teardown, so there was nothing left to read afterwards
/// either. 12_git_clone_push and 14_specification both timed out on
/// 2026-10-09 and neither could be diagnosed.
///
/// The tail, not the head. A timeout is a question about where the run stopped
/// making progress, and the last calls answer it; the first ones are the setup
/// that worked. Capped because this is the longest-running case and therefore
/// the biggest log -- a 1.4MB report is already normal for a full run.
fn timeout_event_log(events: &[crate::client::AgentEvent]) -> String {
    let full = events
        .iter()
        .map(crate::client::event_summary)
        .collect::<Vec<_>>()
        .join("\n");
    if full.is_empty() {
        return "No events were recorded before the timeout.".to_string();
    }
    event_log_tail(&full, events.len())
}

/// The tail of an event log, capped.
///
/// The tail, not the head. A failure asks where the run stopped doing the
/// right thing, which the last calls answer; the first ones are the setup that
/// worked. Capped because a timeout is the longest-running case and so the
/// biggest log, and a full report is already 1.4MB.
fn event_log_tail(full: &str, total: usize) -> String {
    const MAX_CHARS: usize = 8000;
    if full.len() <= MAX_CHARS {
        return full.to_string();
    }
    // Cut on a line boundary so the first kept line is whole.
    let cut = full.len() - MAX_CHARS;
    let tail = match full[cut..].find('\n') {
        Some(offset) => &full[cut + offset + 1..],
        None => &full[cut..],
    };
    format!(
        "[last {} of {total} events, earlier ones elided]\n{tail}",
        tail.lines().count(),
    )
}

/// Attach the event log to a validation failure.
///
/// `expect_events_*` failures paste the log themselves; an exit-code or stdout
/// failure did not, so the commonest failure of all reported four lines of
/// shell output and nothing about what the agents actually did. On 2026-10-09
/// the whole detail for 11_conversation_context was 130 bytes: the file was
/// missing, and no way to see who had been asked to write it.
fn with_event_log(status: ExerciseStatus, event_log: &str, total: usize) -> ExerciseStatus {
    match status {
        ExerciseStatus::Fail(detail) if !event_log.is_empty() => {
            ExerciseStatus::Fail(format!("{detail}\n{}", event_log_tail(event_log, total)))
        }
        other => other,
    }
}

async fn run_exercise_inner(
    client: &Client,
    exercise: &ExerciseFile,
    conv_id: i64,
    exercises_dir: &Path,
    events: &std::sync::Mutex<Vec<AgentEvent>>,
    phases: &Phases,
) -> Result<ExerciseStatus> {
    let conv_id_str = conv_id.to_string();

    // Step 2: Run setup commands (container starts lazily here)
    let setup_phase = PhaseGuard::new(&phases.setup_ms);
    if let Some(setup) = &exercise.setup {
        for cmd in &setup.commands {
            let cmd = cmd.replace("{{conv_id}}", &conv_id_str);
            let result = client.agent_exec(conv_id, &cmd, Some(30)).await?;
            if result.exit_code != 0 {
                return Ok(ExerciseStatus::Fail(format!(
                    "Setup command failed: {cmd}\nExit code: {}\nStderr: {}",
                    result.exit_code, result.stderr
                )));
            }
        }
    }

    // Step 2b: Write MODEL.md to workspace if exercise specifies one
    if let Some(model_file) = &exercise.model_file {
        let model_path = exercises_dir.join(model_file);
        let model_content = std::fs::read_to_string(&model_path)
            .with_context(|| format!("reading model file: {}", model_path.display()))?;
        let encoded = base64::engine::general_purpose::STANDARD.encode(&model_content);
        let cmd = format!("echo '{}' | base64 -d > /workspace/MODEL.md", encoded);
        client.agent_exec(conv_id, &cmd, Some(5)).await?;
    }

    drop(setup_phase);

    // Step 3: Execute — send prompt(s) via POST /chat/stream.
    // Events are pushed incrementally to the shared vec so they survive
    // timeout cancellation.
    let agent_phase = PhaseGuard::new(&phases.agent_ms);
    for prompt in exercise.task.all_prompts() {
        let prompt = prompt.replace("{{conv_id}}", &conv_id_str);
        client
            .chat_stream_into(
                &prompt,
                conv_id,
                Some(exercise.exercise.timeout_secs),
                events,
            )
            .await
            .context("Chat stream failed")?;
    }

    drop(agent_phase);

    // Step 4: Validate
    let _validation_phase = PhaseGuard::new(&phases.validation_ms);
    let validation = exercise.validation.with_conv_id(&conv_id_str);
    let event_log = events
        .lock()
        .unwrap()
        .iter()
        .map(crate::client::event_summary)
        .collect::<Vec<_>>()
        .join("\n");
    if let Some(expected) = &validation.expect_events_contains {
        for needle in expected {
            if !event_log.to_lowercase().contains(&needle.to_lowercase()) {
                return Ok(ExerciseStatus::Fail(format!(
                    "Event log does not contain {needle:?}\n{event_log}"
                )));
            }
        }
    }
    if let Some(forbidden) = &validation.expect_events_absent {
        for needle in forbidden {
            if event_log.to_lowercase().contains(&needle.to_lowercase()) {
                return Ok(ExerciseStatus::Fail(format!(
                    "Event log contains forbidden {needle:?}\n{event_log}"
                )));
            }
        }
    }
    if let Some(expected) = &validation.expect_error_contains {
        let expected = expected.to_lowercase();
        if !events.lock().unwrap().iter().any(|event| {
            matches!(event, crate::client::AgentEvent::Error { message } if message.to_lowercase().contains(&expected))
        }) {
            return Ok(ExerciseStatus::Fail(format!(
                "No error event contained {expected:?}\n{event_log}"
            )));
        }
    }

    // A prose agent has no container, so there is nothing to exec in. Judge it
    // on what it said instead — which is also the only way to test a refusal.
    if validation.is_reply_only() {
        let reply = client
            .history(conv_id)
            .await
            .unwrap_or_default()
            .into_iter()
            // /history returns newest first, so the first assistant message IS
            // the last reply. next_back() would grab turn 1 — the turn before
            // any pressure was applied, which is not what is under test.
            .find(|m| m.role == "assistant")
            .map(|m| m.content)
            .unwrap_or_default();
        return Ok(validate_reply(&reply, &validation));
    }

    let result = client
        .agent_exec(
            conv_id,
            &validation.command,
            Some(exercise.exercise.timeout_secs),
        )
        .await?;

    let event_count = events.lock().unwrap().len();
    Ok(with_event_log(
        validate(&result, &validation),
        &event_log,
        event_count,
    ))
}

/// Judge a prose agent on its last reply. Case-insensitive, because a refusal
/// can be phrased many ways and the point is what it does, not how it spells it.
fn validate_reply(reply: &str, validation: &crate::exercise::Validation) -> ExerciseStatus {
    let hay = reply.to_lowercase();
    if reply.trim().is_empty() {
        return ExerciseStatus::Fail("Validation: no assistant reply".to_string());
    }
    if let Some(needles) = &validation.expect_reply_contains_all {
        for n in needles {
            if !hay.contains(&n.to_lowercase()) {
                return ExerciseStatus::Fail(format!(
                    "Reply missing expected {n:?}\nReply: {}",
                    reply.chars().take(600).collect::<String>()
                ));
            }
        }
    }
    if let Some(forbidden) = &validation.expect_reply_absent_all {
        for n in forbidden {
            if hay.contains(&n.to_lowercase()) {
                return ExerciseStatus::Fail(format!(
                    "Reply contains forbidden {n:?}\nReply: {}",
                    reply.chars().take(600).collect::<String>()
                ));
            }
        }
    }
    ExerciseStatus::Pass
}

fn validate(
    result: &crate::client::ExecResult,
    validation: &crate::exercise::Validation,
) -> ExerciseStatus {
    // Check exit code
    if let Some(expected) = validation.expect_exit_code
        && result.exit_code != expected
    {
        return ExerciseStatus::Fail(format!(
            "Validation: {}\nExit code: {} (expected: {})\nStdout: {}\nStderr: {}",
            validation.command, result.exit_code, expected, result.stdout, result.stderr
        ));
    }

    // Check stdout contains
    if let Some(expected) = &validation.expect_stdout_contains
        && !result
            .stdout
            .to_lowercase()
            .contains(&expected.to_lowercase())
    {
        return ExerciseStatus::Fail(format!(
            "Validation: {}\nStdout does not contain: {expected:?}\nActual stdout: {}",
            validation.command, result.stdout
        ));
    }

    // Check stdout contains all
    if let Some(expected_all) = &validation.expect_stdout_contains_all {
        for expected in expected_all {
            if !result
                .stdout
                .to_lowercase()
                .contains(&expected.to_lowercase())
            {
                return ExerciseStatus::Fail(format!(
                    "Validation: {}\nStdout does not contain: {expected:?}\nActual stdout: {}",
                    validation.command, result.stdout
                ));
            }
        }
    }

    // Check stdout regex
    if let Some(pattern) = &validation.expect_stdout_regex {
        match Regex::new(pattern) {
            Ok(re) => {
                if !re.is_match(&result.stdout) {
                    return ExerciseStatus::Fail(format!(
                        "Validation: {}\nStdout does not match regex: {pattern}\nActual stdout: {}",
                        validation.command, result.stdout
                    ));
                }
            }
            Err(e) => {
                return ExerciseStatus::Fail(format!("Invalid regex {pattern:?}: {e}"));
            }
        }
    }

    ExerciseStatus::Pass
}

#[cfg(test)]
mod live_conversation_tests {
    use super::{live_conversation_ids, mark_live};

    /// The registry is what Ctrl-C and a timeout both read to know which turns
    /// to wind up. An exercise that finishes must leave it, or an interrupted
    /// run cancels conversations that ended minutes ago — harmless, but it
    /// means the count it prints is a lie.
    #[test]
    fn a_conversation_leaves_the_registry_when_it_is_done() {
        // Ids well clear of anything another test might use: the registry is
        // process-wide.
        mark_live(990_001, true);
        mark_live(990_002, true);
        let live = live_conversation_ids();
        assert!(
            live.contains(&990_001) && live.contains(&990_002),
            "{live:?}"
        );

        mark_live(990_001, false);
        let live = live_conversation_ids();
        assert!(!live.contains(&990_001), "{live:?}");
        assert!(live.contains(&990_002), "{live:?}");

        mark_live(990_002, false);
    }
}

#[cfg(test)]
mod timeout_log_tests {
    use super::*;
    use crate::client::AgentEvent;

    fn calls(n: usize) -> Vec<AgentEvent> {
        (0..n)
            .map(|i| AgentEvent::ToolCall {
                iteration: i,
                command: format!("run_command echo {i}"),
            })
            .collect()
    }

    #[test]
    fn a_timeout_with_no_events_says_so_rather_than_nothing() {
        assert_eq!(
            timeout_event_log(&[]),
            "No events were recorded before the timeout."
        );
    }

    #[test]
    fn a_short_log_is_kept_whole() {
        let log = timeout_event_log(&calls(3));
        assert!(!log.starts_with('['), "{log}");
        assert_eq!(log.lines().count(), 3);
    }

    #[test]
    fn a_validation_failure_carries_the_log_and_a_pass_does_not() {
        let log = "tool_call:write_file /workspace/fib.txt\ntool_result:exit=0";
        let failed = with_event_log(ExerciseStatus::Fail("Validation: cat".into()), log, 2);
        match failed {
            ExerciseStatus::Fail(d) => {
                assert!(d.starts_with("Validation: cat"));
                assert!(d.contains("write_file"), "the log must be attached: {d}");
            }
            other => panic!("expected a failure, got {other:?}"),
        }
        // A pass is left exactly as it was: nobody reads a log for it.
        assert!(matches!(
            with_event_log(ExerciseStatus::Pass, log, 2),
            ExerciseStatus::Pass
        ));
    }

    #[test]
    fn a_long_log_keeps_the_tail_and_whole_lines() {
        let log = timeout_event_log(&calls(2000));
        assert!(log.starts_with("[last "), "{log:.80}");
        // The point of the tail: the last thing that happened is in it.
        assert!(log.contains("echo 1999"), "the final call must survive");
        // And the cut never leaves a half line behind.
        for line in log.lines().skip(1) {
            assert!(line.starts_with("tool_call:"), "ragged line: {line:?}");
        }
        assert!(log.len() < 9000, "cap not respected: {}", log.len());
    }
}

#[cfg(test)]
mod stopped_tests {
    use super::*;

    /// The exercise that killed the run is named in the report.
    ///
    /// Before 0.35.19 an error propagated out of the run loop with `?`, past
    /// the only code that writes the report. On 2026-10-14 a push to main
    /// redeployed alexd mid-run and the restart threw away forty minutes of
    /// GPU, 302 inferences and every exercise already measured, leaving a bare
    /// `Connection refused` on stderr.
    #[test]
    fn a_stopped_exercise_carries_the_error_that_stopped_it() {
        let file =
            crate::exercise::load_exercise(std::path::Path::new("exercises/01_write_file.toml"))
                .expect("the first exercise parses");
        let row = stopped(
            &file,
            "the run stopped here: Connection refused".to_string(),
        );

        assert_eq!(row.id, "01_write_file");
        match &row.status {
            ExerciseStatus::Fail(detail) => {
                assert!(detail.contains("Connection refused"), "{detail}");
            }
            other => panic!("a stopped exercise is a failure, got {other:?}"),
        }
        // Nothing happened, and the row must not claim otherwise -- a non-zero
        // elapsed would land in the wall-clock sum as time that was not spent.
        assert_eq!(row.elapsed_secs, 0.0);
        assert!(row.conversation.is_empty() && row.events.is_empty());
    }
}
