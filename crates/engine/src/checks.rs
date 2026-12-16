//! Checks: the command that proves a task, how it is validated, run and refreshed.

use crate::*;

pub(crate) const ARTIFACT_CHECK_TIMEOUT_SECS: u64 = 120;
/// Name of the first file-rewriting tool invoked by `cmd`, if any.
///
/// Matches on command position (start of the string, or just after `&&`, `||`,
/// `;`) so a path or argument that merely contains the word — say
/// `test -s /workspace/black/out.txt` — is not flagged.
pub(crate) fn mutating_check_tool(cmd: &str) -> Option<&'static str> {
    const MUTATING: [&str; 5] = ["rustfmt", "black", "prettier", "isort", "autopep8"];
    for segment in cmd
        .split("&&")
        .flat_map(|s| s.split("||"))
        .flat_map(|s| s.split(';'))
    {
        let words: Vec<&str> = segment.split_whitespace().collect();
        let Some(head) = words.first() else { continue };
        let head = head.rsplit('/').next().unwrap_or(head);
        if let Some(m) = MUTATING.iter().find(|m| *m == &head) {
            return Some(m);
        }
        // `cargo fmt` rewrites too, while `cargo build`/`test`/`check` do not.
        if head == "cargo" && words.get(1) == Some(&"fmt") {
            return Some("cargo fmt");
        }
    }
    None
}

/// True when `cmd` contains a real shell pipe.
///
/// `contains('|')` is not good enough: `||` is logical-OR, which does not mask
/// exit codes, and a `|` inside quotes (`grep -E 'PASS|FAIL'`) is a literal.
/// Treating either as a pipe silently cleared the check on run 10h49 step 2,
/// which is what turned a bounded step into an unverifiable one.
/// The last command of a pipeline, when it is one that always exits 0.
///
/// `tail -3` returns 0 on any input, so `gradle build | tail -3` says nothing
/// about the build. `wc -l` likewise — but `wc -l | grep '^3$'` ends on
/// `grep`, which fails when the count is wrong, and that pipeline is a perfectly
/// good check.
///
/// Named commands rather than a guess: the list is short, and everything not on
/// it is assumed to decide something. Being wrong in that direction costs a
/// check that proves less than it claims; being wrong in the other costs an
/// agent its only way forward, which is what the blanket rule did.
pub(crate) fn pipeline_cannot_fail(cmd: &str) -> Option<&'static str> {
    const ALWAYS_ZERO: [&str; 12] = [
        "tail", "head", "cat", "true", "tee", "wc", "sort", "uniq", "tr", "rev", "nl", "column",
    ];
    if !contains_real_pipe(cmd) {
        return None;
    }
    let last = split_outside_quotes(cmd, b'|').pop()?;
    let head = last.split_whitespace().next()?;
    let head = head.rsplit('/').next().unwrap_or(head);
    ALWAYS_ZERO.iter().find(|c| **c == head).copied()
}

/// Split on `sep` at the top level, ignoring quoted sections. Shares its
/// scanner shape with [`contains_real_pipe`], which answers the narrower
/// question of whether any such separator exists.
pub(crate) fn split_outside_quotes(cmd: &str, sep: u8) -> Vec<&str> {
    let b = cmd.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut quote: Option<u8> = None;
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                } else if q == b'"' && c == b'\\' {
                    i += 1;
                }
            }
            None => match c {
                b'\'' | b'"' => quote = Some(c),
                b'\\' => i += 1,
                b'|' if sep == b'|' => {
                    if b.get(i + 1) == Some(&b'|') {
                        i += 1;
                    } else {
                        parts.push(&cmd[start..i]);
                        start = i + 1;
                    }
                }
                _ => {}
            },
        }
        i += 1;
    }
    parts.push(&cmd[start..]);
    parts
}

pub(crate) fn contains_real_pipe(cmd: &str) -> bool {
    let b = cmd.as_bytes();
    let mut i = 0;
    let mut quote: Option<u8> = None;
    while i < b.len() {
        let c = b[i];
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                } else if q == b'"' && c == b'\\' {
                    i += 1; // skip the escaped character
                }
            }
            None => match c {
                b'\'' | b'"' => quote = Some(c),
                b'\\' => i += 1, // skip the escaped character
                b'|' => {
                    if b.get(i + 1) == Some(&b'|') {
                        i += 1; // logical OR, consume both bytes
                    } else {
                        return true;
                    }
                }
                _ => {}
            },
        }
        i += 1;
    }
    false
}

/// One task an agent said it was doing, and what would prove it.
///
/// Kept in a list for the whole turn: `finish_task` replays every one of
/// them, so finishing means every declared condition holds, not just the last.
#[derive(Clone)]
pub(crate) struct DeclaredTask {
    pub(crate) title: String,
    pub(crate) check: String,
    /// What the output must contain. `None` means the exit code decides.
    pub(crate) expected: Option<String>,
    /// The check was already green when it was declared, before the agent had
    /// touched anything. Such a task is recorded as already accomplished: it
    /// costs no budget and is still replayed at the end.
    pub(crate) accomplished_on_arrival: bool,
    /// What the check said the last time it ran, replayed into the prompt.
    pub(crate) observed: Option<CheckObservation>,
}

/// A declared check's last verdict, carried into every turn's prompt.
///
/// Running the checks before each inference is near-free and the measurement
/// says so: tools are 0.9% of a run's wall clock (1562s against 172250s of
/// inference over 759 exercises) and 99% of checks return in under half a
/// second. One inference costs more than replaying every check an agent has
/// declared.
///
/// What it buys is the thing the loop could not tell the agent: on 2026-10-04
/// `26_wiki_extract_plaintext` and `37_train_simple_bpe` spent 2308s and 2620s
/// and failed on `no tests ran in 0.00s` -- pytest collected nothing. The
/// output saying so existed from the first turn and was shown to nobody.
#[derive(Clone)]
pub(crate) struct CheckObservation {
    pub(crate) passed: bool,
    /// Head of stdout+stderr, enough to name a failure without carrying a log.
    pub(crate) output: String,
    /// Too slow to replay, or unreachable. Not replayed again: a `cargo test`
    /// that hangs would cost its full timeout every single turn, which is the
    /// waste this mechanism exists to remove.
    ///
    /// This is not a verdict. The check may well pass — `finish_task` runs it
    /// with four times the budget — so the prompt says the check was not
    /// evaluated and falls back to the state the task was filed under, rather
    /// than claiming it is broken.
    pub(crate) unusable: bool,
}

/// Why a check command was refused, in words the agent can act on.
///
/// A refusal that names a constraint without naming the fix turns one failure
/// into a loop. Measured on pando, 2026-09-26: kotliner offered
/// `gradle build --quiet 2>&1 | tail -3`, was told it needed "one valid
/// read-only check_command", and tried `| grep -E '(BUILD|FAILED)'` then
/// `| tail -5` -- 23 repeated tool calls, the whole remaining budget, varying
/// everything except the pipe that was the only fault. The message had named
/// the wrong rule: `gradle build` is not mutating and was never the problem.
///
/// So each rule says what it caught and what to write instead, the way
/// `edit_file` already answers an insert with
/// "pass end_line=start_line-1" -- the refusal that works.
pub(crate) struct CheckRefusal {
    pub(crate) reason: &'static str,
    pub(crate) advice: &'static str,
}

impl CheckRefusal {
    pub(crate) fn message(&self) -> String {
        format!(
            "Error: finish_task needs a check_command that proves the result. {} {}",
            self.reason, self.advice
        )
    }
}

/// Whether a check will be observed failing before it is believed.
///
/// A piped check was refused outright until 2026-10-01, on the grounds that
/// the status of a pipeline is its last command's. That is true and the
/// conclusion drawn from it was not: being the last command's status is
/// usually the point.
///
/// ```text
/// grep '<page title=' dump.xml | wc -l | grep '^3$'
/// ```
///
/// fails when the count is not three. The pipe makes that check *stronger*,
/// and refusing it sent an agent back with nothing to change.
///
/// What actually cannot fail is a pipeline ending in a command that exits 0
/// whatever it is fed -- `| tail`, `| cat`, `| true`, or a bare `| wc -l`.
/// That is what [`pipeline_cannot_fail`] looks for, and the rule is now
/// narrow enough to be right.
///
/// `CheckUse` remains because a baseline observes the property directly: a
/// check that cannot fail comes back green before any work, and that catches
/// the cases the list does not name.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum CheckUse {
    /// Run before the work, so masking shows up as a green baseline.
    Baselined,
    /// Believed on its exit code alone. The syntax rule still applies.
    OnTrust,
}

/// Validate an agent- or planner-generated check command.
///
/// `Err` when the command contains patterns that will always fail or mask exit
/// codes: angle-bracket placeholders (`<…>`), a formatter that rewrites the
/// files it is supposed to inspect, or — for a check nobody will see fail
/// first — a shell pipe.
pub(crate) fn validate_check_command(
    cmd: &str,
    conversation_id: i64,
    step: u32,
    use_: CheckUse,
) -> Result<String, CheckRefusal> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return Err(CheckRefusal {
            reason: "It was empty.",
            advice: "Pass one command that exits non-zero when the work is wrong, \
                     e.g. `cargo test --manifest-path /workspace/x/Cargo.toml`.",
        });
    }

    // An unresolved <PLACEHOLDER> used to be refused here, by looking for a
    // `<` with a `>` after it. That matches far more than placeholders:
    // `test $(wc -l < f) -ge 10`, and any Python one-liner comparing two
    // numbers. Four of the five declarations refused on 2026-10-01 were this
    // rule, each one an agent out of budget whose only way forward had just
    // been closed for a reason it could not act on.
    //
    // Like the pipe rule, it guesses at something a baseline observes: a check
    // naming a file that does not exist fails loudly at declaration, and the
    // agent is told. So it applies only where nothing will run the command
    // first.
    if use_ == CheckUse::OnTrust
        && trimmed.contains('<')
        && trimmed
            .split('<')
            .skip(1)
            .any(|part| part.contains('>') && !part.starts_with('&'))
    {
        warn!(
            conversation_id,
            step,
            check = trimmed,
            "artifact check contains placeholder, rejecting"
        );
        return Err(CheckRefusal {
            reason: "It still contains a <placeholder>.",
            advice: "Write the real path or value.",
        });
    }

    // A check that rewrites files is not a check: it mutates the very thing it
    // is meant to verify, so a later step can pass or fail for reasons the
    // agent never caused. Observed in run 10h35: `rustfmt --edition 2024
    // .../Cargo.toml` as an artifact check.
    if let Some(tool) = mutating_check_tool(trimmed) {
        warn!(
            conversation_id,
            step,
            check = trimmed,
            tool,
            "artifact check rewrites files, rejecting"
        );
        return Err(CheckRefusal {
            reason: "It runs a formatter, which rewrites the files it is meant to inspect.",
            advice: "Use a command that only reads, e.g. `cargo fmt --check` instead of \
                     `cargo fmt`. Builds and tests are fine: `cargo test`, `go build` and \
                     `gradle build` are all accepted.",
        });
    }

    // Detect piping which masks exit codes
    if let Some(tail) = pipeline_cannot_fail(trimmed) {
        warn!(
            conversation_id,
            step,
            check = trimmed,
            tail,
            "artifact check ends in a command that always succeeds, rejecting"
        );
        return Err(CheckRefusal {
            reason: "It ends in a command that exits 0 whatever it is given, so the check \
                     cannot fail.",
            advice: "End on something that decides: `… | grep -q PATTERN`, or drop the \
                     pipe entirely — output is truncated for you, so `| tail` and \
                     `| head` are never needed.",
        });
    }

    Ok(trimmed.to_string())
}

/// A check that ran out of its 120 seconds.
///
/// Negative, so it cannot collide with a real exit status, and distinct from
/// [`CHECK_COULD_NOT_RUN`] because the two are different facts: one says the
/// command is wrong or slow, the other says nothing about the command at all.
/// They shared -1 until 2026-09-30, and that is why 35% of `finish_task` calls
/// across four runs could not be explained -- the commands behind them read as
/// perfectly ordinary (`cat f | grep -q … && echo SUCCESS`), which is the shape
/// of a container that was not there rather than of a check that hung.
pub(crate) const CHECK_TIMED_OUT: i32 = -1;

/// The check never reached a shell: no container, exec refused, transport
/// gone. Not the agent's fault and not evidence about its work.
pub(crate) const CHECK_COULD_NOT_RUN: i32 = -2;

/// What an agent expects to see, when it said so.
///
/// `None` means the exit code decides, which is what a shell command means on
/// its own. `Some` means the *output* decides, and the exit code is ignored.
///
/// That inversion is the whole feature. Asked for a command that exits 0 only
/// when the work is done, agents write the assertion in prose instead:
/// "file exists at /workspace/multiline.txt and contains …", 28 times in the
/// run of 2026-10-01. They know what must be true; they cannot turn it into an
/// exit code. `expected_output` is the field that matches how they already
/// think -- `cat the file`, and say what should be in it.
///
/// Substring rather than equality, on trimmed output: an agent naming what
/// must appear is right, and an agent reproducing a whole file byte for byte
/// is reciting.
/// The file body under a reader's `N\t` prefixes, for a check to compare.
///
/// `expected_output` is what the file must contain, written as file text. A
/// reader's result is numbered, so any needle spanning two lines could never
/// be found in it: on 2026-10-19 (67) `"42\n7\n19\n3\n25"` was checked against
/// `"1\t42\n2\t7\n..."` while the file was right, the task stayed open, and
/// command re-sorted it for 1600 s. Only a body where *every* line carries the
/// prefix is stripped -- `ls` output is left as it is.
pub(crate) fn strip_line_numbers(output: &str) -> String {
    let numbered = |line: &str| {
        line.split_once('\t')
            .is_some_and(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    };
    if output.lines().next().is_none() || !output.lines().all(numbered) {
        return output.to_string();
    }
    let mut body: String = output
        .lines()
        .filter_map(|line| line.split_once('\t').map(|(_, rest)| rest))
        .collect::<Vec<_>>()
        .join("\n");
    body.push('\n');
    body
}

pub(crate) fn output_matches(output: &str, expected: Option<&str>) -> Option<bool> {
    let needle = expected?.trim();
    (!needle.is_empty()).then(|| output.contains(needle))
}

#[allow(clippy::too_many_arguments)]
/// Run a check written as a tool call, and say what it printed.
///
/// A shell check is unbounded: pipes that swallow an exit code, `|| true`,
/// a `python3 -c` that trains a tokenizer in the slot meant for its proof.
/// Every guard around `check_command` treats one of those symptoms. A tool
/// call has a name and arguments and cannot be composed, which removes the
/// temptation rather than policing it.
///
/// The decisive reason is narrower: an agent with no container cannot run
/// shell at all. eclaireur, archiviste and veilleur therefore cannot carry a
/// check today, so their tasks never close on their own — and a chain that
/// begins with a search cannot begin.
///
/// Only tools that observe. A check that changes something is not a check,
/// and the one that rewrites a file before testing it is how `cargo fmt`
/// ended up in the refusal list for the shell version.
pub(crate) async fn run_check_tool(
    agent_manager: &AgentManager,
    conversation_id: i64,
    tool: &str,
    args: &serde_json::Value,
    working_dir: &str,
) -> (bool, String) {
    if tool == "called" {
        let wanted = args
            .get("tool")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let count = args
            .get("count")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(1) as usize;
        // From the trace, which is the daemon's own record of what ran — not
        // from the agent saying so, which is the thing a check exists to avoid
        // taking on trust.
        let seen = trace::get(conversation_id)
            .map(|t| {
                t.turns
                    .iter()
                    .flat_map(|turn| turn.tool_calls.iter())
                    .filter(|call| call.name == wanted)
                    .count()
            })
            .unwrap_or(0);
        return (
            seen >= count,
            format!("{wanted} called {seen} time(s), {count} wanted"),
        );
    }
    let Some(parsed) = store::AgentTool::parse(tool) else {
        return (false, format!("Check tool '{tool}' does not exist."));
    };
    if parsed.changes_state() && parsed.binary().is_none() {
        return (
            false,
            format!("'{tool}' changes things; a check has to observe, not act."),
        );
    }

    // A binary runs in the container with the arguments as given: one list
    // element per argument, which is the whole point — no quoting, no shell.
    if let Some(binary) = parsed.binary() {
        let mut argv = vec![binary.to_string()];
        argv.extend(
            args.get("args")
                .and_then(|v| v.as_array())
                .map(Vec::as_slice)
                .unwrap_or_default()
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string)),
        );
        let cwd = args
            .get("cwd")
            .and_then(|v| v.as_str())
            .unwrap_or(working_dir);
        return match agent_manager
            .exec_argv(
                conversation_id,
                &argv,
                Some(cwd),
                Some(DECLARED_CHECK_REFRESH_SECS),
            )
            .await
        {
            Ok(result) => (
                !result.timed_out && result.exit_code == 0,
                format!("{}{}", result.stdout, result.stderr),
            ),
            Err(error) => (false, format!("Check could not run: {error}")),
        };
    }

    match tool {
        "read_file" | "find_block" | "ls" => {
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            match agent_manager
                .read_file(conversation_id, path, None, None)
                .await
            {
                Ok(result) => (result.success, strip_line_numbers(&result.content)),
                Err(error) => (false, format!("Check could not read {path}: {error}")),
            }
        }
        // Daemon-side readers: these are what make a check possible for an
        // agent that has no container at all.
        // `quote` is deliberately absent: it cites the output of a previous
        // call in the same turn, and a check runs outside any turn. There is
        // nothing for it to quote from here.
        name if tools::find(name).is_some_and(|t| t.observes()) => {
            let call = ToolCall {
                id: None,
                function: llm::ToolCallFunction {
                    name: tool.to_string(),
                    arguments: args.clone(),
                },
            };
            let (output, exit_code) = match tools::find(name) {
                Some(observer) => observer.execute(&call).await,
                None => unreachable!("the guard found it"),
            };
            (exit_code == 0, output)
        }
        other => (
            false,
            format!("'{other}' cannot be used as a check from here."),
        ),
    }
}

pub(crate) async fn execute_artifact_check_expecting(
    agent_manager: &AgentManager,
    conversation_id: i64,
    command: &str,
    expected: Option<&str>,
    working_dir: &str,
    tx: &EventTx,
    evidence: &mut AttemptEvidence,
) -> (bool, String, i32) {
    match agent_manager
        .exec(
            conversation_id,
            command,
            Some(working_dir),
            Some(ARTIFACT_CHECK_TIMEOUT_SECS),
        )
        .await
    {
        Ok(check_result) => {
            let mut output = format!("{}{}", check_result.stdout, check_result.stderr);
            // With an expectation, the output is the verdict and the exit code
            // is not consulted: `gradle build | tail -3` expecting
            // "BUILD SUCCESSFUL" is a fine check, and refusing it for ending on
            // `tail` would be guarding a number nobody reads.
            let passed = !check_result.timed_out
                && output_matches(&output, expected).unwrap_or(check_result.exit_code == 0);
            if check_result.timed_out {
                if !output.is_empty() && !output.ends_with('\n') {
                    output.push('\n');
                }
                output.push_str("Artifact check timed out");
            }
            let exit_code = if check_result.timed_out {
                CHECK_TIMED_OUT
            } else {
                check_result.exit_code
            };
            evidence.record_check(command, &output, exit_code);
            emit(
                tx,
                ChatStreamEvent::ArtifactCheck {
                    command: command.to_string(),
                    exit_code,
                    passed,
                },
            );
            (passed, output, exit_code)
        }
        Err(error) => {
            // Logged, not only returned. This is the daemon failing to reach
            // its own container, and until now the only trace of it was an
            // exit code in a moulinette report -- the same silence that hid
            // nine lost exercises behind a 500 nobody wrote down.
            warn!(conversation_id, %error, command, "artifact check could not run");
            let output = format!("Artifact check could not run: {error}");
            evidence.record_check(command, &output, CHECK_COULD_NOT_RUN);
            emit(
                tx,
                ChatStreamEvent::ArtifactCheck {
                    command: command.to_string(),
                    exit_code: CHECK_COULD_NOT_RUN,
                    passed: false,
                },
            );
            (false, output, CHECK_COULD_NOT_RUN)
        }
    }
}

/// Put the effective directory on the last context line sent to the model.
/// Reuse an existing user message when possible so checkpoint/continuation
/// messages keep their identity for loop bookkeeping and tests.
/// What the agent has committed to, replaced in the prompt each turn.
///
/// `finish_task` replays every declared check, so an agent that cannot see its
/// own list is working towards conditions it has forgotten. This is the half
/// that makes the list useful to the agent rather than only to the daemon.
///
/// Replaced rather than appended: the list grows, and pushing a new copy each
/// turn would leave every older version in the context -- the compaction
/// problem this codebase has spent a month on, recreated by a status line.
/// How long a check gets when it is replayed for the prompt.
///
/// Shorter than [`ARTIFACT_CHECK_TIMEOUT_SECS`], which is what a check gets
/// when the agent is explicitly asking for a verdict: here nobody waits on the
/// answer except the next prompt.
///
/// It was 15s and that cut real checks. Measured over the runs to 2026-10-04,
/// 2% of executed checks run past 15s and 1% past 30s, and they are the heavy
/// ones — `cargo test`, `pytest` on a real tree — so exactly the exercises
/// worth saving. A timeout here is an *absence* of verdict, and the first
/// version wrote it down as one.
pub(crate) const DECLARED_CHECK_REFRESH_SECS: u64 = 30;

/// Head of a check's output kept for the prompt.
///
/// `no tests ran in 0.00s` is 21 characters. A compiler's first error is a few
/// lines. Beyond that a check is printing a log, and a log in the prompt is
/// the problem, not the diagnosis.
pub(crate) const DECLARED_CHECK_OUTPUT_CHARS: usize = 400;

pub(crate) async fn refresh_declared_checks(
    agent_manager: &AgentManager,
    conversation_id: i64,
    tasks: &mut [DeclaredTask],
    working_dir: &str,
) {
    for task in tasks.iter_mut() {
        if task.observed.as_ref().is_some_and(|o| o.unusable) {
            continue;
        }
        let observed = match agent_manager
            .exec(
                conversation_id,
                &task.check,
                Some(working_dir),
                Some(DECLARED_CHECK_REFRESH_SECS),
            )
            .await
        {
            Ok(result) => {
                let output = format!("{}{}", result.stdout, result.stderr);
                let passed = !result.timed_out
                    && output_matches(&output, task.expected.as_deref())
                        .unwrap_or(result.exit_code == 0);
                if result.timed_out {
                    // Logged because it is invisible otherwise: the trace
                    // records tool calls, and this runs outside them. Without
                    // it, a check wrongly dropped from the prompt leaves no
                    // mark anywhere and can only be found by reading prompts.
                    warn!(
                        conversation_id,
                        check = %task.check,
                        secs = DECLARED_CHECK_REFRESH_SECS,
                        "declared check too slow to replay, dropping it from the prompt"
                    );
                }
                CheckObservation {
                    passed,
                    output: truncate_str(output.trim(), DECLARED_CHECK_OUTPUT_CHARS).to_string(),
                    unusable: result.timed_out,
                }
            }
            // The container is unreachable. Saying nothing is better than
            // telling the agent its check failed over a daemon problem.
            Err(error) => {
                warn!(
                    conversation_id,
                    check = %task.check,
                    %error,
                    "declared check could not be replayed"
                );
                CheckObservation {
                    passed: false,
                    output: String::new(),
                    unusable: true,
                }
            }
        };
        task.observed = Some(observed);
    }
}

pub(crate) fn render_declared_tasks(tasks: &[DeclaredTask]) -> String {
    let mut out = String::from("Tasks you have declared; finish_task checks all of them:\n");
    for (index, task) in tasks.iter().enumerate() {
        // The live verdict wins over the state the task was filed under: a
        // task that was true when declared can be broken by a later edit, and
        // the prompt has to say the current thing, not the historical one.
        let state = match task.observed.as_ref() {
            // Not "unusable": too slow to replay is not the same as broken,
            // and the original state is still the best thing known.
            Some(o) if o.unusable && task.accomplished_on_arrival => {
                "already true when declared — too slow to re-check each turn"
            }
            Some(o) if o.unusable => "to prove — too slow to re-check each turn",
            Some(o) if o.passed => "PASSING now",
            Some(_) => "FAILING now",
            None if task.accomplished_on_arrival => "already true when declared",
            None => "to prove",
        };
        out.push_str(&format!("{}. {} — {state}\n", index + 1, task.title));
        out.push_str(&format!("   check: {}\n", task.check));
        // Only a failure gets its output. A passing check that prints is just
        // noise, and the whole point is to make the one blocking line visible.
        if let Some(o) = task.observed.as_ref()
            && !o.passed
            && !o.output.is_empty()
        {
            for line in o.output.lines() {
                out.push_str(&format!("   > {line}\n"));
            }
        }
    }
    out
}

pub(crate) const DECLARED_TASKS_HEADER: &str = "Tasks you have declared;";

/// What closes `task`, in the words the agent would use to run it itself.
///
/// `None` for a task with no check: there is nothing to promise.
pub(crate) fn describe_check(task: &store::ConversationTask) -> Option<String> {
    let tool = task
        .check_tool
        .as_deref()
        .map(str::trim)
        .unwrap_or_default();
    let mut check = if !tool.is_empty() {
        match task.check_args.as_deref().map(str::trim) {
            Some(args) if !args.is_empty() && args != "{}" => format!("{tool} {args}"),
            _ => tool.to_string(),
        }
    } else if !task.check_command.trim().is_empty() {
        task.check_command.clone()
    } else {
        return None;
    };
    // Without it the agent knows which file is read but not what it must say.
    if let Some(expected) = task.expected_output.as_deref().map(str::trim)
        && !expected.is_empty()
    {
        check.push_str(&format!(", whose output must contain: {expected:?}"));
    }
    Some(check)
}

pub(crate) fn append_declared_tasks(messages: &mut Vec<llm::ChatMessage>, tasks: &[DeclaredTask]) {
    if tasks.is_empty() {
        return;
    }
    let block = render_declared_tasks(tasks);
    // One copy, always the current one.
    place_volatile_block(
        messages,
        |m| m.role == "user" && m.content.starts_with(DECLARED_TASKS_HEADER),
        Some(block),
    );
}

/// A check written as one string: `tool:argument`.
///
/// `check_tool` plus a nested `check_args` object asks for three coupled
/// decisions in one call — name the tool, nest the arguments, and know that
/// `args` means a program's argv for a binary and nothing of the sort for
/// `read_file`. Measured on 2026-10-08: ten well-formed calls against seven
/// refusals, and one attempt put a whole shell line inside `args`. Four in ten
/// wrong, after a description, two examples and an explicit refusal.
///
/// One string, split on the first colon, removes all three at once. The prefix
/// names the tool; what follows is a path for the readers and the arguments for
/// a binary, split on spaces.
pub(crate) fn parse_flat_check(raw: &str) -> Option<(String, serde_json::Value)> {
    let (tool, rest) = raw.trim().split_once(':')?;
    let tool = tool.trim();
    let rest = rest.trim();
    // Digits belong in a tool name, and leaving them out cost more than any
    // other single character in this file. `python3` is on the documented list
    // and `python3:-m pytest` is one of the three examples the tool's own
    // schema gives -- and it was refused here, because '3' is neither an ASCII
    // lowercase letter nor an underscore. The caller then reported it as "a
    // shell command", which it is not, so the model had nothing to correct.
    //
    // Measured over the runs of 2026-10-14 and 2026-10-15: 15 of lawrence's
    // rejected `add` calls were `python3:` in some form, the single largest
    // group.
    if tool.is_empty()
        || !tool
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    {
        return None;
    }
    // `called:web_search` — the agent used that tool, at least once. The only
    // check that observes the work rather than its result, which is what a
    // reporting agent needs: eclaireur's finding is prose, and no command run
    // afterwards can tell whether it searched or answered from memory.
    //
    // `called:web_fetch 2` asks for at least twice.
    if tool == "called" {
        let mut parts = rest.split_whitespace();
        let name = parts.next()?;
        let count: usize = parts.next().map_or(1, |n| n.parse().unwrap_or(1));
        store::AgentTool::parse(name)?;
        return Some((
            "called".to_string(),
            serde_json::json!({ "tool": name, "count": count }),
        ));
    }
    let parsed = store::AgentTool::parse(tool)?;
    let args = if parsed.binary().is_some() {
        serde_json::json!({ "args": rest.split_whitespace().collect::<Vec<_>>() })
    } else {
        serde_json::json!({ "path": rest })
    };
    Some((tool.to_string(), args))
}

/// A check tool's arguments, nested under `check_args` or written flat beside
/// `check_tool`.
///
/// lawrence wrote `{"check_tool":"read_file","path":"/workspace/chain.txt"}` on
/// 2026-10-08, the first hour the tool form was live. Perfectly clear, and
/// silently unusable: the check would read an empty path and the task would
/// never close. A schema asking for an object inside an object gets written
/// flat about half the time, and refusing it costs a turn to punish an
/// intention nobody could misread.
///
/// The task's own fields are excluded by name. `title` is not an argument to
/// `read_file`, and a tool handed one would be as wrong as a tool handed none.
pub(crate) fn check_args_of(args: &serde_json::Value) -> Option<String> {
    if let Some(nested) = args.get("check_args") {
        return Some(nested.to_string());
    }
    args.get("check_tool")?;
    const TASK_FIELDS: [&str; 8] = [
        "action",
        "id",
        "title",
        "check_tool",
        "check_args",
        "expected_output",
        "assign_to",
        "after",
    ];
    let flat: serde_json::Map<String, serde_json::Value> = args
        .as_object()?
        .iter()
        .filter(|(key, _)| !TASK_FIELDS.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    (!flat.is_empty()).then(|| serde_json::Value::Object(flat).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    #[test]
    fn the_refusal_teaches_a_check_the_parser_accepts() {
        // lawrence hit three refusals in a row on 60 and gave up: shell form,
        // then web_fetch, then a reading check with no `expected_output`. Each
        // message taught one rule the previous had not mentioned. The first one
        // now states the whole contract, so the correction it asks for has to
        // be one the parser really takes — otherwise it is a prettier dead end.
        let (tool, args) =
            parse_flat_check("read_file:/scratch/out.txt").expect("the example must parse");
        assert_eq!(tool, "read_file");
        // Not a web tool, so it is evidence of work rather than of a page.
        const NOT_EVIDENCE: [&str; 2] = ["web_fetch", "web_search"];
        assert!(!NOT_EVIDENCE.contains(&tool.as_str()));
        // And it names a path, which is what the reading check needs.
        assert!(args.to_string().contains("/scratch/out.txt"), "{args}");
    }

    /// The schema's own example must parse. It did not, for one character.
    ///
    /// `python3:-m pytest` is one of the three forms the `conversation_task`
    /// description offers, and `python3` is on its list of check tools -- and
    /// the parser's character class allowed lowercase letters and underscores
    /// only, so the digit refused it. The caller then said "`check` is a shell
    /// command", which told the model to rewrite a line that was already
    /// right. 15 of lawrence's rejected adds over 2026-10-14 and 10-15 were
    /// this, the largest single group.
    #[test]
    fn a_check_tool_may_carry_a_digit() {
        let (tool, args) = parse_flat_check("python3:-m pytest").expect("the schema's example");
        assert_eq!(tool, "python3");
        assert_eq!(args["args"][0], "-m");
        assert_eq!(args["args"][1], "pytest");

        // Every example the description gives, pinned together: one of them
        // drifting from the parser is what this test exists to catch.
        for example in [
            "read_file:/workspace/chain.txt",
            "cargo:test",
            "python3:-m pytest",
        ] {
            assert!(
                parse_flat_check(example).is_some(),
                "the schema offers {example} and the parser refuses it"
            );
        }

        // A shell line is still refused -- that guard is the reason this
        // function is strict, and widening the character class must not widen
        // it too.
        assert!(parse_flat_check("ls -d /workspace/x").is_none());
        assert!(parse_flat_check("cat /w/x | head -1").is_none());
        assert!(parse_flat_check("echo hi > x && cat x").is_none());
    }

    /// A pipe is not the problem; a pipeline that cannot fail is.
    ///
    /// Refused outright until 2026-10-01, on the grounds that a pipeline's
    /// status is its last command's. True, and usually the point:
    /// `grep '<page' dump.xml | wc -l | grep '^3$'` fails when the count is
    /// not three, so the pipe makes that check stronger. Refusing it sent an
    /// agent back with nothing it could change — that exact command, twice in
    /// a row, on 16_wiki_minidump_generate.
    #[test]
    fn a_pipeline_is_refused_only_when_it_cannot_fail() {
        // Ends on grep: the count decides, and the check is a good one.
        let decides = "test -f /w/dump.xml && grep '<page' /w/dump.xml | wc -l | grep '^3$'";
        assert!(validate_check_command(decides, 1, 0, CheckUse::OnTrust).is_ok());

        // Ends on something that is zero whatever it was given.
        for blind in [
            "gradle build --quiet 2>&1 | tail -3",
            "cargo test | cat",
            "pytest -q | true",
            "grep -c foo /w/f | wc -l",
        ] {
            let refusal = validate_check_command(blind, 1, 0, CheckUse::OnTrust)
                .expect_err(blind)
                .message();
            assert!(refusal.contains("exits 0 whatever"), "{refusal}");
            assert!(
                refusal.contains("grep -q"),
                "it shows what decides: {refusal}"
            );
        }

        // `||` is not a pipe and never was, nor is one inside quotes.
        assert!(
            validate_check_command("test -f /w/a || test -f /w/b", 1, 0, CheckUse::OnTrust).is_ok()
        );
        assert!(validate_check_command("grep -q 'a|b' /w/f", 1, 0, CheckUse::OnTrust).is_ok());

        // The placeholder rule moved for the same reason, and had been
        // catching ordinary shell: a redirection and a numeric comparison both
        // look like `<...>` to it.
        let redirect = "test $(wc -l < /workspace/out.txt) -ge 10 && echo ok > /dev/null";
        assert!(validate_check_command(redirect, 1, 0, CheckUse::OnTrust).is_err());
        assert!(validate_check_command(redirect, 1, 0, CheckUse::Baselined).is_ok());

        // Everything else still applies to both.
        assert!(validate_check_command("rustfmt /w/a.rs", 1, 0, CheckUse::Baselined).is_err());
        assert!(validate_check_command("", 1, 0, CheckUse::Baselined).is_err());
    }

    /// finish_task proves every declared task, not only the last.
    ///
    /// One slot was the hole: each declaration replaced the last, so an agent
    /// that could not do what it declared could declare something easier and
    /// finish on that. 45_direct_file_task did exactly that on 2026-10-02 —
    /// "add a --version subcommand" became "read the project and check it
    /// builds", a thing it had already done.
    #[test]
    fn the_declared_list_keeps_every_task() {
        let task = |title: &str, done: bool| DeclaredTask {
            title: title.to_string(),
            check: format!("check-{title}"),
            expected: None,
            accomplished_on_arrival: done,
            observed: None,
        };
        let declared = vec![task("add --version", false), task("it builds", true)];

        let block = render_declared_tasks(&declared);
        assert!(block.contains("add --version"), "{block}");
        assert!(block.contains("it builds"), "{block}");
        // The status is what makes the list actionable rather than decorative.
        assert!(block.contains("to prove"), "{block}");
        assert!(block.contains("already true when declared"), "{block}");
    }

    /// The status block is replaced, never stacked.
    ///
    /// Pushing a copy each turn would leave every older version in the
    /// context — the compaction problem this codebase has spent a month on,
    /// recreated by a status line.
    #[test]
    fn the_task_block_does_not_accumulate() {
        let mut messages = vec![llm::ChatMessage::new("user", "do the thing")];
        let one = vec![DeclaredTask {
            title: "first".into(),
            check: "c1".into(),
            expected: None,
            accomplished_on_arrival: false,
            observed: None,
        }];
        append_declared_tasks(&mut messages, &one);
        let after_one = messages.len();

        let mut two = one.clone();
        two.push(DeclaredTask {
            title: "second".into(),
            check: "c2".into(),
            expected: None,
            accomplished_on_arrival: false,
            observed: None,
        });
        append_declared_tasks(&mut messages, &two);
        assert_eq!(messages.len(), after_one, "a second block was stacked");
        assert!(messages.last().expect("a block").content.contains("second"));
        assert_eq!(
            messages
                .iter()
                .filter(|m| m.content.starts_with(DECLARED_TASKS_HEADER))
                .count(),
            1
        );

        // Nothing declared, nothing said.
        let mut empty = vec![llm::ChatMessage::new("user", "x")];
        append_declared_tasks(&mut empty, &[]);
        assert_eq!(empty.len(), 1);
    }

    /// With an expectation, the output is the verdict and the exit code is not
    /// consulted.
    ///
    /// Asked for a command that exits 0 only when the work is done, agents
    /// write the assertion in prose instead — "file exists at
    /// /workspace/multiline.txt and contains …", 28 of them in the run of
    /// 2026-10-01. They know what must be true and cannot turn it into an exit
    /// code. This is the field shaped like how they already think.
    #[test]
    fn an_expected_output_decides_instead_of_the_exit_code() {
        // Substring, on what the command printed.
        assert_eq!(
            output_matches("hello from moulinette\n", Some("moulinette")),
            Some(true)
        );
        assert_eq!(output_matches("hello\n", Some("goodbye")), Some(false));

        // No expectation, or an empty one, leaves the exit code deciding.
        assert_eq!(output_matches("anything", None), None);
        assert_eq!(output_matches("anything", Some("   ")), None);

        // Whitespace around what the agent wrote is not part of the claim.
        assert_eq!(
            output_matches("BUILD SUCCESSFUL in 3s", Some("  BUILD SUCCESSFUL ")),
            Some(true)
        );
    }

    #[test]
    fn test_mutating_check_tool() {
        // Verbatim from run 10h35 exercise 28 — a check that rewrites files.
        assert_eq!(
            mutating_check_tool(
                "rustfmt --edition 2024 /workspace/noteapi/Cargo.toml && cargo check --manifest-path /workspace/noteapi/Cargo.toml"
            ),
            Some("rustfmt")
        );
        assert_eq!(mutating_check_tool("cargo fmt --check"), Some("cargo fmt"));
        assert_eq!(mutating_check_tool("black /workspace/x.py"), Some("black"));
        // Caught after a chaining operator, not just at the start.
        assert_eq!(
            mutating_check_tool("test -s /workspace/a && prettier /workspace/a"),
            Some("prettier")
        );

        // Read-only checks must survive.
        assert_eq!(
            mutating_check_tool("cargo test --manifest-path /workspace/x/Cargo.toml"),
            None
        );
        assert_eq!(mutating_check_tool("cargo build"), None);
        assert_eq!(mutating_check_tool("pytest /workspace/tests"), None);
        // The word appearing as a path or argument is not an invocation.
        assert_eq!(
            mutating_check_tool("test -s /workspace/black/out.txt"),
            None
        );
        assert_eq!(
            mutating_check_tool("grep -q 'rustfmt' /workspace/a.md"),
            None
        );
        assert_eq!(mutating_check_tool(""), None);
    }

    #[test]
    fn test_validate_check_command_drops_mutating_checks() {
        assert!(
            validate_check_command(
                "rustfmt --edition 2024 /workspace/a/Cargo.toml",
                1,
                1,
                CheckUse::OnTrust
            )
            .is_err()
        );
        // And still keeps a good one.
        assert!(
            validate_check_command(
                "cargo test --manifest-path /workspace/a/Cargo.toml",
                1,
                1,
                CheckUse::OnTrust
            )
            .is_ok()
        );
    }

    /// A refusal names the rule it fired and the command that would pass.
    ///
    /// Without that it turns one failure into a loop. On pando, 2026-09-26,
    /// kotliner offered `gradle build --quiet 2>&1 | tail -3`, was told it
    /// needed "one valid read-only check_command", and spent 23 repeated tool
    /// calls varying everything except the pipe — because the message had
    /// named a rule that had not fired. `gradle build` is not mutating and was
    /// never the problem.
    #[test]
    fn a_refused_check_says_which_rule_and_what_would_pass() {
        let blind = validate_check_command(
            "gradle build --quiet 2>&1 | tail -3",
            1,
            1,
            CheckUse::OnTrust,
        )
        .expect_err("a pipeline ending in tail cannot fail");
        let message = blind.message();
        assert!(message.contains("exits 0 whatever"), "{message}");
        assert!(
            message.contains("grep -q"),
            "it must show what would pass: {message}"
        );
        assert!(
            !message.contains("read-only"),
            "the rule it used to name does not exist: {message}"
        );

        // The mutating rule names its own fix, and says builds are welcome.
        let formatter = validate_check_command(
            "cargo fmt --manifest-path /w/Cargo.toml",
            1,
            1,
            CheckUse::OnTrust,
        )
        .expect_err("a formatter rewrites what it inspects")
        .message();
        assert!(formatter.contains("cargo fmt --check"), "{formatter}");
        assert!(formatter.contains("gradle build"), "{formatter}");
    }

    #[test]
    fn test_contains_real_pipe() {
        // Real pipes mask exit codes and must still be rejected.
        assert!(contains_real_pipe("grep x file | wc -l"));
        assert!(contains_real_pipe("a || b | c"));
        // Logical OR is not a pipe.
        assert!(!contains_real_pipe("test -f a || test -f b"));
        assert!(!contains_real_pipe("a || b || c"));
        // A pipe inside quotes is a literal — a common idiom in check
        // commands that used to be rejected outright.
        assert!(!contains_real_pipe("grep -E 'PASS|FAIL' out.txt"));
        assert!(!contains_real_pipe("grep -E \"a|b\" out.txt"));
        // Quoted OR followed by a real pipe still counts.
        assert!(contains_real_pipe("grep -E 'a|b' f | wc -l"));
        assert!(!contains_real_pipe(
            "cargo test --manifest-path /workspace/x"
        ));
        assert!(!contains_real_pipe(""));
    }

    #[test]
    fn a_failing_check_puts_its_output_in_the_prompt() {
        // The line that cost 2308s on 2026-10-04 while being shown to nobody.
        let block = render_declared_tasks(&[task_step_label_tests(
            "Write the extractor tests",
            Some(CheckObservation {
                passed: false,
                output: "no tests ran in 0.00s".to_string(),
                unusable: false,
            }),
        )]);
        assert!(block.contains("FAILING now"), "{block}");
        assert!(block.contains("> no tests ran in 0.00s"), "{block}");
        assert!(block.contains("check: pytest -q"), "{block}");
    }

    #[test]
    fn a_passing_check_does_not_carry_its_output() {
        let block = render_declared_tasks(&[task_step_label_tests(
            "Write the extractor tests",
            Some(CheckObservation {
                passed: true,
                output: "3 passed in 0.4s".to_string(),
                unusable: false,
            }),
        )]);
        assert!(block.contains("PASSING now"), "{block}");
        assert!(
            !block.contains("3 passed"),
            "a passing check is noise: {block}"
        );
    }

    #[test]
    fn the_live_verdict_overrides_what_the_task_was_filed_under() {
        // Declared green, broken since by a later edit. The prompt must say
        // the current thing, not the historical one.
        let mut t = task_step_label_tests(
            "Keep the default output working",
            Some(CheckObservation {
                passed: false,
                output: "assertion failed".to_string(),
                unusable: false,
            }),
        );
        t.accomplished_on_arrival = true;
        let block = render_declared_tasks(&[t]);
        assert!(block.contains("FAILING now"), "{block}");
        assert!(!block.contains("already true"), "{block}");
    }

    #[test]
    fn a_check_too_slow_to_replay_is_not_reported_as_broken() {
        // A timeout in the refresh is an absence of verdict, not a verdict.
        // finish_task runs the same check with four times the budget and it
        // may well pass, so the prompt falls back to what the task was filed
        // under instead of claiming the check is unusable.
        let slow = || CheckObservation {
            passed: false,
            output: String::new(),
            unusable: true,
        };

        let mut t = task_step_label_tests("Run the test suite", Some(slow()));
        let block = render_declared_tasks(&[t.clone()]);
        assert!(block.contains("to prove"), "{block}");
        assert!(!block.contains("UNUSABLE"), "{block}");
        assert!(
            !block.contains("FAILING"),
            "a slow check is not a failing one: {block}"
        );

        t.accomplished_on_arrival = true;
        let block = render_declared_tasks(&[t]);
        assert!(block.contains("already true when declared"), "{block}");
        assert!(!block.contains("FAILING"), "{block}");
    }

    #[test]
    fn a_multiline_expectation_matches_a_numbered_read() {
        // The exact pair that kept 67's task 2516 open with the file correct.
        let read = "1\t42\n2\t7\n3\t19\n4\t3\n5\t25\n";
        let expected = Some("42\n7\n19\n3\n25");
        assert_eq!(output_matches(read, expected), Some(false));
        assert_eq!(
            output_matches(&strip_line_numbers(read), expected),
            Some(true)
        );

        // Blank lines and tabs inside a line survive.
        assert_eq!(strip_line_numbers("1\ta\tb\n2\t\n3\tc\n"), "a\tb\n\nc\n");
        // Anything not numbered on every line is not a reader's body.
        let ls = "hello.py\nhello-rs\n";
        assert_eq!(strip_line_numbers(ls), ls);
        assert_eq!(strip_line_numbers(""), "");
    }

    #[test]
    fn check_arguments_are_taken_nested_or_flat() {
        // What lawrence actually wrote on 2026-10-08, the first hour the tool
        // form was live: the path beside check_tool instead of inside
        // check_args. Clear to any reader, and silently unusable — the check
        // would read an empty path and the task would never close.
        let flat = serde_json::json!({
            "action": "add",
            "title": "append a line",
            "check_tool": "read_file",
            "path": "/workspace/chain.txt",
            "assign_to": "command",
            "after": [824]
        });
        let args = check_args_of(&flat).expect("flat arguments are taken");
        assert!(args.contains("/workspace/chain.txt"), "{args}");
        // The task's own fields do not leak into the tool's arguments.
        assert!(!args.contains("append a line"), "{args}");
        assert!(!args.contains("824"), "{args}");

        // Nested still wins, and is left exactly as given.
        let nested = serde_json::json!({
            "check_tool": "cargo",
            "check_args": {"args": ["test"]}
        });
        assert!(check_args_of(&nested).unwrap().contains("test"));

        // No tool, no arguments: a task with no check is still a task.
        assert_eq!(check_args_of(&serde_json::json!({"title": "x"})), None);
    }

    #[test]
    fn a_check_is_one_string_tool_then_argument() {
        // Ten well-formed calls against seven refusals on 2026-10-08, after a
        // description, two examples and an explicit refusal — the nested shape
        // asks for three coupled decisions at once and a 9B model gets four in
        // ten wrong. One string removes all three.
        let (tool, args) = parse_flat_check("read_file:/workspace/chain.txt").unwrap();
        assert_eq!(tool, "read_file");
        assert_eq!(args["path"], "/workspace/chain.txt");

        // A binary takes argv, split on spaces, one element per argument.
        let (tool, args) = parse_flat_check("cargo:test --manifest-path /w/Cargo.toml").unwrap();
        assert_eq!(tool, "cargo");
        assert_eq!(args["args"][0], "test");
        assert_eq!(args["args"][2], "/w/Cargo.toml");

        // A shell line is not a check and must not be read as one: the tool
        // name would be `cat /workspace/chain.txt | head -1`, which is nobody.
        assert!(parse_flat_check("cat /workspace/chain.txt | head -1").is_none());
        assert!(parse_flat_check("echo hi > x && cat x").is_none());
        // A tool that does not exist is refused rather than guessed at.
        assert!(parse_flat_check("grep:-q one /w/x").is_none());
        assert!(parse_flat_check("no colon here").is_none());
    }

    #[test]
    fn a_check_can_ask_what_the_agent_called() {
        // The one check for work that leaves no file. eclaireur's finding is
        // prose, and nothing run afterwards tells whether it searched or
        // answered from memory — only the record of what it called does.
        let (tool, args) = parse_flat_check("called:web_search").unwrap();
        assert_eq!(tool, "called");
        assert_eq!(args["tool"], "web_search");
        assert_eq!(args["count"], 1);

        let (_, args) = parse_flat_check("called:web_fetch 2").unwrap();
        assert_eq!(args["count"], 2);

        // A tool nobody has is refused rather than silently never satisfied.
        assert!(parse_flat_check("called:telepathy").is_none());
        assert!(parse_flat_check("called:").is_none());
    }
}
