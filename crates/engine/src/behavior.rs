//! Task framing and recovery facts, kept separately from the model's lossy history.
use std::collections::BTreeSet;

use llm::{ChatMessage, ToolCall};

/// The line of a failed action's output that says what went wrong.
///
/// The first line was the wrong rule: for a build tool it is progress --
/// `cargo test -> exit 101: Compiling textutils v0.1.0` -- and the error is
/// further down. So the first line that names a failure, and failing that the
/// last, which is where tools print their summary. Read from the whole output
/// at record time: the 600-character head-and-tail excerpt this replaces could
/// cut out the very middle where a compiler puts its error.
fn failure_reason(output: &str) -> String {
    let lines: Vec<&str> = output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    // Two passes, because "error" alone is everywhere: pytest opens a failed
    // collection with `collected 0 items / 1 error`, which names nothing, and
    // the reason is the `E   ModuleNotFoundError: ...` line below it. So the
    // precise markers first -- a compiler's `error[`/`error:`, an exception's
    // `Error:`, a test's `FAILED`, a panic, pytest's `E ` -- then the vague ones.
    let precise = |line: &str| {
        let lower = line.to_lowercase();
        lower.contains("error[")
            || lower.contains("error:")
            || line.contains("FAILED")
            || lower.contains("panicked")
            || lower.contains("no such file")
            || line.starts_with("E ")
    };
    let vague = |line: &str| {
        let lower = line.to_lowercase();
        ["error", "fail", "not found", "denied"]
            .iter()
            .any(|marker| lower.contains(marker))
    };
    let line = lines
        .iter()
        .find(|line| precise(line))
        .or_else(|| lines.iter().find(|line| vague(line)))
        .or(lines.last())
        .copied()
        .unwrap_or("");
    first_line(line, ERROR_CHARS)
}

fn excerpt(s: &str, limit: usize) -> String {
    if s.chars().count() <= limit {
        s.to_owned()
    } else {
        let head: String = s.chars().take(limit / 2).collect();
        let tail: String = s
            .chars()
            .rev()
            .take(limit / 2)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        format!("{head}\n[excerpt; middle omitted]\n{tail}")
    }
}

/// Conservative routing syntax: only explicit continuations inherit old objectives.
/// Unknown wording starts a fresh task instead of reviving unrelated instructions.
fn is_follow_up(task: &str) -> bool {
    let lower = task.trim().trim_start_matches("do:").trim().to_lowercase();
    [
        "try again",
        "retry",
        "continue",
        "carry on",
        "resume",
        "do that",
        "do it",
        "do all",
        "implement all",
        "go ahead",
        "same task",
        "fix that",
        "fix it",
        "implement that",
        "implement it",
        "yes",
        "réessaie",
        "reessaie",
        "reprends",
        "fais-le",
    ]
    .iter()
    .any(|prefix| {
        lower.strip_prefix(prefix).is_some_and(|rest| {
            rest.is_empty() || rest.starts_with(|c: char| !c.is_alphanumeric() && c != '_')
        })
    })
}

fn routing_only(task: &str) -> bool {
    let words: Vec<&str> = task.split_whitespace().collect();
    !words.is_empty() && words.iter().all(|word| word.starts_with('@'))
}

/// The window of recent messages `task_context` appends, by its exact opening.
///
/// Named because two readers need it: the one that writes it, and
/// `objective_only`, which cuts it back off. Two spellings of the same marker
/// would stop matching in silence.
pub(crate) const RECENT_CONVERSATION_HEADER: &str = "\nRecent conversation (last 10 messages):\n";

/// How the real objective is announced behind a routing envelope.
pub(crate) const ORIGINAL_REQUEST_HEADER: &str = "\nOriginal user request to execute:\n";

/// How the path hints open.
pub(crate) const LOCATIONS_HEADER: &str =
    "\nPreviously reported workspace locations (hints only; verify before use):\n";

pub(crate) fn task_context(task: &str, history: &[ChatMessage]) -> String {
    let routing_envelope = routing_only(task);
    let mut context = if routing_envelope {
        format!(
            "Routing envelope (mentions only; NOT the objective):\n{task}\n\nUse the original user request in the recent conversation below as the objective.\n"
        )
    } else {
        format!("{CURRENT_TASK_HEADER}\n{task}\n")
    };
    // Coding agents otherwise receive only the synthesized task string. Keep a
    // bounded recent window so a delegation can see the request that led to it,
    // the routing decision, and the latest results without dragging an entire
    // long-lived conversation (or tool output) into every prompt.
    if !history.is_empty() {
        context.push_str(RECENT_CONVERSATION_HEADER);
        for message in history.iter().skip(history.len().saturating_sub(10)) {
            if matches!(message.role.as_str(), "user" | "assistant") {
                context.push_str(&format!(
                    "{}: {}\n",
                    message.role,
                    excerpt(&message.content, 2000)
                ));
            }
        }
        if routing_envelope
            && let Some(original) = history
                .iter()
                .rev()
                .find(|message| message.role == "user" && !routing_only(&message.content))
        {
            context.push_str(&format!(
                "{ORIGINAL_REQUEST_HEADER}{}\n",
                excerpt(&original.content, 4000)
            ));
        }
    }
    if !is_follow_up(task) {
        // Locations are useful across tasks; old imperatives are not. Treat
        // prose from prior replies as a hint, never as verified current state.
        let mut paths = BTreeSet::new();
        for message in history
            .iter()
            .rev()
            .filter(|m| m.role == "assistant")
            .take(3)
        {
            for word in message.content.split(|c: char| {
                c.is_whitespace() || matches!(c, '`' | '"' | '\'' | '(' | ')' | ',')
            }) {
                if word.starts_with("/workspace/") {
                    paths.insert(word.trim_end_matches(['.', ':', ';']).to_owned());
                    if paths.len() == 8 {
                        break;
                    }
                }
            }
            if paths.len() == 8 {
                break;
            }
        }
        if !paths.is_empty() {
            context.push_str(LOCATIONS_HEADER);
            for path in paths {
                context.push_str(&format!("- {}\n", excerpt(&path, 300)));
            }
            context.push_str("These locations do not carry forward earlier tasks. Check for an existing checkout before cloning.\n");
        }
    }
    context
}

struct Observation {
    tool: String,
    arguments: serde_json::Value,
    exit_code: i32,
    /// Empty on success: the output of a success is the work, on disk.
    reason: String,
    /// When this happened, relative to every other observation in the attempt.
    ///
    /// Actions and checks are collected in two vectors because they are
    /// budgeted separately, and `work_section` used to render one after the
    /// other -- so a check that ran *before* an action was printed *after* it.
    /// The log then contradicted itself: the 2026-10-10 turn on conversation
    /// 15494 showed `git clone ... -> ok` followed by
    /// `verification_command ... -> FAILED No such file or directory`, which
    /// is the declaration's own check from before the clone. The model read
    /// that, answered "I notice a discrepancy in the recorded attempt evidence
    /// vs the logs provided", and spent its retry investigating an
    /// inconsistency that did not exist instead of calling finish_task on work
    /// that was already done.
    ///
    /// A counter rather than a timestamp: the only question asked of it is
    /// which came first, and a clock invites a formatting decision and a
    /// tie no monotonic counter can produce.
    seq: u64,
}

impl Observation {
    /// The call, with the arguments that tell two calls apart and nothing
    /// else. A file body in an argument is not what the action was.
    /// The tool and what it acted on -- never what it said.
    ///
    /// Every argument went in as `key=value` until 0.35.32, so a `question`
    /// carried its whole text, a `conversation_task` its title and expected
    /// output, and the report recited the conversation into the next prompt.
    /// What identifies an action is its target: a path, a command, an id.
    /// The words are in the task list and the history already, and a report
    /// that repeats them is the same bytes twice.
    fn action_line(&self) -> String {
        let field = |key: &str| {
            self.arguments.get(key).and_then(|value| match value {
                serde_json::Value::String(text) => Some(text.clone()),
                serde_json::Value::Number(n) => Some(n.to_string()),
                serde_json::Value::Array(items) => Some(
                    items
                        .iter()
                        .filter_map(|item| item.as_str())
                        .collect::<Vec<_>>()
                        .join(" "),
                ),
                _ => None,
            })
        };
        let target = match self.tool.as_str() {
            "question" | "conversation_task" => {
                let action = field("action").unwrap_or_default();
                match field("id") {
                    Some(id) => format!("{action} #{id}"),
                    None => action,
                }
            }
            _ => ["path", "command", "cwd", "args", "query", "url", "id"]
                .into_iter()
                .find_map(field)
                .unwrap_or_default(),
        };
        let target = first_line(&target, TARGET_CHARS);
        format!("{} {target}", self.tool).trim_end().to_owned()
    }

    /// What happened, and only what was observed -- never what the agent said
    /// about it. A success is `ok`: its output is the work, and the work is on
    /// disk. A failure keeps the first line of its message, because that line
    /// is the reason not to try the same thing again.
    fn result_line(&self) -> String {
        if self.exit_code == 0 {
            "ok".to_owned()
        } else {
            format!("exit {}: {}", self.exit_code, self.reason)
        }
    }
}

/// How much of a target a report line keeps. A path or a command fits; a
/// script passed inline does not, and its first line says what it was.
const TARGET_CHARS: usize = 120;

/// How much of an error a report line keeps. The first line of a compiler or
/// test failure names the problem; the rest is the trace, which is in the
/// trace.
const ERROR_CHARS: usize = 160;

/// The first non-empty line, cut on a character boundary.
fn first_line(text: &str, limit: usize) -> String {
    let line = text
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    match line.char_indices().nth(limit) {
        Some((cut, _)) => format!("{}…", &line[..cut]),
        None => line.to_owned(),
    }
}

/// Why an attempt stopped. Six exits used to produce one report that said
/// none of this, so a turn that replied in prose three times and a turn that
/// burned forty tool calls both came out as "could not complete the task" --
/// the first with "0 tool calls, 0 checks", which describes nothing.
pub(crate) enum StopReason {
    /// The model step budget ran out.
    StepBudget { used: usize },
    /// The tool call budget ran out, or both did; `limit` names which.
    CallBudget { limit: &'static str, calls: usize },
    /// The same call or pair of calls repeated.
    Loop { pattern: String },
    /// The model answered in prose and never called a tool. `last` is its
    /// final reply: here the prose *is* the reason, so it is shown -- once,
    /// on one line, cut -- where every other report shows no text at all.
    NoToolCall { replies: usize, last: String },
    /// The per-task allowance was spent and the agent never declared a task.
    NoDeclaration { refusals: usize },
    /// Someone asked the turn to stop.
    Cancelled,
}

impl StopReason {
    fn sentence(&self) -> String {
        match self {
            Self::StepBudget { used } => format!("ran out of model steps after {used}"),
            Self::CallBudget { limit, calls } => {
                format!("ran out of budget ({limit}) after {calls} tool calls")
            }
            Self::Loop { pattern } => format!("repeated itself: {pattern}"),
            Self::NoToolCall { replies, .. } => format!(
                "replied {replies} times in prose without calling a tool, \
                 including after being told to act"
            ),
            Self::NoDeclaration { refusals } => format!(
                "spent its allowance for the task and did not declare the next one \
                 after {refusals} refusals"
            ),
            Self::Cancelled => "was cancelled".to_owned(),
        }
    }

    /// The agent's own words, for the one stop they explain.
    fn detail(&self) -> Option<String> {
        match self {
            Self::NoToolCall { last, .. } => {
                let flat = last.split_whitespace().collect::<Vec<_>>().join(" ");
                Some(format!(
                    "Last reply: {}",
                    first_line(&flat, LAST_REPLY_CHARS)
                ))
            }
            _ => None,
        }
    }
}

/// How much of a prose reply a report keeps. Enough to see what the model
/// was doing instead of acting -- a refusal, a plan, a question -- and no more.
const LAST_REPLY_CHARS: usize = 300;

#[derive(Default)]
pub(crate) struct AttemptEvidence {
    successful_file_edits: BTreeSet<String>,
    actions: Vec<Observation>,
    checks: Vec<Observation>,
    /// Completion facts are kept separately from the lossy prompt history.
    /// A retry may receive a compacted textual report, but these facts remain
    /// authoritative for `finish_task`.
    successful_action: bool,
    wrote_target: bool,
    /// Hands out `Observation::seq`. Never reset within an attempt.
    recorded: u64,
}

impl AttemptEvidence {
    pub(crate) fn successful_action(&self) -> bool {
        self.successful_action
    }

    pub(crate) fn wrote_target(&self) -> bool {
        self.wrote_target
    }

    pub(crate) fn mark_successful_action(&mut self) {
        self.successful_action = true;
    }

    /// Whether this attempt has already written `path` successfully. Kept on
    /// the evidence rather than the loop because it has to survive the retry:
    /// a file rewritten after the orchestrator restarts the agent is not a new
    /// one.
    pub(crate) fn has_written(&self, path: &str) -> bool {
        self.successful_file_edits.contains(path)
    }

    pub(crate) fn mark_wrote_target(&mut self) {
        self.wrote_target = true;
    }

    pub(crate) fn record(&mut self, call: &ToolCall, output: &str, exit_code: i32) {
        let name = call.function.name.as_str();
        let mut arguments = call.function.arguments.clone();
        // Keep locations and ranges, not entire proposed source files.
        for field in ["content", "new_content"] {
            if let Some(value) = arguments.get_mut(field) {
                *value = serde_json::json!({"supplied_chars": value.as_str().unwrap_or("").chars().count()});
            }
        }
        if exit_code == 0
            && matches!(name, "write_file" | "edit_file")
            && let Some(path) = call.function.arguments.get("path").and_then(|v| v.as_str())
        {
            self.successful_file_edits.insert(path.to_owned());
        }
        let seq = self.next_seq();
        self.actions.push(Observation {
            seq,
            tool: name.to_owned(),
            arguments,
            exit_code,
            reason: if exit_code == 0 {
                String::new()
            } else {
                failure_reason(output)
            },
        });
    }

    fn next_seq(&mut self) -> u64 {
        self.recorded += 1;
        self.recorded
    }

    pub(crate) fn record_check(&mut self, command: &str, output: &str, exit_code: i32) {
        let seq = self.next_seq();
        self.checks.push(Observation {
            seq,
            tool: "verification_command".into(),
            arguments: serde_json::json!({"command": command}),
            exit_code,
            reason: if exit_code == 0 {
                String::new()
            } else {
                failure_reason(output)
            },
        });
    }

    /// The work already done, one line per action, oldest first.
    ///
    /// Without the `goal:` lines it used to group by: a goal is a declared
    /// task's title, and the report does not recite the task list.
    fn work_section(actions: &[Observation], checks: &[Observation]) -> String {
        let mut ordered: Vec<&Observation> = actions.iter().chain(checks).collect();
        // Two vectors with their own budgets, truncated separately; both arrive
        // sorted, so a sort by `seq` restores the order they happened in.
        ordered.sort_by_key(|observation| observation.seq);
        ordered
            .iter()
            .map(|o| format!("- {} -> {}\n", o.action_line(), o.result_line()))
            .collect()
    }

    /// What was tried and why it stopped. Nothing else.
    ///
    /// It was 8 to 17 thousand characters: the objective, `goal:` lines that
    /// were task titles, every argument of every call -- a question's whole
    /// text, a task's title and expected output -- up to 600 characters of
    /// output per success, which for `conversation_task` was the entire task
    /// list, then a JSON block and a paragraph of instructions to the next
    /// model. It reaches the conversation and the retry's prompt, so all of
    /// that was the conversation recited back into itself.
    ///
    /// The objective is not here: the retry prefixes it once, from the task.
    pub(crate) fn recovery(&self, stop: &StopReason) -> String {
        let recent_actions = &self.actions[self.actions.len().saturating_sub(12)..];
        let recent_checks = &self.checks[self.checks.len().saturating_sub(4)..];
        let mut report = format!("Stopped: {}.", stop.sentence());
        if let Some(detail) = stop.detail() {
            report.push_str(&format!("\n{detail}"));
        }
        let shown = recent_actions.len() + recent_checks.len();
        let total = self.actions.len() + self.checks.len();
        if shown > 0 {
            let label = if shown < total {
                format!("Tried (last {shown} of {total}):")
            } else {
                "Tried:".to_owned()
            };
            report.push_str(&format!(
                "\n{label}\n{}",
                Self::work_section(recent_actions, recent_checks)
            ));
        } else {
            report.push('\n');
        }
        if self.successful_file_edits.is_empty() {
            report.push_str("Nothing was written.");
        } else {
            let written: Vec<&str> = self
                .successful_file_edits
                .iter()
                .map(String::as_str)
                .collect();
            report.push_str(&format!("Written: {}.", written.join(", ")));
        }
        report
    }
}

/// How `task_context` announces the objective. A constant because
/// `objective_only` has to strip it, and a second spelling would stop matching
/// in silence -- which is exactly how it came to be read as an objective.
pub(crate) const CURRENT_TASK_HEADER: &str = "Current task (the objective to complete):";

/// One intervention per attempt; it neither resets nor enlarges the budget.
#[derive(Default)]
pub(crate) struct ExplorationGuard {
    inspections: usize,
    edited: bool,
    issued: bool,
    awaiting_checkpoint: bool,
}

fn inspection(call: &ToolCall) -> bool {
    match call.function.name.as_str() {
        "read_file" | "find_block" => true,
        "run_command" => {
            let command = call.function.arguments["command"].as_str().unwrap_or("");
            // This is a progress heuristic, not a shell safety validator.
            // Count only recognizable inspection sequences; do not mistake a
            // build, test, script, or redirect for read-only exploration.
            if command.contains('>') || command.contains("$(") || command.contains('`') {
                return false;
            }
            command
                .split([';', '|', '&', '\n'])
                .filter(|s| !s.trim().is_empty())
                .all(|part| {
                    let words: Vec<_> = part.split_whitespace().collect();
                    matches!(
                        words.first().copied(),
                        Some(
                            "cd" | "ls"
                                | "find"
                                | "rg"
                                | "grep"
                                | "pwd"
                                | "cat"
                                | "head"
                                | "tail"
                                | "wc"
                                | "stat"
                        )
                    ) || (words.first() == Some(&"git")
                        && matches!(
                            words.get(1).copied(),
                            Some("status" | "diff" | "log" | "show" | "ls-files")
                        ))
                })
                && !command.trim().is_empty()
        }
        _ => false,
    }
}

impl ExplorationGuard {
    pub(crate) fn record(&mut self, call: &ToolCall, exit_code: i32) {
        if exit_code == 0 && matches!(call.function.name.as_str(), "write_file" | "edit_file") {
            self.edited = true;
        }
        if inspection(call) {
            self.inspections += 1;
        }
    }

    pub(crate) fn checkpoint(&mut self) -> Option<&'static str> {
        if self.edited || self.issued || self.inspections < 8 {
            return None;
        }
        self.issued = true;
        self.awaiting_checkpoint = true;
        Some(
            "Exploration checkpoint: eight or more inspection calls have run without a successful file edit. Re-read the current objective. Briefly identify (1) the function or component responsible for the requested behavior, (2) the change you intend to make, and (3) the exact evidence still missing. Then continue with a targeted tool call. Do not revive older tasks or claim completion from this checkpoint. For a read-only task, identify the answer supported by the evidence instead. The existing budget still applies.",
        )
    }

    /// A prose checkpoint is intermediate reasoning, not the task's final answer.
    pub(crate) fn consume_checkpoint(&mut self) -> bool {
        std::mem::take(&mut self.awaiting_checkpoint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str, arguments: serde_json::Value) -> ToolCall {
        serde_json::from_value(
            serde_json::json!({"function": {"name": name, "arguments": arguments}}),
        )
        .unwrap()
    }

    #[test]
    fn new_feature_drops_old_history_bug_but_keeps_checkout_location() {
        let mut history = vec![ChatMessage::new(
            "user",
            "Clone the repository and fix chat history loading",
        )];
        history.extend((0..10).map(|_| ChatMessage::new("assistant", "Progress")));
        history.push(ChatMessage::new(
            "assistant",
            "Cloned successfully into `/workspace/alex`.",
        ));
        let task = "Add a new feature: execute prompts starting with ! in the container";
        let context = task_context(task, &history);
        assert!(context.starts_with(&format!(
            "Current task (the objective to complete):\n{task}"
        )));
        assert!(!context.contains("fix chat history"));
        assert!(context.contains("/workspace/alex"));
        assert!(context.contains("verify before use"));
    }

    #[test]
    fn follow_up_keeps_objective_and_outcomes_but_not_previous_unrelated_task() {
        let mut history = vec![
            ChatMessage::new("user", "Fix old history bug"),
            ChatMessage::new("assistant", "Fixed it"),
        ];
        history.extend((0..5).map(|_| ChatMessage::new("assistant", "Earlier")));
        history.extend([
            ChatMessage::new("user", "Implement shell prompts"),
            ChatMessage::new("assistant", "Edited the daemon; one streaming test fails"),
            ChatMessage::new("user", "try again"),
            ChatMessage::new("assistant", "Streaming now passes; database check remains"),
        ]);
        let context = task_context("continue", &history);
        assert!(context.contains("Implement shell prompts"));
        assert!(context.contains("Streaming now passes"));
        assert!(!context.contains("old history bug"));
        assert!(!is_follow_up("retry_count should be configurable"));
        assert!(!is_follow_up("Add a new retry endpoint"));
        assert!(is_follow_up("try again, network is back"));
    }

    #[test]
    fn routing_mentions_do_not_replace_the_original_objective() {
        let history = vec![
            ChatMessage::new("user", "Create /workspace/myrepo/README.md and commit it"),
            ChatMessage::new("assistant", "@pythoner"),
        ];
        let context = task_context("@pythoner", &history);
        assert!(context.contains("Routing envelope"));
        assert!(context.contains("Original user request to execute"));
        assert!(context.contains("Create /workspace/myrepo/README.md"));
        assert!(!context.starts_with("Current task (the objective to complete)"));
    }

    #[test]
    fn a_failed_edit_is_not_written() {
        let mut evidence = AttemptEvidence::default();
        evidence.record(
            &call("read_file", serde_json::json!({"path": "/workspace/a.rs"})),
            "Cannot return full output of file",
            0,
        );
        evidence.record(
            &call(
                "edit_file",
                serde_json::json!({"path": "/workspace/a.rs", "new_content": "bad"}),
            ),
            "SHA_MISMATCH",
            1,
        );
        assert!(evidence.successful_file_edits.is_empty());
        evidence.record(
            &call(
                "edit_file",
                serde_json::json!({"path": "/workspace/a.rs", "new_content": "good"}),
            ),
            "ok",
            0,
        );
        assert!(evidence.successful_file_edits.contains("/workspace/a.rs"));
        evidence.record_check("cargo test", "test shell_prompt FAILED", 101);
        assert!(
            evidence
                .recovery(&StopReason::Cancelled)
                .contains("test shell_prompt FAILED")
        );
    }

    /// The work log is chronological, so it cannot contradict itself.
    ///
    /// Replays conversation 15494 of 2026-10-10: a check declared and run
    /// before the clone, then the clone succeeding. Rendered actions-first,
    /// the failing check landed under the successful clone and read as the
    /// clone having been undone.
    #[test]
    fn the_work_log_keeps_the_order_things_happened_in() {
        let mut evidence = AttemptEvidence::default();

        // The declaration's check, before anything was cloned.
        evidence.record_check(
            "git -C /workspace/alex log -1 --oneline",
            "fatal: cannot change to '/workspace/alex': No such file or directory",
            128,
        );
        evidence.record(
            &call(
                "git",
                serde_json::json!({"args": ["clone", "git@forge.lan:owner/alex.git"]}),
            ),
            "Cloning into '/workspace/alex'...",
            0,
        );
        // And the same check again, now that it passes.
        evidence.record_check(
            "git -C /workspace/alex log -1 --oneline",
            "f3addb6 Bump version to 0.33.2",
            0,
        );

        let report = evidence.recovery(&StopReason::Cancelled);
        let first_check = report
            .find("No such file or directory")
            .expect("the failed check");
        let clone = report.find("git clone").expect("the clone");
        let second_check = report
            .rfind("log -1 --oneline -> ok")
            .expect("the passing check");
        assert!(
            first_check < clone && clone < second_check,
            "the log is out of order:\n{report}"
        );
    }

    /// A failure is reported by the line that says what failed.
    ///
    /// The first line was the rule until it printed `cargo test -> exit 101:
    /// Compiling textutils v0.1.0` -- progress, with the error further down.
    #[test]
    fn a_failure_is_reported_by_the_line_that_names_it() {
        let cargo = "   Compiling textutils v0.1.0 (/workspace/textutils)\n\
                     error[E0425]: cannot find value `x` in this scope\n\
                      --> src/lib.rs:3:5\n\
                     error: could not compile `textutils` due to 1 previous error";
        assert_eq!(
            failure_reason(cargo),
            "error[E0425]: cannot find value `x` in this scope"
        );

        let test = "running 3 tests\ntest tests::adds ... ok\ntest tests::splits ... FAILED\n\n\
                    failures:\n\nthread 'tests::splits' panicked at src/lib.rs:9:9";
        assert_eq!(failure_reason(test), "test tests::splits ... FAILED");

        let pytest = "collected 0 items / 1 error\n\
                      ________ ERROR collecting tests/test_cli.py ________\n\
                      E   ModuleNotFoundError: No module named 'wiki'";
        assert_eq!(
            failure_reason(pytest),
            "E   ModuleNotFoundError: No module named 'wiki'"
        );

        // Nothing that names a failure: the last line, where tools summarise.
        assert_eq!(
            failure_reason("step one\nstep two\nexited early"),
            "exited early"
        );

        // And the reason is read from the whole output, not from an excerpt
        // whose middle -- where a compiler puts its error -- was cut out.
        let long = format!(
            "{}error: the one line that matters\n{}",
            "Compiling a crate\n".repeat(200),
            "warning: noise\n".repeat(200)
        );
        assert_eq!(failure_reason(&long), "error: the one line that matters");
    }

    /// Prints the trace a real attempt produces, to be read rather than
    /// asserted on. The shape it replaces was 8395 characters of pretty JSON.
    #[test]
    #[ignore = "measurement, prints a recovery report"]
    fn show_a_recovery_report() {
        let mut evidence = AttemptEvidence::default();
        evidence.record(
            &call(
                "read_file",
                serde_json::json!({"path": "/workspace/textutils/src/lib.rs"}),
            ),
            &"1\t/// Convert a string to a URL-friendly slug.\n".repeat(30),
            0,
        );
        evidence.record(
            &call("find_block", serde_json::json!({"path": "/workspace/textutils/src/lib.rs", "query": "capitalize_first"})),
            &"29\t/// Capitalize the first letter.\n".repeat(10),
            0,
        );
        evidence.record(
            &call("edit_file", serde_json::json!({"path": "/workspace/textutils/src/lib.rs", "start_line": 36, "end_line": 36, "new_content": "x".repeat(2901)})),
            "Error editing file: edit rejected: would create unbalanced braces (opening: 29, closing: 28)",
            1,
        );
        evidence.record(
            &call("write_file", serde_json::json!({"path": "/workspace/textutils/src/lib.rs", "content": "y".repeat(2735)})),
            "File written: /workspace/textutils/src/lib.rs (2735 bytes)",
            0,
        );
        evidence.mark_successful_action();
        evidence.mark_wrote_target();
        evidence.record(
            &call("cargo", serde_json::json!({"args": ["test"]})),
            "   Compiling textutils v0.1.0\nerror[E0308]: mismatched types\n  --> src/lib.rs:41:9",
            101,
        );

        let report = evidence.recovery(&StopReason::Cancelled);
        println!("\n{report}\n--- {} characters ---", report.len());
    }

    /// The report says why it stopped and what was tried, and recites nothing.
    ///
    /// It was 8 to 17 thousand characters: the objective, task titles as
    /// `goal:` lines, every argument of every call -- a question's whole text,
    /// a task's title -- 600 characters of output per success, a JSON block
    /// and a paragraph addressed to the next model. And when nothing had been
    /// called it came out as "0 tool calls, 0 checks", which says nothing about
    /// what happened.
    #[test]
    fn a_report_says_why_it_stopped_and_recites_nothing() {
        let mut evidence = AttemptEvidence::default();
        evidence.record(
            &call(
                "question",
                serde_json::json!({"action": "ask", "text": "Does /workspace/wiki already exist?"}),
            ),
            "Question 2208 is with lawrence.",
            0,
        );
        evidence.record(
            &call(
                "conversation_task",
                serde_json::json!({"action": "add", "title": "Verify the CLI entrypoint",
                                   "expected_output": "usage: wiki-clean"}),
            ),
            "2210 open: Verify the CLI entrypoint (lawrence -> command)\n2211 open: …",
            0,
        );
        evidence.record(
            &call(
                "write_file",
                serde_json::json!({"path": "/workspace/cli.py", "content": "x"}),
            ),
            "File written",
            0,
        );
        evidence.record(
            &call(
                "run_command",
                serde_json::json!({"command": "python3 -m pytest -q"}),
            ),
            "E   ModuleNotFoundError: No module named 'wiki'\n\nmore trace\nand more",
            1,
        );

        let report = evidence.recovery(&StopReason::Loop {
            pattern: "run_command → run_command".to_owned(),
        });
        assert!(
            report.starts_with("Stopped: repeated itself: run_command → run_command."),
            "{report}"
        );
        // The target, never the words.
        assert!(report.contains("- question ask -> ok"), "{report}");
        assert!(report.contains("- conversation_task add -> ok"), "{report}");
        for recited in [
            "Does /workspace/wiki",
            "Verify the CLI entrypoint",
            "usage: wiki-clean",
            "Write the CLI and its tests",
            "2211 open",
        ] {
            assert!(!report.contains(recited), "recited {recited:?}:\n{report}");
        }
        // A failure keeps its first line, and only that.
        assert!(
            report.contains(
                "- run_command python3 -m pytest -q -> exit 1: E   ModuleNotFoundError: No module named 'wiki'"
            ),
            "{report}"
        );
        assert!(!report.contains("more trace"), "{report}");
        assert!(report.ends_with("Written: /workspace/cli.py."), "{report}");

        // Nothing called at all still says what happened.
        let silent = AttemptEvidence::default().recovery(&StopReason::NoToolCall {
            replies: 3,
            last: "I would first need to know\nwhich file you mean.".to_owned(),
        });
        assert_eq!(
            silent,
            "Stopped: replied 3 times in prose without calling a tool, including after \
             being told to act.\nLast reply: I would first need to know which file you mean.\n\
             Nothing was written."
        );

        // Cut, so a long reply cannot become the report.
        let long = AttemptEvidence::default().recovery(&StopReason::NoToolCall {
            replies: 3,
            last: "word ".repeat(400),
        });
        assert!(long.len() < 500, "{} chars", long.len());
    }

    /// A file body is not what the action was, and it is already on disk.
    #[test]
    fn a_written_body_stays_out_of_the_action_line() {
        let mut evidence = AttemptEvidence::default();
        evidence.record(
            &call(
                "write_file",
                serde_json::json!({"path": "/workspace/x.rs", "content": "fn main() {}\n".repeat(200)}),
            ),
            "File written: /workspace/x.rs (2600 bytes)",
            0,
        );

        let report = evidence.recovery(&StopReason::Cancelled);
        assert!(
            report.contains("- write_file /workspace/x.rs -> ok"),
            "{report}"
        );
        assert!(!report.contains("fn main"), "the body leaked: {report}");
    }

    #[test]
    fn checkpoint_fires_once_after_eight_inspections_and_consumes_prose() {
        let mut guard = ExplorationGuard::default();
        for i in 0..8 {
            guard.record(
                &call(
                    "read_file",
                    serde_json::json!({"path": format!("/workspace/{i}.rs")}),
                ),
                0,
            );
            if i < 7 {
                assert!(guard.checkpoint().is_none());
            }
        }
        assert!(guard.checkpoint().is_some());
        assert!(guard.consume_checkpoint());
        assert!(!guard.consume_checkpoint());
        for _ in 0..8 {
            guard.record(
                &call(
                    "run_command",
                    serde_json::json!({"command": "cd /workspace && ls | head -30"}),
                ),
                0,
            );
        }
        assert!(guard.checkpoint().is_none());
    }

    #[test]
    fn successful_edit_prevents_checkpoint_but_failed_edit_does_not() {
        for code in [0, 1] {
            let mut guard = ExplorationGuard::default();
            guard.record(
                &call("edit_file", serde_json::json!({"path": "/workspace/a.rs"})),
                code,
            );
            for _ in 0..8 {
                guard.record(
                    &call("find_block", serde_json::json!({"path": "/workspace/a.rs"})),
                    0,
                );
            }
            assert_eq!(guard.checkpoint().is_some(), code != 0);
        }
        for command in [
            "cargo test",
            "python3 change.py",
            "echo hi > a.rs",
            "git checkout main",
        ] {
            assert!(!inspection(&call(
                "run_command",
                serde_json::json!({"command": command})
            )));
        }
    }
}

#[cfg(test)]
mod output_redirect_tests {
    use crate::{REDIRECTABLE_TOOLS, redirect_receipt, tool_by_name};
    use tools::redirect::target as redirect_target;

    fn args(value: serde_json::Value) -> serde_json::Value {
        value
    }

    #[test]
    fn a_tool_without_output_is_not_redirected() {
        assert!(
            redirect_target("continuity", &args(serde_json::json!({"action": "list"}))).is_none()
        );
    }

    #[test]
    fn a_tool_that_answers_in_a_line_is_never_redirected() {
        // Even asked for explicitly: a receipt is longer than the result.
        for name in [
            "cd",
            "mkdir",
            "chmod",
            "finish_task",
            "read_file",
            "edit_file",
        ] {
            assert!(
                redirect_target(name, &args(serde_json::json!({"output": "/scratch/x.txt"})))
                    .is_none(),
                "{name} must not be redirectable"
            );
        }
    }

    #[test]
    fn scratch_paths_are_accepted() {
        let target = redirect_target(
            "continuity",
            &args(serde_json::json!({"action": "children", "output": "/scratch/tasks.txt"})),
        );
        assert_eq!(target, Some(Ok("/scratch/tasks.txt".to_string())));
    }

    #[test]
    fn everything_outside_scratch_is_refused() {
        // `/alexander.md` is the near-collision the trailing slash defends
        // against, and `/workspace` is what the exercise checks — a tool result
        // written there would pass for a deliverable.
        for path in [
            "/workspace/recap.txt",
            "/scratchpad.md",
            "/etc/passwd",
            "alex/tasks.txt",
            "/scratch/../workspace/recap.txt",
        ] {
            let target = redirect_target(
                "continuity",
                &args(serde_json::json!({"action": "children", "output": path})),
            );
            assert!(
                matches!(target, Some(Err(_))),
                "{path} must be refused, got {target:?}"
            );
        }
    }

    #[test]
    fn the_receipt_counts_lines_and_names_the_way_back() {
        let receipt = redirect_receipt("/scratch/tasks.txt", "one\ntwo\nthree\n");
        assert!(receipt.contains("3 lines"), "{receipt}");
        assert!(receipt.contains("/scratch/tasks.txt"), "{receipt}");
        // The receipt is a dead end unless it names the tools that reopen it.
        assert!(receipt.contains("find_block"), "{receipt}");
        assert!(receipt.contains("read_file"), "{receipt}");
        // And it must not carry the content it was asked to keep out.
        assert!(!receipt.contains("two"), "{receipt}");
    }

    #[test]
    fn every_redirectable_tool_advertises_output() {
        for name in REDIRECTABLE_TOOLS {
            let tool = tool_by_name(name).unwrap_or_else(|| panic!("{name} has no definition"));
            assert!(
                tool.function.parameters["properties"]
                    .get("output")
                    .is_some(),
                "{name} accepts output but does not declare it"
            );
        }
    }

    #[test]
    fn the_prompt_teaches_output_only_to_agents_that_can_use_it() {
        use crate::{output_redirect_prompt, tools_for_agent_for_test};

        // One redirectable tool (`quote`) plus a reader, which is the whole
        // condition: the paragraph ends on "find_block and read_file", so it
        // is only true for an agent that holds one of them.
        let with_one = tools_for_agent_for_test("infra_report,service_status,quote,read_file");
        let taught = output_redirect_prompt(&with_one);
        assert!(taught.contains("quote"), "{taught}");
        assert!(taught.contains("/scratch/"), "{taught}");
        // It names the tools that reopen the file, or the receipt is a dead end.
        assert!(taught.contains("find_block"), "{taught}");
        // And it says the file can be CITED later, not only read in pieces.
        // That sentence is the other half of `quote` working at all: quoting
        // with no argument captures the call just before it, so a result worth
        // citing after doing something else has to be on disk first. Nothing
        // said so until 2026-10-11, and conversation 15640 is what that cost --
        // analyste quoted a COUNT(*) where it meant a column listing, then
        // spent eight iterations on the 14-byte file it got.
        assert!(
            taught.contains("quote"),
            "the paragraph must say a redirected result can be quoted: {taught}"
        );
        assert!(
            taught.contains("path"),
            "it has to name the parameter that cites the file: {taught}"
        );

        // ⚠️ This case used to be `infra_report,service_status,quote` -- the
        // real `veilleur` -- and asserted that it WAS taught. The assertion
        // above about naming `find_block` was already the reason it should not
        // be: veilleur holds neither `find_block` nor `read_file`, so the
        // receipt sent it after a file it could not open.
        //
        // Measured on conversation 15630, 2026-10-10: it redirected both
        // results, then spent iterations 2 and 3 calling `read_file` and
        // `find_block` -- four calls, every one exit -1. The test was pinning
        // the bug, with the explanation of the bug written next to it.
        let blind = tools_for_agent_for_test("alexd_api,logs,infra_report,service_status,quote");
        assert_eq!(
            output_redirect_prompt(&blind),
            "",
            "an agent with no way to reopen a file must not be taught to write one"
        );

        // An agent whose tools all answer in a line is not charged for it.
        let with_none = tools_for_agent_for_test("read_file,write_file,cd,mkdir,finish_task");
        assert!(output_redirect_prompt(&with_none).is_empty());

        // And it lists what this agent holds, not the whole catalogue.
        assert!(!taught.contains("continuity"), "{taught}");
    }

    #[test]
    fn the_prompt_names_the_forge_to_agents_that_can_clone() {
        use crate::{forge_paragraph, tools_for_agent_for_test};
        let forge_prompt = |tools: &[llm::Tool]| forge_paragraph(tools, "git@forge.lan", "owner");

        // rustacean's set: `git` is a binary tool of its own.
        let with_git = tools_for_agent_for_test("cargo,git,read_file,write_file,finish_task");
        let taught = forge_prompt(&with_git);
        // The whole point is the URL being usable as written, so the shape of
        // it is what this asserts -- not that a paragraph exists.
        assert!(
            taught.contains("git@forge.lan:<owner>/<repo>.git"),
            "{taught}"
        );
        assert!(
            taught.contains("git clone git@forge.lan:owner/alex.git"),
            "{taught}"
        );
        // The 2026-10-10 turn failed by trying another URL six times, so the
        // instruction not to is load-bearing, not politeness.
        assert!(taught.contains("do not try a different URL"), "{taught}");

        // A shell reaches git too, and the shell agents are most of the roster.
        assert!(!forge_prompt(&tools_for_agent_for_test("run_command,read_file")).is_empty());

        // An agent that cannot run a program is not charged for the tokens.
        let no_git = tools_for_agent_for_test("vault_search,vault_read,quote");
        assert!(forge_prompt(&no_git).is_empty());
    }

    #[test]
    fn a_tool_that_is_not_redirectable_does_not_advertise_output() {
        for name in ["read_file", "edit_file", "write_file", "cd", "mkdir"] {
            let tool = tool_by_name(name).unwrap();
            assert!(
                tool.function.parameters["properties"]
                    .get("output")
                    .is_none(),
                "{name} declares output but ignores it"
            );
        }
    }
}

#[cfg(test)]
mod file_index_edit_tests {
    use crate::context::FilesContext;

    fn held(path: &str, lines: &[&str]) -> FilesContext {
        let mut files = FilesContext::default();
        let body: String = lines
            .iter()
            .enumerate()
            .map(|(i, l)| format!("{}\t{}\n", i + 1, l))
            .collect();
        files.record(path, "aaaa1111", 1, &body);
        files
    }

    fn rendered(files: &FilesContext, path: &str) -> Vec<String> {
        files
            .get(path)
            .map(|v| v.lines.values().cloned().collect())
            .unwrap_or_default()
    }

    /// The append idiom the prompt teaches: "Append after line N:
    /// start_line=N+1, end_line=N". The call site clamps end_line up to
    /// start_line before splicing, which turns "insert before 4" into
    /// "replace 4".
    #[test]
    fn appending_after_the_last_line() {
        let mut files = held("/w/a.kt", &["fun greet() {", "  ()", "}"]);
        // What execute_edit_file passes: start_line.max(1), end_line.max(0)
        let (start, end) = (4i64, 3i64);
        files.splice(
            "/w/a.kt",
            "bbbb2222",
            start.max(1) as u32,
            end.max(0) as u32,
            "\nfun main() {\n  greet()\n}",
        );
        assert_eq!(
            rendered(&files, "/w/a.kt"),
            vec![
                "fun greet() {",
                "  ()",
                "}",
                "",
                "fun main() {",
                "  greet()",
                "}"
            ],
            "append lost or duplicated lines"
        );
    }

    /// Insert in the middle: the line at start_line must be pushed down, not
    /// replaced.
    #[test]
    fn inserting_before_an_existing_line() {
        let mut files = held("/w/a.kt", &["one", "two", "three"]);
        let (start, end) = (2i64, 1i64);
        files.splice(
            "/w/a.kt",
            "bbbb2222",
            start.max(1) as u32,
            end.max(0) as u32,
            "inserted",
        );
        assert_eq!(
            rendered(&files, "/w/a.kt"),
            vec!["one", "inserted", "two", "three"],
            "insert replaced the line it should have pushed down"
        );
    }

    /// An insertion is the one edit whose effect is entirely in what was
    /// added, so a bare "File edited" says nothing at all.
    #[test]
    fn an_insertion_still_gets_a_diff() {
        let files = held("/w/a.kt", &["one", "two"]);
        let diff = crate::edit_diff(&files, "/w/a.kt", 3, 2, "three").expect("insert diff");
        assert!(diff.contains("+3\tthree"), "{diff}");
        assert!(!diff.contains("-"), "an insertion deletes nothing: {diff}");
    }

    /// A deletion shifts following lines up; none may collide onto another.
    #[test]
    fn deleting_a_block_keeps_every_surviving_line() {
        let mut files = held("/w/a.kt", &["one", "two", "three", "four", "five"]);
        files.splice("/w/a.kt", "bbbb2222", 2, 4, "");
        assert_eq!(
            rendered(&files, "/w/a.kt"),
            vec!["one", "five"],
            "deletion lost a surviving line"
        );
    }
}

#[cfg(test)]
mod failure_reply_tests {
    use crate::{AttemptEvidence, ToolCall, failure_reply_for_test};

    fn call(name: &str, arguments: serde_json::Value) -> ToolCall {
        ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: name.to_string(),
                arguments,
            },
        }
    }

    fn failed_record() -> String {
        let mut evidence = AttemptEvidence::default();
        evidence.record(
            &call("continuity", serde_json::json!({"action": "list"})),
            "[ ] a091e646 Alex",
            0,
        );
        evidence.record(
            &call(
                "continuity",
                serde_json::json!({"action": "children", "id": "Alex"}),
            ),
            "Multiple tasks match 'Alex'.",
            -1,
        );
        evidence.record_check("continuity query tasks", "unrecognized subcommand", 2);
        format!(
            "AGENT_FAILED:{}",
            evidence.recovery(&super::StopReason::Cancelled)
        )
    }

    /// The envelope is for the next model, not for a person: the marker, the
    /// objective it repeats, and the closing instructions all go.
    #[test]
    fn a_failure_drops_what_was_addressed_to_the_model() {
        let reply = failure_reply_for_test(&failed_record(), "continuity");
        assert!(!reply.contains("AGENT_FAILED"), "{reply}");
        assert!(!reply.contains("Original objective"), "{reply}");
        assert!(!reply.contains("call finish_task instead"), "{reply}");
        assert!(!reply.contains("Recorded attempt evidence"), "{reply}");
    }

    /// A record with no work log still answers, rather than answering nothing.
    #[test]
    fn a_raw_error_reaches_the_reader() {
        let reply = failure_reply_for_test("Error: container is gone", "command");
        assert_eq!(
            reply,
            "command could not complete the task. Error: container is gone"
        );
    }

    /// A refused tool is still named as such: it says the request was outside
    /// what this agent can do, not that something broke.
    #[test]
    fn a_missing_tool_is_still_named() {
        let reply =
            failure_reply_for_test("run_command is not available to this agent", "veilleur");
        assert!(reply.contains("cannot do that"), "{reply}");
        assert!(!reply.contains("## Work"), "{reply}");
    }
}

#[cfg(test)]
mod unreachable_tier_tests {
    use crate::{ChatStreamEvent, chat_retry_messages_for_test};

    fn refusal(requested: u32, largest: u32) -> anyhow::Error {
        anyhow::Error::new(llm::pool::ContextTierUnavailable { requested, largest })
    }

    fn history(messages: usize) -> Vec<llm::ChatMessage> {
        (0..messages)
            .map(|i| llm::ChatMessage::new("user", &format!("message {i} ").repeat(400)))
            .collect()
    }

    /// A turn that dies before the model is asked anything must say so on the
    /// wire. It was a `warn!` in the daemon's journal, which is the one place
    /// neither the TUI nor a moulinette report can read.
    #[tokio::test]
    async fn the_client_hears_that_nothing_was_attempted() {
        let (tx, mut rx) = tokio::sync::broadcast::channel(8);
        // A refusal down to the floor, which no compaction can reach.
        let out = chat_retry_messages_for_test(history(40), &refusal(32_768, 4_096), 1, &Some(tx));
        assert!(out.is_none(), "the gap is unbridgeable, so no retry");

        let event = rx.try_recv().expect("an event was emitted");
        match event {
            ChatStreamEvent::ContextTierUnreachable {
                requested,
                offered,
                reason,
                ..
            } => {
                assert_eq!(requested, 32_768);
                assert_eq!(offered, 4_096);
                assert!(!reason.is_empty(), "the reason is what makes it useful");
            }
            other => panic!("wrong event: {other:?}"),
        }
    }
}

#[cfg(test)]
mod log_preview_tests {
    use crate::log_preview_for_test as preview;

    /// journald makes a record per newline, so a preview that keeps them
    /// sprawls: a 300-byte excerpt of a diff read as the daemon dumping a file.
    #[test]
    fn a_preview_is_one_line() {
        let out = preview("line one\nline two\r\nline three", 300);
        assert!(!out.contains('\n'), "{out:?}");
        assert!(!out.contains('\r'), "{out:?}");
        assert_eq!(out, "line one⏎line two⏎⏎line three");
    }

    /// The cap applies to what is printed, not to the source. It does not buy
    /// more content: the marker is three bytes where the newline was one.
    #[test]
    fn the_cap_applies_to_the_collapsed_form() {
        let noisy = "a\n".repeat(50);
        let out = preview(&noisy, 12);
        assert!(out.len() <= 12, "{} bytes: {out:?}", out.len());
        assert_eq!(out, "a⏎a⏎a⏎");
    }

    /// A cap landing inside a multi-byte character must not panic.
    #[test]
    fn a_cut_inside_a_character_is_backed_off() {
        let out = preview("héllo wörld", 2);
        assert!(out == "h" || out == "hé", "{out:?}");
    }

    #[test]
    fn a_short_result_is_unchanged() {
        assert_eq!(preview("fine", 300), "fine");
    }
}
