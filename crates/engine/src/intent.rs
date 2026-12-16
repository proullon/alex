//! Reading a message for what it asks: a forced agent, a direct file task, a malformed one.

use crate::*;

/// A routing message may name at most one agent. More names fan the same task
/// out to several participants, which makes them all execute it independently.
pub(crate) const MAX_MENTIONS_PER_MESSAGE: usize = 1;

/// Chat prefix that forces delegation to the coding agent, bypassing the
/// classifier. The classifier is a heuristic and sometimes routes an action
/// to plain chat; this gives the user a deterministic override.
pub(crate) const FORCE_AGENT_PREFIX: &str = "do:";

pub(crate) const DIRECT_TASK_VERBS: [&str; 12] = [
    "add",
    "change",
    "create",
    "delete",
    "edit",
    "fix",
    "implement",
    "modify",
    "remove",
    "rename",
    "refactor",
    "update",
];

/// Return a useful error instead of spending an agent budget on a visibly
/// truncated request. This intentionally targets dangling task syntax, not
/// ordinary prose that happens to end in a short word.
pub(crate) fn malformed_task(message: &str) -> Option<&'static str> {
    let trimmed = message.trim();
    if trimmed.contains('\u{2551}') {
        return Some("the request contains a stray truncation marker");
    }
    // A sentence its author closed is not a sentence that was cut off. The
    // check below strips trailing punctuation before reading the last word,
    // which erased the only difference between "run the tests and" — truncated
    // — and "and what about https://themultiverse.school then ?" — a finished
    // question. The second was refused on 2026-10-10 and the conversation went
    // silent, which is also how this guard fails: the turn ends with an error
    // nobody reads rather than with an answer.
    //
    // Terminal punctuation only. A trailing comma or semicolon after "and" is
    // still a truncation, so those keep falling through to the match.
    if trimmed.ends_with(['.', '?', '!']) {
        return None;
    }
    let last = trimmed
        .trim_end_matches(|c: char| c.is_ascii_punctuation() || c.is_whitespace())
        .split_whitespace()
        .next_back()?;
    match last.to_ascii_lowercase().as_str() {
        "and" | "or" | "then" | "running" | "run" | "execute" | "with" => {
            Some("the request ends mid-instruction")
        }
        _ => None,
    }
}

/// Extract explicit file targets from a task. Relative repository paths are
/// mapped to the agent's `/workspace` root.
/// Test hooks for the write allowlist.
pub fn explicit_task_targets_for_test(task: &str) -> Vec<String> {
    explicit_task_targets(task)
}

/// The files a task names, as absolute container paths.
///
/// **No longer a permission.** These were the write allowlist until
/// 2026-09-21, and the pairing cost more than it caught. A bare filename has
/// no `/`, so it was never a target — and exercise 11 asked an agent to "write
/// this recipe in recipe.md file" and then refused it `/workspace/recipe.md`,
/// leaving it to explain that "the tool restriction only allowed access to
/// /workspace/pancakes.md". The rule blamed the agent for obeying.
///
/// What they still are: what `completion_rule = must_write_target` reads to
/// know which file an agent owes, and what `is_direct_file_task` reads to spot
/// a task that names its own deliverable. Getting one wrong is now a wrong
/// expectation rather than a wrong refusal.
pub(crate) fn explicit_task_targets(task: &str) -> Vec<String> {
    let mut targets = Vec::new();
    for raw in task.split_whitespace() {
        let candidate = raw.trim_matches(|c: char| {
            matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ':' | ';'
            )
        });
        // The full stop that ends the sentence, and only at the end. Stripping
        // it from both ends is what the set above cannot do: `.gitignore`
        // would become `gitignore`, which is the dotfile bug the comment below
        // records.
        //
        // "Write the specification at /workspace/spec.md. The document must
        // include" yielded `/workspace/spec.md.` on 2026-09-30. The agent
        // wrote `/workspace/spec.md`, the comparison is exact, so
        // `wrote_target` stayed false and `finish_task` was refused with
        // "write the task's target file before finishing" -- eighteen times,
        // for the whole 720s budget, on a file that had been written in the
        // first minute.
        let candidate = candidate.trim_end_matches(['.', '!']);
        if !candidate.contains('/') || candidate.ends_with('/') || candidate.starts_with("http") {
            continue;
        }
        // A glob is a pattern, never a path. `**/*.rs.bk` written as gitignore
        // content was taken for a target and became the only writable path.
        if candidate.contains('*') || candidate.contains('?') {
            continue;
        }
        let looks_like_file = candidate
            .rsplit('/')
            .next()
            // A leading dot used to disqualify a name, so `.gitignore` could
            // never be a target even when the task named it outright — the
            // write was refused for being off-target while being the target.
            .is_some_and(|name| name.len() > 1 && name.contains('.'));
        if !looks_like_file {
            continue;
        }
        let path = if candidate.starts_with("/workspace/") {
            candidate.to_string()
        } else if candidate.starts_with('/') {
            continue;
        } else {
            format!("/workspace/{candidate}")
        };
        if !targets.contains(&path) {
            targets.push(path);
        }
    }
    targets
}

pub(crate) fn is_direct_file_task(task: &str) -> bool {
    if explicit_task_targets(task).is_empty() {
        return false;
    }
    task.split_whitespace().any(|word| {
        DIRECT_TASK_VERBS.iter().any(|verb| {
            word.trim_matches(|c: char| !c.is_ascii_alphabetic())
                .eq_ignore_ascii_case(verb)
        })
    })
}

/// The tool an agent reached for, out of the refusal the loop recorded.
///
/// Parsed rather than threaded through: the refusal is already a string by the
/// time it reaches the failure record, several layers below, and widening that
/// path to carry one name would touch every caller. The format is this
/// codebase's own, from `validate_tool_allowed`, and a test pins the pair so
/// they cannot drift apart silently.
pub(crate) fn refused_tool_name(record: &str) -> Option<&str> {
    let after = record.split("Error: tool \"").nth(1)?;
    let name = after.split('"').next()?;
    (!name.is_empty()).then_some(name)
}

/// Test hook for [`failure_reply`].
pub fn failure_reply_for_test(agent_result: &str, agent_name: &str) -> String {
    failure_reply(agent_result, agent_name)
}

/// What a turn that failed says, instead of the raw failure record.
///
/// This used to be one sentence, and the reasoning was sound as far as it
/// went: the record runs to kilobytes and opens with `AGENT_FAILED:`, so it is
/// not an answer. But "Details are in the trace" is not an answer either — it
/// asks the reader to go and fetch what the daemon already has in hand.
///
/// So the envelope is dropped and the log is kept. Out go the `AGENT_FAILED:`
/// marker, the objective repeated twice, the routing envelope, the recent
/// conversation, and the closing paragraph — which is addressed to the next
/// model, not to a person. What stays is what the daemon *observed*: the
/// actions it ran with their results, and the facts it recorded about them.
pub(crate) fn failure_reply(agent_result: &str, agent_name: &str) -> String {
    if agent_result.trim().is_empty() {
        return format!("{agent_name} returned no response. Nothing was done.");
    }
    // A refused tool is the common case and the one worth naming: it means the
    // request was outside what this agent can do, not that something broke.
    //
    // Named, because "a tool it does not have" answers nothing. The record
    // says which one -- `Error: tool "web_search" is not available to this
    // agent` -- and dropping it leaves a reader to guess what the agent
    // reached for, which is the one fact that tells them who to ask instead.
    if agent_result.contains("is not available to this agent") {
        return match refused_tool_name(agent_result) {
            Some(tool) => format!(
                "{agent_name} cannot do that: it reached for `{tool}`, which it does not \
                 have. Another agent in the conversation may be equipped for it."
            ),
            None => format!(
                "{agent_name} cannot do that: the task requires a tool it does not have. \
                 Another agent in the conversation may be equipped for it."
            ),
        };
    }
    // The report is already written for a reader: why it stopped, what was
    // tried, what was written. Nothing to extract and nothing to hide -- the
    // sections this used to cut out (the objective, the conversation, the
    // instructions to the next model) are no longer in it.
    let report = agent_result
        .strip_prefix("AGENT_FAILED:")
        .unwrap_or(agent_result)
        .trim();
    format!("{agent_name} could not complete the task. {report}")
}

/// Test hooks for the tool-set boundary, which is the rule the loop enforces.
pub fn validate_tool_allowed_for_test(name: &str, allowed: &[Tool]) -> Option<String> {
    validate_tool_allowed(name, allowed)
}

/// Refuse a tool the agent does not have.
///
/// The loop only ever *offers* an agent its own tools, so this should be
/// unreachable — and it was not. A model that has been asked to compile
/// something writes `run_command` whether or not it was offered one, and both
/// Ollama's structured calls and `parse_xml_tool_calls` will hand it over by
/// name. The archiviste, whose three tools all run in the daemon, executed a
/// `run_command` that way and created a container from an empty image.
///
/// So the tool list sent to the model is a suggestion, and this is the rule.
/// The refusal goes back as a tool result rather than aborting the turn: the
/// model asked for something it cannot have, which is a thing to be told, not
/// a reason to lose the attempt.
pub(crate) fn validate_tool_allowed(name: &str, allowed: &[Tool]) -> Option<String> {
    if allowed.iter().any(|t| t.function.name == name) {
        return None;
    }
    Some(format!(
        "Error: tool {name:?} is not available to this agent. Available: {}.",
        allowed
            .iter()
            .map(|t| t.function.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

/// If `msg` opens with [`FORCE_AGENT_PREFIX`], return the task text with the
/// prefix stripped. Case-insensitive, tolerates leading whitespace, and returns
/// `None` when the prefix is absent or nothing follows it — a bare "do:" is not
/// a task, so it falls through to normal classification.
pub(crate) fn strip_force_agent_prefix(msg: &str) -> Option<&str> {
    let trimmed = msg.trim_start();
    let head = trimmed.get(..FORCE_AGENT_PREFIX.len())?;
    if !head.eq_ignore_ascii_case(FORCE_AGENT_PREFIX) {
        return None;
    }
    let rest = trimmed[FORCE_AGENT_PREFIX.len()..].trim();
    (!rest.is_empty()).then_some(rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bare_handover_does_not_hide_an_explicit_file_task() {
        // 45_direct_file_task. alex delegates by replying `@rustacean`, and
        // that reply is the message triggering the next turn. The shortcut and
        // the classifier both read it, so neither saw the objective: the
        // classifier was asked whether the string "@rustacean" needs planning,
        // and `planner_classification` landed in a log the exercise forbids.
        assert!(!is_direct_file_task("@rustacean"));

        // The objective was in the history the whole time. Reading the
        // context-enriched task finds the path and the verb, so the shortcut
        // fires and no classifier runs.
        let enriched = "Conversation so far:\n\
             humain: In /workspace/demo/src/main.rs, add a --version subcommand \
             that prints `demo 1.0`.\n\
             alex: @rustacean";
        assert!(is_direct_file_task(enriched));
    }

    /// A refusal names the tool the agent reached for.
    ///
    /// "the task requires a tool it does not have" answers nothing: the one
    /// fact a reader needs is *which* tool, because that is what tells them
    /// who to ask instead. The record has it; it was being thrown away.
    ///
    /// The format is produced by `validate_tool_allowed` and read back here,
    /// two hundred lines apart, so this pins the pair: a reword there that
    /// this cannot parse falls back to the vague sentence silently.
    #[test]
    fn a_refused_tool_is_named_in_the_reply() {
        let record = validate_tool_allowed("web_search", &[read_file_tool()])
            .expect("read_file is not web_search");
        assert_eq!(crate::refused_tool_name(&record), Some("web_search"));

        let reply = failure_reply(&record, "rustacean");
        assert!(reply.contains("`web_search`"), "{reply}");
        assert!(reply.contains("rustacean"), "{reply}");

        // A record in another shape still gets an answer, just a vaguer one.
        let vague = "something is not available to this agent somehow";
        assert_eq!(crate::refused_tool_name(vague), None);
        assert!(failure_reply(vague, "gopher").contains("a tool it does not have"));
    }

    #[test]
    fn a_direct_task_names_its_file() {
        let task = "add an attach subcommand in alex/src/main.rs";
        assert!(is_direct_file_task(task));
        assert_eq!(
            explicit_task_targets(task),
            vec!["/workspace/alex/src/main.rs"]
        );
    }

    #[test]
    fn malformed_tasks_are_rejected_before_inference() {
        assert!(malformed_task("add a command, then running").is_some());
        assert!(malformed_task("add a command then \u{2551}").is_some());
        assert!(malformed_task("add a command and").is_some());
        assert!(malformed_task("what is this file?").is_none());

        // A question that happens to end on a conjunction. Refused on
        // 2026-10-10: the last word after stripping " ?" was "then", and the
        // turn died with "the request ends mid-instruction" while the user saw
        // nothing at all.
        assert!(
            malformed_task("and what about https://themultiverse.school then ?").is_none(),
            "a closed question is not a truncated instruction"
        );
        assert!(malformed_task("on fait quoi alors ?").is_none());
        assert!(malformed_task("build it and then?").is_none());

        // And the truncations still go: no terminal punctuation closes them.
        assert!(malformed_task("add a command and,").is_some());
        assert!(malformed_task("deploy it then").is_some());
    }

    #[test]
    fn test_force_agent_prefix_strips_and_trims() {
        assert_eq!(
            strip_force_agent_prefix("do: create /workspace/x.txt"),
            Some("create /workspace/x.txt")
        );
        // Case-insensitive, tolerates leading whitespace and no space after ':'.
        assert_eq!(strip_force_agent_prefix("DO:run tests"), Some("run tests"));
        assert_eq!(
            strip_force_agent_prefix("  Do:  run tests  "),
            Some("run tests")
        );
    }

    #[test]
    fn test_force_agent_prefix_ignores_non_matches() {
        assert_eq!(strip_force_agent_prefix("what does this repo do?"), None);
        // A bare marker is not a task — fall through to the classifier.
        assert_eq!(strip_force_agent_prefix("do:"), None);
        assert_eq!(strip_force_agent_prefix("do:   "), None);
        // "do" without the colon must not trigger.
        assert_eq!(strip_force_agent_prefix("do the thing"), None);
        assert_eq!(strip_force_agent_prefix(""), None);
        // Must not panic or match on a multi-byte leading char.
        assert_eq!(strip_force_agent_prefix("émettre un rapport"), None);
    }
}
