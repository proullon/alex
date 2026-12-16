//! The tools that act in a conversation's container: files, binaries, `cd`, `quote`, the shell.

use crate::*;

/// The receipt a redirected call returns.
///
/// A receipt and not a head of the file. A head would put back exactly what the
/// redirection was asked to keep out, and it would do it on every call; the
/// agent that needs to see the content has `read_file` and `find_block`, and
/// naming them here is what makes the receipt actionable rather than a dead
/// end.
pub(crate) fn redirect_receipt(path: &str, content: &str) -> String {
    let lines = content.lines().count();
    format!(
        "Wrote {lines} lines ({} bytes) to {path}. The content is not in this conversation. \
         To search it: find_block path={path} query=...  To read it: read_file path={path} line_begin=1",
        content.len()
    )
}

/// The `quote` tool, shared by both agent loops.
///
/// One implementation, called twice, rather than the same sixty lines copied
/// into each loop. Two copies of a rule diverge, and the one that diverges is
/// always the one nobody is looking at.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn handle_quote(
    agent_manager: &AgentManager,
    conversation_id: i64,
    tc: &ToolCall,
    agent_config: &store::Agent,
    sha_cache: &mut ShaCache,
    last_tool_output: &Option<(String, String)>,
    quotes: &mut Vec<Quote>,
) -> (String, i32) {
    let path = tc
        .function
        .arguments
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let range = |k: &str| {
        tc.function
            .arguments
            .get(k)
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
    };
    // A tool whose output is the agent's own words is not evidence. `question
    // answer` returns the text the model just wrote, and `conversation_task`
    // returns a bookkeeping receipt; quoting either cites the model to itself,
    // which is exactly the fabrication this tool exists to prevent. Measured
    // 2026-10-20 on exercise 60, conversation 16987: eclaireur captured 4270
    // bytes of RFC 1918, answered, then quoted that answer -- 164 bytes of its
    // own paraphrase -- over the same `output` path.
    const NOT_EVIDENCE: [&str; 2] = ["question", "conversation_task"];
    if path.is_empty()
        && let Some((label, _)) = last_tool_output.as_ref()
        && NOT_EVIDENCE.contains(&label.as_str())
    {
        return (
            format!(
                "Error: nothing to quote -- the last call was `{label}`, which returns your own \
                 words, not evidence. A quote cites something you read: call the tool \
                 that reads it, then quote that. To cite a file that already exists, \
                 pass `path`."
            ),
            -1,
        );
    }
    let captured = if path.is_empty() {
        last_tool_output.clone()
    } else {
        let (body, code) =
            execute_read_file(agent_manager, conversation_id, tc, agent_config, sha_cache).await;
        if code == 0 {
            Some((path.clone(), body))
        } else {
            None
        }
    };
    match captured {
        Some((label, body)) => {
            let body = quote_line_range(&body, range("start_line"), range("end_line"));
            let handle = format!("[[quote:{}]]", quotes.len() + 1);
            let bytes = body.len();
            quotes.push(Quote {
                handle: handle.clone(),
                label: label.clone(),
                body,
                output: None,
            });
            // `output` deposits the CAPTURED TEXT, not this receipt. That is
            // the whole point of redirecting a quote: an agent with no file
            // tools -- eclaireur holds exactly web_search, web_fetch and
            // quote -- has no other way to leave what it found on disk, and a
            // check can then read it. Writing the receipt there instead, which
            // is what the generic redirect did, both failed to save the
            // evidence and overwrote whatever was at the path.
            let deposited = match tools::redirect::target("quote", &tc.function.arguments) {
                // A second quote aimed at a path an earlier one already holds
                // destroys the evidence that was there, and the receipt said
                // "The text is also at ..." either way -- so nothing in the
                // transcript showed the loss. Refused rather than merged: two
                // captures in one file is not what either call asked for, and
                // the handle still carries this one.
                Some(Ok(target))
                    if quotes
                        .iter()
                        .rev()
                        .skip(1)
                        .any(|q| q.output.as_deref() == Some(target.as_str())) =>
                {
                    Some(format!(
                        " Not written: {target} already holds an earlier quote, and this would \
                         replace it. Use another path, or keep the earlier capture."
                    ))
                }
                Some(Ok(target)) => {
                    let body = quotes.last().map(|q| q.body.clone()).unwrap_or_default();
                    match agent_manager
                        .ensure_running(conversation_id, &agent_config.image)
                        .await
                    {
                        Err(error) => Some(format!(" Could not write {target}: {error}.")),
                        Ok(()) => {
                            match write_scratch(agent_manager, conversation_id, &target, &body)
                                .await
                            {
                                Ok(written) if written.success => {
                                    if let Some(q) = quotes.last_mut() {
                                        q.output = Some(target.clone());
                                    }
                                    Some(format!(" The text is also at {target}."))
                                }
                                Ok(written) => Some(format!(
                                    " Could not write {target} ({}).",
                                    written.error.unwrap_or_else(|| "unknown error".to_string())
                                )),
                                Err(error) => Some(format!(" Could not write {target}: {error}.")),
                            }
                        }
                    }
                }
                // A bad path is reported and the capture still stands: the
                // handle is the deliverable, the file is a convenience.
                Some(Err(refusal)) => Some(format!(" {refusal}")),
                None => None,
            };
            // The handle, never the text. Returning the text would put it back
            // within reach of being retyped, which is the whole thing this tool
            // removes.
            (
                format!(
                    "Captured {bytes} bytes from {label}. Put {handle} in your reply where this evidence belongs; the exact text is substituted there. Do not retype it.{}",
                    deposited.unwrap_or_default()
                ),
                0,
            )
        }
        None if !path.is_empty() => (
            // The two parameters point in opposite directions, and a task
            // phrased "leave the passage at /scratch/rfc.txt" makes `path` the
            // obvious place to put that path -- so the agent cites the file it
            // was supposed to create. Measured 2026-10-11 on exercise 60,
            // conversation 15660: eclaireur called
            // `quote path=/scratch/rfc.txt start_line=186 end_line=320`
            // before anything had written it. The old message said "pass a
            // readable `path`", which is the parameter it had just passed.
            format!(
                "Error: nothing to quote -- {path} could not be read. If you meant to WRITE \
                 the citation there, that is `output`, not `path`: `path` is a file to read \
                 from, `output` is where the captured text is saved. To cite the result of \
                 the call you just made, pass neither."
            ),
            -1,
        ),
        None => (
            "Error: nothing to quote. Call a tool first, then quote it with no argument -- or \
             pass `path` to cite a file that already exists."
                .to_string(),
            -1,
        ),
    }
}

/// A captured extent, spliced into the reply without passing through the model.
///
/// **The point is that the bytes never reach the model.** Today an agent reads
/// a tool result, then retypes it into its answer, and the retyping is where
/// the fabrication happens: on 2026-09-20 `archeologue` named a commit hash it
/// had not seen and invented the diff lines that would have proved it. A quote
/// cannot be misquoted, because the model never holds it.
///
/// Two further properties fall out of the same mechanism. A four-thousand-line
/// output costs one short handle instead of the context window. And when the
/// model only saw a *truncated* result, the reply still carries the whole
/// thing — the capture is taken from the untruncated bytes.
pub(crate) struct Quote {
    pub(crate) handle: String,
    pub(crate) label: String,
    pub(crate) body: String,
    /// Where `output` deposited this capture, so a later quote cannot land on
    /// the same path and replace the evidence with something weaker.
    pub(crate) output: Option<String>,
}

/// Replace every `[[quote:n]]` in a reply with what was captured.
///
/// Unplaced quotes are appended rather than dropped. A model that captures
/// evidence and forgets to place it would otherwise produce an answer whose
/// support silently vanished, which is worse than an answer with a trailing
/// block.
pub(crate) fn splice_quotes(reply: &str, quotes: &[Quote]) -> String {
    // Strike first, substitute second, and the order is the whole correctness
    // of this function. A captured body may itself contain something shaped
    // like a handle — a log line, a piece of documentation — and scanning
    // after substitution would strike text the agent never wrote.
    let issued: Vec<&str> = quotes.iter().map(|q| q.handle.as_str()).collect();
    let mut out = strike_unmatched_handles(reply, &issued);

    let mut unplaced = Vec::new();
    for q in quotes {
        let rendered = format!("```\n{}\n```", q.body.trim_end());
        if out.contains(&q.handle) {
            out = out.replace(&q.handle, &rendered);
        } else {
            unplaced.push(format!("{} — {}\n{rendered}", q.handle, q.label));
        }
    }
    if !unplaced.is_empty() {
        out.push_str("\n\n");
        out.push_str(&unplaced.join("\n\n"));
    }
    out
}

/// Remove `[[quote:n]]` tokens that stand for nothing.
///
/// A handle in a reply that matches no capture was never issued: the model
/// wrote it. That happened the day `quote` shipped — the tool description
/// carried an example handle and an agent copied it, answering with a token
/// that looked like evidence and carried none.
///
/// Struck rather than deleted. Silently removing it would leave a reply that
/// reads as though it never claimed anything, when in fact it claimed evidence
/// it never took, and that is exactly what a reader needs to see.
pub(crate) fn strike_unmatched_handles(text: &str, issued: &[&str]) -> String {
    const OPEN: &str = "[[quote:";
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(OPEN) {
        let after = &rest[start + OPEN.len()..];
        match after.find("]]") {
            // Digits only: anything else is ordinary prose that happens to
            // start the same way, and prose is not ours to rewrite.
            Some(end)
                if !after[..end].is_empty()
                    && after[..end].bytes().all(|b| b.is_ascii_digit())
                    && !issued.contains(&&rest[start..start + OPEN.len() + end + 2]) =>
            {
                out.push_str(&rest[..start]);
                out.push_str("[citation annoncée mais jamais capturée]");
                rest = &after[end + 2..];
            }
            _ => {
                out.push_str(&rest[..start + OPEN.len()]);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The event label for a `quote` call.
///
/// Extracted from the agent loop's label match so it can be tested, because an
/// exercise now asserts on it: `66_a_result_is_quoted_from_scratch` passes only
/// if the label names the file. Before this arm existed `quote` fell through to
/// the `command` argument it does not have, so every call to it was logged as
/// `tool_call:` -- the empty string -- and no exercise could assert that a
/// citation had happened at all.
///
/// The path is what the label is for. `quote` with no path can only capture the
/// call immediately before it; `quote` with one is citing something earlier,
/// off disk, which is the behaviour worth being able to see.
pub(crate) fn quote_label(arguments: &serde_json::Value) -> String {
    let path = arguments
        .get("path")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|path| !path.is_empty());
    let Some(path) = path else {
        return "quote previous".to_string();
    };
    let line = |key: &str| arguments.get(key).and_then(|v| v.as_u64()).unwrap_or(0);
    let (begin, end) = (line("start_line"), line("end_line"));
    if begin == 0 && end == 0 {
        format!("quote {path}")
    } else {
        format!("quote {path}:{begin}:{end}")
    }
}

/// Cut `text` to the requested 1-based inclusive line range.
pub(crate) fn quote_line_range(text: &str, start: Option<usize>, end: Option<usize>) -> String {
    if start.is_none() && end.is_none() {
        return text.to_string();
    }
    let lines: Vec<&str> = text.lines().collect();
    let first = start.unwrap_or(1).max(1) - 1;
    let last = end.unwrap_or(lines.len()).min(lines.len());
    if first >= last {
        return String::new();
    }
    lines[first..last].join("\n")
}

/// Run one of the per-binary tools.
/// The command line a binary tool actually runs.
///
/// Split out so the `-C` rule is reachable from a test. Held only inside
/// `execute_binary_tool`, the rule was correct and the call site was what
/// decided whether it applied — and a correct function nothing calls is the
/// failure mode this session has already paid for once.
pub(crate) fn binary_argv(binary: &str, cwd: &str, args: Vec<String>) -> Vec<String> {
    let mut argv = vec![binary.to_string()];
    // Git must never discover a repository implicitly from the process
    // directory: agent turns can alternate projects and the model often
    // forgets to carry `cwd` to every call. Pin the repository context in the
    // argv itself, while retaining `cwd` for the executor sandbox.
    if binary == "git" && !git_creates_its_target(&args) {
        argv.push("-C".to_string());
        argv.push(cwd.to_string());
    }
    argv.extend(args);
    argv
}

/// Does this `git` invocation create the directory it works in?
///
/// `git -C <dir>` requires `<dir>` to exist, and `init` and `clone` are the
/// two subcommands whose whole job is that it does not yet. Pinning them
/// turned `git init /workspace/myrepo` — the idiomatic one-step form — into
/// `git -C /workspace/myrepo init /workspace/myrepo`, which fails on a
/// directory git was about to make.
///
/// The pin exists because an agent alternating projects forgets to carry
/// `cwd` and git then discovers a repository from the process directory. That
/// reasoning does not apply here: there is no repository to discover yet.
///
/// An exact argument anywhere, rather than the first non-flag one. Git's
/// global flags take separate values — `-c init.defaultBranch=main` — so
/// "first word that is not a flag" finds the value and not the subcommand.
/// Modelling which flags consume the next argument means carrying git's
/// grammar here and keeping it current.
///
/// The asymmetry decides it. Skipping the pin when it was wanted costs a
/// convenience: git discovers the repository from `cwd`, which is where the
/// executor puts it anyway. Keeping it when it should have gone breaks
/// `git init` outright. So a loose match in the safe direction, and an
/// attached `--work-tree=init` does not match a bare `init`.
pub(crate) fn git_creates_its_target(args: &[String]) -> bool {
    args.iter().any(|arg| arg == "init" || arg == "clone")
}

pub(crate) async fn execute_binary_tool(
    agent_manager: &AgentManager,
    conversation_id: i64,
    binary: &str,
    tc: &ToolCall,
    working_dir: &str,
) -> (String, i32) {
    let args: Vec<String> = match tc.function.arguments.get("args") {
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect(),
        // A single string is the mistake this tool exists to prevent: splitting
        // it here would reintroduce the shell parsing by the back door, and
        // quietly. Refusing names the shape that works.
        Some(serde_json::Value::String(_)) => {
            return (
                "Error: `args` must be a list, one element per argument — not one string. Write [\"test\", \"-p\", \"alexd\"], not \"test -p alexd\". There is no shell here, so a string cannot be split for you."
                    .to_string(),
                -1,
            );
        }
        _ => {
            return (
                "Error: `args` is required and must be a list of strings.".to_string(),
                -1,
            );
        }
    };
    let requested_cwd = tc
        .function
        .arguments
        .get("cwd")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|cwd| !cwd.is_empty());
    let cwd = requested_cwd.unwrap_or_else(|| {
        let current = working_dir.trim();
        if current.is_empty() {
            "/workspace"
        } else {
            current
        }
    });

    let argv = binary_argv(binary, cwd, args);

    match agent_manager
        .exec_argv(
            conversation_id,
            &argv,
            Some(cwd),
            Some(tool_timeout_secs(binary)),
        )
        .await
    {
        Ok(r) => {
            let mut out = String::new();
            if !r.stdout.is_empty() {
                out.push_str(&r.stdout);
            }
            if !r.stderr.is_empty() {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&r.stderr);
            }
            if r.timed_out {
                out.push_str("\n[timed out]");
            }
            out.push_str(&format!("\n[exit code: {}]", r.exit_code));
            (out, r.exit_code)
        }
        Err(e) => (format!("Error running {binary}: {e}"), -1),
    }
}

pub(crate) async fn execute_cd_tool(
    agent_manager: &AgentManager,
    conversation_id: i64,
    tool_call: &ToolCall,
    working_dir: &str,
) -> (String, i32, Option<String>) {
    let cwd = tool_call
        .function
        .arguments
        .get("cwd")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if cwd.is_empty() {
        return ("Error: cd requires an absolute cwd".to_string(), -1, None);
    }
    if !cwd.starts_with('/') {
        return ("Error: cd requires an absolute cwd".to_string(), -1, None);
    }
    // Validate the directory in the conversation container before persisting
    // it. Shell-quote the user/model supplied path; only the container shell
    // interprets it, never alexd's host shell.
    let quoted = format!("'{}'", cwd.replace('\'', "'\\''"));
    match agent_manager
        .exec(
            conversation_id,
            &format!("cd -- {quoted} && pwd"),
            Some(working_dir),
            None,
        )
        .await
    {
        Ok(result) if result.exit_code == 0 && !result.timed_out => {
            let dir = result.stdout.trim().to_string();
            if dir.starts_with('/') {
                (format!("Working directory set to {dir}"), 0, Some(dir))
            } else {
                (
                    "Error: cd did not return an absolute directory".to_string(),
                    -1,
                    None,
                )
            }
        }
        Ok(result) => {
            let output = if result.stderr.trim().is_empty() {
                format!("cd failed with exit code {}", result.exit_code)
            } else {
                format!("cd failed: {}", result.stderr.trim())
            };
            (output, result.exit_code, None)
        }
        Err(error) => (format!("Error executing cd: {error}"), -1, None),
    }
}

/// Predict whether a delegated task needs multi-step planning.
/// Returns `true` if the planner classifier says YES.
/// On hallucination, defaults to NO (false negative is harmless — the planner
/// fallback still fires when the coding agent fails).
pub(crate) fn read_file_too_large_message(
    path: &str,
    sha256: &str,
    returned_chars: usize,
    total_lines: usize,
) -> String {
    format!(
        "Cannot return full output of file {} (sha256: {}). \
         Read {} characters; the file has {} lines, more than the {} characters \
         that fit in a single read. \
         Use find_block to locate specific functions, or line_begin/line_end to \
         read a section.",
        path,
        sha256,
        returned_chars,
        total_lines,
        llm::read_file_max_chars(),
    )
}

/// Read workspace guidelines. Skill discovery/loading use dedicated tools.
pub(crate) async fn read_model_file(
    agent_manager: &AgentManager,
    conversation_id: i64,
    image: &str,
) -> Option<String> {
    // An agent with no image has no container, so there is nothing to probe and
    // ensure_running would only fail. Reached by the planner paths, which do not
    // know the tool set.
    if image.trim().is_empty() {
        return None;
    }
    if agent_manager
        .ensure_running(conversation_id, image)
        .await
        .is_err()
    {
        return None;
    }
    let mut context = Vec::new();
    // MODEL.md remains supported for existing workspaces and the moulinette.
    // Prefer AGENTS.md over the historical singular spelling when both exist.
    for path in [
        "/workspace/MODEL.md",
        "/workspace/AGENTS.md",
        "/workspace/AGENT.md",
    ] {
        match agent_manager
            .read_file(conversation_id, path, None, None)
            .await
        {
            Ok(result) if result.success && !result.content.trim().is_empty() => {
                // Strip line-number prefixes produced by read_file.
                let clean = result
                    .content
                    .lines()
                    .map(|line| line.split_once('\t').map(|(_, rest)| rest).unwrap_or(line))
                    .collect::<Vec<_>>()
                    .join("\n");
                if !clean.trim().is_empty() {
                    context.push(clean);
                    if path == "/workspace/AGENTS.md" {
                        break;
                    }
                }
            }
            _ => {}
        }
    }
    if context.is_empty() {
        None
    } else {
        Some(context.join("\n\n"))
    }
}

pub(crate) fn format_command_result(result: &container::api::ExecResult) -> String {
    let mut output = result
        .stdout
        .split_once("__ALEXD_PWD__\n")
        .map(|(before, _)| before.to_string())
        .unwrap_or_else(|| result.stdout.clone());
    if !result.stderr.is_empty() {
        if !output.is_empty() {
            output.push('\n');
        }
        output.push_str("stderr: ");
        output.push_str(&result.stderr);
    }
    if result.timed_out {
        output.push_str("\n[command timed out]");
    }
    if !output.is_empty() {
        output.push('\n');
    }
    output.push_str(&format!("[exit code: {}]", result.exit_code));
    output
}

pub(crate) fn command_changes_directory(command: &str) -> bool {
    let command = command.trim_start();
    command == "cd"
        || command.starts_with("cd ")
        || command.starts_with("cd;")
        || command.contains("&& cd ")
        || command.contains("; cd ")
        || command.contains("&&cd ")
}

pub(crate) fn command_result_directory(stdout: &str) -> Option<String> {
    let marker = "__ALEXD_PWD__\n";
    let marker_pos = stdout.rfind(marker)?;
    let dir = stdout[marker_pos + marker.len()..].trim();
    (!dir.is_empty() && dir.starts_with('/')).then(|| dir.to_string())
}

/// The role carried by a command a human ran and its output.
///
/// Neither `user` nor `assistant`: nobody said this, and no model wrote it.
/// The distinction is load-bearing in two places. `unread_messages` skips it,
/// so a shell command never becomes work an agent is owed an answer for --
/// which is what let `!ls` be picked up by a running turn, re-executed as a
/// shell script, and its own error output re-executed again on the round after
/// that. And `build_history` renders it as a transcript rather than as
/// somebody's turn, so the model reads it as something that happened.
pub const SHELL_ROLE: &str = "shell";

/// A declared task and its proof, kept in the conversation.
///
/// Neither `user` nor `assistant` for the same reason as [`SHELL_ROLE`]:
/// nobody said it and no model wrote it. It is skipped by `unread_messages`,
/// so an agent never reads its own declaration as something it owes an answer
/// to, and `build_history` drops it — the model already saw the declaration as
/// the tool result it got back, and showing it twice would spend tokens to
/// repeat what it knows.
///
/// It exists for the person reading afterwards. The first version of this was
/// an SSE event only, which put a once-an-hour fact in a banner that clears on
/// the next turn: on 2026-10-01 a whole run produced one declaration and
/// nobody saw it. A rare event belongs in the record, not in the ticker.
pub const TASK_ROLE: &str = "task";

/// Render a command and its output the way a terminal shows them.
///
/// `$` and not `!`: the `!` is this system's own notation for "send it to the
/// container", and means nothing to a model, while `$ ls` inside a fence is
/// the single most common shape of a shell transcript in any training set.
/// Fenced, so the whole block reads as one captured thing and a line of output
/// starting with `#` cannot become a Markdown heading in a client.
pub(crate) fn format_shell_transcript(command: &str, output: &str) -> String {
    let mut block = String::with_capacity(command.len() + output.len() + 16);
    block.push_str("```console\n$ ");
    block.push_str(command.trim());
    if !output.is_empty() {
        block.push('\n');
        block.push_str(output.trim_end_matches('\n'));
    }
    block.push_str("\n```");
    block
}

/// Run a command in the conversation's container, on behalf of a person.
///
/// The one place a shell command is executed for a conversation. It used to be
/// a branch inside `chat_internal` taken whenever the content started with
/// `!`, which meant any caller handing `chat_internal` some text could execute
/// it -- including the turn runner, which hands it the unread messages joined
/// together. `chat_internal` no longer knows how to run a command at all, so
/// there is no longer a path from a stored message to a shell.
pub async fn conversation_shell(
    state: &Engine,
    conversation_id: i64,
    command: &str,
    working_dir_override: Option<&str>,
    timeout_secs: Option<u64>,
) -> Result<(String, i32), (StatusCode, String)> {
    let command = command.trim();
    if command.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "Empty shell command".into()));
    }
    let conversation = match state.db.get_conversation(conversation_id).await {
        Ok(Some(c)) => c,
        Ok(None) => {
            return Err((
                StatusCode::NOT_FOUND,
                format!("Conversation {conversation_id} not found"),
            ));
        }
        Err(e) => {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Database error: {e}"),
            ));
        }
    };

    // The container belongs to the conversation, not to whichever agent last
    // spoke, so no agent is consulted: ensure rather than require.
    let image = conversation
        .image
        .as_deref()
        .map(str::trim)
        .filter(|i| !i.is_empty())
        .unwrap_or(DEFAULT_CONTAINER_IMAGE)
        .to_string();
    let working_dir = working_dir_override
        .map(str::trim)
        .filter(|dir| !dir.is_empty())
        .or_else(|| {
            conversation
                .working_dir
                .as_deref()
                .map(str::trim)
                .filter(|dir| !dir.is_empty())
        })
        .unwrap_or("/workspace")
        .to_string();

    let command_to_run = if command_changes_directory(command) {
        format!("{command} && echo __ALEXD_PWD__ && pwd")
    } else {
        command.to_string()
    };

    let mut exit_code = -1;
    let output = match state.agent.ensure_running(conversation_id, &image).await {
        Err(e) => format!("Error starting agent container: {e}"),
        Ok(()) => match state
            .agent
            .shell(
                conversation_id,
                &command_to_run,
                Some(&working_dir),
                timeout_secs,
            )
            .await
        {
            Ok(result) => {
                exit_code = result.exit_code;
                if result.exit_code == 0
                    && command_changes_directory(command)
                    && let Some(dir) = command_result_directory(&result.stdout)
                {
                    if let Err(error) = state
                        .db
                        .set_conversation_working_dir(conversation_id, &dir)
                        .await
                    {
                        warn!(conversation_id, error = %error, "failed to persist shell cwd");
                    } else {
                        let _ = event_bus(state, conversation_id).send(
                            ChatStreamEvent::WorkingDirectoryChanged {
                                conversation_id,
                                working_dir: Some(dir),
                            },
                        );
                    }
                }
                format_command_result(&result)
            }
            Err(e) => format!("Error executing command: {e}"),
        },
    };

    // Record the image the conversation now runs, so a container started by a
    // shell command is owned rather than merely present.
    if conversation
        .image
        .as_deref()
        .map(str::trim)
        .unwrap_or("")
        .is_empty()
        && !output.starts_with("Error starting agent container")
        && let Err(e) = state
            .db
            .set_conversation_image(conversation_id, &image)
            .await
    {
        warn!(conversation_id, error = %e, "cannot record the conversation's image");
    }

    // One row, not two. The command and its output are a single captured
    // thing; splitting them into a `user` line and an `assistant` line was
    // what made the output look like something a model had said.
    let transcript = format_shell_transcript(command, &output);
    state
        .db
        .insert_message(conversation_id, "local", SHELL_ROLE, &transcript)
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Database error: {e}"),
            )
        })?;
    let _ = state.db.touch_conversation(conversation_id).await;
    Ok((transcript, exit_code))
}

/// Execute a run_command tool call in the agent container.
/// Returns (formatted_output, exit_code, optional_new_working_dir).
/// When the command contains `cd`, the new working directory is resolved
/// and returned so the caller can persist it across iterations.
pub(crate) async fn execute_run_command(
    agent_manager: &AgentManager,
    conversation_id: i64,
    tool_call: &ToolCall,
    agent_config: &store::Agent,
    working_dir: &str,
) -> (String, i32, Option<String>) {
    let command = tool_call
        .function
        .arguments
        .get("command")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    if command.is_empty() {
        return ("Error: empty command".to_string(), -1, None);
    }

    info!(command, conversation_id, "executing agent command");

    // Ensure container is running
    if let Err(e) = agent_manager
        .ensure_running(conversation_id, &agent_config.image)
        .await
    {
        return (format!("Error starting agent container: {e}"), -1, None);
    }

    // Detect whether the command contains `cd` so we can track directory changes.
    let has_cd = command.trim_start().starts_with("cd ")
        || command.trim_start().starts_with("cd;")
        || command.trim_start() == "cd"
        || command.contains("&& cd ")
        || command.contains("; cd ")
        || command.contains("&&cd ");

    // If the command contains cd, append `&& pwd` to capture the final directory.
    let actual_command = if has_cd {
        format!("{command} && echo __ALEXD_PWD__ && pwd")
    } else {
        command.to_string()
    };

    // Execute command
    match agent_manager
        .exec(
            conversation_id,
            &actual_command,
            Some(working_dir),
            Some(tool_timeout_secs("run_command")),
        )
        .await
    {
        Ok(result) => {
            let exit_code = result.exit_code;

            // Extract new working directory from pwd output if present
            let (stdout, new_dir) = if has_cd && exit_code == 0 {
                if let Some(marker_pos) = result.stdout.rfind("__ALEXD_PWD__\n") {
                    let before = &result.stdout[..marker_pos];
                    let after = &result.stdout[marker_pos + "__ALEXD_PWD__\n".len()..];
                    let dir = after.trim().to_string();
                    if !dir.is_empty() {
                        info!(old = working_dir, new = %dir, "run_command: cd detected, updating working_dir");
                        (before.to_string(), Some(dir))
                    } else {
                        (result.stdout.clone(), None)
                    }
                } else {
                    (result.stdout.clone(), None)
                }
            } else {
                (result.stdout.clone(), None)
            };

            let mut output = String::new();
            if !stdout.is_empty() {
                output.push_str(&stdout);
            }
            if !result.stderr.is_empty() {
                if !output.is_empty() {
                    output.push('\n');
                }
                output.push_str("stderr: ");
                output.push_str(&result.stderr);
            }
            if result.timed_out {
                output.push_str("\n[command timed out]");
            }
            let formatted = if output.is_empty() {
                format!("[exit code: {}]", exit_code)
            } else {
                format!("{}\n[exit code: {}]", output, exit_code)
            };
            info!(
                command,
                conversation_id,
                exit_code,
                timed_out = result.timed_out,
                output_len = formatted.len(),
                "run_command: completed"
            );
            debug!(output = %formatted, "run_command: full output");
            (formatted, exit_code, new_dir)
        }
        Err(e) => {
            warn!(command, conversation_id, error = %e, "run_command: execution failed");
            (format!("Error executing command: {e}"), -1, None)
        }
    }
}

/// Execute a write_file tool call in the agent container.
/// Returns (formatted_output, exit_code).
/// Last-known SHA256 per file path, for the duration of one coding-agent run.
///
/// The compare-and-swap on `edit_file` and `write_file` exists to catch a file
/// changing under the agent. It never required the *model* to be the one
/// carrying the hash between calls — the daemon already sees every sha the
/// container returns. Asking an 8B model to transcribe hex across tool calls
/// buys no safety and fails constantly: over seven days of logs, 173
/// `edit_file` calls arrived with no `if_sha` at all, and 102 arrived with the
/// literal string `<8-char sha>` copied straight out of the tool description.
///
/// So the daemon remembers instead. The CAS still compares against what the
/// agent last observed, which is the whole property the check was for; only the
/// transcription step is gone.
///
/// Deliberately per-run, not global. A later planner step that has never looked
/// at a file gets no cached sha, so `write_file`'s write-once rule still stops
/// it clobbering an earlier step's work — the case that rule was added for. The
/// rule only relaxes inside a single run, where the agent has genuinely just
/// read or written the file itself.
#[derive(Debug, Default)]
pub(crate) struct ShaCache {
    pub(crate) by_path: HashMap<String, String>,
}

impl ShaCache {
    pub(crate) fn record(&mut self, path: &str, sha: &str) {
        if path.is_empty() || sha.is_empty() {
            return;
        }
        self.by_path.insert(path.to_string(), sha.to_string());
    }

    pub(crate) fn get(&self, path: &str) -> Option<&str> {
        self.by_path.get(path).map(String::as_str)
    }

    /// Drop a path after a CAS conflict, forcing a fresh read.
    ///
    /// Not `record(actual)`: on a mismatch the file changed underneath the
    /// agent, and auto-filling the *new* sha would let it apply an edit computed
    /// against content that no longer exists — precisely what the CAS is there
    /// to prevent.
    pub(crate) fn forget(&mut self, path: &str) {
        self.by_path.remove(path);
    }
}

/// True when `s` looks like a hash the container could have produced.
///
/// Anything non-hex is treated as *absent* rather than as a mismatch. A
/// mismatch means a conflict, which is a different and far more alarming
/// report; a model echoing `<8-char sha>` from the docs has simply not supplied
/// one.
pub(crate) fn is_probably_sha(s: &str) -> bool {
    (8..=64).contains(&s.len()) && s.chars().all(|c| c.is_ascii_hexdigit())
}

/// Whether two hashes identify the same observed file version.
///
/// `command-agent` returns an eight-character SHA prefix, while a model may
/// supply the full hash it copied from another tool. Comparing the common
/// prefix preserves the same CAS semantics as the container without requiring
/// both sides to use the same representation.
pub(crate) fn same_file_sha(left: &str, right: &str) -> bool {
    if !is_probably_sha(left) || !is_probably_sha(right) {
        return false;
    }
    let common_len = left.len().min(right.len());
    left[..common_len].eq_ignore_ascii_case(&right[..common_len])
}

/// Reconcile the cached observation after `edit_file` rejected an edit.
///
/// Validation refusals return the current file SHA without modifying the file.
/// If that SHA still matches the one used for the attempted CAS, the cached
/// observation remains valid and the agent can immediately correct its range,
/// braces, or `allow_delete` flag. A different or absent SHA is ambiguous or a
/// real conflict, so it still forces a fresh read.
pub(crate) fn reconcile_failed_edit_sha(
    sha_cache: &mut ShaCache,
    path: &str,
    attempted_sha: &str,
    returned_sha: Option<&str>,
) -> bool {
    match returned_sha {
        Some(actual) if same_file_sha(attempted_sha, actual) => {
            sha_cache.record(path, actual);
            true
        }
        _ => {
            sha_cache.forget(path);
            false
        }
    }
}

/// Send a tool result to a scratch file instead of the conversation.
///
/// Called at the one point every tool call passes with its exit code, so a new
/// redirectable tool is covered by adding its name to [`REDIRECTABLE_TOOLS`]
/// and nothing else.
///
/// A failed call is never redirected. The error is the whole of what the agent
/// needs, it is short, and writing it to a file would leave the agent with a
/// receipt saying a file was written while the thing it asked for did not
/// happen.
///
/// The `if_sha` is read from the container rather than asked of the model: the
/// daemon is the one writing, so the write-once rule has nothing to protect
/// here, and making the agent supply a sha for a file it has never seen would
/// make the second call to the same path impossible.
/// Write a tool result into the conversation's scratch space.
///
/// Shared by the generic redirect and by `handle_quote`, which has to do its
/// own write for the reason given there. The `if_sha` is read from the
/// container rather than asked of the model: the daemon is the one writing, so
/// the write-once rule has nothing to protect, and making the agent supply a
/// sha for a file it has never seen would make a second call to the same path
/// impossible.
pub(crate) async fn write_scratch(
    agent_manager: &AgentManager,
    conversation_id: i64,
    target: &str,
    content: &str,
) -> Result<container::api::WriteFileResult, String> {
    let existing = agent_manager
        .shas(conversation_id, std::slice::from_ref(&target.to_string()))
        .await
        .ok()
        .and_then(|map| map.get(target).cloned().flatten());
    agent_manager
        .write_file(conversation_id, target, content, existing.as_deref())
        .await
        .map_err(|error| error.to_string())
}

pub(crate) async fn apply_output_redirect(
    agent_manager: &AgentManager,
    conversation_id: i64,
    agent_config: &store::Agent,
    tool_call: &ToolCall,
    result: String,
    exit_code: i32,
) -> (String, i32) {
    // `quote` does its own write, in `handle_quote`. The generic path here
    // writes the tool's RESULT, and quote's result is the receipt -- "Captured
    // N bytes from X, put [[quote:1]] in your reply" -- so redirecting it wrote
    // that sentence over whatever the target already held, and never wrote the
    // captured text at all. Measured 2026-10-11 on exercise 66:
    // /scratch/digest.txt went from the sha256 of ledger.txt to that sentence,
    // destroying the evidence the citation was supposed to preserve.
    if tool_call.function.name == "quote" {
        return (result, exit_code);
    }
    let target =
        match tools::redirect::target(&tool_call.function.name, &tool_call.function.arguments) {
            None => return (result, exit_code),
            Some(Err(refusal)) => return (refusal, 1),
            Some(Ok(path)) => path,
        };
    if exit_code != 0 {
        return (result, exit_code);
    }
    if let Err(error) = agent_manager
        .ensure_running(conversation_id, &agent_config.image)
        .await
    {
        return (format!("Error starting agent container: {error}"), -1);
    }
    match write_scratch(agent_manager, conversation_id, &target, &result).await {
        Ok(written) if written.success => {
            info!(
                conversation_id,
                tool = %tool_call.function.name,
                path = %target,
                bytes = result.len(),
                "tool result redirected to scratch"
            );
            (redirect_receipt(&target, &result), 0)
        }
        // The call itself worked; only the redirection did not. Hand back the
        // result rather than lose it, and say why it came back whole.
        Ok(written) => (
            format!(
                "Note: could not write to {target} ({}); the result follows instead.\n{result}",
                written.error.unwrap_or_else(|| "unknown error".to_string())
            ),
            0,
        ),
        Err(error) => (
            format!(
                "Note: could not write to {target} ({error}); the result follows instead.\n{result}"
            ),
            0,
        ),
    }
}

pub(crate) async fn execute_write_file(
    agent_manager: &AgentManager,
    conversation_id: i64,
    tool_call: &ToolCall,
    agent_config: &store::Agent,
    sha_cache: &mut ShaCache,
) -> (String, i32) {
    let path = tool_call
        .function
        .arguments
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let content = tool_call
        .function
        .arguments
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let if_sha = tool_call
        .function
        .arguments
        .get("if_sha")
        .and_then(|v| v.as_str())
        .filter(|s| is_probably_sha(s));

    if path.is_empty() {
        if tool_call.function.arguments.get("command").is_some() {
            return (
                "Error: write_file requires 'path' and 'content', not 'command'. \
                 Use run_command for shell commands."
                    .to_string(),
                -1,
            );
        }
        return ("Error: empty path".to_string(), -1);
    }

    // An overwrite needs the sha of what is being replaced. The model rarely
    // supplies one, so fall back to whatever this run last observed for the
    // path — see `ShaCache`. With nothing on record the container's write-once
    // rule still applies, which is what stops a fresh planner step from
    // clobbering a file it has never looked at.
    let resolved_sha = if_sha
        .map(str::to_string)
        .or_else(|| sha_cache.get(path).map(str::to_string));
    if if_sha.is_none() && resolved_sha.is_some() {
        info!(
            path,
            conversation_id, "write_file: if_sha filled in from the last observed sha"
        );
    }

    info!(
        path,
        conversation_id,
        content_len = content.len(),
        ?resolved_sha,
        "executing write_file"
    );

    // Ensure container is running
    if let Err(e) = agent_manager
        .ensure_running(conversation_id, &agent_config.image)
        .await
    {
        return (format!("Error starting agent container: {e}"), -1);
    }

    match agent_manager
        .write_file(conversation_id, path, content, resolved_sha.as_deref())
        .await
    {
        Ok(result) => {
            if result.success {
                if let Some(ref sha) = result.sha256 {
                    sha_cache.record(path, sha);
                }
                let msg = format!("File written: {} ({} bytes)", path, result.bytes_written);
                info!(
                    path,
                    conversation_id,
                    bytes = result.bytes_written,
                    "write_file: success"
                );
                (msg, 0)
            } else {
                let mut msg = format!(
                    "Error writing file: {}",
                    result.error.unwrap_or_else(|| "unknown error".to_string())
                );
                // Do not record the sha the rejection carries. Either the entry
                // was stale (mismatch) or there was never one (write-once), and
                // auto-filling from a rejection would reduce write-once to a
                // speed bump: blind write, retry, clobber. The agent has to read
                // the file first — which now costs it nothing to act on.
                sha_cache.forget(path);
                if let Some(ref existing) = result.existing_content {
                    let preview: String = existing
                        .lines()
                        .take(40)
                        .enumerate()
                        .map(|(i, l)| format!("{}\t{}", i + 1, l))
                        .collect::<Vec<_>>()
                        .join("\n");
                    let preview = if preview.len() > 2000 {
                        format!("{}...", &preview[..2000])
                    } else {
                        preview
                    };
                    msg.push_str(&format!("\nCurrent file content:\n{}", preview));
                }
                warn!(path, conversation_id, "write_file: failed");
                (msg, 1)
            }
        }
        Err(e) => {
            warn!(path, conversation_id, error = %e, "write_file: execution failed");
            (format!("Error writing file: {e}"), -1)
        }
    }
}

/// Execute an edit_file tool call in the agent container.
/// Returns (formatted_output, exit_code).
pub(crate) async fn execute_edit_file(
    agent_manager: &AgentManager,
    conversation_id: i64,
    tool_call: &ToolCall,
    agent_config: &store::Agent,
    sha_cache: &mut ShaCache,
    files: &mut context::FilesContext,
    tx: &EventTx,
) -> (String, i32) {
    let path = tool_call
        .function
        .arguments
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let start_line = tool_call
        .function
        .arguments
        .get("start_line")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let end_line = tool_call
        .function
        .arguments
        .get("end_line")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let new_content = tool_call
        .function
        .arguments
        .get("new_content")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let if_sha = tool_call
        .function
        .arguments
        .get("if_sha")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    if path.is_empty() {
        return ("Error: empty path".to_string(), -1);
    }

    // Absent means "no", which is the guard's default. The model sets it only
    // after the refusal has told it to, so reading it here is what makes that
    // refusal actionable — without this the message named a way out that did
    // not exist.
    let allow_delete = tool_call
        .function
        .arguments
        .get("allow_delete")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // Trust the model's if_sha only if it looks like a hash; otherwise fall back
    // to the sha the daemon saw last for this path. See `ShaCache`.
    let supplied = Some(if_sha).filter(|s| is_probably_sha(s));
    let if_sha = match supplied.or_else(|| sha_cache.get(path)) {
        Some(sha) => sha.to_string(),
        None => {
            return (
                format!(
                    "Error: no sha on record for {path}. Call find_block or read_file on it \
                     first — the sha comes back with the result."
                ),
                -1,
            );
        }
    };
    if supplied.is_none() {
        info!(
            path,
            conversation_id, "edit_file: if_sha filled in from the last observed sha"
        );
    }

    info!(
        path,
        conversation_id, start_line, end_line, "executing edit_file"
    );

    // Ensure container is running
    if let Err(e) = agent_manager
        .ensure_running(conversation_id, &agent_config.image)
        .await
    {
        return (format!("Error starting agent container: {e}"), -1);
    }

    match agent_manager
        .edit_file(
            conversation_id,
            path,
            start_line,
            end_line,
            new_content,
            &if_sha,
            allow_delete,
        )
        .await
    {
        Ok(result) => {
            if result.success {
                let sha = result.sha256.unwrap_or_default();
                sha_cache.record(path, &sha);
                // What changed, not that something did. "File edited" told the
                // agent nothing it did not already know, and on 2026-09-27 one
                // spent 19 turns rewriting the same rusqlite calls -- E0107 a
                // hundred and two times -- without ever seeing the difference
                // between two attempts.
                let changes = edit_diff(files, path, start_line, end_line, new_content);
                // Fenced as `diff` so it survives as a diff: the TUI colours
                // that fence by line, and any other client at least knows what
                // it is looking at instead of guessing from leading `+`.
                let msg = match &changes {
                    Some(diff) => {
                        format!("File edited: {path} (sha256: {sha})\n```diff\n{diff}\n```")
                    }
                    None => format!("File edited: {path} (sha256: {sha})"),
                };
                // The envelope now holds the version that exists, so the next
                // edit diffs against what is really there.
                // Splice, not record: the file did not become the lines just
                // written, it kept everything around them. Recording left the
                // view holding only the fragment, so the turn's recap diffed a
                // whole file against it and reported the rest deleted.
                // `end_line` is passed as the agent wrote it. Clamping it up
                // to `start_line` destroyed the insert idiom -- see
                // `FilesContext::splice`.
                files.splice(
                    path,
                    &sha,
                    start_line.max(1) as u32,
                    end_line as u32,
                    new_content,
                );
                emit(
                    tx,
                    ChatStreamEvent::FileEdited {
                        conversation_id,
                        agent: agent_config.name.clone(),
                        path: path.to_string(),
                        sha_after: sha.clone(),
                        diff: changes.clone(),
                    },
                );
                info!(
                    path,
                    conversation_id,
                    diffed = changes.is_some(),
                    "edit_file: success"
                );
                (msg, 0)
            } else {
                let error = result.error.unwrap_or_else(|| "unknown error".to_string());
                let sha = result.sha256.unwrap_or_default();
                let sha_preserved = reconcile_failed_edit_sha(
                    sha_cache,
                    path,
                    &if_sha,
                    (!sha.is_empty()).then_some(sha.as_str()),
                );
                let msg = format!("Error editing file: {} (sha256: {})", error, sha);
                warn!(path, conversation_id, sha_preserved, "edit_file: failed");
                (msg, 1)
            }
        }
        Err(e) => {
            // The request may have reached the container and changed the file
            // before the response failed. With no returned SHA, retaining the
            // old observation would make the next CAS unsafe.
            sha_cache.forget(path);
            warn!(path, conversation_id, error = %e, "edit_file: execution failed");
            (format!("Error editing file: {e}"), -1)
        }
    }
}

/// Execute a read_file tool call in the agent container.
/// Returns (formatted_output, exit_code).
pub(crate) async fn execute_read_file(
    agent_manager: &AgentManager,
    conversation_id: i64,
    tool_call: &ToolCall,
    agent_config: &store::Agent,
    sha_cache: &mut ShaCache,
) -> (String, i32) {
    let path = tool_call
        .function
        .arguments
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let line_begin = tool_call
        .function
        .arguments
        .get("line_begin")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let line_end = tool_call
        .function
        .arguments
        .get("line_end")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);

    // Also accept legacy offset/limit for backwards compatibility
    let offset = line_begin.or_else(|| {
        tool_call
            .function
            .arguments
            .get("offset")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
    });
    let limit = line_end
        .zip(line_begin)
        .map(|(end, begin)| end.saturating_sub(begin) + 1)
        .or_else(|| {
            tool_call
                .function
                .arguments
                .get("limit")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        });

    if path.is_empty() {
        return ("Error: empty path".to_string(), -1);
    }

    info!(
        path,
        conversation_id,
        ?offset,
        ?limit,
        "executing read_file"
    );

    // Ensure container is running
    if let Err(e) = agent_manager
        .ensure_running(conversation_id, &agent_config.image)
        .await
    {
        return (format!("Error starting agent container: {e}"), -1);
    }

    match agent_manager
        .read_file(conversation_id, path, offset, limit)
        .await
    {
        Ok(result) => {
            if result.success {
                sha_cache.record(path, &result.sha256);
                let max_chars = llm::read_file_max_chars();
                if result.content.len() > max_chars {
                    let msg = read_file_too_large_message(
                        path,
                        &result.sha256,
                        result.content.len(),
                        result.total_lines,
                    );
                    info!(
                        path,
                        conversation_id,
                        total_lines = result.total_lines,
                        content_len = result.content.len(),
                        max_chars,
                        "read_file: output exceeds the per-read character budget"
                    );
                    (msg, 0)
                } else {
                    let msg = format!(
                        "{}\n[total_lines: {}, lines_returned: {}, sha256: {}]",
                        result.content, result.total_lines, result.lines_returned, result.sha256
                    );
                    info!(
                        path,
                        conversation_id,
                        total_lines = result.total_lines,
                        lines_returned = result.lines_returned,
                        "read_file: success"
                    );
                    (msg, 0)
                }
            } else {
                let msg = format!(
                    "Error reading file: {}",
                    result.error.unwrap_or_else(|| "unknown error".to_string())
                );
                warn!(path, conversation_id, "read_file: failed");
                (msg, 1)
            }
        }
        Err(e) => {
            warn!(path, conversation_id, error = %e, "read_file: execution failed");
            (format!("Error reading file: {e}"), -1)
        }
    }
}

pub(crate) async fn execute_find_block(
    agent_manager: &AgentManager,
    conversation_id: i64,
    tool_call: &ToolCall,
    agent_config: &store::Agent,
    sha_cache: &mut ShaCache,
) -> (String, i32) {
    let path = tool_call
        .function
        .arguments
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let query = tool_call
        .function
        .arguments
        .get("query")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let occurrence = tool_call
        .function
        .arguments
        .get("occurrence")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let max_lines = tool_call
        .function
        .arguments
        .get("max_lines")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let glob = tool_call
        .function
        .arguments
        .get("glob")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|g| !g.is_empty());

    if path.is_empty() {
        return ("Error: empty path".to_string(), -1);
    }
    if query.is_empty() {
        return ("Error: empty query".to_string(), -1);
    }

    info!(
        path,
        query,
        conversation_id,
        ?occurrence,
        ?max_lines,
        "executing find_block"
    );

    if let Err(e) = agent_manager
        .ensure_running(conversation_id, &agent_config.image)
        .await
    {
        return (format!("Error starting agent container: {e}"), -1);
    }

    match agent_manager
        .find_block(conversation_id, path, query, occurrence, max_lines, glob)
        .await
    {
        Ok(result) => {
            if result.success {
                // A directory search answers with one block per file. Each one
                // is recorded like a read, because that is what it is: the
                // agent has now seen those lines, and an edit against them must
                // diff from what it saw.
                if let Some(files) = result.files {
                    let searched = result.files_searched.unwrap_or(0);
                    let mut msg = String::new();
                    for file in &files {
                        sha_cache.record(&file.path, &file.sha256);
                        msg.push_str(&format!(
                            "### {} (lines {}-{}, sha256: {}, {} matches, mode: {})\n{}\n",
                            file.path,
                            file.start_line,
                            file.end_line,
                            file.sha256,
                            file.matches_found,
                            file.mode,
                            file.content.trim_end()
                        ));
                    }
                    msg.push_str(&format!(
                        "[{} files with a match, {searched} searched]",
                        files.len()
                    ));
                    // Said, not silently applied: a partial answer that reads
                    // as complete is how an agent concludes a symbol is used
                    // twice when it is used fifty times.
                    if result.truncated == Some(true) {
                        msg.push_str(
                            "\n[stopped at the file limit; narrow with glob= or search a subdirectory]",
                        );
                    }
                    info!(
                        path,
                        conversation_id,
                        files = files.len(),
                        searched,
                        "find_block: directory search"
                    );
                    return (msg, 0);
                }
                let content = result.content.unwrap_or_default();
                let mode = result.mode.unwrap_or_default();
                let matches = result.matches_found.unwrap_or(0);
                let start = result.start_line.unwrap_or(0);
                let end = result.end_line.unwrap_or(0);
                let sha = result.sha256.unwrap_or_default();
                sha_cache.record(path, &sha);
                let msg = format!(
                    "{content}\n[mode: {mode}, matches: {matches}, start: {start}, end: {end}, sha256: {sha}]"
                );
                info!(
                    path,
                    conversation_id, mode, matches, start, end, "find_block: success"
                );
                (msg, 0)
            } else {
                let error_code = result.error_code.unwrap_or_default();
                let error = result.error.unwrap_or_else(|| "unknown error".to_string());
                let msg = format!("{error_code}: {error}");
                warn!(path, conversation_id, error_code, "find_block: failed");
                (msg, 1)
            }
        }
        Err(e) => {
            warn!(path, conversation_id, error = %e, "find_block: execution failed");
            (format!("Error in find_block: {e}"), -1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    /// The transcript reads as a shell transcript, not as this system's
    /// notation. `$` is what a model has seen a million times; `!` is ours.
    #[test]
    fn shell_transcript_is_a_fenced_dollar_block() {
        let block = format_shell_transcript("ls", "CLAUDE.md\nCargo.toml\n[exit code: 0]");
        assert_eq!(
            block,
            "```console\n$ ls\nCLAUDE.md\nCargo.toml\n[exit code: 0]\n```"
        );
        assert!(!block.contains('!'), "the `!` notation must not survive");
    }

    /// A command with no output still says what was run, and still closes its
    /// fence -- an unterminated fence swallows every message printed after it.
    #[test]
    fn shell_transcript_with_no_output_is_still_closed() {
        let block = format_shell_transcript("  true  ", "");
        assert_eq!(block, "```console\n$ true\n```");
    }

    /// The regression this role exists for.
    ///
    /// A shell transcript reaching the model as an `assistant` message is what
    /// made its output look like something a model had produced; reaching it
    /// not at all would hide what the person ran. It rides as `user`, whole.
    #[test]
    fn shell_history_is_carried_as_the_person_speaking() {
        let msgs = vec![
            store::Message {
                id: 2,
                conversation_id: 1,
                user: "local".into(),
                role: SHELL_ROLE.into(),
                content: "```console\n$ ls\nCargo.toml\n```".into(),
                metadata: None,
                agent_id: None,
                created_at: String::new(),
            },
            store::Message {
                id: 1,
                conversation_id: 1,
                user: "local".into(),
                role: "tool".into(),
                content: "dropped".into(),
                metadata: None,
                agent_id: None,
                created_at: String::new(),
            },
        ];
        let history = build_history(&msgs);
        assert_eq!(history.len(), 1, "a `tool` row is still not history");
        assert_eq!(history[0].role, "user");
        assert!(history[0].content.contains("$ ls"));
    }

    #[test]
    fn forced_cd_is_detected_and_pwd_marker_is_parsed() {
        assert!(command_changes_directory("cd /workspace/src"));
        assert!(command_changes_directory("echo ok && cd /tmp"));
        assert!(!command_changes_directory("echo cd /tmp"));
        assert_eq!(
            command_result_directory("ok\n__ALEXD_PWD__\n/workspace/src\n"),
            Some("/workspace/src".to_string())
        );
        assert_eq!(command_result_directory("cd: failed"), None);
    }

    #[tokio::test]
    async fn a_declared_task_is_a_record_not_a_turn() {
        let db = store::Database::init(":memory:").await.expect("db");
        let conv = db
            .create_conversation("t", "ollama", "m", None, None, None, None)
            .await
            .expect("conversation");
        db.insert_message(conv.id, "local", TASK_ROLE, "**Task:** split the corpus")
            .await
            .expect("insert");

        let unread = db.unread_messages(conv.id, 0).await.expect("unread");
        assert!(
            !unread.iter().any(|m| m.role == TASK_ROLE),
            "a declaration became work somebody owes an answer to"
        );

        let stored = db.load_history(conv.id, 10).await.expect("history");
        assert!(stored.iter().any(|m| m.role == TASK_ROLE), "it is kept");
        let for_model = build_history(&stored);
        assert!(
            !for_model
                .iter()
                .any(|m| m.content.contains("split the corpus")),
            "the model is shown its own tool result twice"
        );
    }

    #[test]
    fn sha_shaped_strings_are_accepted() {
        // What the container actually returns.
        assert!(is_probably_sha("e3b0c442"));
        assert!(is_probably_sha("917cb855"));
        assert!(is_probably_sha(&"a".repeat(64)));
    }

    #[test]
    fn placeholders_and_prose_are_not_shas() {
        // The two failures that dominated seven days of logs: the model copying
        // the docs' placeholder, and the model sending nothing at all.
        assert!(!is_probably_sha("<8-char sha>"));
        assert!(!is_probably_sha(""));
        assert!(!is_probably_sha("the sha"));
        assert!(!is_probably_sha("sha256"));
        // Too short to be a useful prefix, and not hex.
        assert!(!is_probably_sha("abc"));
        assert!(!is_probably_sha("zzzzzzzz"));
        // Longer than a full sha256.
        assert!(!is_probably_sha(&"a".repeat(65)));
    }

    #[test]
    fn sha_cache_round_trips_a_path() {
        let mut c = ShaCache::default();
        assert_eq!(c.get("/workspace/src/lib.rs"), None);
        c.record("/workspace/src/lib.rs", "917cb855");
        assert_eq!(c.get("/workspace/src/lib.rs"), Some("917cb855"));
        // Paths are distinct; a sha for one file never answers for another.
        assert_eq!(c.get("/workspace/src/main.rs"), None);
    }

    #[test]
    fn sha_cache_takes_the_latest_sha_for_a_path() {
        let mut c = ShaCache::default();
        c.record("/workspace/f.rs", "aaaaaaaa");
        c.record("/workspace/f.rs", "bbbbbbbb");
        assert_eq!(c.get("/workspace/f.rs"), Some("bbbbbbbb"));
    }

    #[test]
    fn sha_cache_ignores_empty_input() {
        let mut c = ShaCache::default();
        c.record("", "aaaaaaaa");
        c.record("/workspace/f.rs", "");
        assert_eq!(c.get(""), None);
        assert_eq!(c.get("/workspace/f.rs"), None);
    }

    #[test]
    fn forgetting_a_path_forces_a_re_read() {
        // After a CAS conflict the entry must not survive: the next edit has to
        // go and look at the file rather than reuse a sha that just lost.
        let mut c = ShaCache::default();
        c.record("/workspace/f.rs", "aaaaaaaa");
        c.forget("/workspace/f.rs");
        assert_eq!(c.get("/workspace/f.rs"), None);
    }

    #[test]
    fn a_non_mutating_edit_refusal_preserves_the_observed_sha() {
        let path = "/workspace/f.rs";
        let mut c = ShaCache::default();
        c.record(path, "0123456789abcdef");

        assert!(reconcile_failed_edit_sha(
            &mut c,
            path,
            "0123456789abcdef",
            Some("01234567")
        ));
        assert_eq!(c.get(path), Some("01234567"));
    }

    #[test]
    fn a_failed_edit_with_a_different_sha_forces_a_re_read() {
        let path = "/workspace/f.rs";
        let mut c = ShaCache::default();
        c.record(path, "aaaaaaaa");

        assert!(!reconcile_failed_edit_sha(
            &mut c,
            path,
            "aaaaaaaa",
            Some("bbbbbbbb")
        ));
        assert_eq!(c.get(path), None);
    }

    #[test]
    fn a_failed_edit_without_a_sha_forces_a_re_read() {
        let path = "/workspace/f.rs";
        let mut c = ShaCache::default();
        c.record(path, "aaaaaaaa");

        assert!(!reconcile_failed_edit_sha(&mut c, path, "aaaaaaaa", None));
        assert_eq!(c.get(path), None);
    }

    #[test]
    fn edit_sha_comparison_accepts_only_a_valid_matching_prefix() {
        assert!(same_file_sha("0123456789abcdef", "01234567"));
        assert!(same_file_sha("ABCDEF0123456789", "abcdef01"));
        assert!(!same_file_sha("0123456789abcdef", "01234568"));
        assert!(!same_file_sha("0123456789abcdef", "not-a-sha"));
    }

    /// The exact string `66_a_result_is_quoted_from_scratch` asserts on.
    ///
    /// The exercise's whole point is the difference between citing a file and
    /// citing the previous call, so the label has to carry the path -- and the
    /// event the moulinette matches is `tool_call:` followed by this.
    #[test]
    fn the_label_names_the_file_a_citation_came_from() {
        assert_eq!(
            quote_label(&serde_json::json!({"path": "/scratch/digest.txt"})),
            "quote /scratch/digest.txt"
        );
        assert_eq!(
            quote_label(&serde_json::json!({
                "path": "/scratch/report.txt", "start_line": 3, "end_line": 9
            })),
            "quote /scratch/report.txt:3:9"
        );
    }

    /// No path means the previous tool call, and the label says so rather than
    /// being empty. An empty label is what this used to produce, and it made
    /// every `quote` call indistinguishable from every other in the event log.
    #[test]
    fn a_quote_without_a_path_is_still_visible_in_the_log() {
        for arguments in [
            serde_json::json!({}),
            serde_json::json!({"path": ""}),
            serde_json::json!({"path": "   "}),
            // The shape that produced the 14-byte file on conversation 15640:
            // only an `output`, so it captured whatever came just before.
            serde_json::json!({"output": "/scratch/bags_info.txt"}),
        ] {
            assert_eq!(quote_label(&arguments), "quote previous", "{arguments}");
        }
    }

    /// A line range given on one side only still reads as a range, because
    /// `quote` itself treats a missing bound as the end of the file.
    #[test]
    fn a_half_open_range_is_not_mistaken_for_a_whole_file() {
        assert_eq!(
            quote_label(&serde_json::json!({"path": "/scratch/a", "start_line": 5})),
            "quote /scratch/a:5:0"
        );
        assert_eq!(
            quote_label(&serde_json::json!({"path": "/scratch/a", "end_line": 5})),
            "quote /scratch/a:0:5"
        );
    }

    /// The failure of 2026-09-20, hours after `quote` shipped: the tool
    /// description carried an example handle, an agent copied it into its
    /// reply without ever calling the tool, and the user received the literal
    /// token `[[quote:1]]` as if it were evidence.
    #[test]
    fn a_handle_that_was_never_issued_is_struck() {
        let out = splice_quotes("[[quote:1]]", &[]);
        assert!(!out.contains("[[quote:1]]"), "{out}");
        assert!(out.contains("jamais capturée"), "{out}");
    }

    #[test]
    fn a_stray_handle_beside_a_real_one_is_struck() {
        let out = splice_quotes("vrai [[quote:1]] faux [[quote:9]]", &[q(1, "x", "REEL")]);
        assert!(out.contains("REEL"), "{out}");
        assert!(!out.contains("[[quote:9]]"), "{out}");
        assert!(out.contains("jamais capturée"), "{out}");
    }

    /// Prose that merely starts like a handle is not ours to rewrite.
    #[test]
    fn text_that_only_looks_like_a_handle_survives() {
        for text in [
            "le format est [[quote:n]] dans la doc",
            "[[quote:]] vide",
            "[[quote:abc]] pas un nombre",
            "un [[crochet]] ordinaire",
        ] {
            let out = splice_quotes(text, &[]);
            assert_eq!(out, text, "rewrote prose: {text:?}");
        }
    }

    /// The substituted body can contain anything, including something that
    /// looks like a handle, and must not then be struck.
    #[test]
    fn a_captured_body_is_never_struck() {
        let out = splice_quotes("[[quote:1]]", &[q(1, "x", "le texte dit [[quote:7]]")]);
        assert!(out.contains("[[quote:7]]"), "{out}");
        assert!(!out.contains("jamais capturée"), "{out}");
    }

    #[test]
    fn a_placed_handle_becomes_the_captured_text() {
        let out = splice_quotes(
            "Le commit est celui-ci :\n\n[[quote:1]]\n\nVoilà.",
            &[q(1, "run_command", "abc1234 un message")],
        );
        assert!(out.contains("abc1234 un message"), "{out}");
        assert!(
            !out.contains("[[quote:1]]"),
            "the handle must be gone: {out}"
        );
        assert!(out.contains("```"), "quoted text is fenced: {out}");
    }

    /// A model that captures evidence and forgets to place it would otherwise
    /// answer with its support silently missing.
    #[test]
    fn an_unplaced_quote_is_appended_not_dropped() {
        let out = splice_quotes("Tout va bien.", &[q(1, "git log", "deadbeef")]);
        assert!(out.contains("deadbeef"), "{out}");
        assert!(
            out.contains("git log"),
            "the label says where it came from: {out}"
        );
    }

    #[test]
    fn several_quotes_each_land_where_they_were_placed() {
        let out = splice_quotes(
            "avant [[quote:1]] milieu [[quote:2]] après",
            &[q(1, "a", "PREMIER"), q(2, "b", "SECOND")],
        );
        let first = out.find("PREMIER").unwrap();
        let second = out.find("SECOND").unwrap();
        assert!(
            first < second,
            "order is the reply's, not the capture's: {out}"
        );
    }

    #[test]
    fn a_reply_without_quotes_is_untouched() {
        assert_eq!(splice_quotes("rien à citer", &[]), "rien à citer");
    }

    /// The handle is substituted, so the text it carries can contain anything
    /// — including something that looks like another handle.
    #[test]
    fn captured_text_is_not_re_scanned() {
        let out = splice_quotes("[[quote:1]]", &[q(1, "x", "littéralement [[quote:2]]")]);
        assert!(out.contains("[[quote:2]]"), "{out}");
    }

    #[test]
    fn a_line_range_cuts_the_capture() {
        let text = "un\ndeux\ntrois\nquatre";
        assert_eq!(quote_line_range(text, Some(2), Some(3)), "deux\ntrois");
        assert_eq!(quote_line_range(text, None, None), text);
        assert_eq!(quote_line_range(text, Some(3), None), "trois\nquatre");
        // Out of range asks for nothing rather than panicking.
        assert_eq!(quote_line_range(text, Some(9), Some(12)), "");
        // A zero start is treated as the first line, not as an underflow.
        assert_eq!(quote_line_range(text, Some(0), Some(1)), "un");
    }

    /// `git -C <dir>` needs the directory to exist, and these two are the
    /// subcommands whose job is that it does not.
    #[test]
    fn init_and_clone_are_not_pinned_to_a_directory() {
        assert!(git_creates_its_target(&argv(&["init"])));
        assert!(git_creates_its_target(&argv(&[
            "init",
            "/workspace/myrepo"
        ])));
        assert!(git_creates_its_target(&argv(&[
            "clone",
            "git@forge.lan:owner/playground.git"
        ])));
        // Flags before the subcommand are git's own, not the subcommand's.
        assert!(git_creates_its_target(&argv(&[
            "-c",
            "init.defaultBranch=main",
            "init"
        ])));
    }

    /// The rule has to reach the command line, not just be right on its own.
    #[test]
    fn the_assembled_line_pins_only_what_should_be_pinned() {
        assert_eq!(
            binary_argv("git", "/workspace/myrepo", argv(&["init"])),
            argv(&["git", "init"]),
            "git init must not be pinned to a directory it is about to create"
        );
        assert_eq!(
            binary_argv("git", "/workspace/p", argv(&["status"])),
            argv(&["git", "-C", "/workspace/p", "status"])
        );
        assert_eq!(
            binary_argv("cargo", "/workspace/p", argv(&["test"])),
            argv(&["cargo", "test"]),
            "only git is pinned"
        );
    }

    /// Everything else keeps the pin: an agent alternating projects forgets
    /// to carry `cwd`, and git then finds a repository from wherever the
    /// process happens to be.
    #[test]
    fn every_other_subcommand_keeps_its_pin() {
        for safe in [
            argv(&["status"]),
            argv(&["commit", "-m", "x"]),
            argv(&["log", "--oneline"]),
            argv(&[]),
        ] {
            assert!(!git_creates_its_target(&safe), "{safe:?}");
        }
        assert!(
            !git_creates_its_target(&argv(&["--work-tree=init", "status"])),
            "an attached flag value is not a bare subcommand"
        );
    }
}
