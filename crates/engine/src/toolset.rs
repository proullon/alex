//! Which tools an agent holds, and the schemas of the ones the loop runs itself.

use crate::*;

/// Resolve a tool set the way an agent row would, for tests.
pub fn tools_for_agent_for_test(tools: &str) -> Vec<Tool> {
    tools_for_agent(&store::Agent {
        id: 0,
        name: "test".to_string(),
        enabled: true,
        prompt: String::new(),
        model: Vec::new(),
        power_mode: "normal".to_string(),
        summary: String::new(),
        tools: store::AgentTool::parse_list(tools),
        completion_rule: store::CompletionRule::Replied,
        created_at: String::new(),
        image: String::new(),
    })
}

/// Build a concise display string for a tool result SSE event.
/// For file tools (read_file, edit_file, write_file, find_block), parse the
/// JSON result and show the sha.  For everything else, fall back to line count
/// or truncated error.
pub(crate) fn tool_result_display(tool_name: &str, exit_code: i32, result: &str) -> String {
    match tool_name {
        "read_file" | "edit_file" | "write_file" | "find_block" => {
            if let Ok(json) = serde_json::from_str::<serde_json::Value>(result) {
                let sha = json.get("sha256").and_then(|v| v.as_str()).unwrap_or("");
                let success = json
                    .get("success")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if success {
                    format!("ok sha={sha}")
                } else {
                    let err = json.get("error").and_then(|v| v.as_str()).unwrap_or("?");
                    let sha_part = if sha.is_empty() {
                        String::new()
                    } else {
                        format!(" sha={sha}")
                    };
                    format!("FAIL{sha_part}: {}", truncate_str(err, 150))
                }
            } else if exit_code != 0 {
                truncate_str(result, 200).to_string()
            } else {
                format!("{} lines", result.lines().count())
            }
        }
        _ => {
            if exit_code != 0 {
                truncate_str(result, 200).to_string()
            } else {
                format!("{} lines", result.lines().count())
            }
        }
    }
}

/// Build the run_command tool definition.
pub(crate) fn run_command_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "run_command".to_string(),
            description: "Execute a shell command in a persistent Linux workspace".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute"
                    }
                },
                "required": ["command"]
            }),
        },
    }
}

/// Explicitly end a delegated task after its work is complete.
/// State the task being worked on, and what will prove it done.
///
/// Two things at once, and the second is what makes the first get called.
///
/// **A check only proves something if it could have failed.** Observed on
/// pando, 2026-09-26: an agent fixing a Makefile emptied its Go rules --
/// `build:` no longer listed `build-go` -- and reported "Both make build and
/// make test pass with exit code 0". True, and worthless: they passed because
/// Go was never reached. Nothing after the fact tells that apart from success;
/// running the check at declaration time does, because green before anything
/// was touched means green proves nothing.
///
/// **And it refills the task budget.** The first version of this was
/// `declare_check`, which only constrained the agent later: it cost a turn,
/// returned nothing, and nothing punished skipping it. It was called once in
/// 43 completions on 2026-10-01. A tool whose only effect is to bind you is a
/// tool you skip. Here the agent that will not declare cannot continue, and
/// the one that does gets a fresh allowance in the same container and the same
/// conversation.
///
/// The shape is `JsonStep`, which the planner already emits -- one more
/// producer rather than one more mechanism. That matters: `agents.ollama_host`
/// is in this codebase's history as two mechanisms answering one question,
/// with the silent one winning.
///
/// `JsonStep` also carries `targets`, and this does not ask for them yet. The
/// field would cost about 120 characters of schema on every turn of every
/// agent that can finish, and nothing reads it until the declaration actually
/// becomes a step. Added when it is used, not before.
pub(crate) fn declare_task_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "declare_task".to_string(),
            description: "State what you are doing now and what will prove it done. Refills \
                          the task budget; required once it runs out."
                .to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "This task in one line."
                    },
                    "check": {
                        "type": "string",
                        "description": "A shell command to run, e.g. `cat /workspace/x`."
                    },
                    "expected_output": {
                        "type": "string",
                        "description": "Text its output must contain. Without it, the command must exit 0."
                    }
                },
                "required": ["title", "check"]
            }),
        },
    }
}

pub(crate) fn finish_task_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "finish_task".to_string(),
            description: "Declare the task complete. The daemon runs the check and rejects completion if it fails; omit it to reuse declare_task's.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "A concise final summary of the completed work"
                    },
                    "check_command": {
                        "type": "string",
                        "description": "A shell command. Optional once declare_task gave one."
                    },
                    "expected_output": {
                        "type": "string",
                        "description": "Text its output must contain. Without it, the command must exit 0."
                    }
                },
                "required": ["summary"]
            }),
        },
    }
}

/// A tool that executes a program, recognised by its signature rather than by
/// a list: the `AgentTool::binary()` enum already omits `mkdir`, and a second
/// list would drift the same way.
pub(crate) fn is_binary_tool(tool: &Tool) -> bool {
    tool.function
        .parameters
        .get("properties")
        .and_then(|p| p.get("args"))
        .and_then(|a| a.get("type"))
        .and_then(|t| t.as_str())
        == Some("array")
}

/// The skill a failed tool result is asking for, if any.
///
/// Reading the failure instead of waiting for the agent to think of the
/// lookup. v71 moved `mkdir` and `chmod` behind `scaffold` and `unix`, and
/// the 2026-09-26 02h12 run answered what that costs: `skill_lookup` was
/// called zero times in 273 tool calls, `mkdir` once, and three exercises
/// died on `can't cd to /workspace/mathlib` — a directory nobody could
/// create. A capability needed on nearly every task cannot depend on a
/// reflex the agents do not have.
///
/// The strings are the container's own, not a model's prose, which is why
/// matching on them is sound here: `/bin/sh` and the file tools produce them
/// verbatim and this daemon owns both.
pub(crate) fn skill_for_failure(result: &str, exit_code: i32) -> Option<&'static str> {
    if exit_code == 0 {
        return None;
    }
    const MISSING_PATH: [&str; 3] = [
        "No such file or directory",
        "can't cd to",
        "cannot create directory",
    ];
    MISSING_PATH
        .iter()
        .any(|needle| result.contains(needle))
        .then_some("unix")
}

pub(crate) fn sync_loaded_skill_tools(
    tools: &mut Vec<Tool>,
    configured_tools: &[String],
    session: &skills::Session,
) {
    let requested = session.tools().collect::<Vec<_>>();
    tools.retain(|tool| {
        configured_tools.contains(&tool.function.name)
            || !skills::LOADABLE_TOOLS.contains(&tool.function.name.as_str())
            || requested.contains(&tool.function.name.as_str())
    });
    for name in requested {
        if tools.iter().any(|tool| tool.function.name == name) {
            continue;
        }
        // Session already rejected names outside LOADABLE_TOOLS. Resolve once
        // more through the canonical registry so activation cannot introduce a
        // schema that the execution loop does not know.
        if let Some(tool) = tool_by_name(name) {
            tools.push(tool);
        }
    }
}

/// The `output` parameter, added to every redirectable tool's schema.
///
/// Written once and injected, rather than copied into a dozen schemas: a
/// parameter described differently in two places is one the model will use
/// differently in two places.
pub(crate) fn output_parameter() -> serde_json::Value {
    // Built from SCRATCH_ROOT rather than spelling the path, because this
    // description said `/alex/` for as long as v90 had been calling it
    // `/scratch/`. v90 renamed it with a SQL REPLACE over `agents.prompt`,
    // which cannot reach a string compiled into the daemon -- so the schema
    // kept advertising a path `is_scratch_path` rejects. Measured on
    // conversation 15630, 2026-10-10: `veilleur` passed
    // `output=/alex/state`, got exit 1, and retried with `/scratch/state`.
    // One wasted call on every redirect any agent had ever made.
    serde_json::json!({
        "type": "string",
        "description": format!(
            "Optional {SCRATCH_ROOT} path: write the result there, return only a receipt."
        )
    })
}

/// Add `output` to a tool's parameter schema.
pub(crate) fn with_output_parameter(mut tool: Tool) -> Tool {
    if let Some(properties) = tool
        .function
        .parameters
        .get_mut("properties")
        .and_then(serde_json::Value::as_object_mut)
    {
        properties.insert("output".to_string(), output_parameter());
    }
    tool
}

/// Every tool the coding loop can expose, by the name used in `agents.tools`.
///
/// One list, so a name that resolves here is guaranteed to have a definition and
/// the two agent loops cannot drift apart.
pub(crate) fn tool_by_name(name: &str) -> Option<Tool> {
    let tool = tool_definition(name)?;
    Some(if REDIRECTABLE_TOOLS.contains(&name) {
        with_output_parameter(tool)
    } else {
        tool
    })
}

pub(crate) fn tool_definition(name: &str) -> Option<Tool> {
    if let Some(tool) = tools::find(name) {
        return Some(tool.definition());
    }
    Some(match name {
        "run_command" => run_command_tool(),
        "finish_task" => finish_task_tool(),
        "write_file" => write_file_tool(),
        "edit_file" => edit_file_tool(),
        "read_file" => read_file_tool(),
        "find_block" => find_block_tool(),
        "skill_lookup" | "skill_load" => skills::tool(name),
        "conversation_task" => conversation_task_tool(),
        "question" => question_tool(),
        "alexd_api" => selfapi::alexd_api_tool(),
        "quote" => quote_tool(),
        "cd" => cd_tool(),
        "cargo" | "python3" | "ls" | "mkdir" | "chmod" | "go" | "gradle" | "git" | "tea"
        | "make" => binary_tool(name),
        _ => return None,
    })
}

/// Names accepted in `agents.tools` beyond the default set.
///
/// Resolve an agent's configured tool set.
///
/// What an agent *can do* is what makes it a kind — more than its prompt or its
/// model. It also relieves a measured problem: qwen3-coder starts emitting
/// `<function=...>` as text once the tool count passes roughly five
/// (ollama#11621); explicit subsets remain useful as capabilities grow.
///
/// The list is exact and always explicit. It used to be a comma-separated
/// string where `NULL` meant "all of them", so an agent with no tools and an
/// agent whose tools had never been set were two different kinds of nothing —
/// and reading the column told you which only if you knew the convention.
/// `AgentTool` made the vocabulary closed and v26 wrote every set out, so an
/// empty list is now a complete answer.
pub(crate) fn tools_for_agent(agent: &store::Agent) -> Vec<Tool> {
    // Resolved without the `output` parameter first, only to ask whether this
    // agent can read a file back. The prompt is not the only thing that has to
    // agree: leaving `output` in the schema of an agent with no reader is an
    // invitation the model accepts, prompt or no prompt -- which is exactly
    // what `veilleur` did on conversation 15630. See `has_scratch_reader`.
    let plain: Vec<Tool> = agent
        .tools
        .iter()
        .filter_map(|t| tool_definition(t.as_str()))
        .collect();
    let mut tools: Vec<Tool> = if has_scratch_reader(&plain) {
        plain
            .into_iter()
            .map(|tool| {
                if REDIRECTABLE_TOOLS.contains(&tool.function.name.as_str()) {
                    with_output_parameter(tool)
                } else {
                    tool
                }
            })
            .collect()
    } else {
        plain
    };
    // Granted with `finish_task` rather than stored in `agents.tools`: it is
    // not a capability an operator chooses, it is the other half of finishing.
    // A row cannot hold one without the other, so a migration would only be a
    // chance for the two to drift apart.
    if tools.iter().any(|t| t.function.name == "finish_task") {
        tools.push(declare_task_tool());
    }
    // 2026-10-11: both halves of task declaration are withheld from every
    // agent loop, on the user's call — they do not work.
    //
    // After the push rather than instead of it, so this catches `declare_task`
    // however it got in: it is granted here off `finish_task` rather than from
    // `agents.tools`, and a second source would otherwise slip past.
    //
    // Withheld here rather than taken out of the rows, because this is meant to
    // be reversible. Turning them back on is deleting these two lines; doing it
    // by migration would need a second migration to undo, and the rows would
    // have drifted from the code in between.
    const WITHHELD: [&str; 2] = ["declare_task", "finish_task"];
    tools.retain(|t| !WITHHELD.contains(&t.function.name.as_str()));
    tools
}

/// Tools that actually need the Docker container. The rest -- continuity, the
/// vault -- run in the daemon.
///
/// Before per-agent tool sets every agent was a coding agent, so the loop could
/// start a container unconditionally. An agent whose whole tool set is
/// daemon-side would otherwise pay a container create and a per-conversation
/// volume for nothing.
/// Whether this tool set needs the conversation's container.
///
/// Derived from `AgentTool::runs_in_container` rather than from a second list
/// of names. There used to be three lists — the default set, the extra set and
/// the container set — all spelling the same strings, and a rename had to hit
/// every one of them or a tool silently changed category.
pub(crate) fn needs_container(tools: &[Tool]) -> bool {
    tools
        .iter()
        .any(|t| store::AgentTool::parse(&t.function.name).is_some_and(|a| a.runs_in_container()))
}

pub(crate) fn quote_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "quote".to_string(),
            // No example handle here, deliberately. The first version showed
            // one, and an agent copied it straight into its reply without ever
            // calling the tool — shipping a token that looked like evidence and
            // stood for nothing. A tool whose point is that the model cannot
            // produce the evidence must not hand it a forgeable token.
            description: "Capture output verbatim and place it in your answer. With no argument \
                 it captures your previous tool call's result; with `path`, a file, optionally \
                 between start_line and end_line.\n\nIt returns a handle, not the text. Copy that \
                 handle into your reply where the evidence belongs and the exact bytes are \
                 substituted there. A handle you were not given is struck from your answer. \
                 Quote rather than retype any output, file, log line or hash.\n\nThe two paths go opposite ways and are easy to swap: `path` is a file read FROM, `output` is a file written TO. Passing `output` saves the captured text there as well as returning the handle, which is how an agent with no file tools leaves its evidence on disk for someone else to read."
                .to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "A file to READ FROM: its contents become the citation. Omit to capture the previous tool call's output instead. This is not where the citation gets written -- that is `output`."
                    },
                    "start_line": {"type": "integer", "description": "1-based first line, with path"},
                    "end_line": {"type": "integer", "description": "1-based last line, with path"}
                }
            }),
        },
    }
}

/// One tool per binary: the program is the tool's name, the model gives only
/// arguments.
///
/// **A shell cannot be restricted to a binary, so this is not a shell.**
/// `run_command` takes a command line, and no inspection of a command line
/// holds: `sh -c "..."`, `env FOO=1 cargo`, `$(which cargo)`, backticks, `;`
/// and `&&` all get past a prefix check, and a check that looks like a rule
/// while being none is worse than no rule. Here there is nothing to inspect —
/// `argv[0]` comes from the tool that was called and the arguments are passed
/// to it without a shell, so no argument can become a command.
///
/// **It narrows which binary runs, not what that binary does.** `cargo test`
/// compiles and runs `build.rs`; `gradle` runs the build script. What an agent
/// holding `cargo` and no `run_command` cannot do is `rm -rf`, `curl | sh`, or
/// anything else that is not cargo.
/// How long a tool may run before the container kills it.
///
/// Per tool, because the spread is real: `ls` that takes thirty seconds is
/// wedged, while a first `cargo build` compiling every dependency of a fresh
/// workspace routinely needs several minutes. One number for both means
/// choosing which of the two to get wrong.
///
/// Getting it wrong on the build side is the expensive direction. A killed
/// command comes back as `exit code: -1` with a line of text, which a model
/// cannot tell from a compile error — so it reads a timeout as a bug and
/// "fixes" code that was never broken.
pub(crate) fn tool_timeout_secs(name: &str) -> u64 {
    match name {
        // Compiles from cold. Minutes, not seconds.
        "cargo" | "gradle" | "go" | "make" => 600,
        // Runs a test suite as often as a script.
        "python3" | "run_command" => 300,
        // Network, so slow for reasons that are not ours; bounded all the same.
        "git" | "tea" => 180,
        // Filesystem gestures. Thirty seconds of these is a wedge.
        _ => 30,
    }
}

pub(crate) fn binary_tool(name: &str) -> Tool {
    let (usage, example) = match name {
        "cargo" => (
            "Rust builds and tests. `--workspace --all-targets` on clippy: the short form skips test targets.",
            r#"["clippy", "--workspace", "--all-targets", "--", "-Dwarnings"]"#,
        ),
        "go" => ("Go builds, tests and vet.", r#"["test", "./..."]"#),
        "gradle" => (
            "Gradle tasks. Versions here are pinned on purpose; do not raise them.",
            r#"["assembleDebug"]"#,
        ),
        "python3" => (
            "Python scripts and tests. Prefer pytest when the project provides tests.",
            r#"["-m", "pytest", "tests"]"#,
        ),
        "ls" => (
            "List directory contents for workspace inspection.",
            r#"["-la", "/workspace"]"#,
        ),
        "mkdir" => (
            "Create directories in the workspace. Use -p for nested paths.",
            r#"["-p", "/workspace/project"]"#,
        ),
        "chmod" => (
            "Change file permissions in the workspace. Use [\"+x\", \"/workspace/script.sh\"] to make a script executable.",
            r#"["+x", "/workspace/script.sh"]"#,
        ),
        "tea" => (
            "The Gitea CLI: pull requests, issues, releases on server.",
            r#"["pr", "create", "--title", "feat: x"]"#,
        ),
        "make" => (
            "Project make targets. Read the Makefile before inventing one.",
            r#"["-C", "clients/android", "build"]"#,
        ),
        _ => (
            "Git, on a checkout you already have.",
            r#"["log", "-S", "needle", "--oneline"]"#,
        ),
    };
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: name.to_string(),
            // The no-shell rule used to be repeated in full here, once per
            // binary tool. `rustacean` carries seven of them and paid for
            // seven copies of the same paragraph in every inference. It is
            // stated once now, in `available_tools_prompt`, which already
            // knows the whole tool set; only the example stays per-tool,
            // because that part actually differs.
            // The example is the whole arguments object, not the array alone.
            // It read `Example args: ["test", ...]` until 0.35.36, and the model
            // copied that bare array in as the call's `arguments` -- which
            // Ollama's qwen3 parser rejects with a 500, "cannot unmarshal array
            // into Go struct field .arguments". On the run of 2026-10-16 that
            // was 19% of rustacean's calls and of pythoner's, the two agents
            // holding only these tools, against 0 to 5% for everyone else: 263
            // retried inferences, and a fallback to prose when they all failed.
            description: format!(
                "Run `{name}`. {usage} Example arguments: {{\"args\": {example}}}."
            ),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "One element per argument. Never a single string containing spaces."
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Absolute directory to run in. Default /workspace."
                    }
                },
                "required": ["args"]
            }),
        },
    }
}

/// Set the persistent working directory for subsequent binary tool calls.
/// This is an alias for the loop's `cwd`, not a shell command: it does not
/// execute a process and therefore works without exposing `run_command`.
pub(crate) fn cd_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "cd".to_string(),
            description: "Set the working directory used by subsequent binary tools. This is an alias for cwd, not a shell command. Use an absolute directory path.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "cwd": {"type": "string", "description": "Absolute directory to use for subsequent binary tool calls."}
                },
                "required": ["cwd"]
            }),
        },
    }
}

/// Build the write_file tool definition.
pub(crate) fn write_file_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "write_file".to_string(),
            description: "Create a new file or overwrite an existing file. For new files, just provide path and content. To overwrite an existing file, include if_sha (8-char hash from read_file).".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute file path (e.g. /workspace/hello.py)"
                    },
                    "content": {
                        "type": "string",
                        "description": "The full file content to write"
                    }
                },
                "required": ["path", "content"]
            }),
        },
    }
}

/// Build the edit_file tool definition.
pub(crate) fn edit_file_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "edit_file".to_string(),
            // Every rule the long version carried, once each. It stated the
            // insert idiom three times — here, under `end_line` and under
            // `allow_delete` — and spent four worked examples on arithmetic
            // the model does not get wrong. 13 tool schemas cost `command`
            // 2583 tokens on every inference, 60% of it prose like this, and
            // a floor that size is what stops 186 requests in 1294 from
            // fitting a smaller window.
            description: "Replace, insert or delete lines in an existing file. \
                 Take start_line and end_line from find_block or read_file. \
                 To insert without replacing, set end_line = start_line - 1; to append, \
                 start_line = last_line + 1 and end_line = last_line. \
                 Removing more than 3 lines net needs allow_delete=true."
                .to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to a file or a directory"
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "First line of the range, 1-based inclusive."
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Last line of the range, 1-based inclusive."
                    },
                    "new_content": {
                        "type": "string",
                        "description": "Replacement text; empty string deletes the range."
                    },
                    "allow_delete": {
                        "type": "boolean",
                        "description": "Set only to remove more than 3 lines net."
                    }
                },
                // No `if_sha` in the schema at all. The daemon fills it from
                // its own cache and filters anything the model sends, so the
                // parameter was never the model's to supply — and exposing it
                // is what invited 102 calls carrying the literal string
                // `<8-char sha>` copied out of its own description. The
                // handler still reads the field defensively; nothing sends it.
                "required": ["path", "start_line", "end_line", "new_content"]
            }),
        },
    }
}

/// Build the read_file tool definition.
pub(crate) fn read_file_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "read_file".to_string(),
            // The cap is stated as the number it actually is. It said "2000
            // characters" long after the limit became a fifth of the live
            // window — 34952 at a 65536 cap — so the model was told a figure
            // seventeen times too small and split its reads for nothing. A
            // limit written into a prompt has to be read from the same place
            // the limit is enforced, or it goes stale silently.
            description: format!(
                "Read a file and return its content with line numbers and an 8-char sha. \
                 Use this instead of shell commands for file inspection. Output is capped at {} characters \
                 — use line_begin/line_end or find_block for larger files.",
                llm::read_file_max_chars()
            ),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute file path (e.g. /workspace/src/main.rs)"
                    },
                    "line_begin": {
                        "type": "integer",
                        "description": "First line to return (1-based, default: 1)"
                    },
                    "line_end": {
                        "type": "integer",
                        "description": "Last line to return (inclusive, default: end of file)"
                    }
                },
                "required": ["path"]
            }),
        },
    }
}

/// Build the find_block tool definition.
pub(crate) fn find_block_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "find_block".to_string(),
            description: "Find a query and return the enclosing block (function, class, struct, object) with line numbers and sha ready for edit_file. path may be a directory: searched recursively, one block per matching file.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute file path (e.g. /workspace/src/main.rs)"
                    },
                    "query": {
                        "type": "string",
                        "description": "Text to search for in the file (substring match)"
                    },
                    "occurrence": {
                        "type": "integer",
                        "description": "0-based index of which match to use when query appears multiple times (default: 0)"
                    },
                    "max_lines": {
                        "type": "integer",
                        "description": "Maximum lines to return (default: 120)"
                    },
                    "glob": {
                        "type": "string",
                        "description": "Name filter for a directory search, e.g. *.rs"
                    }
                },
                "required": ["path", "query"]
            }),
        },
    }
}

/// Build the continuity task tracker tool definition.
/// Tasks the conversation owes, as opposed to the one an agent is proving.
///
/// `declare_task` is a promise of proof: one agent, one turn, replayed into
/// its own prompt. This is the other half — a unit of work put on the
/// conversation for somebody to pick up, which outlives the loop that wrote it
/// and is read by every agent that starts afterwards.
///
/// Granted to the agents that hand work out rather than do it, so that the
/// list stays a list of intentions and not a transcript of everything that
/// happened.
/// Asking, as its own tool.
///
/// A question lands in `conversation_tasks` with `kind = 'question'`, so the
/// ids are shared and `conversation_task`'s `after` can order a plan behind an
/// answer. The tool is separate anyway: `conversation_task`'s description is
/// already around fifteen hundred words, and a seventh action on it would be
/// read by a 9B model that already mixes up the six it has.
///
/// Deliberately two actions and nothing else. No list -- `conversation_task
/// list` already prints every row, questions included -- and no close: a
/// question ends by being answered or by being dropped as a task.
pub(crate) fn question_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "question".to_string(),
            description: "Ask somebody in this conversation, or answer what you were asked.                  Always pass `action`.\n\n                 ask: put a question to one participant. Give `to` (an agent name, or the                  human's) and `text`. That participant is addressed and answers next. Use it                  before deciding anything you would otherwise assume: whether the work is                  already done, which path is meant, which of two readings applies.\n\n                 answer: reply to question `id` with `answer`. The one who asked is addressed                  and continues, and anything waiting on the question starts.\n\n                 A question is on the task list like everything else, so                  `conversation_task list` shows it and `after` can hold work behind it."
                .to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["ask", "answer"],
                        "description": "Required. ask needs to and text; answer needs id and the answer in `answer` or `text`, either name works."
                    },
                    "id": {
                        "type": "integer",
                        "description": "The question being answered, as the task list prints it (for answer)"
                    },
                    "to": {
                        "type": "string",
                        "description": "Who is being asked: one agent name, or the human's handle (for ask)"
                    },
                    "text": {
                        "type": "string",
                        "description": "The question, in one or two lines. Ask one thing (for ask)"
                    },
                    "answer": {
                        "type": "string",
                        "description": "The answer, in your own words (for answer)"
                    }
                },
                "required": ["action"]
            }),
        },
    }
}

pub(crate) fn conversation_task_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "conversation_task".to_string(),
            description: "The task list this conversation carries. Every agent that starts reads it, and the clients display it. Always pass `action`.\n\nlist: every task with its id, status, who asked and who owes.\nadd: put a task on the conversation. Prove it with `check_tool` and `check_args` — one string, tool then colon then its argument: check is read_file:/workspace/chain.txt, or cargo:test, or python3:-m pytest. Never a shell line — no pipes, no redirection, no &&. A read_file check also needs expected_output, the text the file must contain: without it it passes as soon as the file exists, which is usually before your step has done anything. The daemon runs it and closes the task on its own. Give `title`, and `assign_to` when a particular agent should do it — that agent is addressed and answers next, so adding with `assign_to` delegates in one call.\nBreak the work into several small tasks rather than one large one. A task should be one thing an agent can finish and prove in one go: read this file, add that function, make this test pass. One task covering the whole request can only be done or not done, tells you nothing while it is running, and leaves an agent that got half of it done with nothing to show. Three tasks that each close on their own check are worth more than one that closes on all of them. The check is the only thing that closes a task: the daemon runs it every turn and closes the task itself, and there is no way to declare a task done. A task with no check stays open for ever, so give it one — or `drop` it when the work is no longer wanted.\nassign: hand task `id` to `assign_to`. This addresses that agent — it joins the conversation and answers next, exactly as an @mention would. Assigning is how you delegate.\ndrop: mark task `id` abandoned, for work that is no longer wanted.\n\nOrder the work with `after`: a task that waits is not announced to its agent until the ones it waits for are done, and then it is, without you doing anything. Put the whole plan down in one go and let it run — two searches that do not wait for each other, a spec that waits for both, an implementation that waits for the spec.\n\nThis is not the continuity tracker: nothing here leaves the conversation.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "add", "assign", "drop"],
                        "description": "Required. add needs title; assign/drop need id."
                    },
                    "id": {
                        "type": "integer",
                        "description": "Task id as `list` prints it (for assign, drop)"
                    },
                    "title": {
                        "type": "string",
                        "description": "What is to be done, in one line (for add)"
                    },
                    "check": {
                        "type": "string",
                        "description": "What proves this task, as one string: the tool, a colon, its argument. read_file:/workspace/chain.txt — cargo:test — python3:-m pytest — vault_read:notes/x.md. Never a shell line: no pipes, no redirection, no &&. Also called:web_search, which passes when the agent used that tool — the one check for work that leaves no file, like a search or a reading. called:web_fetch 2 asks for at least twice. This is the simplest form and the one to use. With a reader like read_file, also give expected_output — otherwise the check passes the moment the file exists."
                    },
                    "check_tool": {
                        "type": "string",
                        "description": "Tool that proves the task — always give it when you give check_args. One of: read_file, ls, find_block, cargo, python3, go, gradle, git, make, vault_search, vault_read, web_fetch. To prove a file holds a line, check_tool is read_file and check_args is a path; to prove a test suite passes, check_tool is cargo and check_args is args with one element per argument. The daemon runs it and closes the task when it passes."
                    },
                    "check_args": {
                        "type": "object",
                        "description": "Arguments for check_tool, as that tool takes them — {\"path\": \"/workspace/x.rs\"} for read_file, {\"args\": [\"test\"]} for cargo."
                    },
                    "expected_output": {
                        "type": "string",
                        "description": "Text the check must print, when the exit code is not the verdict (for add)"
                    },
                    "assign_to": {
                        "type": "string",
                        "description": "Agent name that should do it (for add and assign)"
                    },
                    "after": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Task ids this one waits for (for add). It stays silent until they are done, then its agent is told automatically."
                    }
                },
                "required": ["action"]
            }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    #[test]
    fn task_declaration_is_withheld_from_every_loop() {
        // 2026-10-11, on the user's call: they do not work. The assertion is on
        // the list the model is actually offered, because that is the only
        // thing that decides what it can call.
        let offered = tools_for_agent_for_test("run_command,write_file,read_file,finish_task");
        let names: Vec<&str> = offered.iter().map(|t| t.function.name.as_str()).collect();
        assert!(!names.contains(&"finish_task"), "{names:?}");
        // The one that is easy to miss: `declare_task` is not in any row, it is
        // pushed here off `finish_task`. Dropping the row's tool alone would
        // have left this one behind.
        assert!(!names.contains(&"declare_task"), "{names:?}");
        // And nothing else was taken away with them.
        assert!(names.contains(&"run_command") && names.contains(&"write_file"));
    }

    #[test]
    fn a_vault_only_agent_needs_no_container() {
        let t = tools_for_agent(&agent_with_tools("vault_search,vault_read,vault_list"));
        assert_eq!(t.len(), 3);
        assert!(!needs_container(&t));
    }

    /// The web agent is the second daemon-side kind after the vault one, and
    /// the whole point of it: an agent that reads text written by strangers
    /// must have no shell for that text to talk it into using.
    #[test]
    fn a_web_only_agent_needs_no_container() {
        let t = tools_for_agent(&agent_with_tools("web_search,web_fetch,quote"));
        assert_eq!(t.len(), 3);
        assert!(!needs_container(&t));
    }

    #[test]
    fn any_container_tool_requires_the_container() {
        for set in ["run_command", "read_file", "vault_search,run_command"] {
            let t = tools_for_agent(&agent_with_tools(set));
            assert!(needs_container(&t), "{set} should need a container");
        }
    }

    #[test]
    fn the_coding_set_needs_a_container() {
        // Written out rather than implied: there is no longer an "unset means
        // all of them" state for this test to lean on.
        let coding = store::AgentTool::join(&store::AgentTool::CODING);
        assert!(needs_container(&tools_for_agent(&agent_with_tools(
            &coding
        ))));
    }

    #[test]
    fn an_agent_with_no_tools_needs_no_container() {
        // And this is now a state that can be expressed at all: it used to be
        // indistinguishable from "tools never set", which meant the opposite.
        assert!(!needs_container(&tools_for_agent(&agent_with_tools(""))));
    }

    #[test]
    fn continuity_alone_needs_no_container() {
        // It is a daemon-side HTTP call, like the vault.
        assert!(!needs_container(&tools_for_agent(&agent_with_tools(
            "continuity"
        ))));
    }

    /// The bug conversation 15630 found, pinned from both ends.
    ///
    /// `veilleur` holds `alexd_api, logs, infra_report, service_status, quote`
    /// and cannot open a file. It was offered `output` anyway, took it, and
    /// then spent two whole iterations calling `read_file` and `find_block` --
    /// four calls, every one exit -1. The receipt had told it to.
    ///
    /// Both ends matter. Removing only the prompt leaves `output` in the
    /// schema, and a model reads the schema; removing only the parameter
    /// leaves a prompt describing a parameter that is not there.
    #[test]
    fn an_agent_that_cannot_read_a_file_is_never_offered_output() {
        let blind = tools_for_agent(&agent_with_tools(
            "alexd_api,logs,infra_report,service_status,quote",
        ));
        for tool in &blind {
            assert!(
                tool.function.parameters["properties"]
                    .get("output")
                    .is_none(),
                "{} must not take output: {}",
                tool.function.name,
                tool.function.parameters
            );
        }
        assert_eq!(output_redirect_prompt(&blind), "");

        // The agents that were already broken before `logs` existed, for the
        // same reason: `quote` and `vault_search` are redirectable too.
        for set in [
            "web_search,web_fetch,quote",
            "vault_search,vault_list,vault_read,quote",
            "gpu_status,infra_report,service_status,quote",
        ] {
            let tools = tools_for_agent(&agent_with_tools(set));
            assert_eq!(output_redirect_prompt(&tools), "", "{set}");
        }
    }

    /// No instruction may name a scratch path the daemon would refuse.
    ///
    /// `is_scratch_path` accepts only `SCRATCH_ROOT`, and three strings in this
    /// file said `/alex/` instead -- the `output` parameter's description and
    /// two lines of the hardcoded coding prompt. v90 renamed the directory with
    /// a SQL REPLACE over `agents.prompt`, which reaches rows and not code, so
    /// nothing flagged them. On conversation 15630 `veilleur` did exactly what
    /// the schema told it to and got exit 1.
    #[test]
    fn nothing_tells_an_agent_to_write_to_the_old_scratch_path() {
        let described = output_parameter()["description"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(described.contains(SCRATCH_ROOT), "{described}");
        assert!(!described.contains("/alex/"), "{described}");

        // Every path the prompts hand out must be one the guard accepts, asked
        // through `redirect_target` itself rather than re-deriving the rule.
        let accepts = |path: &str| {
            matches!(
                tools::redirect::target("logs", &serde_json::json!({ "output": path })),
                Some(Ok(_))
            )
        };
        for candidate in [
            format!("{SCRATCH_ROOT}state"),
            format!("{SCRATCH_ROOT}analysis.md"),
        ] {
            assert!(
                accepts(&candidate),
                "{candidate} is advertised but would be refused"
            );
        }
        assert!(
            !accepts("/alex/state"),
            "the old path must stay refused -- if this ever passes, both \
             spellings have become valid and the drift is invisible again"
        );
    }

    /// The other side of it: an agent that CAN read a file keeps the whole
    /// mechanism, including through a shell rather than `read_file`. That is
    /// why `gardien` and `intendant` were never caught by the bug above --
    /// `run_command` can `cat` the file.
    #[test]
    fn an_agent_that_can_read_a_file_keeps_the_redirection() {
        for set in [
            "sql_query,write_file,read_file,quote",
            "logs,service_status,read_file,find_block,quote",
            "continuity,run_command,quote",
        ] {
            let tools = tools_for_agent(&agent_with_tools(set));
            assert!(
                !output_redirect_prompt(&tools).is_empty(),
                "{set} should still be taught redirection"
            );
            let redirectable: Vec<&Tool> = tools
                .iter()
                .filter(|t| REDIRECTABLE_TOOLS.contains(&t.function.name.as_str()))
                .collect();
            assert!(!redirectable.is_empty(), "{set}");
            for tool in redirectable {
                assert!(
                    tool.function.parameters["properties"]
                        .get("output")
                        .is_some(),
                    "{} lost its output parameter in {set}",
                    tool.function.name
                );
            }
        }
    }

    #[test]
    fn the_coding_set_resolves_to_every_default_tool() {
        // It used to be what `NULL` meant. Now `AgentTool::CODING` says it, and
        // this guards the two lists against drifting apart.
        let coding = store::AgentTool::join(&store::AgentTool::CODING);
        let t = tools_for_agent(&agent_with_tools(&coding));
        let mut expected: Vec<&str> = store::AgentTool::CODING
            .iter()
            .map(|a| a.as_str())
            .collect();
        // `finish_task` is in `AgentTool::CODING` and `declare_task` comes with
        // it, and both are withheld from every loop since 2026-10-11. So the
        // offered list is the coding set minus the one the row carries.
        expected.retain(|name| *name != "finish_task");
        assert_eq!(names(&t), expected);
    }

    /// A binary tool's example is the arguments object, and it parses as one.
    ///
    /// It showed the bare array, and the model copied it in as `arguments`:
    /// 19% of rustacean's and pythoner's calls on 2026-10-16 came back as a
    /// 500 from Ollama's parser, "cannot unmarshal array into Go struct field
    /// .arguments".
    #[test]
    fn a_binary_tool_example_is_the_whole_arguments_object() {
        for name in ["cargo", "python3", "go", "gradle", "git", "make", "tea"] {
            let description = binary_tool(name).function.description;
            let example = description
                .split_once("Example arguments: ")
                .map(|(_, rest)| rest.trim_end_matches('.'))
                .unwrap_or_else(|| panic!("{name} has no example: {description}"));
            let parsed: serde_json::Value = serde_json::from_str(example)
                .unwrap_or_else(|e| panic!("{name}'s example is not JSON ({e}): {example}"));
            assert!(
                parsed.is_object() && parsed["args"].is_array(),
                "{name}'s example is not {{\"args\": [...]}}: {example}"
            );
        }
    }

    /// `finish_task` no longer insists on a check of its own.
    ///
    /// The agent has already said what would prove this task. Asking again is
    /// an opportunity to get it wrong, not a second verification — and the
    /// declaration/proof pair only means something if it is the same command.
    /// On 2026-10-01, with both required, `finish_task` was refused 47% of the
    /// time against 23% before `declare_task` existed, on empty checks,
    /// blind pipelines and one tool call written as a shell command.
    #[test]
    fn finish_task_may_inherit_the_declared_check() {
        let schema = finish_task_tool().function.parameters;
        let required: Vec<&str> = schema["required"]
            .as_array()
            .expect("required")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(required, vec!["summary"], "the check is now optional");
        assert!(
            schema["properties"]["check_command"]["description"]
                .as_str()
                .expect("description")
                .contains("declare_task"),
            "it has to say where the default comes from"
        );
    }

    /// `declare_task` still follows `finish_task`, and both are then withheld.
    ///
    /// The pairing is not gone, it is overridden: 2026-10-11 withholds the two
    /// from every loop because they do not work. The relation is asserted on
    /// the row rather than on the offered list, which is the only place it is
    /// still observable -- and it has to stay observable, because the day the
    /// withholding is lifted is the day it matters again.
    #[test]
    fn declare_task_follows_finish_task() {
        let offered = names(&tools_for_agent(&agent_with_tools("read_file,finish_task")));
        assert!(!offered.iter().any(|n| n == "declare_task"), "{offered:?}");
        assert!(!offered.iter().any(|n| n == "finish_task"), "{offered:?}");
        // The pairing itself: `declare_task` is in no agent's row, so if the
        // withholding is ever lifted it can only arrive with `finish_task`.
        assert!(
            !store::AgentTool::ALL
                .iter()
                .any(|t| t.as_str() == "declare_task"),
            "declare_task became a row-level tool; the pairing above is no longer what grants it"
        );
    }

    #[test]
    fn a_configured_set_is_honoured_in_order() {
        let t = tools_for_agent(&agent_with_tools("run_command,read_file"));
        assert_eq!(names(&t), vec!["run_command", "read_file"]);
    }

    #[test]
    fn loading_a_skill_adds_its_tool_and_updates_the_prompt_inventory() {
        let mut tools = tools_for_agent(&agent_with_tools("skill_lookup,skill_load"));
        let mut session = skills::Session::new(2048);
        let (_, code) = session.accept_for_test(serde_json::json!({
            "success": true,
            "name": "continuity",
            "path": "/skills/continuity/SKILL.md",
            "base_dir": "/skills/continuity",
            "sha256": "version-1",
            "content": "Use the structured tool.",
            "tools": ["continuity"]
        }));
        assert_eq!(code, 0);

        let configured_tools = names(&tools);
        sync_loaded_skill_tools(&mut tools, &configured_tools, &session);
        assert_eq!(
            names(&tools),
            vec!["skill_lookup", "skill_load", "continuity"]
        );
        let prompt = skill_aware_system_prompt("Base", &tools, &session);
        assert!(prompt.contains("skill_load, continuity"));
        assert!(prompt.contains("Use the structured tool."));

        sync_loaded_skill_tools(&mut tools, &configured_tools, &session);
        assert_eq!(
            names(&tools)
                .iter()
                .filter(|name| *name == "continuity")
                .count(),
            1
        );

        let (_, code) = session.accept_for_test(serde_json::json!({
            "success": true,
            "name": "continuity",
            "path": "/skills/continuity/SKILL.md",
            "base_dir": "/skills/continuity",
            "sha256": "version-2",
            "content": "Instructions only.",
            "tools": []
        }));
        assert_eq!(code, 0);
        sync_loaded_skill_tools(&mut tools, &configured_tools, &session);
        assert_eq!(names(&tools), vec!["skill_lookup", "skill_load"]);
    }

    #[test]
    fn whitespace_and_empty_entries_are_tolerated() {
        // Hand-edited SQLite rows will have spaces in them.
        let t = tools_for_agent(&agent_with_tools(" run_command , , read_file "));
        assert_eq!(names(&t), vec!["run_command", "read_file"]);
    }

    #[test]
    fn empty_string_means_no_tools() {
        // The only way to say "no tools" — and now the only meaning an empty
        // list can have, since there is no NULL to mean the opposite.
        assert!(tools_for_agent(&agent_with_tools("")).is_empty());
    }

    #[test]
    fn an_unknown_name_is_skipped_not_fatal() {
        // One typo must not cost the agent every other tool.
        let t = tools_for_agent(&agent_with_tools("run_command,run_comand,read_file"));
        assert_eq!(names(&t), vec!["run_command", "read_file"]);
    }

    #[test]
    fn every_tool_name_resolves() {
        // Guards the enum against a variant with no definition behind it —
        // `AgentTool` is the vocabulary, `tool_by_name` is what turns a word
        // into something the model can call, and a gap between them would be a
        // tool an agent can be granted and never use.
        for t in store::AgentTool::ALL {
            assert!(
                tool_by_name(t.as_str()).is_some(),
                "{} has no definition",
                t.as_str()
            );
        }
        assert!(tool_by_name("nonexistent").is_none());
    }

    #[test]
    fn the_proposed_sets_stay_under_the_xml_threshold() {
        // qwen3-coder emits <function=...> as text past roughly five tools
        // (ollama#11621), which is why per-agent sets exist at all. The default
        // set is over that line on purpose -- it is what we are moving away
        // from -- but any set we configure should be under it.
        for set in [
            "run_command,write_file,edit_file,read_file",
            "run_command,read_file",
        ] {
            let t = tools_for_agent(&agent_with_tools(set));
            assert!(t.len() <= 4, "{set} exposes {} tools", t.len());
        }
    }

    /// The summary is required; the check is not, since 2026-10-01.
    ///
    /// This used to pin both, and the word "read-only" in the description with
    /// them. That word named a rule nothing enforced -- `cargo test` and
    /// `gradle build` were always accepted -- and the agents believed it:
    /// kotliner spent 23 repeated calls looking for a read-only way to prove a
    /// build. It went from every other prompt in 0.26.62 and survived here
    /// because this test was holding it.
    #[test]
    fn finish_task_schema_requires_only_a_summary() {
        let tool = finish_task_tool();
        assert_eq!(
            tool.function.parameters["required"],
            serde_json::json!(["summary"])
        );
        assert!(
            !tool.function.parameters["properties"]["check_command"]["description"]
                .as_str()
                .unwrap()
                .contains("read-only"),
            "the rule it names does not exist"
        );
    }

    /// `answer` takes the answer under either name.
    ///
    /// `ask` takes `text`, so `text` is the name the model has just seen in
    /// this tool's own schema when it comes to answer. Measured 2026-10-11 on
    /// exercise 60, conversation 15660: lawrence sent `text` seven times
    /// running and was refused seven times. Two names for one thing is a
    /// choice no caller can make correctly from the schema.
    #[test]
    fn the_answer_action_advertises_both_names() {
        let tool = tool_definition("question").expect("question exists");
        let action = tool.function.parameters["properties"]["action"]["description"]
            .as_str()
            .unwrap();
        assert!(action.contains("`answer` or `text`"), "{action}");
        assert!(action.contains("either name works"), "{action}");
    }

    /// `path` reads, `output` writes, and the schema has to say which way each
    /// one points.
    ///
    /// A task phrased "leave the passage at /scratch/rfc.txt" makes `path` the
    /// obvious home for that path, so the agent cites the file it was meant to
    /// create: eclaireur called `quote path=/scratch/rfc.txt` before anything
    /// had written it, on the same conversation.
    #[test]
    fn quote_says_which_way_each_path_points() {
        let tool = quote_tool();
        let path = tool.function.parameters["properties"]["path"]["description"]
            .as_str()
            .unwrap();
        assert!(path.contains("READ FROM"), "{path}");
        assert!(
            path.contains("that is `output`"),
            "the read parameter must point at the write one: {path}"
        );
        let whole = &tool.function.description;
        assert!(whole.contains("`path` is a file read FROM"), "{whole}");
        assert!(whole.contains("`output` is a file written TO"), "{whole}");
    }

    #[test]
    fn the_binary_tools_have_definitions() {
        for name in ["cargo", "go", "gradle", "git"] {
            let t = tool_by_name(name).expect("no definition");
            assert_eq!(t.function.name, name);
            let params = t.function.parameters.to_string();
            assert!(params.contains("\"args\""), "{name}: {params}");
            assert!(
                params.contains("\"array\""),
                "{name} must take a list: {params}"
            );
        }
    }

    /// The rescue reads the failure rather than waiting for a reflex the
    /// agents do not have: zero `skill_lookup` calls in 273 on 2026-09-26,
    /// and three exercises dead on a directory nobody could create.
    #[test]
    fn a_missing_path_asks_for_the_unix_skill() {
        for failure in [
            "cat: /workspace/recipe.md: No such file or directory",
            "/bin/sh: 1: cd: can't cd to /workspace/mathlib",
            "mkdir: cannot create directory '/workspace/pkg': No such file or directory",
        ] {
            assert_eq!(skill_for_failure(failure, 1), Some("unix"), "{failure}");
        }
    }

    /// Only a failure asks for anything. A command that prints the words and
    /// succeeds has nothing missing — `grep` finding the phrase in a log is
    /// the obvious way to get this wrong.
    #[test]
    fn a_successful_command_asks_for_nothing() {
        assert_eq!(
            skill_for_failure("cat: /workspace/x: No such file or directory", 0),
            None,
            "exit 0 means the command did what it was asked"
        );
        assert_eq!(skill_for_failure("all tests passed", 1), None);
        assert_eq!(skill_for_failure("", 1), None);
    }

    /// A build tool must not sit on the floor meant for `ls`.
    ///
    /// 30 seconds for everything is what sent `cargo build` back as
    /// `exit code: -1` — indistinguishable from a compile error, so the agent
    /// went and "fixed" working code.
    #[test]
    fn a_build_gets_longer_than_a_directory_listing() {
        let listing = tool_timeout_secs("ls");
        for builder in ["cargo", "gradle", "go", "make"] {
            assert!(
                tool_timeout_secs(builder) > listing * 4,
                "{builder} gets {}s against {listing}s for a listing",
                tool_timeout_secs(builder)
            );
        }
        assert!(
            tool_timeout_secs("run_command") > listing,
            "the shell runs builds too"
        );
        for gesture in ["ls", "mkdir", "chmod"] {
            assert_eq!(tool_timeout_secs(gesture), 30, "{gesture}");
        }
    }

    /// Nothing may ask for more than the container will grant, or the number
    /// here is a fiction and the real limit is somewhere else.
    #[test]
    fn no_tool_asks_for_more_than_the_container_allows() {
        for tool in [
            "cargo",
            "gradle",
            "go",
            "make",
            "python3",
            "run_command",
            "git",
            "tea",
            "ls",
            "mkdir",
            "chmod",
            "unknown",
        ] {
            let seconds = tool_timeout_secs(tool);
            assert!(
                seconds <= CONTAINER_CEILING_SECS,
                "{tool} asks for {seconds}s, clamped to {CONTAINER_CEILING_SECS}s"
            );
        }
    }

    /// Prints what each tool costs, to be read when trimming them.
    #[test]
    #[ignore = "measurement, prints the tool schema budget"]
    fn show_tool_schema_budget() {
        for (who, set) in [
            (
                "command",
                "run_command,write_file,edit_file,read_file,find_block,skill_lookup,\
                skill_load,quote,finish_task,cd",
            ),
            (
                "rustacean",
                "cargo,read_file,find_block,edit_file,write_file,\
                quote,git,tea,make,finish_task,ls,skill_lookup,skill_load,cd",
            ),
        ] {
            let tools = crate::tools_for_agent_for_test(set);
            let total: usize = tools
                .iter()
                .map(|t| serde_json::to_string(t).map(|s| s.len()).unwrap_or(0))
                .sum();
            println!(
                "{who}: {} tools, {total} chars, ~{} tokens",
                tools.len(),
                total * 5 / 19
            );
        }
        let tools = crate::tools_for_agent_for_test(
            "run_command,write_file,edit_file,read_file,find_block,skill_lookup,skill_load,\
             quote,finish_task,cd",
        );
        let mut rows: Vec<(usize, usize, usize, String)> = tools
            .iter()
            .map(|t| {
                let whole = serde_json::to_string(t).map(|s| s.len()).unwrap_or(0);
                let desc = t.function.description.len();
                let params = t.function.parameters.to_string().len();
                (whole, desc, params, t.function.name.clone())
            })
            .collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.0));
        let total: usize = rows.iter().map(|r| r.0).sum();
        let desc: usize = rows.iter().map(|r| r.1).sum();
        println!(
            "\n{} tools, {total} chars, ~{} tokens",
            rows.len(),
            total * 5 / 19
        );
        println!(
            "descriptions: {desc} chars ({}%)",
            desc * 100 / total.max(1)
        );
        for (whole, d, p, name) in &rows {
            println!("  {name:22} {whole:5}  (description {d:4}, schema {p:5})");
        }
    }

    /// Tool schemas are the floor no compaction can touch.
    ///
    /// Measured on 1672 real inferences: 186 requests of 1294 could not drop a
    /// context tier because their floor alone exceeded the lower window, and
    /// the floor is this. `command` carried 9818 characters of schema, 60% of
    /// it prose, against 2466 characters of actual conversation. The ceiling
    /// is not a target to grow into — it is here so that adding a paragraph to
    /// a description is a decision somebody makes on purpose.
    ///
    /// Raised from 6000 to 6200 on 2026-09-28 for the `output` parameter: it
    /// lands on three tools of this set (run_command, find_block, quote) and
    /// costs 336 characters, 5830 -> 6166, about 84 tokens of floor. Bought
    /// deliberately, because the alternative is the floor this test protects
    /// being the *only* strategy an agent has: 25_continuity_recap processed
    /// 423 382 prompt tokens to carry 15 961 tokens of data — 26.5x — and
    /// still timed out. Its description is one line precisely so this stays
    /// small; what `output` is for is taught by the system prompt, which
    /// compaction can reach and this floor cannot.
    #[test]
    fn the_default_tool_schemas_stay_within_their_budget() {
        let tools = crate::tools_for_agent_for_test(
            "run_command,write_file,edit_file,read_file,find_block,skill_lookup,skill_load,\
             quote,finish_task,cd",
        );
        let total: usize = tools
            .iter()
            .map(|t| serde_json::to_string(t).map(|s| s.len()).unwrap_or(0))
            .sum();
        // 6200 until `declare_check` was added on 2026-10-01, which costs 318
        // chars -- roughly 80 tokens on every turn of every agent that can
        // finish. Paid deliberately: it is what makes a check that was already
        // green visible as such, and a false success costs more than a failure
        // because nothing downstream questions it.
        //
        // 6594 -> 6603 on 2026-10-10: the `output` parameter's description had
        // said `/alex/` since v90 renamed the directory to `/scratch/`, and
        // fixing it costs 3 chars on each of the three redirectable tools in
        // this set. Worth paying: the old text named a path `redirect_target`
        // refuses, so every redirect began with a rejected call -- measured on
        // conversation 15630, where `veilleur` passed `/alex/state`, got
        // exit 1, and tried again.
        //
        // This is a tripwire, not a wall. Raising it is allowed and saying why
        // is the point; raising it silently is not.
        assert!(
            total <= 6650,
            "the 13 default tool schemas are {total} chars; they were 9818 before trimming \
             and the budget is 6650"
        );
    }

    /// The watching tools all run in the daemon. An agent holding only these
    /// needs no container — which is what lets `veilleur` and `ordonnanceur`
    /// exist without Docker, and `gpu_status` has to be one of them: the agent
    /// containers are on a bridge network and cannot reach Ollama at all.
    #[test]
    fn the_watching_tools_need_no_container() {
        use store::AgentTool;
        assert!(!AgentTool::ServiceStatus.runs_in_container());
        assert!(!AgentTool::InfraReport.runs_in_container());
        assert!(!AgentTool::GpuStatus.runs_in_container());
        let set = AgentTool::parse_list("infra_report,service_status,gpu_status");
        assert_eq!(set.len(), 3, "every name must parse");
        assert!(!needs_container(&tools_for_agent_for_test(
            "gpu_status,infra_report,service_status"
        )));
    }

    /// A tool whose name parses but has no definition is worse than one that
    /// does not exist: the row accepts it and the agent never receives it.
    #[test]
    fn every_tool_name_resolves_to_a_definition() {
        for tool in store::AgentTool::ALL {
            assert!(
                tool_by_name(tool.as_str()).is_some(),
                "{} parses but has no tool definition",
                tool.as_str()
            );
        }
    }
}
