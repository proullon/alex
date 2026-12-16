//! The `output` parameter: where a call may ask its result to be written
//! instead of being returned into the conversation.

/// Where a redirected tool result may be written.
///
/// The trailing slash is load-bearing: `/alexander.md` is not scratch, and the
/// vault gate had to learn the same lesson (see `vault.rs`).
pub const SCRATCH_ROOT: &str = "/scratch/";

/// Tools whose result may be sent to a scratch file instead of the
/// conversation.
///
/// Every one of them can return more than a turn can afford to carry:
/// `continuity children` on a large tree, a `find_block` over a long file, a
/// directory listing, a build log. Tools that answer in a line -- `cd`,
/// `mkdir`, `finish_task` -- are deliberately absent: redirecting them would
/// cost a file for nothing.
pub const REDIRECTABLE_TOOLS: &[&str] = &[
    "continuity",
    "logs",
    "sql_query",
    "alexd_api",
    "ssh_exec",
    "find_block",
    "ls",
    "quote",
    "run_command",
    "vault_search",
    "vault_list",
    "cargo",
    "python3",
    "go",
    "gradle",
    "git",
    "make",
];

/// The path a tool call asked its result to be written to, if it asked at all.
///
/// Rejects anything outside [`SCRATCH_ROOT`], and `..` anywhere in it. The
/// refusal is deliberate rather than a silent fallback: `/workspace` is what
/// the exercise checks, and a tool result written there would be indistinguishable
/// from a deliverable. `thinker` is the precedent -- an output path chosen by
/// the model, which overwrote source files with generated prose (see README).
pub fn target(tool_name: &str, arguments: &serde_json::Value) -> Option<Result<String, String>> {
    if !REDIRECTABLE_TOOLS.contains(&tool_name) {
        return None;
    }
    let path = arguments.get("output")?.as_str()?.trim();
    if path.is_empty() {
        return None;
    }
    if !path.starts_with(SCRATCH_ROOT) || path.split('/').any(|part| part == "..") {
        return Some(Err(format!(
            "Error: output must be an absolute path under {SCRATCH_ROOT} (got {path:?}). \
             {SCRATCH_ROOT} is scratch; /workspace is for deliverables."
        )));
    }
    Some(Ok(path.to_string()))
}
