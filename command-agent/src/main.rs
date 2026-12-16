mod find_block;
mod skills;

use std::net::SocketAddr;
use std::path::Path;
use std::time::Duration;

use axum::{
    Json, Router,
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::process::Command;
use tracing::{info, warn};
use tracing_subscriber::filter::LevelFilter;

const MAX_OUTPUT_BYTES: usize = 10 * 1024;
/// What a command gets when the caller names no limit.
///
/// 30 seconds until 2026-09-26, which is under what a cold `cargo build`
/// needs: the agent got `exit code: -1` and a line of text it could not tell
/// apart from a compile error, so it "fixed" code that was fine. The caller
/// picks a real limit per tool; this is only the floor for callers that do
/// not, which includes a human running `! cargo build`.
const DEFAULT_TIMEOUT_SECS: u64 = 120;
const SHA_LEN: usize = 8;

/// Compute a short SHA256 prefix for CAS operations.
/// Current sha of each requested path, or null where there is no readable file.
///
/// Only the paths the caller names. The daemon asks for what it is holding in
/// context -- a handful of files it chose -- so this stays O(those files).
/// Hashing the workspace instead would walk `target/` after every command.
///
/// A path that cannot be read answers null rather than an error: deleted is a
/// perfectly good answer to "what version is this now", and the caller drops
/// what it held either way.
#[derive(Deserialize)]
struct ShasRequest {
    paths: Vec<String>,
}

#[derive(Serialize)]
struct ShasResponse {
    shas: std::collections::BTreeMap<String, Option<String>>,
}

async fn shas(Json(req): Json<ShasRequest>) -> Json<ShasResponse> {
    const MAX_PATHS: usize = 256;
    let mut shas = std::collections::BTreeMap::new();
    for path in req.paths.into_iter().take(MAX_PATHS) {
        let sha = tokio::fs::read_to_string(&path)
            .await
            .ok()
            .map(|content| short_sha(&content));
        shas.insert(path, sha);
    }
    Json(ShasResponse { shas })
}

fn short_sha(content: &str) -> String {
    format!("{:x}", Sha256::digest(content.as_bytes()))[..SHA_LEN].to_string()
}

/// Compare a user-supplied SHA prefix against the full hash.
fn sha_matches(provided: &str, content: &str) -> bool {
    let full = format!("{:x}", Sha256::digest(content.as_bytes()));
    full.starts_with(provided)
}
/// The ceiling no caller can pass, whatever it asks for.
///
/// Raised with the default: a first build of a Rust workspace compiles every
/// dependency and does not finish in five minutes. The cap exists to stop a
/// wedged process holding a container for ever, not to decide what a build is
/// allowed to cost.
const MAX_TIMEOUT_SECS: u64 = 900;

#[derive(Deserialize)]
struct ExecRequest {
    /// A shell command line, run through `/bin/bash -c`.
    ///
    /// **bash rather than the `/bin/sh` this used**, which on Debian is dash.
    /// Models write bash: `[[ ]]`, arrays, `$(( ))`, `set -euo pipefail` --
    /// almost every shell snippet they were trained on opens with
    /// `#!/bin/bash`, and POSIX-strict sh is a subset nobody writes on purpose.
    /// Running their commands through dash fights that for a portability this
    /// container will never need.
    ///
    /// It was not free. `11_conversation_context` on 2026-09-29 spent a whole
    /// turn -- 40 seconds of inference -- on a `finish_task` check written
    /// `[[ -f … ]] && head …`, which dash answers with exit 127, before the
    /// agent worked out on its own to rewrite it with `test -f`.
    ///
    /// bash is already in the image, so this costs nothing to install.
    ///
    /// Empty when `argv` is used instead. Kept for `run_command`, which is a
    /// shell by design: an agent that has it can do anything a shell can.
    #[serde(default)]
    command: String,
    /// A program and its arguments, run **without a shell**.
    ///
    /// This is what makes a per-binary tool a guarantee rather than a wish. A
    /// shell command line cannot be restricted to a binary by inspection —
    /// `sh -c`, `env FOO=1 cargo`, `$(which cargo)`, backticks, `;` and `&&`
    /// all defeat it, and a prefix check that looks like a rule while being
    /// none is worse than no rule. Passing argv means there is nothing to
    /// parse: `argv[0]` is the program, the rest are arguments to it, and no
    /// argument can become a command.
    ///
    /// **It narrows which binary runs, not what that binary does.** `cargo
    /// test` compiles and runs `build.rs`; `gradle` runs the build script.
    /// What it buys is that an agent holding `cargo` and nothing else cannot
    /// `rm -rf` or pipe a download into a shell.
    #[serde(default)]
    argv: Vec<String>,
    #[serde(default = "default_working_dir")]
    working_dir: String,
    #[serde(default)]
    timeout_secs: Option<u64>,
    /// Who asked: `tool` for an agent's tool loop, `shell` for a command a
    /// human typed. Absent from older daemons, hence the default.
    ///
    /// It changes nothing about how the command runs. It is here so the log
    /// line says which of the two this was — reading a container's journal
    /// otherwise gives no way to tell an agent's `ls` from a person's.
    #[serde(default)]
    origin: Option<String>,
}

fn default_working_dir() -> String {
    "/workspace".to_string()
}

fn effective_working_dir(value: &str) -> &str {
    let value = value.trim();
    if value.is_empty() {
        "/workspace"
    } else {
        value
    }
}

#[derive(Serialize)]
struct ExecResponse {
    stdout: String,
    stderr: String,
    exit_code: i32,
    timed_out: bool,
}

async fn health() -> &'static str {
    "OK"
}

async fn exec(Json(req): Json<ExecRequest>) -> Json<ExecResponse> {
    let timeout_secs = req
        .timeout_secs
        .unwrap_or(DEFAULT_TIMEOUT_SECS)
        .min(MAX_TIMEOUT_SECS);

    let working_dir = effective_working_dir(&req.working_dir);
    let mut cmd = if req.argv.is_empty() {
        if req.command.is_empty() {
            return Json(ExecResponse {
                stdout: String::new(),
                stderr: "Error: neither `command` nor `argv` was given.".to_string(),
                exit_code: -1,
                timed_out: false,
            });
        }
        info!(
            command = %req.command,
            working_dir,
            timeout_secs,
            origin = req.origin.as_deref().unwrap_or("tool"),
            "executing command"
        );
        let mut c = Command::new("/bin/bash");
        c.arg("-c").arg(&req.command);
        c
    } else {
        info!(
            argv = ?req.argv,
            working_dir,
            timeout_secs,
            origin = req.origin.as_deref().unwrap_or("tool"),
            "executing argv"
        );
        let mut c = Command::new(&req.argv[0]);
        c.args(&req.argv[1..]);
        c
    };
    cmd.current_dir(working_dir);

    let result = tokio::time::timeout(Duration::from_secs(timeout_secs), cmd.output()).await;

    match result {
        Ok(Ok(output)) => {
            let stdout = truncate_output(String::from_utf8_lossy(&output.stdout).into_owned());
            let stderr = truncate_output(String::from_utf8_lossy(&output.stderr).into_owned());
            let exit_code = output.status.code().unwrap_or(-1);

            info!(
                exit_code,
                stdout_len = stdout.len(),
                stderr_len = stderr.len(),
                "command finished"
            );

            Json(ExecResponse {
                stdout,
                stderr,
                exit_code,
                timed_out: false,
            })
        }
        Ok(Err(e)) => {
            warn!(error = %e, "failed to spawn command");
            Json(ExecResponse {
                stdout: String::new(),
                stderr: format!("failed to execute command: {e}"),
                exit_code: -1,
                timed_out: false,
            })
        }
        Err(_) => {
            warn!(command = %req.command, timeout_secs, "command timed out");
            Json(ExecResponse {
                stdout: String::new(),
                stderr: format!("command timed out after {timeout_secs}s"),
                exit_code: -1,
                timed_out: true,
            })
        }
    }
}

#[derive(Deserialize)]
struct WriteFileRequest {
    path: String,
    content: String,
    #[serde(default)]
    if_sha: Option<String>,
}

#[derive(Serialize)]
struct WriteFileResponse {
    success: bool,
    bytes_written: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    existing_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    error: Option<String>,
}

async fn write_file(Json(req): Json<WriteFileRequest>) -> Json<WriteFileResponse> {
    info!(path = %req.path, content_len = req.content.len(), "writing file");

    let path = Path::new(&req.path);

    // Handle existing files: same-content passthrough, SHA256-gated overwrite, or reject
    if path.exists() {
        let existing = tokio::fs::read_to_string(path).await.unwrap_or_default();
        let existing_hash = short_sha(&existing);

        // Same content → success with warning
        if existing == req.content {
            return Json(WriteFileResponse {
                success: true,
                bytes_written: req.content.len(),
                existing_content: None,
                sha256: Some(existing_hash),
                error: Some("warning: file already had identical content".to_string()),
            });
        }

        // Check if_sha for conditional overwrite
        match &req.if_sha {
            Some(expected_sha) if sha_matches(expected_sha, &existing) => {
                // SHA matches — allow overwrite (fall through to write logic)
            }
            Some(expected_sha) => {
                // SHA mismatch — reject
                warn!(path = %req.path, "write_file: sha256 mismatch");
                let err = format!(
                    "sha mismatch: expected {}, actual {}. Re-read the file to get the current sha.",
                    expected_sha, existing_hash
                );
                return Json(WriteFileResponse {
                    success: false,
                    bytes_written: 0,
                    existing_content: Some(existing),
                    sha256: Some(existing_hash),
                    error: Some(err),
                });
            }
            None => {
                // No if_sha — reject as before
                warn!(path = %req.path, "write_file: file already exists");
                return Json(WriteFileResponse {
                    success: false,
                    bytes_written: 0,
                    existing_content: Some(existing),
                    sha256: Some(existing_hash),
                    error: Some("file already exists — use find_block to locate code and edit_file to modify, or read_file to get if_sha for overwrite".to_string()),
                });
            }
        }
    }

    // Create parent directories if needed
    if let Some(parent) = path.parent()
        && !parent.exists()
        && let Err(e) = tokio::fs::create_dir_all(parent).await
    {
        warn!(error = %e, path = %parent.display(), "failed to create parent directories");
        return Json(WriteFileResponse {
            success: false,
            bytes_written: 0,
            existing_content: None,
            sha256: None,
            error: Some(format!("failed to create directories: {e}")),
        });
    }

    match tokio::fs::write(path, &req.content).await {
        Ok(()) => {
            let new_hash = short_sha(&req.content);
            info!(path = %req.path, bytes = req.content.len(), "file written successfully");
            Json(WriteFileResponse {
                success: true,
                bytes_written: req.content.len(),
                existing_content: None,
                sha256: Some(new_hash),
                error: None,
            })
        }
        Err(e) => {
            warn!(error = %e, path = %req.path, "failed to write file");
            Json(WriteFileResponse {
                success: false,
                bytes_written: 0,
                existing_content: None,
                sha256: None,
                error: Some(format!("failed to write file: {e}")),
            })
        }
    }
}

#[derive(Deserialize)]
struct EditFileRequest {
    path: String,
    start_line: usize,
    end_line: usize,
    new_content: String,
    if_sha: String,
    /// Says that this edit is meant to remove lines.
    ///
    /// Optional, and absent means "no". A required field would need the model
    /// to fill it correctly on every call, which is the cooperation this guard
    /// exists precisely because we cannot rely on -- a 9B that omits it would
    /// break every edit, and one that fills it at random would protect
    /// nothing. Absent it costs one retry for a deliberate deletion, and the
    /// refusal names the flag.
    #[serde(default)]
    allow_delete: bool,
}

#[derive(Serialize)]
struct EditFileResponse {
    success: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    /// What the edit actually did, in unified-diff shape.
    ///
    /// A sha proves that something changed, never what. An agent that gets
    /// only a sha back has to re-read to find out, and if it does not, it
    /// carries on against a file it imagines -- which is how one wrote "lines
    /// 130-140 show the block intact" about lines it had never seen.
    ///
    /// No diff crate for this: an edit here is a single splice, so the removed
    /// and added lines are known exactly rather than inferred.
    #[serde(skip_serializing_if = "Option::is_none")]
    diff: Option<String>,
}

/// Net lines an edit may remove before it has to say it meant to.
const MAX_SILENT_DELETION: usize = 3;

/// How many removed and added lines the diff shows before it elides.
const DIFF_CONTEXT_LINES: usize = 12;

/// What the splice did, in unified-diff shape.
///
/// An edit here is one contiguous splice, so the removed and added lines are
/// known exactly and no diff algorithm is needed -- which also keeps a crate
/// out of the container image.
fn splice_diff(start_line: usize, removed: &[&str], added: &[&str]) -> String {
    let mut out = format!(
        "@@ -{},{} +{},{} @@\n",
        start_line,
        removed.len(),
        start_line,
        added.len()
    );
    for line in removed.iter().take(DIFF_CONTEXT_LINES) {
        out.push_str(&format!("-{line}\n"));
    }
    if removed.len() > DIFF_CONTEXT_LINES {
        out.push_str(&format!(
            "- … {} autres lignes retirées\n",
            removed.len() - DIFF_CONTEXT_LINES
        ));
    }
    for line in added.iter().take(DIFF_CONTEXT_LINES) {
        out.push_str(&format!("+{line}\n"));
    }
    if added.len() > DIFF_CONTEXT_LINES {
        out.push_str(&format!(
            "+ … {} autres lignes ajoutées\n",
            added.len() - DIFF_CONTEXT_LINES
        ));
    }
    out
}

async fn edit_file(Json(req): Json<EditFileRequest>) -> Json<EditFileResponse> {
    info!(path = %req.path, start_line = req.start_line, end_line = req.end_line, "editing file");

    let path = Path::new(&req.path);

    // File must exist
    let content = match tokio::fs::read_to_string(path).await {
        Ok(c) => c,
        Err(e) => {
            warn!(error = %e, path = %req.path, "failed to read file for editing");
            return Json(EditFileResponse {
                success: false,
                sha256: None,
                error: Some(format!("failed to read file: {e}")),
                content: None,
                diff: None,
            });
        }
    };

    // SHA check (short prefix match)
    let current_sha = short_sha(&content);
    if !sha_matches(&req.if_sha, &content) {
        warn!(path = %req.path, expected = %req.if_sha, actual = %current_sha, "edit_file: sha mismatch");
        return Json(EditFileResponse {
            success: false,
            error: Some(format!(
                "sha mismatch: expected {}, actual {}. Use read_file to get current content and sha.",
                req.if_sha, current_sha
            )),
            sha256: Some(current_sha),
            content: None,
            diff: None,
        });
    }

    // Split content into lines preserving trailing newline behavior
    let has_trailing_newline = content.ends_with('\n');
    let lines: Vec<&str> = if content.is_empty() {
        Vec::new()
    } else {
        content.split('\n').collect()
    };
    // When splitting "a\nb\n" we get ["a", "b", ""], remove trailing empty from split
    let total_lines = if has_trailing_newline && !lines.is_empty() && lines.last() == Some(&"") {
        lines.len() - 1
    } else {
        lines.len()
    };

    // Validate line range
    if req.start_line < 1 {
        return Json(EditFileResponse {
            success: false,
            sha256: Some(current_sha),
            error: Some("start_line must be >= 1".to_string()),
            content: None,
            diff: None,
        });
    }
    if req.start_line > total_lines + 1 {
        return Json(EditFileResponse {
            success: false,
            sha256: Some(current_sha),
            error: Some(format!(
                "start_line {} out of range (file has {} lines)",
                req.start_line, total_lines
            )),
            content: None,
            diff: None,
        });
    }
    if req.end_line > total_lines {
        return Json(EditFileResponse {
            success: false,
            sha256: Some(current_sha),
            error: Some(format!(
                "end_line {} out of range (file has {} lines)",
                req.end_line, total_lines
            )),
            content: None,
            diff: None,
        });
    }
    // end_line must be >= start_line - 1 (insert mode when end < start)
    if req.end_line + 1 < req.start_line {
        return Json(EditFileResponse {
            success: false,
            sha256: Some(current_sha),
            error: Some(format!(
                "invalid range: start_line={}, end_line={}. To INSERT before line {}, pass \
                 end_line={} (exactly start_line - 1). To REPLACE lines {}..N, pass end_line=N \
                 with N >= {}.",
                req.start_line,
                req.end_line,
                req.start_line,
                req.start_line - 1,
                req.start_line,
                req.start_line
            )),
            content: None,
            diff: None,
        });
    }

    // Build the file lines (only the meaningful ones, not the trailing empty from split)
    let file_lines: Vec<&str> = lines[..total_lines].to_vec();

    // Parse new_content into lines
    let new_content_lines: Vec<&str> = if req.new_content.is_empty() {
        Vec::new()
    } else {
        let nc = if req.new_content.ends_with('\n') {
            &req.new_content[..req.new_content.len() - 1]
        } else {
            &req.new_content
        };
        nc.split('\n').collect()
    };

    // A net deletion nobody asked for.
    //
    // Same shape as the brace check below: a property computed before writing,
    // needing no cooperation from the model. It exists because an insert
    // expressed as a replace removed sixteen lines of a spec on 2026-09-19 --
    // the agent had read the head of a silently truncated file and worked out
    // line numbers against a document it had not seen.
    //
    // The threshold is not zero. Replacing four lines with one is ordinary
    // refactoring and asking for a flag every time would put friction on the
    // main path. Three is what separates that from the sixteen that did the
    // damage; it is a bound on an accident, not a measurement.
    let removed = req.end_line.saturating_sub(req.start_line - 1);
    let added = new_content_lines.len();
    if !req.allow_delete && removed > added && removed - added > MAX_SILENT_DELETION {
        warn!(path = %req.path, removed, added, "edit_file: net deletion without allow_delete");
        return Json(EditFileResponse {
            success: false,
            sha256: Some(current_sha),
            error: Some(format!(
                "edit rejected: it removes {removed} lines and adds {added}, a net loss of {}. \
                 To insert without removing anything, pass end_line={} (start_line - 1). \
                 If the deletion is intended, repeat the call with allow_delete=true.",
                removed - added,
                req.start_line - 1
            )),
            content: None,
            diff: None,
        });
    }

    // Splice: lines[..start-1] + new_content_lines + lines[end..]
    let start_idx = req.start_line - 1; // 0-based
    let end_idx = req.end_line; // 0-based exclusive (end_line is 1-based inclusive)
    let mut result_lines: Vec<&str> = Vec::new();
    result_lines.extend_from_slice(&file_lines[..start_idx]);
    result_lines.extend_from_slice(&new_content_lines);
    result_lines.extend_from_slice(&file_lines[end_idx..]);

    // Reconstruct file content
    let mut new_file = result_lines.join("\n");
    if has_trailing_newline || new_file.is_empty() {
        new_file.push('\n');
    }

    // Brace-balance check for brace-delimited languages
    if is_brace_language(path) {
        let orig_balanced = braces_balanced(&content);
        let new_balanced = braces_balanced(&new_file);
        if orig_balanced && !new_balanced {
            let (open, close) = brace_counts(&new_file);
            warn!(path = %req.path, open, close, "edit_file: edit would unbalance braces");
            return Json(EditFileResponse {
                success: false,
                sha256: Some(current_sha),
                error: Some(format!(
                    "edit rejected: would create unbalanced braces (opening: {}, closing: {}). \
                     Your new_content has a brace mismatch. Fix it and retry.",
                    open, close
                )),
                content: None,
                diff: None,
            });
        }
    }

    match tokio::fs::write(path, &new_file).await {
        Ok(()) => {
            let new_sha = short_sha(&new_file);
            info!(path = %req.path, "file edited successfully");
            let diff = splice_diff(
                req.start_line,
                &file_lines[start_idx..end_idx],
                &new_content_lines,
            );
            Json(EditFileResponse {
                success: true,
                sha256: Some(new_sha),
                error: None,
                content: None,
                diff: Some(diff),
            })
        }
        Err(e) => {
            warn!(error = %e, path = %req.path, "failed to write edited file");
            Json(EditFileResponse {
                success: false,
                sha256: None,
                error: Some(format!("failed to write file: {e}")),
                content: None,
                diff: None,
            })
        }
    }
}

#[derive(Deserialize)]
struct ReadFileRequest {
    path: String,
    #[serde(default = "default_offset")]
    offset: usize,
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_offset() -> usize {
    1
}

fn default_limit() -> usize {
    2000
}

#[derive(Serialize)]
struct ReadFileResponse {
    success: bool,
    content: String,
    total_lines: usize,
    lines_returned: usize,
    sha256: String,
    error: Option<String>,
}

async fn read_file(Json(req): Json<ReadFileRequest>) -> Json<ReadFileResponse> {
    let offset = if req.offset == 0 { 1 } else { req.offset };
    info!(path = %req.path, offset, limit = req.limit, "reading file");

    let path = Path::new(&req.path);

    let content = match tokio::fs::read_to_string(path).await {
        Ok(c) => c,
        Err(e) => {
            warn!(error = %e, path = %req.path, "failed to read file");
            return Json(ReadFileResponse {
                success: false,
                content: String::new(),
                total_lines: 0,
                lines_returned: 0,
                sha256: String::new(),
                error: Some(format!("failed to read file: {e}")),
            });
        }
    };

    // Compute short SHA of raw content before line-number formatting
    let hash = short_sha(&content);

    let lines: Vec<&str> = content.lines().collect();
    let total_lines = lines.len();

    let start = (offset - 1).min(total_lines);
    let end = (start + req.limit).min(total_lines);
    let selected = &lines[start..end];

    let mut output = String::new();
    for (i, line) in selected.iter().enumerate() {
        let line_no = start + i + 1;
        output.push_str(&format!("{line_no}\t{line}\n"));
    }

    info!(path = %req.path, total_lines, lines_returned = selected.len(), "file read successfully");

    Json(ReadFileResponse {
        success: true,
        content: output,
        total_lines,
        lines_returned: selected.len(),
        sha256: hash,
        error: None,
    })
}

#[derive(Deserialize)]
struct FindBlockRequest {
    path: String,
    query: String,
    #[serde(default)]
    occurrence: Option<usize>,
    #[serde(default)]
    max_lines: Option<usize>,
    /// File-name filter when `path` is a directory: `*.rs`, `Cargo.toml`.
    #[serde(default)]
    glob: Option<String>,
}

/// One file's block, when the search covered a directory.
#[derive(Serialize)]
struct FindBlockFile {
    path: String,
    sha256: String,
    start_line: usize,
    end_line: usize,
    matches_found: usize,
    mode: String,
    content: String,
}

#[derive(Serialize)]
struct FindBlockResponse {
    success: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    matches_found: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    selected_occurrence: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    start_line: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    end_line: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    /// One entry per file, when `path` named a directory.
    #[serde(skip_serializing_if = "Option::is_none")]
    files: Option<Vec<FindBlockFile>>,
    /// How many files were looked at to produce `files`.
    #[serde(skip_serializing_if = "Option::is_none")]
    files_searched: Option<usize>,
    /// True when the walk stopped on a limit rather than on the end of the
    /// tree, so the caller knows the answer is partial.
    #[serde(skip_serializing_if = "Option::is_none")]
    truncated: Option<bool>,
}

/// At most this many files come back from a directory search.
///
/// A whole block per file is what makes this useful and also what makes it
/// expensive: twenty blocks of 120 lines is already more than a small window
/// holds. The cap is here rather than left to the caller because the caller
/// cannot know the size of the tree before asking.
const FIND_BLOCK_MAX_FILES: usize = 20;

/// And at most this many files are read to find them.
const FIND_BLOCK_MAX_SCANNED: usize = 20_000;

/// Files whose first match is worth a block, for a directory search.
fn find_block_in_tree(req: &FindBlockRequest, max_lines: usize) -> Json<FindBlockResponse> {
    let root = Path::new(&req.path);
    let candidates = find_block::tree::files(
        root,
        req.glob.as_deref(),
        FIND_BLOCK_MAX_SCANNED,
        FIND_BLOCK_MAX_SCANNED,
    );
    let searched = candidates.len();
    let mut files = Vec::new();
    for path in candidates {
        if files.len() >= FIND_BLOCK_MAX_FILES {
            break;
        }
        // A binary or unreadable file is skipped, not reported: the agent
        // asked about a query, not about the tree's file types.
        let Ok(content) = std::fs::read_to_string(&path) else {
            continue;
        };
        let lines: Vec<&str> = content.lines().collect();
        let matches: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter(|(_, l)| l.contains(&req.query))
            .map(|(i, _)| i)
            .collect();
        let Some(&first) = matches.first() else {
            continue;
        };
        let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let mode = find_block::detect_mode(extension);
        let block = find_block::extract_block(&lines, first, mode, max_lines);
        let mut body = String::new();
        for (i, line) in lines
            .iter()
            .enumerate()
            .take(block.end_line + 1)
            .skip(block.start_line)
        {
            body.push_str(&format!("{}\t{line}\n", i + 1));
        }
        files.push(FindBlockFile {
            path: path.display().to_string(),
            sha256: short_sha(&content),
            start_line: block.start_line + 1,
            end_line: block.end_line + 1,
            matches_found: matches.len(),
            mode: format!("{mode:?}").to_lowercase(),
            content: body,
        });
    }
    let truncated = files.len() >= FIND_BLOCK_MAX_FILES;
    if files.is_empty() {
        return Json(FindBlockResponse {
            success: false,
            path: Some(req.path.clone()),
            sha256: None,
            matches_found: Some(0),
            selected_occurrence: None,
            start_line: None,
            end_line: None,
            content: None,
            mode: None,
            error_code: Some("QUERY_NOT_FOUND".to_string()),
            error: Some(format!(
                "query '{}' not found in any of {searched} files under {}",
                req.query, req.path
            )),
            files: None,
            files_searched: Some(searched),
            truncated: None,
        });
    }
    Json(FindBlockResponse {
        success: true,
        path: Some(req.path.clone()),
        sha256: None,
        matches_found: Some(files.iter().map(|f| f.matches_found).sum()),
        selected_occurrence: None,
        start_line: None,
        end_line: None,
        content: None,
        mode: Some("directory".to_string()),
        error_code: None,
        error: None,
        files: Some(files),
        files_searched: Some(searched),
        truncated: Some(truncated),
    })
}

async fn find_block_handler(Json(req): Json<FindBlockRequest>) -> Json<FindBlockResponse> {
    let occurrence = req.occurrence.unwrap_or(0);
    let max_lines = req.max_lines.unwrap_or(120);
    info!(path = %req.path, query = %req.query, occurrence, max_lines, "find_block");

    let path = Path::new(&req.path);
    if path.is_dir() {
        return tokio::task::spawn_blocking(move || find_block_in_tree(&req, max_lines))
            .await
            .unwrap_or_else(|e| {
                Json(FindBlockResponse {
                    success: false,
                    path: None,
                    sha256: None,
                    matches_found: None,
                    selected_occurrence: None,
                    start_line: None,
                    end_line: None,
                    content: None,
                    mode: None,
                    error_code: Some("SEARCH_FAILED".to_string()),
                    error: Some(format!("directory search failed: {e}")),
                    files: None,
                    files_searched: None,
                    truncated: None,
                })
            });
    }
    let content = match tokio::fs::read_to_string(path).await {
        Ok(c) => c,
        Err(e) => {
            warn!(error = %e, path = %req.path, "find_block: failed to read file");
            return Json(FindBlockResponse {
                success: false,
                path: None,
                sha256: None,
                matches_found: None,
                selected_occurrence: None,
                start_line: None,
                end_line: None,
                content: None,
                mode: None,
                error_code: Some("FILE_NOT_FOUND".to_string()),
                error: Some(format!("failed to read file: {e}")),
                files: None,
                files_searched: None,
                truncated: None,
            });
        }
    };

    let hash = short_sha(&content);
    let lines: Vec<&str> = content.lines().collect();

    // Find all matching line indices
    let matches: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l.contains(&req.query))
        .map(|(i, _)| i)
        .collect();

    if matches.is_empty() {
        return Json(FindBlockResponse {
            success: false,
            path: Some(req.path),
            sha256: Some(hash),
            matches_found: Some(0),
            selected_occurrence: None,
            start_line: None,
            end_line: None,
            content: None,
            mode: None,
            error_code: Some("QUERY_NOT_FOUND".to_string()),
            error: Some(format!("query '{}' not found in file", req.query)),
            files: None,
            files_searched: None,
            truncated: None,
        });
    }

    if occurrence >= matches.len() {
        return Json(FindBlockResponse {
            success: false,
            path: Some(req.path),
            sha256: Some(hash),
            matches_found: Some(matches.len()),
            selected_occurrence: Some(occurrence),
            start_line: None,
            end_line: None,
            content: None,
            mode: None,
            error_code: Some("OCCURRENCE_OUT_OF_RANGE".to_string()),
            error: Some(format!(
                "occurrence {} out of range, found {} matches (0-indexed)",
                occurrence,
                matches.len()
            )),
            files: None,
            files_searched: None,
            truncated: None,
        });
    }

    let match_line = matches[occurrence];

    // Detect mode from file extension
    let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let mode = find_block::detect_mode(extension);
    let block = find_block::extract_block(&lines, match_line, mode, max_lines);

    // Format content with line numbers
    let mut output = String::new();
    for (i, line) in lines
        .iter()
        .enumerate()
        .take(block.end_line + 1)
        .skip(block.start_line)
    {
        let line_no = i + 1; // 1-based
        output.push_str(&format!("{line_no}\t{line}\n"));
    }

    Json(FindBlockResponse {
        success: true,
        path: Some(req.path),
        sha256: Some(hash),
        matches_found: Some(matches.len()),
        selected_occurrence: Some(occurrence),
        start_line: Some(block.start_line + 1), // 1-based
        end_line: Some(block.end_line + 1),     // 1-based
        content: Some(output),
        mode: Some(block.mode.to_string()),
        error_code: None,
        error: None,
        files: None,
        files_searched: None,
        truncated: None,
    })
}

/// Check if a file extension belongs to a brace-delimited language.
fn is_brace_language(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some(
            "rs" | "c"
                | "cpp"
                | "h"
                | "hpp"
                | "java"
                | "js"
                | "ts"
                | "jsx"
                | "tsx"
                | "go"
                | "cs"
                | "swift"
                | "kt"
        )
    )
}

/// Count opening and closing curly braces in content.
fn brace_counts(content: &str) -> (usize, usize) {
    let open = content.chars().filter(|&c| c == '{').count();
    let close = content.chars().filter(|&c| c == '}').count();
    (open, close)
}

/// Check whether curly braces are balanced.
fn braces_balanced(content: &str) -> bool {
    let (open, close) = brace_counts(content);
    open == close
}

fn truncate_output(s: String) -> String {
    if s.len() > MAX_OUTPUT_BYTES {
        let mut truncated = s[..MAX_OUTPUT_BYTES].to_string();
        truncated.push_str("\n... [output truncated]");
        truncated
    } else {
        s
    }
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_max_level(LevelFilter::INFO)
        .init();

    let app = Router::new()
        .route("/health", get(health))
        .route("/skills", post(skills::handle))
        .route("/exec", post(exec))
        .route("/write", post(write_file))
        .route("/edit", post(edit_file))
        .route("/read", post(read_file))
        .route("/find-block", post(find_block_handler))
        .route("/shas", post(shas));

    let port = std::env::var("COMMAND_AGENT_PORT")
        .map(|v| {
            v.parse::<u16>()
                .expect("COMMAND_AGENT_PORT must be a port number")
        })
        .unwrap_or(3000);
    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    info!("command-agent listening on {addr}");

    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .unwrap();
}

/// Resolves when the container is asked to stop.
///
/// **This binary is PID 1**, and PID 1 does not get the kernel's default
/// action for a signal it has no handler for -- it gets nothing. So without
/// this, `docker stop` sent SIGTERM into a void, waited out its ten seconds
/// and resorted to SIGKILL. Every single time: 87 stops in the run of
/// 2026-09-29, 87 force kills.
///
/// That is not merely slow teardown. A container killed outright leaves its
/// published port bound for a while, and Docker's ephemeral allocator walks
/// the range in order and comes back round to it: 41 collisions in that run
/// ("failed to bind host port 0.0.0.0:37906/tcp: address already in use").
/// A container whose port cannot be bound exits, and `docker port` on an
/// exited container fails -- which is how nine exercises out of fifty-five
/// died on "failed to get host port after starting container" without a
/// single line in the daemon's own log.
///
/// SIGINT as well as SIGTERM, so the same path serves a container run in the
/// foreground during development.
async fn shutdown_signal() {
    use tokio::signal::unix::{SignalKind, signal};

    let terminate = async {
        match signal(SignalKind::terminate()) {
            Ok(mut stream) => {
                stream.recv().await;
            }
            // Nothing to fall back on, and exiting here would stop the server
            // rather than leave it running: wait for ever and let SIGKILL do
            // what it did before.
            Err(error) => {
                tracing::warn!(%error, "cannot listen for SIGTERM; stops will be forced");
                std::future::pending::<()>().await;
            }
        }
    };

    tokio::select! {
        _ = terminate => {}
        _ = tokio::signal::ctrl_c() => {}
    }

    info!("shutting down");
}

#[cfg(test)]
mod tests {
    #[test]
    fn empty_working_directory_defaults_to_workspace() {
        assert_eq!(effective_working_dir(""), "/workspace");
        assert_eq!(effective_working_dir("   "), "/workspace");
        assert_eq!(
            effective_working_dir("/workspace/project"),
            "/workspace/project"
        );
    }

    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    fn app() -> Router {
        Router::new().route("/edit", post(edit_file))
    }

    async fn post_edit(app: &Router, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/edit")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        (status, json)
    }

    fn sha256_of(content: &str) -> String {
        short_sha(content)
    }

    #[tokio::test]
    async fn test_edit_replace_range() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.txt");
        let original = "line1\nline2\nline3\nline4\n";
        std::fs::write(&file, original).unwrap();
        let sha = sha256_of(original);

        let (status, json) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 2,
                "end_line": 3,
                "new_content": "replaced2\nreplaced3\n",
                "if_sha": sha
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], true);
        assert!(json["sha256"].as_str().is_some());

        let content = std::fs::read_to_string(&file).unwrap();
        assert_eq!(content, "line1\nreplaced2\nreplaced3\nline4\n");
    }

    #[tokio::test]
    async fn test_edit_sha_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.txt");
        std::fs::write(&file, "hello\nworld\n").unwrap();

        let (status, json) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 1,
                "end_line": 1,
                "new_content": "hi\n",
                "if_sha": "wrong_sha"
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], false);
        assert!(json["error"].as_str().unwrap().contains("sha mismatch"));
        assert!(json["sha256"].as_str().is_some());
        assert!(json["content"].is_null()); // no content returned on mismatch

        // File unchanged
        let content = std::fs::read_to_string(&file).unwrap();
        assert_eq!(content, "hello\nworld\n");
    }

    #[tokio::test]
    async fn test_edit_insert_before_line() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.txt");
        let original = "line1\nline2\nline3\n";
        std::fs::write(&file, original).unwrap();
        let sha = sha256_of(original);

        // Insert before line 2: start_line=2, end_line=1
        let (status, json) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 2,
                "end_line": 1,
                "new_content": "inserted\n",
                "if_sha": sha
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], true);

        let content = std::fs::read_to_string(&file).unwrap();
        assert_eq!(content, "line1\ninserted\nline2\nline3\n");
    }

    #[tokio::test]
    async fn test_edit_delete_lines() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.txt");
        let original = "line1\nline2\nline3\nline4\n";
        std::fs::write(&file, original).unwrap();
        let sha = sha256_of(original);

        let (status, json) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 2,
                "end_line": 3,
                "new_content": "",
                "if_sha": sha
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], true);

        let content = std::fs::read_to_string(&file).unwrap();
        assert_eq!(content, "line1\nline4\n");
    }

    #[tokio::test]
    async fn test_edit_append_at_eof() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.txt");
        let original = "line1\nline2\n";
        std::fs::write(&file, original).unwrap();
        let sha = sha256_of(original);

        // Append: start_line=3 (total+1), end_line=2 (total)
        let (status, json) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 3,
                "end_line": 2,
                "new_content": "line3\n",
                "if_sha": sha
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], true);

        let content = std::fs::read_to_string(&file).unwrap();
        assert_eq!(content, "line1\nline2\nline3\n");
    }

    #[tokio::test]
    async fn test_edit_single_line() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.txt");
        let original = "aaa\nbbb\nccc\n";
        std::fs::write(&file, original).unwrap();
        let sha = sha256_of(original);

        let (status, json) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 2,
                "end_line": 2,
                "new_content": "zzz\n",
                "if_sha": sha
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], true);

        let content = std::fs::read_to_string(&file).unwrap();
        assert_eq!(content, "aaa\nzzz\nccc\n");
    }

    #[tokio::test]
    async fn test_edit_out_of_range() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.txt");
        let original = "line1\nline2\n";
        std::fs::write(&file, original).unwrap();
        let sha = sha256_of(original);

        let (status, json) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 1,
                "end_line": 10,
                "new_content": "x\n",
                "if_sha": sha
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], false);
        assert!(json["error"].as_str().unwrap().contains("out of range"));
    }

    #[tokio::test]
    async fn test_edit_chained_sha() {
        // Verify that the returned sha can be used for a second edit
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.txt");
        let original = "aaa\nbbb\nccc\n";
        std::fs::write(&file, original).unwrap();
        let sha = sha256_of(original);

        // First edit
        let (_, json1) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 1,
                "end_line": 1,
                "new_content": "xxx\n",
                "if_sha": sha
            }),
        )
        .await;
        assert_eq!(json1["success"], true);
        let sha2 = json1["sha256"].as_str().unwrap();

        // Second edit using returned sha
        let (_, json2) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 3,
                "end_line": 3,
                "new_content": "yyy\n",
                "if_sha": sha2
            }),
        )
        .await;
        assert_eq!(json2["success"], true);

        let content = std::fs::read_to_string(&file).unwrap();
        assert_eq!(content, "xxx\nbbb\nyyy\n");
    }

    #[tokio::test]
    async fn test_edit_rejects_unbalanced_braces() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.rs");
        let original = "fn hello() {\n    println!(\"hi\");\n}\n";
        std::fs::write(&file, original).unwrap();
        let sha = sha256_of(original);

        // Edit that removes the closing brace
        let (status, json) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 3,
                "end_line": 3,
                "new_content": "    println!(\"bye\");\n",
                "if_sha": sha
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], false);
        assert_eq!(json["sha256"], short_sha(original));
        assert!(
            json["error"]
                .as_str()
                .unwrap()
                .contains("unbalanced braces")
        );

        // File should be unchanged
        let content = std::fs::read_to_string(&file).unwrap();
        assert_eq!(content, original);
    }

    #[tokio::test]
    async fn test_edit_allows_balanced_braces() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.rs");
        let original = "fn hello() {\n    println!(\"hi\");\n}\n";
        std::fs::write(&file, original).unwrap();
        let sha = sha256_of(original);

        // Edit that keeps braces balanced
        let (status, json) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 2,
                "end_line": 2,
                "new_content": "    println!(\"bye\");\n",
                "if_sha": sha
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], true);
    }

    #[tokio::test]
    async fn test_edit_skips_brace_check_for_non_brace_files() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.txt");
        let original = "hello {\nworld\n}\n";
        std::fs::write(&file, original).unwrap();
        let sha = sha256_of(original);

        // Remove closing brace — should be allowed for .txt files
        let (status, json) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 3,
                "end_line": 3,
                "new_content": "!\n",
                "if_sha": sha
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], true);
    }

    #[tokio::test]
    async fn test_edit_allows_fix_on_already_unbalanced() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.rs");
        // Original is already unbalanced (missing closing brace)
        let original = "fn hello() {\n    println!(\"hi\");\n";
        std::fs::write(&file, original).unwrap();
        let sha = sha256_of(original);

        // Add a closing brace — should be allowed even though result is still being edited
        let (status, json) = post_edit(
            &app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "start_line": 3,
                "end_line": 2,
                "new_content": "}\n",
                "if_sha": sha
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], true);
    }

    // --- find_block integration tests ---

    fn find_block_app() -> Router {
        Router::new().route("/find-block", post(find_block_handler))
    }

    async fn post_find_block(
        app: &Router,
        body: serde_json::Value,
    ) -> (StatusCode, serde_json::Value) {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/find-block")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        (status, json)
    }

    #[tokio::test]
    async fn test_find_block_success() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.rs");
        std::fs::write(&file, "fn hello() {\n    println!(\"hi\");\n}\n").unwrap();

        let (status, json) = post_find_block(
            &find_block_app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "query": "println"
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], true);
        assert_eq!(json["matches_found"], 1);
        assert_eq!(json["start_line"], 1);
        assert_eq!(json["end_line"], 3);
        assert!(json["sha256"].as_str().is_some());
        assert!(json["content"].as_str().unwrap().contains("println"));
        assert_eq!(json["mode"], "brace_block");
    }

    #[tokio::test]
    async fn test_find_block_query_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.rs");
        std::fs::write(&file, "fn hello() {}\n").unwrap();

        let (status, json) = post_find_block(
            &find_block_app(),
            serde_json::json!({
                "path": file.to_str().unwrap(),
                "query": "nonexistent"
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], false);
        assert_eq!(json["error_code"], "QUERY_NOT_FOUND");
    }

    #[tokio::test]
    async fn test_find_block_file_not_found() {
        let (status, json) = post_find_block(
            &find_block_app(),
            serde_json::json!({
                "path": "/nonexistent/file.rs",
                "query": "hello"
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["success"], false);
        assert_eq!(json["error_code"], "FILE_NOT_FOUND");
    }
}

#[cfg(test)]
mod edit_file_tests {
    use super::*;
    use std::io::Write;

    /// Ten numbered lines, and the sha the tool will demand.
    fn fixture() -> (tempfile::NamedTempFile, String, String) {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        let body: String = (1..=10).map(|n| format!("ligne {n}\n")).collect();
        f.write_all(body.as_bytes()).unwrap();
        let path = f.path().to_string_lossy().to_string();
        let sha = short_sha(&body);
        (f, path, sha)
    }

    fn req(path: &str, sha: &str, start: usize, end: usize, body: &str) -> EditFileRequest {
        EditFileRequest {
            path: path.to_string(),
            start_line: start,
            end_line: end,
            new_content: body.to_string(),
            if_sha: sha.to_string(),
            allow_delete: false,
        }
    }

    /// The damage of 2026-09-19: an insert expressed as a replace, sixteen
    /// lines gone. Here eight go, and the tool refuses.
    #[tokio::test]
    async fn a_net_deletion_is_refused_and_the_refusal_names_the_way_out() {
        let (_f, path, sha) = fixture();
        let r = edit_file(Json(req(&path, &sha, 2, 10, "remplacement"))).await;
        assert!(!r.success);
        assert_eq!(r.sha256.as_deref(), Some(sha.as_str()));
        let err = r.error.clone().unwrap();
        assert!(err.contains("allow_delete=true"), "{err}");
        assert!(
            err.contains("end_line=1"),
            "must say how to insert instead: {err}"
        );
        // And nothing was written.
        let after = std::fs::read_to_string(&path).unwrap();
        assert!(after.contains("ligne 10"), "the file was modified anyway");
    }

    #[tokio::test]
    async fn the_same_edit_goes_through_when_it_says_it_meant_to() {
        let (_f, path, sha) = fixture();
        let mut rq = req(&path, &sha, 2, 10, "remplacement");
        rq.allow_delete = true;
        let r = edit_file(Json(rq)).await;
        assert!(r.success, "{:?}", r.error);
        let after = std::fs::read_to_string(&path).unwrap();
        assert!(!after.contains("ligne 10"));
    }

    /// Replacing four lines with one is ordinary. Asking for a flag every time
    /// would put friction on the main path.
    #[tokio::test]
    async fn a_small_net_deletion_needs_no_flag() {
        let (_f, path, sha) = fixture();
        let r = edit_file(Json(req(&path, &sha, 2, 5, "un\ndeux"))).await;
        assert!(r.success, "{:?}", r.error);
    }

    /// An insert removes nothing, so the guard must not fire whatever its size.
    #[tokio::test]
    async fn an_insert_is_never_a_deletion() {
        let (_f, path, sha) = fixture();
        let r = edit_file(Json(req(&path, &sha, 3, 2, "a\nb\nc"))).await;
        assert!(r.success, "{:?}", r.error);
        let after = std::fs::read_to_string(&path).unwrap();
        assert!(after.contains("ligne 10"), "an insert must keep every line");
        let diff = r.diff.clone().unwrap();
        assert!(
            diff.lines()
                .all(|l| !l.starts_with('-') || l.starts_with("--")),
            "{diff}"
        );
    }

    /// The error raymond hit said the rule and not what to do about it.
    #[tokio::test]
    async fn an_impossible_range_explains_both_intents() {
        let (_f, path, sha) = fixture();
        // Dans les bornes du fichier, sinon c'est le contrôle de portée qui
        // répond en premier — et lui dit déjà ce qu'il faut.
        let r = edit_file(Json(req(&path, &sha, 6, 4, "x"))).await;
        assert!(!r.success);
        let err = r.error.clone().unwrap();
        assert!(err.contains("INSERT"), "{err}");
        assert!(err.contains("REPLACE"), "{err}");
    }

    /// A sha proves something changed, never what.
    #[tokio::test]
    async fn success_returns_what_the_edit_actually_did() {
        let (_f, path, sha) = fixture();
        let r = edit_file(Json(req(&path, &sha, 4, 5, "neuf"))).await;
        assert!(r.success, "{:?}", r.error);
        let diff = r.diff.clone().unwrap();
        assert!(diff.starts_with("@@ -4,2 +4,1 @@"), "{diff}");
        assert!(diff.contains("-ligne 4"), "{diff}");
        assert!(diff.contains("-ligne 5"), "{diff}");
        assert!(diff.contains("+neuf"), "{diff}");
    }
}

#[cfg(test)]
mod find_block_tree_tests {
    use super::{FIND_BLOCK_MAX_FILES, FindBlockRequest, find_block_in_tree};

    fn tree() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("src/nested")).unwrap();
        std::fs::write(
            root.path().join("src/greeter.rs"),
            "fn greet(name: &str) -> String {\n    format!(\"hi {name}\")\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.path().join("src/nested/caller.rs"),
            "fn main() {\n    println!(\"{}\", greet(\"world\"));\n}\n",
        )
        .unwrap();
        std::fs::write(root.path().join("README.md"), "greet is in src\n").unwrap();
        root
    }

    fn request(root: &std::path::Path, query: &str, glob: Option<&str>) -> FindBlockRequest {
        FindBlockRequest {
            path: root.display().to_string(),
            query: query.to_string(),
            occurrence: None,
            max_lines: None,
            glob: glob.map(str::to_string),
        }
    }

    /// One block per file, with the line numbers and sha an edit needs — the
    /// whole point of answering with blocks rather than with grep lines.
    #[test]
    fn a_directory_search_returns_a_block_per_file() {
        let root = tree();
        let answer = find_block_in_tree(&request(root.path(), "greet", Some("*.rs")), 120).0;
        assert!(answer.success);
        let files = answer.files.expect("files");
        assert_eq!(files.len(), 2, "both .rs files match");
        // Sorted walk, so the order is the same on every run.
        assert!(
            files[0].path.ends_with("src/greeter.rs"),
            "{:?}",
            files[0].path
        );
        assert!(files[1].path.ends_with("src/nested/caller.rs"));
        // Line numbers are 1-based and the content carries them.
        assert_eq!(files[0].start_line, 1);
        assert!(
            files[0].content.starts_with("1\tfn greet"),
            "{}",
            files[0].content
        );
        assert!(!files[0].sha256.is_empty());
    }

    /// The glob is the only way to keep a search on a real repository small,
    /// so it must actually exclude.
    #[test]
    fn the_glob_excludes() {
        let root = tree();
        let answer = find_block_in_tree(&request(root.path(), "greet", Some("*.md")), 120).0;
        let files = answer.files.expect("files");
        assert_eq!(files.len(), 1);
        assert!(files[0].path.ends_with("README.md"));
    }

    /// A miss names how much was looked at, or the agent cannot tell "not
    /// there" from "not looked for".
    #[test]
    fn a_miss_says_how_many_files_it_read() {
        let root = tree();
        let answer = find_block_in_tree(&request(root.path(), "no_such_symbol", None), 120).0;
        assert!(!answer.success);
        assert_eq!(answer.error_code.as_deref(), Some("QUERY_NOT_FOUND"));
        assert_eq!(answer.files_searched, Some(3));
        assert!(answer.error.unwrap().contains("3 files"));
    }

    /// The cap must be reported, not silently applied: a partial answer that
    /// looks complete is how an agent concludes a symbol is used twice when it
    /// is used fifty times.
    #[test]
    fn hitting_the_cap_says_so() {
        let root = tempfile::tempdir().unwrap();
        for i in 0..(FIND_BLOCK_MAX_FILES + 5) {
            std::fs::write(root.path().join(format!("f{i}.rs")), "fn greet() {}\n").unwrap();
        }
        let answer = find_block_in_tree(&request(root.path(), "greet", Some("*.rs")), 120).0;
        assert_eq!(answer.files.map(|f| f.len()), Some(FIND_BLOCK_MAX_FILES));
        assert_eq!(answer.truncated, Some(true));
    }
}
