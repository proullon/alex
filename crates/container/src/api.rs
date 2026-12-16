use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tracing::debug;

/// Skill metadata/body transport, independent of shell output truncation.
pub async fn skills(base_url: &str, request: &serde_json::Value) -> Result<serde_json::Value> {
    reqwest::Client::new()
        .post(format!("{base_url}/skills"))
        .timeout(std::time::Duration::from_secs(15))
        .json(request)
        .send()
        .await
        .context("skill service unavailable; rebuild the agent image")?
        .error_for_status()
        .context("skill endpoint unavailable; recreate the agent container")?
        .json()
        .await
        .context("invalid skill service response")
}

#[derive(Debug, Serialize)]
pub struct ExecRequest {
    /// A shell command line. Empty when `argv` carries the call instead.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub command: String,
    /// A program and its arguments, run without a shell.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub argv: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub working_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    /// Who asked for this command: `tool` when an agent called it out of its
    /// tool loop, `shell` when a human typed it.
    ///
    /// The container runs the same thing either way — this exists so the two
    /// are separable in metrics and logs, and so a future policy can treat
    /// them differently without having to guess from the command line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ExecResult {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
    pub timed_out: bool,
}

/// Remove terminal escape sequences from captured output.
///
/// Applied at this boundary rather than at the display end because the text
/// does not only get displayed: it is stored in the conversation, replayed to
/// the model on every following turn, and counted against the context window.
/// A colourised `tracing` line spends tokens on `\u{1b}[32m` and teaches the
/// model nothing.
///
/// Most tools already drop colour when their output is a pipe, which is why
/// `cargo` comes back clean. What does not are the programs that decide from
/// an env var or force it outright, and anything that replays a log someone
/// else colourised -- on 2026-09-26 the alex conversation filled with
/// `[0m [32m INFO[0m [2m`, which is `tracing_subscriber` output the agent had
/// captured.
///
/// Removes CSI (`ESC [ ... final`), OSC (`ESC ] ... BEL` or `ST`) and the
/// two-byte escapes; keeps every printable character and every newline, so
/// line structure survives untouched.
pub fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            out.push(c);
            continue;
        }
        match chars.next() {
            // CSI: parameters and intermediates, then one final byte.
            Some('[') => {
                for c in chars.by_ref() {
                    if ('\u{40}'..='\u{7e}').contains(&c) {
                        break;
                    }
                }
            }
            // OSC: ends at BEL, or at ST (ESC \).
            Some(']') => {
                while let Some(c) = chars.next() {
                    if c == '\u{7}' {
                        break;
                    }
                    if c == '\u{1b}' && chars.peek() == Some(&'\\') {
                        chars.next();
                        break;
                    }
                }
            }
            // Anything else is a two-byte escape; the pair is dropped.
            _ => {}
        }
    }
    out
}

impl ExecResult {
    fn cleaned(mut self) -> Self {
        self.stdout = strip_ansi(&self.stdout);
        self.stderr = strip_ansi(&self.stderr);
        self
    }
}

pub async fn health_check(base_url: &str) -> Result<bool> {
    let url = format!("{base_url}/health");
    let resp = reqwest::Client::new()
        .get(&url)
        .timeout(std::time::Duration::from_secs(5))
        .send()
        .await;
    match resp {
        Ok(r) => Ok(r.status().is_success()),
        Err(_) => Ok(false),
    }
}

/// Run a program and its arguments **without a shell**.
///
/// The binary is `argv[0]` and the caller chooses it — in practice from the
/// name of the tool the agent invoked, never from anything the model wrote.
/// The model supplies only the arguments, and no argument can become a
/// command because nothing parses them.
pub async fn exec_argv(
    base_url: &str,
    argv: &[String],
    working_dir: Option<&str>,
    timeout_secs: Option<u64>,
) -> Result<ExecResult> {
    let _t = crate::metrics::OpTimer::exec("argv");
    let url = format!("{base_url}/exec");
    debug!(url, ?argv, "sending argv exec request");

    let req = ExecRequest {
        command: String::new(),
        argv: argv.to_vec(),
        origin: Some("tool".to_string()),
        working_dir: working_dir.map(|s| s.to_string()),
        timeout_secs,
    };

    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .json(&req)
        .send()
        .await
        .context("failed to send argv exec request")?;

    resp.json()
        .await
        .map(ExecResult::cleaned)
        .context("failed to parse exec response")
}

pub async fn exec(
    base_url: &str,
    command: &str,
    working_dir: Option<&str>,
    timeout_secs: Option<u64>,
) -> Result<ExecResult> {
    exec_with_origin(base_url, command, working_dir, timeout_secs, "tool").await
}

/// Run a shell command, recording who asked for it.
///
/// `origin` does not change what the container does: the same `sh -c` runs
/// either way. It separates the two in metrics and in the container's log, so
/// a command a human typed is not counted as agent tool use — and so the
/// distinction exists in the wire format the day it needs to carry a policy.
pub async fn exec_with_origin(
    base_url: &str,
    command: &str,
    working_dir: Option<&str>,
    timeout_secs: Option<u64>,
    origin: &str,
) -> Result<ExecResult> {
    let _t = crate::metrics::OpTimer::exec(match origin {
        "shell" => "shell",
        _ => "run_command",
    });
    let url = format!("{base_url}/exec");
    debug!(url, command, origin, "sending exec request");

    let req = ExecRequest {
        command: command.to_string(),
        argv: Vec::new(),
        working_dir: working_dir.map(|s| s.to_string()),
        timeout_secs,
        origin: Some(origin.to_string()),
    };

    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .json(&req)
        .send()
        .await
        .context("failed to send exec request")?;

    let result: ExecResult = resp
        .json::<ExecResult>()
        .await
        .map(ExecResult::cleaned)
        .context("failed to parse exec response")?;

    debug!(
        exit_code = result.exit_code,
        timed_out = result.timed_out,
        "exec result"
    );
    Ok(result)
}

#[derive(Debug, Serialize)]
pub struct WriteFileRequest {
    pub path: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub if_sha: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct WriteFileResult {
    pub success: bool,
    pub bytes_written: usize,
    #[serde(default)]
    pub existing_content: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    pub error: Option<String>,
}

pub async fn write_file(
    base_url: &str,
    path: &str,
    content: &str,
    if_sha: Option<&str>,
) -> Result<WriteFileResult> {
    let _t = crate::metrics::OpTimer::file_tool("write_file");
    let url = format!("{base_url}/write");
    debug!(
        url,
        path,
        content_len = content.len(),
        "sending write_file request"
    );

    let req = WriteFileRequest {
        path: path.to_string(),
        content: content.to_string(),
        if_sha: if_sha.map(|s| s.to_string()),
    };

    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .json(&req)
        .send()
        .await
        .context("failed to send write_file request")?;

    let result: WriteFileResult = resp
        .json()
        .await
        .context("failed to parse write_file response")?;

    debug!(
        success = result.success,
        bytes = result.bytes_written,
        "write_file result"
    );
    Ok(result)
}

#[derive(Debug, Serialize)]
pub struct EditFileRequest {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub new_content: String,
    pub if_sha: String,
    /// The edit is meant to remove lines, so the container's net-deletion
    /// guard should stand aside.
    ///
    /// It has to travel: the guard lives in command-agent and the flag comes
    /// from the model, so every layer in between has to carry it. Until
    /// 2026-09-21 none of them did — the tool schema advertised it and the
    /// refusal told the model to set it, which it then did, three times in a
    /// row, to the same refusal.
    #[serde(default)]
    pub allow_delete: bool,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct EditFileResult {
    pub success: bool,
    #[serde(default)]
    pub sha256: Option<String>,
    pub error: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
}

#[allow(clippy::too_many_arguments)]
pub async fn edit_file(
    base_url: &str,
    path: &str,
    start_line: usize,
    end_line: usize,
    new_content: &str,
    if_sha: &str,
    allow_delete: bool,
) -> Result<EditFileResult> {
    let _t = crate::metrics::OpTimer::file_tool("edit_file");
    let url = format!("{base_url}/edit");
    debug!(url, path, start_line, end_line, "sending edit_file request");

    let req = EditFileRequest {
        path: path.to_string(),
        start_line,
        end_line,
        new_content: new_content.to_string(),
        if_sha: if_sha.to_string(),
        allow_delete,
    };

    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .json(&req)
        .send()
        .await
        .context("failed to send edit_file request")?;

    let result: EditFileResult = resp
        .json()
        .await
        .context("failed to parse edit_file response")?;

    debug!(success = result.success, "edit_file result");
    Ok(result)
}

#[derive(Debug, Serialize)]
pub struct ReadFileRequest {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ReadFileResult {
    pub success: bool,
    pub content: String,
    pub total_lines: usize,
    pub lines_returned: usize,
    #[serde(default)]
    pub sha256: String,
    pub error: Option<String>,
}

/// Current sha of each path, or `None` where no readable file is there.
///
/// Asked after a command so the daemon can drop what the workspace no longer
/// matches. Only the paths it holds: hashing the workspace would walk
/// `target/` every time.
///
/// An older image has no `/shas` route. That answers 404, and the error
/// surfaces rather than being read as "nothing changed" -- silently keeping a
/// stale file would be worse than not having the feature.
pub async fn shas(
    base_url: &str,
    paths: &[String],
) -> Result<std::collections::BTreeMap<String, Option<String>>> {
    #[derive(Serialize)]
    struct ShasRequest<'a> {
        paths: &'a [String],
    }
    #[derive(Deserialize)]
    struct ShasResponse {
        shas: std::collections::BTreeMap<String, Option<String>>,
    }

    if paths.is_empty() {
        return Ok(std::collections::BTreeMap::new());
    }
    let url = format!("{base_url}/shas");
    let resp = reqwest::Client::new()
        .post(&url)
        .json(&ShasRequest { paths })
        .send()
        .await
        .context("failed to send shas request")?;
    if !resp.status().is_success() {
        let status = resp.status();
        anyhow::bail!("shas request failed ({status})");
    }
    let parsed: ShasResponse = resp.json().await.context("failed to parse shas response")?;
    Ok(parsed.shas)
}

pub async fn read_file(
    base_url: &str,
    path: &str,
    offset: Option<usize>,
    limit: Option<usize>,
) -> Result<ReadFileResult> {
    let _t = crate::metrics::OpTimer::file_tool("read_file");
    let url = format!("{base_url}/read");
    debug!(url, path, ?offset, ?limit, "sending read_file request");

    let req = ReadFileRequest {
        path: path.to_string(),
        offset,
        limit,
    };

    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .json(&req)
        .send()
        .await
        .context("failed to send read_file request")?;

    let result: ReadFileResult = resp
        .json()
        .await
        .context("failed to parse read_file response")?;

    debug!(
        success = result.success,
        total_lines = result.total_lines,
        lines_returned = result.lines_returned,
        "read_file result"
    );
    Ok(result)
}

#[derive(Debug, Serialize)]
pub struct FindBlockRequest {
    pub path: String,
    pub query: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occurrence: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_lines: Option<usize>,
    /// File-name filter when `path` is a directory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub glob: Option<String>,
}

/// One file's block, when the search covered a directory.
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct FindBlockFile {
    pub path: String,
    pub sha256: String,
    pub start_line: usize,
    pub end_line: usize,
    pub matches_found: usize,
    pub mode: String,
    pub content: String,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct FindBlockResult {
    pub success: bool,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub matches_found: Option<usize>,
    #[serde(default)]
    pub selected_occurrence: Option<usize>,
    #[serde(default)]
    pub start_line: Option<usize>,
    #[serde(default)]
    pub end_line: Option<usize>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub error_code: Option<String>,
    pub error: Option<String>,
    /// One entry per file when `path` named a directory. `default` so an
    /// older container image still deserialises.
    #[serde(default)]
    pub files: Option<Vec<FindBlockFile>>,
    #[serde(default)]
    pub files_searched: Option<usize>,
    #[serde(default)]
    pub truncated: Option<bool>,
}

pub async fn find_block(
    base_url: &str,
    path: &str,
    query: &str,
    occurrence: Option<usize>,
    max_lines: Option<usize>,
    glob: Option<&str>,
) -> Result<FindBlockResult> {
    let _t = crate::metrics::OpTimer::file_tool("find_block");
    let url = format!("{base_url}/find-block");
    debug!(
        url,
        path,
        query,
        ?occurrence,
        ?max_lines,
        "sending find_block request"
    );

    let req = FindBlockRequest {
        path: path.to_string(),
        query: query.to_string(),
        occurrence,
        max_lines,
        glob: glob.map(str::to_string),
    };

    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .json(&req)
        .send()
        .await
        .context("failed to send find_block request")?;

    let result: FindBlockResult = resp
        .json()
        .await
        .context("failed to parse find_block response")?;

    debug!(success = result.success, ?result.matches_found, "find_block result");
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exec_request_serialization() {
        let req = ExecRequest {
            command: "ls -la".to_string(),
            argv: Vec::new(),
            working_dir: Some("/workspace".to_string()),
            timeout_secs: Some(30),
            origin: None,
        };

        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["command"], "ls -la");
        assert_eq!(json["working_dir"], "/workspace");
        assert_eq!(json["timeout_secs"], 30);
    }

    #[test]
    fn test_exec_request_skip_none() {
        let req = ExecRequest {
            command: "pwd".to_string(),
            argv: Vec::new(),
            working_dir: None,
            timeout_secs: None,
            origin: None,
        };

        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["command"], "pwd");
        assert!(json.get("working_dir").is_none());
        assert!(json.get("timeout_secs").is_none());
    }
}

#[cfg(test)]
mod strip_ansi_tests {
    use super::strip_ansi;

    #[test]
    fn colour_goes_and_line_structure_stays() {
        // The exact shape seen in the alex conversation on 2026-09-26:
        // tracing_subscriber output the agent had captured and replayed.
        let logged = "\u{1b}[2m2026-09-26T19:13\u{1b}[0m \u{1b}[32m INFO\u{1b}[0m \u{1b}[2mcompacting\u{1b}[0m\nnext line\n";
        assert_eq!(
            strip_ansi(logged),
            "2026-09-26T19:13  INFO compacting\nnext line\n"
        );

        // Newlines, tabs and carriage returns are content, not escapes.
        assert_eq!(strip_ansi("a\n\tb\r\nc"), "a\n\tb\r\nc");
        // Text with no escape at all is returned unchanged.
        assert_eq!(strip_ansi("plain output"), "plain output");
    }

    #[test]
    fn the_other_escape_families_go_too() {
        // OSC terminated by BEL: a window title a program set on its way past.
        assert_eq!(strip_ansi("\u{1b}]0;title\u{7}kept"), "kept");
        // OSC terminated by ST (ESC backslash).
        assert_eq!(strip_ansi("\u{1b}]8;;http://x\u{1b}\\kept"), "kept");
        // Two-byte escape: ESC ( B, the charset selection screen dumps emit.
        assert_eq!(strip_ansi("\u{1b}(Bkept"), "Bkept");
        // A CSI with parameters and an intermediate byte.
        assert_eq!(strip_ansi("\u{1b}[38;5;208mo\u{1b}[0mk"), "ok");
        // An escape at the very end, with nothing following it, is dropped
        // rather than kept as a stray control character.
        assert_eq!(strip_ansi("done\u{1b}"), "done");
    }
}
