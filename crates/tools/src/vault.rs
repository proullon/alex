//! Read-only access to the user's Obsidian vault.
//!
//! A vault can be the source of truth for infrastructure — one hand-kept note
//! of 136k characters, to be read before answering anything about the
//! machines. Local models otherwise invent: asked the
//! weather, `host` and `companion` both produced a temperature. An agent that
//! can grep the vault answers from it instead.
//!
//! Three properties hold, and each exists because of something already gone
//! wrong elsewhere in this codebase:
//!
//! - **Read-only, no exception.** The vault is hand-curated. There is no write
//!   path here at all, so no prompt can talk one into existence.
//! - **Allowlist, not denylist.** A vault holds personal notes and dailies
//!   beside the reference ones. A denylist exposes every new personal note by
//!   default until someone remembers to exclude it.
//! - **Daemon-side, not in the container.** The agent container runs arbitrary
//!   shell; a personal vault has no business being mounted into it.
//!
//! The configured root must be a path outside `/home`, never a symlink into
//! it. alexd runs as `User=alex` with `ProtectHome=true`, so anything resolved
//! through `/home` is inaccessible and would fail at run time with a confusing
//! "not found".

use llm::{Tool, ToolCall, ToolFunction};
use serde::Deserialize;
use std::path::{Component, Path, PathBuf};
use tracing::{info, warn};

/// Where the config lives. Absent means the vault tools are simply unavailable,
/// the same way a missing `infra.toml` disables monitoring rather than stopping
/// the daemon.
const VAULT_CONFIG_PATH: &str = "/var/lib/alex/vault.toml";

/// Lines shown either side of a match.
///
/// Two, because in these notes a fact and its subject are usually adjacent: an
/// id under the sentence that names it, a value under its heading. Wider costs
/// context for little gain -- 40 matches at 5 lines each is already 200 lines.
const CONTEXT_LINES: u32 = 2;

/// Cap on what one search *shows*, so a common word cannot flood the context.
///
/// The caller truncates to this and says how many were found, because silent
/// truncation is what made a frequent term useless: the agent could not tell a
/// complete answer from the first 40 lines of a 46-line result.
pub const MAX_MATCHES: usize = 40;

/// Per-file cap, the same for every pass.
///
/// It used to be 5 for the phrase and every-term passes, on the reasoning that
/// they are already selective. That was wrong, and it is what made the vault
/// agent unreliable: a *distinctive* term is selective, a *frequent* one is
/// not, and nothing distinguishes them when the query is written.
///
/// One note held 46 occurrences of "Syncthing". A cap of 5 returned the first
/// five, all above line 65, and never the line 1537 that carries the answer.
/// The agent was not choosing badly among four folder ids -- it was never shown
/// the right one, and answered with the best of what it had been given.
///
/// Ripgrep stops per file in file order, so a low cap silently truncates by
/// position rather than relevance. Ranking then sorts only what survived.
const PER_FILE_MAX_COUNT: u32 = 400;

/// Cap on one read. A note can be ~136k characters against a 16k window, so
/// windowing is mandatory rather than a nicety.
const MAX_READ_CHARS: usize = 4000;

#[derive(Debug, Clone, Deserialize)]
pub struct VaultConfig {
    /// Absolute path to the vault. Must be the real directory, not a symlink
    /// under /home — see the module note on ProtectHome.
    pub root: PathBuf,
    /// Files and directories the agent may see, relative to `root`.
    #[serde(default)]
    pub allow: Vec<String>,
}

impl VaultConfig {
    /// Load the config, or `None` when there is none.
    ///
    /// A malformed file is reported and treated as absent: a typo in a config
    /// should cost the feature, not the daemon.
    pub fn load() -> Option<Self> {
        let raw = std::fs::read_to_string(VAULT_CONFIG_PATH).ok()?;
        match toml::from_str::<VaultConfig>(&raw) {
            Ok(cfg) => {
                if cfg.allow.is_empty() {
                    warn!("vault.toml has an empty allow list; no note is readable");
                }
                info!(
                    root = %cfg.root.display(),
                    entries = cfg.allow.len(),
                    "vault configured, read-only"
                );
                Some(cfg)
            }
            Err(e) => {
                warn!(error = %e, "vault.toml is malformed, vault tools disabled");
                None
            }
        }
    }

    /// Resolve a caller-supplied path to a real file inside the allowlist.
    ///
    /// Rejects, in order: absolute paths, any `..` component, anything that
    /// escapes the root once symlinks are resolved, and anything outside the
    /// allowlist. The symlink check is the one that matters: the vault is full
    /// of them, and `canonicalize` is what stops one pointing at `~/.ssh`.
    pub fn resolve(&self, requested: &str) -> Result<PathBuf, String> {
        let rel = Path::new(requested.trim().trim_start_matches("./"));

        if rel.is_absolute() {
            return Err(format!(
                "path must be relative to the vault, got absolute {requested}"
            ));
        }
        if rel.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err("path may not contain ..".to_string());
        }

        let joined = self.root.join(rel);
        let real = joined
            .canonicalize()
            .map_err(|e| format!("no such note {requested}: {e}"))?;
        let root_real = self
            .root
            .canonicalize()
            .map_err(|e| format!("vault root {} is unreadable: {e}", self.root.display()))?;

        // Prefix test with a component boundary. A bare `starts_with` on strings
        // would accept `/srv/vault-private`, which is the same mistake
        // the agent scratch gate had to defend against with `/alexander.md`,
        // back when `/alex` was a prefix something could look like.
        if !real.starts_with(&root_real) {
            return Err("path escapes the vault".to_string());
        }
        let inside = real.strip_prefix(&root_real).unwrap_or(&real);

        if !self.is_allowed(inside) {
            return Err(format!(
                "{} is outside the allowed set ({})",
                inside.display(),
                self.allow.join(", ")
            ));
        }
        Ok(real)
    }

    /// True when `rel` is an allowed entry, or sits under an allowed directory.
    ///
    /// Compares component-wise rather than by string prefix, so an allow entry
    /// of `projects` does not also admit `projects-private`.
    pub fn is_allowed(&self, rel: &Path) -> bool {
        self.allow.iter().any(|entry| {
            let allowed = Path::new(entry.trim_matches('/'));
            rel == allowed || rel.starts_with(allowed)
        })
    }

    /// Every allowed entry that exists, as paths relative to the root.
    pub fn allowed_roots(&self) -> Vec<PathBuf> {
        self.allow
            .iter()
            .map(|e| self.root.join(e.trim_matches('/')))
            .filter(|p| p.exists())
            .collect()
    }
}

/// One search hit.
#[derive(Debug)]
pub struct Match {
    pub path: String,
    pub line: usize,
    /// The matching line alone. Ranking counts terms in this, not in the
    /// context, so a neighbour cannot inflate a weak hit.
    pub text: String,
    /// The match with `CONTEXT_LINES` either side, as (line number, text).
    ///
    /// The reason this exists: a hit on `FolderID: qzkvw-k3s` says nothing
    /// about *which* folder. The line above reads "share a folder between all
    /// k3s nodes", and without it the agent had to guess that the answer lived
    /// next door -- which it got wrong about half the time, picking one of the
    /// three other real Syncthing ids in the same note.
    pub context: Vec<(usize, String)>,
}

/// Search the allowed subset for `query`.
///
/// Shells out to ripgrep rather than walking the tree here: it is already on
/// the box, it honours binary detection, and it is markedly faster over 65 MB.
/// Only the allowed roots are passed as search paths, so the allowlist is
/// enforced by what ripgrep is pointed at as well as by `resolve`.
pub fn search(cfg: &VaultConfig, query: &str) -> Result<Vec<Match>, String> {
    let query = query.trim();
    if query.is_empty() {
        return Err("empty query".to_string());
    }
    let roots = cfg.allowed_roots();
    if roots.is_empty() {
        return Err("no allowed path exists in the vault".to_string());
    }

    let root_real = cfg.root.canonicalize().unwrap_or_else(|_| cfg.root.clone());

    let terms: Vec<String> = query
        .split_whitespace()
        .filter(|w| w.chars().count() >= 2)
        .take(6) // a lookahead per term; more than six is a pathological regex
        .map(regex_escape)
        .collect();

    // Three passes, each tried only when the previous found nothing.
    //
    // Emptiness is judged on the *parsed hits*, never on ripgrep's output:
    // under --json it emits a summary event even for zero matches, so the raw
    // output is never empty and testing it silently disabled both fallbacks.
    //
    // 1. The literal phrase. Right for a distinctive token like `qzkvw`.
    let mut hits = parse_rg_json(
        &run_rg(&[query.to_string()], &roots, false, PER_FILE_MAX_COUNT)?,
        &root_real,
    );

    // 2. Every term on the same line. Models do not write search terms, they
    //    write questions: the first real use of this tool asked for "Syncthing
    //    dossier partagé k3s", which exists nowhere as a phrase.
    if hits.is_empty() && terms.len() > 1 {
        let pattern: String = terms.iter().map(|t| format!("(?=.*{t})")).collect();
        hits = parse_rg_json(
            &run_rg(&[pattern], &roots, true, PER_FILE_MAX_COUNT)?,
            &root_real,
        );
    }

    // 3. Any term, ranked by how many distinct terms the line carries.
    //
    //    Requiring every term is too strict for this vault, which is bilingual:
    //    the prose is French but quotes English sources, so "k3s syncthing
    //    dossier" matches nothing on a line reading "share a folder between all
    //    k3s nodes" -- the answer, two of its words in the wrong language.
    let mut ranked = false;
    if hits.is_empty() && terms.len() > 1 {
        hits = parse_rg_json(
            &run_rg(&terms, &roots, false, PER_FILE_MAX_COUNT)?,
            &root_real,
        );
        ranked = true;
    }

    if ranked {
        // Most terms first; a line carrying two of three beats one carrying one.
        let lower: Vec<String> = terms.iter().map(|t| t.to_lowercase()).collect();
        hits.sort_by_key(|h| {
            let t = h.text.to_lowercase();
            std::cmp::Reverse(lower.iter().filter(|w| t.contains(w.as_str())).count())
        });
    }
    Ok(hits)
}

/// Run ripgrep over the allowed roots and return stdout.
///
/// Only the allowed roots are ever passed as search paths, so the allowlist is
/// enforced by what ripgrep is pointed at as well as by `resolve`.
fn run_rg(
    patterns: &[String],
    roots: &[PathBuf],
    pcre: bool,
    max_count: u32,
) -> Result<String, String> {
    let mut cmd = std::process::Command::new("rg");
    cmd.args([
        // -H always: given a single path ripgrep omits the filename, which
        // silently shifts every field the parser below reads. Production has
        // several allowed roots so it never showed; an allowlist with one entry
        // would have broken search with no error.
        "--with-filename",
        "--line-number",
        "--no-heading",
        // --ignore-case, not --smart-case. Smart-case turns case-sensitive the
        // moment the query holds a capital, and a model capitalises proper
        // nouns correctly: "Syncthing" matched 46 lines while "syncthing"
        // matched 62 -- including, only in the lowercase form, the wiki-link
        // `[[syncthing]]` on the line that carries the answer. Writing the
        // query properly was what made it fail.
        "--ignore-case",
        "--json",
        "--type",
        "md",
    ]);
    cmd.args(["--max-count", &max_count.to_string()]);
    cmd.args(["--context", &CONTEXT_LINES.to_string()]);
    if pcre {
        cmd.arg("-P");
    }
    for p in patterns {
        cmd.args(["-e", p]);
    }
    let out = cmd
        .args(roots)
        .output()
        .map_err(|e| format!("ripgrep failed to start: {e}"))?;

    // rg exits 1 when it found nothing, which is not an error here.
    if !out.status.success() && out.status.code() != Some(1) {
        return Err(format!(
            "ripgrep failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

/// Parse ripgrep's `--json` stream into matches carrying their context.
///
/// JSON rather than the text format on purpose: with context lines ripgrep
/// separates fields with `-` instead of `:`, and note paths contain hyphens
/// (`complexite-algorithmique.md`), so the text format cannot be split
/// unambiguously. The JSON stream states the line number and the path outright.
fn parse_rg_json(out: &str, root: &Path) -> Vec<Match> {
    let mut hits: Vec<Match> = Vec::new();
    let mut pending: Vec<(usize, String, bool)> = Vec::new();
    let mut path = String::new();

    let flush = |pending: &mut Vec<(usize, String, bool)>, path: &str, hits: &mut Vec<Match>| {
        // One Match per matching line, each carrying its own window of the
        // group, not the whole group. Matches closer than 2*CONTEXT_LINES + 1
        // lines never leave a gap, so a dense run is one group however long:
        // sixty matches four lines apart gave each of them all 249 lines.
        let reach = CONTEXT_LINES as usize;
        for (n, t, is_match) in pending.iter() {
            if *is_match {
                let context = pending
                    .iter()
                    .filter(|(m, _, _)| m.abs_diff(*n) <= reach)
                    .map(|(m, t, _)| (*m, t.clone()))
                    .collect();
                hits.push(Match {
                    path: path.to_string(),
                    line: *n,
                    text: t.clone(),
                    context,
                });
            }
        }
        pending.clear();
    };

    for line in out.lines() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let kind = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let data = v.get("data");
        match kind {
            "begin" => {
                flush(&mut pending, &path, &mut hits);
                path = data
                    .and_then(|d| d.pointer("/path/text"))
                    .and_then(|t| t.as_str())
                    .map(|p| {
                        Path::new(p)
                            .strip_prefix(root)
                            .unwrap_or(Path::new(p))
                            .to_string_lossy()
                            .to_string()
                    })
                    .unwrap_or_default();
            }
            "match" | "context" => {
                let Some(d) = data else { continue };
                let n = d.get("line_number").and_then(|n| n.as_u64()).unwrap_or(0) as usize;
                // Close the group on a gap. The JSON stream carries no group
                // separator -- `begin` and `end` bracket a whole *file* -- so
                // without this every match in a file inherits every other
                // match's lines as its context. Quadratic: 111 matches built a
                // 976 KB tool result against a 16k context window, which the
                // model then silently loses.
                if let Some((prev, _, _)) = pending.last()
                    && n > prev + 1
                {
                    flush(&mut pending, &path, &mut hits);
                }
                let t: String = d
                    .pointer("/lines/text")
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .trim_end()
                    .chars()
                    .take(200)
                    .collect();
                pending.push((n, t, kind == "match"));
            }
            "end" => flush(&mut pending, &path, &mut hits),
            _ => {}
        }
    }
    flush(&mut pending, &path, &mut hits);
    hits
}

/// Escape a word so it is matched literally inside the AND pattern.
fn regex_escape(w: &str) -> String {
    w.chars()
        .flat_map(|c| {
            if "\\.+*?()|[]{}^$#&-~".contains(c) {
                vec!['\\', c]
            } else {
                vec![c]
            }
        })
        .collect()
}

/// Read a window of a note. Line numbers are 1-based and inclusive.
///
/// Always windowed: the largest notes are 136k and 299k characters, so an
/// unbounded read would blow the context on a single call.
pub fn read(
    cfg: &VaultConfig,
    requested: &str,
    begin: Option<usize>,
    end: Option<usize>,
) -> Result<String, String> {
    let path = cfg.resolve(requested)?;
    let body = std::fs::read_to_string(&path).map_err(|e| format!("cannot read: {e}"))?;
    let lines: Vec<&str> = body.lines().collect();
    let total = lines.len();

    let from = begin.unwrap_or(1).max(1);
    let to = end.unwrap_or(total).min(total);
    if from > total {
        return Err(format!("line {from} is past the end; the note has {total}"));
    }

    let mut out = String::new();
    let mut truncated_at = None;
    for (i, l) in lines[from - 1..to].iter().enumerate() {
        if out.len() + l.len() > MAX_READ_CHARS {
            truncated_at = Some(from + i);
            break;
        }
        out.push_str(&format!("{}\t{}\n", from + i, l));
    }
    match truncated_at {
        Some(stopped) => Ok(format!(
            "{out}\n[truncated at line {stopped}; the note has {total} lines. \
             Read on with line_begin={stopped}]"
        )),
        None => Ok(format!("{out}\n[lines {from}-{to} of {total}]")),
    }
}

/// List the notes the agent may read.
pub fn list(cfg: &VaultConfig) -> Vec<String> {
    let root_real = cfg.root.canonicalize().unwrap_or_else(|_| cfg.root.clone());
    let mut out = Vec::new();
    for r in cfg.allowed_roots() {
        if r.is_file() {
            if let Ok(rel) = r.strip_prefix(&root_real) {
                out.push(rel.to_string_lossy().to_string());
            }
            continue;
        }
        if let Ok(rd) = std::fs::read_dir(&r) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "md")
                    && let Ok(rel) = p.strip_prefix(&root_real)
                {
                    out.push(rel.to_string_lossy().to_string());
                }
            }
        }
    }
    out.sort();
    out
}

/// The three vault tools: search, read, list. Read-only by construction —
/// there is no write tool to expose.
fn vault_search_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "vault_search".to_string(),
            description: "Search the user's notes. Returns note:line matches with the matching text. Use this FIRST to find where something is documented, then vault_read around the line it gives you — never read a note from the top, the largest is 136000 characters. Prefer ONE distinctive word: 'qzkvw', 'CR2032', a hostname. Several words are tried as an exact phrase first, then as words that must all appear on the same line, so a question works but a rare term works better. The notes are the source of truth for this infrastructure; your own recollection of it is not.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Term or phrase to look for. Smart-case: lowercase matches any case."}
                },
                "required": ["query"]
            }),
        },
    }
}

fn vault_read_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "vault_read".to_string(),
            description: "Read a window of a note, with line numbers. Paths are relative to the vault, e.g. 'infra.md'. Always windowed: a note can be 136000 characters, far past the context window, so read around the line vault_search gave you rather than from the start.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Note path relative to the vault, e.g. infra.md or projects/alex.md"},
                    "line_begin": {"type": "integer", "description": "First line, 1-based. Defaults to 1."},
                    "line_end": {"type": "integer", "description": "Last line, inclusive."}
                },
                "required": ["path"]
            }),
        },
    }
}

fn vault_list_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "vault_list".to_string(),
            description: "List the notes you are allowed to read. Only a chosen subset of the vault is visible; the rest is private and not an error to be worked around.".to_string(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
        },
    }
}

/// Execute a continuity tool call against the continuity HTTP API.
/// Execute one of the three vault tools.
///
/// The config is read per call, like the continuity token: editing
/// `vault.toml` to widen or narrow the allowlist then takes effect on the next
/// tool call instead of needing a restart. It is a handful of bytes.
async fn execute_vault(tc: &ToolCall) -> (String, i32) {
    let Some(cfg) = VaultConfig::load() else {
        return (
            "Error: no vault configured on this daemon (/var/lib/alex/vault.toml absent or malformed)."
                .to_string(),
            -1,
        );
    };
    let arg = |k: &str| {
        tc.function
            .arguments
            .get(k)
            .and_then(|v| v.as_str())
            .map(str::to_string)
    };
    let num = |k: &str| {
        tc.function
            .arguments
            .get(k)
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
    };

    match tc.function.name.as_str() {
        "vault_search" => {
            let q = arg("query").unwrap_or_default();
            info!(query = %q, "vault_search");
            match search(&cfg, &q) {
                Ok(hits) if hits.is_empty() => (
                    format!(
                        "No match for {q:?} in the readable notes. Try vault_list to see what is visible, or a shorter term."
                    ),
                    0,
                ),
                Ok(hits) => {
                    let total = hits.len();
                    let body: Vec<String> = hits
                        .iter()
                        .take(MAX_MATCHES)
                        .map(|h| {
                            // The match line marked, its neighbours plain. The
                            // agent needs to see which line matched *and* what
                            // sits beside it: an id is often on the line after
                            // the sentence that names it.
                            let body: Vec<String> = h
                                .context
                                .iter()
                                .map(|(n, t)| {
                                    let mark = if *n == h.line { ">" } else { " " };
                                    format!("  {mark} {n}\t{t}")
                                })
                                .collect();
                            format!("{}:{}\n{}", h.path, h.line, body.join("\n"))
                        })
                        .collect();
                    // Say when the list is partial. Silent truncation is what
                    // made a frequent term useless: "Syncthing" had 46 hits in
                    // one note, the answer is on the 40-somethingth, and an
                    // agent shown the first 40 in file order cannot tell it is
                    // looking at a complete answer or the top of a long list.
                    let head = if total > MAX_MATCHES {
                        format!(
                            "{total} match(es), showing the first {}. Narrow with a rarer term:",
                            MAX_MATCHES
                        )
                    } else {
                        format!("{total} match(es):")
                    };
                    (format!("{head}\n{}", body.join("\n")), 0)
                }
                Err(e) => (format!("Error searching the vault: {e}"), 1),
            }
        }
        "vault_read" => {
            let p = arg("path").unwrap_or_default();
            info!(path = %p, "vault_read");
            match read(&cfg, &p, num("line_begin"), num("line_end")) {
                Ok(body) => (body, 0),
                Err(e) => (format!("Error reading {p}: {e}"), 1),
            }
        }
        "vault_list" => {
            let notes = list(&cfg);
            if notes.is_empty() {
                ("No readable note is configured.".to_string(), 0)
            } else {
                (
                    format!("{} readable note(s):\n{}", notes.len(), notes.join("\n")),
                    0,
                )
            }
        }
        other => (format!("Error: unknown vault tool {other}"), -1),
    }
}

pub struct Search;

impl crate::Tool for Search {
    fn name(&self) -> &'static str {
        "vault_search"
    }
    fn definition(&self) -> Tool {
        vault_search_tool()
    }
    fn label(&self, args: &serde_json::Value) -> String {
        crate::fallback_label(args)
    }
    fn signature(&self, args: &serde_json::Value) -> String {
        format!("vault_search:{}", crate::arg(args, "query"))
    }
    fn observes(&self) -> bool {
        true
    }
    fn execute<'a>(&'a self, call: &'a ToolCall) -> crate::Running<'a> {
        Box::pin(execute_vault(call))
    }
}

pub struct Read;

impl crate::Tool for Read {
    fn name(&self) -> &'static str {
        "vault_read"
    }
    fn definition(&self) -> Tool {
        vault_read_tool()
    }
    fn label(&self, args: &serde_json::Value) -> String {
        crate::fallback_label(args)
    }
    fn signature(&self, args: &serde_json::Value) -> String {
        format!(
            "vault_read:{}:{}:{}",
            crate::arg(args, "path"),
            crate::num(args, "line_begin"),
            crate::num(args, "line_end")
        )
    }
    fn observes(&self) -> bool {
        true
    }
    fn execute<'a>(&'a self, call: &'a ToolCall) -> crate::Running<'a> {
        Box::pin(execute_vault(call))
    }
}

pub struct List;

impl crate::Tool for List {
    fn name(&self) -> &'static str {
        "vault_list"
    }
    fn definition(&self) -> Tool {
        vault_list_tool()
    }
    fn label(&self, args: &serde_json::Value) -> String {
        crate::fallback_label(args)
    }
    fn signature(&self, args: &serde_json::Value) -> String {
        crate::fallback_signature(self.name(), args)
    }
    fn observes(&self) -> bool {
        true
    }
    fn execute<'a>(&'a self, call: &'a ToolCall) -> crate::Running<'a> {
        Box::pin(execute_vault(call))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> VaultConfig {
        VaultConfig {
            root: PathBuf::from("/srv/vault"),
            allow: vec!["infra.md".to_string(), "projects".to_string()],
        }
    }

    #[test]
    fn an_allowed_file_is_allowed() {
        assert!(cfg().is_allowed(Path::new("infra.md")));
    }

    #[test]
    fn a_file_under_an_allowed_directory_is_allowed() {
        assert!(cfg().is_allowed(Path::new("projects/alex.md")));
        assert!(cfg().is_allowed(Path::new("projects/archive/old.md")));
    }

    #[test]
    fn everything_else_is_refused() {
        // The point of an allowlist: these are the notes that must never reach
        // a model's context.
        for p in [
            "family.md",
            "journal.md",
            "dailies/2026-09-11.md",
            "drafts/novel.md",
        ] {
            assert!(!cfg().is_allowed(Path::new(p)), "{p} should be refused");
        }
    }

    #[test]
    fn a_lookalike_directory_is_not_admitted() {
        // Component-wise, not string prefix. `projects-private` shares a
        // prefix with `projects` and must not be let in -- the same boundary
        // bug the agent scratch gate had to defend against with
        // `/alexander.md` against `/alex`.
        assert!(!cfg().is_allowed(Path::new("projects-private/secret.md")));
        assert!(!cfg().is_allowed(Path::new("infra.md.bak")));
    }

    #[test]
    fn traversal_is_refused_before_the_filesystem_is_touched() {
        let c = cfg();
        for p in ["../.ssh/id_ed25519", "projects/../../etc/passwd", ".."] {
            let err = c.resolve(p).unwrap_err();
            assert!(err.contains(".."), "{p} gave {err}");
        }
    }

    #[test]
    fn an_absolute_path_is_refused() {
        let err = cfg().resolve("/etc/passwd").unwrap_err();
        assert!(err.contains("absolute"), "{err}");
    }

    /// A vault with the shape the search passes were tuned against: a
    /// frequent term repeated far past the old per-file cap, the answer well
    /// below all of it, a table of contents that ties with the answer on two
    /// terms of three, and the answer's English line under a French question.
    ///
    /// The directory must outlive the config, hence the pair.
    fn fixture() -> (tempfile::TempDir, VaultConfig) {
        let dir = tempfile::tempdir().unwrap();
        let mut note =
            String::from("# Infra\n\nContents: syncthing, dossiers partagés, backups.\n\n");
        for n in 0..60 {
            note.push_str(&format!(
                "## Device {n}\n\nSyncthing device d{n} is paired over the LAN.\n\n"
            ));
        }
        note.push_str(
            "## Shared folders\n\n\
             Syncthing: share a folder between all k3s nodes.\n\
             FolderID: `qzkvw-k3s`\n\n\
             ## Backups\n\nNightly, to the second disk.\n",
        );
        std::fs::write(dir.path().join("infra.md"), note).unwrap();
        let cfg = VaultConfig {
            root: dir.path().to_path_buf(),
            allow: vec!["infra.md".to_string()],
        };
        (dir, cfg)
    }

    // A search needs ripgrep; without it these return early rather than fail.
    // They assert on content, never on a line number: a hand-edited note moves
    // its answer from one day to the next.
    #[test]
    fn a_distinctive_term_is_found_by_the_phrase_pass() {
        let (_dir, cfg) = fixture();
        let Ok(hits) = search(&cfg, "qzkvw") else {
            return;
        };
        assert!(
            hits.iter().any(|h| h.text.contains("qzkvw-k3s")),
            "the phrase pass should surface the folder id, got {hits:?}"
        );
    }

    #[test]
    fn a_french_question_about_an_english_line_still_finds_it() {
        // The regression this pass exists for. The answer reads "share a
        // folder between all k3s nodes" -- English -- and the question is
        // French. The phrase finds nothing, every-term finds nothing because
        // "dossier" is not there, and the ranked any-term pass puts it first.
        let (_dir, cfg) = fixture();
        let Ok(hits) = search(&cfg, "k3s syncthing dossier") else {
            return;
        };
        assert!(!hits.is_empty(), "no pass found anything");
        // Top three, not first. Two lines genuinely tie at two terms of three:
        // the answer carries `syncthing` + `k3s`, and the table of contents
        // carries `syncthing` + `dossiers partagés`. Ranking cannot separate
        // them and asserting a strict first place would be demanding a
        // distinction the data does not contain.
        let rank = hits.iter().position(|h| {
            let t = h.text.to_lowercase();
            t.contains("k3s") && t.contains("syncthing")
        });
        assert!(
            rank.is_some_and(|r| r < 3),
            "the answer should rank in the top three, got {rank:?} of {} hits",
            hits.len()
        );
    }

    #[test]
    fn a_frequent_term_is_not_truncated_before_the_answer() {
        // The regression that made the agent unreliable: a note held 46
        // occurrences of "Syncthing", the per-file cap was 5, and the five
        // returned were all in the first 65 lines. The answer was never shown,
        // so the agent answered with the best of the wrong ones.
        let (_dir, cfg) = fixture();
        let Ok(hits) = search(&cfg, "Syncthing") else {
            return;
        };
        assert!(
            hits.iter().any(
                |h| h.text.contains("qzkvw-k3s") || h.text.to_lowercase().contains("k3s nodes")
            ),
            "a search for the common term must still reach the k3s lines; got {} hits",
            hits.len()
        );
    }

    #[test]
    fn a_match_carries_its_neighbours() {
        // The whole point of the context: a hit on "FolderID: `qzkvw-k3s`"
        // says nothing about *which* folder. The line above names it.
        let (_dir, cfg) = fixture();
        let Ok(hits) = search(&cfg, "qzkvw") else {
            return;
        };
        let h = hits
            .iter()
            .find(|h| h.text.contains("qzkvw-k3s"))
            .expect("the folder id line");
        assert!(h.context.len() > 1, "the match should come with neighbours");
        assert!(
            h.context.iter().any(|(n, _)| *n == h.line),
            "the matching line must be inside its own context"
        );
        let block: String = h.context.iter().map(|(_, t)| t.to_lowercase()).collect();
        assert!(
            block.contains("k3s nodes"),
            "the neighbourhood should say which folder it is: {:?}",
            h.context
        );
    }

    #[test]
    fn ranking_counts_the_match_line_only() {
        // Context must not inflate a weak hit: a line matching one term whose
        // neighbour carries the others should not outrank a line carrying them
        // itself -- so the top hit must carry at least two terms in its own
        // text.
        let (_dir, cfg) = fixture();
        let Ok(hits) = search(&cfg, "k3s syncthing dossier") else {
            return;
        };
        let top = hits[0].text.to_lowercase();
        let n = ["k3s", "syncthing", "dossier"]
            .iter()
            .filter(|w| top.contains(*w))
            .count();
        assert!(
            n >= 2,
            "top hit carries only {n} term(s) in its own line: {:?}",
            hits[0].text
        );
    }

    #[test]
    fn context_does_not_blow_up_on_a_frequent_term() {
        // The regression this guards: ripgrep's JSON has no group separator,
        // so every match in a file inherited every other match's lines. 111
        // hits on one word produced a 976 KB tool result against a 16k window.
        // A group must stay about 2*CONTEXT_LINES + 1 lines.
        let (_dir, cfg) = fixture();
        let Ok(hits) = search(&cfg, "syncthing") else {
            return;
        };
        let worst = hits.iter().map(|h| h.context.len()).max().unwrap_or(0);
        assert!(
            worst <= (2 * CONTEXT_LINES as usize + 1) * 4,
            "a context group grew to {worst} lines; groups are not being closed"
        );
        let total: usize = hits
            .iter()
            .take(MAX_MATCHES)
            .flat_map(|h| h.context.iter())
            .map(|(_, t)| t.len())
            .sum();
        assert!(
            total < 60_000,
            "the shown result would be {total} bytes, far past the context window"
        );
    }

    #[test]
    fn regex_metacharacters_are_escaped() {
        // A query word like "C++" or "a.b" must not become a pattern.
        assert_eq!(regex_escape("a.b"), r"a\.b");
        assert_eq!(regex_escape("C++"), r"C\+\+");
        assert_eq!(regex_escape("qzkvw"), "qzkvw");
        // The hyphen matters: it is a range operator inside a character class.
        assert_eq!(regex_escape("qzkvw-k3s"), r"qzkvw\-k3s");
    }

    #[test]
    fn an_empty_allow_list_admits_nothing() {
        let c = VaultConfig {
            root: PathBuf::from("/srv/vault"),
            allow: vec![],
        };
        assert!(!c.is_allowed(Path::new("infra.md")));
    }
}
