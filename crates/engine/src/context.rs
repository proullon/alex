//! Structured context envelope owned by Alex, not by an LLM transport.
//!
//! The tier compaction below is reachable from the tests and the fixtures and
//! not yet from the agent loops: wiring it in changes what every agent is sent
//! and belongs in its own commit, measured against a moulinette run rather
//! than argued for. The `dead_code` allowance marks that gap deliberately — it
//! comes off with the wiring.
#![allow(dead_code)]

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

use llm::{ChatMessage, Tool};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ContextRuntime {
    pub conversation_id: Option<i64>,
    pub agent_name: Option<String>,
    pub model: Option<String>,
    pub endpoint: Option<String>,
    pub requested_num_ctx: Option<u32>,
    pub effective_num_ctx: Option<u32>,
    pub num_predict: Option<u32>,
    pub policy_version: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SystemContext {
    pub base_agent_prompt: String,
    pub agent_role: Option<String>,
    pub safety_constraints: Vec<String>,
    pub output_protocol: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkspaceContext {
    pub cwd: Option<String>,
    pub agent_md: Option<String>,
    pub repository_metadata: Option<String>,
    /// What the agent has actually looked at, keyed by path.
    pub files: FilesContext,
}

/// The part of a file an agent has seen, and the version it saw.
///
/// Lines rather than a blob because `read_file` takes a range: an agent that
/// read 1120-1200 has seen those lines and not the file, and a context that
/// claimed otherwise would be lying about the only thing it is for.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileView {
    /// The sha the container reported when these lines were read.
    pub sha: String,
    /// Line number to content, 1-based, in file order.
    pub lines: BTreeMap<u32, String>,
}

impl FileView {
    /// The lines as they would be shown, each prefixed by its number.
    pub fn render(&self) -> String {
        self.lines
            .iter()
            .map(|(number, text)| format!("{number}\t{text}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The first line number after the block that starts at line 1, or the
    /// first line at all when the view does not start there.
    ///
    /// What to ask for next, named rather than left to be worked out from a
    /// range list. `None` only when the view holds nothing.
    pub fn first_gap(&self) -> Option<u32> {
        let ranges = self.ranges();
        let first = ranges.first()?;
        if first.0 > 1 {
            return Some(1);
        }
        Some(first.1 + 1)
    }

    /// Contiguous runs of line numbers held, as inclusive ranges.
    ///
    /// Two reads of 1-10 and 50-60 are two ranges, not one span with a hole:
    /// an agent told it holds 1-60 would patch against lines it never saw.
    pub fn ranges(&self) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = Vec::new();
        for &number in self.lines.keys() {
            match out.last_mut() {
                Some(last) if last.1 + 1 == number => last.1 = number,
                _ => out.push((number, number)),
            }
        }
        out
    }
}

/// Files the agent has read, and nothing else.
///
/// A file read is a fact about the current state of the workspace, not a turn
/// in a conversation. Kept as turns, the same read comes back every time
/// compaction drops it — 48 of 105 `read_file` calls on 2026-09-26 re-read a
/// path already read — and two versions of one file coexist after a
/// read/edit/read with nothing to say which is current.
///
/// **Lives across planner steps**, decided 2026-09-27. That is the opposite of
/// `ShaCache` in lib.rs, which is per-run on purpose: a step that has never
/// read a file must get no cached sha, or `write_file`'s write-once rule stops
/// protecting an earlier step's work. The two are not the same object and must
/// not be merged — this one answers "what has been seen", that one answers "may
/// this step overwrite". Holding lines across steps grants no write.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FilesContext {
    by_path: BTreeMap<String, FileView>,
}

impl FilesContext {
    /// Record lines read from `path` at version `sha`.
    ///
    /// A different sha replaces the view rather than merging into it: the line
    /// numbers of an older read do not survive an edit that inserted above
    /// them, so merging would splice two files together.
    pub fn record(&mut self, path: &str, sha: &str, first_line: u32, content: &str) {
        if path.is_empty() || sha.is_empty() {
            return;
        }
        let view = self.by_path.entry(path.to_string()).or_default();
        if view.sha != sha {
            view.lines.clear();
            view.sha = sha.to_string();
        }
        for (offset, text) in content.lines().enumerate() {
            let fallback = first_line.saturating_add(offset as u32);
            let (number, text) = numbered_line(text).unwrap_or((fallback, text));
            view.lines.insert(number, text.to_string());
        }
    }

    /// Apply an `edit_file` to the held view: replace `start..=end` with
    /// `new_content` and renumber what follows.
    ///
    /// Not `record`. `record` clears the view when the sha changes, which is
    /// right for a read of a new version and wrong for an edit: it left the
    /// view holding only the lines just written, so the turn's recap diffed a
    /// whole file against a fragment and reported everything deleted. On
    /// 2026-09-28 a two-line change rendered as fourteen deletions and one
    /// insertion.
    ///
    /// Only meaningful when the view already covers the replaced range; when
    /// it does not, the view is dropped rather than spliced into something
    /// that never existed. A missing view makes the next read repopulate it,
    /// which is correct and cheap. A wrong one is neither.
    pub fn splice(
        &mut self,
        path: &str,
        sha: &str,
        start_line: u32,
        end_line: u32,
        new_content: &str,
    ) {
        // `end_line == start_line - 1` is not a malformed range, it is the
        // insert idiom the agent prompt teaches: "Append after line N:
        // start_line=N+1, end_line=N", replacing nothing. It used to be
        // rejected here and the call site clamped `end_line` up to
        // `start_line` to get past the rejection, which turned every insertion
        // into a replacement: the line at `start_line` was overwritten in the
        // index while the real file still had it, and an append past the last
        // line dropped the file from the index entirely. The turn recap then
        // diffed against a file that never existed.
        let inserting = end_line + 1 == start_line;
        if path.is_empty() || sha.is_empty() || start_line == 0 {
            return;
        }
        if !inserting && end_line < start_line {
            return;
        }
        let Some(view) = self.by_path.get_mut(path) else {
            return;
        };
        // An insertion replaces no line, so there is no range to hold. What it
        // still needs is an anchor: a line either side of the seam must have
        // been seen, or the position is a guess about a file never read.
        let anchored = if inserting {
            view.lines.contains_key(&start_line)
                || (start_line > 1 && view.lines.contains_key(&(start_line - 1)))
        } else {
            (start_line..=end_line).all(|n| view.lines.contains_key(&n))
        };
        if !anchored {
            // The edit reaches outside what was held: anything spliced here
            // would be a guess about lines never seen.
            self.by_path.remove(path);
            return;
        }
        let replacement: Vec<&str> = new_content.lines().collect();
        let removed = if inserting {
            0
        } else {
            (end_line - start_line + 1) as i64
        };
        let shift = replacement.len() as i64 - removed;

        let mut rebuilt: BTreeMap<u32, String> = BTreeMap::new();
        for (&number, text) in view.lines.iter() {
            if number < start_line {
                rebuilt.insert(number, text.clone());
            } else if number > end_line {
                // `shift` can be negative; a line cannot move before the start.
                let moved = (i64::from(number) + shift).max(i64::from(start_line));
                rebuilt.insert(moved as u32, text.clone());
            }
        }
        for (offset, text) in replacement.iter().enumerate() {
            rebuilt.insert(start_line + offset as u32, (*text).to_string());
        }
        view.lines = rebuilt;
        view.sha = sha.to_string();
    }

    pub fn get(&self, path: &str) -> Option<&FileView> {
        self.by_path.get(path)
    }

    pub fn is_empty(&self) -> bool {
        self.by_path.is_empty()
    }

    pub fn len(&self) -> usize {
        self.by_path.len()
    }

    /// The held files, each under its path, version and line ranges.
    pub fn render(&self) -> String {
        self.by_path
            .iter()
            .map(|(path, view)| {
                let ranges = view
                    .ranges()
                    .iter()
                    .map(|(from, to)| {
                        if from == to {
                            from.to_string()
                        } else {
                            format!("{from}-{to}")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                // The heading is the call that produced this, not a label.
                // A 4B model works by imitating what it sees; `### /w/a.rs
                // (sha ..., lines ...)` resembles nothing it knows how to do,
                // while `read_file /w/a.rs` is the shape of every read in its
                // own conversation. It also gives it the line to copy when
                // something really is missing.
                let next = view.first_gap();
                let more = match next {
                    Some(line) => format!(
                        "\nNot read yet: from line {line}. \
                         To see it: read_file path={path} line_begin={line}"
                    ),
                    None => String::new(),
                };
                format!(
                    "\n### read_file path={path}  (lines {ranges}, sha {}){more}\n{}",
                    view.sha,
                    view.render()
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// A copy of what is held right now.
    ///
    /// Taken at the start of a turn so its end can say what changed over the
    /// whole turn. The views, not just their shas: a net diff needs the lines
    /// that were there before, and a sha only says they differ. Bounded by what
    /// the envelope already holds -- the lines actually read, not whole files.
    pub fn snapshot(&self) -> BTreeMap<String, FileView> {
        self.by_path.clone()
    }

    /// The version held for `path` in a snapshot, if any.
    pub fn versions(&self) -> BTreeMap<String, String> {
        self.by_path
            .iter()
            .map(|(path, view)| (path.clone(), view.sha.clone()))
            .collect()
    }

    /// Paths whose version differs from `before`, and those that appeared.
    ///
    /// A file edited three times answers once: this compares where the turn
    /// started against where it is, so the intermediate versions -- which the
    /// conversation already carries as three diffs -- do not come back as
    /// three entries. A path dropped by `reconcile` and re-read at the same
    /// version is not a change either, which is the point of comparing shas
    /// rather than counting edits.
    pub fn changed_since(&self, before: &BTreeMap<String, FileView>) -> Vec<String> {
        self.by_path
            .iter()
            .filter(|(path, view)| {
                before
                    .get(*path)
                    .is_none_or(|old| !sha_agrees(&old.sha, &view.sha))
            })
            .map(|(path, _)| path.clone())
            .collect()
    }

    /// The lines held for `path`, as one block, with the number they start at.
    ///
    /// `None` when the view is not contiguous: two disjoint ranges joined into
    /// one block would diff as if the gap between them had been deleted.
    pub fn contiguous_block(&self, path: &str) -> Option<(u32, String)> {
        Self::block_of(self.by_path.get(path)?)
    }

    pub fn block_of(view: &FileView) -> Option<(u32, String)> {
        let ranges = view.ranges();
        if ranges.len() != 1 {
            return None;
        }
        let text = view
            .lines
            .values()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("\n");
        Some((ranges[0].0, text))
    }

    /// The paths worth hashing after a command.
    ///
    /// Only what is held. Hashing the workspace would mean walking `target/`
    /// on every command; hashing what we have is a handful of files we chose.
    pub fn tracked_paths(&self) -> Vec<String> {
        self.by_path.keys().cloned().collect()
    }

    /// Drop every view the workspace no longer matches.
    ///
    /// `observed` maps each tracked path to its current sha, or `None` when the
    /// file is gone. A changed sha and a deleted file are both discarded whole:
    /// a file that changed outside the lines held is discarded too, because
    /// reasoning about ranges that shift when lines are inserted above them
    /// costs more than the re-read it would save.
    ///
    /// Returns the paths dropped, so a caller can say why a read is coming
    /// back instead of leaving it looking like the agent forgot.
    pub fn reconcile(&mut self, observed: &BTreeMap<String, Option<String>>) -> Vec<String> {
        let mut dropped = Vec::new();
        for (path, current) in observed {
            let Some(view) = self.by_path.get(path) else {
                // Created, or never held: there is no stale view to discard.
                continue;
            };
            let stale = match current {
                None => true,
                Some(sha) => !sha_agrees(&view.sha, sha),
            };
            if stale {
                self.by_path.remove(path);
                dropped.push(path.clone());
            }
        }
        dropped
    }
}

/// Split `12\tlet a = 1;` into its number and the line itself.
///
/// `read_file` returns content already prefixed that way -- it is the `cat -n`
/// convention and the agent needs it to name ranges for `edit_file`. Storing
/// the prefixed text and then numbering it again produced two numbers per
/// line: `## Files read` showed `1\t1\tuse std::...`, and a diff against an
/// `edit_file` argument, which carries no prefix, shared no line at all and
/// came out as the whole block deleted and the whole block inserted.
///
/// The number in the line wins over the caller's arithmetic: it is what the
/// file says, where `line_begin` is what the model asked for and can be absent
/// or wrong.
///
/// `None` when there is no prefix, which is the `edit_file` case -- its
/// `new_content` is the text to write, not a listing of it.
fn numbered_line(text: &str) -> Option<(u32, &str)> {
    let (number, rest) = text.split_once('\t')?;
    // `parse` is the whole guard: a tab-separated data file whose first field
    // is not a number falls through here, which is why `name\tvalue` stays one
    // line of content rather than becoming line "name".
    Some((number.parse().ok()?, rest))
}

/// Whether two shas name the same content, allowing for either being a prefix.
///
/// `command-agent` returns an eight-character prefix from `short_sha`, while a
/// full digest may arrive from elsewhere. Comparing them with `==` would treat
/// every prefix as a change and throw away every file after every command.
fn sha_agrees(left: &str, right: &str) -> bool {
    if left.is_empty() || right.is_empty() {
        return false;
    }
    left.starts_with(right) || right.starts_with(left)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CapabilitiesContext {
    pub tools: Vec<Tool>,
    pub enabled_tools: Vec<String>,
    pub skills_catalog: Vec<String>,
    pub loaded_skills: Vec<String>,
    pub agent_permissions: Vec<String>,
}

/// A Continuity task, named rather than transcribed.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TaskReference {
    /// The UUID Continuity minted. This daemon does not make them up.
    pub id: String,
    /// The task's own name, short by construction: Continuity names are
    /// French prose written for a human planner, not generated summaries.
    pub name: String,
}

impl fmt::Display for TaskReference {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Task {}: {}", self.id, self.name)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TaskContext {
    /// The Continuity task this turn serves, when there is one.
    ///
    /// A reference and a sentence, not the objective text copied in. The
    /// objective used to be written into every prompt and rewritten by the
    /// retry path with its evidence attached — 11454 characters on
    /// 2026-09-26, and all of it in the head where no compaction reaches.
    /// This names the task instead, so it stays the same size however many
    /// attempts it takes.
    pub reference: Option<TaskReference>,
    pub current_user_objective: String,
    pub acceptance_criteria: Vec<String>,
    pub target_files: Vec<String>,
    pub invariants: Vec<String>,
    pub completion_state: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConversationContext {
    /// Messages after the initial system/objective pair.
    pub messages: Vec<ChatMessage>,
    pub previous_summary: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompactionContext {
    pub policy_version: Option<String>,
    pub tokens_before: Option<u32>,
    pub tokens_after: Option<u32>,
    pub removed_messages: u32,
    pub removed_tokens: u32,
}

/// Logical request context. It is flattened only at the provider boundary.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ContextEnvelope {
    pub runtime: ContextRuntime,
    pub system: SystemContext,
    pub workspace: WorkspaceContext,
    pub capabilities: CapabilitiesContext,
    pub task: TaskContext,
    pub conversation: ConversationContext,
    pub compaction: CompactionContext,
}

impl ContextEnvelope {
    pub fn new(system_prompt: impl Into<String>, objective: impl Into<String>) -> Self {
        Self {
            system: SystemContext {
                base_agent_prompt: system_prompt.into(),
                ..SystemContext::default()
            },
            task: TaskContext {
                current_user_objective: objective.into(),
                ..TaskContext::default()
            },
            ..Self::default()
        }
    }

    /// The system message, in one place.
    ///
    /// Both the initial render and the rebuild that follows a skill load go
    /// through here. They used to compose it separately, so the rebuild
    /// dropped the task heading and the next render put it back — correct at
    /// inference time by ordering alone, which is not a property worth
    /// relying on.
    ///
    /// The task goes here rather than in its own turn: it says what the
    /// conversation is for, which is context and not a question being asked
    /// right now.
    pub fn render_system(&self) -> String {
        let out = match &self.task.reference {
            Some(task) => format!("{}\n\n## Task\n{task}", self.system.base_agent_prompt),
            None => self.system.base_agent_prompt.clone(),
        };
        // The files held are NOT here, though they used to be. This message is
        // the start of the prompt, and Ollama reuses its cache only for the
        // prefix that did not change: every read or write rewrote it, and the
        // whole prompt -- 5 000 to 11 000 tokens -- was evaluated again. On
        // the run of 2026-10-19 that was 4.2 s of every call that followed
        // another in the same conversation, two thirds of the 3 093 s spent
        // re-reading prompts in a 7 415 s run. What changes goes last; see
        // `render_files_read`.
        out
    }

    /// What is on disk and already seen, as the volatile block that goes at the
    /// end of the prompt, after the turns. `None` when nothing has been read.
    ///
    /// Stating the range is the point -- an agent that knows it holds
    /// 1120-1200 asks for the rest, where one that thinks it holds the file
    /// patches blind.
    pub fn render_files_read(&self) -> Option<String> {
        if self.workspace.files.is_empty() {
            return None;
        }
        Some(format!(
            "{FILES_READ_HEADER}\nLines already seen, at the version named. \
             Anything not listed has not been read.\n{}",
            self.workspace.files.render()
        ))
    }

    /// Compatibility boundary for the existing Ollama provider API.
    pub fn render_messages(&self) -> Vec<ChatMessage> {
        let mut messages = Vec::with_capacity(self.conversation.messages.len() + 2);
        messages.push(ChatMessage::new("system", &self.render_system()));
        if !self.task.current_user_objective.is_empty() {
            messages.push(ChatMessage::new("user", &self.task.current_user_objective));
        }
        messages.extend(self.conversation.messages.iter().cloned());
        messages
    }

    pub fn push_message(&mut self, message: ChatMessage) {
        self.conversation.messages.push(message);
    }

    pub fn set_cwd(&mut self, cwd: impl Into<String>) {
        self.workspace.cwd = Some(cwd.into());
    }

    pub fn set_agent_md(&mut self, content: impl Into<String>) {
        self.workspace.agent_md = Some(content.into());
    }

    /// Structured JSON representation for debug/trace logging.
    pub fn to_log_string(&self) -> String {
        serde_json::to_string_pretty(self)
            .unwrap_or_else(|error| format!("{{\"context_serialization_error\":{error:?}}}"))
    }
}

/// How the block of files held opens. Shared because the loop removes the
/// previous copy by it before appending the current one, and two spellings
/// would leave stale file contents piling up in the history.
pub const FILES_READ_HEADER: &str = "## Files read";

impl fmt::Display for ContextEnvelope {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.to_log_string())
    }
}

#[cfg(test)]
mod tests {
    fn sha_of(marker: &str) -> String {
        format!("{marker}0000")
    }

    #[test]
    fn the_files_block_names_the_ranges_and_the_system_message_never_moves() {
        let mut envelope = ContextEnvelope::new("base prompt", "do the thing");
        let system_before = envelope.render_system();
        // Nothing read: no block at all, rather than an empty heading.
        assert!(envelope.render_files_read().is_none());

        envelope
            .workspace
            .files
            .record("/w/tui.rs", "abcdef01", 1120, "fn a() {\n}");
        envelope
            .workspace
            .files
            .record("/w/tui.rs", "abcdef01", 1, "use std;");

        // The start of the prompt is untouched by what was read. It is the
        // prefix Ollama reuses its cache for, and every read used to rewrite
        // it, making each call evaluate the whole prompt again.
        assert_eq!(envelope.render_system(), system_before);
        assert!(!envelope.render_system().contains(FILES_READ_HEADER));

        let rendered = envelope.render_files_read().expect("a block");
        assert!(rendered.starts_with(FILES_READ_HEADER), "{rendered}");
        assert!(
            rendered.contains("### read_file path=/w/tui.rs  (lines 1, 1120-1121"),
            "{rendered}"
        );
        assert!(rendered.contains("1120\tfn a() {"), "{rendered}");
        // The disclaimer is what stops the agent assuming the rest is empty.
        assert!(
            rendered.contains("Anything not listed has not been read."),
            "{rendered}"
        );

        // Dropped by reconcile, gone from the prompt: a stale version shown as
        // current is worse than showing nothing.
        let observed = BTreeMap::from([("/w/tui.rs".to_string(), Some("99999999".to_string()))]);
        envelope.workspace.files.reconcile(&observed);
        assert!(envelope.render_files_read().is_none());
    }

    /// A turn reports where it started against where it ended.
    #[test]
    fn a_file_edited_three_times_is_reported_once() {
        let mut files = FilesContext::default();
        files.record("/w/a.rs", &sha_of("aa"), 1, "one");
        files.record("/w/untouched.rs", &sha_of("zz"), 1, "same");
        let before = files.snapshot();

        // Three edits during the turn, as the loop would record them.
        for marker in ["bb", "cc", "dd"] {
            files.record("/w/a.rs", &sha_of(marker), 1, "changed");
        }
        // And a file first read during the turn.
        files.record("/w/new.rs", &sha_of("ee"), 1, "fresh");

        let mut changed = files.changed_since(&before);
        changed.sort();
        assert_eq!(changed, vec!["/w/a.rs", "/w/new.rs"]);

        // Nothing at all happened: nothing is reported.
        assert!(files.changed_since(&files.snapshot()).is_empty());

        // Dropped and re-read at the same version is not a change. That is
        // what comparing shas buys over counting edits.
        let before = files.snapshot();
        let observed = BTreeMap::from([("/w/a.rs".to_string(), None)]);
        files.reconcile(&observed);
        files.record("/w/a.rs", &sha_of("dd"), 1, "changed");
        assert!(files.changed_since(&before).is_empty());
    }

    #[test]
    fn a_partial_read_is_held_as_the_lines_it_saw() {
        let mut files = FilesContext::default();
        files.record("/w/tui.rs", &sha_of("aa"), 1120, "fn a() {\nbody\n}");

        let view = files.get("/w/tui.rs").expect("held");
        assert_eq!(view.lines.len(), 3);
        assert_eq!(view.lines[&1120], "fn a() {");
        assert_eq!(view.lines[&1122], "}");
        // It says which lines, not "the file": an agent told it holds the file
        // would patch against lines it never saw.
        assert_eq!(view.ranges(), vec![(1120, 1122)]);
        assert_eq!(view.render(), "1120\tfn a() {\n1121\tbody\n1122\t}");
        // The view starts at 1120, so line 1 is what is missing first.
        assert_eq!(view.first_gap(), Some(1));

        // A second range of the same version adds to it, and stays two ranges.
        files.record("/w/tui.rs", &sha_of("aa"), 1, "use std;");
        let view = files.get("/w/tui.rs").expect("held");
        assert_eq!(view.ranges(), vec![(1, 1), (1120, 1122)]);
    }

    /// An edit keeps the rest of the file and renumbers what follows.
    #[test]
    fn splicing_an_edit_does_not_lose_the_lines_around_it() {
        let mut files = FilesContext::default();
        files.record("/w/a.rs", "aaaa", 1, "1\tone\n2\ttwo\n3\tthree\n4\tfour");

        // Replace line 2 with two lines: 3 and 4 shift down by one.
        files.splice("/w/a.rs", "bbbb", 2, 2, "TWO\nTWO-BIS");
        let view = files.get("/w/a.rs").expect("held");
        assert_eq!(
            view.render(),
            "1\tone\n2\tTWO\n3\tTWO-BIS\n4\tthree\n5\tfour"
        );
        assert_eq!(view.sha, "bbbb");

        // Replace two lines with one: what follows shifts back up.
        files.splice("/w/a.rs", "cccc", 2, 3, "MERGED");
        assert_eq!(
            files.get("/w/a.rs").unwrap().render(),
            "1\tone\n2\tMERGED\n3\tthree\n4\tfour"
        );

        // An edit reaching past what is held drops the view rather than
        // inventing the lines it never saw. The next read repopulates it.
        files.splice("/w/a.rs", "dddd", 3, 40, "x");
        assert!(files.get("/w/a.rs").is_none());

        // Nothing held for the path: nothing to splice, and nothing created.
        files.splice("/w/never.rs", "eeee", 1, 1, "x");
        assert!(files.get("/w/never.rs").is_none());
    }

    /// A read arrives already numbered; it must not be numbered twice.
    ///
    /// `read_file` returns `{n}\t{line}`. Storing that whole string and then
    /// prefixing it again gave `1\t1\tuse std::...` in `## Files read`, and a
    /// diff against an `edit_file` argument -- which carries no prefix --
    /// shared no line at all: on 2026-09-28 one came out as fourteen deletions
    /// and one insertion for a two-line change.
    #[test]
    fn a_line_keeps_the_number_the_file_gave_it() {
        let mut files = FilesContext::default();
        // Exactly what the container returns, tabs included.
        files.record(
            "/w/a.rs",
            "aaaa",
            1,
            "1\tpub fn add() {\n2\t    1 + 1\n3\t}",
        );

        let view = files.get("/w/a.rs").expect("held");
        assert_eq!(view.lines[&1], "pub fn add() {");
        assert_eq!(view.lines[&2], "    1 + 1");
        assert_eq!(view.render(), "1\tpub fn add() {\n2\t    1 + 1\n3\t}");

        // The numbers in the text win over the caller's arithmetic: a read of
        // lines 40-41 says so itself, whatever `line_begin` was.
        files.record("/w/b.rs", "bbbb", 1, "40\tfn far() {\n41\t}");
        assert_eq!(files.get("/w/b.rs").unwrap().ranges(), vec![(40, 41)]);

        // No prefix: that is `edit_file`'s `new_content`, text to write rather
        // than a listing, and it falls back to the caller's numbering.
        files.record("/w/c.rs", "cccc", 10, "let x = 1;\nlet y = 2;");
        let view = files.get("/w/c.rs").expect("held");
        assert_eq!(view.lines[&10], "let x = 1;");
        assert_eq!(view.ranges(), vec![(10, 11)]);

        // A tab-separated data file is not a numbered listing.
        files.record("/w/d.tsv", "dddd", 1, "name\tvalue\nalpha\t3");
        assert_eq!(files.get("/w/d.tsv").unwrap().lines[&1], "name\tvalue");
    }

    /// The section is written as the call that produced it.
    #[test]
    fn the_section_says_how_to_get_the_rest() {
        let mut files = FilesContext::default();
        files.record("/w/a.rs", "abcdef01", 1, "use std;\nfn main() {}");
        let rendered = files.render();

        // A heading a 4B model recognises: the shape of every read it makes.
        assert!(
            rendered.contains("### read_file path=/w/a.rs"),
            "{rendered}"
        );
        assert!(rendered.contains("lines 1-2"), "{rendered}");
        // And the exact call for what is not held yet, rather than leaving it
        // to be worked out from a range list.
        assert!(
            rendered.contains("read_file path=/w/a.rs line_begin=3"),
            "{rendered}"
        );

        // Held from line 1 with nothing above it: the gap is what follows.
        assert_eq!(files.get("/w/a.rs").unwrap().first_gap(), Some(3));
    }

    #[test]
    fn a_new_version_replaces_the_lines_rather_than_merging_them() {
        let mut files = FilesContext::default();
        files.record("/w/a.rs", &sha_of("aa"), 10, "old\nlines");
        files.record("/w/a.rs", &sha_of("bb"), 10, "new");

        let view = files.get("/w/a.rs").expect("held");
        // Merging would splice two files together: line 11 of the old version
        // is not line 11 of the new one once an edit inserted above it.
        assert_eq!(view.lines.len(), 1);
        assert_eq!(view.sha, sha_of("bb"));
    }

    #[test]
    fn reconcile_drops_what_the_workspace_no_longer_matches() {
        let mut files = FilesContext::default();
        files.record("/w/same.rs", &sha_of("aa"), 1, "kept");
        files.record("/w/changed.rs", &sha_of("bb"), 1, "stale");
        files.record("/w/gone.rs", &sha_of("cc"), 1, "deleted");

        // Only what is held gets hashed -- hashing the workspace would walk
        // target/ on every command.
        assert_eq!(
            files.tracked_paths(),
            vec![
                "/w/changed.rs".to_string(),
                "/w/gone.rs".to_string(),
                "/w/same.rs".to_string()
            ]
        );

        let observed = BTreeMap::from([
            ("/w/same.rs".to_string(), Some(sha_of("aa"))),
            ("/w/changed.rs".to_string(), Some(sha_of("zz"))),
            ("/w/gone.rs".to_string(), None),
            // A file created since: nothing was held for it, nothing to drop.
            ("/w/fresh.rs".to_string(), Some(sha_of("dd"))),
        ]);
        let mut dropped = files.reconcile(&observed);
        dropped.sort();

        assert_eq!(dropped, vec!["/w/changed.rs", "/w/gone.rs"]);
        assert!(files.get("/w/same.rs").is_some(), "unchanged file kept");
        assert!(files.get("/w/changed.rs").is_none());
        assert!(files.get("/w/gone.rs").is_none());
        assert_eq!(files.len(), 1);
    }

    #[test]
    fn a_short_sha_is_not_read_as_a_change() {
        // `command-agent`'s `short_sha` returns an eight-character prefix. If a
        // full digest arrives from elsewhere, comparing with `==` would call
        // every file changed and empty the context after every command.
        let full = "abcdef0123456789";
        let mut files = FilesContext::default();
        files.record("/w/a.rs", full, 1, "line");

        let observed = BTreeMap::from([("/w/a.rs".to_string(), Some("abcdef01".to_string()))]);
        assert!(
            files.reconcile(&observed).is_empty(),
            "prefix is the same file"
        );
        assert!(files.get("/w/a.rs").is_some());

        let observed = BTreeMap::from([("/w/a.rs".to_string(), Some("abcdef99".to_string()))]);
        assert_eq!(files.reconcile(&observed), vec!["/w/a.rs"]);
    }

    use super::*;

    /// One `llm context` record with the token count Ollama actually
    /// reported for it, harvested from a moulinette run on 2026-09-25.
    #[derive(serde::Deserialize)]
    struct Fixture {
        agent: String,
        num_ctx: u32,
        num_predict: u32,
        prompt_tokens: u32,
        messages: Vec<ChatMessage>,
        #[serde(default)]
        tools: Vec<Tool>,
    }

    fn fixtures() -> Vec<Fixture> {
        let raw = include_str!("../tests/fixtures/contexts.jsonl");
        raw.lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str(line).expect("fixture line"))
            .collect()
    }

    #[test]
    fn renders_legacy_system_and_objective_messages() {
        let mut context = ContextEnvelope::new("agent prompt", "implement the task");
        context.runtime.conversation_id = Some(42);
        context.set_cwd("/workspace/project");
        context.push_message(ChatMessage::new("assistant", "started"));

        let messages = context.render_messages();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[0].content, "agent prompt");
        assert_eq!(messages[1].role, "user");
        assert_eq!(messages[1].content, "implement the task");
        assert_eq!(messages[2].content, "started");
        assert_eq!(context.workspace.cwd.as_deref(), Some("/workspace/project"));
    }

    /// The task is named in the system message, where it belongs: it says
    /// what this conversation is for, which is context and not a question the
    /// agent is being asked this turn.
    #[test]
    fn a_task_is_named_in_the_system_message() {
        let mut context = ContextEnvelope::new("agent prompt", "implement the task");
        context.task.reference = Some(TaskReference {
            id: "a091e646-2ada-4a90-b7a5-f81d9531124f".to_string(),
            name: "Réparer le robinet".to_string(),
        });

        let messages = context.render_messages();
        assert!(
            messages[0].content.contains("## Task"),
            "{}",
            messages[0].content
        );
        assert!(
            messages[0].content.contains("a091e646"),
            "{}",
            messages[0].content
        );
        assert!(
            messages[0].content.contains("Réparer le robinet"),
            "{}",
            messages[0].content
        );
        assert_eq!(
            messages[1].content, "implement the task",
            "the objective stays its own turn"
        );
    }

    /// The rebuild after a skill load goes through the same composition, or
    /// it drops the task heading and only the next render puts it back —
    /// correct by ordering alone, which is not a property to rely on.
    #[test]
    fn the_rebuilt_system_message_keeps_the_task() {
        let mut context = ContextEnvelope::new("agent prompt", "do the thing");
        context.task.reference = Some(TaskReference {
            id: "a091e646".to_string(),
            name: "Refaire la salle de bain".to_string(),
        });
        let rendered = context.render_messages();

        // What the loop does after a skill load: a new base, same envelope.
        context.system.base_agent_prompt = "agent prompt\n\nSkills: …".to_string();
        let rebuilt = context.render_system();

        assert!(
            rendered[0].content.contains("## Task"),
            "{}",
            rendered[0].content
        );
        assert!(rebuilt.contains("## Task"), "{rebuilt}");
        assert!(rebuilt.contains("Refaire la salle de bain"), "{rebuilt}");
        assert!(rebuilt.contains("Skills:"), "{rebuilt}");
    }

    /// Most conversations are not a task — a question about the infra is not
    /// something to plan — and those must not gain an empty heading.
    #[test]
    fn a_conversation_without_a_task_gains_no_heading() {
        let context = ContextEnvelope::new("agent prompt", "answer the question");
        let messages = context.render_messages();
        assert_eq!(messages[0].content, "agent prompt");
        assert!(!messages[0].content.contains("Task"));
    }

    #[test]
    fn envelope_serializes_all_sections_without_flattening_them() {
        let mut context = ContextEnvelope::new("prompt", "objective");
        context.system.agent_role = Some("builder".to_string());
        context
            .capabilities
            .enabled_tools
            .push("write_file".to_string());
        context.task.invariants.push("keep cwd".to_string());
        context.compaction.removed_messages = 3;

        let json = serde_json::to_value(&context).unwrap();
        assert_eq!(json["system"]["agent_role"], "builder");
        assert_eq!(json["capabilities"]["enabled_tools"][0], "write_file");
        assert_eq!(json["task"]["invariants"][0], "keep cwd");
        assert_eq!(json["compaction"]["removed_messages"], 3);
    }

    #[test]
    fn display_returns_structured_log_json() {
        let context = ContextEnvelope::new("prompt", "objective");
        let rendered = context.to_string();
        assert!(rendered.contains("\"system\""));
        assert!(rendered.contains("\"base_agent_prompt\": \"prompt\""));
        assert!(rendered.contains("\"current_user_objective\": \"objective\""));
    }

    /// The contract is the rung, not the number.
    ///
    /// The per-segment estimator is close enough to come in under Ollama on
    /// 30% of real calls — `command` here is estimated 5240 against 5527
    /// charged — and that is fine as long as both land on the same tier. What
    /// must never happen is a window sized too small for the prompt it is
    /// asked to hold, because that costs the request rather than some VRAM.
    #[test]
    fn the_chosen_tier_always_holds_the_real_prompt() {
        for f in fixtures() {
            let estimated = budgeted_tokens(&f.messages, &f.tools, f.num_predict);
            let chosen = smallest_tier_for(estimated);
            let needed = smallest_tier_for(f.prompt_tokens + f.num_predict);
            assert!(
                chosen >= needed,
                "{}: sized a {chosen:?} window for a prompt that needs {needed:?} \
                 (estimated {estimated}, Ollama charged {})",
                f.agent,
                f.prompt_tokens
            );
        }
    }

    /// The whole point: after compacting to a tier, the request fits it.
    #[test]
    fn compaction_reaches_the_tier_it_is_given() {
        let mut exercised = 0;
        for f in fixtures() {
            let plan = plan_tier(&f.messages, &f.tools, f.num_predict);
            let Some(target) = plan.reachable else {
                continue;
            };
            let mut messages = f.messages.clone();
            let done = compact_to_tier(
                &mut messages,
                &f.tools,
                target,
                f.num_predict,
                HeadPolicy::Protected,
            )
            .expect("a reachable tier must be reachable");
            assert!(
                done.tokens_after <= target,
                "{}: {} tokens left against a {target} window",
                f.agent,
                done.tokens_after
            );
            exercised += 1;
        }
        assert!(exercised > 0, "no fixture exercised the compaction path");
    }

    /// A tool result whose call has been dropped reads as a tool that never
    /// answered, and the model calls it again. Groups are removed whole or
    /// not at all.
    #[test]
    fn compaction_never_orphans_a_tool_result() {
        for f in fixtures() {
            for tier in tiers() {
                let mut messages = f.messages.clone();
                if compact_to_tier(
                    &mut messages,
                    &f.tools,
                    tier,
                    f.num_predict,
                    HeadPolicy::Protected,
                )
                .is_err()
                {
                    continue;
                }
                let head = head_len(&messages);
                let mut announced = false;
                for m in &messages[head..] {
                    if m.role == "assistant" {
                        announced = m.tool_calls.as_ref().is_some_and(|c| !c.is_empty());
                    } else if m.role == "tool" {
                        assert!(
                            announced,
                            "{} at tier {tier}: a tool result survived its call",
                            f.agent
                        );
                    }
                }
            }
        }
    }

    /// Instructions and objective are not history. An agent that loses them
    /// does not answer worse, it answers something else.
    #[test]
    fn compaction_keeps_the_head_and_the_newest_group() {
        for f in fixtures() {
            let head = head_len(&f.messages);
            if head == 0 || f.messages.len() <= head {
                continue;
            }
            let last = f.messages.last().unwrap().clone();
            let mut messages = f.messages.clone();
            // The smallest tier is the most aggressive thing we can ask for.
            if compact_to_tier(
                &mut messages,
                &f.tools,
                floor_tier(),
                f.num_predict,
                HeadPolicy::Protected,
            )
            .is_err()
            {
                continue;
            }
            let kept_head: Vec<&str> = messages[..head]
                .iter()
                .map(|m| m.content.as_str())
                .collect();
            let want_head: Vec<&str> = f.messages[..head]
                .iter()
                .map(|m| m.content.as_str())
                .collect();
            assert_eq!(kept_head, want_head, "{}", f.agent);
            assert_eq!(
                messages.last().map(|m| &m.content),
                Some(&last.content),
                "{}: the newest turn was dropped",
                f.agent
            );
        }
    }

    /// A floor bigger than the window is not a compaction problem, and saying
    /// so is the point: the answer is a smaller tool set, not more cutting.
    #[test]
    fn a_floor_too_big_for_the_window_is_refused_by_name() {
        let tools: Vec<Tool> = Vec::new();
        let mut messages = vec![
            ChatMessage::new("system", &"x".repeat(40_000)),
            ChatMessage::new("user", "objective"),
            ChatMessage::new("assistant", "work"),
        ];
        let error =
            compact_to_tier(&mut messages, &tools, 4096, 0, HeadPolicy::Protected).unwrap_err();
        assert!(matches!(error, CompactionError::FloorExceedsTier { .. }));
        assert!(
            error
                .to_string()
                .contains("compacting the conversation cannot close that")
        );
    }

    fn shape(messages: &[ChatMessage]) -> String {
        messages
            .iter()
            .map(|m| {
                let kind = match (m.role.as_str(), m.tool_calls.as_ref()) {
                    ("assistant", Some(c)) if !c.is_empty() => {
                        format!("assistant->{}", c[0].function.name)
                    }
                    (r, _) => r.to_string(),
                };
                format!("{kind}({})", m.content.chars().count())
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Prints one real compaction, to be read rather than asserted on.
    ///
    /// Kept because the shape is the argument: the dropped turns are whole,
    /// each assistant with its own tool result and trailing `pwd`, and the
    /// surviving ones are the large recent ones. It also shows the estimator
    /// paying for its caution — 10416 estimated against 6480 charged on this
    /// record, so the cut it asks for is not always one the model needed.
    #[test]
    #[ignore = "demonstration, prints a real before/after"]
    fn show_one_compaction() {
        for f in fixtures() {
            let plan = plan_tier(&f.messages, &f.tools, f.num_predict);
            let Some(target) = plan.reachable else {
                continue;
            };
            if f.messages.len() < 20 {
                continue;
            }
            let mut messages = f.messages.clone();
            let done = compact_to_tier(
                &mut messages,
                &f.tools,
                target,
                f.num_predict,
                HeadPolicy::Protected,
            )
            .unwrap();
            println!(
                "\n=== {} | asked for num_ctx {} | {} tools | Ollama charged {} tokens",
                f.agent,
                f.num_ctx,
                f.tools.len(),
                f.prompt_tokens
            );
            println!(
                "plan: total {} | floor {} | tier {:?} -> reachable {:?} | must shed {}",
                plan.tokens, plan.floor, plan.tier, plan.reachable, plan.must_shed
            );
            println!(
                "BEFORE ({} messages, {} tokens):\n  {}",
                f.messages.len(),
                done.tokens_before,
                shape(&f.messages)
            );
            println!(
                "AFTER ({} messages, {} tokens, {} removed):\n  {}",
                messages.len(),
                done.tokens_after,
                done.removed_messages(),
                shape(&messages)
            );
            let batches = summary_batches(&done.removed);
            println!(
                "TO SUMMARISE: {} messages in {} pass(es) of at most {SUMMARY_NUM_CTX} tokens",
                done.removed.len(),
                batches.len()
            );
            for (a, b) in batches {
                let text = summary_input(&done.removed[a..b]);
                println!("--- pass {a}..{b}, {} chars\n{text}", text.len());
            }
            return;
        }
        panic!("no fixture big enough");
    }

    /// A summarisation pass must fit the fixed rung it asks for, or the thing
    /// meant to relieve pressure becomes another source of it.
    #[test]
    fn every_summary_batch_fits_its_window() {
        let overhead = crate::estimate_tokens(SUMMARY_PROMPT, crate::TextProfile::Prose);
        let mut exercised = 0;
        for f in fixtures() {
            for tier in tiers() {
                let mut messages = f.messages.clone();
                let Ok(done) = compact_to_tier(
                    &mut messages,
                    &f.tools,
                    tier,
                    f.num_predict,
                    HeadPolicy::Protected,
                ) else {
                    continue;
                };
                for (a, b) in summary_batches(&done.removed) {
                    let batch = &done.removed[a..b];
                    let cost: u32 = batch.iter().map(summary_cost).sum();
                    if b - a == 1 {
                        continue; // a lone oversized message is the caller's to cut
                    }
                    assert!(
                        with_margin(overhead + cost + SUMMARY_NUM_PREDICT) <= SUMMARY_NUM_CTX,
                        "{}: a batch of {} messages costs {cost} against a {SUMMARY_NUM_CTX} window",
                        f.agent,
                        b - a
                    );
                    exercised += 1;
                }
            }
        }
        assert!(exercised > 0, "no fixture produced a multi-message batch");
    }

    /// Batches must cover exactly what was removed, in order: a gap is a span
    /// of history that leaves without anything being said about it.
    #[test]
    fn summary_batches_cover_every_removed_message_once() {
        for f in fixtures() {
            let mut messages = f.messages.clone();
            let Ok(done) = compact_to_tier(
                &mut messages,
                &f.tools,
                floor_tier(),
                f.num_predict,
                HeadPolicy::Protected,
            ) else {
                continue;
            };
            let batches = summary_batches(&done.removed);
            if done.removed.is_empty() {
                assert!(batches.is_empty(), "{}", f.agent);
                continue;
            }
            assert_eq!(batches[0].0, 0, "{}", f.agent);
            assert_eq!(
                batches[batches.len() - 1].1,
                done.removed.len(),
                "{}",
                f.agent
            );
            for pair in batches.windows(2) {
                assert_eq!(pair[0].1, pair[1].0, "{}: gap or overlap", f.agent);
            }
        }
    }

    /// Nothing may vanish: what is kept plus what is removed is what there was.
    #[test]
    fn compaction_accounts_for_every_message() {
        for f in fixtures() {
            let mut messages = f.messages.clone();
            let Ok(done) = compact_to_tier(
                &mut messages,
                &f.tools,
                floor_tier(),
                f.num_predict,
                HeadPolicy::Protected,
            ) else {
                continue;
            };
            assert_eq!(
                done.removed.len() + messages.len(),
                f.messages.len(),
                "{}: {} removed + {} kept does not account for {}",
                f.agent,
                done.removed.len(),
                messages.len(),
                f.messages.len()
            );
        }
    }

    /// The reserve is the point: the summary has to land somewhere.
    ///
    /// Without it the compaction returns a request that fits, the summary is
    /// appended, and the request is back over the rung it just came down from
    /// — having paid an inference to get there.
    #[test]
    fn a_summary_still_fits_after_compaction() {
        let mut exercised = 0;
        for f in fixtures() {
            let plan = plan_tier(&f.messages, &f.tools, f.num_predict);
            let Some(target) = plan.reachable else {
                continue;
            };
            let mut messages = f.messages.clone();
            let done = compact_to_tier(
                &mut messages,
                &f.tools,
                target,
                f.num_predict,
                HeadPolicy::Protected,
            )
            .unwrap();
            if done.removed.is_empty() {
                continue;
            }
            // The worst case the summariser can hand back is its whole output
            // budget, so that is what has to fit.
            let with_summary = done.tokens_after + SUMMARY_NUM_PREDICT;
            assert!(
                with_summary <= target,
                "{}: {} tokens after compaction, {with_summary} once the summary lands, \
                 against a {target} window",
                f.agent,
                done.tokens_after
            );
            exercised += 1;
        }
        assert!(exercised > 0, "no fixture removed anything");
    }

    /// The second pass exists for the request whose objective *is* the prompt.
    ///
    /// The retry path grows the objective with each attempt — evidence, then
    /// the previous evidence, then its own report — until the conversation has
    /// nothing left to give. A request of 12521 tokens on 2026-09-26 had
    /// nothing removable at all while the objective was protected.
    #[test]
    fn the_second_pass_compacts_an_objective_the_first_cannot_touch() {
        let tools: Vec<Tool> = Vec::new();
        let head = vec![
            ChatMessage::new("system", "you are a coding agent"),
            ChatMessage::new("user", &"objective ".repeat(3_000)),
        ];
        let mut protected = head.clone();
        protected.push(ChatMessage::new("assistant", "a short turn"));
        let mut compactable = protected.clone();

        let first = compact_to_tier(&mut protected, &tools, 4096, 0, HeadPolicy::Protected);
        let second = compact_to_tier(&mut compactable, &tools, 4096, 0, HeadPolicy::Compactable);

        assert!(
            first.is_err(),
            "the objective alone is over the window; the first pass has nothing to offer"
        );
        let second = second.expect("the second pass may compact the objective");
        assert!(
            second
                .removed
                .iter()
                .any(|m| m.content.contains("objective")),
            "the objective was not among what left"
        );
        assert_eq!(
            compactable[0].content, "you are a coding agent",
            "the system prompt is never compacted"
        );
    }

    /// And it stays the second pass: with room to spare, the objective is
    /// kept even when the policy would allow removing it.
    #[test]
    fn a_compactable_objective_is_still_kept_when_it_fits() {
        let tools: Vec<Tool> = Vec::new();
        let mut messages = vec![
            ChatMessage::new("system", "you are a coding agent"),
            ChatMessage::new("user", "the objective"),
            ChatMessage::new("assistant", "a short turn"),
        ];
        compact_to_tier(&mut messages, &tools, 32_768, 0, HeadPolicy::Compactable).unwrap();
        assert_eq!(messages.len(), 3, "nothing needed to go");
        assert_eq!(messages[1].content, "the objective");
    }

    /// A turn keeps what it has reached for, plus the one tool it needs to
    /// stop cleanly.
    #[test]
    fn shedding_keeps_what_the_turn_uses_and_finish_task() {
        let tools: Vec<Tool> = ["read_file", "write_file", "cargo", "quote", "finish_task"]
            .iter()
            .map(|name| {
                serde_json::from_value(serde_json::json!({
                    "type": "function",
                    "function": {"name": name, "description": "d", "parameters": {}}
                }))
                .unwrap()
            })
            .collect();
        let messages = vec![
            ChatMessage::new("system", "prompt"),
            ChatMessage::new("user", "objective"),
            serde_json::from_value(serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]
            }))
            .unwrap(),
        ];

        let used = tools_used(&messages);
        assert_eq!(used.iter().cloned().collect::<Vec<_>>(), vec!["read_file"]);

        let kept: Vec<String> = shed_unused_tools(&tools, &used)
            .iter()
            .map(|t| t.function.name.clone())
            .collect();
        assert_eq!(kept, vec!["read_file", "finish_task"]);
    }

    /// An agent that cannot declare completion can only stop by running out,
    /// and running out is recorded as a failure.
    #[test]
    fn finish_task_survives_a_turn_that_has_done_nothing() {
        let tools: Vec<Tool> = ["read_file", "finish_task"]
            .iter()
            .map(|name| {
                serde_json::from_value(serde_json::json!({
                    "type": "function",
                    "function": {"name": name, "description": "d", "parameters": {}}
                }))
                .unwrap()
            })
            .collect();
        let kept = shed_unused_tools(&tools, &std::collections::BTreeSet::new());
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].function.name, "finish_task");
    }

    /// Advice goes, identity and capability stay. Losing guidelines makes an
    /// agent worse; losing its persona or its tool list makes it a different
    /// one.
    #[test]
    fn stripping_takes_the_advice_and_leaves_the_rest() {
        let system = concat!(
            "You write Rust.\n\n",
            "## Project Guidelines\n\nNever edit Cargo.toml.\n\n",
            "## Available tools\nUse only these tools: cargo, read_file.\n\n",
            "Skills: before a specialized workflow, use skill_lookup."
        );
        let stripped = strip_guidance(system);
        assert!(stripped.contains("You write Rust."), "{stripped}");
        assert!(stripped.contains("Use only these tools"), "{stripped}");
        assert!(!stripped.contains("Never edit Cargo.toml"), "{stripped}");
        assert!(!stripped.contains("skill_lookup"), "{stripped}");
        assert!(stripped.len() < system.len());
    }

    /// Indentation must not turn a cut into a truncation. The byte-marker
    /// version stopped matching on an indented heading and took everything
    /// after it, tool inventory included.
    #[test]
    fn indentation_does_not_widen_the_cut() {
        let system = concat!(
            "You write Rust.\n\n",
            "  ## Project Guidelines\n\n  Never edit Cargo.toml.\n\n",
            "  ## Available tools\n  Use only these tools: cargo.\n"
        );
        let stripped = strip_guidance(system);
        assert!(stripped.contains("Use only these tools"), "{stripped}");
        assert!(!stripped.contains("Never edit Cargo.toml"), "{stripped}");
    }

    /// A prompt without those sections is returned unchanged rather than
    /// mangled by a marker search that found nothing.
    #[test]
    fn stripping_a_prompt_without_advice_changes_nothing() {
        let system = "You answer questions.\n\n## Available tools\nUse only these tools: quote.";
        assert_eq!(strip_guidance(system), system);
    }

    /// Asking for a tier a request already fits must not touch it.
    #[test]
    fn a_request_that_already_fits_is_left_alone() {
        for f in fixtures() {
            // Measured the way the compaction measures. "Already fits" has
            // to mean the same thing on both sides, or the test compares two
            // different questions and fails for a reason that is its own.
            let tokens = request_tokens(&f.messages, &f.tools, f.num_predict);
            let Some(tier) = smallest_tier_for(tokens) else {
                continue;
            };
            let mut messages = f.messages.clone();
            let done = compact_to_tier(
                &mut messages,
                &f.tools,
                tier,
                f.num_predict,
                HeadPolicy::Protected,
            )
            .unwrap();
            assert_eq!(done.removed_messages(), 0, "{}", f.agent);
            assert_eq!(messages.len(), f.messages.len(), "{}", f.agent);
        }
    }

    /// The ordering the write-indexing in `coding_agent_loop_inner` relies on.
    ///
    /// A write is indexed with the sha the container returned, then
    /// `reconcile_held_files` runs. It must find the view conform and keep it:
    /// that is what lets an agent still see a file it has just written, and
    /// removes the reason a full rewrite is cheaper than an `edit_file`.
    #[test]
    fn a_view_recorded_with_the_observed_sha_survives_reconcile() {
        let mut files = FilesContext::default();
        files.record("/w/a.rs", "aaa111", 1, "fn main() {}\n");
        assert!(files.get("/w/a.rs").is_some());

        let observed = BTreeMap::from([("/w/a.rs".to_string(), Some("aaa111".to_string()))]);
        assert!(files.reconcile(&observed).is_empty());
        assert!(files.get("/w/a.rs").is_some(), "a conform view was dropped");

        // And the other way round: a sha that moved behind us is still
        // evicted -- that is the case reconcile exists for.
        let moved = BTreeMap::from([("/w/a.rs".to_string(), Some("bbb222".to_string()))]);
        assert_eq!(files.reconcile(&moved), vec!["/w/a.rs".to_string()]);
        assert!(files.get("/w/a.rs").is_none());
    }
}

// ---------------------------------------------------------------------------
// Tier compaction
// ---------------------------------------------------------------------------

/// The context windows the pool actually asks Ollama for.
///
/// Compaction is worth doing because of this ladder, not because prompts
/// overflow — they do not. Measured over 1672 real `prompt_eval_count` values
/// on 2026-09-25, no tier ever ran past 71% of its window and the medians sat
/// at 29–41%. What a smaller window buys is VRAM and one less model swap, so
/// the useful question is never "does it fit" but "does it fit one rung down".
/// The rungs compaction aims at, which are the rungs the pool asks for.
///
/// A function rather than a constant since the ladder narrows to what the
/// fleet can keep resident: compaction that aimed at a rung the pool no longer
/// requests would save tokens for a window nobody asks for.
pub fn tiers() -> Vec<u32> {
    llm::context_tiers()
}

/// The smallest rung, which is the floor nothing compacts below.
pub fn floor_tier() -> u32 {
    tiers().first().copied().unwrap_or(llm::CONTEXT_TIERS[0])
}

/// The smallest tier that holds `tokens`, or `None` if nothing does.
pub fn smallest_tier_for(tokens: u32) -> Option<u32> {
    tiers().into_iter().find(|&tier| tokens <= tier)
}

/// What the parts of a request cost, and which rung they can reach.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierPlan {
    /// Everything the request costs as it stands, `num_predict` included.
    pub tokens: u32,
    /// The part compaction cannot touch: system prompt, objective, tool
    /// schemas, and the reserved output. On the language agents this is most
    /// of the request — `rustacean` carried a 3992-token floor against a
    /// 1008-token conversation — which is why a plan reports it separately
    /// rather than quoting one total.
    pub floor: u32,
    /// The rung this request sits on now.
    pub tier: Option<u32>,
    /// The lowest rung compaction could reach, `None` when already lowest or
    /// when the floor alone rules it out.
    pub reachable: Option<u32>,
    /// Conversation tokens to drop to get there. Zero means the request
    /// already fits a lower rung and only ever needed asking for it.
    pub must_shed: u32,
}

/// Why a request cannot be made to fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompactionError {
    /// The immovable part is already too big. No amount of dropping history
    /// helps; the tool set or the system prompt has to shrink instead.
    FloorExceedsTier { floor: u32, tier: u32 },
}

impl fmt::Display for CompactionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompactionError::FloorExceedsTier { floor, tier } => write!(
                formatter,
                "the fixed part of this request is {floor} tokens and the target window is {tier}; \
                 compacting the conversation cannot close that"
            ),
        }
    }
}

/// What a compaction actually did.
#[derive(Debug, Clone)]
pub struct Compacted {
    pub tier: u32,
    pub tokens_before: u32,
    pub tokens_after: u32,
    /// What left, in order, for the caller to summarise. Handed back rather
    /// than dropped: a compaction that forgets what it removed is what turned
    /// a long loop into an endless one on conversation 9574.
    pub removed: Vec<ChatMessage>,
}

impl Compacted {
    pub fn removed_messages(&self) -> u32 {
        self.removed.len() as u32
    }
}

/// One assistant turn and everything it produced.
///
/// The unit of removal is the group, never the message. An assistant message
/// announcing `write_file` and the tool result reporting the write are one
/// fact split across two rows: drop the result alone and the model reads that
/// it called a tool which never answered, and calls it again. That is the
/// loop the 2026-09-25 run showed — the exercises whose prompt outgrew its
/// window were the same ones repeating tool calls, median 7 against 0.
fn group_bounds(tail: &[ChatMessage]) -> Vec<(usize, usize)> {
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    for (i, message) in tail.iter().enumerate() {
        if message.role == "assistant" && i > start {
            groups.push((start, i));
            start = i;
        }
    }
    if start < tail.len() {
        groups.push((start, tail.len()));
    }
    groups
}

/// Split a rendered request into the part that must survive and the rest.
///
/// The head is the system prompt and, when present, the objective right after
/// it. Both are protected: an agent that forgets its instructions mid-task
/// does not degrade gracefully, it starts answering a different question.
fn head_len(messages: &[ChatMessage]) -> usize {
    let mut head = 0;
    if messages.first().is_some_and(|m| m.role == "system") {
        head += 1;
        if messages.get(1).is_some_and(|m| m.role == "user") {
            head += 1;
        }
    }
    head
}

/// How many leading messages are protected: the system prompt and, when it is
/// there, the objective right after it.
pub fn head_of(messages: &[ChatMessage]) -> usize {
    head_len(messages)
}

/// The immovable cost of a request: head, tool schemas, reserved output.
pub fn floor_tokens(
    messages: &[ChatMessage],
    tools: &[Tool],
    num_predict: u32,
    head_policy: HeadPolicy,
) -> u32 {
    floor_tokens_raw(messages, tools, num_predict, head_policy)
}

/// The immovable cost before the margin, for arithmetic that adds parts up.
fn floor_tokens_raw(
    messages: &[ChatMessage],
    tools: &[Tool],
    num_predict: u32,
    head_policy: HeadPolicy,
) -> u32 {
    let head = protected_len(messages, head_policy);
    llm::estimate_chat_prompt_tokens(&messages[..head], Some(tools)) + num_predict
}

/// How many leading messages this pass must keep.
fn protected_len(messages: &[ChatMessage], head_policy: HeadPolicy) -> usize {
    match head_policy {
        HeadPolicy::Protected => head_len(messages),
        // The system prompt only. `head_len` returns 0 when there is no
        // system message, and so must this.
        HeadPolicy::Compactable => head_len(messages).min(1),
    }
}

/// Total cost of a request, measured the way the pool measures it.
///
/// **Deliberately not the per-segment estimator.** That one is more accurate,
/// but accuracy is not what this needs: the rung is chosen by the provider
/// from `estimate_chat_prompt_tokens` plus its output cap, and a compaction
/// aiming at a different number lands wherever that number happens to be.
///
/// It landed nowhere on 2026-09-26. Compaction was asked for a 16384 rung,
/// judged that 107 messages already fitted it by the per-segment estimate,
/// removed nothing, and the retry asked the pool for 32768 again — the same
/// refusal, now with nowhere left to go. Two estimators, one of them not the
/// one that decides.
pub fn request_tokens(messages: &[ChatMessage], tools: &[Tool], num_predict: u32) -> u32 {
    llm::estimate_chat_prompt_tokens(messages, Some(tools)) + num_predict
}

/// What to reserve on top of the estimate before sizing a window from it.
///
/// The per-segment estimator is accurate rather than timid — median ratio
/// 0.974 against 1672 real `prompt_eval_count` values on 2026-09-25 — and
/// accuracy cuts both ways: 30% of those calls came in under what Ollama
/// charged, the worst by 44%. A percentage margin alone cannot close a 44%
/// tail, but it does not have to: what matters is the rung, and the rungs are
/// a factor of two apart.
///
/// Measured on the same calls, by how often the chosen tier actually held the
/// real prompt:
///
/// | estimator        | tier too small | exact | too large |
/// |------------------|---------------:|------:|----------:|
/// | guard alone      |          0.00% | 69.9% |     30.1% |
/// | per-segment, +0% |          1.20% | 95.9% |      2.9% |
/// | per-segment, +20%|          0.00% | 81.5% |     18.5% |
/// | per-segment, +25%|          0.00% | 77.6% |     22.4% |
///
/// A fifth. It never undersized a window across the whole corpus, and it
/// over-provisions 18.5% of the time where the flat guard ratio does 30.1%.
/// Without it the estimator undersizes 20 calls in 1672, which is the one
/// failure that costs a request rather than some VRAM.
const SAFETY_MARGIN_DIVISOR: u32 = 5;

/// Apply the safety margin to a raw estimate.
///
/// Applied to the total, never piecewise: margining the floor and the kept
/// conversation separately and adding them compares a margined budget against
/// raw costs, which overshoots. That mistake put 4310 tokens in a 4096 window
/// on the first draft of this function.
fn with_margin(raw: u32) -> u32 {
    raw + raw.div_ceil(SAFETY_MARGIN_DIVISOR)
}

/// What a window must be sized against.
///
/// The same number as `request_tokens`, and that is the point: it used to add
/// a fifth of margin, sized against the per-segment estimator, which was an
/// approximation of the provider's figure. It is no longer an approximation of
/// anything — it is the figure the provider computes and the pool decides on —
/// so a margin on top of it only aims below the rung and compacts for nothing.
///
/// The margin still exists where it is still needed: `summary_batches` sizes a
/// pass it does not control.
pub fn budgeted_tokens(messages: &[ChatMessage], tools: &[Tool], num_predict: u32) -> u32 {
    request_tokens(messages, tools, num_predict)
}

/// Where this request sits and how far down it could go.
pub fn plan_tier(messages: &[ChatMessage], tools: &[Tool], num_predict: u32) -> TierPlan {
    let tokens = budgeted_tokens(messages, tools, num_predict);
    let floor = floor_tokens(messages, tools, num_predict, HeadPolicy::Protected);
    let tier = smallest_tier_for(tokens);

    // The lowest rung whose room is not already swallowed by the floor. The
    // newest group has to survive too, or the model is handed a task with no
    // trace of the work in progress.
    let head = head_len(messages);
    let tail = &messages[head..];
    let newest = group_bounds(tail)
        .last()
        .map(|&(s, e)| llm::estimate_chat_prompt_tokens(&tail[s..e], None))
        .unwrap_or(0);

    // A rung is only reachable if the summary of what left also fits on it.
    // Without that term the plan called 4096 reachable for `command` — floor
    // 3948 of a 4096 window — and the compaction obeyed, leaving 148 tokens of
    // conversation and nowhere to put the 256-token summary. It would have
    // paid an inference to come down a rung and gone straight back up.
    let floor_raw = floor_tokens_raw(messages, tools, num_predict, HeadPolicy::Protected);
    let reachable = tiers()
        .iter()
        .copied()
        .find(|&candidate| floor_raw + newest + SUMMARY_NUM_PREDICT <= candidate)
        .filter(|&candidate| tier.is_none_or(|current| candidate < current));

    let must_shed = reachable.map_or(0, |target| tokens.saturating_sub(target));

    TierPlan {
        tokens,
        floor,
        tier,
        reachable,
        must_shed,
    }
}

/// Drop whole groups, oldest first, until the request fits `tier`.
///
/// Oldest first because the newest turns are the ones the model is acting on:
/// the file it just read, the command that just failed. Dropping from the top
/// keeps the working set and loses the archaeology, which is the trade this
/// system wants — the history is in SQLite either way.
///
/// Whether the objective may be compacted along with the conversation.
///
/// Two passes, in this order. The first leaves the head alone, because an
/// objective is what the turn is for and losing it is worse than a big
/// prompt. The second is what happens when that politeness would cost the
/// turn anyway: the objective joins the removable set, gets summarised with
/// everything else, and the note takes its place.
///
/// The system prompt is never in either pass. An agent without its
/// instructions is not a smaller agent, it is a different one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadPolicy {
    /// The objective survives whatever it costs.
    Protected,
    /// The objective is compactable, because the alternative is failing.
    Compactable,
}

pub fn compact_to_tier(
    messages: &mut Vec<ChatMessage>,
    tools: &[Tool],
    tier: u32,
    num_predict: u32,
    head_policy: HeadPolicy,
) -> Result<Compacted, CompactionError> {
    let tokens_before = budgeted_tokens(messages, tools, num_predict);
    let floor = floor_tokens(messages, tools, num_predict, head_policy);
    if floor > tier {
        return Err(CompactionError::FloorExceedsTier { floor, tier });
    }
    // No shortcut for a request that already fits: the loop keeps every group
    // when the budget allows it, and a second path for that case would be a
    // path no test can reach through the first.
    // Under `Compactable` the head is the system prompt alone, so the
    // objective falls into the tail and is removed and summarised like any
    // other turn.
    let head = protected_len(messages, head_policy);
    let tail: Vec<ChatMessage> = messages[head..].to_vec();
    let groups = group_bounds(&tail);

    // Two passes. The first assumes nothing will be removed, which is the
    // common case and must not be made to drop a group just to reserve room
    // for a summary of nothing. Only when the first pass does remove something
    // does the second run again with room set aside for the summary that
    // replaces it — otherwise the summary lands in a window already full and
    // pushes the request back over the rung it just came down from.
    let head_slice: Vec<ChatMessage> = messages[..head].to_vec();
    let mut first_kept = keep_from(&head_slice, &tail, &groups, tools, tier, num_predict);
    if first_kept > 0 {
        first_kept = keep_from(
            &head_slice,
            &tail,
            &groups,
            tools,
            tier,
            num_predict + SUMMARY_NUM_PREDICT,
        );
    }

    let removed = tail[..first_kept].to_vec();
    messages.truncate(head);
    messages.extend_from_slice(&tail[first_kept..]);

    let tokens_after = budgeted_tokens(messages, tools, num_predict);
    Ok(Compacted {
        tier,
        tokens_before,
        tokens_after,
        removed,
    })
}

/// Index in `tail` of the first message kept, walking groups newest first.
///
/// Each candidate cut is measured as a whole request rather than by summing
/// the parts. `estimate_chat_prompt_tokens` charges a fixed overhead per call
/// — the enclosing arrays and the request fields — so adding up a head, a tool
/// set and a dozen groups counts that overhead a dozen times and drops turns
/// to fit a window they already fitted.
///
/// The newest group is never dropped, even when keeping it misses the target.
/// A request that fits its window by forgetting what it was doing has not been
/// compacted, it has been emptied.
fn keep_from(
    head: &[ChatMessage],
    tail: &[ChatMessage],
    groups: &[(usize, usize)],
    tools: &[Tool],
    tier: u32,
    num_predict: u32,
) -> usize {
    let cost_from = |first: usize| {
        let mut whole = head.to_vec();
        whole.extend_from_slice(&tail[first..]);
        request_tokens(&whole, tools, num_predict)
    };
    let mut kept_from = groups.len();
    for (index, &(start, _)) in groups.iter().enumerate().rev() {
        let newest = index + 1 == groups.len();
        if !newest && cost_from(start) > tier {
            break;
        }
        kept_from = index;
    }
    groups.get(kept_from).map_or(tail.len(), |&(s, _)| s)
}

// ---------------------------------------------------------------------------
// Summarising what compaction removes
// ---------------------------------------------------------------------------

/// The window one summarisation pass asks for.
///
/// Fixed, not grown from the input. The existing chat-path resumer sizes its
/// window off the text it is given, so summarising a large history costs a
/// large inference — exactly when the machine is already short of room. A
/// fixed rung means the cost of compacting is a constant, and 2048 is the
/// smallest rung this pool offers.
pub const SUMMARY_NUM_CTX: u32 = 2048;

/// What the summary itself may cost.
///
/// Small on purpose. A summary that replaces 900 tokens with 500 has bought
/// almost nothing, and the useful content is short: what was tried, what it
/// cost, what is now known to be impossible.
pub const SUMMARY_NUM_PREDICT: u32 = 256;

/// What the summariser is asked for.
///
/// Dead ends first, because that is the failure this exists to stop. The
/// compaction that dropped 63 messages from conversation 9574 removed every
/// trace of 21 commands that had already failed — `syncthing` absent, `k3s`
/// absent, `curl localhost:10255` refused eight times — and handed the model
/// an objective with no reason not to try them again. The contexts that
/// overflow their window are the same ones repeating tool calls, median 7
/// against 0 elsewhere, so a compaction that forgets failures feeds the very
/// loop it was called in to fix.
pub const SUMMARY_PROMPT: &str = "\
You compress a removed span of an agent's working history into a short note \
that replaces it. Report, in this order and only from what you are given: \
what was established as fact; what was attempted and failed, with the reason \
if it is stated; what is now known to be unavailable or impossible. Name \
commands, paths and errors literally. Omit anything that succeeded and left \
its result in a file, since that result still exists. Do not narrate, do not \
advise, do not invent a fact that is not in the text. Under 120 words.";

/// Split a removed span into passes that each fit `SUMMARY_NUM_CTX`.
///
/// Returns index ranges over `removed`, in order. A single message too large
/// for one pass gets its own, so the caller can truncate it rather than
/// silently dropping it — losing a huge tool result without a word is the
/// failure this whole mechanism exists to prevent.
pub fn summary_batches(removed: &[ChatMessage]) -> Vec<(usize, usize)> {
    let overhead =
        crate::estimate_tokens(SUMMARY_PROMPT, crate::TextProfile::Prose) + SUMMARY_NUM_PREDICT;
    // The margin comes off, it does not go on. `with_margin(x)` is the
    // request a raw estimate of `x` will really cost, so the raw budget is the
    // largest `x` whose margined form still fits the window: x + x/5 <= ctx,
    // hence 5/6 of it. Writing `with_margin(ctx - overhead)` instead — which
    // the first draft did — hands out a budget 20% larger than the window and
    // every batch overflows.
    let usable = SUMMARY_NUM_CTX * 5 / 6;
    let budget = usable.saturating_sub(overhead + SUMMARY_NUM_PREDICT);

    let mut batches = Vec::new();
    let mut start = 0usize;
    let mut cost = 0u32;
    for (i, message) in removed.iter().enumerate() {
        // Measured on what is actually sent, not on the message. The rendering
        // elides file bodies, so batching on the raw size splits a span that
        // would have fitted in one pass — paying a second inference for text
        // that never leaves.
        let this = summary_cost(message);
        if i > start && cost + this > budget {
            batches.push((start, i));
            start = i;
            cost = 0;
        }
        cost += this;
    }
    if start < removed.len() {
        batches.push((start, removed.len()));
    }
    batches
}

/// Replace a bulky argument value with its size.
///
/// The body of a written file is the largest thing in a removed span and the
/// least worth summarising: it is on disk, and the prompt already says to omit
/// what left its result in a file. One `write_file` call in the fixtures
/// carries 4002 characters of spec text and on its own forces a second
/// summarisation pass — paying an inference to send a file body to something
/// instructed to ignore it. What matters is that the call happened and to
/// which path, and both survive.
fn elide_bulk(arguments: &serde_json::Value) -> String {
    const KEEP: usize = 120;
    let Some(fields) = arguments.as_object() else {
        return arguments.to_string();
    };
    let mut out = serde_json::Map::new();
    for (key, value) in fields {
        match value.as_str() {
            Some(text) if text.chars().count() > KEEP => {
                out.insert(
                    key.clone(),
                    serde_json::Value::String(format!("<{} chars>", text.chars().count())),
                );
            }
            _ => {
                out.insert(key.clone(), value.clone());
            }
        }
    }
    serde_json::Value::Object(out).to_string()
}

/// What one message costs once rendered for the summariser.
pub fn summary_cost(message: &ChatMessage) -> u32 {
    crate::estimate_tokens(
        &summary_input(std::slice::from_ref(message)),
        crate::TextProfile::ToolOutput,
    )
}

/// Render one batch as the text the summariser reads.
pub fn summary_input(batch: &[ChatMessage]) -> String {
    batch
        .iter()
        .map(|m| {
            let calls = m
                .tool_calls
                .as_ref()
                .map(|c| {
                    c.iter()
                        .map(|x| {
                            format!("{}({})", x.function.name, elide_bulk(&x.function.arguments))
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .unwrap_or_default();
            // The call and its arguments matter more than the prose around
            // them: `curl localhost:10255` repeated eight times is the fact
            // worth carrying, and it lives in the arguments.
            format!("[{}] {}{}", m.role, calls, m.content)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The message a summary becomes once it is back.
///
/// A `user` turn rather than a `system` one: the agent loops already carry a
/// system prompt, and a second one arriving mid-conversation has been read by
/// small models as a new set of instructions rather than as context.
pub fn summary_message(summary: &str, removed: usize) -> ChatMessage {
    ChatMessage::new(
        "user",
        &format!("[{removed} earlier messages removed. What they established:\n{summary}]"),
    )
}

// ---------------------------------------------------------------------------
// Last resort: giving up capability to fit the rung
// ---------------------------------------------------------------------------

/// The tools this turn has actually reached for.
///
/// Read off the messages rather than tracked alongside them: the transcript is
/// what the model will see, so a tool it used is one it can be expected to use
/// again, and anything derived from a second source could disagree with it.
pub fn tools_used(messages: &[ChatMessage]) -> std::collections::BTreeSet<String> {
    messages
        .iter()
        .filter_map(|message| message.tool_calls.as_ref())
        .flatten()
        .map(|call| call.function.name.clone())
        .collect()
}

/// Drop the tools this turn has not touched.
///
/// **This takes capability away from a running agent**, which is why it is
/// last and not first. The trade is explicit: a turn whose floor exceeds the
/// window it is offered is a turn that fails, and an agent with four tools
/// that runs beats an agent with twelve that does not.
///
/// `finish_task` always survives. An agent that cannot declare completion can
/// only stop by running out, and running out is recorded as a failure.
///
/// Measured on 2026-09-26: twelve schemas cost `command` 2188 tokens of a
/// floor between 4773 and 5185, against a 4096 rung the pool was offering on
/// 104 of 231 refusals.
pub fn shed_unused_tools(tools: &[Tool], used: &std::collections::BTreeSet<String>) -> Vec<Tool> {
    tools
        .iter()
        .filter(|tool| tool.function.name == "finish_task" || used.contains(&tool.function.name))
        .cloned()
        .collect()
}

/// Cut the advisory blocks from a system prompt.
///
/// Guidelines and the skills paragraph are advice: losing them makes an agent
/// worse, not incapable, which is the distinction that decides what a last
/// resort may take. The persona and the tool inventory stay — the first is
/// who the agent is and the second is what it may call, and an agent that
/// forgets either is not a smaller agent.
///
/// Line-oriented, not a byte marker. A first version searched for the exact
/// sequence `\n\n## ` to find where a section ended, which stops matching the
/// moment a line is indented — and then the cut runs to the end of the prompt
/// and takes the tool inventory with it. A test caught that, and the lesson is
/// that a rule keyed on exact formatting is a rule that fails silently the day
/// formatting changes.
pub fn strip_guidance(system: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    let mut skipping = false;
    for line in system.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("## Project Guidelines")
            || trimmed.starts_with("Skills: before a specialized")
        {
            skipping = true;
            continue;
        }
        // Any other heading this daemon writes ends the skip. `## Available
        // tools` is the one that matters: it is capability, not advice.
        if skipping && trimmed.starts_with("## ") {
            skipping = false;
        }
        if !skipping {
            kept.push(line);
        }
    }
    kept.join("\n").trim_end().to_string()
}
