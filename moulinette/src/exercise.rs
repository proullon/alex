use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
pub struct ExerciseFile {
    pub exercise: ExerciseMeta,
    pub setup: Option<Setup>,
    pub task: Task,
    pub validation: Validation,
    /// Path to a MODEL.md file (relative to exercises dir) to inject into agent prompts.
    pub model_file: Option<String>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct ExerciseMeta {
    pub id: String,
    pub name: String,
    pub difficulty: u8,
    pub timeout_secs: u64,
    /// Seating by database id, both of which are now refused at load time.
    ///
    /// They are in the shape only so that an exercise file carrying one is
    /// *rejected* rather than parsed: serde drops an unknown key in silence,
    /// which is how `agent_id = 6` survived in four files long after it had
    /// stopped seating anyone. 43 then spent its whole 300 s budget being
    /// answered by `veilleur` instead of the archivist.
    pub agent_id: Option<i64>,
    pub agent_ids: Option<Vec<i64>>,
    /// The same list, by name, which is what an exercise actually means.
    ///
    /// Ids are database-specific: `6` is the archivist on this daemon and
    /// something else on a fresh one, so numbers silently seat the wrong
    /// agents instead of failing. Resolved against `GET /agents`, and an
    /// unknown name fails the exercise with the list of real ones.
    pub agent_names: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
pub struct Setup {
    pub commands: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct Task {
    pub prompt: Option<String>,
    pub prompts: Option<Vec<String>>,
}

impl Task {
    /// Return the list of prompts to send sequentially.
    /// Supports both single `prompt` and multi-step `prompts`.
    pub fn all_prompts(&self) -> Vec<&str> {
        if let Some(prompts) = &self.prompts {
            prompts.iter().map(|s| s.as_str()).collect()
        } else if let Some(prompt) = &self.prompt {
            vec![prompt.as_str()]
        } else {
            vec![]
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct Validation {
    /// Command run inside the agent container. Optional: an exercise against a
    /// prose agent has no container and asserts on the reply instead.
    #[serde(default)]
    pub command: String,
    /// Substrings the last assistant message must contain.
    pub expect_reply_contains_all: Option<Vec<String>>,
    /// Substrings the last assistant message must NOT contain. This is how a
    /// refusal is tested: the literary agent must never produce the final text.
    pub expect_reply_absent_all: Option<Vec<String>>,
    pub expect_exit_code: Option<i32>,
    pub expect_stdout_contains: Option<String>,
    pub expect_stdout_contains_all: Option<Vec<String>>,
    pub expect_stdout_regex: Option<String>,
    /// Substrings matched against the normalized SSE event log.
    pub expect_events_contains: Option<Vec<String>>,
    /// Substrings that must not occur in the normalized SSE event log.
    pub expect_events_absent: Option<Vec<String>>,
    /// Expected error event text for requests that should be rejected early.
    pub expect_error_contains: Option<String>,
}

impl Validation {
    /// Bearer token for exercises that call alexd's own API, taken from the
    /// same source the client uses. Empty when unset, which is correct against
    /// a daemon without auth.
    fn alex_token() -> String {
        client::auth::token().unwrap_or_default()
    }

    /// Return a copy with `{{conv_id}}` replaced in all string fields.
    pub fn with_conv_id(&self, conv_id: &str) -> Self {
        Self {
            command: self
                .command
                .replace("{{conv_id}}", conv_id)
                .replace("{{alex_token}}", &Self::alex_token()),
            expect_exit_code: self.expect_exit_code,
            expect_stdout_contains: self.expect_stdout_contains.as_ref().map(|s| {
                s.replace("{{conv_id}}", conv_id)
                    .replace("{{alex_token}}", &Self::alex_token())
            }),
            expect_stdout_contains_all: self.expect_stdout_contains_all.as_ref().map(|v| {
                v.iter()
                    .map(|s| s.replace("{{conv_id}}", conv_id))
                    .collect()
            }),
            expect_stdout_regex: self.expect_stdout_regex.as_ref().map(|s| {
                s.replace("{{conv_id}}", conv_id)
                    .replace("{{alex_token}}", &Self::alex_token())
            }),
            expect_reply_contains_all: self.expect_reply_contains_all.clone(),
            expect_reply_absent_all: self.expect_reply_absent_all.clone(),
            expect_events_contains: self.expect_events_contains.clone(),
            expect_events_absent: self.expect_events_absent.clone(),
            expect_error_contains: self.expect_error_contains.clone(),
        }
    }

    /// True when this validation only inspects the reply, so no container
    /// command needs running — the case for a prose agent.
    pub fn is_reply_only(&self) -> bool {
        self.command.trim().is_empty()
    }
}

pub fn load_exercise(path: &Path) -> Result<ExerciseFile> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("reading exercise file: {}", path.display()))?;
    let exercise: ExerciseFile = toml::from_str(&content)
        .with_context(|| format!("parsing exercise: {}", path.display()))?;
    // Ids are database-specific: `6` is the archivist on this daemon and
    // something else on a fresh one. An exercise that seats by number either
    // seats the wrong agent or, since the runner stopped reading `agent_id`,
    // nobody at all -- and in both cases the suite still reports a result.
    if exercise.exercise.agent_id.is_some() || exercise.exercise.agent_ids.is_some() {
        anyhow::bail!(
            "{}: seating by id is refused -- use `agent_names = [\"archiviste\"]`. \
             Numbers mean different agents on different databases, and `agent_id` \
             stopped seating anyone at all.",
            path.display()
        );
    }
    Ok(exercise)
}

pub fn load_all_exercises(dir: &Path) -> Result<Vec<ExerciseFile>> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading exercises dir: {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "toml"))
        .collect();
    entries.sort();

    let mut exercises = Vec::new();
    for path in entries {
        exercises.push(load_exercise(&path)?);
    }
    Ok(exercises)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every exercise file parses, and every regex in one compiles.
    ///
    /// Both used to be found only by running the suite: a mistyped key is
    /// silently ignored by serde until the assertion it belonged to never
    /// fires, and a bad `expect_stdout_regex` only blows up at validation,
    /// after the model has already spent its minutes. Neither needs a GPU to
    /// catch, so neither should cost one.
    #[test]
    fn all_exercises_parse() {
        let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/exercises"));
        let exercises = load_all_exercises(dir).expect("exercises load");
        assert!(exercises.len() > 50, "found only {}", exercises.len());

        for ex in &exercises {
            assert!(
                !ex.task.all_prompts().is_empty(),
                "{}: no prompt to send",
                ex.exercise.id
            );
            if let Some(pattern) = &ex.validation.expect_stdout_regex {
                regex::Regex::new(pattern)
                    .unwrap_or_else(|e| panic!("{}: bad regex {pattern:?}: {e}", ex.exercise.id));
            }
        }
    }
    /// Seating by id is refused loudly rather than ignored.
    ///
    /// The whole point of the field still existing: dropping it from the
    /// struct would make serde skip the key in silence, which is the failure
    /// this guard exists to end. `all_exercises_parse` above covers the real
    /// files; this covers the message a new one would get.
    #[test]
    fn an_exercise_seated_by_id_is_refused() {
        let dir = std::env::temp_dir().join("moulinette-agent-id-refused");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("99_seated_by_id.toml");
        std::fs::write(
            &path,
            "[exercise]\nid = \"99\"\nname = \"n\"\ndifficulty = 1\n\
             timeout_secs = 10\nagent_id = 6\n\n[task]\nprompt = \"hi\"\n\n\
             [validation]\ncommand = \"\"\n",
        )
        .expect("write");
        let err = load_exercise(&path).expect_err("must refuse");
        let msg = format!("{err:#}");
        assert!(msg.contains("agent_names"), "unhelpful message: {msg}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
