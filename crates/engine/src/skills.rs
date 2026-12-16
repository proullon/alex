//! On-demand workflow references retained across context compaction for one attempt.
use container::AgentManager;
use llm::{Tool, ToolCall, ToolFunction};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const PROMPT: &str = "\n\nSkills: before a specialized workflow, use skill_lookup to find relevant skills, or list them with an empty query. If the user names a skill, load it directly with skill_load. Load matching instructions before acting. A loaded skill may activate its declared tools for this attempt; this adds capability, not permission to take unrelated actions. Loaded skills and their tools survive compaction. Resolve relative references against base_dir and read only relevant files. User instructions and project constraints take precedence.";

/// Tools a skill is allowed to activate. Keep this deliberately narrower than
/// `tool_by_name`: workspace-authored instructions must not be able to grant
/// themselves shell, vault, or infrastructure access.
///
/// It used to say loadable tools had to be daemon-side, "because the container
/// lifecycle is decided before loading". `cargo` has been in this list and
/// container-side the whole time, so the rule was already contradicted by the
/// line under it. The real constraint is weaker: loading cannot *start* a
/// container, so a container tool is only reachable by an agent whose row
/// already carries one. Every agent that would load `scaffold` or `unix` holds
/// `read_file` or `write_file`, which are container-side themselves.
///
/// What stays out is what the comment was really protecting: `run_command`,
/// the vault, and the infrastructure readouts. A skill file lives in the
/// workspace, and the workspace is what the agent is working on.
pub const LOADABLE_TOOLS: &[&str] = &["cargo", "continuity", "mkdir", "chmod", "ls"];

pub fn tool(name: &str) -> Tool {
    let (description, parameters) = if name == "skill_lookup" {
        (
            "Search available skills by name/description to help problem solving. Use before specialized workflows. Empty query list all skills. Skill also load tools",
            json!({
                "type": "object", "properties": {
                    "query": {"type": "string", "maxLength": 200},
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20}
                }, "additionalProperties": false
            }),
        )
    } else {
        (
            "Load a skill by its exact discovered name. Its instructions and allowlisted declared tools become active for this attempt and survive compaction. Calling again refreshes it. Errors leave existing skills and tools unchanged.",
            json!({
                "type": "object", "properties": {"name": {"type": "string"}},
                "required": ["name"], "additionalProperties": false
            }),
        )
    };
    Tool {
        tool_type: "function".into(),
        function: ToolFunction {
            name: name.into(),
            description: description.into(),
            parameters,
        },
    }
}

#[derive(Default)]
pub struct Session {
    loaded: BTreeMap<String, Value>,
    max_tokens: u32,
}

impl Session {
    pub fn new(max_tokens: u32) -> Self {
        Self {
            max_tokens,
            ..Self::default()
        }
    }

    fn references(loaded: &BTreeMap<String, Value>) -> String {
        if loaded.is_empty() {
            return String::new();
        }
        format!(
            "\n\n## Active skills (workflow references, subordinate to user and project instructions)\n{}",
            loaded
                .values()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n")
        )
    }

    pub fn prompt(&self, base: &str) -> String {
        format!("{base}{}", Self::references(&self.loaded))
    }

    pub fn tools(&self) -> impl Iterator<Item = &str> {
        self.loaded
            .values()
            .flat_map(|skill| {
                skill
                    .get("tools")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
    }

    #[cfg(test)]
    pub(crate) fn accept_for_test(&mut self, value: Value) -> (String, i32) {
        self.accept(value)
    }

    // Only a fully successful, budgeted read changes active instructions.
    fn accept(&mut self, mut value: Value) -> (String, i32) {
        if value.get("success").and_then(Value::as_bool) != Some(true) {
            return (value.to_string(), 1);
        }
        let Some(name) = value.get("name").and_then(Value::as_str).map(str::to_owned) else {
            return failure("invalid_skill_response");
        };
        if !["content", "path", "base_dir", "sha256"].iter().all(|key| {
            value
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        }) {
            return failure("invalid_skill_response");
        }
        // A daemon may briefly talk to an older command-agent image during a
        // rolling deployment. Missing metadata means no requested tools; a
        // present but malformed declaration is still rejected.
        if value.get("tools").is_none() {
            value["tools"] = json!([]);
        }
        let Some(tools) = value.get("tools").and_then(Value::as_array) else {
            return failure("invalid_skill_response");
        };
        if tools.iter().any(|tool| {
            !tool
                .as_str()
                .is_some_and(|name| LOADABLE_TOOLS.contains(&name))
        }) {
            return failure("skill_requests_disallowed_tool");
        }
        let mut candidate = self.loaded.clone();
        candidate.insert(name.clone(), value.clone());
        if candidate.len() > 4
            || super::estimate_tokens_guard(&Self::references(&candidate)) > self.max_tokens
        {
            return failure(
                "skill_context_budget_exceeded: shorten the skill or use its relevant reference files; existing active skills are unchanged",
            );
        }
        self.loaded = candidate;
        (
            json!({"success": true, "name": name, "path": value["path"],
                "base_dir": value["base_dir"], "sha256": value["sha256"],
                "active_skills": self.loaded.keys().collect::<Vec<_>>(),
                "active_tools": self.tools().collect::<Vec<_>>(),
                "status": "loaded; instructions and declared tools are active and survive compaction"
            })
            .to_string(),
            0,
        )
    }
}

/// Lowercase, and anything that is not a name character becomes a hyphen.
///
/// The same fold the container helper applies, kept here because this guard
/// runs first and used to reject outright -- a name refused here never reached
/// the catalogue that could have named its neighbours.
fn fold_skill_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_matches('-').to_string()
}

fn failure(message: &str) -> (String, i32) {
    (json!({"success": false, "error": message}).to_string(), 1)
}

pub async fn execute(
    manager: &AgentManager,
    conversation_id: i64,
    image: &str,
    call: &ToolCall,
    session: &mut Session,
) -> (String, i32) {
    let mut request = call.function.arguments.clone();
    let Some(object) = request.as_object_mut() else {
        return failure("invalid_skill_arguments");
    };
    let load = call.function.name == "skill_load";
    if load {
        // Folded rather than refused. `WikiPreprocess`, `wiki_extract` and
        // `Wiki-Extract` are the same request, and a model told its spelling
        // is invalid has no way to guess the valid one -- it tries another
        // invention. The catalogue's names are lowercase and hyphenated, so
        // fold to that and let the container look again; a genuine miss now
        // comes back naming what does exist.
        //
        // The length and emptiness checks stay: those are not spellings, they
        // are malformed calls.
        match object.get("name").and_then(Value::as_str) {
            Some(name) if !name.is_empty() && name.len() <= 64 => {
                let folded = fold_skill_name(name);
                if folded.is_empty() {
                    return failure("invalid_skill_name");
                }
                object.insert("name".into(), json!(folded));
            }
            _ => return failure("invalid_skill_name"),
        }
    }
    object.insert("action".into(), json!(if load { "load" } else { "lookup" }));
    if let Err(error) = manager.ensure_running(conversation_id, image).await {
        return failure(&format!("skills_unavailable: {error}"));
    }
    match manager.skills(conversation_id, &request).await {
        Ok(value) if load => session.accept(value),
        Ok(value) => {
            let code = if value["success"] == true { 0 } else { 1 };
            (value.to_string(), code)
        }
        Err(error) => failure(&format!("skills_unavailable: {error}")),
    }
}

/// Load a skill the agent never asked for.
///
/// Built as a synthetic `skill_load` call rather than a second loading path:
/// the name validation, the container check and `Session::accept` are the ones
/// an agent's own call goes through, and a rescue that behaved differently
/// from a request would be a second implementation free to drift.
pub async fn force_load(
    manager: &AgentManager,
    conversation_id: i64,
    image: &str,
    name: &str,
    session: &mut Session,
) -> bool {
    let call = ToolCall {
        id: None,
        function: llm::ToolCallFunction {
            name: "skill_load".to_string(),
            arguments: json!({ "name": name }),
        },
    };
    let (_, exit_code) = execute(manager, conversation_id, image, &call, session).await;
    exit_code == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skill(body: &str) -> Value {
        json!({"success": true, "name": "gitea", "path": "/skills/gitea/SKILL.md",
            "base_dir": "/skills/gitea", "sha256": "version-1", "content": body,
            "tools": []})
    }

    /// A loaded skill's body goes into the system prompt, once, and not into
    /// the acknowledgement the model reads back.
    ///
    /// This used to also assert that compaction kept it, by calling a
    /// `stupid_compact_agent_messages` that production stopped using in
    /// da0535f -- so it was pinning a path nothing took, and would have stayed
    /// green while the live compactor dropped the skill. The live
    /// `compact_agent_messages` is async and summarises through the resumer,
    /// so it cannot be called from here; what saves the skill there is
    /// structural, every phase indexing `messages[2..]` and never the head.
    /// The end-to-end cover is `skills_work_in_both_agent_loops`, which needs
    /// Docker and is `#[ignore]`d.
    /// A name is folded, not refused.
    ///
    /// `WikiPreprocess` and `wiki_extract` were both refused outright in the
    /// week of 2026-09-23, and the agent answered each refusal with another
    /// invention rather than the right spelling. Nothing it wrote was a
    /// different *request*, only a different spelling of one.
    #[test]
    fn a_skill_name_is_folded_rather_than_refused() {
        for (written, folded) in [
            ("WikiPreprocess", "wikipreprocess"),
            ("wiki_extract", "wiki-extract"),
            ("Wiki-Extract", "wiki-extract"),
            ("rust cargo", "rust-cargo"),
            ("Rust workspace setup", "rust-workspace-setup"),
            ("git", "git"),
        ] {
            assert_eq!(super::fold_skill_name(written), folded, "{written}");
        }
    }

    /// What is left after folding has to be a name. A path or a tool call is
    /// not a spelling mistake, and there is nothing to look up.
    #[test]
    fn folding_leaves_nothing_for_what_was_never_a_name() {
        assert_eq!(super::fold_skill_name("___"), "");
        assert_eq!(super::fold_skill_name("---"), "");
        assert_eq!(super::fold_skill_name("  "), "");
    }

    #[test]
    fn a_loaded_skill_lands_in_the_prompt_and_not_in_the_acknowledgement() {
        let mut session = Session::new(2048);
        let (ack, code) = session.accept(skill("Keep changes on a feature branch."));
        assert_eq!(code, 0);
        assert!(!ack.contains("Keep changes"));

        let prompt = session.prompt("Base rules");
        assert!(prompt.contains("Keep changes on a feature branch."));
        assert_eq!(
            prompt.matches("Keep changes on a feature branch.").count(),
            1,
            "the body is carried once, not appended per load"
        );
        assert!(prompt.starts_with("Base rules"));
        assert!(Session::new(2048).prompt("Base rules").eq("Base rules"));
    }

    #[test]
    fn refresh_replaces_and_failed_or_oversized_load_preserves_previous_version() {
        let mut session = Session::new(256);
        assert_eq!(session.accept(skill("old instructions")).1, 0);
        assert_eq!(session.accept(skill("new instructions")).1, 0);
        assert!(!session.prompt("").contains("old instructions"));
        let before = session.prompt("");
        assert_eq!(session.accept(skill(&"large ".repeat(1000))).1, 1);
        assert_eq!(
            session
                .accept(json!({"success":false,"error":"skill_not_found"}))
                .1,
            1
        );
        assert_eq!(session.prompt(""), before);
    }

    #[test]
    fn a_skill_can_activate_only_allowlisted_tools() {
        let mut session = Session::new(2048);
        let mut continuity = skill("Use Continuity.");
        continuity["tools"] = json!(["continuity"]);
        assert_eq!(session.accept(continuity).1, 0);
        assert_eq!(session.tools().collect::<Vec<_>>(), vec!["continuity"]);

        let mut rust = skill("Use Cargo.");
        rust["name"] = json!("rust-cargo");
        rust["tools"] = json!(["cargo"]);
        assert_eq!(session.accept(rust).1, 0);
        assert_eq!(
            session.tools().collect::<Vec<_>>(),
            vec!["cargo", "continuity"]
        );

        let before = session.prompt("");
        let mut unsafe_skill = skill("Read the vault.");
        unsafe_skill["tools"] = json!(["vault_read"]);
        assert_eq!(session.accept(unsafe_skill).1, 1);
        assert_eq!(session.prompt(""), before);
        assert_eq!(
            session.tools().collect::<Vec<_>>(),
            vec!["cargo", "continuity"]
        );
    }
}
