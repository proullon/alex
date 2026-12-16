use serde::{Deserialize, Serialize};
use sqlx::Result;
use tracing::debug;

use crate::Database;

/// A capability an agent may be granted.
///
/// An enum rather than a free string because `agents.tools` was a
/// comma-separated list validated only at the API boundary: a row hand-edited
/// in SQLite could name a tool that does not exist, and the agent loop could
/// only warn and skip it. A name that cannot be spelled wrong cannot be
/// skipped.
///
/// The variants are the whole vocabulary. `AgentTool::CODING` is the set a
/// coding agent gets, written out rather than implied: `tools = NULL` used to
/// mean "all of them", which made an empty list and an unset list two different
/// kinds of nothing.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentTool {
    RunCommand,
    WriteFile,
    /// Write a file by naming an extent of the task instead of retyping it.
    ///
    /// Granted alongside `WriteFile` rather than instead of it: content the
    /// task does not quote still has to come from the model.
    EditFile,
    ReadFile,
    FindBlock,
    Continuity,
    /// Tasks on the conversation, for the agents that hand work out.
    ///
    /// Separate from `Continuity`, which is the external tracker and outlives
    /// every conversation. This one never leaves the conversation it is
    /// called in, and the list it writes is what the clients display and what
    /// the next agent to start reads.
    ConversationTask,
    Question,
    SkillLookup,
    SkillLoad,
    VaultSearch,
    VaultRead,
    VaultList,
    ServiceStatus,
    InfraReport,
    GpuStatus,
    /// The journal and Prometheus, read-only and whitelisted per host.
    ///
    /// One tool for two sources because the question is one question: what did
    /// this service do. See `logs.rs` for why it is not two.
    Logs,
    /// One read-only SQL query against a database declared on the host.
    ///
    /// Read-only is the server's guarantee, not a keyword filter -- see
    /// `sql.rs`. Named connections only, so the model never holds a URL.
    SqlQuery,
    /// Alex's own running state: version, settings, agents, and the trace that
    /// explains a failed turn. Read directly from the database and the trace
    /// store, never over HTTP -- see `selfapi.rs`.
    AlexdApi,
    /// One declared command on another machine, by name, over ssh.
    ///
    /// The riskiest tool in the set, and the only one whose security boundary
    /// is a config file rather than this code: the file says which commands
    /// exist. See `ssh.rs`.
    SshExec,
    WebSearch,
    WebFetch,
    Quote,
    FinishTask,
    Cargo,
    Python,
    Ls,
    Cd,
    Mkdir,
    Chmod,
    Go,
    Gradle,
    Git,
    Tea,
    Make,
}

impl AgentTool {
    /// Every tool that exists, for validation and error messages.
    pub const ALL: [AgentTool; 35] = [
        AgentTool::RunCommand,
        AgentTool::WriteFile,
        AgentTool::EditFile,
        AgentTool::ReadFile,
        AgentTool::FindBlock,
        AgentTool::Continuity,
        AgentTool::ConversationTask,
        AgentTool::Question,
        AgentTool::SkillLookup,
        AgentTool::SkillLoad,
        AgentTool::VaultSearch,
        AgentTool::VaultRead,
        AgentTool::VaultList,
        AgentTool::ServiceStatus,
        AgentTool::InfraReport,
        AgentTool::GpuStatus,
        AgentTool::Logs,
        AgentTool::SqlQuery,
        AgentTool::AlexdApi,
        AgentTool::SshExec,
        AgentTool::WebSearch,
        AgentTool::WebFetch,
        AgentTool::Quote,
        AgentTool::FinishTask,
        AgentTool::Cargo,
        AgentTool::Python,
        AgentTool::Ls,
        AgentTool::Cd,
        AgentTool::Mkdir,
        AgentTool::Chmod,
        AgentTool::Go,
        AgentTool::Gradle,
        AgentTool::Git,
        AgentTool::Tea,
        AgentTool::Make,
    ];

    /// What a coding agent is granted. The vault tools are deliberately out:
    /// the coding agent has no business reading the user's notes, and every tool
    /// added past roughly five costs small models their tool-call formatting.
    ///
    /// `thinker` was removed in v29. It was a second LLM call the agent could
    /// trigger to read whole files and write prose to a scratch file, and it
    /// existed because `read_file` truncated at 2000 characters — a limit that
    /// has since become a fifth of the live window, so the problem it solved
    /// had largely dissolved under it.
    pub const CODING: [AgentTool; 11] = [
        AgentTool::RunCommand,
        AgentTool::WriteFile,
        // Past the "roughly five tools" caution above, and worth it: this is
        // the one that keeps a write inside `num_predict`, so leaving it out
        // would cost the formatting it is meant to protect.
        AgentTool::EditFile,
        AgentTool::ReadFile,
        AgentTool::FindBlock,
        AgentTool::SkillLookup,
        AgentTool::SkillLoad,
        AgentTool::FinishTask,
        AgentTool::Cd,
        AgentTool::Mkdir,
        AgentTool::Chmod,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            AgentTool::RunCommand => "run_command",
            AgentTool::WriteFile => "write_file",
            AgentTool::EditFile => "edit_file",
            AgentTool::ReadFile => "read_file",
            AgentTool::FindBlock => "find_block",
            AgentTool::Continuity => "continuity",
            AgentTool::ConversationTask => "conversation_task",
            AgentTool::Question => "question",
            AgentTool::SkillLookup => "skill_lookup",
            AgentTool::SkillLoad => "skill_load",
            AgentTool::VaultSearch => "vault_search",
            AgentTool::VaultRead => "vault_read",
            AgentTool::VaultList => "vault_list",
            AgentTool::ServiceStatus => "service_status",
            AgentTool::InfraReport => "infra_report",
            AgentTool::GpuStatus => "gpu_status",
            AgentTool::Logs => "logs",
            AgentTool::SqlQuery => "sql_query",
            AgentTool::AlexdApi => "alexd_api",
            AgentTool::SshExec => "ssh_exec",
            AgentTool::WebSearch => "web_search",
            AgentTool::WebFetch => "web_fetch",
            AgentTool::Quote => "quote",
            AgentTool::FinishTask => "finish_task",
            AgentTool::Cargo => "cargo",
            AgentTool::Python => "python3",
            AgentTool::Ls => "ls",
            AgentTool::Cd => "cd",
            AgentTool::Mkdir => "mkdir",
            AgentTool::Chmod => "chmod",
            AgentTool::Go => "go",
            AgentTool::Gradle => "gradle",
            AgentTool::Git => "git",
            AgentTool::Tea => "tea",
            AgentTool::Make => "make",
        }
    }

    pub fn parse(name: &str) -> Option<AgentTool> {
        AgentTool::ALL
            .into_iter()
            .find(|t| t.as_str() == name.trim())
    }

    /// Whether this tool leaves something behind.
    ///
    /// Narrower than [`changes_state`], which answers "can this agent act at
    /// all" and counts a listing as an action. The declaration gate needs the
    /// other question: `cd` and `ls` are how an agent finds its bearings, and
    /// gating them makes it declare before it can look -- which is what
    /// 12_git_clone_push did on 2026-10-02, declaring seven times without ever
    /// cloning because its first `cd` was refused.
    ///
    /// `mkdir` stays on this side: creating a directory is a change, however
    /// small, and an agent that makes one has started working.
    pub fn writes(self) -> bool {
        !matches!(self, AgentTool::Ls | AgentTool::Cd) && self.changes_state()
    }

    /// Whether this tool can change anything outside the conversation.
    ///
    /// The narration guard asks an agent that answered in prose to "call a tool
    /// and actually do it". For an agent whose whole tool set only *reads*,
    /// there is nothing to do: its deliverable is the prose. `veilleur`
    /// reported two hosts down — correctly, from live data — was told to act,
    /// obeyed by calling its read-only tools again, reported again, and was
    /// killed by the loop detector.
    ///
    /// Derived from the tool set rather than declared per agent: a row already
    /// says what it can do, and a second field saying the same thing would be
    /// the one that goes stale.
    ///
    /// `conversation_task` is deliberately absent. It writes the conversation's
    /// own task list and nothing else, so an agent holding only that tool still
    /// has prose as its deliverable. Granting it to `alex` on 2026-10-06 — whose
    /// tool set had been empty — flipped this predicate and the narration guard
    /// started telling it to act; with one tool to its name it called
    /// `conversation_task` until the loop detector killed the turn, on
    /// `01_write_file` of all things. That is the `veilleur` story above,
    /// repeated with a different tool.
    pub fn changes_state(self) -> bool {
        matches!(
            self,
            AgentTool::RunCommand
                | AgentTool::WriteFile
                | AgentTool::EditFile
                | AgentTool::Continuity
                | AgentTool::Cargo
                | AgentTool::Python
                | AgentTool::Ls
                | AgentTool::Cd
                | AgentTool::Mkdir
                | AgentTool::Chmod
                | AgentTool::Go
                | AgentTool::Gradle
                | AgentTool::Git
                | AgentTool::Tea
                | AgentTool::Make
        )
    }

    /// The binary this tool runs, for the tools that run one.
    ///
    /// The tool is named after the program, so the agent's tool set *is* the
    /// list of binaries it may run — no second column to keep in step with the
    /// first. The model supplies arguments and never the program.
    pub fn binary(self) -> Option<&'static str> {
        match self {
            AgentTool::Cargo => Some("cargo"),
            AgentTool::Python => Some("python3"),
            AgentTool::Ls => Some("ls"),
            AgentTool::Chmod => Some("chmod"),
            AgentTool::Go => Some("go"),
            AgentTool::Gradle => Some("gradle"),
            AgentTool::Git => Some("git"),
            AgentTool::Tea => Some("tea"),
            AgentTool::Make => Some("make"),
            _ => None,
        }
    }

    /// Whether this tool needs the conversation's container. The rest run in
    /// the daemon, which is what lets a vault agent exist with no Docker at
    /// all.
    pub fn runs_in_container(self) -> bool {
        !matches!(
            self,
            AgentTool::Continuity
                | AgentTool::ConversationTask
                | AgentTool::Question
                | AgentTool::VaultSearch
                | AgentTool::VaultRead
                | AgentTool::VaultList
                | AgentTool::ServiceStatus
                | AgentTool::InfraReport
                | AgentTool::GpuStatus
                | AgentTool::Logs
                | AgentTool::SqlQuery
                | AgentTool::AlexdApi
                | AgentTool::SshExec
                | AgentTool::WebSearch
                | AgentTool::WebFetch
                | AgentTool::Quote
        )
    }

    /// Parse a stored comma-separated list, dropping names that do not exist.
    ///
    /// Dropping rather than failing: a row edited by hand should cost one
    /// capability, not the whole agent. `PATCH /agents/:id` refuses an unknown
    /// name outright, so a typo arriving through the API still fails the
    /// request that made it.
    pub fn parse_list(stored: &str) -> Vec<AgentTool> {
        stored
            .split(',')
            .filter(|n| !n.trim().is_empty())
            .filter_map(AgentTool::parse)
            .collect()
    }

    pub fn join(tools: &[AgentTool]) -> String {
        tools
            .iter()
            .map(|t| t.as_str())
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// What counts as a turn done, for an agent that has a stricter answer than
/// "it replied".
///
/// **Data, not a branch.** The alternative was `if agent.name == "raymond"` in
/// the agent loop, which is the kind of line that rots: it names one row of a
/// table in code that serves all of them, and nothing makes it wrong when the
/// row changes. The tool set already says what an agent *can* do and
/// `classifier_prompt` what deserves reaching it; this says what its work
/// looks like when it is finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompletionRule {
    /// A reply ends the turn. The default, and what most agents want.
    ///
    /// It became the default when the intent classifier was removed: with the
    /// classifier, every loop turn was a delegated *task*, so demanding an
    /// action was reasonable. Without it, some loop turns are conversation,
    /// and an agent answering "ça va" would be nudged twice and killed as
    /// AGENT_FAILED. Demanding an action is now something a row asks for.
    Replied,
    /// The turn must call at least one tool.
    ///
    /// For a coding agent, prose is not the deliverable: an answer that
    /// describes the work instead of doing it reads as done and is not.
    Acted,
    /// The turn must have written to a file the task named.
    ///
    /// For a spec agent this is the difference between doing the work and
    /// describing it. Measured on 2026-09-20: over three attempts raymond
    /// composed the right block -- `**D01 — …** *(Q04)*`, correctly numbered --
    /// and put it in its chat reply every time instead of in the file. The
    /// prose was right and the spec stayed empty.
    MustWriteTarget,
    /// The turn must have put a task on the conversation or asked a question.
    ///
    /// For a planner, prose is never the deliverable: a plan described in a
    /// reply leaves the conversation with nothing that runs and nobody woken.
    /// `Acted` is not enough — lawrence can call `conversation_task list`,
    /// which succeeds, acts on nothing and ends the turn.
    ///
    /// 2026-10-12, after lawrence failed on `debug_fix`, was not retried, and
    /// the round ended on its failure until the exercise hit its ceiling. Two
    /// outcomes close its turn and they are the two it has tools for: a task
    /// somebody can do, or a question somebody can answer.
    MustPlanOrAsk,
}

impl CompletionRule {
    pub fn as_str(self) -> &'static str {
        match self {
            CompletionRule::Replied => "",
            CompletionRule::Acted => "acted",
            CompletionRule::MustWriteTarget => "must_write_target",
            CompletionRule::MustPlanOrAsk => "must_plan_or_ask",
        }
    }

    /// Unknown names fall back to `Replied` rather than failing the agent: a
    /// rule nobody understands should cost nothing, not make the row unusable.
    pub fn parse(stored: &str) -> CompletionRule {
        match stored.trim() {
            "acted" => CompletionRule::Acted,
            "must_write_target" => CompletionRule::MustWriteTarget,
            "must_plan_or_ask" => CompletionRule::MustPlanOrAsk,
            _ => CompletionRule::Replied,
        }
    }

    /// Whether this rule needs a write before the turn can be called done.
    pub fn needs_write(self) -> bool {
        matches!(self, CompletionRule::MustWriteTarget)
    }

    /// Whether this rule needs a task or a question before the turn is done.
    pub fn needs_plan_or_question(self) -> bool {
        matches!(self, CompletionRule::MustPlanOrAsk)
    }

    /// Whether this rule needs the turn to have called a tool at all.
    ///
    /// Writing is acting, so the write rule implies this one: an agent that
    /// owes a file cannot finish on prose either.
    pub fn needs_action(self) -> bool {
        matches!(
            self,
            CompletionRule::Acted | CompletionRule::MustWriteTarget
        )
    }
}

#[derive(Serialize, Debug)]
pub struct Agent {
    pub id: i64,
    pub name: String,
    /// Whether this agent may be selected or invoked. Disabled agents remain
    /// visible to administration endpoints so they can be re-enabled.
    pub enabled: bool,
    /// This agent's persona, in the **first person**.
    ///
    /// First person so that it can never be confused with a `summary`, which is
    /// third person and is injected into *other* agents' prompts. A persona
    /// written as "Tu es l'archiviste" and a description of the archivist read
    /// identically to a small model; "Je suis l'archiviste" and "agent de RAG
    /// sur le vault" cannot be mistaken for each other whichever context they
    /// land in.
    ///
    /// Required, not `Option`: an agent with no persona is one whose behaviour
    /// is decided somewhere else, and that somewhere else was the conversation.
    pub prompt: String,
    /// The models this agent may run on, best first.
    ///
    /// A list to prepare per-agent model scaling; today every list holds one
    /// element and the first is simply used. **No selection policy is
    /// implemented** — deciding between "the pool picks whichever fits" and "a
    /// strict fallback chain" is deliberately left open, because guessing it
    /// here would bake a placement rule into a storage change.
    pub model: Vec<String>,
    /// Requested inference power/speed policy for this agent.
    pub power_mode: String,
    /// One line **describing** this agent, in the third person, shown to the
    /// other participants so they can decide whether to address it.
    ///
    /// Not a persona and not an excerpt of one. `PATCH /agents/:id` refuses a
    /// summary that opens with "Tu es" or "You are".
    pub summary: String,
    /// Exactly what this agent may call. An empty list is an agent with no
    /// tools, which is a complete answer rather than a missing one.
    pub tools: Vec<AgentTool>,
    /// What finishing a turn means for this agent.
    pub completion_rule: CompletionRule,
    pub created_at: String,
    /// The container image, **filled in from the conversation**, never stored.
    ///
    /// Not a property of an agent at all; it lives here so the loops read one
    /// field instead of threading a second one through fifteen call sites, and
    /// it is skipped by serde so no API ever reports it as one.
    #[serde(skip)]
    pub image: String,
}

impl<'r> sqlx::FromRow<'r, sqlx::sqlite::SqliteRow> for Agent {
    fn from_row(row: &'r sqlx::sqlite::SqliteRow) -> Result<Self, sqlx::Error> {
        use sqlx::Row;
        let models: String = row.try_get("model")?;
        let power_mode: String = row.try_get("power_mode")?;
        let tools: String = row.try_get("tools")?;
        Ok(Agent {
            id: row.try_get("id")?,
            name: row.try_get("name")?,
            enabled: row.try_get::<i64, _>("enabled")? != 0,
            prompt: row.try_get("prompt")?,
            model: models
                .split(',')
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(str::to_string)
                .collect(),
            power_mode,
            summary: row.try_get("summary")?,
            tools: AgentTool::parse_list(&tools),
            completion_rule: CompletionRule::parse(
                row.try_get::<String, _>("completion_rule")?.as_str(),
            ),
            created_at: row.try_get("created_at")?,
            image: String::new(),
        })
    }
}

impl Agent {
    /// The model this agent runs on today: the first of its list.
    ///
    /// `None` when the list is empty, which is a misconfigured agent rather
    /// than a default — the caller decides what to do, and every caller
    /// currently falls back to the daemon's default model.
    pub fn primary_model(&self) -> Option<&str> {
        self.model.first().map(String::as_str)
    }

    /// Which provider this agent's model names, read off the name itself.
    ///
    /// `agents.backend` was a column that every row left NULL, so the answer
    /// came from `conversations.backend` — a conversation-level field deciding
    /// a participant's provider. The name already carries it: `gpt-4` is an
    /// OpenAI name and `qwen3.5:9b` an Ollama one, and no deployment has ever
    /// had one without the other.
    pub fn backend(&self) -> &'static str {
        match self.primary_model() {
            Some(m) if m.starts_with("gpt-") || m.starts_with("o1") || m.starts_with("o3") => {
                "openai"
            }
            _ => "ollama",
        }
    }

    /// Whether any of this agent's tools needs the conversation's container.
    pub fn needs_container(&self) -> bool {
        self.tools.iter().any(|t| t.runs_in_container())
    }
}

/// The fields `update_agent` may change, all absent by default.
///
/// A struct rather than eight positional `Option<&str>`: they are all the same
/// type, so a miscount compiles and silently writes the wrong column. That
/// happened twice while this signature was growing.
#[derive(Default, Debug)]
pub struct AgentUpdate<'a> {
    /// Enable or disable this agent without removing its configuration.
    pub enabled: Option<bool>,
    /// The models this agent may run on, best first. Replaces the whole list.
    pub model: Option<Vec<String>>,
    pub power_mode: Option<&'a str>,
    pub prompt: Option<&'a str>,
    /// The exact tool set. Replaces the whole list; an empty one is valid and
    /// means "no tools".
    pub tools: Option<Vec<AgentTool>>,
    pub summary: Option<&'a str>,
}

#[cfg(test)]
mod agent_read_tests {
    use super::*;

    /// The test that was missing, and the reason a bug shipped on 2026-09-20:
    /// verification read the database with `sqlite3` instead of through the
    /// code that reads it. A migration can write a column that no query ever
    /// selects, and nothing says so.
    ///
    /// It goes through `list_agents`, `get_agent` and `get_agent_by_name`
    /// because each carries its own explicit column list, and a column added
    /// to one is not added to the others. It watched `classifier_prompt` until
    /// v44 removed it; `completion_rule` now runs the same risk.
    #[tokio::test]
    async fn every_agent_read_path_returns_the_completion_rule() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        let db = Database::init(path.to_str().unwrap()).await.unwrap();

        let agents = db.list_agents().await.unwrap();
        let raymond = agents
            .iter()
            .find(|a| a.name == "raymond")
            .expect("raymond is created by a migration");
        assert_eq!(
            raymond.completion_rule,
            CompletionRule::MustWriteTarget,
            "list_agents dropped the column"
        );

        let by_id = db.get_agent(raymond.id).await.unwrap().unwrap();
        assert_eq!(by_id.completion_rule, raymond.completion_rule);
        let by_name = db.get_agent_by_name("raymond").await.unwrap().unwrap();
        assert_eq!(by_name.completion_rule, raymond.completion_rule);

        let continuity = agents
            .iter()
            .find(|a| a.name == "continuity")
            .expect("continuity is created by a migration");
        assert!(continuity.tools.contains(&AgentTool::Continuity));
        assert!(continuity.tools.contains(&AgentTool::ReadFile));
        assert!(continuity.tools.contains(&AgentTool::WriteFile));

        let rustacean = agents.iter().find(|a| a.name == "rustacean").unwrap();
        assert!(rustacean.tools.contains(&AgentTool::SkillLoad));
        assert!(
            !rustacean.tools.contains(&AgentTool::Continuity),
            "skill-capable agents activate continuity by loading its skill"
        );

        // A coding agent must ask for an action, or the classifier's removal
        // would let it finish a turn on prose.
        let command = agents.iter().find(|a| a.name == "command").unwrap();
        assert_eq!(command.completion_rule, CompletionRule::Acted);

        // And a reporting agent must not, or it dies the way veilleur did.
        let veilleur = agents.iter().find(|a| a.name == "veilleur").unwrap();
        assert_eq!(veilleur.completion_rule, CompletionRule::Replied);
    }
}

#[cfg(test)]
mod completion_rule_tests {
    use super::*;

    #[test]
    fn an_empty_rule_is_todays_behaviour() {
        assert_eq!(CompletionRule::parse(""), CompletionRule::Replied);
        assert!(!CompletionRule::parse("").needs_write());
    }

    /// An unknown rule must cost nothing, not make the row unusable: a daemon
    /// reading a database written by a newer one should degrade, not refuse.
    #[test]
    fn an_unknown_rule_degrades_to_replied() {
        assert_eq!(CompletionRule::parse("must_sing"), CompletionRule::Replied);
    }

    #[test]
    fn the_write_rule_round_trips() {
        let r = CompletionRule::parse("must_write_target");
        assert_eq!(r, CompletionRule::MustWriteTarget);
        assert!(r.needs_write());
        assert_eq!(CompletionRule::parse(r.as_str()), r);
        // And the empty spelling is what `Replied` stores, so a round trip
        // through the column keeps the default default.
        assert_eq!(CompletionRule::Replied.as_str(), "");
    }

    /// The read path, end to end: a migration that writes a rule no query
    /// selects is the bug v0.22.1 was about, and this is the column after it.
    #[tokio::test]
    async fn the_rule_survives_every_agent_read_path() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        let db = Database::init(path.to_str().unwrap()).await.unwrap();

        let agents = db.list_agents().await.unwrap();
        let raymond = agents.iter().find(|a| a.name == "raymond").unwrap();
        assert_eq!(raymond.completion_rule, CompletionRule::MustWriteTarget);

        let by_id = db.get_agent(raymond.id).await.unwrap().unwrap();
        assert_eq!(by_id.completion_rule, CompletionRule::MustWriteTarget);
        let by_name = db.get_agent_by_name("raymond").await.unwrap().unwrap();
        assert_eq!(by_name.completion_rule, CompletionRule::MustWriteTarget);

        // A coding agent asks for an action since v44: with the intent
        // classifier gone, nothing else stops it finishing a turn on prose.
        let command = agents.iter().find(|a| a.name == "command").unwrap();
        assert_eq!(command.completion_rule, CompletionRule::Acted);
    }

    /// v99 lets bibliothecaire read the graph it was built to check.
    ///
    /// Read back through `get_agent_by_name` rather than asserting on the
    /// UPDATE, because `parse_list` drops a tool name it does not recognise
    /// and only warns: a typo in the migration string is a capability not
    /// granted, with the row still looking updated.
    ///
    /// The four assertions are one state. Enabled without `sql_query` is the
    /// slow row that was switched off on 2026-10-10; `sql_query` without the
    /// prompt is a row equipped for a job nothing told it about; and the
    /// vault tools have to survive, because the graph gives slugs and only
    /// the notes say what they mean.
    /// v100: lawrence is told that a finished plan ends on a summary, on a
    /// fresh database too -- the row comes from v75, so the UPDATE matches.
    #[tokio::test]
    async fn lawrence_reports_and_stops_when_the_plan_is_done() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        let db = Database::init(path.to_str().unwrap()).await.unwrap();

        let agent = db
            .get_agent_by_name("lawrence")
            .await
            .unwrap()
            .expect("lawrence is created by a migration");
        assert!(
            agent.prompt.contains("WHEN THE WHOLE OBJECTIVE IS REACHED"),
            "{}",
            agent.prompt
        );
        assert_eq!(agent.completion_rule, CompletionRule::MustPlanOrAsk);
    }

    #[tokio::test]
    async fn bibliothecaire_reads_the_graph_as_a_database() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        let db = Database::init(path.to_str().unwrap()).await.unwrap();

        let agent = db
            .get_agent_by_name("bibliothecaire")
            .await
            .unwrap()
            .expect("bibliothecaire is created by a migration");

        assert!(agent.enabled, "bibliothecaire must be on");
        for tool in [
            AgentTool::SqlQuery,
            AgentTool::Question,
            AgentTool::VaultSearch,
            AgentTool::VaultRead,
        ] {
            assert!(
                agent.tools.contains(&tool),
                "{tool:?} missing from {:?}",
                agent.tools
            );
        }

        // The method has to start at the connection list, like analyste's:
        // a query written from a remembered column name fails on a rename and
        // the call is spent learning nothing.
        assert!(
            agent.prompt.contains("action=connections"),
            "{}",
            agent.prompt
        );
        // And the prompt must keep the two sources apart. A slug is not an
        // answer: the row proves a link exists, never that the note is right.
        assert!(agent.prompt.contains("vault_read"), "{}", agent.prompt);
        assert!(
            agent.summary.contains("rhizome"),
            "the roster picks an agent off its summary: {}",
            agent.summary
        );
    }

    /// v97 turns analyste into the data analyst, and turns it on.
    ///
    /// Three things that must all be true together, because any one of them
    /// alone is a worse state than the disabled row it replaces: a row
    /// equipped for SQL but instructed about moulinette reports would answer
    /// plausibly about files it never opened (that was v94's doing); an
    /// enabled row without `question` is the only one on the roster that
    /// cannot ask, so it guesses which table was meant; and a rewritten row
    /// still disabled refuses every mention.
    #[tokio::test]
    async fn analyste_is_the_data_analyst_and_it_is_enabled() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        let db = Database::init(path.to_str().unwrap()).await.unwrap();

        let agent = db
            .get_agent_by_name("analyste")
            .await
            .unwrap()
            .expect("analyste is created by a migration");

        assert!(agent.enabled, "analyste must be on");
        for tool in [
            AgentTool::SqlQuery,
            AgentTool::Question,
            AgentTool::WriteFile,
        ] {
            assert!(
                agent.tools.contains(&tool),
                "{tool:?} missing from {:?}",
                agent.tools
            );
        }

        // The prompt has to name the tool and the method, or the row is
        // equipped for a job nothing told it about.
        assert!(agent.prompt.contains("sql_query"), "{}", agent.prompt);
        assert!(
            agent.prompt.contains("action=connections"),
            "the method must start at the connection list: {}",
            agent.prompt
        );
        // And it must NOT still describe the job it cannot do: no git, no
        // shell, so nothing can bring `analysis/` into its container.
        assert!(
            !agent.prompt.contains("moulinette"),
            "the old job is still in the prompt: {}",
            agent.prompt
        );
        // Read-only is the server's guarantee; the prompt saying so is what
        // stops the model hunting for a phrasing that writes.
        assert!(
            agent.prompt.contains("read-only transaction"),
            "{}",
            agent.prompt
        );
        assert!(
            agent.summary.to_lowercase().contains("sql"),
            "the gate selects on the summary: {}",
            agent.summary
        );
    }

    /// v94 hands out `logs`, `sql_query` and `alexd_api`.
    ///
    /// Read through `list_agents` rather than with `sqlite3`, for the reason
    /// the test above exists: a migration can write a string no query ever
    /// turns into anything. Here the risk is sharper than a missing column --
    /// `AgentTool::parse_list` DROPS a name it does not recognise and only
    /// warns, so one typo in the migration's tool string is a capability
    /// silently not granted, with the row still looking updated.
    ///
    /// `python` is the standing example: the enum serialises as `python`
    /// through serde's snake_case but `as_str` is `python3`, so a
    /// comma-separated column copied out of `alex status` loses that tool
    /// without a word. Every name added in v94 is identical under both.
    #[tokio::test]
    async fn the_measured_tools_reach_the_agents_they_were_added_for() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        let db = Database::init(path.to_str().unwrap()).await.unwrap();

        let agents = db.list_agents().await.unwrap();
        let tools_of = |name: &str| {
            agents
                .iter()
                .find(|a| a.name == name)
                .unwrap_or_else(|| panic!("{name} is created by a migration"))
                .tools
                .clone()
        };

        assert!(
            tools_of("controleur").contains(&AgentTool::Logs),
            "controleur must be able to read a journal: {:?}",
            tools_of("controleur")
        );
        assert!(
            tools_of("analyste").contains(&AgentTool::SqlQuery),
            "analyste must be able to query: {:?}",
            tools_of("analyste")
        );
        // `write_file` with it, because a result set belongs in a file under
        // /scratch rather than in a reply -- and a file is what a check proves.
        assert!(
            tools_of("analyste").contains(&AgentTool::WriteFile),
            "analyste must be able to write its report: {:?}",
            tools_of("analyste")
        );
        assert!(
            tools_of("veilleur").contains(&AgentTool::AlexdApi),
            "veilleur must be able to see Alex: {:?}",
            tools_of("veilleur")
        );

        // None of the three gets a shell out of this: these tools are
        // daemon-side, and granting one must not quietly start costing a
        // container for an agent that had none.
        assert!(
            !tools_of("veilleur")
                .iter()
                .any(|t| matches!(t, AgentTool::RunCommand)),
            "veilleur must not gain a shell: {:?}",
            tools_of("veilleur")
        );
    }
}

impl Database {
    pub async fn list_agents(&self) -> Result<Vec<Agent>> {
        debug!("db: list_agents");
        let rows = sqlx::query_as::<_, Agent>(
            "SELECT id, name, enabled, prompt, summary, model, power_mode, tools, completion_rule, created_at FROM agents ORDER BY id",
        )
        .fetch_all(&self.pool)
        .await?;

        Ok(rows)
    }

    pub async fn get_agent(&self, id: i64) -> Result<Option<Agent>> {
        debug!(id, "db: get_agent");
        let agent = sqlx::query_as::<_, Agent>(
            "SELECT id, name, enabled, prompt, summary, model, power_mode, tools, completion_rule, created_at FROM agents WHERE id = ?1",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;

        Ok(agent)
    }

    pub async fn get_agent_by_name(&self, name: &str) -> Result<Option<Agent>> {
        debug!(name, "db: get_agent_by_name");
        let agent = sqlx::query_as::<_, Agent>(
            "SELECT id, name, enabled, prompt, summary, model, power_mode, tools, completion_rule, created_at FROM agents WHERE LOWER(name) = LOWER(?1)"
        )
        .bind(name)
        .fetch_optional(&self.pool)
        .await?;

        Ok(agent)
    }

    /// Create an agent. What it *can do* is its tool set; where its work runs
    /// is the conversation's container; which provider it uses is read off its
    /// model name.
    pub async fn create_agent(
        &self,
        name: &str,
        enabled: bool,
        prompt: &str,
        model: &[String],
        summary: &str,
        tools: &[AgentTool],
    ) -> Result<Agent> {
        debug!(name, "db: create_agent");
        // Same read-after-write race as create_conversation: return the row
        // from the INSERT rather than selecting it back on another pool
        // connection. Far lower traffic here, but identical failure.
        sqlx::query_as::<_, Agent>(
            "INSERT INTO agents (name, enabled, prompt, model, summary, tools) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
             RETURNING id, name, enabled, prompt, summary, model, power_mode, tools, completion_rule, created_at",
        )
        .bind(name)
        .bind(enabled)
        .bind(prompt)
        .bind(model.join(","))
        .bind(summary)
        .bind(AgentTool::join(tools))
        .fetch_one(&self.pool)
        .await
    }

    /// Partial update. A field left absent is untouched — patching one field
    /// must not wipe the other, which the previous unconditional `SET model`
    /// would have done as soon as a second field existed.
    pub async fn update_agent(&self, id: i64, patch: AgentUpdate<'_>) -> Result<Agent> {
        let AgentUpdate {
            enabled,
            model,
            power_mode,
            prompt,
            tools,
            summary,
        } = patch;
        debug!(id, "db: update_agent");
        // Every field is now a plain "absent means untouched". `tools` used to
        // need a `"-"` sentinel to clear back to NULL, because NULL meant the
        // full coding set; with the list always explicit, an empty list is
        // simply an empty list and needs no sentinel to express.
        let model_value = model.map(|m| m.join(","));
        let tools_value = tools.as_deref().map(AgentTool::join);
        let enabled_value = enabled.map(|v| if v { 1_i64 } else { 0_i64 });
        sqlx::query(
            "UPDATE agents
             SET enabled = COALESCE(?2, enabled),
                 model = COALESCE(?3, model),
                 power_mode = COALESCE(?4, power_mode),
                 prompt = COALESCE(?5, prompt),
                 tools = COALESCE(?6, tools),
                 summary = COALESCE(?7, summary)
             WHERE id = ?1",
        )
        .bind(id)
        .bind(enabled_value)
        .bind(model_value)
        .bind(power_mode)
        .bind(prompt)
        .bind(tools_value)
        .bind(summary)
        .execute(&self.pool)
        .await?;
        self.get_agent(id)
            .await?
            .ok_or_else(|| sqlx::Error::RowNotFound)
    }
}
