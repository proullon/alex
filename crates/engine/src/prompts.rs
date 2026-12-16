//! The system prompts, the roster and the capability lines an agent is shown.

use crate::*;

/// A recovery classifier must not undo an explicit routing decision. Direct
/// file tasks and `do:` tasks already chose the coding agent; asking a second
/// model after the work landed was how a one-file edit entered the planner.
/// Test hook for the prompt composition: which identity an agent gets, and
/// where a conversation's own prompt lands.
pub fn compose_system_prompt_for_test(
    persona: Option<&str>,
    conversation_prompt: Option<&str>,
) -> String {
    let base = persona
        .filter(|p| !p.trim().is_empty())
        .unwrap_or(SYSTEM_PROMPT);
    match conversation_prompt.map(str::trim).filter(|p| !p.is_empty()) {
        Some(shared) => format!("{base}\n\nConversation context:\n{shared}"),
        None => base.to_string(),
    }
}

/// The prompt of an agent with none of its own. It describes this deployment's
/// user, so the public tree carries `system_prompt.example.txt` under this name
/// instead (`scripts/export-public`).
pub const SYSTEM_PROMPT: &str = include_str!("system_prompt.txt");

pub(crate) const RESUMER_PROMPT: &str = r#"You are a conversation summarizer. Given a sequence of messages from a conversation, produce a concise summary that preserves:
- Key facts, decisions, and conclusions
- Technical details (code, commands, errors) that were discussed
- The user's current intent and any pending questions

Output ONLY the summary, no preamble. Write in the same language as the conversation."#;

/// The system prompt the coding loop runs with: the agent's own.
///
/// It used to be a constant in the binary, unconditionally, and `agents.prompt` was
/// dead for any agent with a container — so the one field that says how an
/// agent should behave did nothing for the only kind of agent that does work.
/// Several specialised technical agents are coming, and they cannot differ if
/// their instructions live in a constant.
///
/// The constant is gone as of 2026-10-11: it was never in the deployed
/// `command` row, and it still told agents to call `declare_task`.
pub(crate) fn coding_prompt_for(agent: &store::Agent) -> &str {
    match agent.prompt.trim() {
        // An empty prompt is a broken row, not a case to paper over. It used to
        // fall back to `CODING_AGENT_PROMPT`, fifty lines of instructions in
        // the binary -- which is exactly how the row and the constant drifted
        // apart unnoticed for twelve migrations. The per-name seed is the same
        // text a fresh database would have written, so there is one source.
        "" => store::english_persona_for_agent(&agent.name).unwrap_or_default(),
        _ => agent.prompt.as_str(),
    }
}

/// Whether an agent can produce a file: it holds `write_file` or `edit_file`.
pub(crate) fn can_write_files(agent: &store::Agent) -> bool {
    agent
        .tools
        .iter()
        .any(|t| matches!(t, store::AgentTool::WriteFile | store::AgentTool::EditFile))
}

/// Whether an agent can execute anything: a shell, or a program of its own.
pub(crate) fn can_run_code(agent: &store::Agent) -> bool {
    agent
        .tools
        .iter()
        .any(|t| matches!(t, store::AgentTool::RunCommand) || t.binary().is_some())
}

/// What an agent can do, said the way a planner chooses by.
pub(crate) fn capabilities(agent: &store::Agent) -> &'static str {
    let reads = agent.tools.iter().any(|t| {
        matches!(
            t.as_str(),
            "read_file" | "find_block" | "ls" | "vault_read" | "vault_search" | "web_fetch"
        )
    });
    match (can_write_files(agent), can_run_code(agent), reads) {
        (true, true, _) => "writes files and runs code",
        (true, false, _) => "writes files, runs nothing",
        (false, true, _) => "runs code, writes no files",
        (false, false, true) => "reads only, writes and runs nothing",
        (false, false, false) => "only talks: cannot write, run or read files",
    }
}

/// Who else can be addressed, for an agent whose job is to address somebody.
///
/// The `alex` persona says "inspect the participants and their capabilities,
/// choose the single best agent" — and nothing put a roster in its context, nor
/// gave it a tool to ask for one. On 2026-10-06 it duly invented `python_agent`
/// and `code_analyst`, names built by analogy with a list it had never seen,
/// and handed a task to `moulinette` because that word was in the request.
///
/// Only for an agent that cannot act. An agent holding `write_file` has work to
/// do and does not need 442 tokens of roster in every prompt; an agent holding
/// nothing that changes anything can only name somebody, and naming is exactly
/// what it cannot do blind. That is the same predicate the narration guard
/// reads, which is right: "cannot act" and "must delegate" are one condition.
///
/// Summaries, not personas. The field exists for this — `reject_persona_summary`
/// refuses a summary written in the second person precisely because it lands in
/// other agents' prompts, where "tu es l'archiviste" reads as an instruction to
/// become one.
///
/// **With what each agent can actually do.** A summary says what an agent is
/// for, not what it holds, and the planner was choosing on summaries alone: on
/// 2026-10-16 lawrence assigned "write a technical specification at
/// /workspace/spec.md" to literary, whose summary reads like a writer and whose
/// only tool is `question`. literary refused, continuity -- asked only whether
/// the file existed -- wrote it instead, and six questions followed until the
/// exercise timed out. The capability is derived from the tool set, the same
/// way [`can_write_files`] derives it for the refusal at assignment, so the
/// roster and the refusal cannot disagree.
pub(crate) fn roster_prompt(agents: &[store::Agent], self_name: &str) -> String {
    let lines: Vec<String> = agents
        .iter()
        .filter(|a| a.enabled && !a.name.eq_ignore_ascii_case(self_name))
        .map(|a| {
            let summary = a.summary.trim();
            let can = capabilities(a);
            if summary.is_empty() {
                format!("- @{} ({can})", a.name)
            } else {
                format!("- @{} ({can}): {summary}", a.name)
            }
        })
        .collect();
    if lines.is_empty() {
        return String::new();
    }
    format!(
        "\n\n## Agents you can address\nThese are the only names that reach somebody. \
         Mentioning anything else reaches nobody and wastes the turn.\n{}",
        lines.join("\n")
    )
}

/// Tell the model which capabilities are actually available in this loop.
///
/// Tool schemas are sent separately, but a short explicit inventory prevents a
/// generic coding prompt or a model prior from making an unavailable tool look
/// like an option. This is especially important for read-only and daemon-only
/// agents, which deliberately have no shell.
pub(crate) fn available_tools_prompt(tools: &[Tool]) -> String {
    let names = tools
        .iter()
        .map(|tool| tool.function.name.as_str())
        .collect::<Vec<_>>();
    if names.is_empty() {
        "\n\n## Available tools\nNo tools are available in this turn. Do not emit tool calls; answer from the provided context only.".to_string()
    } else {
        let mut prompt = format!(
            "\n\n## Available tools\nUse only these tools: {}. If a capability is not listed, you do not have it in this turn.",
            names.join(", ")
        );
        // Said once for the whole tool set rather than inside each binary
        // tool's description. Seven binary tools used to carry seven copies.
        if tools.iter().any(is_binary_tool) {
            prompt.push_str(
                "\nTools that take `args` run a program directly, with no shell: no pipes, \
                 no redirection, no `&&`, no globbing, no variable expansion. Pass one list \
                 element per argument, never a single string with spaces. `cwd` is an absolute \
                 directory, default /workspace.",
            );
        }
        prompt
    }
}

/// Where the forge is, appended for any agent that can run `git`.
///
/// Nothing told the agents the remote, so they guessed it, and the guesses are
/// all wrong in the same way. The 2026-10-10 `clear-task` turn spent its whole
/// budget on six clones -- `https://gitea.example.org`, `https://git.example.org`,
/// `http://git:3022`, `http://example.org`, `ssh://git@example.org`, then a
/// `file://` path -- every one `Could not resolve host`, and finished having
/// written nothing. The container could have cloned on the first try: its
/// resolver is the LAN one (`192.0.2.10 server.lan`, verified from inside)
/// and `docker cp` puts a key in `/home/agent/.ssh` that the forge accepts.
/// What was missing was one line of fact.
///
/// Derived from the tool set like `output_redirect_prompt`, so an agent that
/// gains `git` is taught without a migration and one that cannot run it is not
/// charged for the tokens.
///
/// The forge is `ALEX_FORGE_SSH`, and a deployment that does not set it gets
/// no paragraph: a host this code guessed would be the seventh wrong URL. The
/// example clone is owned by the human's own account, the one their
/// repositories are most likely under.
pub(crate) fn forge_prompt(tools: &[Tool]) -> String {
    match std::env::var("ALEX_FORGE_SSH") {
        Ok(forge) if !forge.trim().is_empty() => {
            forge_paragraph(tools, forge.trim(), &store::human_handle())
        }
        _ => String::new(),
    }
}

pub(crate) fn forge_paragraph(tools: &[Tool], forge: &str, owner: &str) -> String {
    let can_clone = tools
        .iter()
        .any(|tool| matches!(tool.function.name.as_str(), "git" | "run_command"));
    if !can_clone {
        return String::new();
    }
    format!(
        "\n\n## The forge\nRepositories live on one Gitea, reached over SSH as \
         `{forge}:<owner>/<repo>.git` -- for example \
         `git clone {forge}:{owner}/alex.git /workspace/alex`. The key is already \
         installed and the name already resolves, so that URL works as written. There is \
         no HTTPS endpoint and no other host: if a clone fails, fix the owner or the repo \
         name, and do not try a different URL."
    )
}

pub(crate) fn skill_aware_system_prompt(
    base: &str,
    tools: &[Tool],
    session: &skills::Session,
) -> String {
    let mut prompt = format!("{base}{}", available_tools_prompt(tools));
    if tools.iter().any(|tool| tool.function.name == "skill_load") {
        prompt.push_str(skills::PROMPT);
    }
    prompt.push_str(&output_redirect_prompt(tools));
    prompt.push_str(&forge_prompt(tools));
    session.prompt(&prompt)
}

/// What `output` is for, appended for any agent that holds a tool taking it.
///
/// Derived from the agent's own tool set rather than written into thirty
/// personas. Every agent carries its prompt in its row, so there is no
/// constant left to edit that would reach them — and a capability no prompt
/// mentions is one the model will not try. Deriving it
/// also means a tool added to `REDIRECTABLE_TOOLS` is taught without a
/// migration, and an agent that holds no such tool is not charged for it.
///
/// It lives here rather than in the tool schema because the schema is the floor
/// no compaction can touch, and this is three lines of strategy, not a
/// parameter description.
///
/// Second person and a `##` heading, like `available_tools_prompt` and
/// `skills::PROMPT` it is appended beside. A persona may be written in either
/// person, and a paragraph cannot match both -- matching its immediate
/// neighbours is the choice that holds whatever base it lands on.
/// Whether this tool set can read a file back out of `/scratch`.
///
/// Redirecting a result to a file is only useful to an agent that can then
/// open it. Offering `output` to one that cannot is a dead end that *looks*
/// like progress: the write succeeds, the receipt says to continue with
/// `find_block` and `read_file`, and the agent calls tools it does not have.
///
/// Measured on conversation 15630, 2026-10-10. `veilleur` was asked for the
/// daemon's version and five journal lines. It redirected both results, then
/// spent iterations 2 and 3 calling `read_file` and `find_block` on the two
/// files -- four calls, all exit -1, because its tool set is `alexd_api, logs,
/// infra_report, service_status, quote` and holds neither.
///
/// `run_command` counts: an agent with a shell can `cat` the file, which is
/// why `gardien` and `intendant` were never caught by this despite holding
/// redirectable tools. The ones that were: `conseiller` and `bibliothecaire`
/// (via `vault_search`), `ordonnanceur` and `eclaireur` (via `quote`) -- all
/// of them before this change existed. Adding `logs` and `alexd_api` to
/// `veilleur` only widened a hole that was already open.
pub(crate) fn has_scratch_reader(tools: &[Tool]) -> bool {
    tools.iter().any(|tool| {
        matches!(
            tool.function.name.as_str(),
            "read_file" | "find_block" | "run_command"
        )
    })
}

pub(crate) fn output_redirect_prompt(tools: &[Tool]) -> String {
    let redirectable: Vec<&str> = tools
        .iter()
        .map(|tool| tool.function.name.as_str())
        .filter(|name| REDIRECTABLE_TOOLS.contains(name))
        .collect();
    // Both halves, because the sentence ends on "find_block and read_file":
    // an agent without them must not be told to redirect at all.
    if redirectable.is_empty() || !has_scratch_reader(tools) {
        return String::new();
    }
    format!(
        "\n\n## Long results\nThese tools take an optional `output` path under \
         {SCRATCH_ROOT}: {}. The result is written there and only a receipt comes back, so \
         it never enters this conversation. Use it when a result would be long, then work \
         through the file in pieces with find_block and read_file. Work too big to hold in \
         one window gets done this way: split it into files, handle each, combine.\n\nIt is \
         also how a result gets quoted later. `quote` with no argument can only capture the \
         call that came just before it, so a result you will want to cite after doing \
         something else has to be on disk first: pass `output` when you run it, then \
         `quote` with `path` set to that file. Without the file the result is gone and \
         retyping it from memory is not evidence.",
        redirectable.join(", ")
    )
}

pub(crate) fn append_working_dir_context(messages: &mut Vec<llm::ChatMessage>, working_dir: &str) {
    let line = format!("pwd: {working_dir}");
    if let Some(last) = messages.last_mut()
        && last.role == "user"
    {
        if !last.content.ends_with(&line) {
            last.content.push('\n');
            last.content.push_str(&line);
        }
        return;
    }
    messages.push(llm::ChatMessage::new("user", &line));
}

/// Reject a summary written as a persona.
///
/// A summary is injected into *other* agents' system prompts. Written in the
/// second person -- "Tu es l'archiviste des notes de l'utilisateur" -- it stops being
/// a description and becomes an instruction to be that agent, and a roster of
/// four such lines tells a small model it is four different things. The whole
/// field exists because personas are the wrong thing to hand round; accepting
/// one here would give the field away.
pub fn reject_persona_summary(summary: &str) -> Option<String> {
    const OPENERS: [&str; 6] = [
        "tu es",
        "t'es ",
        "vous êtes",
        "you are",
        "you're",
        "tu réponds",
    ];
    let lowered = summary.trim().to_lowercase();
    OPENERS
        .iter()
        .find(|opener| lowered.starts_with(*opener))
        .map(|opener| {
            format!(
                "summary must describe the agent in the third person, not address it: \
                 it is injected into the other participants' prompts, where {opener:?} reads \
                 as an instruction to be this agent. Write e.g. \
                 \"agent de RAG sur le vault Obsidian\"."
            )
        })
}

/// Reject a persona that reads as a summary.
///
/// The mirror of [`reject_persona_summary`], and the two together are what keep
/// the fields distinguishable: summaries are injected into the *other* agents'
/// prompts, so the two land in each other's context and a field filed in the
/// wrong column is read as the other one.
///
/// What makes them confusable is the **third** person. "agent de RAG sur le
/// vault" stored as a prompt is a summary in the wrong column, and the agent
/// reading it is handed a description of someone instead of a situation to be
/// in.
///
/// Second person is not the problem, and this guard used to refuse it. That was
/// the wrong cut twice over: it is how every system prompt in the field is
/// written, so it fights the alignment these models were trained under, and it
/// is not what makes the two fields collide. The measurement is exercise 55,
/// which failed identically under a first-person French persona (2026-09-20 to
/// 09-27) and a second-person English one (09-28 to 09-29) -- twenty-nine runs,
/// not one stable pass, and never for a reason the grammatical person explains.
///
/// Narrow on purpose: the marker is looked for at the head of the first
/// sentence only. A persona opens by situating whoever reads it; a summary
/// opens on a noun phrase. Anything after that first sentence is prose, and
/// prose mentioning "il" is not a summary.
/// Whether a prompt opens by situating whoever reads it, in either person.
///
/// The marker is looked for at the head of the first sentence only. A persona
/// opens on a person; a summary opens on a noun phrase. What follows is prose,
/// and prose mentioning "il" is not a summary.
pub fn prompt_situates_its_reader(prompt: &str) -> bool {
    const MARKERS: [&str; 14] = [
        "i am", "i'm", "i ", "je suis", "je ", "j'", "my ", "mon ", "you are", "you're", "you ",
        "tu es", "tu ", "vous ",
    ];
    let lowered = prompt.trim().to_lowercase();
    let head = lowered.split(['.', '\n']).next().unwrap_or_default().trim();
    head.is_empty() || MARKERS.iter().any(|marker| head.starts_with(marker))
}

pub fn reject_summary_as_prompt(prompt: &str) -> Option<String> {
    if prompt_situates_its_reader(prompt) {
        return None;
    }
    Some(
        "prompt must situate the agent, not describe it: a persona opens in the first or \
         second person (\"Je suis l'archiviste\", \"You are the archivist\"), while a \
         third-person opening is a summary, and summaries are injected into the other \
         agents' prompts. Write e.g. \"You are the archivist for the user's notes\"."
            .to_string(),
    )
}

/// Test hook for [`roster_for_prompt`], which is private and worth asserting on
/// directly: it decides what one agent is told about the others.
pub async fn roster_for_prompt_for_test(
    state: &Engine,
    conversation_id: i64,
    speaking_agent_id: Option<i64>,
) -> Option<String> {
    roster_for_prompt(state, conversation_id, speaking_agent_id).await
}

/// Who the speaker can address, for its system prompt.
///
/// **Two lists, and the second one is the point.** It used to name only the
/// agents already in the conversation, which made the invitation machinery
/// unreachable: naming an absent agent is what seats it, but nothing ever told
/// a speaker that the absent agent existed. Alone in a conversation, a speaker
/// got no roster at all and could only answer or decline.
///
/// That is how the exercise about `alex` dispatching failed. Asked for
/// something only the archivist could find, `alex` answered "je ne connais pas
/// cette adresse IP" without naming anyone -- correct behaviour for an agent
/// that had never been told an archivist exists, and nothing to do with its
/// prompt.
///
/// The speaker is excluded from both lists: an agent does not need to be told
/// what it is for. `None` only when there is genuinely nobody else.
pub(crate) async fn roster_for_prompt(
    state: &Engine,
    conversation_id: i64,
    speaking_agent_id: Option<i64>,
) -> Option<String> {
    let participants = state.db.conversation_agents(conversation_id).await.ok()?;
    let all = state.db.list_agents().await.ok()?;

    let describe = |agent: &store::Agent| {
        let summary = match agent.summary.trim() {
            "" => String::new(),
            summary => format!(": {summary}"),
        };
        let tools = if agent.tools.is_empty() {
            "no tools".to_string()
        } else {
            agent
                .tools
                .iter()
                .map(|tool| tool.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!("- {}{summary} (outils: {tools})", agent.name)
    };

    let mut here = Vec::new();
    let mut elsewhere = Vec::new();
    for agent in &all {
        if !agent.enabled {
            continue;
        }
        if Some(agent.id) == speaking_agent_id {
            continue;
        }
        if participants.contains(&agent.id) {
            here.push(describe(agent));
        } else {
            elsewhere.push(describe(agent));
        }
    }
    if here.is_empty() && elsewhere.is_empty() {
        return None;
    }

    let mut out = String::new();
    if !here.is_empty() {
        out.push_str(&format!(
            "Other participants in this conversation:\n{}\n\n",
            here.join("\n")
        ));
    }
    if !elsewhere.is_empty() {
        out.push_str(&format!(
            "Agents not in this conversation that you can call:\n{}\n\n",
            elsewhere.join("\n")
        ));
    }
    out.push_str(
        "Choose an agent by its available tools, not only by name or summary: an agent \
         without git/run_command cannot perform Git work, and one without vault_read \
         cannot read notes. To address one, write exactly @agent_name in your reply: \
         only that agent will read it and the others will skip the turn. Mentioning an \
         absent agent adds it to the conversation and it will answer in the current turn. \
         If another agent clearly owns the question, call it instead of answering for it \
         or saying that you do not know.",
    );
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    /// The model has to be told there is no shell, because one that believes
    /// otherwise writes `"test -p alexd"` as a single string and gets a
    /// program name with spaces in it.
    ///
    /// Said once in the tool inventory rather than in every binary tool's
    /// description: `rustacean` carries seven of them and used to pay for
    /// seven copies of the same paragraph on every inference. What the model
    /// reads is the concatenation, so that is what this checks.
    #[test]
    fn the_model_is_told_there_is_no_shell() {
        let prompt = available_tools_prompt(&[tool_by_name("cargo").unwrap()]);
        assert!(prompt.contains("no shell"), "{prompt}");
        for rule in ["pipes", "redirection", "one list element per argument"] {
            assert!(prompt.contains(rule), "{prompt}");
        }
    }

    /// And a tool set with no program to run must not carry the rule about
    /// running programs.
    #[test]
    fn a_tool_set_without_binaries_omits_the_shell_rule() {
        let prompt = available_tools_prompt(&[quote_tool()]);
        assert!(!prompt.contains("no shell"), "{prompt}");
    }

    #[test]
    fn the_roster_names_everyone_the_agent_could_reach() {
        let agents = vec![
            agent_named("alex", "orchestrateur", true),
            agent_named("rustacean", "agent Rust sans shell", true),
            agent_named("retired", "ancien agent", false),
        ];
        let block = roster_prompt(&agents, "alex");

        // Written as `@name`, the form a mention takes: the list and the act
        // of addressing have to look like the same thing.
        // With its capability between the name and the summary, since
        // 0.35.37: `- @rustacean (...): agent Rust sans shell`.
        assert!(block.contains("- @rustacean ("), "{block}");
        assert!(block.contains("): agent Rust sans shell"), "{block}");
        // Itself left out — addressing oneself reaches the one reader that
        // never reads.
        assert!(!block.contains("@alex"), "{block}");
        // A disabled agent can never be seated, so naming it is naming nobody.
        assert!(!block.contains("retired"), "{block}");
    }

    #[test]
    fn an_agent_with_no_peers_gets_no_roster_section() {
        // Nothing rather than an empty heading: a section that lists nobody
        // still costs tokens and still invites a mention.
        let alone = vec![agent_named("alex", "orchestrateur", true)];
        assert!(roster_prompt(&alone, "alex").is_empty());
        assert!(roster_prompt(&[], "alex").is_empty());
    }
}
