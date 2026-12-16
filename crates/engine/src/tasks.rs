//! Conversation tasks and questions: adding, assigning, proving and waking whoever is next.

use crate::*;

/// Re-run every declared check and store what it said.
///
/// Deliberately not `execute_artifact_check_expecting`: that one records into
/// `AttemptEvidence` and emits an `ArtifactCheck` event, both of which exist to
/// mark the moments the agent asked for a verdict. Replaying checks every turn
/// through it would bury those moments under dozens of copies.
/// Close every conversation task whose check now passes.
///
/// The agents that do the work do not hold `conversation_task`: it is granted
/// to alex and lawrence so the list stays a list of intentions rather than a
/// transcript. That left nobody able to close a task — `pythoner` did the work
/// asked of it, called `finish_task`, and the row stayed open for ever.
///
/// Observed rather than asked. The check is already the definition of done, so
/// running it is a better answer than teaching fifteen personas to report. Same
/// principle as the declared-task verdicts beside it: measure the outcome, do
/// not ask the model to describe it.
///
/// Only open tasks that carry a check — and since 0.35.30 that is the only way
/// a task closes at all. `done` was how an agent declared one proven without
/// running anything, which is the one thing a check exists to prevent being
/// taken on trust; it is off the schema and refused for anyone but the person.
/// So a task with no check now stays open for ever, and that is the pressure:
/// a step worth putting on the list is a step somebody can prove.
pub(crate) async fn close_proven_conversation_tasks(
    agent_manager: &AgentManager,
    db: &store::Database,
    conversation_id: i64,
    tasks: &[store::ConversationTask],
    working_dir: &str,
) {
    for task in tasks {
        if task.status != store::TASK_STATUS_OPEN {
            continue;
        }
        // A tool check first: it is the form that works for an agent with no
        // container, which is the whole reason it exists.
        if let Some(tool) = task.check_tool.as_deref().filter(|t| !t.trim().is_empty()) {
            let args = task
                .check_args
                .as_deref()
                .and_then(|raw| serde_json::from_str(raw).ok())
                .unwrap_or_else(|| serde_json::json!({}));
            let (ok, output) =
                run_check_tool(agent_manager, conversation_id, tool, &args, working_dir).await;
            let passed =
                ok && output_matches(&output, task.expected_output.as_deref()).unwrap_or(true);
            if passed {
                close_and_advance(db, conversation_id, task, tool).await;
            }
            continue;
        }
        if task.check_command.trim().is_empty() {
            continue;
        }
        let Ok(result) = agent_manager
            .exec(
                conversation_id,
                &task.check_command,
                Some(working_dir),
                Some(DECLARED_CHECK_REFRESH_SECS),
            )
            .await
        else {
            continue;
        };
        if result.timed_out {
            continue;
        }
        let output = format!("{}{}", result.stdout, result.stderr);
        let passed = output_matches(&output, task.expected_output.as_deref())
            .unwrap_or(result.exit_code == 0);
        if !passed {
            continue;
        }
        close_and_advance(db, conversation_id, task, &task.check_command).await;
    }
}

/// Mark a task proven, record who proved it, and start whatever was waiting.
pub(crate) async fn close_and_advance(
    db: &store::Database,
    conversation_id: i64,
    task: &store::ConversationTask,
    by: &str,
) {
    {
        match db
            .set_conversation_task_status(task.id, store::TASK_STATUS_PROVEN)
            .await
        {
            Ok(()) => {
                // `check` as the actor, not an agent: nobody asked, the
                // command answered. Telling the two apart is most of what
                // this record is for.
                db.record_task_event(task.id, conversation_id, "proven", "check", Some(by))
                    .await;
                info!(
                    conversation_id,
                    task = task.id,
                    title = %task.title,
                    "conversation task closed by its own check"
                );
                wake_next_in_chain(db, conversation_id, task.id).await;
            }
            Err(error) => warn!(
                conversation_id,
                task = task.id,
                %error,
                "could not close a proven conversation task"
            ),
        }
    }
}

/// Header of the conversation's own task list, used to replace it in place.
/// Opening of the conversation-task block, used to replace it in place.
///
/// Matches whichever half comes first: an agent with something to do gets the
/// instruction, one with nothing gets the list. Both have to be recognised or
/// the old copy would survive beside the new one.
pub(crate) const CONVERSATION_TASKS_HEADER: &str = "You are being asked to do this";
pub(crate) const CONVERSATION_TASKS_HEADER_IDLE: &str = "The conversation is also carrying these";

/// What the conversation owes, shown to every agent that starts.
///
/// Separate from the declared-task block on purpose. That one is what *this*
/// agent promised to prove in this loop; this one is what the conversation
/// asked for, possibly of somebody else, possibly before this agent existed.
/// Merging them would make an agent read another's assignment as its own
/// commitment, which is what `scope` exists to prevent.
///
/// Proven and abandoned tasks are kept rather than filtered: an agent that
/// cannot see what is already done will do it again.
pub(crate) fn render_conversation_tasks(
    tasks: &[store::ConversationTask],
    ready: &[i64],
    agent: &str,
    can_update: bool,
) -> String {
    // Only promise the tool to an agent that holds it. `pythoner` was shown a
    // task marked as its own and told `conversation_task` updates it, two lines
    // under an "Available tools" section that does not list it — so the task it
    // had just done stayed open for ever, and the prompt contradicted itself
    // about what the agent could do. 2026-10-06.
    // What this agent owes comes first, and as an instruction. The rest is
    // context.
    //
    // The block used to be one list of facts — what the conversation carries,
    // who owes what, how it will close — and workers ignored it, which is
    // exactly what a status display earns. The agent's objective arrives
    // separately, in `Current task`, so a list beside it reads as decoration.
    // A panel is for a reader who wants the state; an agent needs to be told
    // what it is being asked to do. 2026-10-07.
    //
    // Only what `ready` holds is "now". `after` used to gate the wake and
    // nothing else: on 2026-10-19 (67, conversation 16875) lawrence chained
    // raw.txt -> sorted.txt -> sum.txt, command was woken for the first, and
    // its prompt listed all three under "do this, now". It did them in one
    // turn, in list order, and the chain was a chain only by luck.
    let mut out = String::new();
    let mine: Vec<&store::ConversationTask> = tasks
        .iter()
        .filter(|t| {
            t.status == store::TASK_STATUS_OPEN
                && t.assigned_to.as_deref().is_some_and(|a| a == agent)
                && ready.contains(&t.id)
        })
        .collect();
    if !mine.is_empty() {
        out.push_str("You are being asked to do this, now:\n");
        for task in &mine {
            out.push_str(&format!("- {}\n", task.title));
            if let Some(details) = task.details.as_deref().map(str::trim)
                && !details.is_empty()
            {
                for line in details.lines() {
                    out.push_str(&format!("  {line}\n"));
                }
            }
            // The check is the definition of done, and the daemon runs it:
            // saying so is what makes "finished" observable rather than
            // claimed. A tool check counts too -- it is the form lawrence
            // writes, and until 2026-10-20 it was the one never shown.
            if let Some(check) = describe_check(task) {
                out.push_str(&format!(
                    "  Done when this passes, and the daemon runs it for you: {check}\n"
                ));
            }
        }
        out.push('\n');
    }
    out.push_str(if can_update {
        "The conversation is also carrying these; `conversation_task` reads and updates them:\n"
    } else {
        "The conversation is also carrying these, for information:\n"
    });
    for task in tasks {
        out.push_str(&render_conversation_task(task));
        // Said once, at the end of the line it is about. An agent scanning ten
        // lines for its own name should not have to compare strings.
        if task.assigned_to.as_deref() == Some(agent) && task.status == store::TASK_STATUS_OPEN {
            out.push_str(if ready.contains(&task.id) {
                "  <- yours"
            } else {
                "  <- yours, later: it waits for another task, and you will be told"
            });
        }
        out.push('\n');
    }
    out
}

pub(crate) fn append_conversation_tasks(
    messages: &mut Vec<llm::ChatMessage>,
    tasks: &[store::ConversationTask],
    ready: &[i64],
    agent: &str,
    can_update: bool,
) {
    if tasks.is_empty() {
        return;
    }
    let block = render_conversation_tasks(tasks, ready, agent, can_update);
    // One copy, always the current one — same reason as the declared block.
    place_volatile_block(
        messages,
        |m| {
            m.role == "user"
                && (m.content.starts_with(CONVERSATION_TASKS_HEADER)
                    || m.content.starts_with(CONVERSATION_TASKS_HEADER_IDLE))
        },
        Some(block),
    );
}

/// The task a conversation is for, named so a prompt can carry it.
///
/// Fails soft in every direction. No task bound, Continuity unreachable, the
/// task deleted — all of them give `None` and the turn runs without a task
/// line. A planning tool being down is not a reason to refuse to work, and a
/// prompt that says `Task <uuid>: ?` is worse than one that says nothing.
///
/// Resolved once per turn rather than per iteration: the name is a label, it
/// does not change mid-attempt, and this is an HTTP call.
pub(crate) async fn conversation_task(
    db: &Database,
    conversation_id: i64,
) -> Option<context::TaskReference> {
    let id = db.conversation_task(conversation_id).await.ok().flatten()?;
    let api_base = tools::continuity::api_base();
    let task = tools::continuity::client()
        .get(format!("{api_base}/tasks/{id}"))
        .send()
        .await
        .ok()?
        .json::<tools::continuity::Task>()
        .await
        .ok()?;
    let name = task.name?;
    if name.trim().is_empty() {
        return None;
    }
    Some(context::TaskReference { id, name })
}

/// One line per task, the shape every reader of this list gets.
///
/// The id leads because every other action takes it. `created_by` and
/// `assigned_to` are both shown: who asked and who owes are different
/// questions, and a list that answers only the second cannot be audited.
pub(crate) fn render_conversation_task(task: &store::ConversationTask) -> String {
    let mark = match task.status.as_str() {
        store::TASK_STATUS_PROVEN => "[x]",
        store::TASK_STATUS_ABANDONED => "[-]",
        _ => "[ ]",
    };
    let owner = match task.assigned_to.as_deref() {
        Some(agent) if !agent.is_empty() => format!(" -> {agent}"),
        _ => String::new(),
    };
    let check = describe_check(task)
        .map(|check| format!(" | check: {check}"))
        .unwrap_or_default();
    let mut line = format!(
        "{mark} {} {}{owner} (asked by {}){check}",
        task.id, task.title, task.created_by
    );
    // Indented under its title rather than appended: a planner step's context
    // runs to several lines, and a list where one entry silently spans four
    // rows cannot be scanned.
    if let Some(details) = task.details.as_deref().map(str::trim)
        && !details.is_empty()
    {
        for detail in details.lines() {
            line.push_str("\n    ");
            line.push_str(detail);
        }
    }
    line
}

/// Execute a `conversation_task` call against this conversation's task list.
///
/// `agent` is the caller's name, recorded as `created_by`: the list has to say
/// who put each task there, and the tool call itself is the only place that is
/// known.
/// The refusal for an `assign_to` that names nobody, or `None` when it is fine.
///
/// Same rule as a mention: an agent that does not exist, or is disabled, can
/// never pick the task up, so the row would sit open for ever with an owner
/// nobody can reach. Checked rather than trusted because the caller is a model
/// writing a name from memory.
/// The agent name in an `assign_to`, however the model wrote it.
///
/// `@alex` is not an invented name, it is the mention syntax in a field that
/// wants a bare one — and every other instruction this agent has teaches that
/// addressing somebody is written `@name`. Refusing it would punish the model
/// for being consistent. Seen on 2026-10-06, the first hour this check was
/// live.
pub(crate) fn agent_name_of(raw: &str) -> &str {
    let trimmed = raw.trim();
    // Exactly one, not `trim_start_matches`, which strips every leading `@` and
    // would quietly turn `@@alex` into a valid name. One `@` is the syntax; two
    // is a typo, and a typo should be refused with the roster rather than
    // silently repaired.
    trimmed.strip_prefix('@').unwrap_or(trimmed)
}

pub(crate) async fn reject_unknown_assignee(
    db: &store::Database,
    assign_to: Option<&str>,
) -> Option<String> {
    let name = agent_name_of(assign_to?);
    let roster = db.list_agents().await.unwrap_or_default();
    if roster
        .iter()
        .any(|a| a.enabled && a.name.eq_ignore_ascii_case(name))
    {
        return None;
    }
    let existing = roster
        .iter()
        .filter(|a| a.enabled)
        .map(|a| a.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "Error: no agent named '{name}', so nobody would ever pick this up. \
         The agents that exist are: {existing}. Leave `assign_to` out to put the \
         task on the conversation without an owner — a task with no owner is \
         still a task."
    ))
}

/// Refuse to hand a file to an agent that cannot write one.
///
/// A task whose check reads a file -- `read_file`, `find_block` or `ls` on an
/// absolute path -- closes when that file exists with the right content, so
/// whoever owns it has to be able to produce it. literary was given
/// /workspace/spec.md on 2026-10-16 holding nothing but `question`; the task
/// could never close by its own agent's hand, and the conversation spent its
/// remaining minutes asking around. Said at assignment, with the names that
/// would work, as [`reject_unknown_assignee`] does for a name that does not
/// exist.
pub(crate) async fn reject_incapable_assignee(
    db: &store::Database,
    assign_to: Option<&str>,
    check_tool: Option<&str>,
    check_args: Option<&str>,
) -> Option<String> {
    let name = agent_name_of(assign_to?);
    if !matches!(check_tool?, "read_file" | "find_block" | "ls") {
        return None;
    }
    let args: serde_json::Value = serde_json::from_str(check_args?).ok()?;
    let path = args.get("path")?.as_str()?.trim();
    if !path.starts_with('/') {
        return None;
    }
    let roster = db.list_agents().await.unwrap_or_default();
    let agent = roster
        .iter()
        .find(|a| a.enabled && a.name.eq_ignore_ascii_case(name))?;
    if can_write_files(agent) {
        return None;
    }
    let able = roster
        .iter()
        .filter(|a| a.enabled && can_write_files(a))
        .map(|a| a.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "Error: {name} cannot write files ({}), and this task closes when {path} \
         exists. Assign it to an agent that can: {able}.",
        capabilities(agent)
    ))
}

/// What to tell an agent it owes: the title, and the context if there is any.
pub(crate) fn task_brief(task: &store::ConversationTask) -> String {
    match task.details.as_deref().map(str::trim) {
        Some(details) if !details.is_empty() => format!("{}\n{details}", task.title),
        _ => task.title.clone(),
    }
}

/// Wake an assignee only if its task can be worked on now.
///
/// Assigning used to wake immediately, so a plan assigned in one turn woke
/// every agent in it at once and raymond would write a spec before eclaireur
/// had searched anything. A task waiting on another is a promise, not a
/// summons: it is told when its turn comes.
pub(crate) async fn wake_if_actionable(
    db: &store::Database,
    conversation_id: i64,
    from: &str,
    assign_to: &str,
    task: &store::ConversationTask,
) {
    let actionable = db
        .actionable_conversation_tasks(conversation_id)
        .await
        .map(|open| open.iter().any(|t| t.id == task.id))
        // Unreadable means unknown, and an agent woken for nothing costs a
        // turn while an agent never woken costs the chain.
        .unwrap_or(true);
    if actionable {
        wake_assignee(
            db,
            conversation_id,
            from,
            assign_to,
            &task_brief(task),
            None,
        )
        .await;
    }
}

/// Wake whoever owns the tasks that `task_id` has just unblocked.
///
/// This is what makes the list a conveyor rather than a bag: closing a step
/// starts the next, and the orchestrator does not have to sit in the
/// conversation holding the sequence in its head. The auto-close is the usual
/// trigger, so a chain can advance several links without a single inference.
pub(crate) async fn wake_next_in_chain(db: &store::Database, conversation_id: i64, task_id: i64) {
    let Ok(next) = db.tasks_unblocked_by(task_id).await else {
        return;
    };
    for task in next {
        let Some(owner) = task.assigned_to.as_deref().filter(|o| !o.is_empty()) else {
            // Nobody owes it, so nobody is woken. It shows in the list as
            // actionable and unassigned, which is the honest state.
            continue;
        };
        info!(
            conversation_id,
            task = task.id,
            owner,
            after = task_id,
            "waking the next task in the chain"
        );
        // Signed by whoever put the task there, not by alex. Hardcoding alex
        // made every chain link look like alex speaking, and three links to one
        // agent came out as one alex message carrying the same shape three
        // times — the clients group consecutive messages from one author.
        wake_assignee(
            db,
            conversation_id,
            &task.created_by,
            owner,
            &task_brief(&task),
            None,
        )
        .await;
    }
}

/// Hand the work to lawrence instead of planning it here.
///
/// The planner is a second mechanism that writes tasks, beside the agent whose
/// job that is. It has its own prompt, its own check menu — still shell — its
/// own idea of a step, and it reaches none of what `conversation_task` grew:
/// ordering, the conveyor, a check the daemon runs. Two mechanisms answering
/// one question, which this repository keeps paying for.
///
/// So a turn that needs replanning asks for it, by name, the way anything else
/// gets asked for. lawrence is seated if absent and reads the failure as its
/// objective.
pub(crate) async fn ask_lawrence_to_plan(
    db: &store::Database,
    conversation_id: i64,
    context: &str,
) -> Option<(String, i64)> {
    let roster = db.list_agents().await.ok()?;
    let lawrence = roster
        .iter()
        .find(|a| a.enabled && a.name.eq_ignore_ascii_case("lawrence"))?;
    wake_assignee(db, conversation_id, "alex", &lawrence.name, context, None).await;
    // No `@name` here. `wake_assignee` above already carries the mention in
    // metadata, and a second one in this text makes the sentence itself a
    // piece of addressed work: it became an agent's objective 24 times in one
    // run — "Current task (the objective to complete): This needs a plan…".
    // The same mistake 72df9cf fixed in the wake message, one layer up.
    // The id goes back to the caller because waking is not enough on its own:
    // this runs mid-turn, and the reply the caller is about to write becomes
    // the newest message. `is_addressed_to` reads only that one, so a wake
    // inserted first is shadowed by the sentence announcing it — lawrence was
    // seated, addressed, and then silenced by "lawrence has been asked for
    // one". The caller unions this id into the reply's own mentions.
    Some((
        format!(
            "This needs a plan rather than another attempt; {} has been asked for one.",
            lawrence.name
        ),
        lawrence.id,
    ))
}

/// Whether an agent's turn is finished, given the conversation's tasks.
///
/// Two conditions, and the second is the one that was missing. Something of
/// this agent's must be proven, so there is a result to report. And nothing of
/// this agent's may still be startable: `any(proven)` ended the turn on the
/// first task closed, while the conveyor only covers what is *chained* --
/// `tasks_unblocked_by` joins `conversation_task_blockers`, so two tasks
/// assigned to one agent with no blocker between them left the second with no
/// waker at all. The turn was over, nothing had been unblocked, and holding a
/// task has not made an agent speak unprompted since 0.31.3, so it sat open
/// and assigned for ever. Observed on 59, where command did one step of two.
///
/// `actionable` is the startable set, not merely the open one: a task waiting
/// on a blocker cannot be begun, and counting it would hold the agent in a
/// loop waiting for work it is not allowed to start.
///
/// A `called:` check is not a completion signal. It passes on the first call,
/// which proves the agent acted, not that it finished -- stopping there would
/// cut eclaireur off right after its search, before it read the page or quoted
/// it. That check is evidence for whoever reads the list.
pub(crate) fn turn_is_done(
    agent: &str,
    all: &[store::ConversationTask],
    actionable: &[store::ConversationTask],
) -> bool {
    let mine = |t: &store::ConversationTask| {
        t.assigned_to
            .as_deref()
            .is_some_and(|o| o.eq_ignore_ascii_case(agent))
    };
    let something_proven = all.iter().any(|t| {
        t.status == store::TASK_STATUS_PROVEN
            && mine(t)
            && t.proven_at.is_some()
            && !t.check_command.starts_with("called:")
            && t.check_tool.as_deref() != Some("called")
    });
    let still_owed = actionable.iter().any(|t| mine(t) && t.proven_at.is_none());
    something_proven && !still_owed
}

/// How a turn ends when the loop gives up on it.
///
/// `AGENT_FAILED:` means "this agent could not do the work, try something
/// else": the orchestrator reads it and routes elsewhere, and the planner is
/// handed the text as a problem to plan around.
///
/// None of it applies to an agent that can delegate. alex is given the user's
/// objective as its own task and judged on completing it, which it never can —
/// its job is to create tasks, assign them, or answer. So a loop or a spent
/// budget produced `[alex] alex could not complete the task`, and the planner
/// was then asked to plan around that sentence.
///
/// "Can delegate", not "cannot act": a read-only worker asked to implement
/// something has genuinely failed and the orchestrator must route around it.
/// What distinguishes alex is that handing the work on is a complete answer
/// for it, and `conversation_task` is what makes that true — so the tool set
/// says it, as it says everything else here.
///
/// 2026-10-07, after the conversation_task loops filled a run with it.
pub(crate) fn turn_outcome(can_delegate: bool, summary: String) -> String {
    if !can_delegate {
        format!("AGENT_FAILED:{summary}")
    } else {
        summary
    }
}

/// [`closed_work`] for a conversation, read from the database.
///
/// An unreadable list counts as nothing closed: a refill has to be earned, and
/// a failed read is not evidence that it was.
pub(crate) async fn conversation_closed_work(db: &store::Database, conversation_id: i64) -> usize {
    closed_work(
        &db.list_conversation_tasks(conversation_id)
            .await
            .unwrap_or_default(),
    )
}

/// How much of this conversation's list is actually finished: tasks proven,
/// questions answered.
///
/// **The questions a spent budget asks are left out.** The planner answering
/// one says "carry on"; it closes no work, and counting it would let every
/// refill pay for the next one -- the loop this measure exists to stop.
///
/// Abandoned is not closed either. Dropping a task is giving it up, and a turn
/// that can drop its own tasks could buy refills with them.
pub(crate) fn closed_work(tasks: &[store::ConversationTask]) -> usize {
    tasks
        .iter()
        .filter(|t| {
            if t.kind == store::TASK_KIND_QUESTION {
                t.status == store::TASK_STATUS_ANSWERED && !t.title.starts_with(SPENT_BUDGET_PREFIX)
            } else {
                t.status == store::TASK_STATUS_PROVEN
            }
        })
        .count()
}

/// Seat the assignee and wake it, so assigning a task delegates it.
///
/// Assigning used to write a row and nothing else, while only an `@mention`
/// wakes anybody. alex took the field at its word, assigned, saw nothing
/// happen, marked the task done, reassigned, and the loop detector stopped the
/// turn — five times in the first ten minutes of 2026-10-06's last run.
///
/// Seating alone would not be enough: a reply that mentions somebody else
/// scopes the round to them and `is_addressed_to` keeps the newcomer out. So
/// the assignment is written as a message carrying the mention, which is the
/// one thing the runner already reads as "this is for you".
pub(crate) async fn wake_assignee(
    db: &store::Database,
    conversation_id: i64,
    from: &str,
    assign_to: &str,
    what: &str,
    // The question this wake carries, when it is one. It goes in the metadata
    // so the runner can tell an agent asking another agent from an agent
    // handing work over: `handed_off_to_another_agent` only credits an author
    // with no tools, which is right for routing and wrong for a question --
    // the asker has tools by definition, and it still needs the round in which
    // the answer can arrive.
    question: Option<i64>,
) {
    let roster = db.list_agents().await.unwrap_or_default();
    let Some(agent) = roster
        .iter()
        .find(|a| a.enabled && a.name.eq_ignore_ascii_case(assign_to))
    else {
        return;
    };

    let mut participants = db
        .conversation_agents(conversation_id)
        .await
        .unwrap_or_default();
    if !participants.contains(&agent.id) {
        participants.push(agent.id);
        if let Err(error) = db
            .set_conversation_agents(conversation_id, &participants)
            .await
        {
            warn!(conversation_id, %error, "could not seat the assignee");
            return;
        }
    }

    // The work in its own words, so the agent reads what it owes rather than a
    // pointer to a row it would have to look up.
    // No `@name` in the text. The wake rides on the `mentions` metadata below,
    // which is what `latest_mentions` reads — the mention in the body was
    // redundant for routing and became the first words of the agent's own
    // objective, so it read `@command Create a file…` and was being addressed
    // by its own name. `mentions_written_in` drops a reply's author for the
    // same reason: nobody is the reader of a message sent to themselves.
    let content = what.to_string();
    // Attributed to whoever assigned. Without an author the row reads as a bare
    // `[assistant]` in every client, and `insert_message_full`'s own comment
    // says why that is worse than cosmetic: a reply with no author is
    // indistinguishable from a human message to every reader of this table —
    // so the delegation could be read back as a fresh request. It is alex's
    // delegation; it carries alex's name.
    let author = roster
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case(from))
        .map(|a| a.id);
    if let Err(error) = db
        .insert_message_full(
            conversation_id,
            "local",
            "assistant",
            &content,
            Some(
                &match question {
                    Some(id) => {
                        serde_json::json!({ "mentions": [agent.id], "question": id })
                    }
                    None => serde_json::json!({ "mentions": [agent.id] }),
                }
                .to_string(),
            ),
            author,
        )
        .await
    {
        warn!(conversation_id, %error, "could not address the assignee");
    }
}

/// The human answers by typing, so their next message closes what they were asked.
///
/// An agent can ask the human a question, and the human has no tool to answer
/// with. Requiring one would mean the question could only ever be closed by an
/// agent guessing that it had been — so the message itself is the answer, which
/// is also how a conversation works.
///
/// The oldest open one only. Two questions waiting on one person is a mistake
/// to see in the list rather than one to resolve by attributing a single reply
/// to both of them.
pub(crate) async fn answer_pending_human_question(
    db: &store::Database,
    conversation_id: i64,
    content: &str,
) -> Option<i64> {
    let human = store::human_handle();
    let pending = db.open_questions_for(conversation_id, &human).await.ok()?;
    let question = pending.into_iter().next()?;
    if !db
        .answer_conversation_question(question.id, content)
        .await
        .unwrap_or(false)
    {
        return None;
    }
    info!(
        conversation_id,
        question = question.id,
        asker = %question.created_by,
        "a human message answered an open question"
    );
    db.record_task_event(
        question.id,
        conversation_id,
        "answered",
        &human,
        Some(content),
    )
    .await;
    if !question.created_by.is_empty() {
        wake_assignee(
            db,
            conversation_id,
            &human,
            &question.created_by,
            &format!(
                "Answer to your question {} ({}): {content}",
                question.id, question.title
            ),
            None,
        )
        .await;
    }
    wake_next_in_chain(db, conversation_id, question.id).await;
    Some(question.id)
}

/// Whether a `question ask` was put to the human rather than to an agent.
///
/// The two cases end differently and that is the whole of it: a question to the
/// human ends the turn, because they answer by typing and nothing else will
/// arrive during it; a question to an agent buys a round, because the answer
/// can land before the turn is over.
pub(crate) fn question_is_for_the_human(args: &serde_json::Value) -> bool {
    args.get("to")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|to| !to.is_empty())
        // Both, in this order. `agent_name_of` strips exactly one leading `@`
        // and `mention_name` takes the name run that follows, so `@human,`
        // resolves. Either alone does not: `mention_name` reads `@human` as
        // the empty string, because `@` is not a name character.
        .is_some_and(|to| {
            mention_name(agent_name_of(to)).eq_ignore_ascii_case(&store::human_handle())
        })
}

/// Asking and answering.
///
/// Both halves wake somebody, and that is the point of the tool: an agent that
/// assumes instead of asking is the failure this replaces. Lawrence planning a
/// clone without knowing whether the repository is already there was the case
/// that prompted it.
///
/// The question is a row in `conversation_tasks` with `kind = 'question'`, so
/// `conversation_task list` shows it, `after` can hold a plan behind it, and
/// `tasks_unblocked_by` releases that plan when the answer lands.
pub(crate) async fn execute_question(
    db: &store::Database,
    conversation_id: i64,
    agent: &str,
    tc: &ToolCall,
) -> (String, i32) {
    let args = &tc.function.arguments;
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim();
    let text_of = |key: &str| {
        args.get(key)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_owned)
    };

    match action {
        "ask" => {
            let Some(text) = text_of("text") else {
                return (
                    "Error: ask needs `text`, the question itself.".to_string(),
                    -1,
                );
            };
            let Some(to) = text_of("to") else {
                return (
                    "Error: ask needs `to`, the one participant being asked.".to_string(),
                    -1,
                );
            };
            // The human is a legitimate addressee and is not in the roster.
            // They answer by typing, not by calling this tool, so the next
            // message they send closes the question.
            let human = store::human_handle();
            let asked = mention_name(agent_name_of(&to));
            let resolved = if question_is_for_the_human(args) {
                human.clone()
            } else {
                let roster = db.list_agents().await.unwrap_or_default();
                match roster
                    .iter()
                    .find(|a| a.enabled && a.name.eq_ignore_ascii_case(asked))
                {
                    Some(found) => found.name.clone(),
                    None => {
                        let existing = roster
                            .iter()
                            .filter(|a| a.enabled)
                            .map(|a| a.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ");
                        return (
                            format!(
                                "Error: nobody here is called '{asked}', so the question would \
                                 reach nobody. You can ask: {existing}, or {human}."
                            ),
                            -1,
                        );
                    }
                }
            };
            if resolved.eq_ignore_ascii_case(agent) {
                return (
                    "Error: that question is addressed to you. Ask somebody else, or answer it \
                     yourself in your reply."
                        .to_string(),
                    -1,
                );
            }

            // Already asked. Exercise 65 put the same question seven times in
            // one turn on 2026-10-11, before asking ended the turn; the guard
            // is what makes that impossible rather than merely unlikely.
            //
            // An answered one gives its answer back, which is the whole reason
            // to look: the agent is asking because it does not know, and the
            // conversation already knows.
            if let Ok(existing) = db.list_conversation_tasks(conversation_id).await
                && let Some(twin) = existing.iter().find(|t| {
                    t.kind == store::TASK_KIND_QUESTION
                        && t.status != store::TASK_STATUS_ABANDONED
                        && same_work_key(&t.title) == same_work_key(&text)
                })
            {
                return match twin.answer.as_deref().map(str::trim) {
                    Some(answer) if !answer.is_empty() => (
                        format!(
                            "You already asked this, as question {}. The answer was: {answer}",
                            twin.id
                        ),
                        0,
                    ),
                    _ => (
                        format!(
                            "Question {} already asks this and is still open, with {}. \
                             Wait for the answer rather than asking again.",
                            twin.id,
                            twin.assigned_to.as_deref().unwrap_or("nobody")
                        ),
                        0,
                    ),
                };
            }
            match db
                .add_conversation_task(store::NewConversationTask {
                    conversation_id,
                    scope: store::TASK_SCOPE_CONVERSATION,
                    title: &text,
                    details: None,
                    check_command: "",
                    check_tool: None,
                    check_args: None,
                    expected_output: None,
                    created_by: agent,
                    assigned_to: Some(&resolved),
                    kind: store::TASK_KIND_QUESTION,
                })
                .await
            {
                Ok(question) => {
                    db.record_task_event(question.id, conversation_id, "asked", agent, Some(&text))
                        .await;
                    if resolved.eq_ignore_ascii_case(&human) {
                        // Nobody to wake: the clients show the list, and the
                        // human's next message answers it.
                        (
                            format!(
                                "Question {} is on the conversation for {resolved}. \
                                 Their next message answers it.",
                                question.id
                            ),
                            0,
                        )
                    } else {
                        wake_assignee(
                            db,
                            conversation_id,
                            agent,
                            &resolved,
                            &format!(
                                "{agent} asks you, as question {}: {text}\n\n\
                                 Answer with the `question` tool: action answer, id {}, \
                                 and your answer.",
                                question.id, question.id
                            ),
                            Some(question.id),
                        )
                        .await;
                        (format!("Question {} is with {resolved}.", question.id), 0)
                    }
                }
                Err(error) => (format!("Error: could not ask: {error}"), -1),
            }
        }
        "answer" => {
            let Some(id) = args.get("id").and_then(serde_json::Value::as_i64) else {
                return (
                    "Error: answer needs the `id` of the question, as the task list prints it."
                        .to_string(),
                    -1,
                );
            };
            // `text` is accepted as well as `answer`, because that is the name
            // the model reaches for: `ask` takes `text`, so `text` is what it
            // has just seen in this tool's own schema. Measured 2026-10-11 on
            // exercise 60, conversation 15660 -- lawrence sent `text` seven
            // times in a row, got "answer needs `answer`" seven times, and
            // burned seven iterations before stumbling onto the other name.
            //
            // Two names for one thing is a choice the caller cannot get right
            // from the schema alone, and the refusal taught nothing: it named
            // the parameter it wanted without saying the one that was sent was
            // the wrong half of a pair.
            let Some(answer) = text_of("answer").or_else(|| text_of("text")) else {
                return (
                    "Error: answer needs the answer itself, in `answer` (or `text`).".to_string(),
                    -1,
                );
            };
            let tasks = db
                .list_conversation_tasks(conversation_id)
                .await
                .unwrap_or_default();
            let Some(question) = tasks.into_iter().find(|t| t.id == id) else {
                return (format!("Error: there is no {id} on this conversation."), -1);
            };
            if question.kind != store::TASK_KIND_QUESTION {
                return (
                    format!(
                        "Error: {id} is a task, not a question. Close it with \
                         conversation_task done once its check passes."
                    ),
                    -1,
                );
            }
            match db.answer_conversation_question(id, &answer).await {
                // A second answer to a settled question is refused, and the
                // refusal is what makes it cost something. This arm returned 0
                // until 0.35.25, so re-answering read as a successful call:
                // measured on the 2026-10-14 run, 91 of 96 repeats came back
                // "already answered" with exit 0, and question 1945 was
                // answered sixteen times. 18% of every LLM step that run went
                // into re-answering, and none of it moved `closed_work`, which
                // is a count -- so the loop paid nothing and looked free.
                //
                // The previous answer is named but not quoted. Handing the text
                // back invited the model to restate it in new words, which made
                // a fresh dedup key and slipped past the loop detector; the id
                // is what it needs to find it in the task list.
                Ok(false) => (
                    format!(
                        "Error: question {id} is already {}. Read its answer in the \
                         task list; do not answer it again. If it is wrong, say so \
                         in your reply rather than overwriting it.",
                        question.status
                    ),
                    -1,
                ),
                Err(error) => (format!("Error: could not answer: {error}"), -1),
                Ok(true) => {
                    db.record_task_event(id, conversation_id, "answered", agent, Some(&answer))
                        .await;
                    // The asker is waiting on this and nothing else will tell
                    // it. Waking the chain as well, because a plan may have
                    // been parked behind the question.
                    if !question.created_by.is_empty()
                        && !question.created_by.eq_ignore_ascii_case(agent)
                    {
                        wake_assignee(
                            db,
                            conversation_id,
                            agent,
                            &question.created_by,
                            &format!(
                                "Answer to your question {id} ({}): {answer}",
                                question.title
                            ),
                            None,
                        )
                        .await;
                    }
                    wake_next_in_chain(db, conversation_id, id).await;
                    (format!("Answered {id}."), 0)
                }
            }
        }
        other => (
            format!(
                "Error: unknown action '{other}'. Use ask (with `to` and `text`) or \
                 answer (with `id` and `answer`)."
            ),
            -1,
        ),
    }
}

/// A title or a check, reduced to what makes two of them the same work.
///
/// Case and spacing are not a difference: "Clone the repo" and "clone  the
/// repo " are one task written twice, and a guard that compares them raw never
/// fires. The same mistake already cost a run once, when `add` stored
/// `command` and `assign` stored `@command` and the redundancy check compared
/// two spellings of one name.
pub(crate) fn same_work_key(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// The task already on the conversation that this `add` would repeat.
///
/// Two ways of being the same work, and the second is the one that catches a
/// model rewording itself: the same title, or the same check. A check *is* the
/// definition of done, so two tasks that close on one command are one task
/// however differently they are phrased.
///
/// An abandoned task does not block: it was dropped on purpose, and putting it
/// back is a decision somebody is entitled to make. A proven one does, and
/// says so -- re-adding work that is already proven is how an agent redoes
/// what exists, which is the failure 63 was written for.
pub(crate) fn duplicate_of<'a>(
    existing: &'a [store::ConversationTask],
    title: &str,
    check: &str,
    check_tool: Option<&str>,
    check_args: Option<&str>,
) -> Option<&'a store::ConversationTask> {
    let title_key = same_work_key(title);
    let check_key = match (check.trim(), check_tool) {
        ("", Some(tool)) => same_work_key(&format!("{tool}:{}", check_args.unwrap_or(""))),
        (flat, _) if !flat.is_empty() => same_work_key(flat),
        _ => String::new(),
    };
    existing.iter().find(|task| {
        if task.status == store::TASK_STATUS_ABANDONED {
            return false;
        }
        if same_work_key(&task.title) == title_key {
            return true;
        }
        if check_key.is_empty() {
            return false;
        }
        let theirs = match (task.check_command.trim(), task.check_tool.as_deref()) {
            ("", Some(tool)) => same_work_key(&format!(
                "{tool}:{}",
                task.check_args.as_deref().unwrap_or("")
            )),
            (flat, _) if !flat.is_empty() => same_work_key(flat),
            _ => return false,
        };
        theirs == check_key
    })
}

pub async fn execute_conversation_task(
    db: &store::Database,
    conversation_id: i64,
    agent: &str,
    tc: &ToolCall,
) -> (String, i32) {
    let args = &tc.function.arguments;
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim();
    let id = args.get("id").and_then(serde_json::Value::as_i64);

    let render_all = |tasks: Vec<store::ConversationTask>| {
        if tasks.is_empty() {
            "No tasks on this conversation yet.".to_string()
        } else {
            tasks
                .iter()
                .map(render_conversation_task)
                .collect::<Vec<_>>()
                .join("\n")
        }
    };

    match action {
        "list" => match db.list_conversation_tasks(conversation_id).await {
            Ok(tasks) => (render_all(tasks), 0),
            Err(error) => (format!("Error reading the task list: {error}"), -1),
        },
        "add" => {
            let title = args
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .trim();
            if title.is_empty() {
                // Named, not just refused: a refusal that states a constraint
                // without saying what satisfies it is the failure this whole
                // line of work started from.
                return (
                    "Error: add needs a `title` saying what is to be done.".to_string(),
                    -1,
                );
            }
            // No shell here. Offered beside `check_tool`, it is the one a model
            // reaches for — `cat x | head -1 | diff - <(echo 'one')` was still
            // being written on 2026-10-08, past every guard, because the last
            // command in the pipe can fail and the schema still advertised it.
            // A transition that keeps both ends where it started.
            // `read_file:/workspace/x.rs` or `cargo:test` — one string, no
            // nesting, no second field to keep in step with the first.
            let flat_check = args
                .get("check")
                .and_then(|v| v.as_str())
                .and_then(parse_flat_check);
            // A bare tool name is not a shell line, and saying it is leaves the
            // caller nothing to fix. `python3`, `read_file`, `ls`, `vault_search`
            // and `web_fetch` were each written alone and each told they were a
            // shell command -- 19 times over the runs of 2026-10-14 and 10-15.
            // What is missing is the argument, so that is what the refusal says.
            if flat_check.is_none()
                && let Some(raw) = args.get("check").and_then(|v| v.as_str())
                && let Some(tool) = store::AgentTool::parse(raw.trim())
            {
                return (
                    format!(
                        "Error: `check` is \"{}\" with nothing for it to run on. Write the \
                         argument after a colon: {}:/workspace/the/path, or {}:the args. \
                         A reader also needs `expected_output`.",
                        tool.as_str(),
                        tool.as_str(),
                        tool.as_str()
                    ),
                    -1,
                );
            }
            if flat_check.is_none() && args.get("check").is_some() {
                return (
                    "Error: `check` is a shell command and this tool does not take one. \
                     Write it as one string, `tool:argument`: read_file, ls, find_block, \
                     cargo, python3, vault_read. A reading check also needs \
                     `expected_output` with text the file must contain, or it passes the \
                     moment anything creates the file. Complete example: \
                     check: \"read_file:/scratch/out.txt\", \
                     expected_output: \"the string that proves the work\". To check only \
                     that an agent used a tool, `called:web_search`."
                        .to_string(),
                    -1,
                );
            }
            let check = "";
            let expected = args
                .get("expected_output")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|e| !e.is_empty());
            let check_tool = args
                .get("check_tool")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|t| !t.is_empty());
            // Arguments with no tool to run them. The task would carry a check
            // that nothing executes: `check_tool` is read first, found empty,
            // and the shell field is empty too — so the task sits open for
            // ever and the chain behind it stops, with nothing logged. Seen on
            // 2026-10-08, the mirror of the flat-arguments slip.
            //
            // Refused rather than guessed: `{"path": …}` looks like `read_file`
            // and could as easily be `ls` or `find_block`, and a check that
            // runs the wrong tool proves the wrong thing.
            // A reader with nothing to look for cannot fail. `read_file` on a
            // path that exists returns the file, so a task checked that way is
            // proven the moment the file appears — which is usually the step
            // before. On 2026-10-08 the second link of a chain closed while its
            // agent was still fighting the content, and the agent, seeing the
            // file wrong, rewrote it eleven times.
            //
            // This is the rule `CheckUse::Baselined` carried for shell checks:
            // a check that cannot fail proves nothing. It did not survive the
            // change of form, which is the sort of thing a change of form
            // loses.
            // The web is not evidence of work. `web_fetch` on a page succeeds
            // because the page exists, not because anybody did anything — so a
            // task checked that way is proven before its agent is even woken.
            // That is what happened to task 874 on 2026-10-08: created,
            // immediately closed, and eclaireur never searched at all.
            //
            // A check observes what the task leaves behind. A reporting agent
            // leaves it in a file, through the `output` its tools take, and
            // that file is what proves the work.
            const NOT_EVIDENCE: [&str; 2] = ["web_fetch", "web_search"];
            let web_check = check_tool
                .map(|t| NOT_EVIDENCE.contains(&t))
                .unwrap_or(false)
                || args
                    .get("check")
                    .and_then(|v| v.as_str())
                    .and_then(|raw| raw.split_once(':'))
                    .map(|(tool, _)| NOT_EVIDENCE.contains(&tool.trim()))
                    .unwrap_or(false);
            if web_check {
                return (
                    "Error: fetching a page proves the page exists, not that the work was \
                     done — that check would pass before its agent has started. Ask the \
                     agent to leave what it found in a file, with the `output` its tools \
                     take, and check that file: read_file:/scratch/<name> with \
                     expected_output. To check that it searched at all, use \
                     called:web_search."
                        .to_string(),
                    -1,
                );
            }
            const READERS: [&str; 5] =
                ["read_file", "ls", "find_block", "vault_read", "vault_list"];
            let reading_check = check_tool.map(|t| READERS.contains(&t)).unwrap_or(false)
                || args
                    .get("check")
                    .and_then(|v| v.as_str())
                    .and_then(|raw| raw.split_once(':'))
                    .map(|(tool, _)| READERS.contains(&tool.trim()))
                    .unwrap_or(false);
            if reading_check && expected.is_none() {
                return (
                    "Error: that check only proves the file exists, so it passes the moment \
                     anything creates it — usually the step before. Give `expected_output` \
                     with the text the file must contain, or check it with something that \
                     can fail."
                        .to_string(),
                    -1,
                );
            }
            // After the flat form, not before: `check: "read_file:/path"` plus a
            // leftover `check_args` names its tool perfectly well, and refusing
            // it fired 25 times in one run against calls that were already
            // right. A guard that reads the fields in the wrong order rejects
            // what the one beside it accepts.
            if flat_check.is_none() && check_tool.is_none() && args.get("check_args").is_some() {
                return (
                    "Error: `check_args` without `check_tool` — nothing would run them. \
                     Name the tool: read_file, ls, find_block, cargo, python3, go, gradle, \
                     git, make, vault_search, vault_read, web_fetch."
                        .to_string(),
                    -1,
                );
            }
            let (check_tool, check_args) = match flat_check {
                Some((tool, args)) => (Some(tool), Some(args.to_string())),
                None => (check_tool.map(str::to_string), check_args_of(args)),
            };
            let check_tool = check_tool.as_deref();
            // One definition of done, not two. Which one would run is exactly
            // the question nobody should have to answer by reading the code.

            let assign_to = args
                .get("assign_to")
                .and_then(|v| v.as_str())
                .map(agent_name_of)
                .filter(|a| !a.is_empty());
            if let Some(refusal) = reject_unknown_assignee(db, assign_to).await {
                return (refusal, -1);
            }
            if let Some(refusal) =
                reject_incapable_assignee(db, assign_to, check_tool, check_args.as_deref()).await
            {
                return (refusal, -1);
            }
            // Already there, and refused rather than reported. Wanting the
            // task is not the mistake, creating a second row for it is -- and
            // exit 0 says the call worked, so the model does it again.
            //
            // That reasoning was already written here, and the code still
            // returned 0. Measured on the run of 2026-10-15: 28 of lawrence's
            // 79 `add` calls repeated a title already on the conversation, and
            // on 10-14, 43 of 60 `drop` calls dropped a task already dropped.
            // On exercise 35 lawrence wrote "Verify the CLI entrypoint is
            // runnable" three times in a row, then put its whole plan down
            // twice more, and ran out of budget having built nothing.
            //
            // The same slip sat on `done`/`drop` and on `assign`, with the same
            // comment above each. All three now say Error and return -1, like
            // a second answer to a settled question since 0.35.25.
            if let Ok(existing) = db.list_conversation_tasks(conversation_id).await
                && let Some(twin) =
                    duplicate_of(&existing, title, check, check_tool, check_args.as_deref())
            {
                let owner = twin
                    .assigned_to
                    .as_deref()
                    .filter(|a| !a.is_empty())
                    .map(|a| format!(", assigned to {a}"))
                    .unwrap_or_default();
                return (
                    format!(
                        "Error: task {} already says this and is {}{owner}. Not added twice. \
                         Use `list` to see where it stands.",
                        twin.id, twin.status
                    ),
                    -1,
                );
            }
            match db
                .add_conversation_task(store::NewConversationTask {
                    conversation_id,
                    scope: store::TASK_SCOPE_CONVERSATION,
                    title,
                    details: None,
                    check_command: check,
                    check_tool,
                    check_args: check_args.as_deref(),
                    expected_output: expected,
                    created_by: agent,
                    assigned_to: assign_to,
                    kind: store::TASK_KIND_TASK,
                })
                .await
            {
                Ok(task) => {
                    db.record_task_event(task.id, conversation_id, "created", agent, Some(title))
                        .await;
                    if let Some(name) = assign_to {
                        db.record_task_event(
                            task.id,
                            conversation_id,
                            "assigned",
                            agent,
                            Some(name),
                        )
                        .await;
                    }
                    // Links first, so the wake below sees the real state: a
                    // task that waits must not be announced, and that is only
                    // knowable once its blockers are recorded.
                    let mut refused = Vec::new();
                    for blocker in args
                        .get("after")
                        .and_then(|v| v.as_array())
                        .map(Vec::as_slice)
                        .unwrap_or_default()
                        .iter()
                        .filter_map(serde_json::Value::as_i64)
                    {
                        if let Err(error) = db.block_conversation_task(task.id, blocker).await {
                            refused.push(format!("{blocker}: {error}"));
                        } else {
                            db.record_task_event(
                                task.id,
                                conversation_id,
                                "blocked",
                                agent,
                                Some(&blocker.to_string()),
                            )
                            .await;
                        }
                    }
                    if let Some(name) = assign_to {
                        wake_if_actionable(db, conversation_id, agent, name, &task).await;
                    }
                    if !refused.is_empty() {
                        return (
                            format!(
                                "Added: {}\nNot waiting for {}",
                                render_conversation_task(&task),
                                refused.join("; ")
                            ),
                            0,
                        );
                    }
                    (format!("Added: {}", render_conversation_task(&task)), 0)
                }
                Err(error) => (format!("Error adding the task: {error}"), -1),
            }
        }
        "assign" | "done" | "drop" => {
            // A check is the definition of done, and `close_proven_conversation_tasks`
            // runs every open task's check on every turn -- so a task that is
            // done closes itself. What `done` added was the power to write
            // `proven` when the check had *not* passed, which is the one thing
            // a check exists to prevent being taken on trust. It is off the
            // schema, and refused here for anyone but the person: `alex task
            // done` is someone with authority saying so, not a model guessing.
            if action == "done" && agent != store::human_handle() {
                return (
                    format!(
                        "Error: there is no `done`. A task closes when its check passes, \
                         and the daemon runs that check every turn -- so prove {}, do not \
                         declare it. If it has no check it cannot close; add one. If the \
                         work is no longer wanted, `drop` it.",
                        id.map_or_else(|| "it".to_string(), |i| format!("task {i}"))
                    ),
                    -1,
                );
            }
            let Some(id) = id else {
                return (
                    format!("Error: {action} needs the `id` of a task, as `list` prints it."),
                    -1,
                );
            };
            // Marking done what is already done, or dropping what is already
            // dropped, changes nothing. alex called `done` on the same proven
            // task three times in one turn on 2026-10-07. Saying what is
            // already true costs a sentence; letting it look like work costs
            // the turn -- so it is an error, not a note. See the `add` arm for
            // the measurement that made all three refuse.
            if let Ok(tasks) = db.list_conversation_tasks(conversation_id).await
                && let Some(task) = tasks.iter().find(|t| t.id == id)
            {
                let already = match action {
                    "done" => task.status == store::TASK_STATUS_PROVEN,
                    "drop" => task.status == store::TASK_STATUS_ABANDONED,
                    _ => false,
                };
                if already {
                    return (
                        format!(
                            "Error: task {id} is already {}. Nothing to do.",
                            task.status
                        ),
                        -1,
                    );
                }
            }
            let outcome = match action {
                "assign" => {
                    // Through `agent_name_of` like every other reader of this
                    // field. `add` stripped the `@` and `assign` did not, so
                    // the same agent was stored as `command` by one and
                    // `@command` by the other — which made the redundancy
                    // check below compare two spellings of one name and never
                    // fire. 2026-10-07.
                    let to = args
                        .get("assign_to")
                        .and_then(|v| v.as_str())
                        .map(agent_name_of)
                        .filter(|a| !a.is_empty());
                    if to.is_none() {
                        return (
                            "Error: assign needs `assign_to`, the name of the agent that should do it."
                                .to_string(),
                            -1,
                        );
                    }
                    if let Some(refusal) = reject_unknown_assignee(db, to).await {
                        return (refusal, -1);
                    }
                    // The same refusal as `add`, read off the task as stored: a
                    // task put down with no owner can still be handed later to
                    // an agent that cannot produce what its check reads.
                    if let Ok(tasks) = db.list_conversation_tasks(conversation_id).await
                        && let Some(task) = tasks.iter().find(|t| t.id == id)
                        && let Some(refusal) = reject_incapable_assignee(
                            db,
                            to,
                            task.check_tool.as_deref(),
                            task.check_args.as_deref(),
                        )
                        .await
                    {
                        return (refusal, -1);
                    }
                    // Re-assigning a task to the agent that already owns it
                    // changes nothing and wakes nobody new. alex did it twice
                    // in a row on 2026-10-07 — it had assigned through `add`
                    // and did not recognise that as delegation — and the loop
                    // detector ended the turn. A no-op reported as a success is
                    // what keeps a model repeating it; saying so is what stops
                    // it, and this one can say what is already true.
                    if let Ok(tasks) = db.list_conversation_tasks(conversation_id).await
                        && let Some(task) = tasks.iter().find(|t| t.id == id)
                        && let (Some(owner), Some(to)) = (task.assigned_to.as_deref(), to)
                        && owner.eq_ignore_ascii_case(to)
                    {
                        return (
                            format!(
                                "Error: task {id} is already assigned to {owner}, who has been \
                                 told. Nothing to do: wait for it, or work on something else."
                            ),
                            -1,
                        );
                    }
                    let outcome = db.assign_conversation_task(id, to).await;
                    // Assigning is addressing: the agent is seated and told,
                    // in the same breath, or the row would sit owned by
                    // somebody who never heard of it.
                    if outcome.is_ok()
                        && let Some(name) = to
                        && let Ok(tasks) = db.list_conversation_tasks(conversation_id).await
                        && let Some(task) = tasks.iter().find(|t| t.id == id)
                    {
                        wake_if_actionable(db, conversation_id, agent, name, task).await;
                    }
                    outcome
                }
                "done" => {
                    db.set_conversation_task_status(id, store::TASK_STATUS_PROVEN)
                        .await
                }
                _ => {
                    db.set_conversation_task_status(id, store::TASK_STATUS_ABANDONED)
                        .await
                }
            };
            if let Err(error) = outcome {
                return (format!("Error updating task {id}: {error}"), -1);
            }
            db.record_task_event(
                id,
                conversation_id,
                match action {
                    "assign" => "assigned",
                    "done" => "proven",
                    _ => "abandoned",
                },
                agent,
                args.get("assign_to").and_then(|v| v.as_str()),
            )
            .await;
            // Closing a step starts the next one, however it was closed.
            if matches!(action, "done" | "drop") {
                wake_next_in_chain(db, conversation_id, id).await;
            }
            // The whole list comes back, not a confirmation: the caller's next
            // decision is about what is left, and a bare "ok" costs a `list`
            // call to find out.
            match db.list_conversation_tasks(conversation_id).await {
                Ok(tasks) => (render_all(tasks), 0),
                Err(error) => (format!("Error reading the task list: {error}"), -1),
            }
        }
        other => (
            format!("Error: unknown action '{other}'. Use list, add, assign, done or drop."),
            -1,
        ),
    }
}

// --- Agent endpoints ---

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    #[test]
    fn a_turn_ends_only_when_no_startable_task_is_left() {
        let one = task(1, "command", store::TASK_STATUS_PROVEN, "read_file:/x");
        let two = task(2, "command", "open", "read_file:/y");

        // The bug: one of two proven ended the turn, and nothing woke command
        // for the second unless a blocker row happened to chain them.
        assert!(!turn_is_done(
            "command",
            &[one.clone(), two.clone()],
            std::slice::from_ref(&two)
        ));

        // Both done — actionable is empty, so there is nothing left to start.
        let two_done = task(2, "command", store::TASK_STATUS_PROVEN, "read_file:/y");
        assert!(turn_is_done("command", &[one.clone(), two_done], &[]));
    }

    #[test]
    fn a_task_waiting_on_a_blocker_does_not_hold_the_turn_open() {
        // `actionable_conversation_tasks` excludes it, which is the whole
        // point: the agent cannot start it, so waiting would be a loop.
        let done = task(1, "command", store::TASK_STATUS_PROVEN, "read_file:/x");
        let blocked = task(2, "command", "open", "read_file:/y");
        assert!(turn_is_done("command", &[done, blocked], &[]));
    }

    #[test]
    fn another_agents_open_task_is_not_this_agents_problem() {
        let done = task(1, "command", store::TASK_STATUS_PROVEN, "read_file:/x");
        let theirs = task(2, "eclaireur", "open", "read_file:/y");
        assert!(turn_is_done(
            "command",
            &[done, theirs.clone()],
            std::slice::from_ref(&theirs)
        ));
    }

    #[test]
    fn a_called_check_is_not_a_finished_turn() {
        // It passes on the first call, so it would cut the agent off before it
        // said anything.
        let acted = task(
            1,
            "eclaireur",
            store::TASK_STATUS_PROVEN,
            "called:web_search 1",
        );
        assert!(!turn_is_done("eclaireur", &[acted], &[]));
    }

    /// The two addressees end a turn differently, and that is the whole rule.
    #[test]
    fn a_question_to_the_human_is_told_from_one_to_an_agent() {
        let to = |who: &str| serde_json::json!({"action": "ask", "to": who, "text": "?"});
        let human = store::human_handle();
        assert!(question_is_for_the_human(&to(&human)));
        // However the model wrote it: `mention_name` strips the `@`, and the
        // comparison ignores case.
        assert!(question_is_for_the_human(&to(&format!(
            "@{}",
            human.to_uppercase()
        ))));
        assert!(!question_is_for_the_human(&to("lawrence")));
        assert!(!question_is_for_the_human(&to("@command")));
        // No addressee is not the human either -- `ask` refuses it earlier,
        // and defaulting to "ends the turn" would hide that refusal.
        assert!(!question_is_for_the_human(
            &serde_json::json!({"action": "ask"})
        ));
        assert!(!question_is_for_the_human(&to("  ")));
    }

    #[test]
    fn a_planner_is_told_what_to_produce_not_to_call_a_tool() {
        // It has already called one, so "call a tool now" reads as satisfied.
        let n = unfinished_turn_nudge(false, None, &["conversation_task".to_string()], true);
        assert!(n.contains("conversation_task"), "{n}");
        assert!(n.contains("question"), "{n}");
        assert!(!n.contains("call a tool now"), "{n}");
    }

    /// Two tasks are the same work if they say the same thing, or prove it the
    /// same way.
    #[test]
    fn a_task_already_on_the_list_is_not_added_twice() {
        let task = |id: i64, title: &str, status: &str, check: &str| store::ConversationTask {
            id,
            conversation_id: 1,
            scope: "conversation".into(),
            title: title.into(),
            details: None,
            check_command: check.into(),
            check_tool: None,
            check_args: None,
            expected_output: None,
            status: status.into(),
            created_by: "lawrence".into(),
            assigned_to: Some("command".into()),
            created_at: String::new(),
            proven_at: None,
            kind: store::TASK_KIND_TASK.into(),
            answer: None,
        };
        let list = vec![
            task(1, "Clone the repo", "open", "ls:/workspace/alex"),
            task(2, "Build it", store::TASK_STATUS_PROVEN, "cargo:build"),
            task(
                3,
                "Write the docs",
                store::TASK_STATUS_ABANDONED,
                "ls:/docs",
            ),
        ];
        let dup =
            |title: &str, check: &str| duplicate_of(&list, title, check, None, None).map(|t| t.id);

        // The same title, however it was spaced or cased.
        assert_eq!(dup("clone  the REPO ", ""), Some(1));
        // A different wording with the same check is the same work: the check
        // is the definition of done, so there is only one of them.
        assert_eq!(
            dup("Get a checkout of the repository", "ls:/workspace/alex"),
            Some(1)
        );
        // A proven one blocks too, and that is the point: re-adding work that
        // is already done is how an agent redoes what exists.
        assert_eq!(dup("build it", ""), Some(2));
        // An abandoned one does not. It was dropped on purpose; putting it
        // back is a decision somebody is entitled to make.
        assert_eq!(dup("Write the docs", ""), None);
        // And a genuinely new task passes.
        assert_eq!(dup("Run the tests", "cargo:test"), None);
        // An empty check must not make every checkless task a duplicate of
        // every other -- that would block the whole list after the first one.
        assert_eq!(dup("Something else entirely", ""), None);
    }

    #[test]
    fn a_nested_check_is_compared_against_a_flat_one() {
        // `check_tool` plus `check_args` and the flat `tool:arg` form are two
        // spellings of one check, and both are in use. Comparing them raw is
        // how a guard sees two tasks where there is one.
        let nested = store::ConversationTask {
            id: 9,
            conversation_id: 1,
            scope: "conversation".into(),
            title: "prove it".into(),
            details: None,
            check_command: String::new(),
            check_tool: Some("cargo".into()),
            check_args: Some("test".into()),
            expected_output: None,
            status: "open".into(),
            created_by: "lawrence".into(),
            assigned_to: None,
            created_at: String::new(),
            proven_at: None,
            kind: store::TASK_KIND_TASK.into(),
            answer: None,
        };
        let list = vec![nested];
        assert_eq!(
            duplicate_of(&list, "a different title", "", Some("cargo"), Some("test")).map(|t| t.id),
            Some(9)
        );
    }

    /// Putting a plan down is several `conversation_task` calls in a row.
    ///
    /// They all signed as `conversation_task::?` — the tool carries neither
    /// `command` nor `args`, so the fallback key had nothing to tell them
    /// apart — and the loop detector killed the turn on the second one. On
    /// 2026-10-13 that was 22 of the 39 loop detections, nearly all of them
    /// lawrence, whose method *is* to add one task per step.
    #[test]
    fn a_plan_is_not_a_loop() {
        let call = |args: serde_json::Value| ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "conversation_task".to_string(),
                arguments: args,
            },
        };
        let list = call(serde_json::json!({"action": "list"}));
        let add_one = call(serde_json::json!({
            "action": "add", "title": "read src/main.rs", "assign_to": "rustacean"
        }));
        let add_two = call(serde_json::json!({
            "action": "add", "title": "write the tests", "assign_to": "rustacean"
        }));
        let assign = call(serde_json::json!({"action": "assign", "id": 7, "assign_to": "command"}));

        let keys: Vec<String> = [&list, &add_one, &add_two, &assign]
            .iter()
            .map(|c| command_signature(c))
            .collect();
        let mut unique = keys.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), keys.len(), "four calls, four keys: {keys:?}");

        // And the same call twice is still the same call — the detector has
        // to keep working for a genuine repeat.
        assert_eq!(command_signature(&add_one), command_signature(&add_one));
    }

    /// The roster says what each agent can do, from its tools.
    ///
    /// lawrence chose on summaries alone and gave a file to literary, whose
    /// summary reads like a writer and whose only tool is `question`.
    #[test]
    fn the_roster_says_what_each_agent_can_do() {
        let agent = |name: &str, tools: &str| store::Agent {
            id: 0,
            name: name.to_string(),
            enabled: true,
            prompt: String::new(),
            model: Vec::new(),
            power_mode: "normal".to_string(),
            summary: format!("{name} does things"),
            tools: store::AgentTool::parse_list(tools),
            completion_rule: store::CompletionRule::Replied,
            created_at: String::new(),
            image: String::new(),
        };
        let roster = vec![
            agent("literary", "question"),
            agent("command", "run_command,write_file,read_file"),
            agent("rustacean", "cargo,edit_file,read_file"),
            agent("archiviste", "vault_search,vault_read"),
            agent("lawrence", "conversation_task,question"),
        ];
        let prompt = roster_prompt(&roster, "lawrence");
        for line in [
            "- @literary (only talks: cannot write, run or read files): literary does things",
            "- @command (writes files and runs code): command does things",
            "- @rustacean (writes files and runs code): rustacean does things",
            "- @archiviste (reads only, writes and runs nothing): archiviste does things",
        ] {
            assert!(prompt.contains(line), "missing {line:?} in:\n{prompt}");
        }
        assert!(
            !prompt.contains("@lawrence"),
            "the reader is not in its own roster"
        );
    }

    /// A task that closes on a file cannot go to an agent that cannot write one.
    #[tokio::test]
    async fn a_file_task_is_not_given_to_an_agent_that_cannot_write() {
        let db = store::Database::init(":memory:").await.expect("db");
        let conv = db
            .create_conversation("assign", "ollama", "m", None, None, None, None)
            .await
            .expect("conversation");
        let call = |args: serde_json::Value| ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "conversation_task".to_string(),
                arguments: args,
            },
        };
        let spec = |to: &str| {
            serde_json::json!({
                "action": "add", "title": "write the spec",
                "check": "read_file:/workspace/spec.md",
                "expected_output": "## Overview", "assign_to": to
            })
        };

        // `writer` holds no tool at all.
        let (out, code) =
            execute_conversation_task(&db, conv.id, "lawrence", &call(spec("writer"))).await;
        assert_eq!(code, -1, "a file went to an agent that cannot write: {out}");
        assert!(out.contains("command"), "the refusal names who can: {out}");

        let (out, code) =
            execute_conversation_task(&db, conv.id, "lawrence", &call(spec("command"))).await;
        assert_eq!(code, 0, "{out}");

        // Put down without an owner, then handed to the wrong one: same refusal.
        let (_, code) = execute_conversation_task(
            &db,
            conv.id,
            "lawrence",
            &call(serde_json::json!({
                "action": "add", "title": "write the notes",
                "check": "read_file:/workspace/notes.md", "expected_output": "notes"
            })),
        )
        .await;
        assert_eq!(code, 0);
        let id = db
            .list_conversation_tasks(conv.id)
            .await
            .expect("list")
            .into_iter()
            .find(|t| t.title == "write the notes")
            .expect("the task")
            .id;
        let (out, code) = execute_conversation_task(
            &db,
            conv.id,
            "lawrence",
            &call(serde_json::json!({"action": "assign", "id": id, "assign_to": "writer"})),
        )
        .await;
        assert_eq!(code, -1, "assigned to an agent that cannot write: {out}");

        // A task that does not close on a file is not this refusal's business.
        let (out, code) = execute_conversation_task(
            &db,
            conv.id,
            "lawrence",
            &call(serde_json::json!({
                "action": "add", "title": "say hello", "assign_to": "writer",
                "check": "called:question"
            })),
        )
        .await;
        assert_eq!(code, 0, "{out}");
    }

    /// An agent cannot declare a task done; the person still can.
    ///
    /// A check is the definition of done, and `close_proven_conversation_tasks`
    /// runs every open task's check on every turn -- so a task that is done
    /// closes itself, and `done` only ever did something when the check had
    /// *not* passed. `set_conversation_task_status(PROVEN)` with nothing run is
    /// the one thing a check exists to prevent being taken on trust, and the
    /// status is literally called "proven".
    ///
    /// `alex task done` stays: that is someone with the authority to say so,
    /// which is what an agent is not.
    #[tokio::test]
    async fn an_agent_cannot_declare_a_task_done() {
        let db = store::Database::init(":memory:").await.expect("db");
        let conv = db
            .create_conversation("declare", "ollama", "m", None, None, None, None)
            .await
            .expect("conversation");
        let task = db
            .add_conversation_task(store::NewConversationTask {
                conversation_id: conv.id,
                scope: store::TASK_SCOPE_CONVERSATION,
                title: "make the tests pass",
                details: None,
                check_command: "",
                check_tool: Some("cargo"),
                check_args: Some(r#"{"args":["test"]}"#),
                expected_output: None,
                created_by: "lawrence",
                assigned_to: Some("command"),
                kind: store::TASK_KIND_TASK,
            })
            .await
            .expect("task");
        let done = ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "conversation_task".to_string(),
                arguments: serde_json::json!({"action": "done", "id": task.id}),
            },
        };

        let (out, code) = execute_conversation_task(&db, conv.id, "lawrence", &done).await;
        assert_eq!(code, -1, "an agent closed a task by saying so: {out}");
        assert!(out.starts_with("Error:"), "{out}");

        // Untouched: the check never ran, so nothing was proven.
        let stored = db
            .list_conversation_tasks(conv.id)
            .await
            .expect("list")
            .into_iter()
            .find(|t| t.id == task.id)
            .expect("the task");
        assert_eq!(stored.status, store::TASK_STATUS_OPEN);

        // The person is not a model guessing.
        let (_, code) =
            execute_conversation_task(&db, conv.id, &store::human_handle(), &done).await;
        assert_eq!(code, 0, "`alex task done` must still work");

        // And the action is off the schema, so no agent is shown it.
        let schema = tool_definition("conversation_task").expect("the tool exists");
        let actions = schema.function.parameters["properties"]["action"]["enum"].to_string();
        assert!(!actions.contains("done"), "still offered: {actions}");
    }

    /// Putting the same plan down twice is refused, not acknowledged.
    ///
    /// Each of these three no-ops already detected itself and already carried a
    /// comment saying that a no-op reported as a success keeps a model
    /// repeating it -- and each returned 0 anyway. Measured on the run of
    /// 2026-10-15: 28 of lawrence's 79 `add` calls repeated a title already on
    /// the conversation; on 10-14, 43 of its 60 `drop` calls dropped a task
    /// already dropped. On exercise 35 it wrote one title three times in a row,
    /// laid its whole plan down twice more, and ran out of budget with nothing
    /// built.
    #[tokio::test]
    async fn repeating_a_task_operation_is_refused() {
        let db = store::Database::init(":memory:").await.expect("db");
        let conv = db
            .create_conversation("plan twice", "ollama", "m", None, None, None, None)
            .await
            .expect("conversation");
        let call = |args: serde_json::Value| ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "conversation_task".to_string(),
                arguments: args,
            },
        };
        let add = serde_json::json!({
            "action": "add", "title": "Verify the CLI entrypoint is runnable"
        });

        let (out, code) =
            execute_conversation_task(&db, conv.id, "lawrence", &call(add.clone())).await;
        assert_eq!(code, 0, "the first add must be accepted: {out}");

        let (out, code) = execute_conversation_task(&db, conv.id, "lawrence", &call(add)).await;
        assert_eq!(code, -1, "a repeated add read as success: {out}");
        assert!(out.starts_with("Error:"), "not phrased as a refusal: {out}");

        // One row, not two.
        let tasks = db.list_conversation_tasks(conv.id).await.expect("list");
        assert_eq!(tasks.len(), 1, "a second row was created: {tasks:?}");
        let id = tasks[0].id;

        // Assigning twice to the same agent wakes nobody the second time.
        let assign = serde_json::json!({"action": "assign", "id": id, "assign_to": "command"});
        let (_, code) =
            execute_conversation_task(&db, conv.id, "lawrence", &call(assign.clone())).await;
        assert_eq!(code, 0, "the first assign must be accepted");
        let (out, code) = execute_conversation_task(&db, conv.id, "lawrence", &call(assign)).await;
        assert_eq!(code, -1, "a repeated assign read as success: {out}");

        // And dropping what is already dropped.
        let drop = serde_json::json!({"action": "drop", "id": id});
        let (_, code) =
            execute_conversation_task(&db, conv.id, "lawrence", &call(drop.clone())).await;
        assert_eq!(code, 0, "the first drop must be accepted");
        let (out, code) = execute_conversation_task(&db, conv.id, "lawrence", &call(drop)).await;
        assert_eq!(code, -1, "a repeated drop read as success: {out}");
    }

    /// A settled question refuses a second answer, and says so as an error.
    ///
    /// This arm returned exit 0 until 0.35.25, so a re-answer read as a
    /// successful tool call and the model had no reason to stop. On the
    /// 2026-10-14 run, 91 of the 96 repeats came back "already answered" with
    /// exit 0. None of them moved `closed_work`, which is a count of settled
    /// questions -- so the loop bought no budget either, and cost a step each
    /// time for nothing at all.
    #[tokio::test]
    async fn a_settled_question_refuses_a_second_answer() {
        let db = store::Database::init(":memory:").await.expect("db");
        let conv = db
            .create_conversation("re-answer", "ollama", "m", None, None, None, None)
            .await
            .expect("conversation");
        let question = db
            .add_conversation_task(store::NewConversationTask {
                conversation_id: conv.id,
                scope: store::TASK_SCOPE_CONVERSATION,
                title: "does /workspace/employees.json exist?",
                details: None,
                check_command: "",
                check_tool: None,
                check_args: None,
                expected_output: None,
                created_by: "lawrence",
                assigned_to: Some("command"),
                kind: store::TASK_KIND_QUESTION,
            })
            .await
            .expect("question");

        let answer = |text: &'static str| ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "question".to_string(),
                arguments: serde_json::json!({
                    "action": "answer", "id": question.id, "answer": text
                }),
            },
        };

        let (_, code) = execute_question(&db, conv.id, "command", &answer("yes, 7 records")).await;
        assert_eq!(code, 0, "the first answer must be accepted");

        let (out, code) =
            execute_question(&db, conv.id, "command", &answer("it is there, 4 records")).await;
        assert_eq!(code, -1, "a second answer read as success: {out}");
        assert!(out.starts_with("Error:"), "not phrased as a refusal: {out}");
        // The old answer is named, never quoted: handing the text back invited
        // the model to restate it, which is the loop this closes.
        assert!(
            !out.contains("7 records"),
            "the refusal quoted the previous answer back: {out}"
        );

        // And the first answer still stands.
        let stored = db
            .list_conversation_tasks(conv.id)
            .await
            .expect("list")
            .into_iter()
            .find(|t| t.id == question.id)
            .expect("the question");
        assert_eq!(stored.answer.as_deref(), Some("yes, 7 records"));
    }

    /// The question a spent budget asks does not pay for the next one.
    ///
    /// The planner answering "carry on" closes no work. Counting it would make
    /// every refill buy the one after it, which is the loop with an extra step.
    #[test]
    fn a_spent_budget_question_is_not_closed_work() {
        fn q(title: &str, status: &str) -> store::ConversationTask {
            store::ConversationTask {
                id: 1,
                conversation_id: 1,
                scope: store::TASK_SCOPE_CONVERSATION.to_string(),
                title: title.to_string(),
                details: None,
                check_command: String::new(),
                check_tool: None,
                check_args: None,
                expected_output: None,
                status: status.to_string(),
                created_by: "command".to_string(),
                assigned_to: None,
                created_at: String::new(),
                proven_at: None,
                kind: store::TASK_KIND_QUESTION.to_string(),
                answer: None,
            }
        }
        let spent = q(
            &format!("{SPENT_BUDGET_PREFIX} Here is where I got to"),
            store::TASK_STATUS_ANSWERED,
        );
        let real = q("which branch is it on?", store::TASK_STATUS_ANSWERED);
        assert_eq!(closed_work(std::slice::from_ref(&spent)), 0);
        assert_eq!(closed_work(std::slice::from_ref(&real)), 1);
        assert_eq!(closed_work(&[spent, real]), 1);
    }

    /// The human has no tool, so their message is the answer.
    #[tokio::test]
    async fn a_human_message_answers_the_question_put_to_them() {
        let db = store::Database::init(":memory:").await.expect("db");
        let conv = db
            .create_conversation("q", "ollama", "m", None, None, None, None)
            .await
            .expect("conversation");
        let human = store::human_handle();
        let question = db
            .add_conversation_task(store::NewConversationTask {
                conversation_id: conv.id,
                scope: store::TASK_SCOPE_CONVERSATION,
                title: "which branch?",
                details: None,
                check_command: "",
                check_tool: None,
                check_args: None,
                expected_output: None,
                created_by: "lawrence",
                assigned_to: Some(&human),
                kind: store::TASK_KIND_QUESTION,
            })
            .await
            .expect("ask");

        let closed = answer_pending_human_question(&db, conv.id, "main").await;
        assert_eq!(closed, Some(question.id));

        // And nothing is left waiting on them.
        assert!(
            db.open_questions_for(conv.id, &human)
                .await
                .expect("pending")
                .is_empty()
        );
        // A second message has no question to answer and must not invent one.
        assert_eq!(
            answer_pending_human_question(&db, conv.id, "and rebase").await,
            None
        );
    }

    /// `@eclaireur` must resolve to `eclaireur`.
    ///
    /// Measured 2026-10-11: exercise 60 failed four times over because
    /// lawrence sent `to: "@eclaireur"` -- verbatim, from the report JSON --
    /// and the daemon answered "nobody here is called ''". An `@` prefix is
    /// what every prompt in this system writes, so it is the shape a model
    /// will send.
    #[test]
    fn an_at_prefixed_addressee_resolves_to_the_agent() {
        assert_eq!(mention_name(agent_name_of("@eclaireur")), "eclaireur");
        assert_eq!(mention_name(agent_name_of("eclaireur")), "eclaireur");
        assert_eq!(mention_name(agent_name_of("  @eclaireur  ")), "eclaireur");
        // Two `@` is a typo and must be refused rather than repaired, which is
        // why `agent_name_of` strips exactly one -- so this one is empty by
        // design, and the refusal carries the roster.
        assert_eq!(mention_name(agent_name_of("@@eclaireur")), "");
    }

    #[test]
    fn a_task_line_says_who_asked_and_who_owes() {
        let line = render_conversation_task(&conv_task(
            7,
            store::TASK_STATUS_OPEN,
            Some("rustacean"),
            "cargo test",
        ));
        assert!(line.starts_with("[ ] 7 "), "{line}");
        assert!(line.contains("-> rustacean"), "{line}");
        // Who asked is a different question from who owes, and a list that
        // answers only the second cannot be audited.
        assert!(line.contains("asked by lawrence"), "{line}");
        assert!(line.contains("check: cargo test"), "{line}");
    }

    #[test]
    fn a_task_without_a_check_or_an_owner_still_renders() {
        let line = render_conversation_task(&conv_task(1, store::TASK_STATUS_OPEN, None, ""));
        assert!(!line.contains("check:"), "{line}");
        assert!(!line.contains("->"), "{line}");
    }

    #[test]
    fn status_shows_in_the_mark() {
        let proven = render_conversation_task(&conv_task(2, store::TASK_STATUS_PROVEN, None, ""));
        assert!(proven.starts_with("[x] "), "{proven}");
        let dropped =
            render_conversation_task(&conv_task(3, store::TASK_STATUS_ABANDONED, None, ""));
        assert!(dropped.starts_with("[-] "), "{dropped}");
    }

    #[test]
    fn a_planner_steps_context_is_indented_under_its_title() {
        let mut task = conv_task(4, store::TASK_STATUS_OPEN, Some("rustacean"), "cargo build");
        task.details = Some("Create /workspace/app/src/lib.rs\nAdd parse_csv()".to_string());
        let rendered = render_conversation_task(&task);
        let rows: Vec<&str> = rendered.lines().collect();
        assert_eq!(rows.len(), 3, "{rendered}");
        // Indented, so a four-line entry is still scannable as one.
        assert!(rows[1].starts_with("    Create "), "{rendered}");
        assert!(rows[2].starts_with("    Add parse_csv"), "{rendered}");
    }

    #[test]
    fn an_assignee_written_as_a_mention_is_the_same_assignee() {
        // Every other instruction this agent has teaches that addressing
        // somebody is written `@name`, so `assign_to: "@alex"` is the model
        // being consistent, not inventing. Seen in the first hour the check
        // was live, 2026-10-06.
        assert_eq!(agent_name_of("@alex"), "alex");
        assert_eq!(agent_name_of("  @rustacean "), "rustacean");
        assert_eq!(agent_name_of("rustacean"), "rustacean");
        // Only the leading one: a name is not a place to hide an address.
        assert_eq!(agent_name_of("@@alex"), "@alex");
    }

    #[test]
    fn an_agent_that_can_delegate_does_not_report_a_failure() {
        let summary = "Original objective (unchanged): write the file".to_string();

        // alex is handed the user's objective and judged on completing it,
        // which it never can — creating a task, assigning it or answering are
        // all complete answers for it. "alex could not complete the task",
        // attributed to alex and then handed to the planner as a problem to
        // plan around, is a category error. 2026-10-07.
        assert_eq!(turn_outcome(true, summary.clone()), summary);

        // A read-only worker asked to implement something has genuinely
        // failed, and the orchestrator must route around it.
        assert!(
            turn_outcome(false, summary.clone()).starts_with("AGENT_FAILED:"),
            "a worker that cannot do the work still fails"
        );
    }

    #[test]
    fn an_agent_is_told_what_it_owes_before_it_is_shown_the_list() {
        let mine = conv_task(1, store::TASK_STATUS_OPEN, Some("rustacean"), "cargo test");
        let theirs = conv_task(2, store::TASK_STATUS_OPEN, Some("pythoner"), "");
        let done = conv_task(3, store::TASK_STATUS_PROVEN, Some("rustacean"), "");

        let block = render_conversation_tasks(&[mine, theirs, done], &[1, 2], "rustacean", false);

        // The instruction comes first. A list of facts beside an objective
        // reads as decoration, and workers ignored it — 2026-10-07.
        assert!(block.starts_with(CONVERSATION_TASKS_HEADER), "{block}");
        assert!(block.contains("Port the parser"), "{block}");
        // The check is named as what finishes it, and as something the daemon
        // runs rather than something to remember.
        assert!(block.contains("Done when this passes"), "{block}");
        assert!(block.contains("cargo test"), "{block}");

        // Another agent's task and an already-proven one are context, not
        // instruction: they appear below, under the second heading.
        let (instruction, context) = block.split_once(CONVERSATION_TASKS_HEADER_IDLE).unwrap();
        assert!(!instruction.contains("[x]"), "{block}");
        assert!(context.contains("[x] 3"), "{block}");
        assert!(context.contains("2 "), "{block}");
    }

    #[test]
    fn a_task_that_waits_is_not_asked_for_now() {
        // 67, 2026-10-19: three chained tasks for command, all three listed as
        // "do this, now", all three done in one turn.
        let first = conv_task(1, store::TASK_STATUS_OPEN, Some("command"), "");
        let mut second = conv_task(2, store::TASK_STATUS_OPEN, Some("command"), "");
        second.title = "Sort raw.txt into sorted.txt".to_string();

        let block = render_conversation_tasks(&[first, second], &[1], "command", false);
        let (instruction, context) = block.split_once(CONVERSATION_TASKS_HEADER_IDLE).unwrap();
        assert!(instruction.contains("Port the parser"), "{block}");
        assert!(!instruction.contains("Sort raw.txt"), "{block}");
        // Still visible, so it is not redone by somebody else, but as later.
        assert!(context.contains("Sort raw.txt"), "{block}");
        assert!(context.contains("<- yours, later"), "{block}");
    }

    #[test]
    fn a_tool_check_is_shown_as_what_finishes_the_task() {
        let mut task = conv_task(1, store::TASK_STATUS_OPEN, Some("command"), "");
        task.check_tool = Some("read_file".to_string());
        task.check_args = Some(r#"{"path":"/workspace/pipe/sum.txt"}"#.to_string());
        task.expected_output = Some("96".to_string());

        let block = render_conversation_tasks(std::slice::from_ref(&task), &[1], "command", false);
        assert!(block.contains("Done when this passes"), "{block}");
        assert!(block.contains("read_file"), "{block}");
        assert!(block.contains("/workspace/pipe/sum.txt"), "{block}");
        assert!(block.contains("\"96\""), "{block}");
        // The line in the list says the same thing.
        assert!(render_conversation_task(&task).contains("| check: read_file"));
    }

    #[test]
    fn an_agent_with_nothing_to_do_gets_the_list_alone() {
        let theirs = conv_task(2, store::TASK_STATUS_OPEN, Some("pythoner"), "");
        let block =
            render_conversation_tasks(std::slice::from_ref(&theirs), &[2], "rustacean", false);
        assert!(block.starts_with(CONVERSATION_TASKS_HEADER_IDLE), "{block}");
        assert!(!block.contains("asked to do"), "{block}");

        // An orchestrator is told it can act on the list; a worker is not,
        // because it does not hold the tool.
        let host = render_conversation_tasks(std::slice::from_ref(&theirs), &[2], "alex", true);
        assert!(host.contains("`conversation_task`"), "{host}");
    }

    #[test]
    fn the_conversation_block_replaces_itself_rather_than_stacking() {
        let task = conv_task(1, store::TASK_STATUS_OPEN, Some("alex"), "");
        let mut messages = vec![llm::ChatMessage::new("user", "do the thing")];
        append_conversation_tasks(
            &mut messages,
            std::slice::from_ref(&task),
            &[1],
            "alex",
            true,
        );
        append_conversation_tasks(
            &mut messages,
            std::slice::from_ref(&task),
            &[1],
            "alex",
            true,
        );
        let blocks = messages
            .iter()
            .filter(|m| {
                m.content.starts_with(CONVERSATION_TASKS_HEADER)
                    || m.content.starts_with(CONVERSATION_TASKS_HEADER_IDLE)
            })
            .count();
        // Both openings have to be recognised: an agent that gains or loses
        // work between two turns would otherwise keep the stale copy.
        assert_eq!(blocks, 1, "{messages:?}");

        let mut empty = vec![llm::ChatMessage::new("user", "do the thing")];
        append_conversation_tasks(&mut empty, &[], &[], "alex", true);
        assert_eq!(empty.len(), 1);
    }
}
