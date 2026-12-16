//! A user message's rounds: mentions, the gate, hand-offs, the turn runner and its event bus.

use crate::*;

/// Simple (non-agent) chat: append system + user messages, compact, and call LLM.
/// Scope the plain-chat path the way the agent loops are scoped.
///
/// This is where the remaining `unattributed` records came from once the
/// planner was wrapped: 41% of the first records of the 2026-09-25 run, all
/// on the chat model, in two shapes — a bare system+user pair and a full
/// history. An `agent` of `None` is the honest answer for the branch that
/// has no agent linked, not a lost attribution.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn simple_chat(
    backend: &impl LlmProvider,
    model: &str,
    history: Vec<llm::ChatMessage>,
    system_prompt: &str,
    user_content: &str,
    conversation_id: i64,
    agent: Option<&str>,
    budget: &mut Budget,
) -> (String, Option<LlmTiming>) {
    llm::metrics::with_conversation(
        conversation_id,
        llm::metrics::with_agent(
            agent.unwrap_or("unattributed"),
            Box::pin(simple_chat_inner(
                backend,
                model,
                history,
                system_prompt,
                user_content,
                conversation_id,
                budget,
            )),
        ),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn simple_chat_inner(
    backend: &impl LlmProvider,
    model: &str,
    mut history: Vec<llm::ChatMessage>,
    system_prompt: &str,
    user_content: &str,
    conversation_id: i64,
    budget: &mut Budget,
) -> (String, Option<LlmTiming>) {
    if budget.cancelled() {
        return (format!("Error: {TURN_CANCELLED_MESSAGE}"), None);
    }
    if !budget.use_llm_step() {
        warn!(conversation_id, "simple_chat: budget exhausted");
        return ("Error: LLM step budget exhausted".to_string(), None);
    }

    history.push(llm::ChatMessage::new("system", system_prompt));
    history.push(llm::ChatMessage::new("user", user_content));

    let (compacted, _num_ctx) = compact_conversation(backend, history, model).await;

    let context_bytes: usize = compacted.iter().map(|m| m.content.len()).sum();
    info!(
        conversation_id,
        context_bytes, "orchestrator: sending simple chat"
    );

    tokio::select! {
        result = backend.chat(
            model,
            compacted,
            Some(AGENT_DIRECT_CONVERSATION_NUM_PREDICT_CAP),
            Some(false),
        ) => match result {
            Ok((reply, timing)) => (reply, Some(timing)),
            Err(e) => (format!("Error: {e}"), None),
        },
        _ = budget.cancelled_now() => (format!("Error: {TURN_CANCELLED_MESSAGE}"), None),
    }
}

/// Unwrap a spawned `chat_internal` result, turning a task panic into a 500
/// The conversation's event bus, created on first use.
///
/// The bus outlives a single turn on purpose. It used to be created inside
/// `/chat` and dropped when the turn ended, so a client could only receive
/// events by subscribing at the exact moment it sent — an editor holding a
/// panel open between turns got an immediately-closed stream, and a proactive
/// message would have had nowhere to go.
pub fn event_bus(state: &Engine, conversation_id: i64) -> broadcast::Sender<ChatStreamEvent> {
    let mut buses = state.event_buses.lock().unwrap();
    buses
        .entry(conversation_id)
        .or_insert_with(|| broadcast::channel::<ChatStreamEvent>(64).0)
        .clone()
}

/// Drop a bus nobody is listening to.
///
/// Called when a turn ends: keeping one channel per conversation ever created
/// would grow without bound, but a bus with subscribers must survive — that is
/// the whole point of making it persistent.
pub fn release_event_bus(state: &Engine, conversation_id: i64) {
    let mut buses = state.event_buses.lock().unwrap();
    if let Some(tx) = buses.get(&conversation_id)
        && tx.receiver_count() == 0
    {
        buses.remove(&conversation_id);
    }
}

// ---------------------------------------------------------------------------
// Non-blocking posting and the conversation turn runner
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Direct inference: no conversation, no memory
// ---------------------------------------------------------------------------

/// Store a user message, resolving its `@mentions` first.
///
/// Shared by `POST /conversations/:id/messages` and `POST /chat`: both put a
/// message into a conversation, and the only difference is whether the caller
/// then waits. Returns the stored id, and the agents a mention pulled in.
pub async fn post_message_inner(
    state: &Engine,
    conversation_id: i64,
    content: &str,
) -> Result<(i64, Vec<String>), (StatusCode, String)> {
    if content.trim().is_empty() {
        return Err((StatusCode::BAD_REQUEST, "Empty message".into()));
    }
    match state.db.get_conversation(conversation_id).await {
        Ok(Some(_)) => {}
        Ok(None) => {
            return Err((
                StatusCode::NOT_FOUND,
                format!("Conversation {conversation_id} not found"),
            ));
        }
        Err(e) => {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Database error: {e}"),
            ));
        }
    }

    // `@name` addresses one agent. Resolving here rather than in the runner
    // means an agent named in a message is in the conversation by the time the
    // runner looks, which is what "add it if absent" has to mean.
    let agents = state.db.list_agents().await.unwrap_or_default();

    // Refuse before the message is stored. A disabled agent cannot answer, so
    // addressing one is a request that cannot be served -- say so instead of
    // serving a different, smaller request without mentioning it. The whole
    // message is refused even when it also names an enabled agent: who does
    // the work was stated explicitly, and honouring half of that silently is
    // the same bug one mention further along.
    let off = mentions_disabled(content, &agents);
    if !off.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "agent{} {} {} disabled and cannot answer. \
                 `alex agent list` shows which are on; \
                 PATCH /agents/<id> {{\"enabled\":true}} turns one back on.",
                if off.len() > 1 { "s" } else { "" },
                off.join(", "),
                if off.len() > 1 { "are" } else { "is" },
            ),
        ));
    }

    let mentions = parse_mentions(content, &agents);
    let mut invited: Vec<String> = Vec::new();
    if !mentions.is_empty() {
        let mut participants = state
            .db
            .conversation_agents(conversation_id)
            .await
            .unwrap_or_default();
        let mut changed = false;
        for agent_id in &mentions {
            if !participants.contains(agent_id) {
                participants.push(*agent_id);
                changed = true;
                if let Some(agent) = agents.iter().find(|a| a.id == *agent_id) {
                    invited.push(agent.name.clone());
                }
            }
        }
        if changed
            && let Err(e) = state
                .db
                .set_conversation_agents(conversation_id, &participants)
                .await
        {
            warn!(conversation_id, error = %e, "cannot invite mentioned agents");
        }
    }
    let metadata =
        (!mentions.is_empty()).then(|| serde_json::json!({ "mentions": mentions }).to_string());

    answer_pending_human_question(&state.db, conversation_id, content).await;
    let message_id = state
        .db
        .insert_message_full(
            conversation_id,
            "local",
            "user",
            content,
            metadata.as_deref(),
            None,
        )
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Database error: {e}"),
            )
        })?;
    let _ = state.db.touch_conversation(conversation_id).await;

    // Echo the stored message on the bus so every watcher -- including other
    // devices on the same conversation -- sees it immediately.
    let bus = event_bus(state, conversation_id);
    let _ = bus.send(ChatStreamEvent::Message {
        id: message_id,
        conversation_id,
        role: "user".to_string(),
        content: content.to_string(),
        agent: None,
    });
    release_event_bus(state, conversation_id);

    Ok((message_id, invited))
}

/// Start a runner for this conversation unless one is already going.
///
/// Returns whether *this* call started it. The registry is the whole of the
/// mutual exclusion, and it is a plain `HashSet` behind a sync `Mutex` held
/// only across the insert -- an async lock here would be a lock held across an
/// inference, which is exactly what must not happen.
pub fn start_turn_runner(
    state: &Engine,
    conversation_id: i64,
) -> Option<(bool, Arc<tokio::sync::Notify>)> {
    // The single place a turn begins, so the single place draining refuses one.
    // `Option` rather than a bool the callers may ignore: each of the three has
    // to say what it does with a refusal, and one of them is a stream that
    // cannot return a status code.
    if is_draining(state) {
        info!(
            conversation_id,
            "refusing a new turn: alexd is draining for shutdown"
        );
        return None;
    }
    let done = {
        let mut turns = match state.turns.lock() {
            Ok(t) => t,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(existing) = turns.get(&conversation_id) {
            // A runner is already going; this message joins its next pass, and
            // a waiter waits for that one to finish.
            return Some((false, Arc::clone(existing)));
        }
        let done = Arc::new(tokio::sync::Notify::new());
        turns.insert(conversation_id, Arc::clone(&done));
        let mut cancellations = turn_cancellations()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        cancellations.insert(conversation_id, Arc::new(TurnCancellation::new()));
        done
    };

    let state = state.clone();
    let signal = Arc::clone(&done);
    tokio::spawn(async move {
        run_conversation_turns(state.clone(), conversation_id).await;
        {
            let mut turns = match state.turns.lock() {
                Ok(t) => t,
                Err(poisoned) => poisoned.into_inner(),
            };
            turns.remove(&conversation_id);
        }
        turn_cancellations()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&conversation_id);
        // After the registry entry is gone, so a waiter that wakes here cannot
        // see a finished turn still marked as running.
        signal.notify_waiters();
    });
    Some((true, done))
}

/// Whether a mention names the human rather than an agent.
///
/// The human this daemon answers to, under both labels it appears with: the
/// deployment's handle (`ALEXD_HUMAN`) in conversations they start, and the
/// moulinette's for the exercises.
pub(crate) fn names_the_human(name: &str) -> bool {
    name.eq_ignore_ascii_case(&store::human_handle()) || name.eq_ignore_ascii_case("humain")
}

/// The `@names` in a reply that designate nobody.
///
/// An agent that addresses a name nobody answers to burns a whole round: the
/// turn is scoped to a recipient that does not exist, the runner finds nothing
/// unread for anyone, and the conversation ends on a question asked of thin
/// air. Observed on 2026-10-06 with alex naming agents that were never in the
/// roster.
///
/// Returns the names as written, so the correction can quote them back. Case is
/// ignored for matching but the original spelling is what the agent will
/// recognise as its own.
pub(crate) fn unknown_mentions(content: &str, agents: &[store::Agent]) -> Vec<String> {
    let mut unknown = Vec::new();
    for raw in content.split_whitespace() {
        let Some(name) = raw.strip_prefix('@') else {
            continue;
        };
        // Same rule as `parse_mentions`, through the same function: the two
        // must agree on where a name ends, or one would resolve what the other
        // reports as unknown.
        let name = mention_name(name);
        if name.is_empty() {
            continue;
        }
        let known = agents
            .iter()
            .any(|a| a.enabled && a.name.eq_ignore_ascii_case(name))
            || names_the_human(name);
        if !known
            && !unknown
                .iter()
                .any(|u: &String| u.eq_ignore_ascii_case(name))
        {
            unknown.push(name.to_string());
        }
    }
    unknown
}

/// What to say to an agent that addressed nobody.
///
/// Names the roster rather than only the mistake: a correction that says a name
/// is wrong without saying which are right leaves the agent to guess again, and
/// guessing is how it got here.
pub(crate) fn unknown_mention_nudge(
    unknown: &[String],
    agents: &[store::Agent],
    tools: &[Tool],
) -> String {
    // `@finish_task` is not a misaddressed message, it is a tool named instead
    // of called — seen on 2026-10-06, first time this guard fired. Answering it
    // with the roster would be telling a model that meant to act to go and
    // address somebody, which is the opposite of what it owes.
    let (as_tool, as_name): (Vec<&String>, Vec<&String>) = unknown.iter().partition(|n| {
        tools
            .iter()
            .any(|t| t.function.name.eq_ignore_ascii_case(n))
    });
    let mut parts = Vec::new();
    if !as_tool.is_empty() {
        let named = as_tool
            .iter()
            .map(|n| format!("@{n}"))
            .collect::<Vec<_>>()
            .join(", ");
        parts.push(format!(
            "{named} is a tool, not somebody to address. Call it instead of naming it."
        ));
    }
    if !as_name.is_empty() {
        let named = as_name
            .iter()
            .map(|n| format!("@{n}"))
            .collect::<Vec<_>>()
            .join(", ");
        let roster = agents
            .iter()
            .filter(|a| a.enabled)
            .map(|a| a.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let human = store::human_handle();
        parts.push(format!(
            "{named} is nobody in this conversation, so that message would reach no one. \
             The agents that exist are: {roster}. The human is {human}. \
             Address somebody who exists — or nobody at all, if the answer is yours to give."
        ));
    }
    parts.join(" ")
}

/// The agent name in a `@token`: everything up to the first character a name
/// cannot contain.
///
/// Trailing punctuation belongs to the sentence — "@literary, tu en penses
/// quoi ?" names `literary`. So does an apostrophe in the middle: `@command's
/// output` was read as an agent called `command's`, matched nothing, and the
/// mention was lost without a word. Seen on 2026-10-06 only because the
/// unknown-mention guard printed the name it had failed to resolve; before
/// that, a possessive mention simply never reached anyone.
pub(crate) fn mention_name(raw: &str) -> &str {
    let end = raw
        .find(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .unwrap_or(raw.len());
    &raw[..end]
}

/// Agent ids named with `@` in a message.
///
/// A mention scopes a turn to the agents it names: the point of writing
/// `@literary` is to ask one agent and not have the other three answer too.
/// Matching is case-insensitive and on whole names, so `@commander` never
/// resolves to `command`.
/// The `@mention`s that name an agent which exists but is switched off.
///
/// `parse_mentions` requires `enabled` and so drops them silently. That is the
/// right answer for a reply written by a model -- an agent that names a
/// retired colleague must not fail the turn -- and the wrong one for a message
/// a person sent, where the mention *was* the request. Dropped, it left
/// `POST /chat` to run a round nobody was addressed in and answer 200 with an
/// empty body, which reads exactly like a model that chose to say nothing.
///
/// Measured 2026-10-10: `@bibliothecaire` (enabled = 0) came back empty in
/// 13s with nothing in the log and nothing in the history to explain it.
pub(crate) fn mentions_disabled(content: &str, agents: &[store::Agent]) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for raw in content.split_whitespace() {
        let Some(name) = raw.strip_prefix('@') else {
            continue;
        };
        let name = mention_name(name);
        if name.is_empty() {
            continue;
        }
        if let Some(agent) = agents
            .iter()
            .find(|a| !a.enabled && a.name.eq_ignore_ascii_case(name))
            && !found.contains(&agent.name)
        {
            found.push(agent.name.clone());
        }
    }
    found
}

pub(crate) fn parse_mentions(content: &str, agents: &[store::Agent]) -> Vec<i64> {
    let mut found = Vec::new();
    for raw in content.split_whitespace() {
        let Some(name) = raw.strip_prefix('@') else {
            continue;
        };
        let name = mention_name(name);
        if name.is_empty() {
            continue;
        }
        if let Some(agent) = agents
            .iter()
            .find(|a| a.enabled && a.name.eq_ignore_ascii_case(name))
            && !found.contains(&agent.id)
        {
            found.push(agent.id);
        }
    }
    found
}

/// `content` with the `@` taken off every mention of a known agent.
///
/// The same rule as [`parse_mentions`] -- a whitespace-separated token that
/// starts with `@` and names an enabled agent -- so it strips exactly what
/// would route, and nothing else: `git@server.lan` in a command is not a
/// mention and keeps its `@`.
pub(crate) fn without_mentions(content: &str, agents: &[store::Agent]) -> String {
    let mut out = String::with_capacity(content.len());
    let mut at_token_start = true;
    for (i, c) in content.char_indices() {
        if c == '@' && at_token_start {
            let rest = &content[i + c.len_utf8()..];
            let token = rest.split(char::is_whitespace).next().unwrap_or("");
            let name = mention_name(token);
            if !name.is_empty()
                && agents
                    .iter()
                    .any(|a| a.enabled && a.name.eq_ignore_ascii_case(name))
            {
                at_token_start = false;
                continue;
            }
        }
        at_token_start = c.is_whitespace();
        out.push(c);
    }
    out
}

/// A reply that names several agents, handed to the planner instead.
///
/// Wanting two agents is a plan, and the plan is the planner's. The reply used
/// to get one corrective inference and then, when that named two again, end
/// the turn on "I could not produce a delegation naming a single agent" --
/// after which nobody worked at all. Exercise 14 on 2026-10-16: two mentions,
/// a retry with two mentions, and `spec.md` never written.
///
/// The body is kept, so the planner reads what was meant, but its `@`s are
/// removed so it routes to nobody else. The planner is found by its completion
/// rule rather than its name, and `None` when there is none or it is the one
/// speaking: forwarding the planner to itself would only loop.
pub(crate) fn forward_to_planner(
    reply: &str,
    agents: &[store::Agent],
    speaker: Option<&str>,
) -> Option<String> {
    let planner = agents.iter().find(|a| {
        a.enabled
            && a.completion_rule == store::CompletionRule::MustPlanOrAsk
            && !speaker.is_some_and(|s| a.name.eq_ignore_ascii_case(s))
    })?;
    Some(format!(
        "@{} {}",
        planner.name,
        without_mentions(reply, agents).trim()
    ))
}

/// The agents an assistant reply names, seating any that are absent.
///
/// The invitation happens here, before the reply is stored, for the same
/// reason it happens in `post_message_inner` for a human message: by the time
/// the runner collects the next round, a named agent has to already be a
/// participant, or being named would mean nothing to it.
///
/// The author is dropped from the list. A model that opens with its own name
/// is common, and left in it would make the reply look addressed to the one
/// reader that never reads it.
#[doc(hidden)]
pub async fn mentions_written_in_for_test(
    state: &Engine,
    conversation_id: i64,
    reply: &str,
    author: Option<i64>,
) -> Vec<i64> {
    mentions_written_in(state, conversation_id, reply, author).await
}

pub(crate) async fn mentions_written_in(
    state: &Engine,
    conversation_id: i64,
    reply: &str,
    author: Option<i64>,
) -> Vec<i64> {
    let agents = state.db.list_agents().await.unwrap_or_default();
    let named: Vec<i64> = parse_mentions(reply, &agents)
        .into_iter()
        .filter(|id| Some(*id) != author)
        .collect();
    if named.is_empty() {
        return named;
    }
    let mut participants = state
        .db
        .conversation_agents(conversation_id)
        .await
        .unwrap_or_default();
    let mut changed = false;
    for id in &named {
        if !participants.contains(id) {
            participants.push(*id);
            changed = true;
        }
    }
    if changed
        && let Err(e) = state
            .db
            .set_conversation_agents(conversation_id, &participants)
            .await
    {
        warn!(conversation_id, error = %e, "cannot seat an agent named by another");
    }
    named
}

/// The agents a message is addressed to, or `None` when it is for everyone.
pub(crate) fn mentions_of(message: &store::Message) -> Option<Vec<i64>> {
    let raw = message.metadata.as_deref()?;
    let value: serde_json::Value = serde_json::from_str(raw).ok()?;
    let list = value.get("mentions")?.as_array()?;
    let ids: Vec<i64> = list.iter().filter_map(|v| v.as_i64()).collect();
    (!ids.is_empty()).then_some(ids)
}

pub(crate) fn latest_mentions(unread: &[store::Message]) -> Option<Vec<i64>> {
    unread.last().and_then(mentions_of)
}

/// Whether `agent_id` owes an answer to anything in `unread`.
///
/// An addressed message is for its recipients only — including the replies it
/// produces, which carry the same list, so a scoped turn stays scoped instead
/// of broadcasting at round two.
///
/// An *unaddressed* one used to be for everyone, and that is how a worker
/// seated once by a mention kept answering every message afterwards: once in
/// the room, it woke on anything that named nobody. Now only an agent whose
/// job is to decide who speaks answers unprompted — alex, and whoever holds
/// the conversation's task list. A worker speaks when it is named, or when a
/// task is waiting for it.
pub(crate) fn is_addressed_to(
    unread: &[store::Message],
    agent_id: i64,
    may_speak_unprompted: bool,
) -> bool {
    // An explicit mention anywhere in the unread run is a wake, and a later
    // message that addresses nobody does not cancel it.
    //
    // `wake_assignee` writes that mention mid-turn, and the speaker's own reply
    // lands after it. On 2026-10-10 lawrence created two tasks for command,
    // chained them, and closed with "I stop here; the agents run their checks"
    // — a sentence addressed to nobody, and the newest message. command was
    // therefore never addressed, the conveyor never started, and
    // 59_lawrence_chains_tasks failed with chain.txt absent. 0.32.6 fixed the
    // one case it had seen by unioning the woken planner into the reply's
    // mentions; every other `wake_assignee` call was still shadowed.
    if unread
        .iter()
        .filter_map(mentions_of)
        .any(|ids| ids.contains(&agent_id))
    {
        return true;
    }
    // Otherwise the newest unread message defines this turn's scope. Reading
    // *any* unread row as a wake is what made an old broadcast keep waking
    // every participant even when the user subsequently wrote `@rustacean`:
    // command could then run alongside the explicitly addressed agent. That
    // stays fixed, because an unaddressed message carries no mentions and so
    // wakes nobody through the branch above.
    match latest_mentions(unread) {
        Some(_) => false,
        None => may_speak_unprompted,
    }
}

/// Whether this agent answers a message that names nobody.
///
/// The host does, because an unaddressed request is exactly what it is for.
/// So does whoever manages the conversation's tasks: deciding what happens
/// next is the job, and waiting to be asked would mean nothing ever starts.
///
/// Every other agent waits to be named or to be given a task. Identified by
/// the tool rather than by name, so seating a second orchestrator is a row and
/// not a patch — and an empty tool set is not the test, because `writer`,
/// `literary` and `companion` have one too and are not orchestrators.
///
/// Unless it is the only one in the room. Waiting to be named means waiting
/// for somebody to name you, and in a conversation seated with one agent
/// there is nobody left to do it: the message arrives, nobody is addressed,
/// nobody may speak unprompted, and the turn ends in silence. On 2026-10-13
/// the four exercises that seat a single agent failed in two tenths of a
/// second with "no assistant reply" — not a timeout, not a refusal, nothing
/// written at all. It is the same reasoning `gate_round` already applies when
/// it lets a lone participant through: there is nobody to defer to.
pub(crate) fn may_speak_unprompted(
    agent_id: i64,
    alex_id: i64,
    tools: &[store::AgentTool],
    alone: bool,
) -> bool {
    alone || agent_id == alex_id || tools.contains(&store::AgentTool::ConversationTask)
}

/// Who a reply is addressed to: what the turn arrived with, plus whoever the
/// reply names or just woke -- never its own author.
///
/// The author used to be carried. It never reads its own message, so that
/// looked free, but the next reply inherits the list: on 2026-10-20 (67,
/// conversation 17012) command answered a task addressed to it, its reply was
/// stored as `mentions:[command]`, lawrence's closing summary inherited that,
/// and command was woken by a summary that never named it -- three more
/// replies and an alex turn after the work was done. `written` was already
/// filtered by `mentions_written_in`; the carried half was not.
pub(crate) fn reply_mentions(
    carried: &[i64],
    added: impl IntoIterator<Item = i64>,
    author: Option<i64>,
) -> Vec<i64> {
    let mut mentions: Vec<i64> = Vec::new();
    for id in carried.iter().copied().chain(added) {
        if Some(id) != author && !mentions.contains(&id) {
            mentions.push(id);
        }
    }
    mentions
}

/// Whether this agent has anything useful to add.
///
/// Answers `true` on any doubt — a failed or unparseable gate must not silence
/// an agent. The cost of a wrong `true` is one redundant reply; the cost of a
/// wrong `false` is a question nobody answers.
pub(crate) async fn agent_wants_to_answer(
    state: &Engine,
    conversation_id: i64,
    agent: &store::Agent,
    message: &str,
    tx: &EventTx,
) -> bool {
    let name = agent.name.clone();
    llm::metrics::with_conversation(
        conversation_id,
        llm::metrics::with_agent(
            &name,
            Box::pin(agent_wants_to_answer_inner(
                state,
                conversation_id,
                agent,
                message,
                tx,
            )),
        ),
    )
    .await
}

pub(crate) async fn agent_wants_to_answer_inner(
    state: &Engine,
    conversation_id: i64,
    agent: &store::Agent,
    message: &str,
    tx: &EventTx,
) -> bool {
    let role = match agent.summary.trim() {
        "" => "conversation agent",
        summary => summary,
    };
    let tools = tools_for_agent(agent)
        .iter()
        .map(|t| t.function.name.clone())
        .collect::<Vec<_>>()
        .join(", ");
    let tools = if tools.is_empty() {
        "none".to_string()
    } else {
        tools
    };

    let messages = vec![
        llm::ChatMessage::new(
            "system",
            "Decide whether an agent should answer a message. Reply ONLY YES or NO.
             YES if this agent's role and tools can add something useful.
             NO if another agent is clearly better suited or the message asks for nothing.",
        ),
        llm::ChatMessage::new(
            "user",
            &format!(
                "Agent: {}\nRole: {role}\nTools: {tools}\n\nMessage:\n{message}\n\nShould this agent answer?",
                agent.name
            ),
        ),
    ];

    let options = llm::api::ChatOptions {
        num_ctx: Some(2048),
        num_gpu: Some(999),
        num_predict: Some(8),
    };
    let cancellation = turn_cancellations()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&conversation_id)
        .cloned()
        .unwrap_or_else(|| Arc::new(TurnCancellation::new()));
    let result = tokio::select! {
        result = state.ollama.chat(GATE_MODEL, messages, Some(options), Some(false)) => Some(result),
        _ = cancellation.cancelled_now() => None,
    };
    match result {
        None => false,
        Some(Ok((answer, _))) => {
            let says_no = answer.trim().to_lowercase().starts_with("non")
                || answer.trim().to_lowercase().starts_with("no");
            if says_no {
                info!(agent = %agent.name, "gate: passing this round");
                emit(
                    tx,
                    ChatStreamEvent::Passed {
                        agent: agent.name.clone(),
                    },
                );
            }
            !says_no
        }
        Some(Err(e)) => {
            // Silence is the expensive mistake: a failed gate must not be the
            // reason a question goes unanswered.
            warn!(agent = %agent.name, error = %e, "gate failed, answering anyway");
            true
        }
    }
}

/// The `alex` agent's id, which is the conversation's own voice.
///
/// `0` used to stand for it, from before an agent existed for the role. v20
/// rewrote the history onto the real id; this resolves the last places that
/// still needed a value when no participant is named. `0` survives only as the
/// answer when the row is somehow missing, which keeps a broken database
/// answering rather than panicking.
pub(crate) async fn alex_agent_id(state: &Engine) -> i64 {
    state
        .db
        .get_agent_by_name("alex")
        .await
        .ok()
        .flatten()
        .map(|a| a.id)
        .unwrap_or(0)
}

/// An agent's name for display, falling back to the conversation's own voice.
pub fn display_name(agent_names: &HashMap<i64, String>, cursor_agent: i64) -> String {
    if cursor_agent == 0 {
        return "alex".to_string();
    }
    agent_names
        .get(&cursor_agent)
        .cloned()
        .unwrap_or_else(|| format!("agent{cursor_agent}"))
}

/// One participant's share of a round: who it is, what it has not read, and how
/// far it had read before the round started.
pub(crate) struct RoundWork {
    pub(crate) agent_id: Option<i64>,
    pub(crate) cursor_agent: i64,
    pub(crate) read_through: i64,
    pub(crate) last_unread_id: i64,
    pub(crate) content: String,
    /// Inherited from the messages being answered, so the reply stays addressed
    /// to the same agents.
    pub(crate) mentions: Option<Vec<i64>>,
    /// This agent was named with `@`. Being addressed *is* the answer to "do
    /// you have something to say", so the gate is skipped.
    pub(crate) addressed: bool,
    /// A human is waiting on one of these messages. `others_had_a_turn` used to
    /// stand in for this and no longer can: workers stopped entering the round
    /// for a message that names nobody, so it is false for exactly the case
    /// alex exists to serve.
    pub(crate) user_waiting: bool,
}

/// Answer a conversation's unread messages until nobody has any left.
///
/// Two nested bounds. The outer loop drains messages the user posted -- that is
/// what makes posting mid-inference work, since anything that arrived during a
/// turn is unread when it ends. The inner loop runs at most
/// [`max_agent_rounds`] waves of agent activity, because an agent's reply is
/// unread to every other agent and would otherwise open the next wave for ever.
pub(crate) async fn run_conversation_turns(state: Engine, conversation_id: i64) {
    // Names are needed to say *who* is thinking, and the roster changes far
    // less often than a round does.
    let agent_names: HashMap<i64, String> = state
        .db
        .list_agents()
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|a| (a.id, a.name))
        .collect();
    loop {
        if turn_is_cancelled(conversation_id) {
            info!(conversation_id, "runner: cancellation is terminal");
            return;
        }
        let mut spoke_at_all = false;

        let alex = alex_agent_id(&state).await;
        // A conversation whose only participant is alex has nobody to defer
        // to, so the rule above would silence it completely.
        let alex_is_alone = participant_cursors(&state, conversation_id)
            .await
            .iter()
            .all(|id| *id == alex);

        // Rounds alex has bought by naming someone. A hand-off is not the
        // turn winding down, it is the turn being redirected: alex reads a
        // failure, picks an agent that can do better and says so. Spending
        // the last round on that sentence leaves the named agent seated,
        // addressed, and silent until the next thing the user types.
        //
        // Bounded separately so a turn cannot be extended for ever: each
        // hand-off grants one round, and no more than `MAX_HANDOFFS` of them.
        let mut handoffs_left = MAX_HANDOFFS;
        let mut round = 0usize;
        let mut budget = max_agent_rounds();
        while round < budget {
            round += 1;
            if turn_is_cancelled(conversation_id) {
                info!(
                    conversation_id,
                    round, "runner: stopping rounds after cancellation"
                );
                return;
            }
            let work = match collect_round_work(&state, conversation_id).await {
                Some(w) if !w.is_empty() => w,
                // Either the conversation is gone, or nobody has anything to
                // say. A silent round closes the turn early rather than
                // spending the rest of the budget on nothing.
                _ => break,
            };

            // alex is held back: what it answers to is the *absence* of the
            // others, which is not known until they have decided.
            let (alex_work, others): (Vec<_>, Vec<_>) =
                work.into_iter().partition(|w| w.cursor_agent == alex);

            // Whether anyone *could* have spoken, decided before the gate
            // runs: an empty `others` after the gate means they passed, but an
            // empty `others` before it means nobody had anything unread.
            let others_had_a_turn = !others.is_empty();
            let speaking = gate_round(&state, conversation_id, others).await;
            if turn_is_cancelled(conversation_id) {
                info!(conversation_id, round, "runner: gate cancelled");
                return;
            }
            let (phase, round_work) = if !speaking.is_empty() {
                ("participants", speaking)
            } else if alex_fills_the_hole(
                !alex_work.is_empty(),
                alex_work.iter().any(|w| w.addressed),
                alex_work.iter().any(|w| w.user_waiting),
                others_had_a_turn,
                alex_is_alone,
            ) {
                ("alex", alex_work)
            } else {
                break;
            };

            info!(
                conversation_id,
                round,
                phase,
                participants = round_work.len(),
                "runner: round"
            );
            spoke_at_all = true;
            // Where this round starts, so the hand-off test below reads what
            // the round wrote and nothing older. A failure to read it is 0,
            // which widens the window rather than closing it: a round granted
            // for nothing costs one round, a round never granted costs the
            // chain.
            let before = state
                .db
                .max_message_id(conversation_id)
                .await
                .unwrap_or_default();
            run_round(&state, conversation_id, round_work, agent_names.clone()).await;

            // A hand-off buys a round, whoever made it -- see
            // `handed_off_to_another_agent` for what counts as one. It used to
            // be alex's alone, which left an orchestrator naming a worker on
            // the last round with nobody able to answer. Still bounded by
            // `MAX_HANDOFFS`, so a pair of agents naming each other cannot
            // extend a turn for ever.
            let handed_off = handoffs_left > 0
                && handed_off_to_another_agent(&state, conversation_id, before).await;
            let (next_budget, next_handoffs) =
                budget_after_round(budget, handoffs_left, handed_off);
            if next_budget != budget {
                info!(
                    conversation_id,
                    round,
                    handoffs_left = next_handoffs,
                    "runner: alex handed off, granting a round to whoever it named"
                );
            }
            budget = next_budget;
            handoffs_left = next_handoffs;
        }

        if !spoke_at_all {
            return;
        }

        // The budget is spent. Mark every participant as having read the
        // conversation up to the last *agent* reply, so cross-talk cannot
        // survive the bound -- while anything the user said after that reply
        // stays unread and opens the next turn through the outer loop.
        let closed_at = match state.db.last_assistant_message_id(conversation_id).await {
            Ok(v) => v,
            Err(e) => {
                warn!(conversation_id, error = %e, "runner: cannot close turn");
                return;
            }
        };
        for cursor_agent in participant_cursors(&state, conversation_id).await {
            if let Err(e) = state
                .db
                .set_cursor(conversation_id, cursor_agent, closed_at)
                .await
            {
                warn!(conversation_id, cursor_agent, error = %e, "runner: cannot close cursor");
            }
        }
    }
}

/// Cursor ids for everyone taking part, falling back to the conversation itself.
///
/// `0` is the conversation's own voice: a conversation with no participant list
/// still answers, exactly as it did before agents could be listed.
/// The participants, and nobody else.
///
/// An empty list used to mean "alex answers anyway". That fallback made the
/// stored state and the behaviour disagree: a conversation could be listed as
/// having no participant, show `no agent — plain chat` in the TUI, and still be
/// answered by alex. Either alex is seated or it is not — it is seated by
/// default at creation and in every conversation by migration, and removing it
/// is a deliberate act that should mean what it says.
///
/// A database error is not an empty list, so it keeps alex: losing the read is
/// not the user having emptied the room.
/// The round budget after a round that may have handed off.
///
/// Separate from the loop so the arithmetic can be read on its own: a
/// hand-off adds a round and spends one of the allowance, anything else
/// leaves both alone, and an exhausted allowance adds nothing however many
/// times alex names someone.
pub fn budget_after_round(budget: usize, handoffs_left: usize, handed_off: bool) -> (usize, usize) {
    if handed_off && handoffs_left > 0 {
        (budget + 1, handoffs_left - 1)
    } else {
        (budget, handoffs_left)
    }
}

/// How many extra rounds a turn may buy by handing off.
///
/// Two, not one: alex can pick wrong once — the first agent it names may fail
/// the same way — and still get one more chance to redirect. Not unbounded,
/// because a pair of agents naming each other would otherwise run until the
/// conversation was cancelled.
pub(crate) const MAX_HANDOFFS: usize = 2;

/// Test hook for [`handed_off_to_another_agent`]: the tool-set rule needs a
/// database, so it cannot be exercised from a unit test.
pub async fn handed_off_for_test(state: &Engine, conversation_id: i64, since: i64) -> bool {
    handed_off_to_another_agent(state, conversation_id, since).await
}

/// Did the last word hand the work to somebody else?
///
/// Read off the stored message rather than threaded out of `run_round`:
/// `mentions_written_in` already resolved the names and wrote them into the
/// metadata, and re-parsing the prose here would be a second implementation of
/// the same rule that could disagree with the first.
///
/// **An orchestrator is any agent that holds no tools.** This asked "is it
/// alex?" while alex was the only agent whose job was to name another. It is
/// not any more: `lawrence` does exactly that and nothing else, and on
/// 2026-09-28 it wrote `@rustacean` on the last round of a turn -- rustacean
/// was seated, addressed, and never spoke, because a mention from anyone but
/// alex bought nothing. The tool set is the test that does not have to be
/// updated the next time such an agent is added: an agent that cannot run a
/// command or write a file has no way to do the work itself, so naming
/// somebody is the whole of its turn.
pub(crate) async fn handed_off_to_another_agent(
    state: &Engine,
    conversation_id: i64,
    since: i64,
) -> bool {
    // The whole run this round wrote, not its last row. `wake_assignee` writes
    // the mention mid-turn and the speaker's own reply lands after it, so the
    // last message is routinely lawrence saying "I stop here" — addressed to
    // nobody, and not a hand-off. Read that way, the first mention of a round
    // bought a round and the second did not, which is the same shadow
    // `is_addressed_to` was fixed for on 2026-10-11: one mechanism reading the
    // run and the one beside it reading the newest row.
    let Ok(messages) = state
        .db
        .assistant_messages_since(conversation_id, since)
        .await
    else {
        return false;
    };
    for message in messages {
        if !is_handoff(&message) {
            continue;
        }
        let Some(author) = message.agent_id else {
            continue;
        };
        // A question buys a round whoever asked it. The tool-set test below is
        // right for routing — only an orchestrator redirects work — and wrong
        // here: the asker has tools by definition, and it is waiting for an
        // answer that can still arrive inside this turn. Carried in the
        // metadata by `wake_assignee` rather than sniffed out of the text.
        if message
            .metadata
            .as_deref()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
            .is_some_and(|value| value.get("question").is_some())
        {
            return true;
        }
        if state
            .db
            .get_agent(author)
            .await
            .ok()
            .flatten()
            .is_some_and(|agent| agent.tools.is_empty())
        {
            return true;
        }
    }
    false
}

/// Is this message an agent naming someone else to take over?
///
/// Three ways of being not-a-hand-off, each of which reads as one on its own:
/// a message nobody authored is a human's and buys nothing, a message naming
/// nobody is just an answer, and one naming only its own author is what an
/// `@self` in quoted text looks like.
///
/// Whether the author is entitled to buy a round is not asked here -- that is
/// [`handed_off_to_another_agent`], which checks the tool set. This says only
/// that the work was passed on.
pub fn is_handoff(message: &store::Message) -> bool {
    let Some(author) = message.agent_id else {
        return false;
    };
    mentions_of(message).is_some_and(|named| named.iter().any(|id| *id != author))
}

pub(crate) async fn participant_cursors(state: &Engine, conversation_id: i64) -> Vec<i64> {
    match state.db.conversation_agents(conversation_id).await {
        Ok(ids) => {
            let mut enabled = Vec::with_capacity(ids.len());
            for id in ids {
                if state
                    .db
                    .get_agent(id)
                    .await
                    .ok()
                    .flatten()
                    .is_some_and(|a| a.enabled)
                {
                    enabled.push(id);
                }
            }
            enabled
        }
        Err(e) => {
            warn!(conversation_id, error = %e, "runner: cannot list participants");
            vec![alex_agent_id(state).await]
        }
    }
}

/// What each participant would answer, read as one snapshot.
///
/// Every agent is asked the same question about the same state before any of
/// them writes, which is what "parallel" has to mean here: an agent that
/// happened to be scheduled second must not see the first one's reply, or the
/// round quietly becomes sequential and the order of a HashMap decides who
/// replies to whom.
pub(crate) async fn collect_round_work(
    state: &Engine,
    conversation_id: i64,
) -> Option<Vec<RoundWork>> {
    match state.db.get_conversation(conversation_id).await {
        Ok(Some(_)) => {}
        Ok(None) => return None,
        Err(e) => {
            warn!(conversation_id, error = %e, "runner: cannot load conversation");
            return None;
        }
    }
    let participants = participant_cursors(state, conversation_id).await;
    let alex_id = alex_agent_id(state).await;
    // Read once: whether an agent is alone decides whether it may answer a
    // message that names nobody.
    let participant_count = participants.len();

    let mut work = Vec::new();
    for cursor_agent in participants {
        let unread = match state
            .db
            .unread_messages(conversation_id, cursor_agent)
            .await
        {
            Ok(v) => v,
            Err(e) => {
                warn!(conversation_id, cursor_agent, error = %e, "runner: cannot read unread");
                continue;
            }
        };
        let Some(last) = unread.last() else { continue };
        // A failed delegated turn is an explicit hand-off opportunity for
        // Alex. The failure metadata is addressed to Alex only, so he can
        // choose another capable agent without broadcasting the same failed
        // objective to every participant again.
        let failed_for_alex = cursor_agent == alex_id
            && unread.iter().any(|message| {
                message
                    .metadata
                    .as_deref()
                    .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
                    .and_then(|value| value.get("failed").and_then(|v| v.as_bool()))
                    .unwrap_or(false)
            });
        // An `@mention` scopes the turn: the other participants stay out of it
        // rather than all answering a question addressed to one of them. With
        // nobody named, only an orchestrator answers — or an agent a task is
        // waiting for, which is the other way work reaches somebody.
        let seated = state.db.get_agent(cursor_agent).await.ok().flatten();
        let tools = seated.map(|a| a.tools).unwrap_or_default();
        if !is_addressed_to(
            &unread,
            cursor_agent,
            // An assigned task is *not* a licence to speak. It was, and an
            // agent whose check never passes then answered every unaddressed
            // message for ever: rustacean and alex burned all six rounds of
            // 18_unit_tests passing the same list back and forth on
            // 2026-10-08. The clause was redundant too — an assignment wakes
            // its agent through the `mentions` metadata `wake_assignee`
            // writes, which fires once, when the work arrives.
            may_speak_unprompted(cursor_agent, alex_id, &tools, participant_count == 1),
        ) {
            continue;
        }
        let read_through = match state.db.get_cursor(conversation_id, cursor_agent).await {
            Ok(v) => v,
            Err(e) => {
                warn!(conversation_id, cursor_agent, error = %e, "runner: cannot read cursor");
                continue;
            }
        };
        work.push(RoundWork {
            // `0` is the conversation itself and not a real agent row, so it
            // resolves back to whatever the conversation carries.
            // Every cursor now belongs to a real agent, alex included.
            agent_id: Some(cursor_agent),
            cursor_agent,
            read_through,
            last_unread_id: last.id,
            // Several messages in a row are one turn, not several: the user
            // typing three lines while the model was busy meant them together.
            content: unread
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n"),
            // Carried onto the reply so a scoped turn stays scoped: without it
            // round two broadcasts and every participant answers after all.
            mentions: latest_mentions(&unread),
            addressed: latest_mentions(&unread).is_some_and(|ids| ids.contains(&cursor_agent))
                || failed_for_alex,
            user_waiting: unread.iter().any(|m| m.role == "user"),
        });
    }
    Some(work)
}

/// Whether alex speaks this round, given that no other participant did.
///
/// This is the hole alex exists to fill: a question that would otherwise get
/// no reply at all. The subtlety is that "no other participant spoke" covers
/// two different situations, and only one of them is that hole.
///
/// `others_had_a_turn` separates them. An agent does not re-read its own
/// message, so the round *after* it answers contains no other agent at all --
/// not because anyone passed, but because nobody had anything unread. Read as
/// "everyone passed", alex would comment on a question that has just been
/// answered, and its own `@mention` of the answerer would start the exchange
/// again. Observed before this guard: writer answered, alex said it was
/// staying silent and named writer, and writer repeated itself verbatim.
///
/// `alex_is_alone` is the exception that keeps the rule from silencing a
/// conversation with no other participant, where there is nobody to defer to
/// and `others_had_a_turn` is false for ever.
///
/// `addressed` overrides all of it, the same way it skips the gate: a mention
/// written by another agent is a mention, and the round it arrives in is
/// exactly the round with no other agent left in it. Without this, the guard
/// above would swallow every `@alex` an agent writes.
pub fn alex_fills_the_hole(
    alex_has_unread: bool,
    addressed: bool,
    user_waiting: bool,
    others_had_a_turn: bool,
    alex_is_alone: bool,
) -> bool {
    alex_has_unread && (addressed || user_waiting || others_had_a_turn || alex_is_alone)
}

/// Test hook for [`gate_round`]: the paths that never reach a model.
pub async fn gate_round_for_test(
    state: &Engine,
    conversation_id: i64,
    agents: &[(i64, bool)],
) -> Vec<i64> {
    let work: Vec<RoundWork> = agents
        .iter()
        .map(|(id, addressed)| RoundWork {
            agent_id: Some(*id),
            cursor_agent: *id,
            read_through: 0,
            last_unread_id: 0,
            content: String::new(),
            mentions: None,
            addressed: *addressed,
            user_waiting: false,
        })
        .collect();
    gate_round(state, conversation_id, work)
        .await
        .into_iter()
        .map(|w| w.cursor_agent)
        .collect()
}

/// Ask each participant whether it has anything to add, all at once.
///
/// In parallel for the same reason the answers are: a round that asked four
/// agents in turn would pay the sum of four gates before anyone spoke, and the
/// gate exists to make rounds cheaper, not to add a serial prologue.
///
/// An agent that was addressed by name skips the gate entirely — being named
/// *is* the answer — and so does a lone participant, which has nobody to defer
/// to.
pub(crate) async fn gate_round(
    state: &Engine,
    conversation_id: i64,
    work: Vec<RoundWork>,
) -> Vec<RoundWork> {
    if turn_is_cancelled(conversation_id) {
        return Vec::new();
    }
    if work.len() <= 1 {
        return work;
    }
    let bus = event_bus(state, conversation_id);
    let (sender, mut receiver) = mpsc::unbounded_channel::<ChatStreamEvent>();
    let forwarder = tokio::spawn(async move {
        while let Some(event) = receiver.recv().await {
            let _ = bus.send(event);
        }
    });

    let mut checks = Vec::with_capacity(work.len());
    for item in work {
        let state = state.clone();
        let tx: EventTx = Some(sender.clone());
        checks.push(tokio::spawn(async move {
            if item.addressed {
                return Some(item);
            }
            let Ok(Some(agent)) = state.db.get_agent(item.cursor_agent).await else {
                return Some(item);
            };
            agent_wants_to_answer(&state, conversation_id, &agent, &item.content, &tx)
                .await
                .then_some(item)
        }));
    }
    drop(sender);

    let mut speaking = Vec::new();
    for check in checks {
        match check.await {
            Ok(Some(item)) => speaking.push(item),
            Ok(None) => {}
            Err(e) => warn!(conversation_id, error = %e, "gate task failed"),
        }
    }
    let _ = forwarder.await;
    release_event_bus(state, conversation_id);
    speaking
}

/// Run every participant's turn at once and wait for all of them.
///
/// Concurrent rather than sequential because the endpoint pool can place them
/// on different workers: with two GPUs two agents think at the same time, and
/// the round costs the slowest answer instead of the sum. On a single worker
/// the pool serialises them and this costs nothing beyond the ordering it
/// already gives up.
pub(crate) async fn run_round(
    state: &Engine,
    conversation_id: i64,
    work: Vec<RoundWork>,
    agent_names: HashMap<i64, String>,
) {
    run_round_inner(state, conversation_id, work, agent_names, true).await;
}

pub(crate) async fn run_round_inner(
    state: &Engine,
    conversation_id: i64,
    work: Vec<RoundWork>,
    agent_names: HashMap<i64, String>,
    allow_failure_retrigger: bool,
) {
    // Who is busy, shared so the set shrinks as each participant finishes
    // rather than clearing all at once at the end of the round. A client shows
    // "command, literary are thinking" and watches it empty out.
    let thinking: Arc<tokio::sync::Mutex<Vec<String>>> = Arc::new(tokio::sync::Mutex::new(
        work.iter()
            .map(|item| display_name(&agent_names, item.cursor_agent))
            .collect(),
    ));
    {
        let names = thinking.lock().await.clone();
        let _ = event_bus(state, conversation_id).send(ChatStreamEvent::Thinking {
            conversation_id,
            agents: names,
        });
        release_event_bus(state, conversation_id);
    }

    let retriggered = Arc::new(AtomicBool::new(false));
    let alex_id = alex_agent_id(state).await;
    let mut tasks = Vec::with_capacity(work.len());
    for item in work {
        // Advance the cursor *before* answering. The messages stay in the
        // database and in history either way; what the cursor carries is "still
        // owed an answer". Clearing it first means a turn that dies takes one
        // answer with it, while clearing it afterwards would replay the same
        // failing turn for as long as it keeps failing.
        if let Err(e) = state
            .db
            .set_cursor(conversation_id, item.cursor_agent, item.last_unread_id)
            .await
        {
            warn!(conversation_id, error = %e, "runner: cannot advance cursor");
            continue;
        }

        let state = state.clone();
        let thinking = Arc::clone(&thinking);
        let retriggered = Arc::clone(&retriggered);
        let names_for_task = agent_names.clone();
        let delegated_context = item.content.clone();
        let own_name = display_name(&agent_names, item.cursor_agent);
        tasks.push(tokio::spawn(async move {
            let bus = event_bus(&state, conversation_id);
            let (sender, mut receiver) = mpsc::unbounded_channel::<ChatStreamEvent>();
            let forward_bus = bus.clone();
            let forwarder = tokio::spawn(async move {
                while let Some(event) = receiver.recv().await {
                    let _ = forward_bus.send(event);
                }
            });

            let payload = ChatRequest {
                content: item.content,
                conversation_id: Some(conversation_id),
                timeout_secs: None,
                // Nobody is holding a connection open here, so there is no
                // disconnect to cancel on.
                cancel_on_disconnect: false,
            };
            let source = TurnSource {
                persist_user: false,
                read_through: item.read_through,
                agent_id: item.agent_id,
                mentions: item.mentions,
            };

            let result = chat_internal(state.clone(), payload, Some(sender), source).await;
            if allow_failure_retrigger
                && !turn_is_cancelled(conversation_id)
                && item.cursor_agent != alex_id
                && result.as_ref().is_ok_and(|response| {
                    response.failed || response.reply.contains("n'a pas pu mener la tâche à bien")
                })
                && !retriggered.swap(true, Ordering::AcqRel)
            {
                // chat_internal has persisted the failure reply before
                // returning. Start Alex now, while the other participants in
                // this round are still running; do not wait for run_round's
                // join loop or consume another round budget.
                let state2 = state.clone();
                let names2 = names_for_task.clone();
                let failure_report = result.as_ref().ok().map(|response| {
                    format!(
                        "Agent failure report:\n{}\n\nDelegated task context:\n{}",
                        response.reply, delegated_context
                    )
                });
                tokio::spawn(async move {
                    if turn_is_cancelled(conversation_id) {
                        return;
                    }
                    retrigger_alex_in_current_round(
                        state2,
                        conversation_id,
                        &names2,
                        failure_report,
                    )
                    .await;
                });
            }
            if let Err((_status, message)) = &result {
                warn!(conversation_id, message, "runner: turn failed");
                let _ = bus.send(ChatStreamEvent::Error {
                    message: message.clone(),
                });
            }
            // Announce the shrinking set before dropping the bus, so the last
            // participant's "nobody is thinking" reaches the subscribers.
            {
                let mut names = thinking.lock().await;
                names.retain(|n| n != &own_name);
                let _ = bus.send(ChatStreamEvent::Thinking {
                    conversation_id,
                    agents: names.clone(),
                });
            }

            drop(bus);
            let _ = forwarder.await;
            release_event_bus(&state, conversation_id);
        }));
    }

    for task in tasks {
        // A panic in one participant must not take the round -- or the runner,
        // and with it the conversation -- down with it.
        if let Err(e) = task.await {
            warn!(conversation_id, error = %e, "runner: participant task failed");
        }
    }
}

/// Pick up a delegated failure immediately, rather than waiting for the next
/// outer round. The failed agent's reply is already persisted when this runs,
/// so collecting fresh work gives Alex the failure and its trace context.
pub(crate) async fn retrigger_alex_in_current_round(
    state: Engine,
    conversation_id: i64,
    agent_names: &HashMap<i64, String>,
    failure_report: Option<String>,
) {
    if turn_is_cancelled(conversation_id) {
        info!(
            conversation_id,
            "runner: suppressing alex retrigger after cancellation"
        );
        return;
    }
    let alex = alex_agent_id(&state).await;
    let Some(work) = collect_round_work(&state, conversation_id).await else {
        warn!(
            conversation_id,
            "runner: cannot retrigger alex: conversation work unavailable"
        );
        return;
    };
    if turn_is_cancelled(conversation_id) {
        return;
    }
    let alex_work = if let Some(item) = work.into_iter().find(|item| item.cursor_agent == alex) {
        item
    } else {
        // Explicit moulinette rosters often seat only the delegated agent.
        // Alex still owns the recovery turn, so read his cursor directly
        // instead of requiring him to be a conversation participant.
        let unread = match state.db.unread_messages(conversation_id, alex).await {
            Ok(messages) => messages,
            Err(e) => {
                warn!(conversation_id, alex, error = %e, "runner: cannot read alex failure");
                return;
            }
        };
        let last_unread_id = unread.last().map(|message| message.id);
        if last_unread_id.is_none() && failure_report.is_none() {
            warn!(
                conversation_id,
                alex, "runner: cannot retrigger alex: no unread failure"
            );
            return;
        }
        let is_failure = failure_report.is_some()
            || unread.iter().any(|message| {
                message.content.contains("n'a pas pu mener la tâche à bien")
                    || message
                        .metadata
                        .as_deref()
                        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
                        .and_then(|value| value.get("failed").and_then(|v| v.as_bool()))
                        .unwrap_or(false)
            });
        if !is_failure {
            warn!(
                conversation_id,
                alex, "runner: cannot retrigger alex: no unread failure"
            );
            return;
        }
        let read_through = match state.db.get_cursor(conversation_id, alex).await {
            Ok(cursor) => cursor,
            Err(e) => {
                warn!(conversation_id, alex, error = %e, "runner: cannot read alex cursor");
                return;
            }
        };
        RoundWork {
            agent_id: Some(alex),
            cursor_agent: alex,
            read_through,
            last_unread_id: last_unread_id.unwrap_or(read_through),
            content: failure_report.unwrap_or_else(|| {
                unread
                    .iter()
                    .map(|message| message.content.as_str())
                    .collect::<Vec<_>>()
                    .join("\n")
            }),
            mentions: latest_mentions(&unread),
            addressed: true,
            // Already addressed, so this changes nothing; set honestly rather
            // than left to a default that would lie if `addressed` ever moved.
            user_waiting: unread.iter().any(|m| m.role == "user"),
        }
    };
    info!(
        conversation_id,
        "runner: retriggering alex after agent failure"
    );
    if turn_is_cancelled(conversation_id) {
        return;
    }
    if let Err(e) = state
        .db
        .set_cursor(
            conversation_id,
            alex_work.cursor_agent,
            alex_work.last_unread_id,
        )
        .await
    {
        warn!(conversation_id, error = %e, "runner: cannot advance alex cursor");
        return;
    }
    let bus = event_bus(&state, conversation_id);
    let (sender, mut receiver) = mpsc::unbounded_channel::<ChatStreamEvent>();
    let forward_bus = bus.clone();
    let forwarder = tokio::spawn(async move {
        while let Some(event) = receiver.recv().await {
            let _ = forward_bus.send(event);
        }
    });
    let payload = ChatRequest {
        content: alex_work.content,
        conversation_id: Some(conversation_id),
        timeout_secs: None,
        cancel_on_disconnect: false,
    };
    let source = TurnSource {
        persist_user: false,
        read_through: alex_work.read_through,
        agent_id: alex_work.agent_id,
        mentions: alex_work.mentions,
    };
    if let Err((_status, message)) =
        chat_internal(state.clone(), payload, Some(sender), source).await
    {
        warn!(conversation_id, agent = %display_name(agent_names, alex), message, "runner: immediate alex retry failed");
    }
    drop(bus);
    let _ = forwarder.await;
    release_event_bus(&state, conversation_id);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    #[test]
    fn latest_mention_scopes_past_broadcasts() {
        let unread = vec![message(None), message(Some(r#"{"mentions":[2]}"#))];
        // Named: answers whatever its standing is.
        assert!(is_addressed_to(&unread, 2, false));
        // Not named: an orchestrator does not get to override a scoped turn.
        assert!(!is_addressed_to(&unread, 1, true));
    }

    #[test]
    fn only_an_orchestrator_answers_a_message_naming_nobody() {
        let unread = vec![message(Some(r#"{"mentions":[2]}"#)), message(None)];
        assert_eq!(latest_mentions(&unread), None);

        // This is the rule of 2026-10-08. A worker seated once by a mention
        // used to answer every unaddressed message afterwards — in the room,
        // therefore awake — which is why agents replied at random.
        assert!(!is_addressed_to(&unread, 1, false));
        assert!(is_addressed_to(&unread, 1, true));
    }

    #[test]
    fn a_mid_turn_wake_survives_the_reply_announcing_it() {
        // `ask_lawrence_to_plan` seats lawrence (id 2) and addresses it, then
        // the turn writes its own reply — "lawrence has been asked for one" —
        // which carries the scope that woke the speaker (id 1). The reply is
        // newer, and only the newest message sets the scope, so lawrence was
        // silenced by the sentence announcing it had been asked.
        let shadowed = vec![
            message(Some(r#"{"mentions":[2]}"#)),
            message(Some(r#"{"mentions":[1]}"#)),
        ];
        // 0.32.6 unioned the woken agent into the reply's own mentions, which
        // fixed the one call site it had seen. Every other `wake_assignee` was
        // still shadowed, so the predicate itself now reads the whole unread
        // run: a mention is a wake wherever it sits.
        assert!(is_addressed_to(&shadowed, 2, false));

        // The fix unions the woken planner into the reply's own mentions, so
        // the newest message addresses both and lawrence actually speaks.
        let fixed = vec![
            message(Some(r#"{"mentions":[2]}"#)),
            message(Some(r#"{"mentions":[1,2]}"#)),
        ];
        assert!(is_addressed_to(&fixed, 2, false));
        assert!(is_addressed_to(&fixed, 1, false));
    }

    #[test]
    fn a_reply_is_never_addressed_to_its_own_author() {
        // 67, conversation 17012, 2026-10-20. command (1) answers the wake of
        // its own task, which carried `mentions:[1]`.
        let command_reply = reply_mentions(&[1], [], Some(1));
        assert!(command_reply.is_empty(), "{command_reply:?}");

        // lawrence (32) then closes on a summary that names nobody. It used
        // to inherit `[1]` from that reply and wake command again.
        let summary = reply_mentions(&command_reply, [], Some(32));
        assert!(summary.is_empty(), "{summary:?}");
        let unread = vec![message(None)];
        assert!(
            !is_addressed_to(&unread, 1, false),
            "command woken by a summary"
        );

        // What the carry is for survives: a turn addressed to two agents
        // stays addressed to the other one, and a name written is added.
        assert_eq!(reply_mentions(&[1, 2], [], Some(1)), vec![2]);
        assert_eq!(reply_mentions(&[], [5, 5], Some(1)), vec![5]);
        // Naming oneself in the text does not address oneself either.
        assert_eq!(reply_mentions(&[2], [1], Some(1)), vec![2]);
    }

    #[test]
    fn a_closing_sentence_addressed_to_nobody_does_not_cancel_a_wake() {
        // 59_lawrence_chains_tasks, 2026-10-10. lawrence (1) created two tasks
        // for command (2); each `conversation_task add` wrote a wake carrying
        // `mentions:[2]`. Then lawrence's own reply landed last: "The tasks are
        // now on the conversation and ordered. […] I stop here; the agents run
        // their checks" — no `@name` in it, and the turn arrived unscoped, so
        // its metadata carried no mentions at all.
        let unread = vec![
            message(Some(r#"{"mentions":[2]}"#)), // task 1384 -> command
            message(Some(r#"{"mentions":[2]}"#)), // task 1385 -> command
            message(None),                        // lawrence: "I stop here"
        ];
        // command was woken twice and must still be addressed.
        assert!(is_addressed_to(&unread, 2, false));
        // lawrence does not answer its own closing sentence, and a worker that
        // was never named still waits to be.
        assert!(!is_addressed_to(&unread, 3, false));
        // The host still fills the hole on an unaddressed newest message.
        assert!(is_addressed_to(&unread, 1, true));
    }

    /// A question buys a round; an ordinary wake does not.
    #[test]
    fn only_a_question_wake_carries_the_marker_that_buys_a_round() {
        // `handed_off_to_another_agent` credits an author with no tools, which
        // the asker never is. The marker is what distinguishes the two, and it
        // is written by `wake_assignee` rather than read out of the text.
        let carries = |raw: &str| {
            serde_json::from_str::<serde_json::Value>(raw)
                .ok()
                .is_some_and(|v| v.get("question").is_some())
        };
        assert!(carries(r#"{"mentions":[2],"question":7}"#));
        assert!(!carries(r#"{"mentions":[2]}"#));
        // A task brief and an answer are both wakes and neither is a question.
        assert!(!carries(r#"{"mentions":[2],"timing":{"total_ms":1.0}}"#));
    }

    #[test]
    fn who_may_speak_unprompted_is_read_off_the_tool_set() {
        let none: Vec<store::AgentTool> = Vec::new();
        // The host, whatever it holds.
        assert!(may_speak_unprompted(7, 7, &none, false));
        // Whoever manages the conversation's tasks: deciding what happens next
        // is the job, and waiting to be asked would mean nothing ever starts.
        assert!(may_speak_unprompted(
            32,
            7,
            &[store::AgentTool::ConversationTask],
            false
        ));
        // An empty tool set is not the test — writer, literary and companion
        // have one and are not orchestrators.
        assert!(!may_speak_unprompted(2, 7, &none, false));
        assert!(!may_speak_unprompted(
            9,
            7,
            &store::AgentTool::CODING,
            false
        ));
    }

    /// Alone in the room, anyone answers.
    ///
    /// Waiting to be named means waiting for somebody to name you. Seated on
    /// its own, `literary` holds `question` and no `conversation_task`, so the
    /// tool-set rule leaves it silent and the conversation answers nothing at
    /// all — measured on 2026-10-13 as four exercises failing in two tenths of
    /// a second with "no assistant reply".
    #[test]
    fn a_lone_agent_answers_a_message_that_names_nobody() {
        let literary = [store::AgentTool::Question];
        assert!(!may_speak_unprompted(3, 7, &literary, false));
        assert!(may_speak_unprompted(3, 7, &literary, true));
        // And being alone does not make a mention irrelevant: addressing is
        // still read off the message, this only answers "nobody was named".
        assert!(may_speak_unprompted(9, 7, &store::AgentTool::CODING, true));
    }

    /// A reply naming two agents goes to the planner, `@`s removed.
    ///
    /// Exercise 14 on 2026-10-16: alex named two agents, named two again after
    /// the corrective retry, and the turn ended on "I could not produce a
    /// delegation naming a single agent" with nobody left to work.
    #[test]
    fn a_reply_naming_two_agents_goes_to_the_planner() {
        let agent = |id: i64, name: &str, rule: store::CompletionRule| store::Agent {
            id,
            name: name.to_string(),
            enabled: true,
            prompt: String::new(),
            model: Vec::new(),
            power_mode: "normal".to_string(),
            summary: String::new(),
            tools: Vec::new(),
            completion_rule: rule,
            created_at: String::new(),
            image: String::new(),
        };
        let roster = vec![
            agent(1, "command", store::CompletionRule::Acted),
            agent(2, "writer", store::CompletionRule::Replied),
            agent(3, "lawrence", store::CompletionRule::MustPlanOrAsk),
        ];

        let reply = "@command write the spec, then @writer, polish it. \
                     Clone git@forge.lan:owner/x.git first.";
        let forwarded = forward_to_planner(reply, &roster, Some("alex")).expect("a planner");
        assert_eq!(
            forwarded,
            "@lawrence command write the spec, then writer, polish it. \
             Clone git@forge.lan:owner/x.git first."
        );
        // Exactly one mention left, and it is the planner.
        assert_eq!(parse_mentions(&forwarded, &roster), vec![3]);

        // The planner naming two agents is not forwarded to itself.
        assert!(forward_to_planner(reply, &roster, Some("lawrence")).is_none());
        // Nor is anything when no agent plans.
        assert!(forward_to_planner(reply, &roster[..2], Some("alex")).is_none());
    }

    /// Naming someone after a failure is the turn redirecting itself, and the
    /// three near misses each read the same in prose.
    ///
    /// No longer alex's alone: `lawrence` holds no tools and its whole turn is
    /// naming a worker, so it hands off in exactly the same sense. Who is
    /// entitled to buy a round is decided by the tool set, one layer up.
    #[test]
    fn naming_somebody_else_is_a_handoff_whoever_writes_it() {
        let alex = 7;
        let lawrence = 32;
        assert!(is_handoff(&assistant_from(Some(alex), &[28])));
        assert!(
            is_handoff(&assistant_from(Some(lawrence), &[28])),
            "an orchestrator that is not alex hands off the same way"
        );
        assert!(
            is_handoff(&assistant_from(Some(28), &[29])),
            "the message is a hand-off; whether it buys a round is asked elsewhere"
        );
        assert!(
            !is_handoff(&assistant_from(Some(alex), &[])),
            "naming nobody is just an answer"
        );
        assert!(
            !is_handoff(&assistant_from(Some(alex), &[alex])),
            "naming only itself buys nothing"
        );
        assert!(
            !is_handoff(&assistant_from(None, &[28])),
            "a human mention is not an agent handing off"
        );
    }

    /// A hand-off has to buy a round, or the named agent sits addressed and
    /// silent until the next thing the user types — which is the whole bug.
    /// It must also stop buying them, or two agents naming each other would
    /// run until the conversation was cancelled.
    #[test]
    fn a_handoff_buys_a_round_but_not_for_ever() {
        assert_eq!(budget_after_round(3, 2, true), (4, 1));
        assert_eq!(
            budget_after_round(3, 2, false),
            (3, 2),
            "no hand-off, no round"
        );
        assert_eq!(
            budget_after_round(5, 0, true),
            (5, 0),
            "the allowance is spent and naming again adds nothing"
        );
        // Spending the whole allowance lands at the documented ceiling.
        let (mut budget, mut left) = (3usize, MAX_HANDOFFS);
        for _ in 0..10 {
            let next = budget_after_round(budget, left, true);
            budget = next.0;
            left = next.1;
        }
        assert_eq!(budget, 3 + MAX_HANDOFFS);
    }

    #[test]
    fn a_name_nobody_answers_to_is_reported() {
        let agents = roster(&[("rustacean", true), ("retired", false)]);

        // The case this exists for: alex naming an agent that is not in the
        // roster, which scopes the turn to nobody and burns a round.
        assert_eq!(
            unknown_mentions("@archiviste can you look?", &agents),
            vec!["archiviste".to_string()]
        );

        // An agent that exists, whatever the case, and the human under both
        // labels they appear with.
        let human = store::human_handle();
        assert!(unknown_mentions(&format!("@RUSTACEAN @{human} @humain"), &agents).is_empty());

        // Trailing punctuation belongs to the sentence, exactly as
        // `parse_mentions` reads it — the two must agree on where a name ends.
        assert!(unknown_mentions("@rustacean, tu en penses quoi ?", &agents).is_empty());

        // A disabled agent answers nothing, so naming it is naming nobody.
        assert_eq!(
            unknown_mentions("@retired", &agents),
            vec!["retired".to_string()]
        );

        // An e-mail address is not a mention, and neither is a bare @.
        assert!(unknown_mentions("write to someone@example.com", &agents).is_empty());
        assert!(unknown_mentions("@ @, @!", &agents).is_empty());

        // Reported once however often it is written.
        assert_eq!(
            unknown_mentions("@ghost and @Ghost again", &agents).len(),
            1
        );
    }

    #[test]
    fn the_correction_names_the_roster_not_just_the_mistake() {
        let agents = roster(&[("rustacean", true), ("pythoner", true), ("retired", false)]);
        let nudge = unknown_mention_nudge(&["archiviste".to_string()], &agents, &[]);
        assert!(nudge.contains("@archiviste"), "{nudge}");
        // Saying a name is wrong without saying which are right leaves the
        // agent to guess again, and guessing is how it got here.
        assert!(nudge.contains("rustacean"), "{nudge}");
        assert!(nudge.contains("pythoner"), "{nudge}");
        assert!(
            !nudge.contains("retired"),
            "a disabled agent is not an option: {nudge}"
        );
    }

    #[test]
    fn a_tool_named_with_an_at_is_told_to_be_called_not_addressed() {
        let agents = roster(&[("rustacean", true)]);
        let tools = vec![tool_named("finish_task")];

        // The first thing this guard ever saw, on 2026-10-06: a model writing
        // `@finish_task` instead of calling it. Answering with the roster
        // would send a model that meant to act off to address somebody.
        let nudge = unknown_mention_nudge(&["finish_task".to_string()], &agents, &tools);
        assert!(nudge.contains("is a tool"), "{nudge}");
        assert!(nudge.contains("Call it instead"), "{nudge}");
        assert!(
            !nudge.contains("rustacean"),
            "no roster for a tool: {nudge}"
        );

        // A real invented name still gets the roster.
        let nudge = unknown_mention_nudge(&["archiviste".to_string()], &agents, &tools);
        assert!(nudge.contains("rustacean"), "{nudge}");
        assert!(!nudge.contains("is a tool"), "{nudge}");

        // Both at once, each answered in its own terms.
        let nudge = unknown_mention_nudge(
            &["finish_task".to_string(), "archiviste".to_string()],
            &agents,
            &tools,
        );
        assert!(nudge.contains("is a tool"), "{nudge}");
        assert!(nudge.contains("rustacean"), "{nudge}");
    }

    #[test]
    fn a_mention_of_a_disabled_agent_is_reported_not_dropped() {
        let agents = vec![
            agent_named("eclaireur", "agent web", true),
            agent_named("bibliothecaire", "ancien agent de vault", false),
        ];

        // `parse_mentions` keeps dropping it: a reply written by a model that
        // names a retired colleague must not fail the turn.
        let dropped = parse_mentions("@bibliothecaire cherche", &agents);
        assert!(dropped.is_empty());

        // The human path gets it back, by name, so the refusal can say which.
        assert_eq!(
            mentions_disabled("@bibliothecaire cherche", &agents),
            vec!["bibliothecaire".to_string()]
        );

        // An enabled mention is not a problem to report.
        assert!(mentions_disabled("@eclaireur cherche", &agents).is_empty());

        // Named twice is one complaint, and the punctuation that follows a
        // mention in real prose is not part of the name.
        assert_eq!(
            mentions_disabled("@bibliothecaire, et @bibliothecaire", &agents).len(),
            1
        );
    }

    #[test]
    fn a_possessive_mention_still_names_the_agent() {
        // `@command's output` was read as an agent called `command's`, matched
        // nothing, and the mention was lost without a word — in `parse_mentions`
        // as much as in the guard. 2026-10-06.
        assert_eq!(mention_name("command's"), "command");
        assert_eq!(mention_name("literary,"), "literary");
        assert_eq!(mention_name("rustacean"), "rustacean");
        assert_eq!(mention_name("web-agent_2"), "web-agent_2");
        // An e-mail address keeps only its local part, which names nobody and
        // is reported as unknown rather than silently resolving.
        assert_eq!(mention_name("example.com"), "example");
        assert_eq!(mention_name(""), "");
        assert_eq!(mention_name("!"), "");
    }

    #[test]
    fn the_two_readers_of_a_mention_agree() {
        let agents = roster(&[("command", true)]);
        // What `unknown_mentions` reports and what `parse_mentions` resolves
        // have to be the same name, or one flags what the other routed.
        assert!(unknown_mentions("@command's output", &agents).is_empty());
        assert_eq!(parse_mentions("@command's output", &agents).len(), 1);
    }
}
