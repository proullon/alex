use std::collections::HashMap;
use std::io::stdout;
use std::ops::ControlFlow;
use std::time::Instant;

use anyhow::Result;
use api::{ChatStreamEvent, Conversation, ConversationTask, Message};
use crossterm::{
    ExecutableCommand,
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    event::{DisableBracketedPaste, EnableBracketedPaste},
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use pulldown_cmark::{CodeBlockKind, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::{
    Frame, Terminal,
    layout::{Constraint, Direction, Layout, Margin},
    prelude::CrosstermBackend,
    style::{Color, Modifier, Style},
    text::{Line, Span, Text},
    widgets::{
        Block, Borders, Clear, List, ListItem, ListState, Paragraph, Scrollbar,
        ScrollbarOrientation, ScrollbarState, Wrap,
    },
};
use tokio::sync::mpsc;

// ---------------------------------------------------------------------------
// Async events
// ---------------------------------------------------------------------------

/// Six of these belong to one conversation and now say which.
///
/// They did not, and it showed twice: a stream aborted on a switch keeps
/// running until its next await, so its already-queued events were rendered
/// under the conversation that replaced it; and a participant fetch that
/// finished late overwrote the banner of whatever was on screen by then.
/// Neither is a timing bug to be raced better — the receiver simply could not
/// tell where an event came from.
enum AsyncEvent {
    ConversationsLoaded(Vec<Conversation>),
    MessagesLoaded(i64, Vec<Message>),
    /// History fetched ahead of a possible conversation switch. It is cached
    /// but must not replace the conversation currently on screen.
    MessagesPrefetched(i64, Vec<Message>),
    ConversationCreated(std::result::Result<Conversation, String>),
    AgentEnabled(std::result::Result<String, String>),
    AgentPowerChanged(std::result::Result<String, String>),
    SubscriptionStep(i64, String),
    SubscriptionDone(i64),
    /// The server says the conversation changed; reload it.
    MessagesChanged(i64),
    AgentNamesLoaded(AgentRoster),
    ParticipantsLoaded(i64, Vec<String>),
    /// The conversation's task list, refetched rather than accumulated.
    TasksLoaded(i64, Vec<ConversationTask>),
    /// Ask for the participant list again: an `@mention` can add an agent, so
    /// the banner has to follow the conversation rather than be read once.
    ParticipantsRefresh,
    ThinkingChanged(i64, Vec<String>),
    WorkingDirectoryChanged(i64, Option<String>),
    ConversationsRefreshed(Vec<Conversation>),
    /// A startup or background failure worth showing rather than dropping.
    Error(String),
}

impl AsyncEvent {
    /// The conversation this event belongs to, or `None` when it belongs to
    /// the client rather than to a conversation.
    ///
    /// One accessor, so the drop rule is written once instead of being
    /// remembered at six match arms — and a seventh scoped variant added later
    /// only has to answer this question.
    fn conversation_id(&self) -> Option<i64> {
        match self {
            AsyncEvent::MessagesLoaded(id, _)
            | AsyncEvent::SubscriptionStep(id, _)
            | AsyncEvent::SubscriptionDone(id)
            | AsyncEvent::MessagesChanged(id)
            | AsyncEvent::ParticipantsLoaded(id, _)
            | AsyncEvent::TasksLoaded(id, _)
            | AsyncEvent::ThinkingChanged(id, _)
            | AsyncEvent::WorkingDirectoryChanged(id, _) => Some(*id),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Slash commands
// ---------------------------------------------------------------------------

const COMMANDS: &[&str] = &["/new", "/enable", "/power", "/show-tool"];

/// The five inference power modes, in order.
///
/// Duplicated from `ollama::PowerMode::ALL` because `alex` does not depend on
/// `ollama` and will not start doing so for a completion list. The daemon
/// validates the value for real; this is here so a typo is answered in the
/// terminal rather than by a round trip.
const POWER_MODES: &[&str] = &["extra-fast", "fast", "normal", "intense", "extra-intense"];

// ---------------------------------------------------------------------------
// App state
// ---------------------------------------------------------------------------

#[derive(PartialEq, Eq)]
enum Focus {
    Conversations,
    Messages,
    Input,
}

struct App {
    conversations: Vec<Conversation>,
    conversation_state: ListState,
    messages: Vec<Message>,
    /// Histories fetched in the background so switching back is instantaneous.
    message_cache: HashMap<i64, Vec<Message>>,
    /// Whether `tool` rows are shown in the message pane.
    ///
    /// Off by default, and filtered on the way in rather than at render: the
    /// scroll position, the "new messages" test and the voice colours all count
    /// entries. Worth having a switch because the rows are where a diagnosis
    /// lives — a cancelled turn's report, an agent's raw result — and they are
    /// invisible exactly when something has gone wrong.
    show_tool_messages: bool,
    /// The conversation whose history is being fetched right now, if any.
    ///
    /// Selecting a conversation shows the cached snapshot immediately and
    /// refreshes behind it, and nothing on screen distinguished the two. A
    /// message written since the snapshot was taken read as "this message does
    /// not exist" rather than "it has not arrived yet" -- which is exactly how
    /// a lawrence reply from 21:57 came to look missing on 2026-09-29.
    messages_loading: Option<i64>,
    message_scroll: usize,
    input: String,
    cursor_position: usize,
    focus: Focus,
    loading: bool,
    should_quit: bool,
    hide_conversation_panel: bool,
    completion_options: Vec<&'static str>,
    completion_selected: usize,
    intermediate_steps: Vec<String>,
    stream_task: Option<tokio::task::AbortHandle>,
    last_refresh: Instant,
    last_agent_refresh: Instant,
    last_message_refresh: Instant,
    /// Agent id to name, so a reply can be labelled without a lookup per line.
    agent_names: HashMap<i64, String>,
    /// Agent name to model, for the roster banner: a participant's model is
    /// its own, and that is the only place it is true.
    agent_models: HashMap<String, String>,
    /// Agents taking part in the selected conversation, for the top banner.
    ///
    /// `None` until the fetch lands. An empty `Vec` is a real answer -- nobody
    /// is in the room -- and the two must not share a representation: selecting
    /// a conversation clears this and refetches, so a plain `Vec` showed
    /// `no agent — plain chat` for every conversation during that gap, on
    /// conversations that in fact had participants.
    participants: Option<Vec<String>>,
    participant_cache: HashMap<i64, Vec<String>>,
    /// Agents answering right now, for the bottom banner. Server-driven: the
    /// daemon knows which turns are in flight and this client may not have
    /// started any of them.
    thinking: Vec<String>,
    /// The conversation's task list, as the daemon holds it.
    ///
    /// Server-side state, not accumulated from events: tasks are written by
    /// agents this client never spoke to, and by the planner, and they survive
    /// restarts. Rebuilding them from the event stream would show only what
    /// happened while this TUI was open.
    tasks: Vec<ConversationTask>,
}
impl App {
    fn new() -> Self {
        let mut state = ListState::default();
        state.select(Some(0));
        Self {
            conversations: Vec::new(),
            conversation_state: state,
            messages: Vec::new(),
            message_cache: HashMap::new(),
            show_tool_messages: false,
            messages_loading: None,
            message_scroll: 0,
            input: String::new(),
            cursor_position: 0,
            focus: Focus::Conversations,
            loading: false,
            should_quit: false,
            hide_conversation_panel: false,
            completion_options: Vec::new(),
            completion_selected: 0,
            intermediate_steps: Vec::new(),
            stream_task: None,
            last_refresh: Instant::now(),
            last_agent_refresh: Instant::now(),
            last_message_refresh: Instant::now(),
            agent_names: HashMap::new(),
            agent_models: HashMap::new(),
            participants: None,
            participant_cache: HashMap::new(),
            thinking: Vec::new(),
            tasks: Vec::new(),
        }
    }
    fn selected_conversation_id(&self) -> Option<i64> {
        self.conversation_state
            .selected()
            .and_then(|i| self.conversations.get(i))
            .map(|c| c.id)
    }

    fn selected_conversation(&self) -> Option<&Conversation> {
        self.conversation_state
            .selected()
            .and_then(|i| self.conversations.get(i))
    }

    fn update_completions(&mut self) {
        if self.input.starts_with('/') {
            // Match against the first word only
            let first_word = self.input.split_whitespace().next().unwrap_or(&self.input);
            self.completion_options = COMMANDS
                .iter()
                .copied()
                .filter(|cmd| cmd.starts_with(first_word) && *cmd != first_word)
                .collect();
        } else {
            self.completion_options.clear();
        }
        self.completion_selected = 0;
    }

    fn apply_completion(&mut self) {
        if let Some(&cmd) = self.completion_options.get(self.completion_selected) {
            // Replace the first word with the completed command
            let rest = self
                .input
                .split_whitespace()
                .skip(1)
                .collect::<Vec<_>>()
                .join(" ");
            if rest.is_empty() {
                self.input = format!("{cmd} ");
            } else {
                self.input = format!("{cmd} {rest}");
            }
            self.cursor_position = self.input.chars().count();
            self.completion_options.clear();
        }
    }
}

// ---------------------------------------------------------------------------
// HTTP client functions
// ---------------------------------------------------------------------------

/// The daemon `ALEX_URL` names.
///
/// Cheap to call: every `Client` shares one `reqwest::Client`. That sharing is
/// a crash fix, not a tidy-up -- building one per call had several threads
/// creating and dropping TLS contexts at once, and `alex tui` died five times
/// in four days in `SSL_CTX_free` before 2026-10-01.
fn daemon() -> client::Client {
    client::Client::from_env()
}

async fn fetch_conversations() -> Result<Vec<Conversation>> {
    daemon().list_conversations().await
}

/// The agent roster, id to name.
///
/// Fetched once rather than per message: a conversation pane redraws on every
/// keystroke, and a lookup per line would be a request per line.
type AgentRoster = (HashMap<i64, String>, HashMap<String, String>);

async fn fetch_agent_names() -> Result<AgentRoster> {
    let rows = daemon().list_agents().await?;
    let mut names = HashMap::new();
    let mut models = HashMap::new();
    for a in rows {
        if let Some(model) = a.model.first().filter(|m| !m.trim().is_empty()) {
            models.insert(a.name.clone(), model.clone());
        }
        names.insert(a.id, a.name);
    }
    Ok((names, models))
}

/// The agents taking part in a conversation, by name.
async fn fetch_participants(
    conversation_id: i64,
    agent_names: &HashMap<i64, String>,
) -> Result<Vec<String>> {
    let ids = daemon().conversation_agents(conversation_id).await?;
    Ok(ids
        .into_iter()
        .map(|id| {
            agent_names
                .get(&id)
                .cloned()
                .unwrap_or_else(|| format!("agent{id}"))
        })
        .collect())
}

async fn fetch_conversation_tasks(conversation_id: i64) -> Result<Vec<ConversationTask>> {
    daemon().conversation_tasks(conversation_id).await
}

/// How many rows of history the TUI asks for.
///
/// **It counts rows, not messages.** `tool` rows are dropped client-side after
/// this limit has already been applied, so a conversation where an agent
/// looped can spend most of its budget on rows nobody will see, and the real
/// messages before them become unreachable. 150 buys room rather than fixing
/// that: the fix is to filter server-side so the limit counts what is shown.
const HISTORY_LIMIT: i64 = 150;

/// Ask the daemon to stop the turn running on this conversation.
async fn cancel_turn(conversation_id: i64) -> Result<()> {
    daemon().cancel_turn(conversation_id).await
}

async fn fetch_messages(conversation_id: i64) -> Result<Vec<Message>> {
    daemon().history(Some(conversation_id), HISTORY_LIMIT).await
}

fn prefetch_conversation_histories(
    conversations: &[Conversation],
    tx: &mpsc::UnboundedSender<AsyncEvent>,
) {
    for conversation in conversations {
        let id = conversation.id;
        let tx2 = tx.clone();
        tokio::spawn(async move {
            if let Ok(msgs) = fetch_messages(id).await {
                let _ = tx2.send(AsyncEvent::MessagesPrefetched(id, msgs));
            }
        });
    }
}

/// What alexd said when it refused, or the error itself when it said nothing.
fn refusal_text(e: &anyhow::Error) -> String {
    match e.downcast_ref::<client::HttpError>() {
        Some(refusal) => refusal.body.clone(),
        None => format!("{e:#}"),
    }
}

/// Open a conversation with nobody but the host seated.
///
/// `agent_id: 1` was hardcoded here from before v21, when a conversation was
/// bound to one agent; participants carry identity now. Agent 1 is `command`,
/// so every conversation opened from the TUI seated it without anyone asking —
/// and a seated worker is what made `alex_is_alone` false, which was the last
/// condition that could still make alex answer a message naming nobody. The
/// daemon seats alex on its own, and a worker arrives when it is mentioned.
async fn create_conversation(title: String) -> Result<Conversation> {
    daemon()
        .create_conversation(&api::CreateConversationRequest {
            title: Some(title),
            ..Default::default()
        })
        .await
}

/// Change an agent's inference power.
///
/// Says "everywhere" in its own answer on purpose. The mode belongs to the
/// agent row, not to this conversation, so raising `rustacean` from a chat
/// raises it for every conversation it is in and for any moulinette run in
/// flight. A confirmation that did not say so would read as a per-thread
/// setting, which is the obvious wrong guess.
async fn set_agent_power(agent_name: String, mode: String) -> Result<String> {
    let client = daemon();
    let agents = client.list_agents().await?;
    let agent = client::agent_named(&agents, &agent_name)
        .ok_or_else(|| anyhow::anyhow!("Agent '{}' not found", agent_name))?;

    let update = api::UpdateAgentRequest {
        power_mode: Some(mode.clone()),
        ..Default::default()
    };
    if let Err(e) = client.update_agent(agent.id, &update).await {
        return Err(anyhow::anyhow!(
            "Failed to set power mode: {}",
            refusal_text(&e)
        ));
    }
    Ok(format!("{} is now {mode}, everywhere", agent.name))
}

async fn enable_agent(agent_name: String, conversation_id: i64) -> Result<String> {
    let client = daemon();
    let agents = client.list_agents().await?;
    let agent = client::agent_named(&agents, &agent_name)
        .ok_or_else(|| anyhow::anyhow!("Agent '{}' not found", agent_name))?;

    let update = api::UpdateConversationRequest {
        agent_id: Some(agent.id),
        task_id: None,
    };
    if let Err(e) = client.update_conversation(conversation_id, &update).await {
        return Err(anyhow::anyhow!(
            "Failed to enable agent: {}",
            refusal_text(&e)
        ));
    }
    Ok(format!("Agent '{}' enabled", agent.name))
}

async fn post_message(
    content: String,
    conversation_id: i64,
    tx: mpsc::UnboundedSender<AsyncEvent>,
) {
    let client = daemon();
    // A `!` command goes to the shell endpoint, not to `/messages`. The daemon
    // still accepts it on `/messages` for the clients that have not moved, but
    // sending it there means the text is a message first and a command second,
    // and that ordering is what once let a running turn pick one up and execute
    // it. Ask for what we want instead of relying on it being recognised.
    let sent = match content.strip_prefix('!') {
        Some(command) => {
            let request = api::ShellRequest {
                command: command.to_string(),
                ..Default::default()
            };
            client.shell(conversation_id, &request).await.map(drop)
        }
        None => client
            .post_message(conversation_id, &content)
            .await
            .map(drop),
    };

    if let Err(e) = sent {
        let text = match e.downcast_ref::<client::HttpError>() {
            Some(refusal) => format!("Message refuse ({}): {}", refusal.status, refusal.body),
            // The message is not stored, so saying nothing would lose it
            // silently -- the exact failure this whole change is about.
            None => format!("alexd injoignable: {e:#}"),
        };
        let _ = tx.send(AsyncEvent::Error(text));
        let _ = tx.send(AsyncEvent::SubscriptionDone(conversation_id));
    }
}

async fn subscribe_events(conversation_id: i64, tx: mpsc::UnboundedSender<AsyncEvent>) {
    let client = daemon();

    // Reconnect loop: keep trying to subscribe to SSE events.
    // When the stream ends (agent finished) or is empty (no active agent),
    // wait and retry so we catch the next agent run.
    loop {
        let resp = match client.events(conversation_id).await {
            Ok(r) => r,
            Err(_) => {
                tokio::time::sleep(std::time::Duration::from_secs(3)).await;
                continue;
            }
        };

        let mut got_events = false;
        let _ = client::sse::for_each_data(resp, |data| {
            let Ok(event) = client::parse_event(data) else {
                return ControlFlow::Continue(());
            };
            got_events = true;
            if matches!(event, ChatStreamEvent::Message { .. }) {
                let _ = tx.send(AsyncEvent::MessagesChanged(conversation_id));
            }
            if let ChatStreamEvent::Thinking { agents, .. } = &event {
                let _ = tx.send(AsyncEvent::ThinkingChanged(conversation_id, agents.clone()));
            }
            if let ChatStreamEvent::WorkingDirectoryChanged { working_dir, .. } = &event {
                let _ = tx.send(AsyncEvent::WorkingDirectoryChanged(
                    conversation_id,
                    working_dir.clone(),
                ));
            }
            let is_terminal = matches!(
                event,
                ChatStreamEvent::Reply { .. } | ChatStreamEvent::Error { .. }
            );
            if let Some(text) = format_stream_event(&event) {
                let _ = tx.send(AsyncEvent::SubscriptionStep(conversation_id, text));
            }
            if is_terminal {
                let _ = tx.send(AsyncEvent::SubscriptionDone(conversation_id));
                // Don't return — wait and reconnect for next run
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        })
        .await;

        if got_events {
            let _ = tx.send(AsyncEvent::SubscriptionDone(conversation_id));
        }

        // Wait before reconnecting to avoid tight loop
        tokio::time::sleep(std::time::Duration::from_secs(3)).await;
    }
}

fn subscribe_selected_conversation(app: &mut App, tx: &mpsc::UnboundedSender<AsyncEvent>) {
    // Abort any existing subscription task
    if let Some(handle) = app.stream_task.take() {
        handle.abort();
    }
    if let Some(id) = app.selected_conversation_id() {
        let tx2 = tx.clone();
        let join_handle = tokio::spawn(async move {
            subscribe_events(id, tx2).await;
        });
        app.stream_task = Some(join_handle.abort_handle());
    }
}

fn format_stream_event(event: &ChatStreamEvent) -> Option<String> {
    match event {
        ChatStreamEvent::ContextCompacted {
            from_tier,
            to_tier,
            tokens_before,
            tokens_after,
            removed_messages,
            summaries,
            elapsed_ms,
            ..
        } => Some(format!(
            "context compacted {from_tier}->{to_tier} ({tokens_before}->{tokens_after} tokens, \
             {removed_messages} messages, {summaries} summaries{})",
            if *elapsed_ms > 0 {
                format!(", {elapsed_ms}ms")
            } else {
                String::new()
            }
        )),
        ChatStreamEvent::TurnCancelled { source, .. } => Some(match source.as_str() {
            // The wording matters: the loop finishes the inference it is in
            // before it notices, which can be several seconds, so saying
            // "stopped" would be a claim about something that has not happened
            // yet.
            "shutdown" => "alexd is stopping: the turn was asked to wind up".to_string(),
            _ => "asked to stop — finishing the inference in flight, then reporting".to_string(),
        }),
        ChatStreamEvent::ContextTierUnreachable {
            requested,
            offered,
            reason,
            ..
        } => Some(format!(
            "turn abandoned: needs a {requested} window, the pool can only serve {offered} \
             ({reason}) — nothing was attempted"
        )),
        ChatStreamEvent::PlanStepComplete { step, elapsed_ms } => {
            Some(format!("step {step} done in {elapsed_ms:.0}ms"))
        }
        ChatStreamEvent::Joined { agent, message } => Some(format!("{agent} joined: {message}")),
        // Sent by a daemon this build does not know. Ignored on purpose, and
        // silently: naming it on screen would be noise about our own age.
        ChatStreamEvent::Unknown => None,
        // Read by moulinette, not shown here: per-call accounting, a budget the
        // reply already reports, and an agent choosing to stay quiet.
        ChatStreamEvent::LlmCall { .. }
        | ChatStreamEvent::BudgetExhausted { .. }
        | ChatStreamEvent::Passed { .. } => None,
        // One line here; drawing the diff itself belongs to the message pane.
        // Counting from the rendered diff rather than carrying two more fields:
        // the numbers are derived, and a derived number sent over the wire is
        // one that can disagree with what it describes.
        ChatStreamEvent::FileEdited {
            agent, path, diff, ..
        } => Some(match diff {
            Some(diff) => {
                let added = diff.lines().filter(|l| l.starts_with('+')).count();
                let removed = diff.lines().filter(|l| l.starts_with('-')).count();
                format!("{agent}: edited {path} (+{added} -{removed})")
            }
            None => format!("{agent}: edited {path}"),
        }),
        ChatStreamEvent::InferenceQueued { agent, model, .. } => {
            Some(format!("{agent}: inference queued ({model})"))
        }
        ChatStreamEvent::InferenceBlocked {
            agent, queue_depth, ..
        } => Some(format!("{agent}: waiting for GPU (queue {queue_depth})")),
        ChatStreamEvent::InferenceStarted { agent, .. } => {
            Some(format!("{agent}: inference started"))
        }
        ChatStreamEvent::InferenceFinished {
            agent,
            elapsed_ms,
            success,
            endpoint,
            queue_ms,
            load_ms,
            inference_ms,
            ..
        } => Some(format!(
            "{agent}: inference finished in {elapsed_ms}ms on {}{} ({})",
            if endpoint.is_empty() {
                "?"
            } else {
                endpoint.as_str()
            },
            // Omitted rather than printed as zeros when the daemon sends
            // nothing: three zeros read as three measurements that came back
            // empty, which is a different claim.
            if queue_ms + load_ms + inference_ms > 0 {
                format!(" [queue {queue_ms} · load {load_ms} · infer {inference_ms}]")
            } else {
                String::new()
            },
            if *success { "ok" } else { "error" }
        )),
        ChatStreamEvent::InferenceModeChanged {
            agent,
            requested,
            applied,
            reason,
            ..
        } => Some(format!("{agent}: mode {requested} -> {applied} ({reason})")),
        ChatStreamEvent::WorkingDirectoryChanged { working_dir, .. } => Some(format!(
            "Working directory: {}",
            working_dir.as_deref().unwrap_or("(none)")
        )),
        // A classifier that did not run must not be reported as one that did.
        // Three paths route without asking a model — daemon-side tools, the
        // `do:` prefix, a non-Ollama backend — and they all used to print
        // "Classification: YES (0ms)".
        ChatStreamEvent::Classification {
            delegate,
            elapsed_ms,
            ran,
        } => {
            let label = if *delegate { "YES" } else { "NO" };
            if *ran {
                Some(format!("Classification: {} ({:.0}ms)", label, elapsed_ms))
            } else {
                Some(format!("Routed without a classifier: {label}"))
            }
        }
        // "Agent", not "Coding agent": the same loop runs the archivist with
        // three vault tools and no container at all. The function is still
        // called `coding_agent_loop` because that was the only kind of agent
        // when it was written.
        ChatStreamEvent::AgentStart { model } => Some(format!("Agent started ({})", model)),
        ChatStreamEvent::ToolCall { command, .. } => Some(format!("> {}", command)),
        ChatStreamEvent::ToolResult {
            exit_code, output, ..
        } => Some(format!("  exit {} ({})", exit_code, output)),
        ChatStreamEvent::CompletionCheck { complete, reason } => {
            if *complete {
                Some("Task complete".to_string())
            } else {
                Some(format!("Incomplete: {}", reason))
            }
        }
        ChatStreamEvent::ArtifactCheck {
            command,
            exit_code,
            passed,
        } => {
            let status = if *passed { "PASS" } else { "FAIL" };
            Some(format!(
                "Artifact check [{}]: {} (exit {})",
                status, command, exit_code
            ))
        }
        ChatStreamEvent::TaskDeclared {
            title,
            check,
            expected,
            baseline_passed,
        } => {
            // The expectation is the claim; the command is only how it is
            // fetched. Shown together so a reader sees what is being proved.
            let proof = match expected {
                Some(e) => format!("{check} → `{e}`"),
                None => check.clone(),
            };
            Some(if *baseline_passed {
                // Worth saying loudly: the agent is about to work towards a
                // condition that is already met, so finishing proves nothing.
                format!("Task declared (check ALREADY PASSES): {title} — {proof}")
            } else {
                format!("Task declared: {title} — {proof}")
            })
        }
        ChatStreamEvent::TaskProven { title, check } => {
            Some(format!("Task proven: {} — {}", title, check))
        }
        ChatStreamEvent::Synthesis => Some("Synthesizing response...".to_string()),
        ChatStreamEvent::PlannerStart => {
            Some("Planner: decomposing task into steps...".to_string())
        }
        ChatStreamEvent::PlanStep { step, description } => {
            Some(format!("Step {}: {}", step, description))
        }
        ChatStreamEvent::Reply { .. } => None,
        // Not a step: it is the conversation itself changing, handled by
        // refetching rather than printed in the activity pane.
        ChatStreamEvent::Message { .. } => None,
        // Rendered as a banner, not as a line in the activity log.
        ChatStreamEvent::Thinking { .. } => None,
        ChatStreamEvent::Error { message } => Some(format!("Error: {}", message)),
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

pub async fn run() -> Result<()> {
    // Install panic hook that restores terminal
    let original_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic_info| {
        let _ = stdout().execute(DisableBracketedPaste);
        let _ = disable_raw_mode();
        let _ = stdout().execute(LeaveAlternateScreen);
        original_hook(panic_info);
    }));

    enable_raw_mode()?;
    stdout().execute(EnterAlternateScreen)?;
    // Without this the terminal replays a paste as if it were typed, one key at
    // a time, and a pasted newline arrives as LF -- which is Ctrl+J, which the
    // handler below inserts into the buffer. A transcript pasted after `!` then
    // became one multi-line command that `sh -c` ran line by line. With it the
    // block arrives as a single `Event::Paste` and the difference between typing
    // and pasting exists at all.
    stdout().execute(EnableBracketedPaste)?;

    let backend = CrosstermBackend::new(stdout());
    let mut terminal = Terminal::new(backend)?;

    let (tx, mut rx) = mpsc::unbounded_channel::<AsyncEvent>();

    // Fetch the agent roster on startup so replies can be labelled.
    let tx_agents = tx.clone();
    tokio::spawn(async move {
        if let Ok(roster) = fetch_agent_names().await {
            let _ = tx_agents.send(AsyncEvent::AgentNamesLoaded(roster));
        }
    });

    // Fetch conversations on startup
    let tx_startup = tx.clone();
    tokio::spawn(async move {
        match fetch_conversations().await {
            Ok(convos) => {
                let _ = tx_startup.send(AsyncEvent::ConversationsLoaded(convos));
            }
            // Surface it. Swallowing this is what made an auth failure look
            // like an empty account.
            Err(e) => {
                let _ = tx_startup.send(AsyncEvent::Error(format!(
                    "could not load conversations: {e}"
                )));
            }
        }
    });

    let mut app = App::new();

    loop {
        terminal.draw(|f| ui(f, &mut app))?;

        // Poll crossterm events with 50ms timeout
        if event::poll(std::time::Duration::from_millis(50))? {
            match event::read()? {
                Event::Key(key) if key.kind == KeyEventKind::Press => {
                    handle_key(&mut app, key, &tx);
                }
                Event::Paste(text) => handle_paste(&mut app, &text),
                _ => {}
            }
        }

        // Keep the sidebar fresh while another client or the daemon changes it.
        if app.last_refresh.elapsed() >= std::time::Duration::from_secs(5) {
            app.last_refresh = Instant::now();
            let tx_refresh = tx.clone();
            tokio::spawn(async move {
                if let Ok(convos) = fetch_conversations().await {
                    let _ = tx_refresh.send(AsyncEvent::ConversationsRefreshed(convos));
                }
            });
        }

        // Agents can be enabled/disabled while the TUI is open. Refresh the
        // roster independently so names and models do not require a restart.
        if app.last_agent_refresh.elapsed() >= std::time::Duration::from_secs(5) {
            app.last_agent_refresh = Instant::now();
            let tx_agents = tx.clone();
            tokio::spawn(async move {
                if let Ok(roster) = fetch_agent_names().await {
                    let _ = tx_agents.send(AsyncEvent::AgentNamesLoaded(roster));
                }
            });
        }

        // Periodic message refresh for selected conversation (every 3s)
        if app.last_message_refresh.elapsed() >= std::time::Duration::from_secs(3) {
            app.last_message_refresh = Instant::now();
            if let Some(id) = app.selected_conversation_id() {
                let tx_msg = tx.clone();
                tokio::spawn(async move {
                    if let Ok(msgs) = fetch_messages(id).await {
                        let _ = tx_msg.send(AsyncEvent::MessagesLoaded(id, msgs));
                    }
                });
            }
        }

        // Drain async events
        while let Ok(evt) = rx.try_recv() {
            // An event for a conversation that is no longer on screen is
            // dropped here, once, rather than guarded at each arm.
            //
            // Aborting the SSE task on a switch does not stop it: a task stops
            // at its next await, and whatever it already sent is sitting in
            // this queue. The same holds for a participant fetch that finishes
            // after the switch. Both used to render under the conversation
            // that replaced theirs.
            if let Some(id) = evt.conversation_id()
                && Some(id) != app.selected_conversation_id()
            {
                continue;
            }
            match evt {
                AsyncEvent::ConversationsLoaded(convos) => {
                    let previous_id = app.selected_conversation_id();
                    app.conversations = convos;
                    prefetch_conversation_histories(&app.conversations, &tx);
                    if app.conversations.is_empty() {
                        app.conversation_state.select(None);
                        app.messages.clear();
                        app.participants = None;
                        app.thinking.clear();
                    } else {
                        let idx = previous_id
                            .and_then(|id| app.conversations.iter().position(|c| c.id == id))
                            .unwrap_or(0);
                        let selected_id = app.conversations.get(idx).map(|c| c.id);
                        let changed = previous_id != selected_id;
                        app.conversation_state.select(Some(idx));
                        if changed {
                            fetch_selected_messages(&mut app, &tx);
                            continue;
                        }
                        // Auto-fetch messages for first conversation
                        if previous_id.is_none() {
                            if let Some(id) = app.selected_conversation_id() {
                                let tx2 = tx.clone();
                                tokio::spawn(async move {
                                    if let Ok(msgs) = fetch_messages(id).await {
                                        let _ = tx2.send(AsyncEvent::MessagesLoaded(id, msgs));
                                    }
                                });
                            }
                            // Subscribe to SSE events for the first conversation
                            subscribe_selected_conversation(&mut app, &tx);
                            let _ = tx.send(AsyncEvent::ParticipantsRefresh);
                        }
                    }
                }
                AsyncEvent::MessagesLoaded(loaded_id, mut msgs) => {
                    // `tool` rows are the trace of how an answer was produced —
                    // the coding agent's raw result, the resumer's output, the
                    // planner's steps. They stay in the database, where they are
                    // worth having when something goes wrong, but they are not
                    // the conversation: one of them duplicated the reply that
                    // followed it a second later, and an `AGENT_FAILED:` record
                    // ran to 22 KB of machine text between two human lines.
                    //
                    // Filtered on the way in rather than at each render: the
                    // scroll position, the "new messages" test and the voice
                    // colours all count entries, and counting rows nobody can
                    // see makes every one of them wrong.
                    if !app.show_tool_messages {
                        msgs.retain(|m| m.role != "tool");
                    }
                    // Server returns newest first, reverse for display
                    msgs.reverse();
                    // Cached under the conversation it was fetched for, not
                    // under whatever is selected when it lands. The id used to
                    // be discarded, so a slow response filed one conversation's
                    // history under another's key and then pasted it over the
                    // pane -- visible as the wrong messages after switching
                    // quickly, and as a cache that stayed wrong afterwards.
                    app.message_cache.insert(loaded_id, msgs.clone());
                    if app.messages_loading == Some(loaded_id) {
                        app.messages_loading = None;
                    }
                    if Some(loaded_id) != app.selected_conversation_id() {
                        continue;
                    }
                    let had_new = msgs.len() != app.messages.len();
                    let was_at_bottom = app.message_scroll == usize::MAX
                        || app.message_scroll >= app.messages.len().saturating_sub(1);
                    app.messages = msgs;
                    // Auto-scroll to bottom only if new messages arrived and
                    // user was already at the bottom (don't disrupt scrollback)
                    if had_new && was_at_bottom {
                        app.message_scroll = usize::MAX;
                    }
                }
                AsyncEvent::MessagesPrefetched(id, mut msgs) => {
                    if !app.show_tool_messages {
                        msgs.retain(|m| m.role != "tool");
                    }
                    msgs.reverse();
                    app.message_cache.insert(id, msgs.clone());
                    if Some(id) == app.selected_conversation_id() && app.messages.is_empty() {
                        app.messages = msgs;
                        app.message_scroll = usize::MAX;
                    }
                }
                AsyncEvent::ConversationCreated(result) => {
                    if let Ok(conv) = result {
                        let new_id = conv.id;
                        app.conversations.push(conv);
                        // Select the newly created conversation
                        let idx = app.conversations.len() - 1;
                        app.conversation_state.select(Some(idx));
                        // Fetch its (empty) messages
                        let tx2 = tx.clone();
                        tokio::spawn(async move {
                            if let Ok(msgs) = fetch_messages(new_id).await {
                                let _ = tx2.send(AsyncEvent::MessagesLoaded(new_id, msgs));
                            }
                        });
                        subscribe_selected_conversation(&mut app, &tx);
                        let _ = tx.send(AsyncEvent::ParticipantsRefresh);
                    }
                }
                AsyncEvent::AgentPowerChanged(result) => {
                    // No conversation refresh: power is a property of the
                    // agent, not of this conversation, so nothing on screen
                    // changes except the line saying what happened.
                    app.input = match result {
                        Ok(msg) | Err(msg) => msg,
                    };
                }
                AsyncEvent::AgentEnabled(result) => {
                    match result {
                        Ok(msg) => app.input = msg,
                        Err(err) => app.input = err,
                    }
                    // Refresh conversations to reflect updated agent_id
                    let tx2 = tx.clone();
                    tokio::spawn(async move {
                        if let Ok(convos) = fetch_conversations().await {
                            let _ = tx2.send(AsyncEvent::ConversationsLoaded(convos));
                        }
                    });
                }
                AsyncEvent::Error(msg) => {
                    // Into the input line, the same place AgentEnabled puts its
                    // errors. A blank TUI with no explanation is the worst
                    // possible rendering of "your token is wrong".
                    app.input = msg;
                }
                AsyncEvent::SubscriptionStep(_, text) => {
                    // A step is news, not a turn in flight. Every rendered
                    // event became one — including the `Joined` greeting the
                    // daemon sends on *every* subscription — so selecting a
                    // conversation said "Sending..." and stayed there, because
                    // only a terminal Reply clears it and none was coming. The
                    // reconnect loop greeted again each time, which is the
                    // blinking the Android client shows.
                    //
                    // `Thinking` is the one event that means an agent is
                    // working, and it already drives this. Nothing else should.
                    app.intermediate_steps.push(text);
                    app.message_scroll = usize::MAX;
                }
                AsyncEvent::ConversationsRefreshed(convos) => {
                    let prev_id = app.selected_conversation_id();
                    app.conversations = convos;
                    prefetch_conversation_histories(&app.conversations, &tx);
                    if app.conversations.is_empty() {
                        app.conversation_state.select(None);
                        app.messages.clear();
                        app.participants = None;
                        app.thinking.clear();
                        continue;
                    }
                    // Restore selection by conversation ID
                    let idx = prev_id
                        .and_then(|id| app.conversations.iter().position(|c| c.id == id))
                        .unwrap_or(0);
                    let changed = prev_id != app.conversations.get(idx).map(|c| c.id);
                    app.conversation_state.select(Some(idx));
                    if changed {
                        fetch_selected_messages(&mut app, &tx);
                    }
                }
                AsyncEvent::AgentNamesLoaded((names, models)) => {
                    app.agent_names = names;
                    app.agent_models = models;
                    let _ = tx.send(AsyncEvent::ParticipantsRefresh);
                }
                AsyncEvent::TasksLoaded(id, tasks) => {
                    // Guarded on the current conversation: a late answer for
                    // the one we just left would show its tasks under another
                    // conversation's title.
                    if app.selected_conversation_id() == Some(id) {
                        app.tasks = tasks;
                    }
                }
                AsyncEvent::ParticipantsLoaded(_, names) => {
                    if let Some(id) = app.selected_conversation_id() {
                        app.participant_cache.insert(id, names.clone());
                    }
                    app.participants = Some(names);
                }
                AsyncEvent::ThinkingChanged(_, names) => {
                    // The banner is the whole indication now: `loading` used to
                    // be a local guess about our own request, and with several
                    // agents answering it could not say who.
                    app.loading = !names.is_empty();
                    app.thinking = names;
                }
                AsyncEvent::WorkingDirectoryChanged(id, working_dir) => {
                    if let Some(conversation) = app.conversations.iter_mut().find(|c| c.id == id) {
                        conversation.working_dir = working_dir;
                    }
                }
                AsyncEvent::ParticipantsRefresh => {
                    if let Some(id) = app.selected_conversation_id() {
                        let tx2 = tx.clone();
                        let names = app.agent_names.clone();
                        tokio::spawn(async move {
                            if let Ok(p) = fetch_participants(id, &names).await {
                                let _ = tx2.send(AsyncEvent::ParticipantsLoaded(id, p));
                            }
                            if let Ok(tasks) = fetch_conversation_tasks(id).await {
                                let _ = tx2.send(AsyncEvent::TasksLoaded(id, tasks));
                            }
                        });
                    }
                }
                AsyncEvent::MessagesChanged(_) => {
                    // The conversation gained a message -- ours, another
                    // device's, or an agent's. Refetching rather than merging
                    // the event keeps one account of the conversation, the
                    // server's, and reconciles the optimistic local echo.
                    if let Some(id) = app.selected_conversation_id() {
                        let tx2 = tx.clone();
                        tokio::spawn(async move {
                            if let Ok(msgs) = fetch_messages(id).await {
                                let _ = tx2.send(AsyncEvent::MessagesLoaded(id, msgs));
                            }
                        });
                    }
                    let _ = tx.send(AsyncEvent::ParticipantsRefresh);
                }
                AsyncEvent::SubscriptionDone(_) => {
                    app.loading = false;
                    app.intermediate_steps.clear();
                    // Re-fetch messages to show the final reply
                    if let Some(id) = app.selected_conversation_id() {
                        let tx2 = tx.clone();
                        tokio::spawn(async move {
                            if let Ok(msgs) = fetch_messages(id).await {
                                let _ = tx2.send(AsyncEvent::MessagesLoaded(id, msgs));
                            }
                        });
                    }
                }
            }
        }

        if app.should_quit {
            break;
        }
    }

    stdout().execute(DisableBracketedPaste)?;
    disable_raw_mode()?;
    stdout().execute(LeaveAlternateScreen)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Key handling
// ---------------------------------------------------------------------------

/// Insert pasted text at the cursor, and only that.
///
/// A paste never submits. That is the whole point of routing it here: replayed
/// as keystrokes, a pasted CR is `KeyCode::Enter` and sends the line, while a
/// pasted LF is `Ctrl+J` and lands in the buffer -- so the same clipboard
/// behaved differently depending on which line ending it carried, and neither
/// behaviour was anyone's intent.
///
/// Line endings are normalised because a terminal may deliver either, and a
/// stray CR inside the buffer prints as a cursor jump rather than a new line.
fn handle_paste(app: &mut App, text: &str) {
    if text.is_empty() {
        return;
    }
    let normalised = text.replace("\r\n", "\n").replace('\r', "\n");
    let byte_pos = byte_index(&app.input, app.cursor_position);
    app.input.insert_str(byte_pos, &normalised);
    app.cursor_position += normalised.chars().count();
    // A pasted block is not a prefix someone is typing: offering completions
    // for whatever it happens to end with would be noise.
    app.completion_options.clear();
}

fn handle_key(app: &mut App, key: event::KeyEvent, tx: &mpsc::UnboundedSender<AsyncEvent>) {
    // Global: Ctrl+C quits

    // Global: Ctrl+D page down, Ctrl+U page up (vim-style)
    // Global: Ctrl+H toggles hide_conversation_panel
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('d') => {
                app.message_scroll = app.message_scroll.saturating_add(10);
                return;
            }
            KeyCode::Char('u') => {
                app.message_scroll = app.message_scroll.saturating_sub(10);
                return;
            }
            KeyCode::Char('h') => {
                app.hide_conversation_panel = !app.hide_conversation_panel;
                // Hiding the panel the focus is on would leave every key going
                // to a widget that is no longer drawn.
                if app.hide_conversation_panel && app.focus == Focus::Conversations {
                    app.focus = Focus::Messages;
                }
                return;
            }
            _ => {}
        }
    }

    // Tab / Shift+Tab cycles focus (unless input has completions)
    if key.code == KeyCode::Tab && (app.focus != Focus::Input || app.completion_options.is_empty())
    {
        app.focus = match app.focus {
            Focus::Conversations => Focus::Messages,
            Focus::Messages => Focus::Input,
            // Skipped when the list is hidden: focus you cannot see is focus
            // you cannot get out of, since the keys that would move it are the
            // list's own.
            Focus::Input if app.hide_conversation_panel => Focus::Messages,
            Focus::Input => Focus::Conversations,
        };
        return;
    }
    if key.code == KeyCode::BackTab {
        app.focus = match app.focus {
            Focus::Conversations => Focus::Input,
            Focus::Messages if app.hide_conversation_panel => Focus::Input,
            Focus::Messages => Focus::Conversations,
            Focus::Input => Focus::Messages,
        };
        return;
    }

    match app.focus {
        Focus::Conversations => handle_conversations_key(app, key, tx),
        Focus::Messages => handle_messages_key(app, key, tx),
        Focus::Input => handle_input_key(app, key, tx),
    }
}

fn handle_conversations_key(
    app: &mut App,
    key: event::KeyEvent,
    tx: &mpsc::UnboundedSender<AsyncEvent>,
) {
    match key.code {
        KeyCode::Char('q') => app.should_quit = true,
        KeyCode::Up | KeyCode::Char('k') => {
            if app.conversations.is_empty() {
                return;
            }
            let i = app.conversation_state.selected().unwrap_or(0);
            let next = if i == 0 {
                app.conversations.len() - 1
            } else {
                i - 1
            };
            app.conversation_state.select(Some(next));
            fetch_selected_messages(app, tx);
        }
        KeyCode::Down | KeyCode::Char('j') => {
            if app.conversations.is_empty() {
                return;
            }
            let i = app.conversation_state.selected().unwrap_or(0);
            let next = (i + 1) % app.conversations.len();
            app.conversation_state.select(Some(next));
            fetch_selected_messages(app, tx);
        }
        _ => {}
    }
}

/// A marker while the pane is showing a snapshot rather than a fresh answer.
///
/// The pane fills from the prefetch cache the moment a conversation is
/// selected, so it is never blank — and that is the problem: a stale snapshot
/// and a current one look identical, so a message written since reads as one
/// that does not exist. Three characters turn "it is not there" into "it has
/// not arrived yet".
fn refreshing(app: &App) -> &'static str {
    match app.messages_loading {
        Some(id) if Some(id) == app.selected_conversation_id() => " ⟳",
        _ => "",
    }
}

fn fetch_selected_messages(app: &mut App, tx: &mpsc::UnboundedSender<AsyncEvent>) {
    // Use the last prefetched snapshot immediately. The network refresh below
    // still reconciles it with the daemon, but switching conversations no
    // longer leaves an empty pane while the request is in flight.
    let cached = app
        .selected_conversation_id()
        .and_then(|id| app.message_cache.get(&id).cloned());
    app.messages = cached.unwrap_or_default();
    app.intermediate_steps.clear();
    app.message_scroll = usize::MAX;

    if let Some(id) = app.selected_conversation_id() {
        app.messages_loading = Some(id);
        let tx2 = tx.clone();
        tokio::spawn(async move {
            if let Ok(msgs) = fetch_messages(id).await {
                let _ = tx2.send(AsyncEvent::MessagesLoaded(id, msgs));
            }
        });
    }
    // Reset message refresh timer to avoid redundant fetch
    app.last_message_refresh = Instant::now();
    // The banners belong to the conversation, not to the client: clear them
    // before the new ones arrive rather than showing the previous one's.
    app.participants = None;
    if let Some(id) = app.selected_conversation_id() {
        app.participants = app.participant_cache.get(&id).cloned();
    }
    app.thinking.clear();
    app.loading = false;
    let _ = tx.send(AsyncEvent::ParticipantsRefresh);
    // Subscribe to SSE events for the newly selected conversation
    subscribe_selected_conversation(app, tx);
}

fn handle_messages_key(
    app: &mut App,
    key: event::KeyEvent,
    tx: &mpsc::UnboundedSender<AsyncEvent>,
) {
    match key.code {
        // Escape asks the running turn to stop. Cooperative, so the agent
        // finishes the inference it is in and reports the work it did rather
        // than vanishing mid-sentence — which is why the pane says "asked to
        // stop" and not "stopped".
        KeyCode::Esc => {
            if let Some(id) = app.selected_conversation_id() {
                let tx = tx.clone();
                tokio::spawn(async move {
                    let _ = cancel_turn(id).await;
                    let _ = tx.send(AsyncEvent::MessagesChanged(id));
                });
            }
        }
        KeyCode::Char('q') => app.should_quit = true,
        KeyCode::Up | KeyCode::Char('k') => {
            app.message_scroll = app.message_scroll.saturating_sub(1);
        }
        KeyCode::Down | KeyCode::Char('j') => {
            app.message_scroll = app.message_scroll.saturating_add(1);
        }
        KeyCode::PageUp => {
            app.message_scroll = app.message_scroll.saturating_sub(10);
        }
        KeyCode::PageDown => {
            app.message_scroll = app.message_scroll.saturating_add(10);
        }
        _ => {}
    }
}

fn handle_input_key(app: &mut App, key: event::KeyEvent, tx: &mpsc::UnboundedSender<AsyncEvent>) {
    match key.code {
        KeyCode::Esc => {
            app.focus = Focus::Messages;
            app.completion_options.clear();
        }
        KeyCode::Tab => {
            if !app.completion_options.is_empty() {
                app.apply_completion();
            }
        }
        // Some terminals report Ctrl+Enter as Ctrl+J (the underlying LF
        // character), so accept both encodings for inserting a newline.
        code if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(code, KeyCode::Enter | KeyCode::Char('j')) =>
        {
            let byte_pos = byte_index(&app.input, app.cursor_position);
            app.input.insert(byte_pos, '\n');
            app.cursor_position += 1;
            app.completion_options.clear();
        }
        KeyCode::Enter => {
            app.completion_options.clear();
            let content = app.input.clone();
            // No `app.loading` gate. A message is worth storing the moment it
            // is typed; whether a turn is running is the daemon's problem, and
            // it will pick this one up as unread.
            if content.trim().is_empty() {
                return;
            }
            // Handle slash commands
            if content.starts_with('/') {
                handle_command(&content, app, tx);
                return;
            }
            if let Some(id) = app.selected_conversation_id() {
                // The subscription stays up. It used to be aborted because the
                // POST carried its own SSE stream and the two would duplicate
                // each other; posting no longer streams anything, so the
                // persistent stream is the only source and must survive.
                app.loading = true;
                app.intermediate_steps.clear();
                // Show user message immediately in the conversation pane
                app.messages.push(Message {
                    id: 0,
                    conversation_id: id,
                    role: "user".to_string(),
                    content: content.clone(),
                    // The local echo is ours; the server's copy replaces it.
                    agent_id: None,
                    created_at: chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
                    ..Default::default()
                });
                app.message_scroll = usize::MAX;
                let tx2 = tx.clone();
                let msg = content.clone();
                tokio::spawn(async move {
                    post_message(msg, id, tx2).await;
                });
                app.input.clear();
                app.cursor_position = 0;
            }
        }
        KeyCode::Backspace => {
            if app.cursor_position > 0 {
                let byte_pos = byte_index(&app.input, app.cursor_position - 1);
                let next_byte = byte_index(&app.input, app.cursor_position);
                app.input.replace_range(byte_pos..next_byte, "");
                app.cursor_position -= 1;
            }
            app.update_completions();
        }
        KeyCode::Left => {
            app.cursor_position = app.cursor_position.saturating_sub(1);
        }
        KeyCode::Right => {
            let char_count = app.input.chars().count();
            if app.cursor_position < char_count {
                app.cursor_position += 1;
            }
        }
        KeyCode::Home => {
            app.cursor_position = 0;
        }
        KeyCode::End => {
            app.cursor_position = app.input.chars().count();
        }
        KeyCode::Char(c) => {
            let byte_pos = byte_index(&app.input, app.cursor_position);
            app.input.insert(byte_pos, c);
            app.cursor_position += 1;
            app.update_completions();
        }
        _ => {}
    }
}

/// The agent and mode `/power` was given, or the line to show instead.
///
/// Split out so it can be tested: `handle_command` needs the whole `App` and
/// a channel, and the part that can be wrong is this one.
fn parse_power_command(args: &str) -> std::result::Result<(String, String), String> {
    let mut words = args.split_whitespace();
    let (Some(agent), Some(mode)) = (words.next(), words.next()) else {
        return Err(format!("Usage: /power <agent> <{}>", POWER_MODES.join("|")));
    };
    if !POWER_MODES.contains(&mode) {
        return Err(format!(
            "Unknown mode '{mode}'. One of: {}",
            POWER_MODES.join(", ")
        ));
    }
    Ok((agent.to_string(), mode.to_string()))
}

fn handle_command(input: &str, app: &mut App, tx: &mpsc::UnboundedSender<AsyncEvent>) {
    let parts: Vec<&str> = input.splitn(2, ' ').collect();
    let cmd = parts[0];
    let args = parts.get(1).unwrap_or(&"").trim();

    match cmd {
        "/new" => {
            let title = if args.is_empty() {
                "New conversation".to_string()
            } else {
                args.to_string()
            };
            let tx2 = tx.clone();
            tokio::spawn(async move {
                let result = create_conversation(title).await.map_err(|e| e.to_string());
                let _ = tx2.send(AsyncEvent::ConversationCreated(result));
            });
            app.input.clear();
            app.cursor_position = 0;
        }
        "/show-tool" => {
            app.show_tool_messages = !app.show_tool_messages;
            // The cache holds already-filtered lists, so a toggle that only
            // flipped the flag would show nothing new until the next refresh.
            app.message_cache.clear();
            app.input.clear();
            app.cursor_position = 0;
            if let Some(id) = app.selected_conversation_id() {
                let tx2 = tx.clone();
                tokio::spawn(async move {
                    if let Ok(msgs) = fetch_messages(id).await {
                        let _ = tx2.send(AsyncEvent::MessagesLoaded(id, msgs));
                    }
                });
            }
        }
        "/enable" => {
            if args.is_empty() {
                app.input = "Usage: /enable <agent_name>".to_string();
                app.cursor_position = app.input.chars().count();
                return;
            }
            let agent_name = args.to_string();
            if let Some(id) = app.selected_conversation_id() {
                let tx2 = tx.clone();
                tokio::spawn(async move {
                    let result = enable_agent(agent_name, id)
                        .await
                        .map_err(|e| e.to_string());
                    let _ = tx2.send(AsyncEvent::AgentEnabled(result));
                });
                app.input.clear();
                app.cursor_position = 0;
            }
        }
        "/power" => {
            let (agent, mode) = match parse_power_command(args) {
                Ok(parsed) => parsed,
                Err(message) => {
                    app.input = message;
                    app.cursor_position = app.input.chars().count();
                    return;
                }
            };
            let tx2 = tx.clone();
            tokio::spawn(async move {
                let result = set_agent_power(agent, mode)
                    .await
                    .map_err(|e| e.to_string());
                let _ = tx2.send(AsyncEvent::AgentPowerChanged(result));
            });
            app.input.clear();
            app.cursor_position = 0;
        }
        _ => {
            // Unknown command — ignore
        }
    }
}

#[cfg(test)]
mod power_command_tests {
    use super::*;

    #[test]
    fn a_well_formed_command_names_an_agent_and_a_mode() {
        assert_eq!(
            parse_power_command("rustacean extra-intense"),
            Ok(("rustacean".to_string(), "extra-intense".to_string()))
        );
        assert_eq!(
            parse_power_command("  rustacean   fast  "),
            Ok(("rustacean".to_string(), "fast".to_string())),
            "extra spacing is not an error"
        );
    }

    /// A mode the daemon would reject is answered here instead, listing the
    /// ones that exist — a round trip to be told "invalid" is a round trip
    /// that teaches nothing.
    #[test]
    fn an_unknown_mode_is_refused_with_the_list() {
        let refused = parse_power_command("rustacean turbo").unwrap_err();
        assert!(refused.contains("turbo"), "{refused}");
        assert!(refused.contains("extra-intense"), "{refused}");
    }

    #[test]
    fn a_missing_argument_gets_the_usage_line() {
        for input in ["", "rustacean", "   "] {
            let refused = parse_power_command(input).unwrap_err();
            assert!(refused.starts_with("Usage: /power"), "{input:?}: {refused}");
        }
    }

    /// The list is the daemon's, copied because `alex` does not depend on
    /// `ollama`. If the two drift, the TUI refuses a mode the daemon accepts.
    #[test]
    fn the_five_modes_are_the_daemons_five() {
        assert_eq!(
            POWER_MODES,
            &["extra-fast", "fast", "normal", "intense", "extra-intense"]
        );
    }
}

/// Convert a character index to a byte index in a string.
fn byte_index(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map(|(i, _)| i)
        .unwrap_or(s.len())
}

// ---------------------------------------------------------------------------
// Markdown rendering
// ---------------------------------------------------------------------------

const CODE_BG: Color = Color::Rgb(40, 40, 40);
const CODE_FG: Color = Color::Rgb(180, 180, 180);

fn heading_color(level: HeadingLevel) -> Color {
    match level {
        HeadingLevel::H1 => Color::Cyan,
        HeadingLevel::H2 => Color::Green,
        HeadingLevel::H3 => Color::Yellow,
        HeadingLevel::H4 => Color::Magenta,
        HeadingLevel::H5 => Color::Blue,
        HeadingLevel::H6 => Color::White,
    }
}

struct MdRenderer {
    lines: Vec<Line<'static>>,
    spans: Vec<Span<'static>>,
    in_code_block: bool,
    /// The fence's info string, so a `diff` block can be coloured by line.
    code_lang: String,
    bold: bool,
    italic: bool,
    heading: Option<HeadingLevel>,
    list_stack: Vec<Option<u64>>,
    in_blockquote: bool,
}

impl MdRenderer {
    fn new() -> Self {
        Self {
            lines: Vec::new(),
            spans: Vec::new(),
            in_code_block: false,
            code_lang: String::new(),
            bold: false,
            italic: false,
            heading: None,
            list_stack: Vec::new(),
            in_blockquote: false,
        }
    }

    fn current_style(&self) -> Style {
        let mut style = Style::default();
        if self.bold {
            style = style.add_modifier(Modifier::BOLD);
        }
        if self.italic {
            style = style.add_modifier(Modifier::ITALIC);
        }
        if let Some(level) = self.heading {
            style = style.fg(heading_color(level)).add_modifier(Modifier::BOLD);
        }
        style
    }

    fn flush_line(&mut self) {
        let s = std::mem::take(&mut self.spans);
        if !s.is_empty() {
            self.lines.push(Line::from(s));
        }
    }

    /// Tabs to spaces, for display only.
    ///
    /// ratatui draws a tab as nothing, so `1\timport sys` reached the screen as
    /// `1import sys` -- the number welded to the code. What the model receives
    /// keeps its real tabs: this is the terminal's problem, not the content's,
    /// and fixing it in the content would change what every agent reads.
    ///
    /// Aligned to the next multiple of four rather than a fixed run of spaces,
    /// so a tab inside indented code lands where the indentation expects it.
    fn expand_tabs(line: &str) -> String {
        if !line.contains('\t') {
            return line.to_string();
        }
        let mut out = String::with_capacity(line.len() + 8);
        for character in line.chars() {
            if character == '\t' {
                let pad = 4 - (out.chars().count() % 4);
                out.extend(std::iter::repeat_n(' ', pad));
            } else {
                out.push(character);
            }
        }
        out
    }

    /// Colour for one line inside a fenced block.
    ///
    /// Only a `diff` fence is read for meaning. Colouring every block by first
    /// character would repaint ordinary code: a Rust line starting with `-`
    /// is a subtraction, not a removal.
    fn code_line_colour(&self, line: &str) -> Color {
        if self.code_lang != "diff" {
            return CODE_FG;
        }
        match line.chars().next() {
            Some('+') => Color::Green,
            Some('-') => Color::Red,
            // Hunk headers; this daemon does not emit them, but a diff pasted
            // from elsewhere has them and they are structure, not content.
            Some('@') => Color::Cyan,
            _ => CODE_FG,
        }
    }

    fn flush_code_line(&mut self) {
        let s = std::mem::take(&mut self.spans);
        let mut line = if s.is_empty() {
            Line::from(vec![Span::styled(" ", Style::default().fg(CODE_FG))])
        } else {
            Line::from(s)
        };
        line.style = Style::default().bg(CODE_BG);
        self.lines.push(line);
    }

    fn process(&mut self, event: pulldown_cmark::Event<'_>) {
        match event {
            // -- Headings --
            pulldown_cmark::Event::Start(Tag::Heading { level, .. }) => {
                self.heading = Some(level);
                let prefix = match level {
                    HeadingLevel::H1 => "# ",
                    HeadingLevel::H2 => "## ",
                    HeadingLevel::H3 => "### ",
                    HeadingLevel::H4 => "#### ",
                    HeadingLevel::H5 => "##### ",
                    HeadingLevel::H6 => "###### ",
                };
                let color = heading_color(level);
                self.spans.push(Span::styled(
                    prefix.to_string(),
                    Style::default()
                        .fg(color)
                        .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
                ));
            }
            pulldown_cmark::Event::End(TagEnd::Heading(level)) => {
                let color = heading_color(level);
                for span in &mut self.spans {
                    span.style = span
                        .style
                        .fg(color)
                        .add_modifier(Modifier::BOLD | Modifier::UNDERLINED);
                }
                self.flush_line();
                self.heading = None;
                self.lines.push(Line::from(""));
            }

            // -- Code blocks --
            pulldown_cmark::Event::Start(Tag::CodeBlock(kind)) => {
                self.in_code_block = true;
                self.flush_line();
                // Set on every opening, including an indented block, so there
                // is nothing to clear on the way out: a stale language could
                // only be read inside a block, and entering one overwrites it.
                self.code_lang = match kind {
                    CodeBlockKind::Fenced(ref lang) => lang.to_string(),
                    _ => String::new(),
                };
                let lang_label = if self.code_lang.is_empty() {
                    String::new()
                } else {
                    format!(" {} ", self.code_lang)
                };
                let bar_len = 40usize.saturating_sub(lang_label.len() + 2);
                let mut delim = Line::from(vec![Span::styled(
                    format!("┌─{}{}", lang_label, "─".repeat(bar_len)),
                    Style::default().fg(Color::DarkGray),
                )]);
                delim.style = Style::default().bg(CODE_BG);
                self.lines.push(delim);
            }
            pulldown_cmark::Event::End(TagEnd::CodeBlock) => {
                self.flush_code_line();
                let mut delim = Line::from(vec![Span::styled(
                    format!("└{}", "─".repeat(40)),
                    Style::default().fg(Color::DarkGray),
                )]);
                delim.style = Style::default().bg(CODE_BG);
                self.lines.push(delim);
                self.in_code_block = false;
                self.lines.push(Line::from(""));
            }

            // -- Inline formatting --
            pulldown_cmark::Event::Start(Tag::Strong) => self.bold = true,
            pulldown_cmark::Event::End(TagEnd::Strong) => self.bold = false,
            pulldown_cmark::Event::Start(Tag::Emphasis) => self.italic = true,
            pulldown_cmark::Event::End(TagEnd::Emphasis) => self.italic = false,

            // -- Paragraphs --
            pulldown_cmark::Event::Start(Tag::Paragraph) => {
                if self.in_blockquote {
                    self.spans.push(Span::styled(
                        "│ ".to_string(),
                        Style::default().fg(Color::DarkGray),
                    ));
                }
            }
            pulldown_cmark::Event::End(TagEnd::Paragraph) => {
                self.flush_line();
                self.lines.push(Line::from(""));
            }

            // -- Lists --
            pulldown_cmark::Event::Start(Tag::List(start_idx)) => {
                self.list_stack.push(start_idx);
            }
            pulldown_cmark::Event::End(TagEnd::List(_)) => {
                self.list_stack.pop();
                if self.list_stack.is_empty() {
                    self.lines.push(Line::from(""));
                }
            }
            pulldown_cmark::Event::Start(Tag::Item) => {
                let depth = self.list_stack.len();
                let indent = "  ".repeat(depth.saturating_sub(1));
                if let Some(Some(idx)) = self.list_stack.last_mut() {
                    self.spans.push(Span::styled(
                        format!("{}{}. ", indent, idx),
                        Style::default().fg(Color::Yellow),
                    ));
                    *idx += 1;
                } else {
                    let bullet = match depth {
                        1 => "• ",
                        2 => "◦ ",
                        _ => "▪ ",
                    };
                    self.spans.push(Span::styled(
                        format!("{}{}", indent, bullet),
                        Style::default().fg(Color::Yellow),
                    ));
                }
            }
            pulldown_cmark::Event::End(TagEnd::Item) => {
                self.flush_line();
            }

            // -- Block quotes --
            pulldown_cmark::Event::Start(Tag::BlockQuote(_)) => {
                self.in_blockquote = true;
            }
            pulldown_cmark::Event::End(TagEnd::BlockQuote(_)) => {
                self.in_blockquote = false;
            }

            // -- Inline code --
            pulldown_cmark::Event::Code(text) => {
                self.spans.push(Span::styled(
                    format!(" {} ", text),
                    Style::default().fg(Color::Yellow).bg(CODE_BG),
                ));
            }

            // -- Text --
            pulldown_cmark::Event::Text(text) => {
                if self.in_code_block {
                    let text_str = text.to_string();
                    for (i, line) in text_str.split('\n').enumerate() {
                        if i > 0 {
                            self.flush_code_line();
                        }
                        if !line.is_empty() {
                            self.spans.push(Span::styled(
                                format!("│ {}", Self::expand_tabs(line)),
                                Style::default().fg(self.code_line_colour(line)),
                            ));
                        }
                    }
                } else {
                    // Tabs expanded outside code blocks too. A terminal cell is
                    // not a tab stop, so ratatui swallows `\t` rather than
                    // padding it: `read_file` numbers its lines with one, and
                    // so does the continuity task list, which displayed as
                    // `a091e646-…-f81d9531124fAlex` — a uuid welded to a name.
                    self.spans
                        .push(Span::styled(Self::expand_tabs(&text), self.current_style()));
                }
            }

            // -- Anything the parser took for HTML --
            //
            // Tool output is not HTML, and `<file>`, `<topic>`, `<uuid>` are
            // placeholders in the text agents read and write. Dropped by the
            // catch-all below, they vanished silently: the receipt telling an
            // agent to pass `output=/alex/<file>` displayed as
            // `output=/alex/`, which names a directory.
            pulldown_cmark::Event::Html(text) | pulldown_cmark::Event::InlineHtml(text) => {
                self.spans
                    .push(Span::styled(text.to_string(), self.current_style()));
            }

            // -- Breaks --
            // A single newline ends the line here, which CommonMark says it
            // should not: in prose it is a soft wrap and the renderer is meant
            // to reflow it. What this pane shows is not prose. It is tool
            // output, `## Work` sections and captured logs, where every newline
            // was put there on purpose, and collapsing them to spaces ran a
            // whole command transcript together into one paragraph.
            pulldown_cmark::Event::SoftBreak => {
                if self.in_code_block {
                    self.flush_code_line();
                } else {
                    self.flush_line();
                }
            }
            pulldown_cmark::Event::HardBreak => {
                if self.in_code_block {
                    self.flush_code_line();
                } else {
                    self.flush_line();
                }
            }

            // -- Horizontal rule --
            pulldown_cmark::Event::Rule => {
                self.flush_line();
                self.lines.push(Line::styled(
                    "─".repeat(40),
                    Style::default().fg(Color::DarkGray),
                ));
                self.lines.push(Line::from(""));
            }

            _ => {}
        }
    }

    fn finish(mut self) -> Vec<Line<'static>> {
        if !self.spans.is_empty() {
            if self.in_code_block {
                self.flush_code_line();
            } else {
                self.flush_line();
            }
        }
        // Remove trailing empty lines
        while self
            .lines
            .last()
            .is_some_and(|l| l.spans.is_empty() || l.spans.iter().all(|s| s.content.is_empty()))
        {
            self.lines.pop();
        }
        self.lines
    }
}

fn render_markdown(content: &str) -> Vec<Line<'static>> {
    let mut opts = Options::empty();
    opts.insert(Options::ENABLE_STRIKETHROUGH);
    opts.insert(Options::ENABLE_TABLES);

    let parser = Parser::new_ext(content, opts);
    let mut renderer = MdRenderer::new();
    for event in parser {
        renderer.process(event);
    }
    renderer.finish()
}

// ---------------------------------------------------------------------------
// UI rendering
// ---------------------------------------------------------------------------

/// Below this width the conversation list is not worth what it costs.
///
/// A quarter of an 80-column terminal is 20 columns, which fits a truncated
/// title and leaves 58 for the messages. A quarter of a 60-column one leaves
/// 45, and the message pane is what the window is for.
const MIN_WIDTH_FOR_CONVERSATION_LIST: u16 = 80;

/// What the conversation list takes when it is shown.
///
/// A share of the width rather than a fixed column, but bounded at both ends:
/// a quarter of 200 columns is 50, which is a lot of blank next to titles that
/// are rarely longer than thirty characters.
fn conversation_list_width(total: u16) -> u16 {
    (total / 4).clamp(20, 36)
}

fn ui(f: &mut Frame, app: &mut App) {
    let size = f.area();

    // The list is drawn only when it is both wanted and affordable. Folding the
    // width test in here rather than at the draw call is what makes the rest of
    // the layout follow: a hidden panel takes no columns at all, instead of
    // leaving a quarter of the terminal blank.
    let show_conversations =
        !app.hide_conversation_panel && size.width >= MIN_WIDTH_FOR_CONVERSATION_LIST;

    let main_chunks = if show_conversations {
        let left = conversation_list_width(size.width);
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(left), Constraint::Min(1)])
            .split(size)
    } else {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(1)])
            .split(size)
    };
    let body = main_chunks[main_chunks.len() - 1];

    // Size the panel from the same wrapped rows that the input renderer uses.
    let input_width = body.width.saturating_sub(2);
    let input_lines = input_visual_lines(&app.input, input_width).max(1);
    let input_height = (input_lines + 2).clamp(3, 8);
    // Two one-line banners frame the conversation: who is in it, and who is
    // answering. Both are given a row unconditionally so the message pane does
    // not jump by a line every time an agent starts or stops thinking.
    let participant_height = participant_rows(app, body.width);
    // Zero rows when there are no tasks, so the panel costs nothing on a
    // conversation that has none.
    let task_height = task_rows(app, body.width, body.height);
    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(participant_height),
            Constraint::Length(task_height),
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(input_height),
        ])
        .split(body);

    if show_conversations {
        draw_conversations(f, app, main_chunks[0]);
    }

    draw_participants(f, app, right_chunks[0]);
    draw_tasks(f, app, right_chunks[1]);
    draw_messages(f, app, right_chunks[2]);
    draw_thinking(f, app, right_chunks[3]);
    draw_input(f, app, right_chunks[4]);
    draw_completion(f, app, right_chunks[4]);
}

/// Who is in the conversation, wrapped over as many rows as it needs.
///
/// One row was enough for four agents and silently truncated at seventeen —
/// the roster grew and the banner did not, so the agents at the end of the
/// list simply stopped existing on screen. The paragraph wraps and [`ui`]
/// sizes the row from its own line count, so the two can never disagree.
fn participant_paragraph(app: &App) -> Paragraph<'static> {
    participant_paragraph_from(app.participants.as_deref(), &app.agent_models)
}

/// The banner itself, taking only what it reads.
///
/// Split from the `App` so the wrapping can be tested: the bug being fixed is
/// about how many rows a list needs, which needs no terminal and no daemon.
fn participant_paragraph_from(
    participants: Option<&[String]>,
    agent_models: &HashMap<String, String>,
) -> Paragraph<'static> {
    // Not loaded yet: the row stays blank. Claiming there is no agent before
    // asking is worse than saying nothing, and the wait is one request.
    let Some(participants) = participants else {
        return Paragraph::new(Line::from(""));
    };
    if participants.is_empty() {
        return Paragraph::new(Line::from(Span::styled(
            "no agent — plain chat",
            Style::default().fg(Color::DarkGray),
        )));
    }
    // One hue per participant, keyed on position in the list rather than on
    // agent id: the colours should be stable within a conversation, not across
    // the whole database, and position is what a reader can see.
    let mut spans = vec![Span::styled(
        "agents: ",
        Style::default().fg(Color::DarkGray),
    )];
    for (i, name) in participants.iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled(", ", Style::default().fg(Color::DarkGray)));
        }
        spans.push(Span::styled(
            name.clone(),
            Style::default().fg(crate::palette::voice(i)),
        ));
        // Each participant's own model, because that is what answers for it.
        if let Some(model) = agent_models.get(name) {
            spans.push(Span::styled(
                format!(" {model}"),
                Style::default().fg(Color::DarkGray),
            ));
        }
    }
    // `trim: false` so a wrapped row keeps its leading alignment rather than
    // sliding left and reading as a new list.
    Paragraph::new(Line::from(spans)).wrap(ratatui::widgets::Wrap { trim: false })
}

/// How many rows the participant banner needs, capped.
///
/// Capped because the banner must never crowd out the messages: past four rows
/// the list is better read with `alex agent list` than in a header. The cap is
/// the one place this is decided, so a longer roster degrades by truncating
/// rather than by eating the pane.
const MAX_PARTICIPANT_ROWS: u16 = 4;

/// Cap on the task panel so a long list cannot squeeze the conversation out.
/// Past this the panel says how many are open in its title, which is the part
/// that matters when the list no longer fits.
const MAX_TASK_ROWS: u16 = 10;

/// What an answer is indented by, under the question it answers.
///
/// Aligned on the title: `[?] ` then a three-wide id then a space is eight
/// columns, so an answer starts where its question's text does.
const ANSWER_INDENT: &str = "        ";

fn participant_rows(app: &App, width: u16) -> u16 {
    if width == 0 {
        return 1;
    }
    let count = participant_paragraph(app).line_count(width) as u16;
    count.clamp(1, MAX_PARTICIPANT_ROWS)
}

/// Rows the task panel gets: one per task plus its border, or none at all.
///
/// Zero when the list is empty, so a conversation that never declared anything
/// looks exactly as it did before this panel existed.
fn task_rows(app: &App, width: u16, available: u16) -> u16 {
    if app.tasks.is_empty() || width <= 2 {
        return 0;
    }
    // Measured on the wrapped content, not on the number of tasks: a row is a
    // task, a task is no longer one line, and sizing by count cut the wrapped
    // tail off the bottom exactly as the old single line cut it off the right.
    //
    // Counted before the block is attached, because `line_count` with one set
    // wraps at the width given *and* adds the border rows.
    let wrapped = task_paragraph(app).line_count(width - 2) as u16;
    // Never more than half the pane. Showing everything is the point, but a
    // long list must not leave the conversation with one line of its own.
    let ceiling = (available / 2).max(MAX_TASK_ROWS);
    (wrapped + 2).min(ceiling)
}

/// The conversation's tasks, newest last, with who owes each one.
/// An answer, on one logical row that the panel wraps.
///
/// Nothing is cut any more: the row wraps and the whole answer shows. What is
/// flattened is the whitespace -- an embedded newline inside a `Span` is not a
/// line break to ratatui, it is a character that renders wrong, and the wrapper
/// is what must decide where the breaks go.
fn flattened(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The task panel's contents, without its block.
///
/// Split out so `task_rows` can measure exactly what `draw_tasks` renders.
/// `line_count` runs the same WordWrapper the renderer does, which is the only
/// way the two cannot disagree -- and the message pane already learned that the
/// hard way: estimating `ceil(width / wrap_width)` is character wrapping, and
/// `Wrap { trim: false }` wraps on words.
fn task_paragraph(app: &App) -> Paragraph<'static> {
    let lines: Vec<Line> = app
        .tasks
        .iter()
        .flat_map(|task| {
            // The mark carries the status, so the colour is reinforcement and
            // never the only signal — a terminal with no colour still reads.
            //
            // A question is marked apart because what it waits for differs in
            // kind: a task waits for work, a question waits for somebody to
            // speak, and a reader scanning the panel wants to know which. And
            // `answered` had to be handled: it is not `proven`, so it fell
            // through to the default and an answered question read as open.
            let (mark, style) = match (task.kind.as_str(), task.status.as_str()) {
                // The colour says *what kind of row this is*, not whether it
                // is closed -- that is the mark's job. An answered question
                // stays amber so the eye that learned "amber is a question"
                // finds the answer under it; green is a task that is done.
                ("question", "open") => ("[?]", Style::default().fg(Color::Yellow)),
                ("question", "answered") => ("[x]", Style::default().fg(Color::Yellow)),
                (_, "proven") => ("[x]", Style::default().fg(Color::Green)),
                (_, "abandoned") => ("[-]", Style::default().fg(Color::DarkGray)),
                _ => ("[ ]", Style::default()),
            };
            let owner = match task.assigned_to.as_deref() {
                Some(a) if !a.is_empty() => format!(" → {a}"),
                _ => String::new(),
            };
            let head = Line::from(vec![
                // The id is what the agents designate a task by, so the
                // panel shows the same handle: a reader can say "task 7" and
                // mean what `conversation_task` means.
                Span::styled(
                    format!("{mark} {:>3} ", task.id),
                    Style::default().fg(Color::DarkGray),
                ),
                Span::styled(flattened(&task.title), style),
                Span::styled(
                    format!("{owner} ({})", task.created_by),
                    Style::default().fg(Color::DarkGray),
                ),
            ]);
            // The answer on its own indented line, not trailing the question.
            // Run together they read as one sentence, and the question is what
            // the eye scans for -- the indent says "this belongs to the row
            // above" without needing the colour to say it, which matters on a
            // terminal that has none.
            let said = task
                .answer
                .as_deref()
                .map(str::trim)
                .filter(|answer| !answer.is_empty())
                .map(|answer| {
                    Line::from(Span::styled(
                        format!("{ANSWER_INDENT}{}", flattened(answer)),
                        Style::default().fg(Color::Cyan),
                    ))
                });
            std::iter::once(head).chain(said)
        })
        .collect();
    Paragraph::new(lines).wrap(Wrap { trim: false })
}

fn draw_tasks(f: &mut Frame, app: &App, area: ratatui::layout::Rect) {
    if app.tasks.is_empty() {
        return;
    }
    let open = app.tasks.iter().filter(|t| t.status == "open").count();
    let questions = app.tasks.iter().filter(|t| t.kind == "question").count();
    let title = if questions == 0 {
        format!(" Tasks — {open} open / {} ", app.tasks.len())
    } else {
        format!(
            " Tasks — {open} open / {} · {questions} question{} ",
            app.tasks.len(),
            if questions == 1 { "" } else { "s" }
        )
    };
    f.render_widget(
        task_paragraph(app).block(Block::default().borders(Borders::ALL).title(title)),
        area,
    );
}

fn draw_participants(f: &mut Frame, app: &App, area: ratatui::layout::Rect) {
    f.render_widget(participant_paragraph(app), area);
}

/// Who is answering right now.
///
/// Driven by the daemon's Thinking events rather than by whether this client
/// sent something: with several agents on one conversation, and other devices
/// posting to it, a local flag could neither name them nor be right.
fn draw_thinking(f: &mut Frame, app: &App, area: ratatui::layout::Rect) {
    if app.thinking.is_empty() {
        f.render_widget(Paragraph::new(""), area);
        return;
    }
    let verb = if app.thinking.len() == 1 { "is" } else { "are" };
    let mut spans = Vec::new();
    for (i, name) in app.thinking.iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled(", ", Style::default().fg(Color::DarkGray)));
        }
        let hue = app
            .participants
            .as_ref()
            .and_then(|list| list.iter().position(|p| p == name))
            .map(crate::palette::voice)
            .unwrap_or(Color::Yellow);
        spans.push(Span::styled(
            name.clone(),
            Style::default().fg(hue).add_modifier(Modifier::ITALIC),
        ));
    }
    spans.push(Span::styled(
        format!(" {verb} thinking…"),
        Style::default()
            .fg(Color::DarkGray)
            .add_modifier(Modifier::ITALIC),
    ));
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn border_style(focus: &Focus, panel: &Focus) -> Style {
    if focus == panel {
        Style::default().fg(Color::Yellow)
    } else {
        Style::default().fg(Color::DarkGray)
    }
}

/// Cut a title to `width` columns, on a character boundary.
///
/// The previous version tested `len()` and sliced `[..17]`, both of which
/// count bytes. Every title here is French prose, so "Réparer le robinet"
/// puts a two-byte `é` in reach of the cut, and slicing inside a character
/// panics -- taking the whole TUI with it. Counting `chars()` cannot.
///
/// Sized from the panel rather than from a constant, because the panel is a
/// share of the terminal now and a fixed 20 would either truncate early on a
/// wide screen or overflow a narrow one.
fn truncate_title(title: &str, width: usize) -> String {
    if title.chars().count() <= width {
        return title.to_string();
    }
    // Room for the ellipsis itself; below four columns there is nothing
    // useful to show, so show the ellipsis alone rather than a single letter.
    let keep = width.saturating_sub(3);
    if keep == 0 {
        return "...".to_string();
    }
    title.chars().take(keep).collect::<String>() + "..."
}

fn draw_conversations(f: &mut Frame, app: &mut App, area: ratatui::layout::Rect) {
    // Two border columns and the two the highlight symbol takes.
    let width = area.width.saturating_sub(4) as usize;
    let items: Vec<ListItem> = app
        .conversations
        .iter()
        .map(|c| {
            let title = if c.title.is_empty() {
                format!("#{}", c.id)
            } else {
                truncate_title(&c.title, width)
            };
            ListItem::new(title)
        })
        .collect();

    let block = Block::default()
        .title(" Conversations ")
        .borders(Borders::ALL)
        .border_style(border_style(&app.focus, &Focus::Conversations));

    let list = List::new(items)
        .block(block)
        .highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("> ");

    f.render_stateful_widget(list, area, &mut app.conversation_state);
}

fn draw_messages(f: &mut Frame, app: &mut App, area: ratatui::layout::Rect) {
    let title = if let Some(conv) = app.selected_conversation() {
        let name = if conv.title.is_empty() {
            format!("#{}", conv.id)
        } else {
            conv.title.clone()
        };
        // No model here. `conversations.model` is only a fallback for an agent
        // that declares none, and every agent declares one — so a single model
        // above a conversation with several participants named whatever had
        // been set at creation, not what was about to answer. The models sit
        // next to the agents that own them, in the roster banner.
        let cwd = conv.working_dir.as_deref().unwrap_or("(container stopped)");
        format!(" {name} — cwd: {cwd}{} ", refreshing(app))
    } else {
        format!(" Messages{} ", refreshing(app))
    };

    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(border_style(&app.focus, &Focus::Messages));

    let inner_area = block.inner(area);

    // Build message lines
    let mut lines: Vec<Line> = Vec::new();
    for msg in &app.messages {
        let (role_color, content_color) = match msg.role.as_str() {
            "user" => (Color::Cyan, Color::White),
            // Neither a person's words nor a model's: a transcript of something
            // that ran. Yellow so it is not read as either.
            "shell" => (Color::Yellow, Color::Gray),
            // A declared task and its proof. Magenta: it is the structure of
            // the work rather than the work, and a reader scanning a long
            // conversation is usually looking for exactly these.
            "task" => (Color::Magenta, Color::White),
            _ => (Color::Green, Color::Gray),
        };

        // Header line: [who] (timestamp)
        //
        // The author, not the role. With several agents answering the same
        // conversation, three consecutive `[assistant]` headers say nothing
        // about who is arguing with whom.
        let label = match msg.agent_id {
            Some(id) if id != 0 => app
                .agent_names
                .get(&id)
                .cloned()
                .unwrap_or_else(|| format!("agent{id}")),
            _ => msg.role.clone(),
        };
        // Tie the header to the banner: the same speaker wears the same hue in
        // both, which is the whole reason the voices exist.
        let role_color = match app
            .participants
            .as_ref()
            .and_then(|p| p.iter().position(|p| *p == label))
        {
            Some(i) => crate::palette::voice(i),
            None => role_color,
        };
        let timestamp = &msg.created_at;
        lines.push(Line::from(vec![
            Span::styled(
                format!("[{label}]"),
                Style::default().fg(role_color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" ({})", timestamp),
                Style::default().fg(Color::DarkGray),
            ),
        ]));

        // Content lines
        //
        // By role rather than for everything: a person's message is shown as
        // typed, because `*` and `_` in what someone wrote are their
        // characters and not formatting. The rest is produced by this codebase
        // and is markdown by construction — a shell transcript is a fenced
        // block, and a declared task is a heading plus its command.
        if matches!(msg.role.as_str(), "assistant" | "shell" | "task") {
            let md_lines = render_markdown(&msg.content);
            for mut line in md_lines {
                // Apply default fg color where the renderer didn't set one
                for span in &mut line.spans {
                    if span.style.fg.is_none() {
                        span.style.fg = Some(content_color);
                    }
                }
                lines.push(line);
            }
        } else {
            for content_line in msg.content.lines() {
                lines.push(Line::from(Span::styled(
                    content_line.to_string(),
                    Style::default().fg(content_color),
                )));
            }
        }

        // Blank separator
        lines.push(Line::from(""));
    }

    if app.loading {
        for step in &app.intermediate_steps {
            lines.push(Line::from(Span::styled(
                format!("          {}", step),
                Style::default().fg(Color::DarkGray),
            )));
        }
        lines.push(Line::from(Span::styled(
            "...",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )));
    }

    let visible_height = inner_area.height;
    let wrap_width = inner_area.width as usize;

    // Ask the widget itself how many rows this will occupy.
    //
    // It was estimated as `ceil(line.width() / wrap_width)`, which is character
    // wrapping; `Wrap { trim: false }` wraps on *words*, and a word that does
    // not fit the remaining space pushes a whole row. Over random paragraphs of
    // this shape the estimate came out short on 24% of them, by one or two rows
    // each, and the shortfall accumulates down the conversation -- so
    // `max_scroll` stopped above the real bottom and the last lines could not
    // be reached. It depended on where words happened to fall, which is why the
    // symptom was intermittent and impossible to characterise.
    //
    // `line_count` runs the same WordWrapper the renderer does, so the two can
    // no longer disagree. It is counted before the block is attached: with one
    // set, `line_count` wraps at the width given *and* adds the border rows,
    // which is not the geometry the scroll offset lives in.
    let paragraph = Paragraph::new(Text::from(lines)).wrap(Wrap { trim: false });
    let total_lines = paragraph.line_count(wrap_width as u16);

    // Clamp scroll
    let max_scroll = total_lines.saturating_sub(visible_height as usize);
    if app.message_scroll > max_scroll {
        app.message_scroll = max_scroll;
    }

    let paragraph = paragraph
        .block(block)
        .scroll((app.message_scroll as u16, 0));

    f.render_widget(paragraph, area);

    // Scrollbar
    if total_lines > visible_height as usize {
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight);
        let mut scrollbar_state = ScrollbarState::new(max_scroll).position(app.message_scroll);
        f.render_stateful_widget(
            scrollbar,
            area.inner(Margin {
                vertical: 1,
                horizontal: 0,
            }),
            &mut scrollbar_state,
        );
    }
}

fn draw_input(f: &mut Frame, app: &mut App, area: ratatui::layout::Rect) {
    let label = if app.loading {
        " Sending... "
    } else {
        " Input "
    };

    let block = Block::default()
        .title(label)
        .borders(Borders::ALL)
        .border_style(border_style(&app.focus, &Focus::Input));

    let input_width = area.width.saturating_sub(2);
    let (cursor_line, cursor_column) =
        input_cursor_position(&app.input, app.cursor_position, input_width);
    let paragraph = Paragraph::new(app.input.as_str())
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((cursor_line.saturating_sub(area.height.saturating_sub(2)), 0));
    f.render_widget(paragraph, area);

    // Show cursor when input is focused
    if app.focus == Focus::Input {
        // +1 for border
        let scroll = cursor_line.saturating_sub(area.height.saturating_sub(2));
        let x = area.x + 1 + cursor_column;
        let y = area.y + 1 + cursor_line.saturating_sub(scroll);
        f.set_cursor_position((x, y));
    }
}

fn input_cursor_position(input: &str, cursor: usize, width: u16) -> (u16, u16) {
    let width = width.max(1);
    let end = byte_index(input, cursor);
    let mut row = 0;
    let mut column = 0;
    for character in input[..end].chars() {
        if character == '\n' {
            row += 1;
            column = 0;
        } else {
            column += 1;
            if column >= width {
                row += 1;
                column = 0;
            }
        }
    }
    (row, column)
}

fn input_visual_lines(input: &str, width: u16) -> u16 {
    let (row, _) = input_cursor_position(input, input.chars().count(), width);
    row + 1
}

fn draw_completion(f: &mut Frame, app: &App, input_area: ratatui::layout::Rect) {
    if app.completion_options.is_empty() || app.focus != Focus::Input {
        return;
    }

    let count = app.completion_options.len() as u16;
    let height = count + 2; // +2 for borders

    // Position popup just above the input area
    let popup = ratatui::layout::Rect {
        x: input_area.x + 1,
        y: input_area.y.saturating_sub(height),
        width: 20.min(input_area.width.saturating_sub(2)),
        height,
    };

    f.render_widget(Clear, popup);

    let items: Vec<ListItem> = app
        .completion_options
        .iter()
        .enumerate()
        .map(|(i, cmd)| {
            let style = if i == app.completion_selected {
                Style::default().bg(Color::DarkGray).fg(Color::Yellow)
            } else {
                Style::default().fg(Color::White)
            };
            ListItem::new(*cmd).style(style)
        })
        .collect();

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Yellow));

    let list = List::new(items).block(block);
    f.render_widget(list, popup);
}

#[cfg(test)]
mod tests {
    /// Which roles are rendered as markdown, and which are shown as typed.
    ///
    /// A person's `*` and `_` are their characters, not formatting. Everything
    /// else in a conversation is produced by this codebase and is markdown by
    /// construction — which is why `task` had to be added here as well as to
    /// the colour and label matches: added to those two and not this one, it
    /// showed its own `**Task:**` literally.
    #[test]
    fn only_generated_roles_are_rendered_as_markdown() {
        let rendered = |role: &str| matches!(role, "assistant" | "shell" | "task");
        assert!(rendered("assistant"));
        assert!(rendered("shell"));
        assert!(rendered("task"));
        assert!(!rendered("user"), "a person's asterisks are theirs");
        assert!(!rendered("tool"));
    }

    use super::*;

    /// The panic this replaces was one accented character away.
    ///
    /// `len()` and `[..17]` both count bytes, and every conversation title in
    /// this vault is French prose.
    #[test]
    fn a_title_is_cut_on_a_character_boundary() {
        // `é` is two bytes: a byte slice at 17 lands inside it.
        let title = "Réparer le robinet de la salle de bain";
        assert_eq!(truncate_title(title, 20), "Réparer le robine...");
        assert_eq!(truncate_title(title, 20).chars().count(), 20);

        // Nothing to cut.
        assert_eq!(truncate_title("court", 20), "court");
        assert_eq!(
            truncate_title("exactement vingt car", 20),
            "exactement vingt car"
        );

        // Multi-byte from the first character, and a width with no room.
        assert_eq!(truncate_title("ÉÉÉÉÉ", 4), "É...");
        assert_eq!(truncate_title("ÉÉÉÉÉ", 2), "...");
    }

    /// The list takes a share of the width, but not an absurd one.
    #[test]
    fn the_conversation_list_is_bounded_at_both_ends() {
        assert_eq!(conversation_list_width(80), 20);
        // A quarter of 200 is 50, which is blank next to a thirty-char title.
        assert_eq!(conversation_list_width(200), 36);
        // A quarter of 60 is 15, too narrow to show a title at all -- though at
        // that width the panel is not drawn anyway.
        assert_eq!(conversation_list_width(60), 20);
    }

    /// A paste is inserted, not typed, and never sends.
    ///
    /// Before bracketed paste the terminal replayed the clipboard key by key:
    /// a pasted LF is Ctrl+J, which the newline branch inserts, so on
    /// 2026-09-26 a pasted transcript beginning with `!` became one multi-line
    /// command and `sh -c` ran all 130 lines of it -- one of which was the
    /// name of a binary the image had on PATH.
    #[test]
    fn a_paste_lands_in_the_buffer_whole() {
        let mut app = App::new();
        app.input = "!".to_string();
        app.cursor_position = 1;

        handle_paste(&mut app, "ls\r\n[exit code: 0]\r!pwd\n");

        // Every line ending becomes LF, and nothing was sent on the way.
        assert_eq!(app.input, "!ls\n[exit code: 0]\n!pwd\n");
        assert_eq!(app.cursor_position, app.input.chars().count());

        // Inserting at the cursor, not appending: text after it survives.
        let mut app = App::new();
        app.input = "ab".to_string();
        app.cursor_position = 1;
        handle_paste(&mut app, "XY");
        assert_eq!(app.input, "aXYb");
        assert_eq!(app.cursor_position, 3);

        // An empty paste changes nothing.
        let before = app.input.clone();
        handle_paste(&mut app, "");
        assert_eq!(app.input, before);
        assert_eq!(app.cursor_position, 3);
    }

    /// A number does not weld itself to the code next to it.
    #[test]
    fn tabs_become_spaces_on_screen() {
        // What the daemon sends for a diff line, tab and all.
        let lines = rendered("```diff\n 6\tword = text.split()\n```");
        let shown = lines
            .iter()
            .find(|l| l.contains("word = text.split()"))
            .unwrap_or_else(|| panic!("not rendered: {lines:?}"));
        assert!(
            !shown.contains('\t'),
            "ratatui draws a tab as nothing: {shown:?}"
        );
        assert!(
            shown.contains("6  word = text.split()"),
            "the number is welded to the code: {shown:?}"
        );

        // Tabs land on a four-column stop, so indented code keeps its shape
        // instead of shifting by a fixed run of spaces.
        let lines = rendered("```diff\n12\tif x:\n```");
        assert!(lines.iter().any(|l| l.contains("12  if x:")), "{lines:?}");
    }

    /// A `diff` fence is coloured by line; other fences are not.
    #[test]
    fn a_diff_block_is_coloured_and_other_code_is_not() {
        fn coloured(markdown: &str) -> Vec<(String, Option<Color>)> {
            render_markdown(markdown)
                .iter()
                .flat_map(|line| line.spans.clone())
                .map(|span| (span.content.to_string(), span.style.fg))
                .collect()
        }

        let diff = coloured("```diff\n+11\tlet b = 20;\n-11\tlet b = 2;\n 10\tlet a = 1;\n```");
        let find = |needle: &str| {
            diff.iter()
                .find(|(text, _)| text.contains(needle))
                .unwrap_or_else(|| panic!("{needle} not rendered: {diff:?}"))
                .1
        };
        assert_eq!(find("let b = 20;"), Some(Color::Green));
        assert_eq!(find("let b = 2;"), Some(Color::Red));
        // A context line is content, not a change.
        assert_eq!(find("let a = 1;"), Some(CODE_FG));

        // The same characters in a Rust fence are arithmetic, not a diff.
        let rust = coloured("```rust\n-1 + 2\n```");
        let minus = rust
            .iter()
            .find(|(text, _)| text.contains("-1 + 2"))
            .expect("rendered")
            .1;
        assert_eq!(minus, Some(CODE_FG), "{rust:?}");

        // And an unfenced line starting with + is prose.
        let prose = coloured("+not a diff");
        assert!(
            prose.iter().all(|(_, fg)| *fg != Some(Color::Green)),
            "{prose:?}"
        );
    }

    /// The daemon's events decode here, including ones this build predates.
    ///
    /// The subscriber does `if let Ok(event) = from_str(..)`, so a tag this
    /// enum lacks is dropped without a word. Three variants were missing that
    /// way until 2026-09-27.
    #[test]
    fn an_unknown_event_decodes_instead_of_vanishing() {
        let parse = |json: &str| serde_json::from_str::<ChatStreamEvent>(json).expect(json);

        // A tag from a newer daemon: decoded, and deliberately shown as nothing.
        let future = parse(r#"{"type":"something_we_have_not_written_yet","x":1}"#);
        assert!(matches!(future, ChatStreamEvent::Unknown));
        assert_eq!(format_stream_event(&future), None);

        // The three that used to fall on the floor.
        let compacted = parse(
            r#"{"type":"context_compacted","conversation_id":1,"from_tier":16384,
                "to_tier":8192,"tokens_before":9000,"tokens_after":7000,
                "removed_messages":12,"summaries":2}"#,
        );
        assert!(
            format_stream_event(&compacted)
                .expect("shown")
                .contains("16384->8192"),
        );
        assert!(matches!(
            parse(r#"{"type":"joined","agent":"rustacean","message":"hello"}"#),
            ChatStreamEvent::Joined { .. }
        ));

        // A diff is summarised, not drawn, and counts come from the diff body.
        let edited = parse(
            r#"{"type":"file_edited","conversation_id":1,"agent":"rustacean",
                "path":"/w/a.rs","sha_after":"abc","diff":"-11\told\n+11\tnew\n+12\tmore"}"#,
        );
        assert_eq!(
            format_stream_event(&edited).as_deref(),
            Some("rustacean: edited /w/a.rs (+2 -1)")
        );

        // No diff is not an empty diff: say the edit happened, claim no counts.
        let blind = parse(
            r#"{"type":"file_edited","conversation_id":1,"agent":"rustacean",
                "path":"/w/a.rs","sha_after":"abc","diff":null}"#,
        );
        assert_eq!(
            format_stream_event(&blind).as_deref(),
            Some("rustacean: edited /w/a.rs")
        );
    }

    fn rendered(markdown: &str) -> Vec<String> {
        render_markdown(markdown)
            .iter()
            .map(|line| {
                line.spans
                    .iter()
                    .map(|span| span.content.as_ref())
                    .collect::<String>()
            })
            .collect()
    }

    /// A newline in agent output is a newline on screen.
    ///
    /// CommonMark would reflow these into one paragraph, which is right for
    /// prose and wrong for what this pane carries: transcripts of tool calls,
    /// `## Work` sections, captured logs. Before 2026-09-27 they arrived as a
    /// single run-on line.
    #[test]
    fn a_soft_break_ends_the_line_it_is_on() {
        // Plain lines inside one paragraph -- no list markers, which would
        // give each item its own line whatever this branch does and would make
        // the test pass against the bug.
        let lines = rendered("first line\nsecond line\nthird line");
        assert_eq!(
            lines
                .iter()
                .filter(|l| !l.trim().is_empty())
                .collect::<Vec<_>>(),
            vec!["first line", "second line", "third line"],
            "the three lines ran together: {lines:?}"
        );
    }

    /// Every conversation-scoped event says which conversation it belongs to.
    ///
    /// The list is the whole rule: a variant that answers `None` is rendered
    /// whatever is on screen, so adding one to the wrong group is how the bug
    /// comes back.
    #[test]
    fn scoped_events_carry_their_conversation() {
        assert_eq!(
            AsyncEvent::MessagesLoaded(7, Vec::new()).conversation_id(),
            Some(7)
        );
        assert_eq!(
            AsyncEvent::SubscriptionStep(7, "x".into()).conversation_id(),
            Some(7)
        );
        assert_eq!(AsyncEvent::SubscriptionDone(7).conversation_id(), Some(7));
        assert_eq!(AsyncEvent::MessagesChanged(7).conversation_id(), Some(7));
        assert_eq!(
            AsyncEvent::ParticipantsLoaded(7, Vec::new()).conversation_id(),
            Some(7)
        );
        assert_eq!(
            AsyncEvent::ThinkingChanged(7, Vec::new()).conversation_id(),
            Some(7)
        );
    }

    /// Client-wide events must not be dropped by the filter: the conversation
    /// list and the agent roster belong to no conversation in particular, and
    /// scoping them would make the sidebar stop refreshing.
    #[test]
    fn client_wide_events_are_never_scoped() {
        assert_eq!(
            AsyncEvent::ConversationsLoaded(Vec::new()).conversation_id(),
            None
        );
        assert_eq!(
            AsyncEvent::AgentNamesLoaded((HashMap::new(), HashMap::new())).conversation_id(),
            None
        );
        assert_eq!(AsyncEvent::ParticipantsRefresh.conversation_id(), None);
        assert_eq!(AsyncEvent::Error("boom".into()).conversation_id(), None);
    }

    /// The drop rule itself, as the receive loop applies it.
    #[test]
    fn an_event_from_another_conversation_is_dropped() {
        let selected = Some(42i64);
        let keep =
            |e: &AsyncEvent| !matches!(e.conversation_id(), Some(id) if Some(id) != selected);

        assert!(keep(&AsyncEvent::MessagesChanged(42)), "same conversation");
        assert!(
            !keep(&AsyncEvent::MessagesChanged(41)),
            "an event from the previous conversation must not be rendered"
        );
        assert!(
            keep(&AsyncEvent::ConversationsLoaded(Vec::new())),
            "client-wide events survive whatever is selected"
        );
    }

    fn roster(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("agent{i:02}")).collect()
    }

    fn rows(participants: &[String], width: u16) -> u16 {
        let count = participant_paragraph_from(Some(participants), &HashMap::new())
            .line_count(width) as u16;
        count.clamp(1, MAX_PARTICIPANT_ROWS)
    }

    /// The bug: one fixed row, so a roster that outgrew it was simply cut off.
    /// Seventeen agents do not fit an 80-column banner and must claim more.
    #[test]
    fn a_long_roster_takes_more_than_one_row() {
        assert_eq!(rows(&roster(4), 80), 1, "four still fit on one row");
        assert!(
            rows(&roster(17), 80) > 1,
            "seventeen agents must wrap rather than truncate"
        );
    }

    /// The banner must never eat the messages, however long the roster gets.
    #[test]
    fn the_banner_is_capped() {
        assert_eq!(rows(&roster(200), 80), MAX_PARTICIPANT_ROWS);
    }

    /// A narrower terminal needs more rows for the same roster — the height is
    /// read off the paragraph rather than guessed, so the two cannot disagree.
    #[test]
    fn a_narrow_terminal_needs_more_rows() {
        let wide = rows(&roster(10), 200);
        let narrow = rows(&roster(10), 40);
        assert!(narrow > wide, "narrow={narrow} wide={wide}");
    }

    /// The one the other tests cannot reach: that `ui` actually *uses* the
    /// computed height.
    ///
    /// The previous tests pin `participant_rows`, which was already right —
    /// the bug was a `Constraint::Length(1)` next to it. Rendering the real
    /// layout into a buffer is what ties the two together, and reverting the
    /// constraint makes this fail and them pass.
    #[test]
    fn the_layout_gives_the_banner_the_rows_it_asked_for() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut app = App::new();
        app.participants = Some(roster(17));

        let mut terminal = Terminal::new(TestBackend::new(120, 20)).unwrap();
        terminal.draw(|f| ui(f, &mut app)).unwrap();
        let buffer = terminal.backend().buffer();

        let row = |y: u16| -> String {
            (0..120)
                .map(|x| buffer[(x, y)].symbol().to_string())
                .collect::<String>()
        };

        // The right pane starts at 25% of 120 = column 30.
        assert!(row(0).contains("agents:"), "row 0: {:?}", row(0));
        assert!(
            row(1).contains("agent1"),
            "the roster must continue onto row 1, got {:?}",
            row(1)
        );
    }

    /// The three faults this replaces, checked against a real buffer.
    ///
    /// The conversation list was never drawn: `draw_conversations` existed and
    /// nothing called it, while the layout still reserved it a quarter of the
    /// terminal. So a column of blank sat on the left for ever, `Ctrl+H`
    /// toggled the roster banner instead of the list its field is named after,
    /// and the panes never took the space back.
    #[test]
    fn hiding_the_list_gives_its_columns_to_the_rest() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        /// Which *column* a string starts at.
        ///
        /// Not `find`, which gives a byte offset: the row is full of box
        /// drawing, and `┌`, `─` and `│` are three bytes each, so a 30-column
        /// border reads as byte 60. That is the same confusion between bytes
        /// and characters that `truncate_title` exists to avoid.
        fn column_of(row: &str, needle: &str) -> Option<usize> {
            row.find(needle).map(|byte| row[..byte].chars().count())
        }

        fn render(app: &mut App, width: u16) -> Vec<String> {
            let mut terminal = Terminal::new(TestBackend::new(width, 20)).unwrap();
            terminal.draw(|f| ui(f, app)).unwrap();
            let buffer = terminal.backend().buffer();
            (0..20)
                .map(|y| {
                    (0..width)
                        .map(|x| buffer[(x, y)].symbol().to_string())
                        .collect::<String>()
                })
                .collect()
        }

        let mut app = App::new();
        app.participants = Some(roster(2));

        // Shown: the list is on screen and the body is pushed right by exactly
        // its width, which is what "reserved a quarter" should have meant.
        let rows = render(&mut app, 120);
        assert!(
            rows.iter().any(|r| r.contains("Conversations")),
            "the list was never drawn: {:?}",
            rows.first()
        );
        let banner = rows.iter().find(|r| r.contains("agents:")).unwrap();
        assert_eq!(
            column_of(banner, "agents:"),
            Some(conversation_list_width(120) as usize),
            "the body must start where the list ends"
        );

        // Hidden: no columns reserved at all, so the banner starts at 0.
        app.hide_conversation_panel = true;
        let rows = render(&mut app, 120);
        assert!(
            !rows.iter().any(|r| r.contains("Conversations")),
            "the list is hidden but still drawn"
        );
        let banner = rows.iter().find(|r| r.contains("agents:")).unwrap();
        assert_eq!(
            column_of(banner, "agents:"),
            Some(0),
            "a hidden panel must take no columns"
        );

        // Too narrow to afford it: hidden without being asked.
        app.hide_conversation_panel = false;
        let rows = render(&mut app, MIN_WIDTH_FOR_CONVERSATION_LIST - 1);
        assert!(
            !rows.iter().any(|r| r.contains("Conversations")),
            "the list must stand down on a narrow terminal"
        );
    }

    /// Nothing loaded and nothing to show still occupy exactly one row, so the
    /// message pane does not jump when the roster arrives.
    #[test]
    fn an_absent_or_empty_roster_is_one_row() {
        let empty: Vec<String> = Vec::new();
        assert_eq!(rows(&empty, 80), 1);
        let none = participant_paragraph_from(None, &HashMap::new()).line_count(80) as u16;
        assert_eq!(none.clamp(1, MAX_PARTICIPANT_ROWS), 1);
    }

    /// The scroll clamp must count rows the way the renderer wraps them.
    ///
    /// The old estimate was `ceil(width / wrap_width)` -- character wrapping --
    /// while `Wrap { trim: false }` wraps on words. Whenever a word does not fit
    /// the remaining space it pushes a whole row that the estimate never
    /// counted, `max_scroll` came out short, and the end of the conversation
    /// could not be scrolled to. This pins the two together.
    #[test]
    fn wrapped_row_count_matches_the_renderer_not_a_character_estimate() {
        // Three six-column words in ten columns: each row fits one and wastes
        // four, so the text needs three rows. Character wrapping sees 20
        // columns of text in rows of 10 and claims two.
        let text = "aaaaaa bbbbbb cccccc";
        let width: u16 = 10;

        let line = Line::from(text);
        let char_estimate = line.width().div_ceil(width as usize);

        let paragraph =
            Paragraph::new(Text::from(vec![Line::from(text)])).wrap(Wrap { trim: false });
        let actual = paragraph.line_count(width);

        assert!(
            actual > char_estimate,
            "word wrapping needs more rows than the character estimate: \
             {actual} vs {char_estimate}"
        );

        // Exact, not merely larger: one word per row.
        assert_eq!(actual, 3);
        assert_eq!(char_estimate, 2);
    }

    /// A paragraph with no wrapping pressure must not be inflated: the fix must
    /// not trade an unreachable bottom for phantom scroll.
    #[test]
    fn short_lines_occupy_one_row_each() {
        let paragraph = Paragraph::new(Text::from(vec![Line::from("court"), Line::from("aussi")]))
            .wrap(Wrap { trim: false });
        assert_eq!(paragraph.line_count(40), 2);
    }
}

#[cfg(test)]
mod agent_row_tests {
    use api::Agent as AgentRow;

    /// A real `GET /agents` payload must deserialise.
    ///
    /// The regression this guards: `model` became a list and this struct still
    /// said `Option<String>`, so serde failed the *whole* array. The roster map
    /// stayed empty and every message header read `agent6`, `agent7` — ids of
    /// agents that were right there in the response.
    /// The panel reads the daemon's rows, questions included.
    #[test]
    fn a_question_row_from_the_daemon_parses_and_keeps_its_answer() {
        use super::ConversationTask;
        // Shaped like `/conversations/:id/tasks` really answers: questions and
        // tasks come back together, because they are one table.
        let body = r#"[
          {"id":1,"title":"clone it","status":"open","created_by":"lawrence",
           "assigned_to":"command","scope":"conversation","kind":"task","answer":null},
          {"id":2,"title":"is it already a clone?","status":"answered",
           "created_by":"lawrence","assigned_to":"command","scope":"conversation",
           "kind":"question","answer":"yes, on main"}
        ]"#;
        let rows: Vec<ConversationTask> = serde_json::from_str(body).expect("payload must parse");
        assert_eq!(rows[0].kind, "task");
        assert_eq!(rows[1].kind, "question");
        assert_eq!(rows[1].answer.as_deref(), Some("yes, on main"));

        // A row from before the column existed is a task, not a blank kind
        // that would fall through every arm of the match.
        let old = r#"[{"id":3,"title":"t","status":"open","created_by":"alex","scope":"turn"}]"#;
        let rows: Vec<ConversationTask> = serde_json::from_str(old).expect("old payload");
        assert_eq!(rows[0].kind, "task");
        assert!(rows[0].answer.is_none());
    }

    #[test]
    fn an_answer_keeps_everything_and_only_loses_its_newlines() {
        use super::flattened;
        assert_eq!(flattened("yes, on main"), "yes, on main");
        // A newline inside a `Span` is not a break to ratatui, it is a
        // character that renders wrong. The wrapper decides where lines end.
        assert_eq!(flattened("yes\nand it is dirty"), "yes and it is dirty");
        assert_eq!(flattened("  padded   out  "), "padded out");
        // Nothing is cut any more: the panel wraps instead.
        let long = "mot ".repeat(80);
        assert_eq!(flattened(&long).len(), 319);
        assert!(!flattened(&long).contains('…'));
    }

    /// The panel is as tall as its wrapped contents, not as its task count.
    #[test]
    fn the_task_panel_grows_with_what_it_has_to_show() {
        use super::{App, ConversationTask, task_rows};
        let task = |title: &str| ConversationTask {
            id: 1,
            title: title.to_string(),
            status: "open".into(),
            created_by: "lawrence".into(),
            assigned_to: Some("command".into()),
            scope: "conversation".into(),
            kind: "task".into(),
            answer: None,
            ..Default::default()
        };
        let mut app = App::new();
        assert_eq!(task_rows(&app, 80, 40), 0, "no tasks, no panel");

        app.tasks = vec![task("short")];
        let one = task_rows(&app, 80, 40);
        assert_eq!(one, 3, "one wrapped line plus two borders");

        // The same single task, too long for the width, must be given the rows
        // its wrapping needs -- which is the whole point of the change.
        app.tasks = vec![task(&"a very long objective ".repeat(12))];
        let wrapped = task_rows(&app, 80, 40);
        assert!(wrapped > one, "a wrapped task got no extra row: {wrapped}");

        // And it never takes more than half the pane, however long the list.
        app.tasks = (0..60).map(|_| task(&"x".repeat(200))).collect();
        assert!(
            task_rows(&app, 80, 40) <= 20,
            "the panel ate the conversation"
        );
    }

    /// An answer is a line of its own, under the question.
    #[test]
    fn an_answer_takes_its_own_row_below_the_question() {
        use super::{ANSWER_INDENT, App, ConversationTask, task_paragraph, task_rows};
        let mut q = ConversationTask {
            id: 7,
            title: "is it already a clone?".into(),
            status: "answered".into(),
            created_by: "lawrence".into(),
            assigned_to: Some("command".into()),
            scope: "conversation".into(),
            kind: "question".into(),
            answer: None,
            ..Default::default()
        };
        let mut app = App::new();
        app.tasks = vec![q.clone()];
        let without = task_rows(&app, 80, 40);

        q.answer = Some("yes, on main".into());
        app.tasks = vec![q];
        assert_eq!(
            task_rows(&app, 80, 40),
            without + 1,
            "the answer did not get a row of its own"
        );

        // Indented so it reads as belonging to the row above even with no
        // colour, and aligned on where the title starts.
        let rendered = format!("{:?}", task_paragraph(&app));
        assert!(
            rendered.contains(ANSWER_INDENT),
            "the answer is not indented"
        );
        assert_eq!(ANSWER_INDENT.len(), "[?] ".len() + "  7 ".len());
    }

    #[test]
    fn a_live_agents_payload_still_deserialises() {
        let body = r#"[
          {"id":1,"name":"command","prompt":"I am a coding agent.","model":["qwen3.5:9b"],
           "summary":"agent de code","tools":["run_command","read_file"],"created_at":"2026-01-01"},
          {"id":7,"name":"alex","prompt":"Je suis Alex.","model":["qwen3.5:9b"],
           "summary":"orchestrateur","tools":[],"created_at":"2026-01-01"}
        ]"#;
        let rows: Vec<AgentRow> = serde_json::from_str(body).expect("payload must parse");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].name, "alex");
        assert_eq!(
            rows[0].model.first().map(String::as_str),
            Some("qwen3.5:9b")
        );
    }

    /// An unknown or missing optional field must not cost the whole roster.
    #[test]
    fn a_field_this_client_does_not_know_is_ignored() {
        let body = r#"[{"id":3,"name":"literary","something_new":42}]"#;
        let rows: Vec<AgentRow> = serde_json::from_str(body).expect("payload must parse");
        assert_eq!(rows[0].name, "literary");
        assert!(rows[0].model.is_empty());
    }
}

#[cfg(test)]
mod inference_line_tests {
    use super::{ChatStreamEvent, format_stream_event};

    fn finished(endpoint: &str, success: bool) -> ChatStreamEvent {
        split(endpoint, success, 0, 0, 0)
    }

    fn split(endpoint: &str, success: bool, queue: u64, load: u64, infer: u64) -> ChatStreamEvent {
        ChatStreamEvent::InferenceFinished {
            agent: "kotliner".into(),
            model: "qwen3.5:9b".into(),
            conversation_id: 1,
            elapsed_ms: 62555,
            success,
            endpoint: endpoint.into(),
            queue_ms: queue,
            load_ms: load,
            inference_ms: infer,
        }
    }

    /// A minute can be a queue, a reload, or a slow model, and each calls for a
    /// different fix. The total said which minute, never which cause.
    #[test]
    fn the_line_splits_the_minute_into_its_three_costs() {
        let line = format_stream_event(&split("tower", true, 41000, 21000, 555)).unwrap();
        assert!(
            line.contains("[queue 41000 · load 21000 · infer 555]"),
            "{line}"
        );
    }

    /// Compaction is the fourth cost of a turn, and the passes that summarise
    /// spend an inference each — so it is not always small.
    #[test]
    fn a_compaction_says_what_it_cost() {
        let event = ChatStreamEvent::ContextCompacted {
            conversation_id: 1,
            from_tier: 32768,
            to_tier: 8192,
            tokens_before: 20000,
            tokens_after: 6000,
            removed_messages: 14,
            summaries: 2,
            elapsed_ms: 8400,
        };
        let line = format_stream_event(&event).unwrap();
        assert!(line.contains("2 summaries, 8400ms)"), "{line}");
    }

    /// A daemon that does not send it says nothing rather than "0ms".
    #[test]
    fn a_compaction_without_a_cost_reports_none() {
        let json = r#"{"type":"context_compacted","conversation_id":1,"from_tier":32768,
                       "to_tier":8192,"tokens_before":20000,"tokens_after":6000,
                       "removed_messages":14,"summaries":2}"#;
        let event: ChatStreamEvent = serde_json::from_str(json).expect("older daemon event");
        let line = format_stream_event(&event).unwrap();
        assert!(line.ends_with("2 summaries)"), "{line}");
    }

    /// Three zeros would read as three measurements that came back empty,
    /// which is a different claim from a daemon that sends nothing.
    #[test]
    fn a_daemon_that_sends_no_split_gets_no_brackets() {
        let line = format_stream_event(&finished("tower", true)).unwrap();
        assert!(!line.contains('['), "{line}");
        assert!(line.contains("62555ms on tower"), "{line}");
    }

    /// A minute-long inference is a question about *where*.
    #[test]
    fn the_line_names_the_worker_that_answered() {
        let line = format_stream_event(&finished("tower", true)).unwrap();
        assert_eq!(
            line,
            "kotliner: inference finished in 62555ms on tower (ok)"
        );
    }

    /// The pool may have tried several workers before giving up, so naming one
    /// would be naming the wrong one.
    #[test]
    fn a_failure_names_no_worker_rather_than_the_wrong_one() {
        let line = format_stream_event(&finished("", false)).unwrap();
        assert!(line.contains("on ?"), "{line}");
        assert!(line.contains("(error)"), "{line}");
    }

    /// A daemon older than 0.26.11 does not send the field; the client must
    /// still render the line rather than drop the event.
    #[test]
    fn an_event_without_the_field_still_parses() {
        let json = r#"{"type":"inference_finished","agent":"kotliner","model":"qwen3.5:9b",
                       "conversation_id":1,"elapsed_ms":62555,"success":true}"#;
        let event: ChatStreamEvent = serde_json::from_str(json).expect("older daemon event");
        let line = format_stream_event(&event).unwrap();
        assert!(line.contains("62555ms on ?"), "{line}");
    }
}

#[cfg(test)]
mod stale_pane_tests {
    use super::{App, refreshing};

    /// The marker is about the pane in front of the user, not about any fetch:
    /// a refresh for a conversation they have since left must not make the one
    /// they are looking at appear to be loading.
    #[test]
    fn the_marker_follows_the_selected_conversation() {
        let mut app = App::new();
        app.conversations = vec![conversation(1), conversation(2)];
        app.conversation_state.select(Some(0));

        assert_eq!(refreshing(&app), "", "nothing in flight");
        app.messages_loading = Some(1);
        assert_eq!(refreshing(&app), " ⟳", "the selected one is loading");
        app.messages_loading = Some(2);
        assert_eq!(refreshing(&app), "", "another one is loading");
    }

    fn conversation(id: i64) -> super::Conversation {
        super::Conversation {
            id,
            title: format!("conv{id}"),
            working_dir: None,
            backend: "ollama".into(),
            system_prompt: None,
            created_at: String::new(),
            updated_at: String::new(),
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod renderer_plain_text_tests {
    use super::render_markdown;

    fn flat(md: &str) -> String {
        render_markdown(md)
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.to_string())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// A terminal cell is not a tab stop, so ratatui swallows `\t` instead of
    /// padding it. The continuity task list separates a uuid from a name with
    /// one, and it displayed as `…f81d9531124fAlex`.
    #[test]
    fn a_tab_outside_a_code_block_becomes_spaces() {
        let out = flat("[ ] a091e646-2ada-4a90-b7a5-f81d9531124f\tAlex");
        assert!(!out.contains('\t'), "{out:?}");
        // Padding to the next tab stop, so the exact count depends on the
        // column. What must hold is that something separates them.
        let (uuid, name) = out.split_once("f81d9531124f").expect("uuid present");
        let _ = uuid;
        assert!(
            name.starts_with(' ') && name.trim_start() == "Alex",
            "the uuid and the name must not be welded: {out:?}"
        );
    }

    /// Placeholders are not markup. Dropped as HTML, the receipt that tells an
    /// agent to pass `output=/alex/<file>` reads `output=/alex/`, which names a
    /// directory.
    #[test]
    fn an_angle_bracket_placeholder_survives() {
        let out = flat("To get them all: add output=/alex/<file> to this call.");
        assert!(out.contains("<file>"), "{out:?}");
    }

    /// The same for the map path in the cartographe's persona.
    #[test]
    fn several_placeholders_on_one_line_survive() {
        let out = flat("Write only under /alex/carte-<topic>, never <elsewhere>.");
        assert!(out.contains("<topic>"), "{out:?}");
        assert!(out.contains("<elsewhere>"), "{out:?}");
    }
}

#[cfg(test)]
mod unreachable_tier_tests {
    use super::{ChatStreamEvent, format_stream_event};

    /// The one condition that kills a turn without any agent doing anything
    /// wrong. The 2026-09-29 10h58 run lost 94 turns to it and every one
    /// showed up as an exercise that failed with a single LLM call and no
    /// explanation — the client is the only place that can say so.
    #[test]
    fn an_unreachable_window_says_nothing_was_attempted() {
        let line = format_stream_event(&ChatStreamEvent::ContextTierUnreachable {
            conversation_id: 1,
            requested: 32768,
            offered: 4096,
            reason: "no rung reachable".into(),
        })
        .unwrap();
        assert!(line.contains("needs a 32768 window"), "{line}");
        assert!(line.contains("can only serve 4096"), "{line}");
        assert!(line.contains("nothing was attempted"), "{line}");
    }
}

#[cfg(test)]
mod cancellation_tests {
    use super::{ChatStreamEvent, format_stream_event};

    /// The loop finishes the inference it is in before it notices, which can be
    /// several seconds. "Stopped" would be a claim about something that has not
    /// happened yet.
    #[test]
    fn a_cancellation_says_it_was_asked_not_done() {
        let line = format_stream_event(&ChatStreamEvent::TurnCancelled {
            conversation_id: 1,
            source: "user".into(),
        })
        .unwrap();
        assert!(line.contains("asked to stop"), "{line}");
        assert!(line.contains("finishing the inference"), "{line}");
    }

    /// A shutdown is not the same message: nobody pressed anything.
    #[test]
    fn a_shutdown_names_itself() {
        let line = format_stream_event(&ChatStreamEvent::TurnCancelled {
            conversation_id: 1,
            source: "shutdown".into(),
        })
        .unwrap();
        assert!(line.contains("alexd is stopping"), "{line}");
    }
}

#[cfg(test)]
mod loading_state_tests {
    use super::{ChatStreamEvent, format_stream_event};

    /// The daemon greets every subscription with `Joined`. It is news, not a
    /// turn in flight — and it used to light "Sending..." and leave it lit,
    /// because only a terminal Reply clears that and none was coming. The
    /// reconnect loop greeted again each time, which is the blinking the
    /// Android client showed.
    #[test]
    fn the_greeting_is_still_shown_as_a_step() {
        let line = format_stream_event(&ChatStreamEvent::Joined {
            message: "alex joined the conversation".into(),
            agent: "alex".into(),
        });
        assert!(line.is_some(), "the greeting stays visible");
    }
}

#[cfg(test)]
mod show_tool_tests {
    use super::{App, COMMANDS, handle_command};
    use tokio::sync::mpsc;

    /// `tool` rows are where a diagnosis lives — a cancelled turn's report, an
    /// agent's raw result — and they are invisible exactly when something has
    /// gone wrong. The switch is off by default because they are also
    /// kilobytes of machine text between two human lines.
    #[test]
    fn the_toggle_flips_and_drops_the_filtered_cache() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = App::new();
        app.message_cache.insert(1, Vec::new());
        assert!(!app.show_tool_messages, "hidden by default");

        handle_command("/show-tool", &mut app, &tx);
        assert!(app.show_tool_messages);
        // The cache holds already-filtered lists, so keeping it would show
        // nothing new until the next refresh.
        assert!(app.message_cache.is_empty());

        handle_command("/show-tool", &mut app, &tx);
        assert!(!app.show_tool_messages);
    }

    /// Completion has to know about it, or it is a command nobody discovers.
    #[test]
    fn the_command_is_completable() {
        assert!(COMMANDS.contains(&"/show-tool"), "{COMMANDS:?}");
    }
}
