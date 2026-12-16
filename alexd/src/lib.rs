//! The HTTP daemon: the router, its handlers and its authentication, in
//! front of an [`engine::Engine`].
//!
//! A handler parses the request, calls the engine and shapes the answer.
//! Anything that decides what an agent does belongs to `engine`.

mod wire;

use axum::extract::{Path, Query};
use axum::{
    Json, Router,
    extract::State,
    http::{Request, StatusCode},
    middleware::{self, Next},
    response::{
        IntoResponse,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, patch, post},
};
use futures::stream::{Stream, StreamExt};

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{broadcast, mpsc};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tracing::{debug, info, warn};

use api::{
    AgentExecRequest, AttachAgentRequest, ByPathParams, ByTaskParams, ChatRequest, ChatStreamEvent,
    CreateAgentRequest, CreateConversationRequest, HistoryParams, InferRequest, InferResponse,
    ListOrCsv, OllamaEndpointUpdate, PostMessageRequest, PostMessageResponse,
    SetConversationAgentsRequest, ShellRequest, TierQuery, UpdateAgentRequest, UpdateConfigRequest,
    UpdateConversationRequest,
};
use engine::{
    DEFAULT_CONTAINER_IMAGE, DEFAULT_MODEL, MAX_TOOL_CALLS, PREF_CODING_AGENT_MAX_CTX,
    PREF_MAX_AGENT_ROUNDS, PREF_MAX_LLM_STEPS, cancel_running_turn, cancel_turn,
    conversation_shell, display_name, emit, event_bus, execute_conversation_task, infer_models,
    max_agent_rounds, max_llm_steps, post_message_inner, reject_persona_summary,
    reject_summary_as_prompt, release_event_bus, set_max_agent_rounds, set_max_llm_steps,
    signal_turn_cancellation, start_turn_runner,
};
use llm::ToolCall;

pub use engine::Engine;

/// The daemon's state: the engine, and what only the daemon has.
#[derive(Clone)]
pub struct AppState {
    pub engine: Engine,
    /// Live infrastructure status snapshot, refreshed by the background poller.
    pub infra: tools::infra::SharedSnapshot,
    /// Process start, the denominator for `GET /metrics`.
    pub started_at: Instant,
}

/// The bearer token every request must present, when one is configured.
///
/// `None` means the daemon runs unauthenticated. That is deliberately allowed
/// so this change can be deployed without breaking a running setup, but it is
/// only safe on a trusted LAN: `/history` exposes every conversation and
/// `POST /chat` can burn the OpenAI key in `/var/lib/alex/key`.
#[derive(Clone, Default)]
pub struct Auth {
    token: Option<Arc<String>>,
}

/// Default on-disk location for the bearer token, mirroring the existing
/// `/var/lib/alex/key`.
pub const DEFAULT_TOKEN_PATH: &str = "/var/lib/alex/token";

static UPTIME_GAUGE: std::sync::LazyLock<prometheus::Gauge> = std::sync::LazyLock::new(|| {
    prometheus::register_gauge!("alex_uptime_seconds", "Seconds since the daemon started.")
        .expect("register alex_uptime_seconds")
});

/// Hand-written so the token can never reach a log line, a panic message, or
/// an `expect_err` payload. Deriving Debug here would print the secret.
impl std::fmt::Debug for Auth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Auth")
            .field(
                "token",
                if self.token.is_some() {
                    &"<redacted>"
                } else {
                    &"<none>"
                },
            )
            .finish()
    }
}

impl Auth {
    /// Load from `ALEXD_TOKEN`, falling back to `path`.
    ///
    /// Fails closed. A token file that exists but cannot be read or is empty
    /// is an error, not "no auth": alexd runs as `User=alex`, so a token
    /// written with `sudo tee` and then `chmod 600` is owned by root and
    /// unreadable by the daemon. Swallowing that would silently serve every
    /// endpoint unauthenticated after the operator had explicitly enabled
    /// auth — which is exactly what happened on 2026-08-26.
    ///
    /// A *missing* file is still fine, and means unauthenticated: that is the
    /// staged-rollout path.
    pub fn load(path: &str) -> Result<Self, String> {
        if let Ok(env_token) = std::env::var("ALEXD_TOKEN") {
            let t = env_token.trim().to_string();
            if !t.is_empty() {
                return Ok(Self {
                    token: Some(Arc::new(t)),
                });
            }
        }

        match std::fs::read_to_string(path) {
            Ok(contents) => {
                let t = contents.trim().to_string();
                if t.is_empty() {
                    return Err(format!(
                        "token file {path} is empty — remove it to run unauthenticated, \
                         or write a token into it"
                    ));
                }
                Ok(Self {
                    token: Some(Arc::new(t)),
                })
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self { token: None }),
            Err(e) => Err(format!(
                "token file {path} exists but cannot be read: {e}. alexd runs as the \
                 'alex' user — check ownership (chown alex:alex {path})"
            )),
        }
    }

    /// Construct directly from a token. Intended for tests.
    pub fn from_token(token: &str) -> Self {
        Self {
            token: Some(Arc::new(token.to_string())),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.token.is_some()
    }

    /// The configured token, for the daemon's own self-check. Deliberately not
    /// in the Debug impl, which redacts it.
    pub fn token(&self) -> Option<&str> {
        self.token.as_ref().map(|t| t.as_str())
    }

    /// True when `header` carries the configured token. Always true when no
    /// token is configured.
    fn accepts(&self, header: Option<&str>) -> bool {
        let Some(expected) = &self.token else {
            return true;
        };
        let Some(value) = header else {
            return false;
        };
        let Some(presented) = value
            .strip_prefix("Bearer ")
            .or_else(|| value.strip_prefix("bearer "))
        else {
            return false;
        };
        constant_time_eq(presented.trim().as_bytes(), expected.as_bytes())
    }
}

/// Reject any request without a valid bearer token.
///
/// Applied to every route, with no loopback exemption on purpose: Caddy will
/// eventually terminate TLS in front of alexd and proxy from 127.0.0.1, so
/// trusting loopback would silently disable auth for the whole internet the
/// moment the reverse proxy lands.
async fn require_auth(
    State(auth): State<Auth>,
    request: Request<axum::body::Body>,
    next: Next,
) -> impl IntoResponse {
    let header = request
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());

    if auth.accepts(header) {
        return next.run(request).await;
    }

    // Record who it was. Without this the line is unactionable: a single
    // rejection on 2026-08-29 could not be traced to a caller at all, and a
    // security warning you cannot attribute is only useful as an alarm, not as
    // a lead. peer identifies the machine; user_agent separates curl from the
    // Android app from our own reqwest clients, which send none.
    let peer = request
        .extensions()
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .map(|ci| ci.0.to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let user_agent = request
        .headers()
        .get(axum::http::header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("none");
    let had_header = request
        .headers()
        .contains_key(axum::http::header::AUTHORIZATION);

    warn!(
        path = %request.uri().path(),
        peer,
        user_agent,
        // A malformed token is a client bug; a missing one is a client that
        // does not know about auth at all. Very different things to chase.
        had_authorization_header = had_header,
        "rejected unauthenticated request"
    );
    (
        StatusCode::UNAUTHORIZED,
        Json(serde_json::json!({"error": "missing or invalid bearer token"})),
    )
        .into_response()
}

pub fn build_router(state: AppState) -> Router {
    build_router_with_auth(state, Auth::default())
}

pub fn build_router_with_auth(state: AppState, auth: Auth) -> Router {
    router_routes(state).layer(middleware::from_fn_with_state(auth, require_auth))
}

fn router_routes(state: AppState) -> Router {
    Router::new()
        .route("/status", get(status))
        .route("/infra", get(infra_status))
        .route("/ollama/endpoints", get(ollama_endpoints))
        .route("/ollama/tiers", get(ollama_tiers))
        .route("/ollama/endpoints/:name", patch(update_ollama_endpoint))
        .route("/chat", post(chat))
        .route("/infer", post(infer))
        .route("/chat/stream", post(chat_stream))
        .route("/history", get(history))
        .route(
            "/conversations",
            get(list_conversations).post(create_conversation),
        )
        .route(
            "/conversations/:id",
            get(get_conversation)
                .patch(update_conversation)
                .delete(delete_conversation_handler),
        )
        .route("/config", get(get_config).patch(update_config))
        .route("/metrics", get(get_metrics))
        .route("/conversations/:id/trace", get(get_trace))
        .route(
            "/conversations/:id/tasks",
            get(get_conversation_tasks).post(post_conversation_task),
        )
        .route("/conversations/by-path", get(get_conversation_by_path))
        .route("/conversations/by-task", get(get_conversation_by_task))
        .route("/agents", get(list_agents).post(create_agent))
        .route("/agents/:id", patch(update_agent))
        .route("/conversations/:id/events", get(conversation_events))
        .route("/conversations/:id/agent/exec", post(agent_exec))
        .route("/conversations/:id/agent/status", get(agent_status))
        .route("/conversations/:id/agent/stop", post(agent_stop))
        .route("/conversations/:id/cancel", post(cancel_turn_route))
        .route("/conversations/:id/agent/start", post(agent_start))
        .route("/conversations/:id/messages", post(post_message))
        .route(
            "/conversations/:id/shell",
            post(conversation_shell_endpoint),
        )
        .route(
            "/conversations/:id/agents",
            get(list_conversation_agents).put(set_conversation_agents),
        )
        .route("/conversations/:id/agent/attach", post(agent_attach))
        .with_state(state)
}

async fn status(State(state): State<AppState>) -> impl IntoResponse {
    let agents = state.engine.db.list_agents().await.unwrap_or_default();
    let agent_info: Vec<serde_json::Value> = agents
        .iter()
        .map(|a| {
            // `tools` rather than `image`: what an agent can do is its tool
            // set, and the image is the conversation's. Reporting `a.image`
            // here would now print an empty string for every agent, which
            // reads as "no container" rather than "not an agent property".
            serde_json::json!({
                "id": a.id,
                "name": a.name,
                "model": a.model,
                "tools": a.tools,
            })
        })
        .collect();

    Json(serde_json::json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "default_model": DEFAULT_MODEL,
        "max_llm_steps": max_llm_steps(),
        "coding_agent_max_ctx": llm::coding_agent_max_ctx(),
        "max_tool_calls": MAX_TOOL_CALLS,
        "skip_synthesis": state.engine.skip_synthesis,
        "agents": agent_info,
    }))
}

/// Return the scheduler's current in-memory worker table.
/// Stop whatever this conversation is doing, without killing it.
async fn cancel_turn_route(
    State(state): State<AppState>,
    Path(conversation_id): Path<i64>,
) -> impl IntoResponse {
    let cancelled = cancel_turn(&state.engine, conversation_id, "user").await;
    Json(serde_json::json!({
        "conversation_id": conversation_id,
        // False is not an error: asking a conversation that is not mid-turn to
        // stop is what a key pressed a moment too late looks like.
        "cancelled": cancelled,
    }))
}

async fn ollama_endpoints(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.engine.ollama.endpoint_statuses().await)
}

/// How many context tiers this fleet can hold at once, against how many are
/// configured. Read-only: nothing places a call by this.
///
/// An Ollama instance is keyed by `{model, num_ctx}`, so a ladder with more
/// rungs than the fleet can hold instances guarantees a reload on every rung
/// past the last. Exposed before changing anything, so the analysis can be
/// checked against a fleet rather than argued about.
async fn ollama_tiers(
    State(state): State<AppState>,
    Query(query): Query<TierQuery>,
) -> impl IntoResponse {
    let model = query.model.unwrap_or_else(|| DEFAULT_MODEL.to_string());
    match state.engine.ollama.tier_capacity(&model).await {
        Some(capacity) => Json(serde_json::json!(capacity)).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": "no Ollama pool is configured"})),
        )
            .into_response(),
    }
}

async fn update_ollama_endpoint(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(payload): Json<OllamaEndpointUpdate>,
) -> impl IntoResponse {
    if !state
        .engine
        .ollama
        .set_endpoint_enabled(&name, payload.enabled)
    {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": format!("unknown Ollama endpoint: {name}")})),
        )
            .into_response();
    }
    Json(serde_json::json!({"name": name, "enabled": payload.enabled})).into_response()
}

/// Return the current infrastructure status snapshot as JSON.
async fn infra_status(State(state): State<AppState>) -> impl IntoResponse {
    let snapshot = state.infra.read().map(|s| s.clone()).unwrap_or_default();
    let (up, down) = snapshot.up_down_counts();
    Json(serde_json::json!({
        "updated_at": snapshot.updated_at,
        "up": up,
        "down": down,
        "targets": snapshot.targets,
    }))
}

/// One turn, synchronously: post, wait for the round, return what was written.
///
/// It used to call `chat_internal` directly, which answers as the
/// conversation's single host agent. That bypassed the runner entirely — no
/// rounds, no gate, no `alex`, no mentions between agents — so the whole
/// multi-agent architecture was unreachable from the endpoint the moulinette,
/// both benchmark adapters, the CLI and the nvim plugin all use. Two exercises
/// written to test it failed with `message:assistant:command`, the host, and
/// that is how this was found.
///
/// **It waits for the end of the turn, not for the first agent's reply.** With
/// one speaker the two are the same; with several, the first reply is an
/// arbitrary one of them. Waiting for the turn is the only definition that
/// still means something, and it keeps a moulinette timing a whole turn.
async fn chat(
    State(state): State<AppState>,
    Json(payload): Json<ChatRequest>,
) -> impl IntoResponse {
    let conversation_id = payload.conversation_id.unwrap_or(1);
    let request_start = Instant::now();

    // `!` is a command in the conversation's container: no agent, no round,
    // nothing for a runner to do. Routed straight out to the shell path, which
    // is now the only thing in the daemon that can execute one.
    if let Some(command) = payload.content.strip_prefix('!') {
        return run_conversation_shell(
            &state,
            conversation_id,
            command,
            None,
            payload.timeout_secs,
        )
        .await;
    }

    let posted = match post_message_inner(&state.engine, conversation_id, &payload.content).await {
        Ok((id, _invited)) => id,
        Err((status, msg)) => {
            return (status, Json(serde_json::json!({"error": msg}))).into_response();
        }
    };

    let Some((_started, done)) = start_turn_runner(&state.engine, conversation_id) else {
        return draining_response();
    };

    // Subscribe before waiting: a turn that finishes between the two would
    // otherwise never wake us.
    let waiter = done.notified();
    let wait = async {
        waiter.await;
    };
    let timed_out = match payload.timeout_secs {
        Some(secs) => tokio::time::timeout(Duration::from_secs(secs), wait)
            .await
            .is_err(),
        None => {
            wait.await;
            false
        }
    };

    // Whatever was written, whoever wrote it. A timed-out turn still returns
    // what it managed to say rather than nothing.
    let reply = replies_since(&state, conversation_id, posted).await;
    let elapsed_ms = request_start.elapsed().as_millis() as u64;

    if timed_out && reply.is_empty() {
        return (
            StatusCode::REQUEST_TIMEOUT,
            Json(serde_json::json!({
                "error": format!("chat timed out after {}s", payload.timeout_secs.unwrap_or(0))
            })),
        )
            .into_response();
    }

    Json(api::ChatResponse {
        reply,
        conversation_id,
        elapsed_ms,
    })
    .into_response()
}

/// Everything written in this conversation after `after_id`, as one reply.
///
/// Authors are named only when there are several, so a single-agent
/// conversation reads exactly as it did before — which is what the 51
/// moulinette exercises assert on.
async fn replies_since(state: &AppState, conversation_id: i64, after_id: i64) -> String {
    let Ok(history) = state.engine.db.load_history(conversation_id, 50).await else {
        return String::new();
    };
    let mut written: Vec<&store::Message> = history
        .iter()
        .filter(|m| m.id > after_id && m.role == "assistant")
        .collect();
    written.sort_by_key(|m| m.id);

    let names: HashMap<i64, String> = state
        .engine
        .db
        .list_agents()
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|a| (a.id, a.name))
        .collect();

    let several = written
        .iter()
        .filter_map(|m| m.agent_id)
        .collect::<HashSet<_>>()
        .len()
        > 1;

    written
        .iter()
        .map(|m| {
            if several {
                // `display_name`, not a fallback to "alex": an author whose
                // agent row is gone -- a deleted agent still has the messages
                // it wrote -- would otherwise have its words attributed to
                // alex, which is a misattribution rather than a missing name.
                let who = match m.agent_id {
                    Some(id) => display_name(&names, id),
                    None => "alex".to_string(),
                };
                format!("[{who}] {}", m.content)
            } else {
                m.content.clone()
            }
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Post the message, run the turn, and stream what every participant writes.
///
/// The bus is subscribed to *before* the message is posted. Subscribing after
/// would drop whatever the first agent emits between the insert and the
/// subscribe, which on a fast gate is the gate decision itself -- the one event
/// the exercise about passing a turn asserts on.
fn chat_stream_through_runner(
    state: AppState,
    payload: ChatRequest,
    conversation_id: i64,
    sender: mpsc::UnboundedSender<ChatStreamEvent>,
) {
    let mut bus_rx = event_bus(&state.engine, conversation_id).subscribe();
    let relay_sender = sender.clone();
    let relay = tokio::spawn(async move {
        // A lagged receiver has missed events but is still live; only a closed
        // bus ends the relay.
        loop {
            match bus_rx.recv().await {
                Ok(event) => {
                    if relay_sender.send(event).is_err() {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    warn!(conversation_id, skipped = n, "chat stream lagged");
                }
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    let timeout_secs = payload.timeout_secs;
    let cancel_on_disconnect = payload.cancel_on_disconnect;
    tokio::spawn(async move {
        let started = Instant::now();
        let posted =
            match post_message_inner(&state.engine, conversation_id, &payload.content).await {
                Ok((id, _invited)) => id,
                Err((_status, message)) => {
                    emit(&Some(sender), ChatStreamEvent::Error { message });
                    relay.abort();
                    release_event_bus(&state.engine, conversation_id);
                    return;
                }
            };

        let Some((_mine, done)) = start_turn_runner(&state.engine, conversation_id) else {
            emit(
                &Some(sender),
                ChatStreamEvent::Error {
                    message: "alexd is shutting down: the message was saved but no turn was started. Retry once it is back.".to_string(),
                },
            );
            relay.abort();
            release_event_bus(&state.engine, conversation_id);
            return;
        };
        let wait = async {
            done.notified().await;
        };
        let finished = match (timeout_secs, cancel_on_disconnect) {
            (Some(secs), false) => tokio::time::timeout(Duration::from_secs(secs), wait)
                .await
                .is_ok(),
            (Some(secs), true) => tokio::select! {
                r = tokio::time::timeout(Duration::from_secs(secs), wait) => r.is_ok(),
                _ = sender.closed() => false,
            },
            (None, true) => tokio::select! {
                _ = wait => true,
                _ = sender.closed() => false,
            },
            (None, false) => {
                wait.await;
                true
            }
        };

        if !finished && cancel_on_disconnect {
            cancel_running_turn(&state.engine, conversation_id).await;
        }

        if finished {
            emit(
                &Some(sender),
                ChatStreamEvent::Reply {
                    content: replies_since(&state, conversation_id, posted).await,
                    conversation_id,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                },
            );
        } else {
            emit(
                &Some(sender),
                ChatStreamEvent::Error {
                    message: format!("chat timed out after {}s", timeout_secs.unwrap_or(0)),
                },
            );
        }
        relay.abort();
        release_event_bus(&state.engine, conversation_id);
    });
}

/// The streaming twin of [`chat`], and it goes through the runner for the same
/// reason.
///
/// This is the endpoint the moulinette, both benchmark adapters, the CLI and
/// the nvim plugin actually use, so leaving it on `chat_internal` kept the
/// whole multi-agent architecture unreachable from everything that exercises
/// it -- `/chat` alone was not enough, and two exercises written to observe a
/// gate and a dispatch failed with a single reply from the host agent.
///
/// Events come from the conversation's broadcast bus rather than from a
/// private channel, because the runner's rounds emit there: a gate decision or
/// a second agent's tool call has no other way to reach this subscriber. The
/// stream therefore does *not* forward back onto the bus the way it used to --
/// that would now be a loop.
async fn chat_stream(
    State(state): State<AppState>,
    Json(payload): Json<ChatRequest>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let (sender, receiver) = mpsc::unbounded_channel::<ChatStreamEvent>();
    let conversation_id = payload.conversation_id.unwrap_or(1);

    // Same bus as /chat and the SSE subscribers. Inserting a fresh one here
    // would orphan anyone already listening on this conversation.
    let broadcast_tx = event_bus(&state.engine, conversation_id);

    // `!` is a command in the conversation's container: no agent, no round,
    // nothing for a runner to do.
    //
    // Only this path forwards its events onto the bus. The runner path already
    // reads *from* the bus, so forwarding there would feed it its own events
    // for ever -- which is also why the shell runs through `conversation_shell`
    // here rather than through `run_conversation_shell`: that one publishes to
    // the bus itself, and `finish_chat_stream` below would publish it again.
    if let Some(command) = payload.content.strip_prefix('!') {
        let command = command.to_string();
        let timeout_secs = payload.timeout_secs;
        let shell_state = state.clone();
        tokio::spawn(async move {
            let started = Instant::now();
            match conversation_shell(
                &shell_state.engine,
                conversation_id,
                &command,
                None,
                timeout_secs,
            )
            .await
            {
                Ok((transcript, _exit_code)) => emit(
                    &Some(sender),
                    ChatStreamEvent::Reply {
                        content: transcript,
                        conversation_id,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                    },
                ),
                Err((_status, message)) => emit(&Some(sender), ChatStreamEvent::Error { message }),
            }
            release_event_bus(&shell_state.engine, conversation_id);
        });
        return finish_chat_stream(receiver, Some(broadcast_tx));
    }

    chat_stream_through_runner(state.clone(), payload, conversation_id, sender.clone());
    finish_chat_stream(receiver, None)
}

/// The one place an SSE chat stream is built, so both paths return the same
/// opaque type.
///
/// `bus` is `Some` only for the direct path, which produces its events on a
/// private channel and has to publish them for other subscribers. The runner
/// path is already reading the bus and must not write back to it.
fn finish_chat_stream(
    receiver: mpsc::UnboundedReceiver<ChatStreamEvent>,
    bus: Option<broadcast::Sender<ChatStreamEvent>>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let stream = UnboundedReceiverStream::new(receiver).map(move |event| {
        if let Some(bus) = &bus {
            let _ = bus.send(event.clone());
        }
        let data = serde_json::to_string(&event).unwrap_or_default();
        Ok(Event::default().data(data))
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn conversation_events(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    // Who is in this conversation. The participant list, not a host: a
    // conversation has several agents and naming one of them was a leftover
    // from when it could only have one.
    let agent = {
        let mut names: Vec<String> = Vec::new();
        for agent_id in state
            .engine
            .db
            .conversation_agents(id)
            .await
            .unwrap_or_default()
        {
            if let Ok(Some(a)) = state.engine.db.get_agent(agent_id).await {
                names.push(a.name);
            }
        }
        if names.is_empty() {
            "alex".to_string()
        } else {
            names.join(", ")
        }
    };
    let greeting = ChatStreamEvent::Joined {
        message: format!("{agent} joined the conversation"),
        agent,
    };

    // Create the bus if this is the first subscriber. Previously an idle
    // conversation had none, so the stream closed immediately and the client
    // had to race the next turn to catch anything.
    let rx = event_bus(&state.engine, id).subscribe();

    let greeting_stream = futures::stream::once(async move {
        let data = serde_json::to_string(&greeting).unwrap_or_default();
        Ok(Event::default().data(data))
    });

    let events = tokio_stream::wrappers::BroadcastStream::new(rx).filter_map(|item| async {
        match item {
            Ok(event) => {
                let data = serde_json::to_string(&event).unwrap_or_default();
                Some(Ok(Event::default().data(data)))
            }
            // Lagged: the subscriber fell behind the 64-event buffer. Skip the
            // gap rather than ending the stream.
            Err(_) => None,
        }
    });

    let stream: futures::stream::BoxStream<'static, Result<Event, Infallible>> =
        Box::pin(greeting_stream.chain(events));

    Sse::new(stream).keep_alive(KeepAlive::default())
}

/// One prompt in, one answer out.
///
/// No conversation is created, no history is loaded, nothing is persisted. It
/// exists because the alternative was to borrow a conversation: a caller like
/// `needle suggest` wanting one suggestion had to post into Default, which
/// dragged in ten messages of unrelated context and left its own behind.
///
/// It goes through `state.engine.ollama`, so it uses the endpoint pool and its
/// placement rules like everything else. Ollama only: the point is the local
/// GPUs, and an OpenAI call needs no pool.
async fn infer(
    State(state): State<AppState>,
    Json(payload): Json<InferRequest>,
) -> impl IntoResponse {
    if payload.prompt.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "Empty prompt"})),
        )
            .into_response();
    }

    let model = payload
        .model
        .as_deref()
        .unwrap_or(DEFAULT_MODEL)
        .to_string();
    if !infer_models().contains(&model) {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": format!("model {model:?} is not available for direct inference"),
                "allowed": infer_models(),
            })),
        )
            .into_response();
    }

    let start = Instant::now();
    if let Err(e) = state.engine.ollama.ensure_model(&model).await {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": format!("model unavailable: {e}")})),
        )
            .into_response();
    }

    let mut messages = Vec::new();
    if let Some(system) = payload.system.as_deref().filter(|s| !s.trim().is_empty()) {
        messages.push(llm::ChatMessage::new("system", system));
    }
    messages.push(llm::ChatMessage::new("user", &payload.prompt));

    let content_tokens =
        llm::estimate_tokens_from_bytes(messages.iter().map(|m| m.content.len()).sum::<usize>());
    let options = llm::api::ChatOptions {
        num_ctx: Some(llm::minimal_num_ctx(
            content_tokens,
            llm::context_window(&model),
        )),
        num_gpu: Some(999),
        // 1536, not 1024: a caller that names no limit wants a whole
        // answer, and the shorter default cut them.
        num_predict: Some(payload.max_tokens.unwrap_or(1536)),
    };

    match state
        .engine
        .ollama
        .chat(
            &model,
            messages,
            Some(options),
            Some(payload.think.unwrap_or(false)),
        )
        .await
    {
        Ok((response, timing)) => {
            let elapsed_ms = start.elapsed().as_millis() as u64;
            info!(
                model,
                elapsed_ms,
                prompt_tokens = timing.prompt_eval_count,
                completion_tokens = timing.eval_count,
                empty = response.trim().is_empty(),
                "POST /infer"
            );
            // An empty answer is a 200 as far as HTTP is concerned, and the
            // caller gets "". Say so here, or the only trace of a turn that
            // produced nothing is a token count nobody was reading -- which is
            // how a thinking-exhausted call spent 33s looking like a success.
            if response.trim().is_empty() {
                warn!(
                    model,
                    completion_tokens = timing.eval_count,
                    "POST /infer returned an empty response; \
                     the output budget may have gone on reasoning"
                );
            }
            Json(InferResponse {
                model,
                response,
                elapsed_ms,
                prompt_tokens: timing.prompt_eval_count,
                completion_tokens: timing.eval_count,
            })
            .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("inference failed: {e}")})),
        )
            .into_response(),
    }
}

/// The agents taking part in a conversation.
async fn list_conversation_agents(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match state.engine.db.conversation_agents(id).await {
        Ok(ids) => {
            Json(serde_json::json!({"conversation_id": id, "agent_ids": ids})).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("Database error: {e}")})),
        )
            .into_response(),
    }
}

/// Replace the participant list.
///
/// Every id is checked before any is written: a list half-applied would leave a
/// conversation nobody asked for, and the caller would read the 400 as "nothing
/// happened" -- the same rule `PATCH /config` follows.
async fn set_conversation_agents(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Json(payload): Json<SetConversationAgentsRequest>,
) -> impl IntoResponse {
    match state.engine.db.get_conversation(id).await {
        Ok(Some(_)) => {}
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({"error": format!("Conversation {id} not found")})),
            )
                .into_response();
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": format!("Database error: {e}")})),
            )
                .into_response();
        }
    }

    let mut seen = HashSet::new();
    let mut agent_ids = Vec::new();
    for agent_id in &payload.agent_ids {
        match state.engine.db.get_agent(*agent_id).await {
            Ok(Some(_)) => {}
            Ok(None) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"error": format!("Agent {agent_id} not found")})),
                )
                    .into_response();
            }
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": format!("Database error: {e}")})),
                )
                    .into_response();
            }
        }
        // A duplicate would be a participant answering twice per round.
        if seen.insert(*agent_id) {
            agent_ids.push(*agent_id);
        }
    }

    if let Err(e) = state
        .engine
        .db
        .set_conversation_agents(id, &agent_ids)
        .await
    {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("Database error: {e}")})),
        )
            .into_response();
    }
    info!(conversation_id = id, ?agent_ids, "PUT conversation agents");
    Json(serde_json::json!({"conversation_id": id, "agent_ids": agent_ids})).into_response()
}

/// Run a command for a conversation and answer with its transcript.
///
/// Shared by the dedicated endpoint and by the `!` compatibility path in
/// `post_message`, so both store the same row and broadcast the same event.
async fn run_conversation_shell(
    state: &AppState,
    conversation_id: i64,
    command: &str,
    working_dir: Option<&str>,
    timeout_secs: Option<u64>,
) -> axum::response::Response {
    let started = Instant::now();
    // Tolerated rather than required: `POST /shell` takes a bare command, but
    // a client forwarding what the user typed should not have to strip it.
    let command = command.strip_prefix('!').unwrap_or(command);
    match conversation_shell(
        &state.engine,
        conversation_id,
        command,
        working_dir,
        timeout_secs,
    )
    .await
    {
        Ok((transcript, exit_code)) => {
            // Echoed so every watcher of the conversation sees the command and
            // its output arrive, the same way a reply does.
            let _ = event_bus(&state.engine, conversation_id).send(ChatStreamEvent::Reply {
                content: transcript.clone(),
                conversation_id,
                elapsed_ms: started.elapsed().as_millis() as u64,
            });
            Json(api::ShellResponse {
                conversation_id,
                transcript,
                exit_code,
                elapsed_ms: started.elapsed().as_millis() as u64,
            })
            .into_response()
        }
        Err((status, message)) => {
            (status, Json(serde_json::json!({"error": message}))).into_response()
        }
    }
}

/// `POST /conversations/:id/shell` -- a command a person typed.
///
/// Separate from `/messages` on purpose. Detecting a shell command by looking
/// for a `!` at the front of message content meant that any text reaching the
/// chat path could become one, and the turn runner reaches that path with the
/// unread messages joined together.
async fn conversation_shell_endpoint(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Json(payload): Json<ShellRequest>,
) -> impl IntoResponse {
    info!(id, command = %payload.command, "POST /conversations/:id/shell");
    run_conversation_shell(
        &state,
        id,
        &payload.command,
        payload.working_dir.as_deref(),
        payload.timeout_secs,
    )
    .await
}

/// Store a message and return at once, leaving the answering to the runner.
///
/// `POST /chat` keeps its synchronous contract -- moulinette times a turn by it
/// and the CLI prints its body -- but an interactive client must not be held
/// hostage by an inference that can run for minutes. Here the message is
/// durable before the response is written, and everything after that reaches
/// the caller through `GET /conversations/:id/events`.
async fn post_message(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Json(payload): Json<PostMessageRequest>,
) -> impl IntoResponse {
    // Routed before anything is stored. A `!` command is not a message in this
    // conversation's sense, and the old order -- persist as `user`, then notice
    // the `!` -- is what put it in front of the turn runner in the first place.
    //
    // Kept here as well as on `/conversations/:id/shell` because no client has
    // ever had to know: alexk, the Neovim plugin and the TUI all send the raw
    // text and let the daemon decide. Removing this would silently start
    // sending their `!ls` to a model.
    if let Some(command) = payload.content.strip_prefix('!') {
        return run_conversation_shell(&state, id, command, None, None).await;
    }

    let (message_id, invited) = match post_message_inner(&state.engine, id, &payload.content).await
    {
        Ok(v) => v,
        Err((status, msg)) => {
            return (status, Json(serde_json::json!({"error": msg}))).into_response();
        }
    };

    let Some((started, _done)) = start_turn_runner(&state.engine, id) else {
        return draining_response();
    };
    let queued = !started;

    info!(conversation_id = id, message_id, queued, "POST message");
    (
        StatusCode::ACCEPTED,
        Json(PostMessageResponse {
            message_id,
            conversation_id: id,
            queued,
            invited,
        }),
    )
        .into_response()
}

/// The reply a request gets once draining has started.
fn draining_response() -> axum::response::Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(serde_json::json!({
            "error": "alexd is shutting down: finishing the turns already running and starting none. Retry once it is back."
        })),
    )
        .into_response()
}

async fn history(
    State(state): State<AppState>,
    Query(params): Query<HistoryParams>,
) -> impl IntoResponse {
    let limit = params.limit.unwrap_or(50);
    let conversation_id = params.conversation_id.unwrap_or(1);
    debug!(limit, conversation_id, "GET /history");
    match state.engine.db.load_history(conversation_id, limit).await {
        Ok(messages) => {
            let response: Json<Vec<api::Message>> = Json(wire::all(messages, wire::message));
            response.into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Error loading history: {e}"),
        )
            .into_response(),
    }
}

async fn list_conversations(State(state): State<AppState>) -> impl IntoResponse {
    debug!("GET /conversations");
    let started = std::time::Instant::now();
    match state.engine.db.list_conversations().await {
        Ok(mut conversations) => {
            let queried = started.elapsed();
            // One `docker ps` for the whole list. This used to ask per
            // conversation, and each answer spawned a blocking `docker
            // inspect`: 14ms apiece, serially, for every conversation that had
            // ever started a container.
            let live = state.engine.agent.running_conversations().await;
            for conversation in &mut conversations {
                if !live.contains(&conversation.id) {
                    conversation.working_dir = None;
                }
            }
            let total = started.elapsed();
            debug!(
                conversations = conversations.len(),
                live = live.len(),
                query_ms = queried.as_millis() as u64,
                total_ms = total.as_millis() as u64,
                "GET /conversations served"
            );
            if total.as_millis() > 250 {
                warn!(
                    conversations = conversations.len(),
                    query_ms = queried.as_millis() as u64,
                    total_ms = total.as_millis() as u64,
                    "GET /conversations is slow"
                );
            }
            Json(wire::all(conversations, wire::conversation)).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Error listing conversations: {e}"),
        )
            .into_response(),
    }
}

async fn create_conversation(
    State(state): State<AppState>,
    Json(payload): Json<CreateConversationRequest>,
) -> impl IntoResponse {
    // The container image belongs to the conversation now. A caller that names
    // an agent and no image means the one that agent used to carry — the same
    // rule the v14 migration applied to existing conversations. Without this,
    // every client that creates a conversation with agent_id and expects a
    // container silently gets none.
    // The container image belongs to the conversation, and only to it. It used
    // to be copied off the named agent's row at creation, which is how a
    // description of an agent quietly decided a container. `None` here is not
    // "no container": it resolves to DEFAULT_CONTAINER_IMAGE when one is
    // actually needed, so a conversation that never runs a tool never creates
    // one.
    let image = payload.image.clone().filter(|i| !i.trim().is_empty());

    info!(
        title = payload.title.as_deref().unwrap_or(""),
        backend = payload.backend.as_deref().unwrap_or("ollama"),
        model = payload.model.as_deref().unwrap_or(DEFAULT_MODEL),
        agent_id = payload.agent_id,
        "POST /conversations"
    );
    let title = payload.title.as_deref().unwrap_or("");
    let backend = payload.backend.as_deref().unwrap_or("ollama");
    let model = payload.model.as_deref().unwrap_or(DEFAULT_MODEL);

    match state
        .engine
        .db
        .create_conversation(
            title,
            backend,
            model,
            payload.system_prompt.as_deref(),
            payload.max_planner_depth.map(|v| v as i32),
            payload.path.as_deref(),
            image.as_deref(),
        )
        .await
    {
        Ok(conv) => {
            // Bind the task before anything else touches the row, so a client
            // that creates a conversation for a task can look it up by that
            // task on its very next pass rather than on the one after.
            if let Some(task_id) = payload.task_id.as_deref()
                && let Err(e) = state
                    .engine
                    .db
                    .set_conversation_task(conv.id, Some(task_id))
                    .await
            {
                warn!(conversation_id = conv.id, error = %e, "cannot bind the task");
            }

            // Seat the participants.
            //
            // The named agent first: `conversations.agent_id` set the host but
            // never put it in `conversation_agents`, which went unnoticed while
            // an empty list made the runner fall back to
            // `conversation.agent_id` anyway. Seating alex makes the list
            // non-empty, so that fallback stops firing — and without this the
            // named agent would never speak in a conversation created through
            // the API.
            //
            // Then alex, because present by default has to hold for
            // conversations created after the migration too, not only for the
            // ones that existed when it ran.
            let mut participants = state
                .engine
                .db
                .conversation_agents(conv.id)
                .await
                .unwrap_or_default();
            if let Some(agent_id) = payload.agent_id
                && !participants.contains(&agent_id)
            {
                participants.push(agent_id);
            }
            if let Ok(Some(alex)) = state.engine.db.get_agent_by_name("alex").await
                && !participants.contains(&alex.id)
            {
                participants.push(alex.id);
            }
            if !participants.is_empty()
                && let Err(e) = state
                    .engine
                    .db
                    .set_conversation_agents(conv.id, &participants)
                    .await
            {
                warn!(conversation_id = conv.id, error = %e, "cannot seat participants");
            }
            (StatusCode::CREATED, Json(wire::conversation(conv))).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Error creating conversation: {e}"),
        )
            .into_response(),
    }
}

async fn get_conversation(State(state): State<AppState>, Path(id): Path<i64>) -> impl IntoResponse {
    info!(id, "GET /conversations/:id");
    match state.engine.db.get_conversation(id).await {
        Ok(Some(mut conv)) => {
            if !state.engine.agent.is_running(id).await {
                conv.working_dir = None;
            }
            Json(wire::conversation(conv)).into_response()
        }
        Ok(None) => (StatusCode::NOT_FOUND, "Conversation not found").into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Error loading conversation: {e}"),
        )
            .into_response(),
    }
}

async fn delete_conversation_handler(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    info!(id, "DELETE /conversations/:id");

    // Stop container if running, ignore errors (may not exist)
    let _ = state.engine.agent.stop(id).await;

    // Remove docker volume
    if let Err(e) = container::docker::remove_volume(id) {
        warn!(id, error = %e, "failed to remove agent volume");
    }

    // Delete from database
    match state.engine.db.delete_conversation(id).await {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => (StatusCode::NOT_FOUND, "Conversation not found").into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Error: {e}")).into_response(),
    }
}

async fn update_conversation(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Json(payload): Json<UpdateConversationRequest>,
) -> impl IntoResponse {
    info!(id, agent_id = payload.agent_id, "PATCH /conversations/:id");

    // Verify conversation exists
    match state.engine.db.get_conversation(id).await {
        Ok(Some(_)) => {}
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({"error": "Conversation not found"})),
            )
                .into_response();
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": format!("{e}")})),
            )
                .into_response();
        }
    }

    // If agent_id is provided, verify agent exists
    if let Some(agent_id) = payload.agent_id {
        match state.engine.db.get_agent(agent_id).await {
            Ok(Some(_)) => {}
            Ok(None) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"error": format!("Agent {} not found", agent_id)})),
                )
                    .into_response();
            }
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": format!("{e}")})),
                )
                    .into_response();
            }
        }
    }

    if let Some(task_id) = payload.task_id.as_deref() {
        let task_id = task_id.trim();
        let bound = (!task_id.is_empty()).then_some(task_id);
        if let Err(e) = state.engine.db.set_conversation_task(id, bound).await {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": format!("{e}")})),
            )
                .into_response();
        }
        info!(id, task_id, "conversation bound to a task");
    }
    if let Err(e) = state
        .engine
        .db
        .set_conversation_agent(id, payload.agent_id)
        .await
    {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("{e}")})),
        )
            .into_response();
    }

    match state.engine.db.get_conversation(id).await {
        Ok(Some(conv)) => Json(wire::conversation(conv)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": "Conversation not found"})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("{e}")})),
        )
            .into_response(),
    }
}

async fn list_agents(State(state): State<AppState>) -> impl IntoResponse {
    info!("GET /agents");
    match state.engine.db.list_agents().await {
        Ok(agents) => Json(wire::all(agents, wire::agent)).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Error listing agents: {e}"),
        )
            .into_response(),
    }
}

async fn create_agent(
    State(state): State<AppState>,
    Json(payload): Json<CreateAgentRequest>,
) -> impl IntoResponse {
    if let Some(summary) = payload.summary.as_deref()
        && let Some(why) = reject_persona_summary(summary)
    {
        return (StatusCode::BAD_REQUEST, why).into_response();
    }
    if let Some(prompt) = payload.prompt.as_deref()
        && let Some(why) = reject_summary_as_prompt(prompt)
    {
        return (StatusCode::BAD_REQUEST, why).into_response();
    }

    let tools: Vec<store::AgentTool> = payload
        .tools
        .clone()
        .map(ListOrCsv::into_vec)
        .unwrap_or_default()
        .iter()
        .filter_map(|n| store::AgentTool::parse(n))
        .collect();

    info!(name = %payload.name, "POST /agents");
    match state
        .engine
        .db
        .create_agent(
            &payload.name,
            payload.enabled,
            payload.prompt.as_deref().unwrap_or(""),
            &payload
                .model
                .clone()
                .map(ListOrCsv::into_vec)
                .unwrap_or_default(),
            payload.summary.as_deref().unwrap_or(""),
            &tools,
        )
        .await
    {
        Ok(agent) => (StatusCode::CREATED, Json(wire::agent(agent))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Error creating agent: {e}"),
        )
            .into_response(),
    }
}

/// Look up the conversation bound to a Continuity task.
///
/// The counterpart of `by-path`, for the other thing a conversation can be
/// bound to. `conversations.task_id` has been settable and readable since it
/// was added but never searchable, so a client driving conversations from the
/// tracker could not ask the one question it has to ask -- has this task been
/// handed out already -- and had to bind the task into `path` instead, which
/// is where the workspace the agent works in is named.
async fn get_conversation_by_task(
    State(state): State<AppState>,
    Query(params): Query<ByTaskParams>,
) -> impl IntoResponse {
    debug!(task_id = %params.task_id, "GET /conversations/by-task");
    match state
        .engine
        .db
        .get_conversation_by_task(&params.task_id)
        .await
    {
        Ok(Some(c)) => Json(wire::conversation(c)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": "no conversation for that task"})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("{e}")})),
        )
            .into_response(),
    }
}

/// Look up the conversation bound to a workspace path.
///
/// The editor plugin calls this when a file is opened: one conversation per
/// article, found again from any machine because the mapping lives here rather
/// than in the client.
async fn get_conversation_by_path(
    State(state): State<AppState>,
    Query(params): Query<ByPathParams>,
) -> impl IntoResponse {
    debug!(path = %params.path, "GET /conversations/by-path");
    match state.engine.db.get_conversation_by_path(&params.path).await {
        Ok(Some(c)) => Json(wire::conversation(c)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": "no conversation for that path"})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("{e}")})),
        )
            .into_response(),
    }
}

/// The full record of what the agent did in one conversation.
///
/// Exists because every behavioural conclusion in this project so far was drawn
/// by grepping logs truncated at 200 characters, and several were wrong: a
/// 976 KB tool result looked like a short preview, and "the model invented an
/// id" turned out three times to be the model reading a real one. The logs
/// cannot show what the model actually received, so they cannot explain what it
/// did with it.
///
/// Returns every inference with its context window, prompt tokens and duration,
/// and every tool call with its full arguments, full output and duration —
/// plus a summary so two runs can be compared without summing by hand.
/// The task list a conversation carries, for the clients.
///
/// Everything, not just the open ones and not just one scope: a panel that
/// hides what is done cannot show progress, and the caller filters what it
/// wants to display. `scope` is in each row for the day that filter is wanted.
async fn get_conversation_tasks(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match state.engine.db.list_conversation_tasks(id).await {
        Ok(tasks) => Json(wire::all(tasks, wire::task)).into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("could not read the task list: {error}"),
        )
            .into_response(),
    }
}

/// `POST /conversations/:id/tasks` -- the `conversation_task` tool, without a
/// model.
///
/// Everything the tool does is daemon-side: rows, links and the wake. Putting
/// a plan on a conversation therefore cost an inference only because the one
/// door to it was a tool call, so laying down four tasks meant four turns of a
/// 9b model on the one GPU -- and a model that writes `after: [3]` where it
/// meant `[2]` is a plan nobody asked for. A caller that already knows the
/// plan writes it here for free and lets the agents run it.
///
/// The body is the tool's own arguments, unchanged, so there is one schema to
/// learn and one implementation to keep correct.
///
/// Attributed to `alex`: `wake_assignee` looks the author up in the roster,
/// and a message with no author is indistinguishable from a human one to every
/// reader of the table -- the delegation would read back as a fresh request.
/// This is the same attribution the orchestrator's own calls carry.
async fn post_conversation_task(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Json(payload): Json<serde_json::Value>,
) -> impl IntoResponse {
    let action = payload
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim()
        .to_string();
    info!(id, action = %action, "POST /conversations/:id/tasks");

    if let Ok(None) | Err(_) = state.engine.db.get_conversation(id).await {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": format!("Conversation {id} not found")})),
        )
            .into_response();
    }

    let call = ToolCall {
        id: None,
        function: llm::ToolCallFunction {
            name: "conversation_task".to_string(),
            arguments: payload.clone(),
        },
    };
    // Attributed to the person, not to `alex`.
    //
    // This route is `alex task add` arriving over HTTP: a human asked for it,
    // and recording alex as the author made the panel say an agent created
    // something it cannot create — alex holds no `conversation_task`, and
    // `validate_tool_allowed` is what keeps it that way. A creator that never
    // creates anything is exactly the row that makes somebody ask which agent
    // is putting tasks on the list.
    //
    // What remains true after this: every author in the column is either
    // lawrence, who has the tool, or the person, who typed the command.
    let actor = store::human_handle();
    let (output, exit_code) = execute_conversation_task(&state.engine.db, id, &actor, &call).await;

    if exit_code != 0 {
        // The executor's refusals name what would satisfy them, so they are
        // the whole answer and not a status code's worth of it.
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": output, "exit_code": exit_code})),
        )
            .into_response();
    }

    // An assignment seats the agent and writes the message that addresses it,
    // but it does not run anything: inside a tool call the runner is already
    // turning and collects it on its next pass. There is no runner here, so
    // without this the task would sit assigned and announced to nobody, which
    // looks exactly like an agent ignoring its work. Not awaited -- answering
    // takes a minute and the caller's point was to pay nothing.
    let addressed = matches!(action.as_str(), "add" | "assign")
        && payload
            .get("assign_to")
            .and_then(|v| v.as_str())
            .is_some_and(|name| !name.trim().is_empty());
    let woke = addressed && start_turn_runner(&state.engine, id).is_some();

    (
        StatusCode::OK,
        Json(serde_json::json!({"output": output, "exit_code": 0, "woke": woke})),
    )
        .into_response()
}

async fn get_trace(Path(id): Path<i64>) -> impl IntoResponse {
    match engine::trace::get(id) {
        Some(t) => Json(serde_json::json!({
            "conversation_id": t.conversation_id,
            "summary": t.summary(),
            "turns": t.turns,
        }))
        .into_response(),
        None => (
            StatusCode::NOT_FOUND,
            "no trace for that conversation (only the most recent are kept)",
        )
            .into_response(),
    }
}

/// Where wall clock goes, in Prometheus text format.
///
/// Exists because the same question previously required attributing gaps
/// between log lines — unreproducible, and wrong for months: CLAUDE.md
/// asserted container work was 62-79% of wall clock when inference is ~86% and
/// container commands are under 1%. Summing Ollama's own `chat timing` lines is
/// no substitute either: only about a third of calls emit one, a fourfold
/// undercount.
///
/// Histograms rather than means, deliberately. A mean is what let the original
/// mistake stand: `run_command` averages 0.2-0.4s, blending hundreds of
/// `mkdir`s with a handful of `cargo build`s. Nearly every failed exercise dies
/// at the wall clock, so the tail is the whole question.
///
/// No Prometheus server is required — the text format reads fine through curl,
/// and `histogram_quantile` is only needed for percentiles. The endpoint is
/// scrapeable unchanged by a collector.
///
/// Served through the same bearer-token middleware as everything else: the
/// series names leak which models and tools are in use, and there is no
/// loopback exemption anywhere in this daemon.
async fn get_metrics(State(state): State<AppState>) -> impl IntoResponse {
    use prometheus::{Encoder, TextEncoder};

    // Uptime as a gauge so a scrape carries its own denominator. Counters are
    // monotonic since boot; over a window, rate() supplies it instead.
    //
    // Registered once, then set on every scrape: register_gauge! fails on the
    // second call because the name is taken, so registering inline would leave
    // the value frozen at whatever the first scrape saw.
    UPTIME_GAUGE.set(state.started_at.elapsed().as_secs_f64());

    let mut buf = Vec::new();
    let encoder = TextEncoder::new();
    if let Err(e) = encoder.encode(&prometheus::gather(), &mut buf) {
        warn!(error = %e, "failed to encode metrics");
        return (StatusCode::INTERNAL_SERVER_ERROR, "metric encoding failed").into_response();
    }
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        buf,
    )
        .into_response()
}

/// The runtime knobs, as both handlers report them.
fn config_json() -> serde_json::Value {
    serde_json::json!({
        "max_llm_steps": max_llm_steps(),
        "coding_agent_max_ctx": llm::coding_agent_max_ctx(),
        "max_agent_rounds": max_agent_rounds(),
        // The ratio *at the cap*. Placement uses the window each call asks
        // for, so a call at 8192 is charged far less than this; the figure is
        // the worst case, which is what sizing a worker needs. A fraction of a
        // model's weights rather than an absolute figure, because the KV cache
        // scales with the model.
        "inference_headroom_ratio": llm::FIXED_OVERHEAD_RATIO
            + llm::coding_agent_max_ctx() as f64 * llm::KV_RATIO_PER_TOKEN,
        // The ladder actually in use. Narrowed at startup to what the fleet can
        // keep resident, so it is not always the compiled-in four — and a
        // compaction target that came from somewhere has to be readable.
        "context_tiers": llm::context_tiers(),
    })
}

async fn get_config() -> impl IntoResponse {
    Json(config_json())
}

/// Retune runtime knobs without a restart, persisting them so the value
/// survives one. Takes effect on the next agent attempt — a turn already in
/// flight keeps the budget it started with.
///
/// Every field is validated before any of them is applied, so a request
/// carrying one good value and one bad one changes nothing. A partial apply
/// would leave the daemon in a state no caller asked for, and the caller would
/// read the 400 as "nothing happened".
async fn update_config(
    State(state): State<AppState>,
    Json(payload): Json<UpdateConfigRequest>,
) -> impl IntoResponse {
    if payload.max_llm_steps == Some(0) {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "max_llm_steps must be > 0"})),
        )
            .into_response();
    }
    if payload.max_agent_rounds == Some(0) {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "max_agent_rounds must be > 0"})),
        )
            .into_response();
    }
    if let Some(v) = payload.coding_agent_max_ctx
        && v < llm::MIN_CODING_AGENT_MAX_CTX
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": format!(
                    "coding_agent_max_ctx must be >= {}",
                    llm::MIN_CODING_AGENT_MAX_CTX
                ),
            })),
        )
            .into_response();
    }

    let mut unpersisted: Vec<&str> = Vec::new();

    if let Some(v) = payload.max_llm_steps {
        let applied = set_max_llm_steps(v);
        if let Err(e) = state
            .engine
            .db
            .set_preference(PREF_MAX_LLM_STEPS, &applied.to_string())
            .await
        {
            // The live value is already set; report that the persistence
            // failed rather than pretending the whole call did.
            warn!(error = %e, "failed to persist max_llm_steps");
            unpersisted.push(PREF_MAX_LLM_STEPS);
        }
        info!(max_llm_steps = applied, "config updated");
    }

    if let Some(v) = payload.coding_agent_max_ctx {
        let applied = llm::set_coding_agent_max_ctx(v);
        if let Err(e) = state
            .engine
            .db
            .set_preference(PREF_CODING_AGENT_MAX_CTX, &applied.to_string())
            .await
        {
            warn!(error = %e, "failed to persist coding_agent_max_ctx");
            unpersisted.push(PREF_CODING_AGENT_MAX_CTX);
        }
        info!(coding_agent_max_ctx = applied, "config updated");
    }

    if let Some(v) = payload.max_agent_rounds {
        let applied = set_max_agent_rounds(v);
        if let Err(e) = state
            .engine
            .db
            .set_preference(PREF_MAX_AGENT_ROUNDS, &applied.to_string())
            .await
        {
            warn!(error = %e, "failed to persist max_agent_rounds");
            unpersisted.push(PREF_MAX_AGENT_ROUNDS);
        }
        info!(max_agent_rounds = applied, "config updated");
    }

    if !unpersisted.is_empty() {
        let mut body = config_json();
        body["warning"] = serde_json::json!(format!(
            "applied for this process but not persisted: {}",
            unpersisted.join(", ")
        ));
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(body)).into_response();
    }

    Json(config_json()).into_response()
}

async fn update_agent(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Json(payload): Json<UpdateAgentRequest>,
) -> impl IntoResponse {
    info!(id, model = ?payload.model, tools = ?payload.tools, "PATCH /agents/:id");

    if let Some(mode) = payload.power_mode.as_deref()
        && !llm::PowerMode::ALL.contains(&mode)
    {
        return (
            StatusCode::BAD_REQUEST,
            format!(
                "invalid power_mode '{mode}'. Known: {}",
                llm::PowerMode::ALL.join(", ")
            ),
        )
            .into_response();
    }

    if let Some(summary) = payload.summary.as_deref()
        && let Some(why) = reject_persona_summary(summary)
    {
        return (StatusCode::BAD_REQUEST, why).into_response();
    }

    // Reject an unknown tool name here rather than skipping it at run time. The
    // agent loop warns and carries on, which is right for a row edited straight
    // in SQLite, but a typo arriving through the API should fail the request
    // that made it instead of quietly costing the agent a capability.
    if let Some(prompt) = payload.prompt.as_deref()
        && let Some(why) = reject_summary_as_prompt(prompt)
    {
        return (StatusCode::BAD_REQUEST, why).into_response();
    }

    let tools = match payload.tools.clone().map(ListOrCsv::into_vec) {
        Some(names) => {
            let mut parsed = Vec::with_capacity(names.len());
            let mut unknown = Vec::new();
            for name in &names {
                match store::AgentTool::parse(name) {
                    Some(t) => parsed.push(t),
                    None => unknown.push(name.clone()),
                }
            }
            if !unknown.is_empty() {
                return (
                    StatusCode::BAD_REQUEST,
                    format!(
                        "unknown tool(s): {}. Known: {}. Send [] for no tools.",
                        unknown.join(", "),
                        store::AgentTool::ALL
                            .iter()
                            .map(|t| t.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                )
                    .into_response();
            }
            Some(parsed)
        }
        None => None,
    };

    match state
        .engine
        .db
        .update_agent(
            id,
            store::AgentUpdate {
                enabled: payload.enabled,
                model: payload.model.clone().map(ListOrCsv::into_vec),
                power_mode: payload.power_mode.as_deref(),
                prompt: payload.prompt.as_deref(),
                tools,
                summary: payload.summary.as_deref(),
            },
        )
        .await
    {
        Ok(agent) => Json(wire::agent(agent)).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, format!("Agent not found: {e}")).into_response(),
    }
}

async fn agent_exec(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Json(payload): Json<AgentExecRequest>,
) -> impl IntoResponse {
    info!(id, command = %payload.command, "POST /conversations/:id/agent/exec");
    // Verify conversation exists and has an agent
    let conversation = match state.engine.db.get_conversation(id).await {
        Ok(Some(c)) => c,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({"error": "Conversation not found"})),
            )
                .into_response();
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": format!("{e}")})),
            )
                .into_response();
        }
    };

    // The container is the conversation's, so no agent is consulted: exec used
    // to refuse when the conversation named no agent, which with a participant
    // list means nothing at all.
    let image = conversation
        .image
        .as_deref()
        .map(str::trim)
        .filter(|i| !i.is_empty())
        .unwrap_or(DEFAULT_CONTAINER_IMAGE)
        .to_string();

    // Ensure container is running
    if let Err(e) = state.engine.agent.ensure_running(id, &image).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("Failed to start agent: {e}")})),
        )
            .into_response();
    }

    let working_dir = payload
        .working_dir
        .as_deref()
        .or(conversation.working_dir.as_deref())
        .unwrap_or("/workspace");

    // Execute command
    match state
        .engine
        .agent
        .exec(
            id,
            &payload.command,
            Some(working_dir),
            payload.timeout_secs,
        )
        .await
    {
        Ok(result) => Json(wire::exec_result(result)).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("Exec failed: {e}")})),
        )
            .into_response(),
    }
}

async fn agent_status(State(state): State<AppState>, Path(id): Path<i64>) -> impl IntoResponse {
    info!(id, "GET /conversations/:id/agent/status");
    let running = state.engine.agent.is_running(id).await;
    Json(serde_json::json!({"running": running}))
}

async fn agent_stop(State(state): State<AppState>, Path(id): Path<i64>) -> impl IntoResponse {
    info!(id, "POST /conversations/:id/agent/stop");
    if signal_turn_cancellation(id) {
        info!(id, "cancelled in-flight conversation turn");
    }
    match state.engine.agent.stop(id).await {
        Ok(()) => Json(serde_json::json!({"stopped": true})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("{e}")})),
        )
            .into_response(),
    }
}

/// A benchmark supplies its own environment; Alex retains its normal tool loop.
async fn agent_attach(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Json(payload): Json<AttachAgentRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let conversation = state
        .engine
        .db
        .get_conversation(id)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or((StatusCode::NOT_FOUND, "Conversation not found".to_string()))?;

    // No agent is consulted: the container belongs to the conversation.
    let _ = &conversation;
    let history = state
        .engine
        .db
        .load_history(id, 1)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    if !history.is_empty() {
        return Err((
            StatusCode::CONFLICT,
            "Attach before the first chat turn".to_string(),
        ));
    }
    state
        .engine
        .agent
        .attach(id, &payload.container, payload.port)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(serde_json::json!({"attached": true})))
}

async fn agent_start(State(state): State<AppState>, Path(id): Path<i64>) -> impl IntoResponse {
    info!(id, "POST /conversations/:id/agent/start");

    let conversation = match state.engine.db.get_conversation(id).await {
        Ok(Some(c)) => c,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({"error": "Conversation not found"})),
            )
                .into_response();
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": format!("{e}")})),
            )
                .into_response();
        }
    };

    // The conversation's container, not an agent's.
    let image = conversation
        .image
        .as_deref()
        .map(str::trim)
        .filter(|i| !i.is_empty())
        .unwrap_or(DEFAULT_CONTAINER_IMAGE)
        .to_string();

    if let Err(e) = state.engine.agent.ensure_running(id, &image).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("Failed to start agent: {e}")})),
        )
            .into_response();
    }

    Json(serde_json::json!({"status": "running"})).into_response()
}

/// Compare without an early return on the first differing byte, so response
/// time does not reveal how much of the token was guessed. Length is not
/// hidden, which is fine for a random token of fixed length.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(test)]
mod auth_tests {
    use super::*;

    #[test]
    fn test_auth_load_missing_file_is_unauthenticated() {
        // The staged-rollout path: no token configured means no auth, and that
        // must not be an error.
        let auth = Auth::load("/nonexistent/definitely/not/here/token")
            .expect("a missing file is not an error");
        assert!(!auth.is_enabled());
    }

    #[test]
    fn test_auth_load_reads_a_token_file() {
        let dir = std::env::temp_dir().join(format!("alexd-auth-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("token-ok");
        // Trailing newline is what `openssl rand -hex 32 > file` produces.
        std::fs::write(&path, "abc123\n").unwrap();
        let auth = Auth::load(path.to_str().unwrap()).expect("readable token");
        assert!(auth.is_enabled());
        assert!(auth.accepts(Some("Bearer abc123")));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_auth_load_rejects_an_empty_token_file() {
        // An empty file means someone tried to configure auth and got it wrong.
        // Treating it as "no auth" would fail open.
        let dir = std::env::temp_dir().join(format!("alexd-auth-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("token-empty");
        std::fs::write(&path, "   \n").unwrap();
        let err = Auth::load(path.to_str().unwrap()).expect_err("empty must be an error");
        assert!(err.contains("empty"), "unhelpful message: {err}");
        std::fs::remove_file(&path).ok();
    }

    #[cfg(unix)]
    #[test]
    fn test_auth_load_rejects_an_unreadable_token_file() {
        // The 2026-08-26 incident: `sudo tee` + `chmod 600` left the file owned
        // by root while alexd runs as the 'alex' user. Read failed, the error
        // was swallowed, and the daemon served everything unauthenticated.
        use std::os::unix::fs::PermissionsExt;
        if nix_running_as_root() {
            return; // root can read anything; the check is meaningless
        }
        let dir = std::env::temp_dir().join(format!("alexd-auth-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("token-unreadable");
        std::fs::write(&path, "secret").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();

        let err = Auth::load(path.to_str().unwrap())
            .expect_err("an unreadable token file must fail closed");
        assert!(err.contains("cannot be read"), "unhelpful message: {err}");

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).ok();
        std::fs::remove_file(&path).ok();
    }

    /// Root can read a 0o000 file, which would make the unreadable-file test
    /// vacuous. Read the effective uid from /proc rather than pulling in libc.
    #[cfg(unix)]
    fn nix_running_as_root() -> bool {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("Uid:"))
                    .and_then(|l| l.split_whitespace().nth(2))
                    .and_then(|v| v.parse::<u32>().ok())
            })
            .is_some_and(|euid| euid == 0)
    }

    #[test]
    fn test_auth_disabled_accepts_anything() {
        let auth = Auth::default();
        assert!(!auth.is_enabled());
        assert!(auth.accepts(None));
        assert!(auth.accepts(Some("Bearer whatever")));
    }

    fn auth_with(token: &str) -> Auth {
        Auth {
            token: Some(Arc::new(token.to_string())),
        }
    }

    #[test]
    fn test_auth_accepts_the_configured_token() {
        let auth = auth_with("s3cr3t");
        assert!(auth.accepts(Some("Bearer s3cr3t")));
        // Some clients lowercase the scheme.
        assert!(auth.accepts(Some("bearer s3cr3t")));
        // Trailing whitespace from a file-read token must not matter.
        assert!(auth.accepts(Some("Bearer s3cr3t  ")));
    }

    #[test]
    fn test_auth_rejects_everything_else() {
        let auth = auth_with("s3cr3t");
        assert!(!auth.accepts(None), "no header");
        assert!(!auth.accepts(Some("")), "empty header");
        assert!(!auth.accepts(Some("s3cr3t")), "scheme required");
        assert!(!auth.accepts(Some("Bearer wrong")));
        assert!(!auth.accepts(Some("Bearer ")), "empty token");
        assert!(!auth.accepts(Some("Basic s3cr3t")), "wrong scheme");
        // A prefix of the real token must not pass.
        assert!(!auth.accepts(Some("Bearer s3cr3")));
        // Nor a superstring of it.
        assert!(!auth.accepts(Some("Bearer s3cr3tt")));
        // "Bearer" is case-sensitive beyond the two spellings we accept.
        assert!(!auth.accepts(Some("BEARER s3cr3t")));
    }

    #[test]
    fn test_constant_time_eq() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(constant_time_eq(b"", b""));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"ab"));
        assert!(!constant_time_eq(b"ab", b"abc"));
    }
}
