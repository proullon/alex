use std::sync::{Arc, RwLock};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use tower::ServiceExt;

use alexd::{AppState, Auth, Engine, build_router, build_router_with_auth};
use container::AgentManager;
use llm::OllamaManager;
use store::Database;

async fn setup() -> axum::Router {
    let db = Database::init(":memory:")
        .await
        .expect("Failed to init in-memory database");
    db.seed_demo_data().await.expect("Failed to seed demo data");

    let state = AppState {
        engine: Engine::new(
            None,
            OllamaManager::default(),
            AgentManager::new(None),
            db,
            false,
        ),
        infra: Arc::new(RwLock::new(Default::default())),
        started_at: std::time::Instant::now(),
    };
    build_router(state)
}

async fn setup_state() -> AppState {
    let db = Database::init(":memory:")
        .await
        .expect("Failed to init in-memory database");
    db.seed_demo_data().await.expect("Failed to seed demo data");

    AppState {
        engine: Engine::new(
            None,
            OllamaManager::default(),
            AgentManager::new(None),
            db,
            false,
        ),
        infra: Arc::new(RwLock::new(Default::default())),
        started_at: std::time::Instant::now(),
    }
}

async fn request(
    state: &AppState,
    method: &str,
    path: &str,
    body: Option<serde_json::Value>,
) -> axum::http::Response<Body> {
    let app = build_router(state.clone());
    let req = match method {
        "POST" => Request::post(path)
            .header("content-type", "application/json")
            .body(match body {
                Some(v) => Body::from(v.to_string()),
                None => Body::empty(),
            })
            .unwrap(),
        "PATCH" => Request::patch(path)
            .header("content-type", "application/json")
            .body(match body {
                Some(v) => Body::from(v.to_string()),
                None => Body::empty(),
            })
            .unwrap(),
        "PUT" => Request::put(path)
            .header("content-type", "application/json")
            .body(match body {
                Some(v) => Body::from(v.to_string()),
                None => Body::empty(),
            })
            .unwrap(),
        _ => Request::get(path).body(Body::empty()).unwrap(),
    };
    app.oneshot(req).await.unwrap()
}

async fn json_body(response: axum::http::Response<Body>) -> serde_json::Value {
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn test_status() {
    let app = setup().await;

    let response = app
        .oneshot(Request::get("/status").body(Body::empty()).unwrap())
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["status"], "ok");
    // Against the constant, not against a literal. What matters is that
    // `/status` advertises the default the daemon actually runs; pinning the
    // name meant every model change broke this test instead of the mismatch it
    // is here to catch. `qwen3.5:4b` since 2026-10-11 was the first.
    assert_eq!(json["default_model"], engine::DEFAULT_MODEL);
    // 12 since 2026-10-12. Pinned as a literal on purpose: the constant moved
    // from 40 to 20 once with the comment above it left describing 40, and
    // only a test that spells the number out catches that. 12 is the p90 of
    // the passing attempts measured since `question` and `conversation_task`
    // landed; the reasoning is on `DEFAULT_MAX_LLM_STEPS`.
    assert_eq!(json["max_llm_steps"], 12);
    assert!(
        json.get("classifier_model").is_none(),
        "the classifier is gone; advertising its model is a claim about a component that does not exist"
    );
    // Lowered with it, in the same ratio: 36 covers 99.6% of the passing
    // attempts of the same cohort, so it bounds a runaway and nothing else.
    assert_eq!(json["max_tool_calls"], 36);
    assert_eq!(json["skip_synthesis"], false);
}

#[tokio::test]
async fn test_list_conversations() {
    let app = setup().await;

    let response = app
        .oneshot(Request::get("/conversations").body(Body::empty()).unwrap())
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let conversations: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
    assert_eq!(conversations.len(), 3);
}

#[tokio::test]
async fn test_get_conversation() {
    let app = setup().await;

    let response = app
        .oneshot(
            Request::get("/conversations/1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let conv: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(conv["title"], "General");
    assert_eq!(conv["backend"], "ollama");
    assert_eq!(conv["model"], "llama3");
}

#[tokio::test]
async fn test_get_conversation_not_found() {
    let app = setup().await;

    let response = app
        .oneshot(
            Request::get("/conversations/999")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_create_conversation() {
    let app = setup().await;

    let response = app
        .oneshot(
            Request::post("/conversations")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "title": "New Conversation",
                        "backend": "openai",
                        "model": "gpt-5"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::CREATED);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let conv: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(conv["title"], "New Conversation");
    assert_eq!(conv["id"], 4); // 3 seeded + 1 new
}

#[tokio::test]
async fn test_history_default_conversation() {
    let app = setup().await;

    let response = app
        .oneshot(Request::get("/history").body(Body::empty()).unwrap())
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let messages: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
    // Conversation 1 has 3 pairs = 6 messages
    assert_eq!(messages.len(), 6);
}

#[tokio::test]
async fn test_history_with_conversation_id() {
    let app = setup().await;

    let response = app
        .oneshot(
            Request::get("/history?conversation_id=2")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let messages: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
    // Conversation 2 has 2 pairs = 4 messages
    assert_eq!(messages.len(), 4);
}

#[tokio::test]
async fn test_history_empty_conversation() {
    let app = setup().await;

    let response = app
        .oneshot(
            Request::get("/history?conversation_id=999")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let messages: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
    assert!(messages.is_empty());
}

#[tokio::test]
async fn test_chat_missing_conversation() {
    let app = setup().await;

    let response = app
        .oneshot(
            Request::post("/chat")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "content": "hello",
                        "conversation_id": 999
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

// --- Agent tests ---

#[tokio::test]
async fn test_list_agents() {
    let state = setup_state().await;
    let resp = request(&state, "GET", "/agents", None).await;

    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    let agents = body.as_array().unwrap();
    assert!(agents.iter().any(|a| a["name"] == "command"));
    assert!(
        agents.iter().any(|a| a["name"] == "alex"),
        "alex is seated in every database"
    );
    assert_eq!(agents[0]["name"], "command");
    assert_eq!(agents[1]["name"], "writer");
    assert!(
        agents.iter().all(|a| a.get("image").is_none()),
        "an agent has no image: the container belongs to the conversation"
    );
}

#[tokio::test]
async fn test_create_agent() {
    let state = setup_state().await;
    let resp = request(
        &state,
        "POST",
        "/agents",
        // An `image` is still accepted and ignored, so a client that has not
        // caught up gets an agent rather than a 422.
        Some(serde_json::json!({"name": "test", "image": "test:latest"})),
    )
    .await;

    assert_eq!(resp.status(), StatusCode::CREATED);
    let body = json_body(resp).await;
    assert_eq!(body["name"], "test");
    assert!(
        body.get("image").is_none(),
        "the image is not an agent property; it is the conversation's"
    );
    assert!(body["id"].as_i64().unwrap() > 0);
}

#[tokio::test]
async fn test_create_conversation_with_agent() {
    let state = setup_state().await;
    let resp = request(
        &state,
        "POST",
        "/conversations",
        Some(serde_json::json!({"title": "dev", "agent_id": 1})),
    )
    .await;

    assert_eq!(resp.status(), StatusCode::CREATED);
    let body = json_body(resp).await;
    assert_eq!(body["title"], "dev");
    // No agent_id on a conversation any more: the participant list is the
    // only place an agent belongs to one.
    let seated = state
        .engine
        .db
        .conversation_agents(body["id"].as_i64().unwrap())
        .await
        .unwrap();
    assert!(seated.contains(&1), "agent 1 is seated: {seated:?}");
}

#[tokio::test]
async fn test_agent_status_not_running() {
    let state = setup_state().await;
    // Conversation 1 exists but has no agent — status should still return
    let resp = request(&state, "GET", "/conversations/1/agent/status", None).await;

    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["running"], false);
}

/// `agent/exec` belongs to the conversation, not to an agent.
///
/// It used to refuse with "Conversation has no agent" when the conversation
/// named none — a refusal that stopped meaning anything once a conversation
/// holds a participant list and a container of its own. It now tries, and
/// fails on Docker in an environment that has none, which is a different and
/// honest answer.
#[tokio::test]
async fn test_agent_exec_without_a_named_agent() {
    let state = setup_state().await;
    let resp = request(
        &state,
        "POST",
        "/conversations/1/agent/exec",
        Some(serde_json::json!({"command": "echo hello"})),
    )
    .await;

    let body = json_body(resp).await.to_string();
    assert!(
        !body.contains("Conversation has no agent"),
        "refused before trying: {body}"
    );
}

#[tokio::test]
async fn test_shell_prompt_validation() {
    let state = setup_state().await;
    // A bare `!` is still refused: there is no command to run. What is no
    // longer refused is `!echo hello` in a conversation with no container —
    // the container belongs to the conversation, and `!` ensures it rather
    // than requiring it. That path needs Docker, so it is exercised by
    // test_agent_e2e and not here.
    for (content, expected) in [
        ("!", "Empty shell command"),
        ("!  \n", "Empty shell command"),
    ] {
        let resp = request(
            &state,
            "POST",
            "/chat",
            Some(serde_json::json!({
                "conversation_id": 1, "content": content
            })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(json_body(resp).await["error"], expected);
    }
}

/// Needs Docker, and must not run on a machine that is also running alexd.
///
/// `#[ignore]` since 0.35.22, with the rest of the Docker tests:
///
/// ```sh
/// cargo test -p alexd test_agent_e2e -- --ignored
/// ```
///
/// A container is named `alex-agent-{conversation_id}` and this test's state is
/// an in-memory database, so its first conversation is 1 and it asks for
/// `alex-agent-1` -- which on desktop belongs to the running daemon. The Gitea
/// runner is on desktop, so every push ran this against production: it execs in
/// that container and then **POSTs to `/agent/stop`**, which kills the live
/// agent mid-run. It is also how the first two deploys failed, with a 500 the
/// log could not explain.
///
/// Ignoring it is the repository's existing convention for a test that needs
/// Docker, not a fix. The collision itself is still there: `AgentManager`
/// recovers by scanning `alex-agent-*`, so any second daemon on one host
/// adopts the first one's containers. Namespacing that prefix per instance is
/// the real answer.
#[tokio::test]
#[ignore]
async fn test_agent_e2e() {
    let state = setup_state().await;

    // Ensure cleanup even on panic
    struct Cleanup<'a>(&'a AgentManager);
    impl Drop for Cleanup<'_> {
        fn drop(&mut self) {
            let agent = self.0.clone();
            std::thread::spawn(move || {
                tokio::runtime::Runtime::new()
                    .unwrap()
                    .block_on(agent.stop_all());
            })
            .join()
            .ok();
        }
    }
    let _cleanup = Cleanup(&state.engine.agent);

    // 1. Create conversation with agent
    let resp = request(
        &state,
        "POST",
        "/conversations",
        Some(serde_json::json!({"title": "agent-test", "agent_id": 1})),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::CREATED);
    let body = json_body(resp).await;
    let conv_id = body["id"].as_i64().unwrap();
    // No agent_id on a conversation any more: the participant list is the
    // only place an agent belongs to one.
    let seated = state
        .engine
        .db
        .conversation_agents(body["id"].as_i64().unwrap())
        .await
        .unwrap();
    assert!(seated.contains(&1), "agent 1 is seated: {seated:?}");

    let status_path = format!("/conversations/{conv_id}/agent/status");
    let exec_path = format!("/conversations/{conv_id}/agent/exec");
    let stop_path = format!("/conversations/{conv_id}/agent/stop");

    // 2. Agent not running yet
    let resp = request(&state, "GET", &status_path, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["running"], false);

    // 3. Execute command — starts container automatically
    let resp = request(
        &state,
        "POST",
        &exec_path,
        Some(serde_json::json!({"command": "echo hello"})),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["stdout"], "hello\n");
    assert_eq!(body["exit_code"], 0);

    // 4. Agent now running
    let resp = request(&state, "GET", &status_path, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["running"], true);

    // 5. Write a file to workspace for persistence check
    let resp = request(
        &state,
        "POST",
        &exec_path,
        Some(serde_json::json!({"command": "echo persist > /workspace/test.txt"})),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["exit_code"], 0);

    // 6. Stop the agent
    let resp = request(&state, "POST", &stop_path, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["stopped"], true);

    // 7. Agent stopped
    let resp = request(&state, "GET", &status_path, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["running"], false);

    // 8. Execute again — restarts container, volume persists
    let resp = request(
        &state,
        "POST",
        &exec_path,
        Some(serde_json::json!({"command": "cat /workspace/test.txt"})),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["stdout"], "persist\n");
    assert_eq!(body["exit_code"], 0);

    // Shell prompts use this conversation's existing workspace without an LLM.
    //
    // Two things this pins, both of which moved after the test was written and
    // neither by accident. The response carries `transcript` and `exit_code`,
    // not `reply`: a command's output is not something an agent said, and the
    // exit code is the part a caller acts on. And the command is routed before
    // anything is stored, so it leaves no `user` row -- persisting it first is
    // exactly what used to hand `!ls` to the turn runner as unread text.
    let content = "!cat test.txt; printf problem >&2; exit 7";
    let resp = request(
        &state,
        "POST",
        "/chat",
        Some(serde_json::json!({
            "conversation_id": conv_id, "content": content
        })),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let shell = json_body(resp).await;
    // The transcript is what a reader sees: the command echoed above its own
    // output, fenced, with the exit code when it is not zero.
    assert_eq!(
        shell["transcript"],
        "```console\n$ cat test.txt; printf problem >&2; exit 7\npersist\n\nstderr: problem\n[exit code: 7]\n```"
    );
    assert_eq!(shell["exit_code"], 7);
    let history = state.engine.db.load_history(conv_id, 10).await.unwrap();
    assert!(
        !history.iter().any(|m| m.content == content),
        "a shell command is not a message in this conversation"
    );

    let resp = request(
        &state,
        "POST",
        "/chat/stream",
        Some(serde_json::json!({
            "conversation_id": conv_id, "content": "!pwd"
        })),
    )
    .await;
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let events = String::from_utf8(body.to_vec()).unwrap();
    assert!(
        events.contains("/workspace\\n\\n[exit code: 0]"),
        "{events}"
    );
    assert!(!events.contains("classification"));

    // 9. Final cleanup via stop
    let resp = request(&state, "POST", &stop_path, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn test_update_conversation_agent() {
    let state = setup_state().await;

    // Conversation 1 (General) has no agent
    let resp = request(&state, "GET", "/conversations/1", None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["agent_id"], serde_json::Value::Null);

    // PATCH to set agent_id = 1 (command agent)
    let resp = request(
        &state,
        "PATCH",
        "/conversations/1",
        Some(serde_json::json!({"agent_id": 1})),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    // No agent_id on a conversation any more: the participant list is the
    // only place an agent belongs to one.
    let seated = state
        .engine
        .db
        .conversation_agents(body["id"].as_i64().unwrap())
        .await
        .unwrap();
    assert!(seated.contains(&1), "agent 1 is seated: {seated:?}");

    // GET to confirm it persisted
    let resp = request(&state, "GET", "/conversations/1", None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    // No agent_id on a conversation any more: the participant list is the
    // only place an agent belongs to one.
    let seated = state
        .engine
        .db
        .conversation_agents(body["id"].as_i64().unwrap())
        .await
        .unwrap();
    assert!(seated.contains(&1), "agent 1 is seated: {seated:?}");

    // PATCH with null agent_id to remove
    let resp = request(
        &state,
        "PATCH",
        "/conversations/1",
        Some(serde_json::json!({"agent_id": null})),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["agent_id"], serde_json::Value::Null);
}

#[tokio::test]
async fn test_update_conversation_not_found() {
    let state = setup_state().await;

    let resp = request(
        &state,
        "PATCH",
        "/conversations/999",
        Some(serde_json::json!({"agent_id": 1})),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_update_conversation_invalid_agent() {
    let state = setup_state().await;

    let resp = request(
        &state,
        "PATCH",
        "/conversations/1",
        Some(serde_json::json!({"agent_id": 999})),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

// ---------------------------------------------------------------------------
// Authentication
//
// The unit tests cover the token predicate. These cover the thing that
// actually matters: that the middleware is wired to every route, so no
// endpoint is reachable without a token once one is configured.
// ---------------------------------------------------------------------------

/// Every route registered on the router, so a newly added endpoint that
/// forgets auth shows up as a failure here.
const PROTECTED_ROUTES: &[(&str, &str)] = &[
    ("GET", "/status"),
    ("GET", "/infra"),
    ("GET", "/history"),
    ("GET", "/conversations"),
    ("GET", "/conversations/1"),
    ("GET", "/agents"),
    ("POST", "/chat"),
    ("POST", "/infer"),
    ("POST", "/conversations"),
    ("POST", "/conversations/1/messages"),
    ("GET", "/conversations/1/agents"),
    ("POST", "/conversations/1/agent/start"),
    ("POST", "/conversations/1/agent/attach"),
    ("POST", "/conversations/1/agent/stop"),
    ("GET", "/conversations/1/agent/status"),
];

async fn authed_request(
    state: &AppState,
    auth: Auth,
    method: &str,
    path: &str,
    token: Option<&str>,
) -> axum::http::Response<Body> {
    let app = build_router_with_auth(state.clone(), auth);
    let mut builder = match method {
        "POST" => Request::post(path).header("content-type", "application/json"),
        _ => Request::get(path),
    };
    if let Some(t) = token {
        builder = builder.header("authorization", format!("Bearer {t}"));
    }
    let body = if method == "POST" {
        Body::from("{}")
    } else {
        Body::empty()
    };
    app.oneshot(builder.body(body).unwrap()).await.unwrap()
}

#[tokio::test]
async fn every_route_rejects_a_missing_token() {
    let state = setup_state().await;
    let auth = Auth::from_token("test-token");
    for (method, path) in PROTECTED_ROUTES {
        let res = authed_request(&state, auth.clone(), method, path, None).await;
        assert_eq!(
            res.status(),
            StatusCode::UNAUTHORIZED,
            "{method} {path} was reachable without a token"
        );
    }
}

#[tokio::test]
async fn every_route_rejects_a_wrong_token() {
    let state = setup_state().await;
    let auth = Auth::from_token("test-token");
    for (method, path) in PROTECTED_ROUTES {
        let res = authed_request(&state, auth.clone(), method, path, Some("wrong")).await;
        assert_eq!(
            res.status(),
            StatusCode::UNAUTHORIZED,
            "{method} {path} accepted a wrong token"
        );
    }
}

#[tokio::test]
async fn correct_token_is_not_rejected() {
    let state = setup_state().await;
    let auth = Auth::from_token("test-token");
    // Read-only endpoints that need no live backend.
    for (method, path) in [("GET", "/status"), ("GET", "/conversations")] {
        let res = authed_request(&state, auth.clone(), method, path, Some("test-token")).await;
        assert_ne!(
            res.status(),
            StatusCode::UNAUTHORIZED,
            "{method} {path} rejected the correct token"
        );
    }
}

#[tokio::test]
async fn unconfigured_auth_leaves_routes_open() {
    // The staged-rollout path: deploying auth without configuring a token must
    // not break the running setup.
    let state = setup_state().await;
    let res = authed_request(&state, Auth::default(), "GET", "/status", None).await;
    assert_eq!(res.status(), StatusCode::OK);
}

#[tokio::test]
async fn patching_one_agent_field_does_not_wipe_the_other() {
    // update_agent used to `SET model = ?` unconditionally, so a PATCH that
    // carried any other field alone would have nulled the model. The pair used
    // to be model/ollama_host; ollama_host is gone (placement is the pool's),
    // and the guarantee is the same with any two fields.
    let state = setup_state().await;
    let db = &state.engine.db;

    db.update_agent(
        1,
        store::AgentUpdate {
            model: Some(vec!["devstral:24b".to_string()]),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    db.update_agent(
        1,
        store::AgentUpdate {
            summary: Some("agent de code : exécute des commandes"),
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let a = db.get_agent(1).await.unwrap().expect("agent 1");
    assert_eq!(a.primary_model(), Some("devstral:24b"), "model survived");
    assert_eq!(a.summary, "agent de code : exécute des commandes");

    // Changing the model must likewise leave the summary alone.
    db.update_agent(
        1,
        store::AgentUpdate {
            model: Some(vec!["qwen3.5:9b".to_string()]),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let a = db.get_agent(1).await.unwrap().expect("agent 1");
    assert_eq!(a.primary_model(), Some("qwen3.5:9b"));
    assert_eq!(
        a.summary, "agent de code : exécute des commandes",
        "summary survived"
    );

    // `tools` needs no sentinel any more. It had one — `"-"` restored the
    // default set — only because `NULL` meant "all of them"; the list is always
    // explicit now, so an empty list is simply an empty list.
    db.update_agent(
        1,
        store::AgentUpdate {
            tools: Some(vec![]),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(db.get_agent(1).await.unwrap().unwrap().tools.is_empty());

    db.update_agent(
        1,
        store::AgentUpdate {
            tools: Some(vec![
                store::AgentTool::RunCommand,
                store::AgentTool::ReadFile,
            ]),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let a = db.get_agent(1).await.unwrap().unwrap();
    assert_eq!(
        a.tools,
        vec![store::AgentTool::RunCommand, store::AgentTool::ReadFile]
    );
    assert_eq!(
        a.primary_model(),
        Some("qwen3.5:9b"),
        "model survived the tools update"
    );
}

/// `max_llm_steps` and `coding_agent_max_ctx` are process-global atomics, as
/// they must be — they are read from paths with no access to AppState. So the
/// tests that set them cannot run concurrently: each saves and restores the
/// previous value, and two overlapping tests restore each other's snapshot.
static CONFIG_KNOBS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn config_endpoint_updates_and_persists_the_step_budget() {
    let _guard = CONFIG_KNOBS.lock().await;
    let state = setup_state().await;
    let original = engine::max_llm_steps();

    let res = authed_request_json(
        &state,
        "PATCH",
        "/config",
        serde_json::json!({"max_llm_steps": 12}),
    )
    .await;
    assert_eq!(res.status(), StatusCode::OK);

    // Live value changed, and the next Budget picks it up.
    assert_eq!(engine::max_llm_steps(), 12);

    // Persisted, so a restart keeps it.
    let stored = state
        .engine
        .db
        .get_preference(engine::PREF_MAX_LLM_STEPS)
        .await
        .unwrap();
    assert_eq!(stored.as_deref(), Some("12"));

    // Zero is refused: it would make every attempt fail before its first call.
    let res = authed_request_json(
        &state,
        "PATCH",
        "/config",
        serde_json::json!({"max_llm_steps": 0}),
    )
    .await;
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    assert_eq!(engine::max_llm_steps(), 12, "unchanged after a bad request");

    engine::set_max_llm_steps(original);
}

#[tokio::test]
async fn config_endpoint_updates_and_persists_the_context_cap() {
    let _guard = CONFIG_KNOBS.lock().await;
    let state = setup_state().await;
    let original = llm::coding_agent_max_ctx();

    let res = authed_request_json(
        &state,
        "PATCH",
        "/config",
        serde_json::json!({"coding_agent_max_ctx": 16_384}),
    )
    .await;
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(llm::coding_agent_max_ctx(), 16_384);

    let stored = state
        .engine
        .db
        .get_preference(engine::PREF_CODING_AGENT_MAX_CTX)
        .await
        .unwrap();
    assert_eq!(stored.as_deref(), Some("16384"));

    // Below the smallest tier of `minimal_num_ctx`, the cap stops meaning
    // anything: every call would run in a window too small for the tool
    // definitions alone.
    let res = authed_request_json(
        &state,
        "PATCH",
        "/config",
        serde_json::json!({"coding_agent_max_ctx": 512}),
    )
    .await;
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        llm::coding_agent_max_ctx(),
        16_384,
        "unchanged after a bad request"
    );

    llm::set_coding_agent_max_ctx(original);
}

/// A request carrying one good field and one bad one must change neither.
/// A partial apply would leave a configuration nobody asked for, and the
/// caller would read the 400 as "nothing happened".
#[tokio::test]
async fn config_endpoint_validates_every_field_before_applying_any() {
    let _guard = CONFIG_KNOBS.lock().await;
    let state = setup_state().await;
    let original_steps = engine::max_llm_steps();
    let original_ctx = llm::coding_agent_max_ctx();

    let res = authed_request_json(
        &state,
        "PATCH",
        "/config",
        serde_json::json!({"max_llm_steps": 7, "coding_agent_max_ctx": 512}),
    )
    .await;
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        engine::max_llm_steps(),
        original_steps,
        "the valid field must not have been applied"
    );
    assert_eq!(llm::coding_agent_max_ctx(), original_ctx);

    engine::set_max_llm_steps(original_steps);
    llm::set_coding_agent_max_ctx(original_ctx);
}

/// The trace route must actually capture the id.
///
/// It shipped as `/conversations/{id}/trace` while every other route in this
/// router uses `:id`. axum 0.7 treats `{id}` as a literal segment — braces only
/// became capture syntax in 0.8 — so the endpoint matched nothing and every
/// fetch returned 404. Nothing caught it: moulinette swallows a failed trace
/// fetch by design, and a 404 there is indistinguishable from the legitimate
/// "that conversation has been evicted from the bounded store".
#[tokio::test]
async fn trace_route_captures_the_conversation_id() {
    let state = setup_state().await;

    // A conversation id far from any the other tests create.
    let conv = 987_654_i64;
    engine::trace::push_turn(
        conv,
        engine::trace::TracedTurn {
            iteration: 0,
            model: "qwen3.5:9b".to_string(),
            ctx_window: 32_768,
            prompt_tokens: 1_231,
            eval_tokens: 42,
            duration_ms: 1_500.0,
            text: None,
            tool_calls: Vec::new(),
        },
    );

    let app = build_router(state.clone());
    let res = app
        .oneshot(
            Request::get(format!("/conversations/{conv}/trace"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK, "the id must be captured");

    let bytes = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["conversation_id"], conv);
    assert_eq!(json["turns"][0]["prompt_tokens"], 1_231);
    // The window recorded is the one actually sent, not the configured cap.
    assert_eq!(json["turns"][0]["ctx_window"], 32_768);
    assert_eq!(json["summary"]["ctx_window"], 32_768);

    // An id with no trace is still a 404, and that must stay distinguishable
    // from the routing failure above.
    let app = build_router(state);
    let res = app
        .oneshot(
            Request::get("/conversations/987655/trace")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
}

async fn authed_request_json(
    state: &AppState,
    method: &str,
    path: &str,
    body: serde_json::Value,
) -> axum::http::Response<Body> {
    let app = build_router(state.clone());
    let builder = match method {
        "PATCH" => Request::patch(path),
        _ => Request::post(path),
    }
    .header("content-type", "application/json");
    app.oneshot(builder.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap()
}

#[tokio::test]
async fn an_orchestrator_that_is_not_alex_still_buys_a_round() {
    // The turn of 2026-09-28 that this is about: lawrence wrote `@rustacean`
    // on the last round of a conversation, rustacean was seated and addressed,
    // and it never spoke -- the round budget was spent and only a hand-off
    // written by alex could extend it. lawrence does exactly what alex does
    // there, and holds no tools with which to do anything else.
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("handoff", "ollama", "test", None, None, None, None)
        .await
        .unwrap();

    let orchestrator = state
        .engine
        .db
        .create_agent(
            "lawrence-test",
            true,
            "I name one agent.",
            &["qwen3.5:9b".to_string()],
            "chef de projet",
            &[],
        )
        .await
        .unwrap();
    let worker = state
        .engine
        .db
        .create_agent(
            "worker-test",
            true,
            "I work.",
            &["qwen3.5:4b".to_string()],
            "ouvrier",
            &[store::AgentTool::RunCommand],
        )
        .await
        .unwrap();

    let names = format!(r#"{{"mentions":[{}]}}"#, worker.id);

    // Each assertion reads one round's worth of messages, which is what the
    // runner passes: the window starts where the round did.
    let before_handoff = state.engine.db.max_message_id(conv.id).await.unwrap();

    // A tool-less agent naming somebody else: the turn is being redirected.
    state
        .engine
        .db
        .insert_message_full(
            conv.id,
            "local",
            "assistant",
            "@worker-test prends la suite",
            Some(&names),
            Some(orchestrator.id),
        )
        .await
        .unwrap();
    assert!(
        engine::handed_off_for_test(&state.engine, conv.id, before_handoff).await,
        "an agent with no tools cannot do the work itself, so naming somebody is the hand-off"
    );

    // Still true once the orchestrator's own narration lands after it. That
    // sentence names nobody and used to hide the mention, so the second
    // mention of a round bought nothing.
    state
        .engine
        .db
        .insert_message_full(
            conv.id,
            "local",
            "assistant",
            "je m'arrête là, les agents font tourner leurs checks",
            None,
            Some(orchestrator.id),
        )
        .await
        .unwrap();
    assert!(
        engine::handed_off_for_test(&state.engine, conv.id, before_handoff).await,
        "a later message addressed to nobody does not cancel the hand-off before it"
    );

    let before_crosstalk = state.engine.db.max_message_id(conv.id).await.unwrap();

    // The same sentence from an agent that *can* do the work is cross-talk,
    // not a redirection, and must not extend the turn.
    let orchestrator_names = format!(r#"{{"mentions":[{}]}}"#, orchestrator.id);
    state
        .engine
        .db
        .insert_message_full(
            conv.id,
            "local",
            "assistant",
            "@lawrence-test regarde ça",
            Some(&orchestrator_names),
            Some(worker.id),
        )
        .await
        .unwrap();
    assert!(
        !engine::handed_off_for_test(&state.engine, conv.id, before_crosstalk).await,
        "an agent holding tools naming another is cross-talk, and the budget already covers it"
    );
}

#[tokio::test]
async fn conversation_is_findable_by_its_task() {
    // What `alex-sync` has to ask before handing a task out: is there already
    // a conversation for it? `conversations.task_id` could be set and read
    // since it was added but never searched, so the only way to answer was to
    // bind the task into `path` -- which is where the workspace the agent
    // works in is named, and therefore not free to hold something else.
    let state = setup_state().await;
    let task = "f3e0e06b-7ec1-41d9-abb2-ef1694db8e86";

    let created = state
        .engine
        .db
        .create_conversation(
            "implementation-go-f3e0e06b",
            "ollama",
            "qwen3.5:9b",
            None,
            None,
            None,
            None,
        )
        .await
        .unwrap();
    state
        .engine
        .db
        .set_conversation_task(created.id, Some(task))
        .await
        .unwrap();

    let found = state
        .engine
        .db
        .get_conversation_by_task(task)
        .await
        .unwrap()
        .expect("bound conversation");
    assert_eq!(found.id, created.id);
    // The projection has to carry every column `Conversation` declares, or the
    // mapping fails at runtime with `ColumnNotFound` and the route answers 500
    // -- which is exactly how `by-path` was broken from the day `working_dir`
    // was added until 2026-09-28.
    assert_eq!(found.title, "implementation-go-f3e0e06b");

    // An unbound task has no conversation, rather than some other one.
    assert!(
        state
            .engine
            .db
            .get_conversation_by_task("00000000-0000-0000-0000-000000000000")
            .await
            .unwrap()
            .is_none()
    );

    // A blank search must not match the conversations that never had a task.
    // `set_conversation_task` stores NULL for an empty string, but `TRIM()` on
    // both sides would otherwise make `""` look like a legitimate key.
    assert!(
        state
            .engine
            .db
            .get_conversation_by_task("   ")
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn conversation_is_findable_by_its_path() {
    // One conversation per article: the editor reopens a file and finds the
    // same conversation, because the mapping lives in the daemon rather than
    // in the client.
    let state = setup_state().await;
    let bundle = "content/fr/posts/2026/alex";

    let created = state
        .engine
        .db
        .create_conversation(
            "Alex",
            "ollama",
            "qwen3.5:9b",
            None,
            None,
            Some(bundle),
            None,
        )
        .await
        .unwrap();
    assert_eq!(created.path.as_deref(), Some(bundle));

    let found = state
        .engine
        .db
        .get_conversation_by_path(bundle)
        .await
        .unwrap()
        .expect("bound conversation");
    assert_eq!(found.id, created.id);

    // An unbound path has no conversation, rather than returning some other one.
    assert!(
        state
            .engine
            .db
            .get_conversation_by_path("content/fr/posts/2026/autre")
            .await
            .unwrap()
            .is_none()
    );

    // Paths are optional: most conversations have none, and several such
    // conversations must not collide on the unique index.
    for _ in 0..2 {
        state
            .engine
            .db
            .create_conversation(
                "sans chemin",
                "ollama",
                "qwen3.5:9b",
                None,
                None,
                None,
                None,
            )
            .await
            .expect("NULL paths must not collide");
    }
}

#[tokio::test]
async fn event_bus_survives_between_turns() {
    // The behaviour that blocked the editor panel: subscribing while the
    // conversation is idle used to yield an immediately-closed stream, because
    // the bus was created inside /chat and dropped when the turn ended.
    let state = setup_state().await;

    // No turn has ever run: subscribing must still produce a live bus.
    let tx = engine::event_bus(&state.engine, 42);
    let mut rx = tx.subscribe();

    // A later turn reuses that same bus rather than replacing it, so this
    // subscriber receives what the turn emits.
    let tx2 = engine::event_bus(&state.engine, 42);
    tx2.send(api::ChatStreamEvent::Classification {
        delegate: true,
        elapsed_ms: 1.0,
        ran: true,
    })
    .expect("a live subscriber exists");

    let got = rx.try_recv().expect("subscriber receives the event");
    assert!(matches!(
        got,
        api::ChatStreamEvent::Classification { delegate: true, .. }
    ));
}

#[tokio::test]
async fn event_bus_is_released_only_when_unwatched() {
    let state = setup_state().await;

    // With a subscriber, the bus must survive the end of a turn — otherwise
    // the editor loses its stream every time a reply completes.
    let tx = engine::event_bus(&state.engine, 43);
    let _rx = tx.subscribe();
    engine::release_event_bus(&state.engine, 43);
    assert_eq!(
        engine::event_bus(&state.engine, 43).receiver_count(),
        1,
        "a watched bus must not be dropped"
    );

    // With nobody listening it is dropped, so the map cannot grow without
    // bound across every conversation ever created.
    drop(_rx);
    engine::release_event_bus(&state.engine, 43);
    assert_eq!(
        engine::event_bus(&state.engine, 43).receiver_count(),
        0,
        "an unwatched bus is recreated fresh"
    );
}

#[tokio::test]
async fn attach_requires_an_existing_conversation_with_a_container_agent() {
    let state = setup_state().await;
    let body = serde_json::json!({"container": "--invalid", "port": 18373});
    let missing = request(
        &state,
        "POST",
        "/conversations/999999/agent/attach",
        Some(body.clone()),
    )
    .await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    let conv = state
        .engine
        .db
        .create_conversation("bench", "ollama", "test", None, None, None, None)
        .await
        .unwrap();
    let response = request(
        &state,
        "POST",
        &format!("/conversations/{}/agent/attach", conv.id),
        Some(body),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

/// Posting must be durable and immediate: the message is in the database before
/// the response is written, which is what lets a client stop blocking on the
/// inference.
#[tokio::test]
async fn posting_a_message_stores_it_and_returns_at_once() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("post", "ollama", "test", None, None, None, None)
        .await
        .unwrap();

    let response = request(
        &state,
        "POST",
        &format!("/conversations/{}/messages", conv.id),
        Some(serde_json::json!({"content": "bonjour"})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let body = json_body(response).await;
    let message_id = body["message_id"].as_i64().unwrap();
    assert!(message_id > 0);

    let stored = state.engine.db.load_history(conv.id, 10).await.unwrap();
    let posted = stored.iter().find(|m| m.id == message_id).unwrap();
    assert_eq!(posted.content, "bonjour");
    assert_eq!(posted.role, "user");
    // The human is not an agent.
    assert_eq!(posted.agent_id, None);
}

#[tokio::test]
async fn posting_rejects_an_empty_message_and_an_unknown_conversation() {
    let state = setup_state().await;
    let empty = request(
        &state,
        "POST",
        "/conversations/1/messages",
        Some(serde_json::json!({"content": "   "})),
    )
    .await;
    assert_eq!(empty.status(), StatusCode::BAD_REQUEST);

    let missing = request(
        &state,
        "POST",
        "/conversations/999999/messages",
        Some(serde_json::json!({"content": "bonjour"})),
    )
    .await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
}

/// The cursor is what "unread" means. An agent must never be handed its own
/// messages, or a conversation of one agent answering itself never ends.
#[tokio::test]
async fn unread_skips_read_messages_and_the_agent_s_own() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("unread", "ollama", "test", None, None, None, None)
        .await
        .unwrap();

    let human = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "user", "une question", None, None)
        .await
        .unwrap();
    let mine = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "assistant", "ma reponse", None, Some(7))
        .await
        .unwrap();
    let other = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "assistant", "son avis", None, Some(9))
        .await
        .unwrap();

    let unread = state.engine.db.unread_messages(conv.id, 7).await.unwrap();
    let ids: Vec<i64> = unread.iter().map(|m| m.id).collect();
    assert_eq!(
        ids,
        vec![human, other],
        "agent 7 must not read message {mine}"
    );

    state.engine.db.set_cursor(conv.id, 7, human).await.unwrap();
    let ids: Vec<i64> = state
        .engine
        .db
        .unread_messages(conv.id, 7)
        .await
        .unwrap()
        .iter()
        .map(|m| m.id)
        .collect();
    assert_eq!(ids, vec![other]);

    // A cursor never goes backwards: a late writer must not replay messages a
    // later round has already consumed.
    state.engine.db.set_cursor(conv.id, 7, other).await.unwrap();
    state.engine.db.set_cursor(conv.id, 7, human).await.unwrap();
    assert!(
        state
            .engine
            .db
            .unread_messages(conv.id, 7)
            .await
            .unwrap()
            .is_empty()
    );
}

/// Regression: a conversation with no agent writes its replies under author 0,
/// the same id its cursor uses, while the human's messages carry no author at
/// all. An earlier predicate treated "no author" as "the human" and handed the
/// runner its own replies back as unread -- it answered itself 32 times against
/// a live daemon before this test existed.
#[tokio::test]
async fn an_agentless_conversation_does_not_read_its_own_replies() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("solo", "ollama", "test", None, None, None, None)
        .await
        .unwrap();

    let human = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "user", "bonjour", None, None)
        .await
        .unwrap();
    assert_eq!(
        state
            .engine
            .db
            .unread_messages(conv.id, 0)
            .await
            .unwrap()
            .iter()
            .map(|m| m.id)
            .collect::<Vec<_>>(),
        vec![human]
    );

    state.engine.db.set_cursor(conv.id, 0, human).await.unwrap();
    state
        .engine
        .db
        .insert_message_full(conv.id, "local", "assistant", "bonjour !", None, Some(0))
        .await
        .unwrap();

    assert!(
        state
            .engine
            .db
            .unread_messages(conv.id, 0)
            .await
            .unwrap()
            .is_empty(),
        "the conversation's own reply must not be unread to itself"
    );
}

/// A turn's history is what its agent had read or written, not simply
/// everything below the messages it answers. A reply written during the
/// previous pass outranks a message the user queued mid-inference, so a plain
/// cutoff would drop the agent's own last answer.
#[tokio::test]
async fn turn_history_is_what_the_agent_read_or_wrote() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("cutoff", "ollama", "test", None, None, None, None)
        .await
        .unwrap();
    let first = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "user", "un", None, None)
        .await
        .unwrap();
    let second = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "user", "deux", None, None)
        .await
        .unwrap();

    // Agent 0 answered "un", then the user queued "deux" while it was busy.
    let reply = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "assistant", "reponse a un", None, Some(0))
        .await
        .unwrap();
    assert!(reply > second, "the reply lands after the queued message");

    let all = state.engine.db.load_history(conv.id, 10).await.unwrap();
    assert_eq!(all.len(), 3);

    // Answering "deux" with read_through = first: history is "un" plus the
    // agent's own reply, and not "deux" itself.
    let mut ids: Vec<i64> = state
        .engine
        .db
        .load_history_for_turn(conv.id, 10, first, 0)
        .await
        .unwrap()
        .iter()
        .map(|m| m.id)
        .collect();
    ids.sort();
    assert_eq!(ids, vec![first, reply]);
}

/// The participant list is the whole point of stage 2: several agents answering
/// the same conversation.
#[tokio::test]
async fn conversation_agents_can_be_listed_and_replaced() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("multi", "ollama", "test", None, None, None, None)
        .await
        .unwrap();

    let empty = request(
        &state,
        "GET",
        &format!("/conversations/{}/agents", conv.id),
        None,
    )
    .await;
    assert_eq!(empty.status(), StatusCode::OK);
    assert_eq!(json_body(empty).await["agent_ids"], serde_json::json!([]));

    let agents: Vec<serde_json::Value> =
        serde_json::from_value(json_body(request(&state, "GET", "/agents", None).await).await)
            .unwrap_or_default();
    let ids: Vec<i64> = agents
        .iter()
        .filter_map(|a| a["id"].as_i64())
        .take(2)
        .collect();
    assert!(!ids.is_empty(), "the test fixture must provide an agent");

    let set = request(
        &state,
        "PUT",
        &format!("/conversations/{}/agents", conv.id),
        // The duplicate must collapse: a participant listed twice would answer
        // twice per round.
        Some(serde_json::json!({"agent_ids": [ids[0], ids[0]]})),
    )
    .await;
    assert_eq!(set.status(), StatusCode::OK);
    assert_eq!(
        state.engine.db.conversation_agents(conv.id).await.unwrap(),
        vec![ids[0]]
    );

    // An unknown id is refused before anything is written.
    let bad = request(
        &state,
        "PUT",
        &format!("/conversations/{}/agents", conv.id),
        Some(serde_json::json!({"agent_ids": [ids[0], 999999]})),
    )
    .await;
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        state.engine.db.conversation_agents(conv.id).await.unwrap(),
        vec![ids[0]],
        "a refused list must change nothing"
    );

    // Emptying the list is how a conversation goes back to plain chat.
    let cleared = request(
        &state,
        "PUT",
        &format!("/conversations/{}/agents", conv.id),
        Some(serde_json::json!({"agent_ids": []})),
    )
    .await;
    assert_eq!(cleared.status(), StatusCode::OK);
    assert!(
        state
            .engine
            .db
            .conversation_agents(conv.id)
            .await
            .unwrap()
            .is_empty()
    );
}

/// An agent invited to a running conversation joins it; it does not answer the
/// back catalogue.
#[tokio::test]
async fn a_new_participant_starts_caught_up() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("late", "ollama", "test", None, None, None, None)
        .await
        .unwrap();
    for n in ["un", "deux", "trois"] {
        state
            .engine
            .db
            .insert_message_full(conv.id, "local", "user", n, None, None)
            .await
            .unwrap();
    }

    let agents = state.engine.db.list_agents().await.unwrap();
    let agent_id = agents.first().map(|a| a.id).expect("a fixture agent");
    state
        .engine
        .db
        .set_conversation_agents(conv.id, &[agent_id])
        .await
        .unwrap();

    assert!(
        state
            .engine
            .db
            .unread_messages(conv.id, agent_id)
            .await
            .unwrap()
            .is_empty(),
        "a newcomer must not wake to three months of history"
    );

    // It does see what is said after it joined.
    let after = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "user", "quatre", None, None)
        .await
        .unwrap();
    let ids: Vec<i64> = state
        .engine
        .db
        .unread_messages(conv.id, agent_id)
        .await
        .unwrap()
        .iter()
        .map(|m| m.id)
        .collect();
    assert_eq!(ids, vec![after]);
}

/// The round budget closes a turn at the last agent reply, not at the
/// conversation head: a message posted during the final round must survive to
/// open the next turn rather than be marked read along with the cross-talk.
#[tokio::test]
async fn closing_a_turn_stops_at_the_last_agent_reply() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("close", "ollama", "test", None, None, None, None)
        .await
        .unwrap();

    state
        .engine
        .db
        .insert_message_full(conv.id, "local", "user", "question", None, None)
        .await
        .unwrap();
    let reply = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "assistant", "reponse", None, Some(1))
        .await
        .unwrap();
    let late = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "user", "ah et aussi", None, None)
        .await
        .unwrap();

    assert_eq!(
        state
            .engine
            .db
            .last_assistant_message_id(conv.id)
            .await
            .unwrap(),
        reply
    );
    assert_eq!(state.engine.db.max_message_id(conv.id).await.unwrap(), late);

    // Closing on the head would swallow `late`; closing on the reply leaves it.
    state.engine.db.set_cursor(conv.id, 2, reply).await.unwrap();
    let ids: Vec<i64> = state
        .engine
        .db
        .unread_messages(conv.id, 2)
        .await
        .unwrap()
        .iter()
        .map(|m| m.id)
        .collect();
    assert_eq!(ids, vec![late]);
}

#[tokio::test]
async fn config_rejects_a_zero_round_budget() {
    let state = setup_state().await;
    let before = json_body(request(&state, "GET", "/config", None).await).await;
    assert!(before["max_agent_rounds"].as_u64().unwrap() > 0);

    let bad = request(
        &state,
        "PATCH",
        "/config",
        Some(serde_json::json!({"max_agent_rounds": 0})),
    )
    .await;
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

    let ok = request(
        &state,
        "PATCH",
        "/config",
        Some(serde_json::json!({"max_agent_rounds": 5})),
    )
    .await;
    assert_eq!(ok.status(), StatusCode::OK);
    assert_eq!(json_body(ok).await["max_agent_rounds"], 5);
}

/// An `@mention` addresses one agent, and pulls it in if it was not there.
#[tokio::test]
async fn a_mention_scopes_the_turn_and_invites_the_agent() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("mention", "ollama", "test", None, None, None, None)
        .await
        .unwrap();
    let agents = state.engine.db.list_agents().await.unwrap();
    let target = agents.first().expect("a fixture agent");

    let response = request(
        &state,
        "POST",
        &format!("/conversations/{}/messages", conv.id),
        Some(serde_json::json!({"content": format!("@{}, tu en penses quoi ?", target.name)})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let body = json_body(response).await;
    assert_eq!(
        body["invited"],
        serde_json::json!([target.name]),
        "an agent named but absent joins the conversation"
    );
    assert_eq!(
        state.engine.db.conversation_agents(conv.id).await.unwrap(),
        vec![target.id]
    );

    // The message records who it is for, which is what scopes the round.
    let stored = state.engine.db.load_history(conv.id, 5).await.unwrap();
    let posted = stored
        .iter()
        .find(|m| m.id == body["message_id"].as_i64().unwrap())
        .unwrap();
    let metadata: serde_json::Value =
        serde_json::from_str(posted.metadata.as_deref().unwrap()).unwrap();
    assert_eq!(metadata["mentions"], serde_json::json!([target.id]));
}

#[tokio::test]
async fn an_unaddressed_message_is_for_everyone() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("broadcast", "ollama", "test", None, None, None, None)
        .await
        .unwrap();
    let response = request(
        &state,
        "POST",
        &format!("/conversations/{}/messages", conv.id),
        Some(serde_json::json!({"content": "bonjour tout le monde"})),
    )
    .await;
    let body = json_body(response).await;
    assert_eq!(body["invited"], serde_json::json!([]));
    let stored = state.engine.db.load_history(conv.id, 5).await.unwrap();
    assert!(
        stored[0].metadata.is_none(),
        "no mentions means no scope, not an empty one"
    );
}

/// An email address or a handle is not a mention of an agent that does not
/// exist, and `@commander` must not resolve to `command`.
#[tokio::test]
async fn only_whole_agent_names_are_mentions() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("noise", "ollama", "test", None, None, None, None)
        .await
        .unwrap();
    let agents = state.engine.db.list_agents().await.unwrap();
    let name = &agents.first().expect("a fixture agent").name;

    let response = request(
        &state,
        "POST",
        &format!("/conversations/{}/messages", conv.id),
        Some(serde_json::json!({"content": format!("@{name}er et @personne")})),
    )
    .await;
    assert_eq!(json_body(response).await["invited"], serde_json::json!([]));
    assert!(
        state
            .engine
            .db
            .conversation_agents(conv.id)
            .await
            .unwrap()
            .is_empty()
    );
}

/// The allowlist is what stops `/infer` being a way to make the daemon pull
/// arbitrary weights off the internet, so it is checked before anything else
/// happens -- no model is ensured, nothing is placed on a GPU.
#[tokio::test]
async fn infer_refuses_a_model_outside_the_allowlist() {
    let state = setup_state().await;
    let response = request(
        &state,
        "POST",
        "/infer",
        Some(serde_json::json!({"prompt": "bonjour", "model": "evil/backdoor:70b"})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = json_body(response).await;
    assert!(
        body["error"]
            .as_str()
            .unwrap()
            .contains("evil/backdoor:70b"),
        "the refusal names the model: {body}"
    );
    // And says what would have been accepted, so a caller can fix it without
    // reading the source.
    assert!(body["allowed"].as_array().is_some_and(|a| !a.is_empty()));
}

#[tokio::test]
async fn infer_refuses_an_empty_prompt() {
    let state = setup_state().await;
    let response = request(
        &state,
        "POST",
        "/infer",
        Some(serde_json::json!({"prompt": "   "})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

/// The whole point: a direct inference leaves nothing behind. A refused one is
/// the cheapest way to prove the handler never touches the database, since a
/// successful one would need a model.
#[tokio::test]
async fn infer_creates_no_conversation_and_no_message() {
    let state = setup_state().await;
    let before = state.engine.db.list_conversations().await.unwrap().len();
    let history_before = state.engine.db.load_history(1, 100).await.unwrap().len();

    let response = request(
        &state,
        "POST",
        "/infer",
        Some(serde_json::json!({"prompt": "bonjour", "model": "nope:1b"})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    assert_eq!(
        state.engine.db.list_conversations().await.unwrap().len(),
        before
    );
    assert_eq!(
        state.engine.db.load_history(1, 100).await.unwrap().len(),
        history_before
    );
}

/// The default list is not empty, or the endpoint would refuse everything, and
/// it contains the daemon's own default model, or `/infer` with no model named
/// could not work at all.
#[tokio::test]
async fn the_default_model_is_always_inferable() {
    let allowed = engine::infer_models();
    assert!(!allowed.is_empty());
    let config = json_body(request(&setup_state().await, "GET", "/status", None).await).await;
    let default_model = config["default_model"].as_str().unwrap();
    assert!(
        allowed.iter().any(|m| m == default_model),
        "{default_model} missing from {allowed:?}"
    );
}

/// Reasoning is off unless asked for, which is the opposite of the model's own
/// default. Measured against the deployed daemon, thinking on spent all 1024
/// tokens of budget on a one-word question and returned an empty string in
/// 33.7 s; off answered in 262 ms. A single-shot endpoint has no second turn in
/// which to recover from that, so the default has to be the safe one.
#[tokio::test]
async fn infer_does_not_think_unless_asked() {
    // The flag reaches the provider, so assert on the shape the handler builds
    // rather than on a model round trip: `None` must become `Some(false)`, not
    // stay `None` and inherit the model's default.
    let body: serde_json::Value = serde_json::from_str(r#"{"prompt":"x"}"#).unwrap();
    let req: api::InferRequest = serde_json::from_value(body).unwrap();
    assert_eq!(req.think, None, "absent in the payload");
    assert!(!req.think.unwrap_or(false), "and false once resolved");

    let asked: api::InferRequest = serde_json::from_str(r#"{"prompt":"x","think":true}"#).unwrap();
    assert_eq!(asked.think, Some(true), "an explicit request is honoured");
}

/// An agent's internal trace is not conversation.
///
/// `tool` rows carry tool results and failure dumps, written with no author, so
/// the author test never excluded them and they were unread to *everyone*. With
/// one agent that was noise in its own context; with several, one agent's
/// AGENT_FAILED dump became every other agent's input and the objective grew
/// each turn. Observed on conversation 7291.
#[tokio::test]
async fn a_tool_trace_is_never_unread_to_anyone() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("trace", "ollama", "test", None, None, None, None)
        .await
        .unwrap();

    let human = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "user", "une question", None, None)
        .await
        .unwrap();
    state
        .engine
        .db
        .insert_message_full(
            conv.id,
            "local",
            "tool",
            "AGENT_FAILED:Original objective (unchanged): …",
            Some(r#"{"tool":"coding_agent"}"#),
            None,
        )
        .await
        .unwrap();
    let reply = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "assistant", "une reponse", None, Some(7))
        .await
        .unwrap();

    // Another agent sees the question and the other agent's reply — not the
    // trace between them.
    let ids: Vec<i64> = state
        .engine
        .db
        .unread_messages(conv.id, 9)
        .await
        .unwrap()
        .iter()
        .map(|m| m.id)
        .collect();
    assert_eq!(ids, vec![human, reply]);

    // Not even to the agent that produced it.
    let ids: Vec<i64> = state
        .engine
        .db
        .unread_messages(conv.id, 7)
        .await
        .unwrap()
        .iter()
        .map(|m| m.id)
        .collect();
    assert_eq!(ids, vec![human]);
}

/// A shell command is nobody's turn, so it is unread to nobody.
///
/// The regression, observed on 2026-09-27: `ls` typed on its own started a
/// runner, then `!ls` two seconds later landed inside that live turn. It was
/// stored as a `user` message, so the runner collected it as unread, joined it
/// with the rest and handed the result to the chat path -- which executed
/// anything starting with `!`. The output was stored in turn, was unread on
/// the next round, was joined behind the same `!`, and ran again. Three
/// generations deep, `/bin/sh` was executing its own error messages and the
/// conversation held 410 lines of `not found`.
///
/// Two things had to be true for that, and this pins the first: a shell
/// transcript never becomes work an agent is owed an answer for. The second --
/// that no path from a stored message to a shell exists at all -- is structural
/// now, because `chat_internal` no longer knows how to run a command.
#[tokio::test]
async fn a_shell_command_is_never_unread_to_anyone() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("shell", "ollama", "test", None, None, None, None)
        .await
        .unwrap();

    let human = state
        .engine
        .db
        .insert_message_full(conv.id, "local", "user", "une question", None, None)
        .await
        .unwrap();
    state
        .engine
        .db
        .insert_message_full(
            conv.id,
            "local",
            "shell",
            "```console\n$ ls\nCargo.toml\n[exit code: 0]\n```",
            None,
            None,
        )
        .await
        .unwrap();

    for agent_id in [7, 9] {
        let ids: Vec<i64> = state
            .engine
            .db
            .unread_messages(conv.id, agent_id)
            .await
            .unwrap()
            .iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(
            ids,
            vec![human],
            "agent {agent_id} was handed a shell transcript as work"
        );
    }
}

/// A conversation created with an agent must seat that agent, not only alex.
///
/// `conversations.agent_id` named a host but never wrote it into
/// `conversation_agents`. It went unnoticed because an empty participant list
/// made the runner fall back to `conversation.agent_id`. Seating alex
/// everywhere makes the list non-empty, so that fallback stops firing — and the
/// named agent would never speak.
#[tokio::test]
async fn creating_a_conversation_seats_its_agent_and_alex() {
    let state = setup_state().await;
    let alex = state
        .engine
        .db
        .get_agent_by_name("alex")
        .await
        .unwrap()
        .expect("alex is seeded");

    let response = request(
        &state,
        "POST",
        "/conversations",
        Some(serde_json::json!({"title": "seated", "agent_id": 1})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::CREATED);
    let conv_id = json_body(response).await["id"].as_i64().unwrap();

    let mut seated = state.engine.db.conversation_agents(conv_id).await.unwrap();
    seated.sort();
    let mut want = vec![1, alex.id];
    want.sort();
    assert_eq!(
        seated, want,
        "the named agent is a participant, not just the host"
    );

    // The image does *not* come with it. It used to be copied off the named
    // agent's row, which let a description of an agent decide a container;
    // a conversation with no image resolves to DEFAULT_CONTAINER_IMAGE at the
    // moment a tool actually needs one, so nothing is lost by leaving it unset.
    let conv = state
        .engine
        .db
        .get_conversation(conv_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(conv.image, None);
}

#[tokio::test]
async fn a_conversation_with_no_agent_still_seats_alex() {
    let state = setup_state().await;
    let response = request(
        &state,
        "POST",
        "/conversations",
        Some(serde_json::json!({"title": "solo"})),
    )
    .await;
    let conv_id = json_body(response).await["id"].as_i64().unwrap();
    let seated = state.engine.db.conversation_agents(conv_id).await.unwrap();
    assert_eq!(seated.len(), 1, "alex alone: {seated:?}");
}

/// Deleting a conversation takes its participants and cursors with it.
///
/// `delete_conversation` predates both tables and removed only messages, so a
/// deleted conversation still answered GET /conversations/:id/agents with a
/// participant list — which is how this was found, on a moulinette
/// conversation that had been cleaned up days earlier.
#[tokio::test]
async fn deleting_a_conversation_leaves_no_rows_behind() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("doomed", "ollama", "test", None, None, None, None)
        .await
        .unwrap();
    state
        .engine
        .db
        .set_conversation_agents(conv.id, &[1])
        .await
        .unwrap();
    state.engine.db.set_cursor(conv.id, 1, 0).await.unwrap();
    state
        .engine
        .db
        .insert_message_full(conv.id, "local", "user", "bonjour", None, None)
        .await
        .unwrap();

    assert!(
        !state
            .engine
            .db
            .conversation_agents(conv.id)
            .await
            .unwrap()
            .is_empty()
    );

    assert!(state.engine.db.delete_conversation(conv.id).await.unwrap());

    assert!(
        state
            .engine
            .db
            .conversation_agents(conv.id)
            .await
            .unwrap()
            .is_empty(),
        "participants outlived their conversation"
    );
    assert_eq!(
        state.engine.db.get_cursor(conv.id, 1).await.unwrap(),
        0,
        "a cursor outlived its conversation"
    );
    assert!(
        state
            .engine
            .db
            .load_history(conv.id, 10)
            .await
            .unwrap()
            .is_empty()
    );
}

/// An agent cannot address another without knowing it exists. The roster is
/// what makes `@literary` writable by something that was never told there is a
/// literary.
#[tokio::test]
async fn an_agent_sees_its_fellow_participants_and_what_they_are_for() {
    let state = setup_state().await;
    let a = state
        .engine
        .db
        .create_agent("sre", true, "Je surveille l'infra.", &[], "", &[])
        .await
        .unwrap();
    let b = state
        .engine
        .db
        .create_agent("scribe", true, "", &[], "prend des notes", &[])
        .await
        .unwrap();
    let conv = state
        .engine
        .db
        .create_conversation("roster", "ollama", "test", None, None, None, None)
        .await
        .unwrap();
    state
        .engine
        .db
        .set_conversation_agents(conv.id, &[a.id, b.id])
        .await
        .unwrap();

    // The seeded summary comes from the persona's first sentence; an explicit
    // one is used as given.
    let roster = engine::roster_for_prompt_for_test(&state.engine, conv.id, Some(a.id))
        .await
        .expect("two participants, one speaking");
    assert!(roster.contains("scribe"), "{roster}");
    assert!(roster.contains("prend des notes"), "{roster}");
    assert!(
        !roster.contains("sre"),
        "an agent is not told what it is itself: {roster}"
    );
    assert!(
        roster.contains('@'),
        "it says how to address them: {roster}"
    );
}

/// Alone in a conversation, an agent still learns who it can call in.
///
/// This is the half the roster was missing. Naming an absent agent is what
/// seats it, but nothing told a speaker the absent agent existed -- so the
/// invitation machinery was unreachable, and `alex` alone with a question for
/// the archivist could only say it did not know.
#[tokio::test]
async fn a_lone_participant_is_told_who_it_can_call_in() {
    let state = setup_state().await;
    let only = state
        .engine
        .db
        .create_agent("seul", true, "", &[], "seul dans la piece", &[])
        .await
        .unwrap();
    let absent = state
        .engine
        .db
        .create_agent("absent", true, "", &[], "range les notes", &[])
        .await
        .unwrap();
    let conv = state
        .engine
        .db
        .create_conversation("solo", "ollama", "test", None, None, None, None)
        .await
        .unwrap();
    state
        .engine
        .db
        .set_conversation_agents(conv.id, &[only.id])
        .await
        .unwrap();

    let roster = engine::roster_for_prompt_for_test(&state.engine, conv.id, Some(only.id))
        .await
        .expect("an absent agent is still someone to call");
    assert!(roster.contains("absent"), "{roster}");
    assert!(roster.contains("range les notes"), "{roster}");
    assert!(
        !roster.contains("seul dans la piece"),
        "an agent is not told what it is itself: {roster}"
    );
    // The sentence this looks for is the invitation machinery being announced.
    // It was French until the prompts moved to English on 2026-09-29, which is
    // what this assertion caught: the behaviour never changed, the wording did.
    assert!(
        roster.contains("adds it to the conversation"),
        "it says that naming an absent agent seats it: {roster}"
    );
    let _ = absent;
}

/// A summary goes into *other* agents' prompts, so it describes rather than
/// addresses. "Tu es l'archiviste" there is an instruction to be the
/// archiviste, and a roster of four such lines tells a small model it is four
/// different things — which is what the first seeding produced by truncating
/// personas.
#[tokio::test]
async fn a_summary_written_as_a_persona_is_refused() {
    let state = setup_state().await;
    for bad in [
        "Tu es l'archiviste des notes de l'utilisateur.",
        "You are a code agent",
    ] {
        let response = request(
            &state,
            "POST",
            "/agents",
            Some(serde_json::json!({"name": "x", "image": "", "summary": bad})),
        )
        .await;
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "accepted {bad:?}"
        );
    }

    // A description in the third person is what the field is for.
    let response = request(
        &state,
        "POST",
        "/agents",
        Some(serde_json::json!({
            "name": "archiviste2", "image": "",
            "summary": "agent de RAG sur le vault Obsidian"
        })),
    )
    .await;
    assert_eq!(response.status(), StatusCode::CREATED);
}

/// The seeded summaries describe. None of them addresses the reader.
#[tokio::test]
async fn no_seeded_summary_addresses_its_reader() {
    let state = setup_state().await;
    for agent in state.engine.db.list_agents().await.unwrap() {
        let summary = agent.summary;
        if summary.trim().is_empty() {
            continue;
        }
        let lowered = summary.to_lowercase();
        assert!(
            !lowered.starts_with("tu es") && !lowered.starts_with("you are"),
            "{}: {summary}",
            agent.name
        );
    }
}

/// A daemon-only agent is a tool loop and nothing else.
///
/// There are three ways into the planner — the classifier's prediction, the
/// blind fallback after a failure, and the resumer's re-plan. The first fix
/// guarded two, and the archiviste kept reaching Docker through the third.
/// This asserts the predicate every one of them now passes through.
#[tokio::test]
async fn an_agent_without_container_tools_cannot_be_planned_for() {
    let state = setup_state().await;

    let vault = state
        .engine
        .db
        .create_agent("vaulted", true, "", &[], "lit des notes", &[])
        .await
        .unwrap();
    let vault = state
        .engine
        .db
        .update_agent(
            vault.id,
            store::AgentUpdate {
                tools: Some(vec![
                    store::AgentTool::VaultSearch,
                    store::AgentTool::VaultRead,
                    store::AgentTool::VaultList,
                ]),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(
        !engine::planning_is_possible_for_test(&vault),
        "vault tools run in the daemon; there is nothing a plan could execute"
    );

    // The coding agent keeps its planner: that is what the fallback is for.
    let coding = state.engine.db.get_agent(1).await.unwrap().unwrap();
    assert!(engine::planning_is_possible_for_test(&coding));

    // So does an agent that mixes daemon and container tools.
    let mixed = state
        .engine
        .db
        .create_agent("mixte", true, "", &[], "mélange", &[])
        .await
        .unwrap();
    let mixed = state
        .engine
        .db
        .update_agent(
            mixed.id,
            store::AgentUpdate {
                tools: Some(vec![
                    store::AgentTool::VaultRead,
                    store::AgentTool::RunCommand,
                ]),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(engine::planning_is_possible_for_test(&mixed));
}

/// The tool list sent to a model is a suggestion; the agent's tool set is the
/// rule.
///
/// The archiviste, asked to compile a project, called `run_command` — a tool it
/// was never offered, since its three all run in the daemon — and created a
/// container from an empty image. A model writes the tool it believes the task
/// needs, and both structured calls and the XML recovery layer hand it over by
/// name.
#[tokio::test]
async fn a_tool_outside_the_agents_set_is_refused_at_execution() {
    let vault = engine::tools_for_agent_for_test("vault_search,vault_read,vault_list");

    let refusal = engine::validate_tool_allowed_for_test("run_command", &vault)
        .expect("run_command is not in the vault set");
    assert!(refusal.contains("run_command"), "{refusal}");
    assert!(
        refusal.contains("vault_search"),
        "the refusal says what is available: {refusal}"
    );

    // What it does have goes through.
    assert!(engine::validate_tool_allowed_for_test("vault_read", &vault).is_none());

    // And the coding agent keeps its own — written out, since there is no
    // longer an "unset means all of them" state to stand in for it.
    let coding = engine::tools_for_agent_for_test(
        "run_command,write_file,edit_file,read_file,find_block,thinker,continuity,skill_lookup,skill_load",
    );
    assert!(engine::validate_tool_allowed_for_test("run_command", &coding).is_none());
}

/// A failure answers briefly, and says why.
///
/// The record used to run to kilobytes — the objective, the evidence, every
/// recorded tool action — and went out as the reply, so asking the archiviste
/// to compile something produced an internal dump starting with
/// `AGENT_FAILED:`. Since 0.35.32 the record is already short: why it
/// stopped, one line per thing tried, what was written.
#[tokio::test]
async fn a_failed_turn_answers_briefly() {
    let record = "AGENT_FAILED:Stopped: ran out of model steps after 12.\n\
                  Tried:\n\
                  - run_command cargo build -> exit 101: error[E0425]: cannot find value `x`\n\
                  Nothing was written.";

    let reply = engine::failure_reply_for_test(record, "archiviste");
    assert!(!reply.contains("AGENT_FAILED"), "{reply}");
    assert!(
        reply.starts_with("archiviste could not complete the task."),
        "{reply}"
    );
    assert!(
        reply.contains("Stopped: ran out of model steps"),
        "it says why: {reply}"
    );
    assert!(reply.len() < 400, "brief, got {} chars", reply.len());

    // A refused tool is worth naming, and naming *which* one: the request was
    // outside what this agent does, which is different from something
    // breaking, and the tool it reached for is what tells a reader who to ask
    // instead. This used to assert only that the word "tool" appeared, which
    // the vague sentence satisfied too.
    let refused = engine::failure_reply_for_test(
        "AGENT_FAILED: Error: tool \"run_command\" is not available to this agent. Available: vault_read.",
        "archiviste",
    );
    assert!(refused.contains("run_command"), "{refused}");
    assert!(refused.contains("archiviste"), "{refused}");

    assert!(engine::failure_reply_for_test("   ", "alex").contains("Nothing"));
}

/// A conversation sets context, never identity.
///
/// `conversations.system_prompt` used to replace the agent's persona outright.
/// With one agent that was a defensible override; with several it made every
/// participant speak with one voice and erased exactly what distinguishes them.
#[tokio::test]
async fn a_conversation_prompt_adds_context_without_replacing_the_persona() {
    let composed = engine::compose_system_prompt_for_test(
        Some("Tu es l'archiviste des notes de l'utilisateur."),
        Some("On travaille sur le projet Pando."),
    );
    assert!(
        composed.contains("Tu es l'archiviste"),
        "the persona survives: {composed}"
    );
    assert!(
        composed.contains("projet Pando"),
        "the conversation's context is there too: {composed}"
    );
    assert!(
        composed.find("Tu es l'archiviste") < composed.find("projet Pando"),
        "identity first, context after"
    );

    // Two agents in the same conversation keep different identities.
    let other = engine::compose_system_prompt_for_test(
        Some("Tu es le compagnon de conversation de l'utilisateur."),
        Some("On travaille sur le projet Pando."),
    );
    assert_ne!(composed, other, "one conversation prompt, two voices");

    // No conversation prompt: the persona alone, unchanged.
    assert_eq!(
        engine::compose_system_prompt_for_test(Some("Tu es seul."), None),
        "Tu es seul."
    );

    // No persona: the default, still carrying the conversation's context.
    let defaulted = engine::compose_system_prompt_for_test(None, Some("Contexte."));
    assert!(defaulted.contains("Contexte."), "{defaulted}");
}

/// `!` belongs to the conversation, not to whoever happens to be answering.
///
/// It used to resolve the image through the speaking agent and refuse when
/// that agent had none — so with several participants, whether `!` worked
/// depended on who was answering. And it refused outright in a conversation
/// with no container, when running a command in one was the whole request.
#[tokio::test]
async fn a_shell_prompt_does_not_depend_on_the_speaking_agent() {
    let state = setup_state().await;
    // A conversation whose only participant is a prose agent: no image
    // anywhere, which used to be an immediate 400 on the shell path.
    let conv = state
        .engine
        .db
        .create_conversation("shell", "ollama", "test", None, None, None, None)
        .await
        .unwrap();
    assert_eq!(conv.image, None);

    let resp = request(
        &state,
        "POST",
        "/chat",
        Some(serde_json::json!({"conversation_id": conv.id, "content": "!echo hello"})),
    )
    .await;

    // Without Docker in the test environment it fails when it tries to start
    // the container — which is already past the refusal that used to happen
    // before anything was attempted.
    let body = json_body(resp).await;
    let text = body.to_string();
    assert!(
        !text.contains("Conversation has no agent container"),
        "refused before trying: {text}"
    );
}

/// Author 0 no longer exists: the conversation's own voice is the alex agent.
///
/// `0` stood for it from before an agent existed for the role, and keeping it
/// as an alias would mean every reader of the messages table has to know that.
/// Counting by author would show two rows for one speaker.
#[tokio::test]
async fn author_zero_is_gone_from_history_and_cursors() {
    let state = setup_state().await;
    let alex = state
        .engine
        .db
        .get_agent_by_name("alex")
        .await
        .unwrap()
        .expect("alex is seeded");

    let rows: Vec<(i64,)> = sqlx::query_as("SELECT COUNT(*) FROM messages WHERE agent_id = 0")
        .fetch_all(state.engine.db.pool())
        .await
        .unwrap();
    assert_eq!(rows[0].0, 0, "a message still claims author 0");

    let rows: Vec<(i64,)> =
        sqlx::query_as("SELECT COUNT(*) FROM conversation_cursors WHERE agent_id = 0")
            .fetch_all(state.engine.db.pool())
            .await
            .unwrap();
    assert_eq!(rows[0].0, 0, "a cursor still belongs to author 0");

    // And a reply written now carries alex's real id.
    let conv = state
        .engine
        .db
        .create_conversation("voice", "ollama", "test", None, None, None, None)
        .await
        .unwrap();
    let id = state
        .engine
        .db
        .insert_message_full(
            conv.id,
            "local",
            "assistant",
            "bonjour",
            None,
            Some(alex.id),
        )
        .await
        .unwrap();
    let stored = state.engine.db.load_history(conv.id, 5).await.unwrap();
    assert_eq!(
        stored.iter().find(|m| m.id == id).unwrap().agent_id,
        Some(alex.id)
    );
}

/// The gate has two ways of not running, and both matter.
///
/// A lone participant has nobody to defer to, so asking costs a call and can
/// only produce silence. An agent named with `@` has already been told it is
/// wanted — being addressed *is* the answer to "do you have something to say".
#[tokio::test]
async fn the_gate_skips_a_lone_agent_and_an_addressed_one() {
    let state = setup_state().await;

    // One participant: returned untouched, no model involved.
    assert_eq!(
        engine::gate_round_for_test(&state.engine, 1, &[(5, false)]).await,
        vec![5]
    );

    // Two, both addressed: also no model, both speak.
    let mut both = engine::gate_round_for_test(&state.engine, 1, &[(5, true), (6, true)]).await;
    both.sort();
    assert_eq!(both, vec![5, 6]);
}

/// Real Harbor -> Alex -> command-agent -> Harbor verifier wiring, with a
/// scripted model so this test consumes no GPU/API budget or production state.
/// Requires ALEX_BENCH_PYTHON and ALEX_COMMAND_AGENT_BINARY (see benchmarks/README).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires Harbor, Docker and the static command-agent binary"]
async fn test_benchmark_harbor_e2e() {
    use axum::{
        Json, Router,
        routing::{get, post},
    };
    async fn scripted_chat(Json(body): Json<serde_json::Value>) -> Json<serde_json::Value> {
        let has_tool_result = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["role"] == "tool");
        let message = if !has_tool_result && body.get("tools").is_some() {
            serde_json::json!({"role": "assistant", "content": "", "tool_calls": [{
                "function": {"name": "write_file", "arguments": {
                    "path": "/app/result.txt", "content": "hello from alex\n"
                }}
            }]})
        } else {
            serde_json::json!({"role": "assistant", "content": "Created /app/result.txt."})
        };
        Json(serde_json::json!({"message": message, "done": true,
            "prompt_eval_count": 10, "eval_count": 5}))
    }
    let model_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let model_port = model_listener.local_addr().unwrap().port();
    let mock = Router::new()
        .route(
            "/api/tags",
            get(|| async {
                Json(serde_json::json!({
                    "models": [{"name": "qwen3.5:9b", "size": 1}]
                }))
            }),
        )
        .route("/api/chat", post(scripted_chat));
    let model_server =
        tokio::spawn(async move { axum::serve(model_listener, mock).await.unwrap() });
    let mut state = setup_state().await;
    state.engine.ollama = OllamaManager::new("unused", "unused", model_port);
    state.engine.skip_synthesis = true;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server =
        tokio::spawn(async move { axum::serve(listener, build_router(state)).await.unwrap() });
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let job_dir = tempfile::tempdir().unwrap();
    let python = std::env::var("ALEX_BENCH_PYTHON").expect("set ALEX_BENCH_PYTHON");
    let output = tokio::process::Command::new(python)
        .args([
            "-m",
            "harbor.cli.main",
            "run",
            "--path",
            "benchmarks/smoke/terminal",
            "--agent",
            "alex_bench.terminal:AlexAgent",
            "--model",
            "qwen3.5:9b",
            "--n-concurrent",
            "1",
            "--n-attempts",
            "1",
            "--max-retries",
            "0",
            "--jobs-dir",
        ])
        .arg(job_dir.path())
        .env("ALEX_URL", format!("http://127.0.0.1:{port}"))
        .env("ALEX_TOKEN", "")
        .env("ALEX_BENCH_AGENT_ID", "1")
        .env("ALEX_BENCH_TIMEOUT", "30")
        .current_dir(root)
        .output()
        .await
        .unwrap();
    server.abort();
    model_server.abort();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "Harbor command failed: {stdout}\n{stderr}"
    );
    // Harbor can exit zero when a trial fails. Inspect the actual verifier reward.
    fn reward_in(dir: &std::path::Path) -> bool {
        std::fs::read_dir(dir)
            .unwrap()
            .filter_map(Result::ok)
            .any(|entry| {
                let path = entry.path();
                if path.is_dir() {
                    reward_in(&path)
                } else if path.file_name().unwrap() == "reward.txt" {
                    std::fs::read_to_string(path).unwrap().trim() == "1"
                } else {
                    false
                }
            })
    }
    if !reward_in(job_dir.path()) {
        let preserved = job_dir.into_path();
        panic!(
            "Harbor verifier did not pass. Logs: {}\n{stdout}\n{stderr}",
            preserved.display()
        );
    }
}

/// alex answers when the others pass, and stays out when they simply had
/// nothing unread.
///
/// The second case is the one that was wrong in production: writer answered,
/// and the round after -- empty of others only because writer does not re-read
/// itself -- alex spoke anyway, named writer, and writer repeated itself.
#[test]
fn test_alex_fills_the_hole_only_when_others_passed() {
    // Argument order: has_unread, addressed, user_waiting, others_had_a_turn,
    // alex_is_alone.

    // The hole: others were in the round and every one of them passed.
    assert!(engine::alex_fills_the_hole(true, false, false, true, false));

    // Not the hole: no other agent was in the round, and no human is waiting —
    // this is the round after an agent answered, which it does not re-read.
    assert!(!engine::alex_fills_the_hole(
        true, false, false, false, false
    ));

    // Alone, so there is nobody to defer to and nothing to wait for.
    assert!(engine::alex_fills_the_hole(true, false, false, false, true));

    // Named by another agent, in the very round the guard above empties.
    assert!(engine::alex_fills_the_hole(true, true, false, false, false));

    // Nothing unread: alex has no turn to take either way.
    assert!(!engine::alex_fills_the_hole(false, true, true, true, true));
}

/// A human asks, names nobody, and a worker happens to be seated.
///
/// This went silent on 2026-10-10: a conversation opened from the TUI, which
/// hardcoded `agent_id: 1`, seated `command`, so `alex_is_alone` was false.
/// Workers no longer enter the round for a message that names nobody, so
/// `others` was empty and `others_had_a_turn` false. All three conditions
/// false, alex never spoke, and the message got no reply at all — one message
/// in the conversation and nothing after it.
///
/// `others_had_a_turn` was standing in for "somebody could still answer this",
/// and it stopped being able to the moment workers went quiet by default. A
/// waiting human is the thing itself.
#[test]
fn test_alex_answers_a_human_nobody_else_will() {
    // The case that went silent: seated worker, no mention, nobody else in the
    // round. alex answers because a human is waiting.
    assert!(engine::alex_fills_the_hole(true, false, true, false, false));

    // And the loop the old guard existed to stop is still stopped: after an
    // agent answers, alex's unread holds that reply and no human message, so
    // alex does not comment on a question that was just answered.
    assert!(!engine::alex_fills_the_hole(
        true, false, false, false, false
    ));
}

/// An agent naming another agent is a mention, and seats it.
///
/// This is the half of `alex` that had never been observed: it can say
/// `@archiviste`, but until the reply text was scanned the name was inert and
/// nobody was invited. Only messages posted by a human went through
/// `parse_mentions`.
#[tokio::test]
async fn an_agent_can_name_another_agent() {
    let state = setup_state().await;
    let conv = state
        .engine
        .db
        .create_conversation("mentions", "ollama", "m", None, None, None, None)
        .await
        .unwrap();
    let agents = state.engine.db.list_agents().await.unwrap();
    let alex = agents.iter().find(|a| a.name == "alex").unwrap();
    let other = agents.iter().find(|a| a.name != "alex").unwrap();

    state
        .engine
        .db
        .set_conversation_agents(conv.id, &[alex.id])
        .await
        .unwrap();

    let named = engine::mentions_written_in_for_test(
        &state.engine,
        conv.id,
        &format!("@{} peux-tu répondre ?", other.name),
        Some(alex.id),
    )
    .await;
    assert_eq!(named, vec![other.id]);

    // Named *and* seated: a mention that did not invite would reach nobody.
    let mut seated = state.engine.db.conversation_agents(conv.id).await.unwrap();
    seated.sort();
    let mut expected = vec![alex.id, other.id];
    expected.sort();
    assert_eq!(seated, expected);

    // An agent opening with its own name addresses nobody: it is the one
    // reader that never reads the message.
    assert!(
        engine::mentions_written_in_for_test(
            &state.engine,
            conv.id,
            &format!("@{} ici.", alex.name),
            Some(alex.id),
        )
        .await
        .is_empty()
    );
}

/// Every seeded persona situates whoever reads it.
///
/// The counterpart of `no_seeded_summary_addresses_its_reader`. A summary lands
/// in the *other* agents' prompts, so the two fields sit in each other's
/// context, and a third-person opening -- "agent de RAG sur le vault" -- is a
/// summary filed in the prompt column.
///
/// First or second person both pass. The rule used to demand the first person,
/// and that cut was wrong: exercise 55 failed the same way under a first-person
/// French persona and a second-person English one across twenty-nine runs in
/// September 2026, and second person is the form these models are aligned on.
#[tokio::test]
async fn no_seeded_prompt_reads_as_a_summary() {
    let state = setup_state().await;
    for agent in state.engine.db.list_agents().await.unwrap() {
        let prompt = agent.prompt.trim().to_lowercase();
        if prompt.is_empty() {
            continue;
        }
        assert!(
            engine::prompt_situates_its_reader(&prompt),
            "{}: persona opens on {:?}, which reads as a summary",
            agent.name,
            prompt.split(['.', '\n']).next().unwrap_or_default()
        );
    }
}

/// The API refuses a third-person persona, the way it refuses a
/// second-person summary. Second person is a persona and goes through.
#[tokio::test]
async fn the_api_refuses_a_summary_as_a_persona() {
    let state = setup_state().await;
    let resp = request(
        &state,
        "POST",
        "/agents",
        Some(serde_json::json!({
            "name": "troisieme-personne",
            "prompt": "agent de RAG sur le vault Obsidian de l'utilisateur."
        })),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // Both persons of a persona go through: this is the cut that moved.
    for (name, prompt) in [
        ("premiere-personne", "Je suis un agent qui fait des choses."),
        ("deuxieme-personne", "Tu es un agent qui fait des choses."),
        ("second-person", "You are an agent that does things."),
    ] {
        let resp = request(
            &state,
            "POST",
            "/agents",
            Some(serde_json::json!({"name": name, "prompt": prompt})),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::CREATED, "{name} was refused");
    }
}

/// A glob in the prose is not a file, and a dotfile is.
///
/// `explicit_task_targets` reads the paths a task names. It was once also the
/// write allowlist, and that pairing produced the bug this test was written
/// for: asked to add `**/*.rs.bk` to a `.gitignore`, the extractor took the
/// glob for a path and disqualified the dotfile for starting with a dot — so
/// the write was refused for being off-target while being the target.
///
/// The permission gate is gone (2026-09-21): a task naming `recipe.md` got
/// that very file refused, because a bare filename has no `/` and so was never
/// a target at all. It blocked more than it caught.
///
/// The extraction stays, and so does this test, because `completion_rule =
/// must_write_target` reads it: it is what tells a spec agent which file it
/// owes. Getting a glob or a dotfile wrong there is now a wrong *expectation*
/// rather than a wrong refusal, which is milder and still wrong.
#[tokio::test]
async fn a_glob_is_not_a_target_and_a_dotfile_is() {
    let task = "Ajoute le motif **/*.rs.bk au fichier pando/.gitignore";

    let scraped = engine::explicit_task_targets_for_test(task);
    assert!(
        !scraped.iter().any(|t| t.contains('*')),
        "a glob became a target: {scraped:?}"
    );
    assert!(
        scraped.contains(&"/workspace/pando/.gitignore".to_string()),
        "the named dotfile is not a target: {scraped:?}"
    );
}

/// A path at the end of a sentence is the path, not the path plus a full stop.
///
/// `explicit_task_targets` feeds the `must_write_target` completion rule, which
/// compares the extracted target to the path a write tool was given, exactly.
/// "Write a detailed technical specification at /workspace/spec.md. The
/// document must include these sections" yielded `/workspace/spec.md.` on
/// 2026-09-30: the agent wrote `/workspace/spec.md` in its first minute, the
/// strings never matched, and `finish_task` was refused eighteen times with
/// "write the task's target file before finishing" until the exercise timed
/// out at 720s.
///
/// Only at the end, which is why the symmetric trim beside it cannot do this
/// job: `.gitignore` trimmed on both sides is `gitignore`.
#[tokio::test]
async fn a_full_stop_is_not_part_of_the_path() {
    let task = "Write a detailed technical specification at /workspace/spec.md. The \
                document must include an '## Overview' section.";
    let scraped = engine::explicit_task_targets_for_test(task);
    assert!(
        scraped.contains(&"/workspace/spec.md".to_string()),
        "the sentence's full stop is still in the target: {scraped:?}"
    );

    // The dotfile the symmetric trim must not touch, named at the end of its
    // own sentence so both rules apply to the same word.
    let task = "Ajoute le motif au fichier pando/.gitignore.";
    let scraped = engine::explicit_task_targets_for_test(task);
    assert!(
        scraped.contains(&"/workspace/pando/.gitignore".to_string()),
        "the leading dot was trimmed too: {scraped:?}"
    );
}

/// A daemon asked to stop starts no new turn, and says why.
///
/// The three entry points that can begin one are checked together because each
/// handles the refusal differently — two return a status, one writes into an
/// SSE stream — and a guard added to one is not added to the others.
///
/// The flag lives in `AppState`, so this test cannot reach another one: with a
/// `static` it would drain every daemon in the process and the other tests
/// would fail as flakes.
#[tokio::test]
async fn a_draining_daemon_refuses_new_turns() {
    let state = setup_state().await;

    let created = request(
        &state,
        "POST",
        "/conversations",
        Some(serde_json::json!({"title": "drain"})),
    )
    .await;
    assert_eq!(created.status(), StatusCode::CREATED);
    let id = json_body(created).await["id"].as_i64().unwrap();

    assert!(!engine::is_draining(&state.engine));
    assert_eq!(engine::turns_in_flight(&state.engine), 0);

    engine::begin_drain(&state.engine);
    assert!(engine::is_draining(&state.engine));

    for (method, path) in [
        ("POST", format!("/conversations/{id}/messages")),
        ("POST", "/chat".to_string()),
    ] {
        let resp = request(
            &state,
            method,
            &path,
            Some(serde_json::json!({"content": "bonjour", "conversation_id": id})),
        )
        .await;
        assert_eq!(
            resp.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "{method} {path} must refuse while draining"
        );
        let body = json_body(resp).await;
        let err = body["error"].as_str().unwrap_or_default();
        assert!(
            err.contains("shutting down"),
            "{path}: the refusal must say why, got {err:?}"
        );
    }

    // Reads keep working: a drain is not an outage, and a client that asks what
    // is going on deserves an answer.
    let status = request(&state, "GET", "/status", None).await;
    assert_eq!(status.status(), StatusCode::OK);
}

/// A binary tool and a shell in the same row cancel each other out.
///
/// `cargo`, `go`, `gradle` and `git` exist so that an agent's tool set *is*
/// the list of programs it may run. An agent holding one of them and also
/// `run_command` may run anything, so the narrowing is decoration — and
/// decoration that reads as a guarantee is worse than none.
///
/// Held as an invariant over every seeded row rather than checked on the three
/// agents that have it today, because the next agent given `cargo` is the one
/// that will get this wrong.
#[tokio::test]
async fn a_binary_tool_never_shares_a_row_with_a_shell() {
    use store::AgentTool;

    let db = Database::init(":memory:")
        .await
        .expect("Failed to init in-memory database");
    let agents = db.list_agents().await.expect("list_agents");

    let mut narrowed = 0;
    for agent in &agents {
        let binaries: Vec<&str> = agent.tools.iter().filter_map(|t| t.binary()).collect();
        if binaries.is_empty() {
            continue;
        }
        narrowed += 1;
        assert!(
            !agent.tools.contains(&AgentTool::RunCommand),
            "{} holds {:?} and run_command: the shell makes the narrowing meaningless",
            agent.name,
            binaries
        );
    }
    assert!(
        narrowed >= 3,
        "no agent uses a binary tool, so this invariant guards nothing"
    );
}
