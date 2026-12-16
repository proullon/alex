//! A client for alexd's HTTP API.
//!
//! One place for the base URL, the bearer token and the request bodies. The
//! CLI, the TUI and moulinette each used to carry their own: three token
//! loaders, three sets of request structs, and a base URL written out in full
//! at some twenty call sites.

pub mod auth;
mod error;
pub mod sse;

use anyhow::{Context, Result};
use serde::Serialize;
use serde::de::DeserializeOwned;

pub use error::HttpError;

/// Where alexd listens when `ALEX_URL` says nothing else.
pub const DEFAULT_URL: &str = "http://127.0.0.1:8080";

/// The daemon's URL: `ALEX_URL`, falling back to [`DEFAULT_URL`].
pub fn url_from_env() -> String {
    std::env::var("ALEX_URL")
        .ok()
        .map(|u| u.trim().to_string())
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| DEFAULT_URL.to_string())
}

#[derive(Clone)]
pub struct Client {
    base_url: String,
    http: reqwest::Client,
}

impl Client {
    /// A client for the daemon at `base_url`, on the shared HTTP client.
    pub fn new(base_url: &str) -> Self {
        Self::with_http(base_url, auth::client())
    }

    /// A client for the daemon `ALEX_URL` names.
    pub fn from_env() -> Self {
        Self::new(&url_from_env())
    }

    /// A client on an HTTP client of the caller's, for one that needs its own
    /// timeout. Build it from [`auth::builder`] or it will not authenticate.
    pub fn with_http(base_url: &str, http: reqwest::Client) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            http,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base_url)
    }

    /// Send, and turn anything but a success into an [`HttpError`].
    async fn send(
        &self,
        request: reqwest::RequestBuilder,
        what: impl Into<String>,
    ) -> Result<reqwest::Response> {
        let what = what.into();
        let response = request.send().await.with_context(|| what.clone())?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let body = response.text().await.unwrap_or_default();
        Err(HttpError {
            request: what,
            status,
            body,
        }
        .into())
    }

    async fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        let what = format!("GET {path}");
        let response = self.send(self.http.get(self.url(path)), &what).await?;
        response
            .json()
            .await
            .with_context(|| format!("parsing {what}"))
    }

    async fn post<B: Serialize + ?Sized, T: DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<T> {
        let what = format!("POST {path}");
        let request = self.http.post(self.url(path)).json(body);
        let response = self.send(request, &what).await?;
        response
            .json()
            .await
            .with_context(|| format!("parsing {what}"))
    }

    async fn patch<B: Serialize + ?Sized, T: DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<T> {
        let what = format!("PATCH {path}");
        let request = self.http.patch(self.url(path)).json(body);
        let response = self.send(request, &what).await?;
        response
            .json()
            .await
            .with_context(|| format!("parsing {what}"))
    }

    /// A request whose answer carries nothing the caller needs.
    async fn call(&self, method: reqwest::Method, path: &str) -> Result<()> {
        let what = format!("{method} {path}");
        self.send(self.http.request(method, self.url(path)), what)
            .await?;
        Ok(())
    }

    // -- daemon --------------------------------------------------------------

    /// `GET /status`, as the daemon wrote it.
    pub async fn status_text(&self) -> Result<String> {
        let response = self
            .send(self.http.get(self.url("/status")), "GET /status")
            .await?;
        response.text().await.context("reading GET /status")
    }

    pub async fn status(&self) -> Result<serde_json::Value> {
        self.get("/status").await
    }

    /// The daemon's version, or `None` when it cannot be read.
    ///
    /// `None` is deliberately not an answer: a caller comparing two versions
    /// must not read a failed request as evidence that they differ.
    pub async fn version(&self) -> Option<String> {
        self.status()
            .await
            .ok()?
            .get("version")?
            .as_str()
            .map(str::to_owned)
    }

    pub async fn update_config(&self, update: &api::UpdateConfigRequest) -> Result<()> {
        let _: serde_json::Value = self.patch("/config", update).await?;
        Ok(())
    }

    /// The inference endpoints and their state, as the pool reports them.
    pub async fn ollama_endpoints(&self) -> Result<Vec<serde_json::Value>> {
        self.get("/ollama/endpoints").await
    }

    pub async fn set_ollama_endpoint_enabled(&self, name: &str, enabled: bool) -> Result<()> {
        let path = format!("/ollama/endpoints/{}", name.replace('/', "%2F"));
        let _: serde_json::Value = self
            .patch(&path, &api::OllamaEndpointUpdate { enabled })
            .await?;
        Ok(())
    }

    /// One prompt in, one answer out, nothing persisted.
    pub async fn infer(&self, request: &api::InferRequest) -> Result<api::InferResponse> {
        self.post("/infer", request).await
    }

    // -- conversations -------------------------------------------------------

    pub async fn list_conversations(&self) -> Result<Vec<api::Conversation>> {
        self.get("/conversations").await
    }

    pub async fn create_conversation(
        &self,
        request: &api::CreateConversationRequest,
    ) -> Result<api::Conversation> {
        self.post("/conversations", request).await
    }

    pub async fn update_conversation(
        &self,
        id: i64,
        update: &api::UpdateConversationRequest,
    ) -> Result<()> {
        let _: serde_json::Value = self.patch(&format!("/conversations/{id}"), update).await?;
        Ok(())
    }

    pub async fn delete_conversation(&self, id: i64) -> Result<()> {
        self.call(reqwest::Method::DELETE, &format!("/conversations/{id}"))
            .await
    }

    /// The ids of the agents taking part in a conversation.
    pub async fn conversation_agents(&self, id: i64) -> Result<Vec<i64>> {
        #[derive(serde::Deserialize)]
        struct Participants {
            agent_ids: Vec<i64>,
        }
        let body: Participants = self.get(&format!("/conversations/{id}/agents")).await?;
        Ok(body.agent_ids)
    }

    /// Replace a conversation's whole participant list.
    pub async fn set_conversation_agents(&self, id: i64, agent_ids: &[i64]) -> Result<()> {
        let path = format!("/conversations/{id}/agents");
        let request = self
            .http
            .put(self.url(&path))
            .json(&api::SetConversationAgentsRequest {
                agent_ids: agent_ids.to_vec(),
            });
        self.send(request, format!("PUT {path}")).await?;
        Ok(())
    }

    /// The last `limit` messages, of one conversation or of the default one.
    pub async fn history(
        &self,
        conversation_id: Option<i64>,
        limit: i64,
    ) -> Result<Vec<api::Message>> {
        let mut path = format!("/history?limit={limit}");
        if let Some(id) = conversation_id {
            path.push_str(&format!("&conversation_id={id}"));
        }
        self.get(&path).await
    }

    /// Store a message and return at once; the reply arrives on the events.
    pub async fn post_message(
        &self,
        conversation_id: i64,
        content: &str,
    ) -> Result<api::PostMessageResponse> {
        self.post(
            &format!("/conversations/{conversation_id}/messages"),
            &api::PostMessageRequest {
                content: content.to_string(),
            },
        )
        .await
    }

    /// Run a command in the conversation's container.
    pub async fn shell(
        &self,
        conversation_id: i64,
        request: &api::ShellRequest,
    ) -> Result<api::ShellResponse> {
        self.post(&format!("/conversations/{conversation_id}/shell"), request)
            .await
    }

    /// Send a message and wait for the turn it starts.
    pub async fn chat(&self, request: &api::ChatRequest) -> Result<api::ChatAnswer> {
        self.post("/chat", request).await
    }

    /// Send a message and hand every event of its turn to `on_data`, raw.
    ///
    /// Raw because a caller that records events wants the ones this build
    /// does not know as they were written; [`parse_event`] reads one.
    pub async fn chat_stream(
        &self,
        request: &api::ChatRequest,
        mut on_data: impl FnMut(&str),
    ) -> Result<()> {
        let response = self
            .send(
                self.http.post(self.url("/chat/stream")).json(request),
                "POST /chat/stream",
            )
            .await?;
        sse::for_each_data(response, |data| {
            on_data(data);
            std::ops::ControlFlow::Continue(())
        })
        .await
    }

    /// Open the event stream of a conversation. It ends when the conversation
    /// goes quiet; a watcher reconnects.
    pub async fn events(&self, conversation_id: i64) -> Result<reqwest::Response> {
        let path = format!("/conversations/{conversation_id}/events");
        self.send(self.http.get(self.url(&path)), format!("GET {path}"))
            .await
    }

    /// Ask the daemon to stop the turn running on this conversation.
    pub async fn cancel_turn(&self, conversation_id: i64) -> Result<()> {
        self.call(
            reqwest::Method::POST,
            &format!("/conversations/{conversation_id}/cancel"),
        )
        .await
    }

    /// The daemon's full record of the last attempts: every inference and
    /// every tool call. `None` rather than an error, because a trace is a
    /// diagnostic and only the most recent conversations keep one.
    pub async fn trace(&self, conversation_id: i64) -> Option<serde_json::Value> {
        self.get(&format!("/conversations/{conversation_id}/trace"))
            .await
            .ok()
    }

    pub async fn conversation_tasks(&self, id: i64) -> Result<Vec<api::ConversationTask>> {
        self.get(&format!("/conversations/{id}/tasks")).await
    }

    /// Act on a conversation's tasks with the `conversation_task` tool's own
    /// arguments, and get the tool's answer back.
    pub async fn conversation_task(
        &self,
        id: i64,
        arguments: &serde_json::Value,
    ) -> Result<serde_json::Value> {
        self.post(&format!("/conversations/{id}/tasks"), arguments)
            .await
    }

    // -- agents --------------------------------------------------------------

    pub async fn list_agents(&self) -> Result<Vec<api::Agent>> {
        self.get("/agents").await
    }

    pub async fn update_agent(
        &self,
        id: i64,
        update: &api::UpdateAgentRequest,
    ) -> Result<api::Agent> {
        self.patch(&format!("/agents/{id}"), update).await
    }

    /// Start the conversation's container now rather than on first use.
    pub async fn agent_start(&self, conversation_id: i64) -> Result<()> {
        self.call(
            reqwest::Method::POST,
            &format!("/conversations/{conversation_id}/agent/start"),
        )
        .await
    }

    /// Stop the conversation's container.
    pub async fn agent_stop(&self, conversation_id: i64) -> Result<()> {
        #[derive(serde::Deserialize)]
        struct StopResponse {
            error: Option<String>,
        }
        let path = format!("/conversations/{conversation_id}/agent/stop");
        let what = format!("POST {path}");
        let response = self.send(self.http.post(self.url(&path)), &what).await?;
        let stop: StopResponse = response
            .json()
            .await
            .with_context(|| format!("parsing {what}"))?;
        if let Some(error) = stop.error {
            anyhow::bail!("agent stop error: {error}");
        }
        Ok(())
    }

    pub async fn agent_exec(
        &self,
        conversation_id: i64,
        request: &api::AgentExecRequest,
    ) -> Result<api::ExecResult> {
        self.post(
            &format!("/conversations/{conversation_id}/agent/exec"),
            request,
        )
        .await
    }
}

/// Read one event payload. An event this build does not know is
/// [`api::ChatStreamEvent::Unknown`], not an error.
pub fn parse_event(data: &str) -> serde_json::Result<api::ChatStreamEvent> {
    serde_json::from_str(data)
}

/// The agent called `name`, ignoring case, the way a person types it.
pub fn agent_named<'a>(agents: &'a [api::Agent], name: &str) -> Option<&'a api::Agent> {
    agents.iter().find(|a| a.name.eq_ignore_ascii_case(name))
}
