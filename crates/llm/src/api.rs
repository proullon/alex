use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::{
    ChatMessage, LlmResponse, LlmTiming, Model, Tool, ToolCall, estimate_chat_prompt_tokens,
};

const MAX_RETRIES: u32 = 2; // up to 3 total attempts
const RETRY_DELAY_SECS: u64 = 2;
/// How long a chat request may take, end to end.
///
/// 35 seconds from 2026-09-22 to 0.35.34, and that cut healthy calls. Every
/// request is `stream: false`, so nothing arrives until generation is over,
/// and `num_predict` is 2048: at desktop's 39 to 48 tokens/s a reply that uses
/// its budget needs 43 to 52 seconds of decode alone. Over the runs of
/// 2026-10-15 and 10-16, 72 calls were cut at 35.00 s -- `command` writing a
/// specification in one `write_file`, retried and cut again seven times -- and
/// all seven exercises they landed in failed.
///
/// 120 is 2048 tokens at 20 tokens/s, the slowest rate the pool has measured
/// on a model that is on the GPU, plus the prompt. A model that spilled to
/// CPU is still caught, by the pool on its decode rate rather than here on
/// wall clock (`SHADOW_BAN_TOKENS_PER_SECOND`).
const CHAT_HTTP_TIMEOUT_SECS: u64 = 120;

/// How long Ollama may take to accept the connection.
///
/// The fast failure the 35-second total used to give, kept where it is not
/// also a ceiling on honest work: a server that does not even accept a
/// connection in 35 seconds is wedged. One that accepts and then stalls
/// mid-generation is only caught at the total -- catching that sooner needs a
/// streamed response and a gap between tokens, which these requests are not.
const CHAT_CONNECT_TIMEOUT_SECS: u64 = 35;

fn build_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(CHAT_HTTP_TIMEOUT_SECS))
        .connect_timeout(Duration::from_secs(CHAT_CONNECT_TIMEOUT_SECS))
        .build()
        .context("failed to build HTTP client")
}

#[derive(Deserialize)]
struct TagsResponse {
    models: Vec<TagModel>,
}

#[derive(Deserialize)]
struct TagModel {
    name: String,
    size: u64,
}

#[derive(Serialize)]
struct PullRequest {
    name: String,
    stream: bool,
}

#[derive(Deserialize)]
struct PullResponse {
    status: String,
}

#[derive(Serialize, Clone, Debug)]
pub struct ChatOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_gpu: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_predict: Option<u32>,
}

/// Runtime model placement reported by Ollama's `/api/ps` endpoint.
#[derive(Clone, Debug, Deserialize)]
pub struct RunningModel {
    pub name: String,
    #[serde(default)]
    pub size_vram: u64,
    /// The window the model is currently loaded with.
    ///
    /// Ollama sizes the KV cache when it loads, so a model resident at 8192 is
    /// not the same allocation as the same model at 16384: asking for the
    /// other window reloads it. Reported by `/api/ps` since it started
    /// carrying `context_length`; absent on an older server, where the best
    /// available answer is "unknown" rather than a guess.
    #[serde(default)]
    pub context_length: Option<u32>,
}

#[derive(Deserialize)]
struct PsResponse {
    #[serde(default)]
    models: Vec<RunningModel>,
}

/// List models currently loaded in memory by an Ollama instance.
pub async fn running_models(base_url: &str) -> Result<Vec<RunningModel>> {
    let url = format!("{}/api/ps", base_url);
    let client = build_client()?;
    let resp = client
        .get(&url)
        .send()
        .await
        .context("failed to reach Ollama /api/ps")?;
    if !resp.status().is_success() {
        bail!("Ollama /api/ps returned status {}", resp.status());
    }
    Ok(resp.json::<PsResponse>().await?.models)
}

#[derive(Serialize, Clone)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<ChatOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<bool>,
}

/// Refuse an oversized request before it reaches Ollama.  Sending a prompt
/// larger than `num_ctx` makes backend behaviour model/endpoint dependent and
/// can silently discard the beginning of the conversation.
fn check_context_budget(
    model: &str,
    messages: &[ChatMessage],
    tools: Option<&[Tool]>,
    num_ctx: u32,
) -> Result<()> {
    if num_ctx == 0 {
        return Ok(());
    }
    let prompt_tokens = estimate_chat_prompt_tokens(messages, tools);
    if prompt_tokens > num_ctx {
        warn!(
            model,
            prompt_tokens, num_ctx, "LLM context exceeds num_ctx; refusing request"
        );
        bail!("context exceeds num_ctx: estimated {prompt_tokens} tokens > {num_ctx}");
    }
    Ok(())
}

#[derive(Deserialize)]
struct ChatResponse {
    message: ChatResponseMessage,
    #[serde(default)]
    total_duration: u64,
    #[serde(default)]
    load_duration: u64,
    #[serde(default)]
    prompt_eval_count: u32,
    #[serde(default)]
    prompt_eval_duration: u64,
    #[serde(default)]
    eval_count: u32,
    #[serde(default)]
    eval_duration: u64,
    /// Why generation stopped: "stop" at the end of a reply, "length" when it
    /// hit `num_predict`.
    ///
    /// Absent on a backend that does not send it, which reads as "not
    /// truncated". That is the safe default in this direction: a missed
    /// truncation costs a malformed tool call and a whole rejected turn, a
    /// spurious retry costs one call.
    #[serde(default)]
    done_reason: String,
}

impl ChatResponse {
    /// `num_ctx` and `endpoint` are passed in rather than parsed: Ollama echoes
    /// back neither the options it was given nor which worker it is, and the
    /// caller is the only party that knows. Taking them as arguments makes
    /// every return path state them.
    /// `num_predict` is the ceiling this call was given, or `0` when it had
    /// none. It is the second half of the truncation test: see `truncated`.
    fn timing(&self, num_ctx: u32, endpoint: &str, num_predict: u32) -> LlmTiming {
        LlmTiming {
            // Filled by the pool once the permit is in hand; nothing here can
            // know how long the caller waited for it.
            queue_ns: 0,
            // Through the registry, not raw: the caller may hand us a base_url
            // because whatever it was could not supply the configured name,
            // and the TUI prints this field. A line reading "finished on
            // 127.0.0.1" names desktop's URL rather than desktop, and is how this
            // bug was caught again after the metrics had stopped showing it.
            endpoint: crate::metrics::resolve_endpoint(endpoint),
            total_duration_ns: self.total_duration,
            load_duration_ns: self.load_duration,
            prompt_eval_count: self.prompt_eval_count,
            prompt_eval_duration_ns: self.prompt_eval_duration,
            eval_count: self.eval_count,
            eval_duration_ns: self.eval_duration,
            num_ctx,
            // Two signals, because one of them is optional.
            //
            // `done_reason` is what Ollama says, and a backend that does not
            // send it reads as "finished" -- which is the safe default only
            // for a reply that really did finish. A reply whose `eval_count`
            // reached the ceiling it was given did not: the model was still
            // writing when it was cut, whatever the response says about why it
            // stopped.
            //
            // This is the case that mattered on 2026-09-29. The pool halves
            // `num_predict` to 512 when it cannot serve a request, a tool call
            // carrying a file does not fit in 512, and the cut JSON parsed to
            // nothing -- five turns in a row produced neither text nor a tool
            // call, and none of them were marked truncated, so none were
            // retried. `eval_count == num_predict` catches exactly that, and
            // costs one extra call when it is wrong.
            truncated: self.done_reason == "length"
                || (num_predict > 0 && self.eval_count >= num_predict),
        }
    }
}

#[derive(Deserialize)]
struct ChatResponseMessage {
    #[serde(default)]
    content: String,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
}

/// List models available in the Ollama instance.
pub async fn list_models(base_url: &str) -> Result<Vec<Model>> {
    let url = format!("{}/api/tags", base_url);
    debug!("listing models from {}", url);

    let client = build_client()?;
    let resp = client
        .get(&url)
        .send()
        .await
        .context("failed to reach Ollama API")?;

    if !resp.status().is_success() {
        bail!("Ollama /api/tags returned status {}", resp.status());
    }

    let tags: TagsResponse = resp
        .json()
        .await
        .context("failed to parse /api/tags response")?;

    Ok(tags
        .models
        .into_iter()
        .map(|m| Model {
            name: m.name,
            size: m.size,
        })
        .collect())
}

/// Pull a model into the Ollama instance.
pub async fn pull_model(base_url: &str, model: &str) -> Result<()> {
    let _t = crate::metrics::PullTimer::start();
    let url = format!("{}/api/pull", base_url);
    debug!("pulling model {} from {}", model, url);

    let client = build_client()?;
    let resp = client
        .post(&url)
        .json(&PullRequest {
            name: model.to_string(),
            stream: false,
        })
        .send()
        .await
        .context("failed to reach Ollama API")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("Ollama /api/pull returned status {}: {}", status, body);
    }

    let pull_resp: PullResponse = resp
        .json()
        .await
        .context("failed to parse /api/pull response")?;
    debug!("pull status: {}", pull_resp.status);

    Ok(())
}

/// One INFO line per inference, carrying everything needed to replay it.
///
/// **Before the call, not after.** The agent loops already dump their context,
/// but they do it once the response is back, from `timing.prompt_eval_count` —
/// so a call that is rejected, times out, or dies on an oversized prompt
/// leaves no trace of what was sent, which is exactly the case a compaction
/// test set is made of. Here it is written before the request leaves.
///
/// **Here rather than in the loops**, because every inference passes through
/// this layer: the gate, the planner, verification, synthesis and the retries,
/// none of which the loop-side dumps cover.
///
/// `tools` is included and is not incidental: tool definitions were measured
/// at ~2100 tokens of a ~4500-token prompt, so a fixture built from the
/// messages alone understates the real prompt by half and would exercise the
/// compactor on a case that never happens.
///
/// One line, one JSON object, so `journalctl -o cat | grep 'llm context'`
/// yields a file of records. It is verbose by construction — that is what it
/// is for — and the volume is the price of being able to replay a failure.
/// Identifies this daemon process inside the corpus file.
///
/// `seq` restarts at zero on every start while the file does not: the first
/// two runs of 2026-09-25 put 663 colliding sequence numbers in one corpus.
/// `(run, seq)` is the key; `seq` alone never was.
fn run_id() -> &'static str {
    static RUN: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    RUN.get_or_init(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        format!("{}-{:x}", std::process::id(), nanos)
    })
}

/// Pair the window that was asked for with the one that was needed.
///
/// `num_ctx` is known before the call and `prompt_eval_count` only after, and
/// until now they never met in one record — which left the corpus unable to
/// answer whether a tier was over-provisioned. Estimating the prompt from its
/// characters does not substitute: chars/4 came out 12% low at the median and
/// 31% low at the maximum against this very counter on 2026-09-25.
fn log_inference_measurement(seq: u64, model: &str, num_ctx: u32, prompt_eval_count: u32) {
    let payload = serde_json::json!({
        "kind": "measurement",
        "run": run_id(),
        "seq": seq,
        "model": model,
        "num_ctx": num_ctx,
        "prompt_tokens": prompt_eval_count,
    });
    append_context_record(&serde_json::to_string(&payload).unwrap_or_default());
}

fn log_inference_context(
    model: &str,
    base_url: &str,
    endpoint_name: Option<&str>,
    messages: &[ChatMessage],
    tools: Option<&Vec<Tool>>,
    options: Option<&ChatOptions>,
) -> u64 {
    let seq = crate::metrics::next_call_seq();
    let agent = crate::metrics::current_agent();
    let conversation = crate::metrics::current_conversation();
    let payload = serde_json::json!({
        "kind": "context",
        "run": run_id(),
        "seq": seq,
        "ts_ms": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0),
        "agent": agent,
        "conversation": conversation,
        "model": model,
        "endpoint": endpoint_name.unwrap_or(base_url),
        "num_ctx": options.and_then(|o| o.num_ctx),
        "num_predict": options.and_then(|o| o.num_predict),
        "message_count": messages.len(),
        "tool_count": tools.map(|t| t.len()).unwrap_or(0),
        "messages": messages,
        "tools": tools,
    });
    let line = serde_json::to_string(&payload).unwrap_or_default();

    // The journal gets the shape, the file gets the payload. journald caps a
    // message at LineMax (48K by default) and silently truncates past it,
    // which on 2026-09-25 cost the 13 largest contexts of a 1535-record
    // harvest — the only ones big enough to be worth compacting. Routing the
    // payload through `info!` would keep losing exactly the cases the corpus
    // exists to capture.
    info!(
        seq,
        %agent,
        conversation,
        model,
        message_count = messages.len(),
        num_ctx = options.and_then(|o| o.num_ctx),
        "llm context"
    );
    append_context_record(&line);
    seq
}

/// Append one JSON record to the context corpus.
///
/// Opened once and kept open: this fires before every inference, and a run
/// writes thousands of records. A failure here must never disturb an
/// inference, so the error is reported once and then the sink goes quiet
/// rather than logging per call.
fn append_context_record(line: &str) {
    use std::io::Write;
    static SINK: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> =
        std::sync::OnceLock::new();
    let sink = SINK.get_or_init(|| {
        let path = std::env::var("ALEX_CONTEXT_LOG")
            .unwrap_or_else(|_| "/var/lib/alex/contexts.jsonl".to_string());
        match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            Ok(f) => {
                tracing::info!("context corpus at {}", path);
                Some(std::sync::Mutex::new(f))
            }
            Err(e) => {
                tracing::warn!("context corpus disabled, cannot open {}: {}", path, e);
                None
            }
        }
    });
    if let Some(m) = sink
        && let Ok(mut f) = m.lock()
    {
        let _ = writeln!(f, "{}", line);
    }
}

/// Send a chat completion request (non-streaming) with retry on transient failures.
pub async fn chat(
    base_url: &str,
    model: &str,
    messages: Vec<ChatMessage>,
    options: Option<ChatOptions>,
    think: Option<bool>,
) -> Result<(String, LlmTiming)> {
    chat_with_endpoint_name(base_url, model, messages, options, think, None).await
}

/// Pool variant which supplies the stable configured endpoint/GPU name for metrics.
pub async fn chat_with_endpoint_name(
    base_url: &str,
    model: &str,
    messages: Vec<ChatMessage>,
    options: Option<ChatOptions>,
    think: Option<bool>,
    endpoint_name: Option<&str>,
) -> Result<(String, LlmTiming)> {
    let _t = crate::metrics::LlmTimer::start_with_endpoint(
        model,
        base_url,
        endpoint_name,
        options.as_ref().and_then(|o| o.num_ctx).unwrap_or(0),
        options.as_ref().and_then(|o| o.num_predict).unwrap_or(0),
    );
    let ctx_seq = log_inference_context(
        model,
        base_url,
        endpoint_name,
        &messages,
        None,
        options.as_ref(),
    );
    let url = format!("{}/api/chat", base_url);
    debug!("sending chat request to {} with model {}", url, model);

    let num_ctx = options.as_ref().and_then(|o| o.num_ctx).unwrap_or(0);
    let num_predict = options.as_ref().and_then(|o| o.num_predict).unwrap_or(0);
    check_context_budget(model, &messages, None, num_ctx)?;
    let client = build_client()?;
    let body = ChatRequest {
        model: model.to_string(),
        messages,
        stream: false,
        tools: None,
        options,
        think,
    };

    let request_body_size = serde_json::to_string(&body).map_or(0, |s| s.len());

    let mut last_err = None;
    for attempt in 0..=MAX_RETRIES {
        let result = client.post(&url).json(&body).send().await;

        let resp = match result {
            Ok(r) => r,
            Err(e) => {
                last_err = Some(format!("failed to reach Ollama API: {e}"));
                if attempt < MAX_RETRIES {
                    warn!(attempt = attempt + 1, error = %e, "chat request failed, retrying");
                    tokio::time::sleep(Duration::from_secs(RETRY_DELAY_SECS)).await;
                }
                continue;
            }
        };

        if resp.status() == reqwest::StatusCode::INTERNAL_SERVER_ERROR {
            let body_text = resp.text().await.unwrap_or_default();
            warn!(attempt = attempt + 1, request_body_size, error = %body_text, "chat got HTTP 500");
            last_err = Some(format!("Ollama /api/chat returned status 500: {body_text}"));
            if attempt < MAX_RETRIES {
                tokio::time::sleep(Duration::from_secs(RETRY_DELAY_SECS)).await;
            }
            continue;
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let body_text = resp.text().await.unwrap_or_default();
            bail!("Ollama /api/chat returned status {}: {}", status, body_text);
        }

        let chat_resp: ChatResponse = resp
            .json()
            .await
            .context("failed to parse /api/chat response")?;

        let timing = chat_resp.timing(num_ctx, endpoint_name.unwrap_or(base_url), num_predict);
        crate::metrics::record_window(model, num_ctx, timing.prompt_eval_count);
        log_inference_measurement(ctx_seq, model, num_ctx, timing.prompt_eval_count);
        crate::metrics::record_chat_timing(
            model,
            endpoint_name.or(Some(base_url)),
            timing.total_ms(),
            timing.eval_ms(),
            timing.tokens_per_second(),
        );
        crate::metrics::record_model_load(
            model,
            endpoint_name.or(Some(base_url)),
            timing.load_duration_ns,
            timing.total_duration_ns,
        );
        crate::metrics::record_completion_tokens(
            model,
            endpoint_name.or(Some(base_url)),
            timing.eval_count,
        );
        crate::metrics::record_completion_at_predict(
            model,
            endpoint_name.or(Some(base_url)),
            num_predict,
            timing.eval_count,
        );
        info!(
            model,
            prompt_tokens = timing.prompt_eval_count,
            eval_count = timing.eval_count,
            output_len = chat_resp.message.content.len(),
            total_ms = format!("{:.1}", timing.total_ms()),
            eval_ms = format!("{:.1}", timing.eval_ms()),
            tokens_per_sec = format!("{:.1}", timing.tokens_per_second()),
            "chat timing"
        );

        return Ok((chat_resp.message.content, timing));
    }

    bail!(
        "{}",
        last_err.unwrap_or_else(|| "chat request failed".to_string())
    )
}

/// Send a chat completion request with optional tools, returning LlmResponse.
/// Retries on transient failures (network errors, HTTP 500).
pub async fn chat_with_tools(
    base_url: &str,
    model: &str,
    messages: Vec<ChatMessage>,
    tools: Option<Vec<Tool>>,
    options: Option<ChatOptions>,
) -> Result<(LlmResponse, LlmTiming)> {
    chat_with_tools_with_endpoint_name(base_url, model, messages, tools, options, None).await
}

/// Pool variant which supplies the stable configured endpoint/GPU name for metrics.
pub async fn chat_with_tools_with_endpoint_name(
    base_url: &str,
    model: &str,
    messages: Vec<ChatMessage>,
    tools: Option<Vec<Tool>>,
    options: Option<ChatOptions>,
    endpoint_name: Option<&str>,
) -> Result<(LlmResponse, LlmTiming)> {
    // Covers the retries too: a call that spent 40s failing and retrying spent
    // 40s, and that is what a wall-clock budget has to account for.
    let _t = crate::metrics::LlmTimer::start_with_endpoint(
        model,
        base_url,
        endpoint_name,
        options.as_ref().and_then(|o| o.num_ctx).unwrap_or(0),
        options.as_ref().and_then(|o| o.num_predict).unwrap_or(0),
    );
    let ctx_seq = log_inference_context(
        model,
        base_url,
        endpoint_name,
        &messages,
        tools.as_ref(),
        options.as_ref(),
    );
    let url = format!("{}/api/chat", base_url);
    debug!(
        "sending chat request (with tools) to {} with model {}",
        url, model
    );

    let num_ctx = options.as_ref().and_then(|o| o.num_ctx).unwrap_or(0);
    let num_predict = options.as_ref().and_then(|o| o.num_predict).unwrap_or(0);
    check_context_budget(model, &messages, tools.as_deref(), num_ctx)?;
    let client = build_client()?;
    let body = ChatRequest {
        model: model.to_string(),
        messages: messages.clone(),
        stream: false,
        tools,
        options: options.clone(),
        think: Some(false),
    };

    let request_body_json = serde_json::to_string(&body).unwrap_or_default();
    let request_body_size = request_body_json.len();

    let mut last_err = None;
    for attempt in 0..=MAX_RETRIES {
        let result = client.post(&url).json(&body).send().await;

        let resp = match result {
            Ok(r) => r,
            Err(e) => {
                last_err = Some(format!("failed to reach Ollama API: {e}"));
                if attempt < MAX_RETRIES {
                    warn!(attempt = attempt + 1, error = %e, "chat_with_tools request failed, retrying");
                    tokio::time::sleep(Duration::from_secs(RETRY_DELAY_SECS)).await;
                }
                continue;
            }
        };

        if resp.status() == reqwest::StatusCode::INTERNAL_SERVER_ERROR {
            let body_text = resp.text().await.unwrap_or_default();
            warn!(attempt = attempt + 1, request_body_size, request_body = %request_body_json, error = %body_text, "chat_with_tools got HTTP 500");

            // JSON parse failure means the model produced malformed tool-call JSON.
            //
            // It is a sampling accident, not a property of the request: the
            // exact body that 500'd on 2026-10-04 07:10 (eclaireur, 11 KB)
            // replayed by hand answered 200 with a well-formed call. So the
            // first thing to do is ask again *with* the tools. Falling
            // straight back to a no-tools call, as this did until 0.26.86,
            // handed the model the same task with no way to act, and what it
            // did with that was write its tool calls as prose --
            // `web_search query="..."` in the reply, or answer from memory.
            // Measured over 24 h: 298 of 7697 tool calls, 3.9%; the web agent
            // alone, 6 of about 20.
            if body_text.contains("failed to parse JSON") && attempt < MAX_RETRIES {
                crate::metrics::record_malformed_tool_call(model, "retried");
                warn!(
                    attempt = attempt + 1,
                    model,
                    "chat_with_tools: malformed tool call from the model, retrying with tools"
                );
                continue;
            }
            // Out of retries: capture what the model actually generated, in
            // streaming mode, then fall back to a no-tools call for the reply.
            if body_text.contains("failed to parse JSON") {
                crate::metrics::record_malformed_tool_call(model, "fallback");
                // Streaming retry: capture what the model actually generated
                let mut stream_body = body.clone();
                stream_body.stream = true;
                if let Ok(stream_resp) = client.post(&url).json(&stream_body).send().await
                    && let Ok(raw) = stream_resp.text().await
                {
                    let mut raw_output = String::new();
                    for line in raw.lines() {
                        if let Ok(chunk) = serde_json::from_str::<serde_json::Value>(line)
                            && let Some(content) =
                                chunk.pointer("/message/content").and_then(|v| v.as_str())
                        {
                            raw_output.push_str(content);
                        }
                    }
                    warn!(model, raw_output_len = raw_output.len(), raw_output = %raw_output, "chat_with_tools: raw model output that failed JSON parsing");
                }

                let (fallback, timing) =
                    chat(base_url, model, messages, options, Some(false)).await?;
                warn!(model, fallback_len = fallback.len(), fallback = %fallback, "chat_with_tools: JSON parse failure, fell back to no-tools call");
                return Ok((LlmResponse::Text(fallback), timing));
            }

            last_err = Some(format!("Ollama /api/chat returned status 500: {body_text}"));
            if attempt < MAX_RETRIES {
                tokio::time::sleep(Duration::from_secs(RETRY_DELAY_SECS)).await;
            }
            continue;
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let body_text = resp.text().await.unwrap_or_default();

            // If the model doesn't support tools, retry without them
            if status == reqwest::StatusCode::BAD_REQUEST
                && body_text.contains("does not support tools")
            {
                warn!(
                    model,
                    "model does not support tools, retrying without tools"
                );
                let (fallback, timing) =
                    chat(base_url, model, messages, options, Some(false)).await?;
                return Ok((LlmResponse::Text(fallback), timing));
            }

            bail!("Ollama /api/chat returned status {}: {}", status, body_text);
        }

        let chat_resp: ChatResponse = resp
            .json()
            .await
            .context("failed to parse /api/chat response")?;

        let timing = chat_resp.timing(num_ctx, endpoint_name.unwrap_or(base_url), num_predict);
        crate::metrics::record_window(model, num_ctx, timing.prompt_eval_count);
        log_inference_measurement(ctx_seq, model, num_ctx, timing.prompt_eval_count);
        crate::metrics::record_chat_timing(
            model,
            endpoint_name.or(Some(base_url)),
            timing.total_ms(),
            timing.eval_ms(),
            timing.tokens_per_second(),
        );
        crate::metrics::record_model_load(
            model,
            endpoint_name.or(Some(base_url)),
            timing.load_duration_ns,
            timing.total_duration_ns,
        );
        crate::metrics::record_completion_tokens(
            model,
            endpoint_name.or(Some(base_url)),
            timing.eval_count,
        );
        crate::metrics::record_completion_at_predict(
            model,
            endpoint_name.or(Some(base_url)),
            num_predict,
            timing.eval_count,
        );
        info!(
            model,
            prompt_tokens = timing.prompt_eval_count,
            eval_count = timing.eval_count,
            output_len = chat_resp.message.content.len(),
            total_ms = format!("{:.1}", timing.total_ms()),
            eval_ms = format!("{:.1}", timing.eval_ms()),
            tokens_per_sec = format!("{:.1}", timing.tokens_per_second()),
            "chat_with_tools timing"
        );

        // If the response contains tool calls, return them
        if let Some(tool_calls) = chat_resp.message.tool_calls
            && !tool_calls.is_empty()
        {
            return Ok((LlmResponse::ToolCalls(tool_calls), timing));
        }

        return Ok((LlmResponse::Text(chat_resp.message.content), timing));
    }

    bail!(
        "{}",
        last_err.unwrap_or_else(|| "chat_with_tools request failed".to_string())
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_budget_accepts_prompt_inside_window() {
        let messages = vec![ChatMessage::new("user", "hello")];
        assert!(check_context_budget("test", &messages, None, 4096).is_ok());
    }

    #[test]
    fn context_budget_rejects_prompt_outside_window() {
        let messages = vec![ChatMessage::new("user", &"x".repeat(20_000))];
        let error = check_context_budget("test", &messages, None, 1024).unwrap_err();
        assert!(error.to_string().contains("context exceeds num_ctx"));
    }

    #[test]
    fn test_chat_request_serialization() {
        let req = ChatRequest {
            model: "llama3".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hello".to_string(),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            tools: None,
            options: None,
            think: None,
        };

        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["model"], "llama3");
        assert_eq!(json["stream"], false);
        assert_eq!(json["messages"][0]["role"], "user");
        assert_eq!(json["messages"][0]["content"], "hello");
        // tools, options, and think fields should be absent when None
        assert!(json.get("tools").is_none());
        assert!(json.get("options").is_none());
        assert!(json.get("think").is_none());
    }

    #[test]
    fn test_chat_request_with_options() {
        let req = ChatRequest {
            model: "qwen3:8b".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hello".to_string(),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            tools: None,
            options: Some(ChatOptions {
                num_ctx: Some(128_000),
                num_gpu: None,
                num_predict: None,
            }),
            think: None,
        };

        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["options"]["num_ctx"], 128_000);
        // num_gpu and num_predict should be absent when None
        assert!(json["options"].get("num_gpu").is_none());
        assert!(json["options"].get("num_predict").is_none());
    }

    #[test]
    fn test_chat_request_with_num_gpu() {
        let req = ChatRequest {
            model: "qwen3:0.6b".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hello".to_string(),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            tools: None,
            options: Some(ChatOptions {
                num_ctx: Some(32_768),
                num_gpu: Some(0),
                num_predict: None,
            }),
            think: None,
        };

        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["options"]["num_ctx"], 32_768);
        assert_eq!(json["options"]["num_gpu"], 0);
    }

    #[test]
    fn test_pull_request_serialization() {
        let req = PullRequest {
            name: "llama3:8b".to_string(),
            stream: false,
        };

        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["name"], "llama3:8b");
        assert_eq!(json["stream"], false);
    }

    #[test]
    fn test_tags_response_deserialization() {
        let json = serde_json::json!({
            "models": [
                {"name": "llama3:latest", "size": 4_000_000_000u64},
                {"name": "mistral:7b", "size": 3_500_000_000u64}
            ]
        });

        let resp: TagsResponse = serde_json::from_value(json).unwrap();
        assert_eq!(resp.models.len(), 2);
        assert_eq!(resp.models[0].name, "llama3:latest");
        assert_eq!(resp.models[1].size, 3_500_000_000);
    }

    #[test]
    fn test_chat_response_deserialization() {
        let json = serde_json::json!({
            "message": {
                "role": "assistant",
                "content": "Hello! How can I help you?"
            }
        });

        let resp: ChatResponse = serde_json::from_value(json).unwrap();
        assert_eq!(resp.message.content, "Hello! How can I help you?");
        assert!(resp.message.tool_calls.is_none());
    }

    #[test]
    fn test_chat_response_with_tool_calls() {
        let json = serde_json::json!({
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "run_command",
                        "arguments": {"command": "ls -la"}
                    }
                }]
            }
        });

        let resp: ChatResponse = serde_json::from_value(json).unwrap();
        let tool_calls = resp.message.tool_calls.unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "run_command");
    }

    /// A reply that reached its ceiling was cut, whatever it says about why.
    ///
    /// The case this exists for, observed on 2026-09-29: the pool had halved
    /// `num_predict` to 512 because it could not serve the request, the model
    /// was still writing a `write_file` call when it hit that, and the
    /// response carried no `done_reason` at all. Read only from the reason it
    /// looked like a finished reply, so nothing retried it -- and the cut JSON
    /// parsed to neither text nor a tool call. Five turns in a row did nothing.
    #[test]
    fn a_reply_that_reached_its_ceiling_is_truncated_even_unsaid() {
        let cut: ChatResponse = serde_json::from_value(serde_json::json!({
            "message": {"role": "assistant", "content": "{\"name\":\"write_file\",\"argum"},
            "eval_count": 512
        }))
        .unwrap();
        assert!(
            cut.timing(16_384, "tower", 512).truncated,
            "eval_count reaching the ceiling is a cut, whatever done_reason says"
        );

        // One token short is a reply that stopped on its own.
        let done: ChatResponse = serde_json::from_value(serde_json::json!({
            "message": {"role": "assistant", "content": "fini"},
            "eval_count": 511
        }))
        .unwrap();
        assert!(!done.timing(16_384, "tower", 512).truncated);

        // No ceiling given: the count cannot be compared to anything, so only
        // `done_reason` speaks. Without this guard every uncapped call whose
        // `eval_count` is non-zero would read as truncated and retry for ever.
        let uncapped: ChatResponse = serde_json::from_value(serde_json::json!({
            "message": {"role": "assistant", "content": "fini"},
            "eval_count": 4096
        }))
        .unwrap();
        assert!(!uncapped.timing(16_384, "tower", 0).truncated);
    }

    /// A reply Ollama cut at `num_predict` is marked truncated, and one that
    /// ended on its own is not.
    ///
    /// The absent case matters as much as the present one: a backend that
    /// sends no `done_reason` must read as "finished", because the retry path
    /// keyed on this would otherwise fire on every single call.
    #[test]
    fn a_length_stop_is_truncated_and_a_missing_reason_is_not() {
        let cut: ChatResponse = serde_json::from_value(serde_json::json!({
            "message": {"role": "assistant", "content": "fn main() { prin"},
            "done_reason": "length"
        }))
        .unwrap();
        assert!(cut.timing(8192, "tower", 0).truncated);

        let done: ChatResponse = serde_json::from_value(serde_json::json!({
            "message": {"role": "assistant", "content": "done"},
            "done_reason": "stop"
        }))
        .unwrap();
        assert!(!done.timing(8192, "tower", 0).truncated);

        let silent: ChatResponse = serde_json::from_value(serde_json::json!({
            "message": {"role": "assistant", "content": "done"}
        }))
        .unwrap();
        assert!(!silent.timing(8192, "tower", 0).truncated);
    }

    #[test]
    fn test_chat_response_timing() {
        let json = serde_json::json!({
            "message": {
                "role": "assistant",
                "content": "Hello!"
            },
            "total_duration": 3_244_000_000u64,
            "load_duration": 500_000_000u64,
            "prompt_eval_count": 42,
            "prompt_eval_duration": 800_000_000u64,
            "eval_count": 18,
            "eval_duration": 133_000_000u64
        });

        let resp: ChatResponse = serde_json::from_value(json).unwrap();
        let timing = resp.timing(16_384, "tower", 0);
        assert_eq!(
            timing.num_ctx, 16_384,
            "the requested window is carried, not parsed"
        );
        assert_eq!(timing.total_duration_ns, 3_244_000_000);
        assert_eq!(timing.load_duration_ns, 500_000_000);
        assert_eq!(timing.prompt_eval_count, 42);
        assert_eq!(timing.eval_count, 18);
        assert!((timing.total_ms() - 3244.0).abs() < 0.1);
        assert!((timing.eval_ms() - 133.0).abs() < 0.1);
        assert!((timing.tokens_per_second() - 135.3).abs() < 0.5);
    }

    #[test]
    fn test_chat_response_timing_defaults() {
        // Response without timing fields — all should default to 0
        let json = serde_json::json!({
            "message": {
                "role": "assistant",
                "content": "Hello!"
            }
        });

        let resp: ChatResponse = serde_json::from_value(json).unwrap();
        let timing = resp.timing(16_384, "tower", 0);
        assert_eq!(timing.total_duration_ns, 0);
        assert_eq!(timing.eval_count, 0);
        assert_eq!(timing.tokens_per_second(), 0.0);
    }
}
