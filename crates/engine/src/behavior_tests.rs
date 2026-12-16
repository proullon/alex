use crate::*;

struct ScriptedAgent {
    calls: Mutex<usize>,
}

impl LlmProvider for ScriptedAgent {
    async fn ensure_ready(&self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }
    async fn chat(
        &self,
        _: &str,
        _: Vec<llm::ChatMessage>,
        _: Option<u32>,
        _: Option<bool>,
    ) -> anyhow::Result<(String, LlmTiming)> {
        panic!("recovery must not call a model to invent a summary")
    }
    async fn chat_with_tools(
        &self,
        _: &str,
        messages: Vec<llm::ChatMessage>,
        _: Vec<Tool>,
        _: Option<u32>,
    ) -> anyhow::Result<(LlmResponse, LlmTiming)> {
        let mut count = self.calls.lock().unwrap();
        let response = match *count {
                0..=7 => LlmResponse::ToolCalls(vec![serde_json::from_value(serde_json::json!({
                    "function": {"name": "read_file", "arguments": {"path": "", "line_begin": *count + 1, "line_end": *count + 1}}
                })).unwrap()]),
                8 => {
                    assert!(messages.last().unwrap().content.contains("Exploration checkpoint:"));
                    LlmResponse::Text("The shared chat handler is the target. I need its signature.".into())
                }
                9 => {
                    assert!(messages.last().unwrap().content.contains("Continue from that checkpoint"));
                    LlmResponse::Text("Final response after checkpoint".into())
                }
                _ => panic!("unexpected extra inference"),
            };
        *count += 1;
        Ok((response, LlmTiming::default()))
    }
    fn context_window(&self, _: &str) -> u32 {
        65536
    }
}

async fn run_scripted_behavior(ceiling: usize) -> (String, Budget) {
    let backend = ScriptedAgent {
        calls: Mutex::new(0),
    };
    let mut config = store::Agent {
        id: 1,
        name: "scripted".into(),
        enabled: true,
        prompt: String::new(),
        model: Vec::new(),
        power_mode: "normal".into(),
        summary: String::new(),
        tools: vec![store::AgentTool::ReadFile],
        completion_rule: store::CompletionRule::Replied,
        created_at: String::new(),
        image: String::new(),
    };
    // Invalid read paths fail before container access; no Docker or model service needed.
    config.image.clear();
    let manager = AgentManager::new(None);
    let db = Database::init(":memory:").await.unwrap();
    let mut budget = Budget {
        llm_steps: 0,
        tool_calls: 0,
        task_llm_steps: 0,
        task_tool_calls: 0,
        max_llm_steps: ceiling,
        step_ceiling: ceiling,
        progress_seen: 0,
        refills: 0,
        cancellation: Arc::new(TurnCancellation::new()),
    };
    // The checked loop had no caller left once the planner went, and
    // `coding_agent_loop` was the planner's own entry point. What a scripted
    // behaviour test should exercise is the loop the daemon actually runs.
    let result = coding_agent_loop_continuing(
        &backend,
        &manager,
        &db,
        -992,
        "scripted",
        "Implement shell prompts",
        &config,
        &None,
        &mut budget,
        &mut AttemptEvidence::default(),
    )
    .await
    .unwrap();
    (result, budget)
}

#[tokio::test]
async fn both_agent_loops_treat_checkpoint_prose_as_intermediate() {
    {
        let (result, budget) = run_scripted_behavior(10).await;
        assert_eq!(result, "Final response after checkpoint");
        assert_eq!(budget.llm_steps, 10);
        assert_eq!(budget.tool_calls, 8);
    }
}

#[tokio::test]
async fn checkpoint_never_extends_budget_and_recovery_uses_recorded_results() {
    {
        let (result, budget) = run_scripted_behavior(9).await;
        // `AGENT_FAILED:` again, since 0.35.31. A spent budget no longer posts
        // a question to the planner -- running out is not one of the three
        // ways a turn ends, and turning it into a question bought a fresh
        // budget -- so a worker that runs out has failed, and the orchestrator
        // retries it once with this report.
        let report = result
            .strip_prefix("AGENT_FAILED:")
            .expect("a spent worker reports a failure");
        // Since 0.35.32: why it stopped first, then what it tried -- and not
        // the objective, which the retry supplies itself.
        assert!(report.starts_with("Stopped: "), "{report}");
        assert!(report.contains("Tried:"), "{report}");
        assert!(report.contains("Error: empty path"), "{report}");
        assert!(!report.contains("Implement shell prompts"), "{report}");
        assert_eq!(budget.llm_steps, 9);
        assert_eq!(budget.tool_calls, 8);
    }
}

struct CountingProvider {
    calls: std::sync::atomic::AtomicUsize,
}

impl LlmProvider for CountingProvider {
    async fn ensure_ready(&self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }

    async fn chat(
        &self,
        _: &str,
        _: Vec<llm::ChatMessage>,
        _: Option<u32>,
        _: Option<bool>,
    ) -> anyhow::Result<(String, LlmTiming)> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(("must not run".into(), LlmTiming::default()))
    }

    async fn chat_with_tools(
        &self,
        _: &str,
        _: Vec<llm::ChatMessage>,
        _: Vec<Tool>,
        _: Option<u32>,
    ) -> anyhow::Result<(LlmResponse, LlmTiming)> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok((
            LlmResponse::Text("must not run".into()),
            LlmTiming::default(),
        ))
    }

    fn context_window(&self, _: &str) -> u32 {
        8192
    }
}

#[tokio::test]
async fn a_cancelled_turn_starts_no_new_inference() {
    let provider = CountingProvider {
        calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let cancellation = Arc::new(TurnCancellation::new());
    cancellation.cancel();
    let mut budget = Budget::with_cancellation(cancellation);

    let (reply, timing) = simple_chat(
        &provider,
        "test",
        Vec::new(),
        "system",
        "user",
        -993,
        None,
        &mut budget,
    )
    .await;

    assert_eq!(reply, format!("Error: {TURN_CANCELLED_MESSAGE}"));
    assert!(timing.is_none());
    assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
}

struct FinishProvider {
    calls: std::sync::atomic::AtomicUsize,
}

impl LlmProvider for FinishProvider {
    async fn ensure_ready(&self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }

    async fn chat(
        &self,
        _: &str,
        _: Vec<llm::ChatMessage>,
        _: Option<u32>,
        _: Option<bool>,
    ) -> anyhow::Result<(String, LlmTiming)> {
        panic!("the coding loop must use the tool-capable endpoint")
    }

    async fn chat_with_tools(
        &self,
        _: &str,
        _: Vec<llm::ChatMessage>,
        _: Vec<Tool>,
        _: Option<u32>,
    ) -> anyhow::Result<(LlmResponse, LlmTiming)> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok((
            LlmResponse::ToolCalls(vec![ToolCall {
                id: None,
                function: llm::ToolCallFunction {
                    name: "finish_task".into(),
                    arguments: serde_json::json!({"summary": "target already written"}),
                },
            }]),
            LlmTiming::default(),
        ))
    }

    fn context_window(&self, _: &str) -> u32 {
        8192
    }
}

/// Ignored, not deleted: `finish_task` is withheld from every loop since
/// 2026-10-11 because it does not work, so the scripted agent here is refused
/// the only tool the test is about. What it asserts -- that a retry recognises
/// work the previous attempt already completed instead of redoing it -- is
/// still what we want, and this is the test that says so. It runs again the day
/// the withholding is lifted.
#[tokio::test]
#[ignore = "finish_task is withheld from every agent loop since 2026-10-11"]
async fn a_retry_can_finish_work_completed_by_the_previous_attempt() {
    let provider = FinishProvider {
        calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let manager = AgentManager::new(None);
    let db = Database::init(":memory:").await.unwrap();
    let config = store::Agent {
        id: 1,
        name: "command".into(),
        enabled: true,
        prompt: String::new(),
        model: Vec::new(),
        power_mode: "normal".into(),
        summary: String::new(),
        tools: vec![store::AgentTool::FinishTask],
        completion_rule: store::CompletionRule::MustWriteTarget,
        created_at: String::new(),
        image: String::new(),
    };
    let mut evidence = AttemptEvidence::default();
    evidence.mark_successful_action();
    evidence.mark_wrote_target();
    let mut budget = Budget::new();

    let result = coding_agent_loop_continuing(
        &provider,
        &manager,
        &db,
        -995,
        "test",
        "Edit /workspace/target.txt and replace its content with exactly DIRECT_OK.",
        &config,
        &None,
        &mut budget,
        &mut evidence,
    )
    .await
    .unwrap();

    assert_eq!(result, "target already written");
    assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
}

/// Refuses the first tool-carrying call the way a full pool does, then serves
/// the second. Records the message count each call was given.
struct TierRefusingProvider {
    tool_calls: std::sync::atomic::AtomicUsize,
    summaries: std::sync::atomic::AtomicUsize,
    sizes: std::sync::Mutex<Vec<usize>>,
    /// The reply cap each tool-carrying call was given, so a pass that lowers
    /// it is visible rather than inferred.
    caps: std::sync::Mutex<Vec<Option<u32>>>,
}

impl LlmProvider for TierRefusingProvider {
    async fn ensure_ready(&self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }

    async fn chat(
        &self,
        _: &str,
        _: Vec<llm::ChatMessage>,
        _: Option<u32>,
        _: Option<bool>,
    ) -> anyhow::Result<(String, LlmTiming)> {
        self.summaries.fetch_add(1, Ordering::SeqCst);
        Ok((
            "curl to localhost:10255 refused, eight times".into(),
            LlmTiming::default(),
        ))
    }

    async fn chat_with_tools(
        &self,
        _: &str,
        messages: Vec<llm::ChatMessage>,
        _: Vec<Tool>,
        max_tokens: Option<u32>,
    ) -> anyhow::Result<(LlmResponse, LlmTiming)> {
        self.sizes.lock().unwrap().push(messages.len());
        self.caps.lock().unwrap().push(max_tokens);
        if self.tool_calls.fetch_add(1, Ordering::SeqCst) == 0 {
            return Err(anyhow::Error::new(llm::pool::ContextTierUnavailable {
                requested: 16_384,
                largest: 8_192,
            }));
        }
        Ok((LlmResponse::Text("done".into()), LlmTiming::default()))
    }

    fn context_window(&self, _: &str) -> u32 {
        16_384
    }
}

fn bulky_turn(index: usize) -> Vec<llm::ChatMessage> {
    vec![
        llm::ChatMessage::new("assistant", &format!("step {index}")),
        llm::ChatMessage::new("tool", &"x".repeat(4_000)),
        llm::ChatMessage::new("user", "pwd: /workspace"),
    ]
}

/// The refusal has to be acted on, not propagated.
///
/// Returning it while nothing handled it cost the 2026-09-26 01h05 moulinette
/// 18 exercises: every one of them timed out having made zero inference calls,
/// because the turn died on an error no caller understood. The contract is
/// that a refusal produces a smaller second attempt, not a failure.
#[tokio::test]
async fn a_refused_window_is_compacted_and_retried() {
    let provider = TierRefusingProvider {
        tool_calls: std::sync::atomic::AtomicUsize::new(0),
        summaries: std::sync::atomic::AtomicUsize::new(0),
        sizes: std::sync::Mutex::new(Vec::new()),
        caps: std::sync::Mutex::new(Vec::new()),
    };
    let mut messages = vec![
        llm::ChatMessage::new("system", "you are a coding agent"),
        llm::ChatMessage::new("user", "the objective"),
    ];
    for index in 0..8 {
        messages.extend(bulky_turn(index));
    }
    let before = messages.len();

    let (tx, mut events) = tokio::sync::mpsc::unbounded_channel();
    let (response, _) =
        super::chat_with_tools_compacting(&provider, "m", &mut messages, &[], 1, &Some(tx))
            .await
            .expect("a refusal must produce an answer, not an error");

    assert!(matches!(response, LlmResponse::Text(ref t) if t == "done"));
    assert_eq!(
        provider.tool_calls.load(Ordering::SeqCst),
        2,
        "one refused attempt, one that lands"
    );
    let sizes = provider.sizes.lock().unwrap().clone();
    assert!(
        sizes[1] < sizes[0],
        "the second attempt must be smaller: {sizes:?}"
    );
    assert!(
        messages.len() < before,
        "the caller's messages must be left compacted, not restored"
    );

    // The event is how anyone watching finds out this happened at all, and
    // the numbers are the only way to tell a cheap drop from an expensive one.
    let mut seen = None;
    while let Ok(event) = events.try_recv() {
        if let ChatStreamEvent::ContextCompacted {
            from_tier,
            to_tier,
            tokens_before,
            tokens_after,
            removed_messages,
            ..
        } = event
        {
            seen = Some((
                from_tier,
                to_tier,
                tokens_before,
                tokens_after,
                removed_messages,
            ));
        }
    }
    let (from, to, before_tokens, after_tokens, removed) =
        seen.expect("no context_compacted event was emitted");
    assert_eq!((from, to), (16_384, 8_192));
    assert!(
        after_tokens < before_tokens,
        "{after_tokens} !< {before_tokens}"
    );
    assert!(after_tokens <= to, "{after_tokens} does not fit {to}");
    assert!(removed > 0, "an event reporting nothing removed");
}

/// A compaction that removes nothing must not be retried.
///
/// The retry would be the refused request again, byte for byte. On
/// 2026-09-26 that is what reached the user: `no endpoint can serve
/// num_ctx=32768` as a failed turn, after the handler had compacted nothing
/// and asked the pool the same question twice.
#[tokio::test]
async fn an_empty_compaction_is_not_retried() {
    let provider = TierRefusingProvider {
        tool_calls: std::sync::atomic::AtomicUsize::new(0),
        summaries: std::sync::atomic::AtomicUsize::new(0),
        sizes: std::sync::Mutex::new(Vec::new()),
        caps: std::sync::Mutex::new(Vec::new()),
    };
    // Head only: there are no turns to drop, so nothing can be removed.
    let mut messages = vec![
        llm::ChatMessage::new("system", "you are a coding agent"),
        llm::ChatMessage::new("user", "the objective"),
    ];
    let (tx, _events) = tokio::sync::mpsc::unbounded_channel();

    let outcome =
        super::chat_with_tools_compacting(&provider, "m", &mut messages, &[], 1, &Some(tx)).await;

    assert!(outcome.is_err(), "an unchanged request must not be retried");
    assert_eq!(
        provider.tool_calls.load(Ordering::SeqCst),
        1,
        "the pool was asked the same question twice"
    );
    assert_eq!(messages.len(), 2, "the head must survive untouched");
}

/// A compaction that lands above the offered window must not be retried
/// either, and must not pay for a summary first.
///
/// Conversation 9936 on 2026-09-26: removed 3, 8460 -> 8225 tokens against a
/// 8192 rung, a 7.7-second summarising inference, and a refusal in the same
/// second. The newest turn is never dropped, so when it and the floor do not
/// fit, no amount of further cutting reaches the target.
#[tokio::test]
async fn a_compaction_that_stays_over_the_window_is_not_retried() {
    let provider = TierRefusingProvider {
        tool_calls: std::sync::atomic::AtomicUsize::new(0),
        summaries: std::sync::atomic::AtomicUsize::new(0),
        sizes: std::sync::Mutex::new(Vec::new()),
        caps: std::sync::Mutex::new(Vec::new()),
    };
    // One enormous newest turn: droppable history exists, but what survives
    // is far over the 8192 the mock offers.
    let mut messages = vec![
        llm::ChatMessage::new("system", "you are a coding agent"),
        llm::ChatMessage::new("user", "the objective"),
    ];
    messages.extend(bulky_turn(0));
    messages.push(llm::ChatMessage::new("assistant", "final"));
    messages.push(llm::ChatMessage::new("tool", &"x".repeat(200_000)));
    let (tx, _events) = tokio::sync::mpsc::unbounded_channel();

    let outcome =
        super::chat_with_tools_compacting(&provider, "m", &mut messages, &[], 1, &Some(tx)).await;

    assert!(
        outcome.is_err(),
        "a request still over the window was retried"
    );
    assert_eq!(
        provider.tool_calls.load(Ordering::SeqCst),
        1,
        "the pool was asked again for something it had just refused"
    );
    assert_eq!(
        provider.summaries.load(Ordering::SeqCst),
        0,
        "a summary was paid for on a compaction that could not land"
    );
}

/// An objective too big for the window is compacted by the second pass.
///
/// The retry path grows the objective with every attempt, so a request can
/// reach the point where the conversation holds nothing worth removing and
/// the objective is the prompt. On 2026-09-26 one arrived at 12521 tokens
/// with nothing removable while the objective was protected. Protecting it
/// there does not save the turn, it only loses it more politely.
#[tokio::test]
async fn an_oversized_objective_is_compacted_on_the_second_pass() {
    let provider = TierRefusingProvider {
        tool_calls: std::sync::atomic::AtomicUsize::new(0),
        summaries: std::sync::atomic::AtomicUsize::new(0),
        sizes: std::sync::Mutex::new(Vec::new()),
        caps: std::sync::Mutex::new(Vec::new()),
    };
    let mut messages = vec![
        llm::ChatMessage::new("system", "you are a coding agent"),
        // Alone over the 8192 the mock offers: the first pass cannot help.
        llm::ChatMessage::new("user", &"objective ".repeat(4_000)),
        llm::ChatMessage::new("assistant", "a short turn"),
        llm::ChatMessage::new("user", "pwd: /workspace"),
    ];
    let (tx, _events) = tokio::sync::mpsc::unbounded_channel();

    let (response, _) =
        super::chat_with_tools_compacting(&provider, "m", &mut messages, &[], 1, &Some(tx))
            .await
            .expect("the second pass must rescue this");

    assert!(matches!(response, LlmResponse::Text(ref t) if t == "done"));
    assert_eq!(
        provider.tool_calls.load(Ordering::SeqCst),
        2,
        "one refused attempt, one that lands"
    );
    assert_eq!(
        messages[0].content, "you are a coding agent",
        "the system prompt is never compacted"
    );
    assert!(
        !messages
            .iter()
            .any(|m| m.content.starts_with("objective objective")),
        "the oversized objective survived: {:?}",
        messages.iter().map(|m| m.content.len()).collect::<Vec<_>>()
    );
}

/// The second pass is also reached when the first succeeds and still lands
/// over the window.
///
/// Here the objective fits on its own, so the first pass has work to do and
/// does it — but what it must keep, the objective plus the newest turn, is
/// over the rung anyway. Cutting more cannot help: the newest turn is never
/// dropped. Only the objective is left to give.
#[tokio::test]
async fn the_second_pass_also_covers_a_first_pass_that_lands_short() {
    let provider = TierRefusingProvider {
        tool_calls: std::sync::atomic::AtomicUsize::new(0),
        summaries: std::sync::atomic::AtomicUsize::new(0),
        sizes: std::sync::Mutex::new(Vec::new()),
        caps: std::sync::Mutex::new(Vec::new()),
    };
    let mut messages = vec![
        llm::ChatMessage::new("system", "you are a coding agent"),
        llm::ChatMessage::new("user", &"objective ".repeat(1_400)),
    ];
    for index in 0..4 {
        messages.extend(bulky_turn(index));
    }
    // The newest turn is large enough that keeping it beside the objective
    // stays over 8192, so the first pass cannot finish the job.
    messages.push(llm::ChatMessage::new("assistant", "final"));
    messages.push(llm::ChatMessage::new("tool", &"x".repeat(9_000)));
    let (tx, _events) = tokio::sync::mpsc::unbounded_channel();

    let (response, _) =
        super::chat_with_tools_compacting(&provider, "m", &mut messages, &[], 1, &Some(tx))
            .await
            .expect("the second pass must rescue this");

    assert!(matches!(response, LlmResponse::Text(ref t) if t == "done"));
    assert!(
        !messages
            .iter()
            .any(|m| m.content.starts_with("objective objective")),
        "the objective survived a pass that had nothing else left to cut"
    );
    assert_eq!(messages[0].content, "you are a coding agent");
}

/// When the conversation has nothing left to give, the third pass gives up
/// tools and guidance.
///
/// Measured on 2026-09-26: after the first two passes the floor still ran 4773
/// to 5185 tokens against the 4096 the pool was offering on 104 of 231
/// refusals, and 2188 of it was tool schemas. Nothing in the conversation can
/// pay for that.
#[tokio::test]
async fn the_third_pass_gives_up_unused_tools() {
    let provider = TierRefusingProvider {
        tool_calls: std::sync::atomic::AtomicUsize::new(0),
        summaries: std::sync::atomic::AtomicUsize::new(0),
        sizes: std::sync::Mutex::new(Vec::new()),
        caps: std::sync::Mutex::new(Vec::new()),
    };
    // Twelve fat schemas and a short conversation: the floor is the problem
    // and no amount of dropping turns reaches it.
    let tools: Vec<Tool> = (0..12)
        .map(|index| {
            serde_json::from_value(serde_json::json!({
                "type": "function",
                "function": {
                    "name": if index == 0 { "read_file".to_string() } else { format!("tool_{index}") },
                    "description": "d".repeat(3_000),
                    "parameters": {}
                }
            }))
            .unwrap()
        })
        .collect();
    let mut messages = vec![
        llm::ChatMessage::new(
            "system",
            "You write Rust.\n\n## Project Guidelines\n\nNever edit Cargo.toml.",
        ),
        llm::ChatMessage::new("user", "the objective"),
        serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]
        }))
        .unwrap(),
        llm::ChatMessage::new("tool", "1\tfn main() {}"),
    ];
    let (tx, _events) = tokio::sync::mpsc::unbounded_channel();

    let (response, _) =
        super::chat_with_tools_compacting(&provider, "m", &mut messages, &tools, 1, &Some(tx))
            .await
            .expect("the third pass must rescue this");

    assert!(matches!(response, LlmResponse::Text(ref t) if t == "done"));
    assert!(
        !messages[0].content.contains("Never edit Cargo.toml"),
        "guidance survived a pass that had nothing else to give: {}",
        messages[0].content
    );
    assert!(
        messages[0].content.contains("You write Rust."),
        "the persona is not advice: {}",
        messages[0].content
    );
}

/// The last pass reserves less for the reply.
///
/// 1024 of a 4096 rung is a quarter of the window held for an answer that, on
/// a tool call, is a hundred tokens. 512 is where the pool's own `num_predict`
/// reduction stops, so a caller shrinking to fit uses the same floor rather
/// than inventing a second opinion.
#[tokio::test]
async fn the_last_pass_reserves_less_for_the_reply() {
    let provider = TierRefusingProvider {
        tool_calls: std::sync::atomic::AtomicUsize::new(0),
        summaries: std::sync::atomic::AtomicUsize::new(0),
        sizes: std::sync::Mutex::new(Vec::new()),
        caps: std::sync::Mutex::new(Vec::new()),
    };
    let mut messages = vec![
        llm::ChatMessage::new("system", "you are a coding agent"),
        llm::ChatMessage::new("user", "the objective"),
    ];
    for index in 0..6 {
        messages.extend(bulky_turn(index));
    }
    let (tx, _events) = tokio::sync::mpsc::unbounded_channel();

    super::chat_with_tools_compacting(&provider, "m", &mut messages, &[], 1, &Some(tx))
        .await
        .expect("the request must be placed");

    let caps = provider.caps.lock().unwrap().clone();
    assert_eq!(
        caps.len(),
        2,
        "one refused attempt, one that lands: {caps:?}"
    );
    assert_eq!(caps[0], None, "the first attempt takes the agent default");
    assert!(
        caps[1].is_some_and(|cap| cap <= llm::AGENT_TOOL_NUM_PREDICT_CAP),
        "the retry must name the cap it was compacted against: {caps:?}"
    );
}

/// When nothing else is left, the fourth pass alone can place the request.
///
/// A system prompt that fills the rung by itself: no turn can be dropped that
/// helps, the objective is already gone, there are no tools to shed. All that
/// remains is the room held for the reply.
#[tokio::test]
async fn the_fourth_pass_can_rescue_a_turn_on_its_own() {
    let provider = TierRefusingProvider {
        tool_calls: std::sync::atomic::AtomicUsize::new(0),
        summaries: std::sync::atomic::AtomicUsize::new(0),
        sizes: std::sync::Mutex::new(Vec::new()),
        caps: std::sync::Mutex::new(Vec::new()),
    };
    // Sized so the floor fits 8192 with 512 reserved and not with 1024. It was
    // 19_700 until the estimator was recalibrated from 3/8 to 15/32 on
    // 2026-09-26; the same prompt now measures a quarter larger, so the
    // character count that lands in that window moved with it.
    let mut messages = vec![
        llm::ChatMessage::new("system", &"x".repeat(15_700)),
        llm::ChatMessage::new("user", "the objective"),
        llm::ChatMessage::new("assistant", "a turn"),
    ];
    let (tx, _events) = tokio::sync::mpsc::unbounded_channel();

    super::chat_with_tools_compacting(&provider, "m", &mut messages, &[], 1, &Some(tx))
        .await
        .expect("only the reply reserve was left to give");

    let caps = provider.caps.lock().unwrap().clone();
    assert_eq!(caps.len(), 2, "{caps:?}");
    assert_eq!(
        caps[1],
        Some(llm::REDUCED_NUM_PREDICT),
        "the retry must ask for the smaller reserve it was compacted against"
    );
}

/// What the removed turns established has to come back, or compaction turns a
/// long loop into an endless one — the agent retries what it already ruled out.
#[tokio::test]
async fn what_compaction_removes_comes_back_as_a_note() {
    let provider = TierRefusingProvider {
        tool_calls: std::sync::atomic::AtomicUsize::new(0),
        summaries: std::sync::atomic::AtomicUsize::new(0),
        sizes: std::sync::Mutex::new(Vec::new()),
        caps: std::sync::Mutex::new(Vec::new()),
    };
    let mut messages = vec![
        llm::ChatMessage::new("system", "you are a coding agent"),
        llm::ChatMessage::new("user", "the objective"),
    ];
    for index in 0..8 {
        messages.extend(bulky_turn(index));
    }

    let (tx, _events) = tokio::sync::mpsc::unbounded_channel();
    super::chat_with_tools_compacting(&provider, "m", &mut messages, &[], 1, &Some(tx))
        .await
        .expect("compaction must succeed");

    assert!(
        provider.summaries.load(Ordering::SeqCst) > 0,
        "nothing was summarised"
    );
    let note = messages
        .iter()
        .find(|m| m.content.contains("earlier messages removed"))
        .expect("no note replaced the removed span");
    assert!(
        note.content.contains("curl to localhost:10255 refused"),
        "the note lost what the summariser said: {}",
        note.content
    );
    assert_eq!(
        messages[0].content, "you are a coding agent",
        "the note must land after the head, not before it"
    );
}
