//! One agent's turn, from its messages to its reply.

use crate::*;

pub(crate) async fn chat_internal(
    state: Engine,
    payload: ChatRequest,
    tx: EventTx,
    source: TurnSource,
) -> Result<TurnReply, (StatusCode, String)> {
    let request_start = Instant::now();
    let conversation_id = payload.conversation_id.unwrap_or(1);
    let cancellation = turn_cancellations()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&conversation_id)
        .cloned()
        .unwrap_or_else(|| Arc::new(TurnCancellation::new()));
    let mut budget = Budget::with_cancellation(cancellation);
    if budget.cancelled() {
        return Err(cancelled_turn_response());
    }
    info!(
        conversation_id,
        content_len = payload.content.len(),
        "POST /chat"
    );

    // Load conversation metadata
    let conversation = match state.db.get_conversation(conversation_id).await {
        Ok(Some(c)) => c,
        Ok(None) => {
            return Err((
                StatusCode::NOT_FOUND,
                format!("Conversation {} not found", conversation_id),
            ));
        }
        Err(e) => {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Database error: {e}"),
            ));
        }
    };

    // Which agent is speaking. `source.agent_id` is the round's participant;
    // falling back to the conversation's own agent keeps a direct `POST /chat`
    // behaving exactly as before.
    // The participant the runner is invoking. A conversation no longer names a
    // host to fall back to: `conversation_agents` is the only list, and a
    // direct call with no participant resolves to alex below.
    let speaking_agent_id = source.agent_id;

    // Load agent config for whoever is speaking
    let mut agent_config = if let Some(agent_id) = speaking_agent_id {
        match state.db.get_agent(agent_id).await {
            Ok(Some(a)) => Some(a),
            Ok(None) => {
                warn!(agent_id, "agent not found for conversation");
                None
            }
            Err(e) => {
                warn!(agent_id, error = %e, "failed to load agent");
                None
            }
        }
    } else {
        None
    };

    // One container per conversation, whoever is speaking. Set on the config
    // that flows into the loops so they keep reading a single field, rather
    // than threading a second one through fifteen call sites.
    if let Some(cfg) = agent_config.as_mut() {
        cfg.image = conversation
            .image
            .clone()
            .map(|i| i.trim().to_string())
            .filter(|i| !i.is_empty())
            .unwrap_or_else(|| DEFAULT_CONTAINER_IMAGE.to_string());
    }

    // Captured before `agent_config` is consumed below: the SSE event names the
    // author, and a client should not have to resolve an id to render a line.
    let agent_name = agent_config.as_ref().map(|a| a.name.clone());

    // A `!` command no longer means anything here. It is routed at the edge,
    // in the handlers, to `conversation_shell` -- before anything is stored and
    // before a runner can ever hand this function the text of a message. The
    // branch that used to live here is why a `!ls` typed into a live turn was
    // re-executed by the runner, together with every line of its own output.

    if let Some(reason) = malformed_task(&payload.content) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("Cannot execute incomplete request: {reason}. Please resend it."),
        ));
    }

    // An agent with no container image cannot execute anything, so it is a
    // prose/chat role rather than something to delegate work to. The `writer`
    // agent has always been shaped this way; making it a rule lets an agent
    // row describe a persona without accidentally routing tasks into a
    // container that does not exist.
    // Delegable when there is a container to delegate into, OR when the agent
    // has been given an explicit tool set -- a vault or web agent needs no image.
    //
    // The tool set alone decides now that the image has moved to the
    // conversation. Schema v14 made that readable: an agent with no image and
    // no declared tools had none, and now says so with an empty string, so
    // `tools IS NULL` keeps meaning "the full coding set" without dragging
    // every prose agent into a container.
    let has_agent = agent_config
        .as_ref()
        .is_some_and(|a| !tools_for_agent(a).is_empty());

    // Computed here because `agent_config` is consumed further down.
    let daemon_only_tools = agent_config
        .as_ref()
        .map(tools_for_agent)
        .is_some_and(|t| !t.is_empty() && !needs_container(&t));

    // System prompt precedence: the conversation wins, then the agent's own
    // persona, then the default. The agent's system_prompt used to be dead
    // code — the coding agent has its own hardcoded prompt and ignored it —
    // which meant an agent row could not describe how it should behave.
    // Who this agent is: its own persona, never the conversation's.
    //
    // Only a prose agent supplies one. A container agent's system_prompt
    // describes tool use and is ignored by the coding loop anyway, so letting
    // it become the chat persona would leak stale text — agent 1 still carries
    // one from 2026-02.
    let persona = agent_config
        .as_ref()
        .filter(|_| !has_agent)
        .map(|a| a.prompt.as_str())
        .filter(|p| !p.trim().is_empty())
        .unwrap_or(SYSTEM_PROMPT);

    // The conversation's prompt is *added*, not substituted.
    //
    // It used to win outright, which was defensible while a conversation held
    // one agent and is not now: a single conversation prompt made every
    // participant speak with one voice and erased exactly what distinguishes
    // them. And the two conversations that use it — pando, tessera — carry
    // project context, which every participant should have; it is only the
    // identity half that was never the conversation's to set.
    let system_prompt = match conversation
        .system_prompt
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        Some(shared) => format!("{persona}\n\nConversation context:\n{shared}"),
        None => persona.to_string(),
    };

    // Who else is in the room, and what each is for.
    //
    // An agent cannot address another without knowing it exists: `@literary`
    // is only writable by something that has been told there is a `literary`.
    // Personas are the wrong thing to hand round — the seven total ~3900
    // characters and would fill the reader's context before the message — so
    // each participant contributes one line.
    //
    // Only the conversation's participants, not the whole roster: the ones in
    // the room are who a reply can reasonably be handed to, and the list stays
    // a few hundred characters however many agents the daemon holds.
    let system_prompt = match roster_for_prompt(&state, conversation_id, speaking_agent_id).await {
        Some(roster) => format!("{system_prompt}\n\n{roster}"),
        None => system_prompt,
    };

    // The model belongs to whoever is speaking, not to the conversation.
    //
    // It used to be `conversation.model`, which the delegated path overrode
    // with the agent's and the prose path did not — so `agents.model` had no
    // effect at all for host, companion and literary. Measured 2026-09-18: a
    // conversation on qwen3:1.7b with companion as participant, whose
    // agents.model is qwen3:8b, answered with qwen3:1.7b. A multi-agent
    // conversation where everyone speaks with one model is not one.
    //
    // OpenAI is the exception, and not an arbitrary one: `agents.model` holds
    // Ollama names, so a conversation on that backend has to keep naming its
    // own model. That is what `conversations.model` is still for.
    // The backend belongs to the speaker too. `agents.model` is meaningless
    // without it: `gpt-4` is an OpenAI name, `qwen3.5:9b` an Ollama one, and a
    // conversation-level backend forced every participant onto one provider.
    //
    // Read off the model name now rather than stored. `agents.backend` was a
    // column every row left NULL, so the answer came from the conversation
    // anyway; the name already carries it and cannot drift from it.
    let backend_name: String = agent_config
        .as_ref()
        .map(|a| a.backend().to_string())
        .unwrap_or_else(|| conversation.backend.clone());

    // Owned, so the borrow of `agent_config` ends here: the agent config is
    // consumed further down by the coding loop.
    let model_name: String = agent_config
        .as_ref()
        .and_then(|a| a.primary_model().map(str::to_string))
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| {
            // An agent that names no model gets the daemon default on Ollama;
            // on any other provider there is no sensible default, so the
            // conversation still has to name one.
            if backend_name == "ollama" {
                DEFAULT_MODEL.to_string()
            } else {
                conversation.model.clone()
            }
        });
    let model: &str = &model_name;
    // `max_planner_depth` stays on the conversation row and in the API: the
    // clients send it and a daemon that rejected it would break them. Nothing
    // reads it now — there is no planner to bound.

    // Get history. For a runner turn this is what the agent had already read or
    // written, so the messages it is answering are content and not also context.
    let history_messages = {
        let cursor_agent = match speaking_agent_id {
            Some(id) => id,
            None => alex_agent_id(&state).await,
        };
        state
            .db
            .load_history_for_turn(conversation_id, 50, source.read_through, cursor_agent)
            .await
    };
    let history = match history_messages {
        Ok(msgs) => build_history(&msgs),
        Err(_) => vec![],
    };

    // Save user message, unless the runner already did.
    if source.persist_user
        && let Err(e) = state
            .db
            .insert_message(conversation_id, "local", "user", &payload.content)
            .await
    {
        warn!("failed to save user message: {e}");
    }
    if source.persist_user {
        answer_pending_human_question(&state.db, conversation_id, &payload.content).await;
    }

    // Resolve the LLM backend (Ollama or OpenAI) from conversation config
    let mut backend = state.resolve_backend(&backend_name)?;
    if let BackendInstance::Ollama {
        event_tx,
        conversation_id: id,
        agent,
        ..
    } = &mut backend
    {
        *event_tx = Some(event_bus(&state, conversation_id));
        *id = conversation_id;
        *agent = agent_config
            .as_ref()
            .map(|a| a.name.clone())
            .unwrap_or_else(|| "alex".to_string());
    }
    if let Some(agent) = agent_config.as_ref() {
        backend.set_power_mode(llm::PowerMode::parse(&agent.power_mode));
    }
    let pressure_downgrade = if let BackendInstance::Ollama {
        provider,
        power_mode,
        agent,
        event_tx,
        conversation_id,
        ..
    } = &backend
    {
        let queue = provider.manager.inference_queue_depth();
        let downgraded = power_mode.downgrade();
        if queue >= PRESSURE_QUEUE_DEPTH && downgraded != *power_mode {
            info!(agent = %agent, queue_depth = queue, "reducing inference power mode under GPU pressure");
            emit_inference_event(
                event_tx,
                ChatStreamEvent::InferenceModeChanged {
                    agent: agent.clone(),
                    requested: power_mode.as_str().to_string(),
                    applied: downgraded.as_str().to_string(),
                    reason: format!("inference queue depth={queue}"),
                    conversation_id: *conversation_id,
                },
            );
            Some(downgraded)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(mode) = pressure_downgrade {
        backend.set_power_mode(mode);
    }

    // Ensure backend is ready (Ollama: ensure_running + ensure_model, OpenAI: no-op)
    if let Err(e) = backend.ensure_ready(model).await {
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to initialize backend: {e}"),
        ));
    }
    if budget.cancelled() {
        return Err(cancelled_turn_response());
    }

    // Declared outside the expression so the failure branch can raise it without
    // widening the tuple through every other branch. It reaches the message row
    // as `failed` in the metadata, which is what turns the desktop notification
    // critical: a turn that failed is the one worth interrupting for, and the
    // reply itself is ordinary prose that no reader could classify.
    let mut turn_failed = false;
    // Set when this turn woke an agent to plan. That wake writes a message of
    // its own, but this turn's reply lands after it and defines the scope.
    let mut woken_for_plan: Option<i64> = None;
    let (mut reply, mut llm_timing): (String, Option<LlmTiming>) = if has_agent {
        let agent_cfg = agent_config.unwrap();
        // `do:` forces delegation. Checked before the classifier so the user
        // can override a misclassification without rephrasing.
        let forced_task = strip_force_agent_prefix(&payload.content);
        let direct_file_task = is_direct_file_task(&payload.content);
        let delegate = if forced_task.is_some() || direct_file_task {
            info!(
                conversation_id,
                direct_file_task, "orchestrator: explicit action task, bypassing classifier"
            );
            emit(
                &tx,
                ChatStreamEvent::Classification {
                    delegate: true,
                    elapsed_ms: 0.0,
                    ran: false,
                },
            );
            true
        } else if daemon_only_tools {
            // An agent whose whole tool set runs in the daemon skips the gate.
            //
            // The gate exists because small models misuse tools when they can
            // see them, and delegating "Hello" to a *container* is expensive.
            // Neither applies here: there is no container to start, and the
            // tools are read-only. What the gate produced instead was an agent
            // answering from memory because it was never shown the tools it was
            // created for -- asked for a Syncthing folder id it invented a path
            // to syncthing.yml rather than opening the note that holds it.
            //
            // A classifier tuned on "does this need code execution?" cannot
            // answer "should this be looked up?", and teaching it to would put a
            // second heuristic in front of the first.
            info!(
                conversation_id,
                "orchestrator: agent has only daemon-side tools, skipping the classifier"
            );
            emit(
                &tx,
                ChatStreamEvent::Classification {
                    delegate: true,
                    elapsed_ms: 0.0,
                    ran: false,
                },
            );
            true
        } else {
            // An agent with tools always gets its tools.
            //
            // The intent classifier used to sit here asking "does this need
            // code execution?" — a question it answered without knowing which
            // agent was about to speak. The gate above already asks the
            // agent-aware version, with its role AND its tool list in front of
            // it, so this was the same decision taken twice, once blind. It
            // also ran qwen3.5:9b where the gate runs qwen3:8b, which on a
            // 16 GiB card holding devstral meant a model swap per turn.
            //
            // What stopped an agent answering "bonjour" with a shell was never
            // the classifier anyway: it is `completion_rule`, which now says
            // per row whether prose ends a turn.
            emit(
                &tx,
                ChatStreamEvent::Classification {
                    delegate: true,
                    elapsed_ms: 0.0,
                    ran: false,
                },
            );
            true
        };

        if delegate {
            info!(conversation_id, "orchestrator: delegating to coding agent");
            // The agent gets the task without the `do:` marker — it is routing
            // syntax for the daemon, not part of what the user wants done.
            let task_text = forced_task.unwrap_or(payload.content.as_str());

            // Build context-enriched task description. Include the live infra
            // status so a delegated status question can be answered from
            // context instead of the agent probing its empty sandbox.
            //
            // Built here rather than after the planner gate, because the gate
            // reads it. `payload.content` is the message that triggered this
            // turn, and when alex delegates by replying `@rustacean` that is
            // the whole of it: the shortcut found no path in it and the
            // classifier was asked whether the string "@rustacean" needs
            // planning. The objective was in the history all along.
            let task_with_context = task_context(task_text, &history);

            // `model` already resolved to this agent's own; nothing to override.
            let coding_model = model;

            // Where the inference runs is the pool's decision, not the
            // agent's. `agents.ollama_host` pinned one agent to one machine
            // and predates the pool; keeping both meant two placement
            // mechanisms that could disagree, with the pinned one winning and
            // no way to see that from a placement log. Nothing in the field
            // set it -- all seven rows were NULL.
            let agent_backend = &backend;

            // No prediction, and no routing decision here at all. Planning
            // belongs to lawrence: the agent answers its questions, closes its
            // tasks, or asks one, and that is the whole contract. The
            // orchestrator deciding up front whether a task "needs a plan" was
            // a fourth party guessing at a judgement that already has an owner.
            //
            // What it was replaced with is nothing, because it decided nothing:
            // across the two full moulinette runs of 2026-10-13 and 2026-10-14
            // it fired twelve times and answered NO twelve times. The branch it
            // guarded was never taken.
            //
            // It was also unfit to decide. Its prompt carried twenty-two
            // few-shot examples, and they were the moulinette's own exercises
            // -- "Create a file /workspace/hello.txt", "Write a bash script at
            // /workspace/greet.sh" -- with the answers written in. A classifier
            // holding the benchmark's answers makes the benchmark measure the
            // classifier, and no pass/fail number shows it.

            emit(
                &tx,
                ChatStreamEvent::AgentStart {
                    model: coding_model.to_string(),
                },
            );

            info!(
                conversation_id,
                history_len = history.len(),
                task_preview = %truncate_str(&task_with_context, 500),
                "orchestrator: delegating with context-enriched task"
            );

            // One logical delegation may span several loop invocations. Keep
            // completion facts outside the ephemeral prompt so a retry can
            // finish work that the previous attempt already performed.
            let mut completion_evidence = AttemptEvidence::default();
            let agent_result = run_agent_with_recovery(
                &state,
                agent_backend,
                conversation_id,
                coding_model,
                &task_with_context,
                &agent_cfg,
                &tx,
                daemon_only_tools,
                &mut budget,
                &mut completion_evidence,
                &mut woken_for_plan,
            )
            .await?;

            // A cancelled turn that produced something says what it did. The
            // guard above this one keeps cancellation out of the planner
            // fallback, which is right; this one used to drop the report with
            // it, and the report is the whole point of stopping cooperatively.
            // It was persisted as a `tool` row — which every client filters out
            // — so pressing Escape looked exactly like nothing happening.
            if budget.cancelled() && agent_result.trim().is_empty() {
                return Err(cancelled_turn_response());
            }

            if agent_result.starts_with("Error")
                || agent_result.starts_with("AGENT_FAILED:")
                || agent_result.trim().is_empty()
            {
                info!(
                    conversation_id,
                    "orchestrator: agent and planner both failed, skipping synthesis"
                );
                // The failure record is a diagnostic, not an answer. It runs to
                // kilobytes — the objective, the evidence, every recorded tool
                // action — and it was going out as the reply, so a user asking
                // the archiviste to compile something got an internal dump with
                // `AGENT_FAILED:` at the front.
                //
                // It is already persisted as a `tool` message and visible in
                // the trace, which is where a diagnostic belongs. What reaches
                // the user is one sentence.
                turn_failed = true;
                (failure_reply(&agent_result, agent_cfg.name.as_str()), None)
            } else {
                synthesize(
                    &backend,
                    model,
                    conversation_id,
                    &payload.content,
                    agent_result,
                    state.skip_synthesis,
                    &mut budget,
                    &tx,
                )
                .await?
            }
        } else {
            // Simple chat — no technical work needed
            simple_chat(
                &backend,
                model,
                history.clone(),
                &system_prompt,
                &payload.content,
                conversation_id,
                agent_name.as_deref(),
                &mut budget,
            )
            .await
        }
    } else {
        // No agent linked — simple chat
        simple_chat(
            &backend,
            model,
            history.clone(),
            &system_prompt,
            &payload.content,
            conversation_id,
            agent_name.as_deref(),
            &mut budget,
        )
        .await
    };

    if budget.cancelled() {
        return Err(cancelled_turn_response());
    }

    // Keep routing exclusive. A model that names several agents fans the same
    // objective out to all of them; give it one corrective inference before
    // storing the message, so a malformed draft never invites a whole panel.
    let known_agents = state.db.list_agents().await.unwrap_or_default();
    let mention_count = parse_mentions(&reply, &known_agents).len();
    let forwarded = (mention_count > MAX_MENTIONS_PER_MESSAGE)
        .then(|| forward_to_planner(&reply, &known_agents, agent_name.as_deref()))
        .flatten();
    if let Some(forwarded) = forwarded {
        warn!(
            conversation_id,
            mention_count, "agent named several agents; forwarding to the planner"
        );
        reply = forwarded;
    } else if mention_count > MAX_MENTIONS_PER_MESSAGE {
        warn!(
            conversation_id,
            mention_count,
            max_mentions = MAX_MENTIONS_PER_MESSAGE,
            "agent output violates single-mention routing rule; retrying inference"
        );
        let correction = format!(
            "Your previous draft named {mention_count} agents with @mentions. This is invalid. \
Choose the single most suitable agent and mention exactly one agent (or none), \
while preserving the complete original request. Return only the corrected reply.\n\n\
Previous draft:\n{reply}"
        );
        let (corrected, retry_timing) = simple_chat(
            &backend,
            model,
            history.clone(),
            &system_prompt,
            &correction,
            conversation_id,
            agent_name.as_deref(),
            &mut budget,
        )
        .await;
        if budget.cancelled() {
            return Err(cancelled_turn_response());
        }
        let corrected_count = parse_mentions(&corrected, &known_agents).len();
        if corrected_count <= MAX_MENTIONS_PER_MESSAGE {
            reply = corrected;
            llm_timing = retry_timing;
        } else {
            warn!(
                conversation_id,
                mention_count = corrected_count,
                "agent still violated single-mention routing rule after retry"
            );
            reply = "I could not produce a delegation naming a single agent.".to_string();
            turn_failed = true;
            llm_timing = retry_timing;
        }
    }

    if budget.cancelled() {
        return Err(cancelled_turn_response());
    }

    // Build metadata with timing info for assistant message
    let mut metadata_value = llm_timing.as_ref().map(|t| {
        serde_json::json!({
            "timing": {
                "total_ms": (t.total_ms() * 10.0).round() / 10.0,
                "eval_ms": (t.eval_ms() * 10.0).round() / 10.0,
                "tokens_per_sec": (t.tokens_per_second() * 10.0).round() / 10.0,
            },
            "model": model,
        })
    });
    // An agent's own `@mention` is a mention. Until this ran, only messages
    // posted by a human had their text scanned, so `@archiviste` written by
    // alex was inert text -- which is precisely the half of alex that had never
    // been observed working: it can name the agent that should answer, but
    // naming it did nothing.
    //
    // Unioned with the mentions the turn arrived with rather than replacing
    // them, so a scoped turn stays scoped while still reaching the newcomer.
    let written = mentions_written_in(&state, conversation_id, &reply, speaking_agent_id).await;
    let mentions = reply_mentions(
        source.mentions.as_deref().unwrap_or_default(),
        written.into_iter().chain(woken_for_plan),
        speaking_agent_id,
    );
    if !mentions.is_empty() {
        let entry = metadata_value.get_or_insert_with(|| serde_json::json!({}));
        entry["mentions"] = serde_json::json!(mentions);
    }
    if turn_failed {
        let entry = metadata_value.get_or_insert_with(|| serde_json::json!({}));
        entry["failed"] = serde_json::json!(true);
    }
    let metadata = metadata_value.map(|v| v.to_string());

    // Always an author, never NULL: `0` is the conversation's own voice, the
    // same id its cursor uses. A reply with no author would be indistinguishable
    // from a human message to every reader of this table.
    let reply_agent_id = Some(match speaking_agent_id {
        Some(id) => id,
        None => alex_agent_id(&state).await,
    });
    let save_result = state
        .db
        .insert_message_full(
            conversation_id,
            "local",
            "assistant",
            &reply,
            metadata.as_deref(),
            reply_agent_id,
        )
        .await;
    match save_result {
        Ok(id) => emit(
            &tx,
            ChatStreamEvent::Message {
                id,
                conversation_id,
                role: "assistant".to_string(),
                content: reply.clone(),
                agent: agent_name.clone(),
            },
        ),
        Err(e) => warn!("failed to save assistant reply: {e}"),
    }
    let _ = state.db.touch_conversation(conversation_id).await;
    let elapsed_ms = request_start.elapsed().as_millis() as u64;
    Ok(TurnReply {
        reply,
        conversation_id,
        elapsed_ms,
        failed: turn_failed,
    })
}

/// Planner fallback: decompose a failed task into smaller steps and execute each.
/// Test hook for [`planning_is_possible`].
pub fn planning_is_possible_for_test(agent: &store::Agent) -> bool {
    planning_is_possible(agent)
}

/// Whether a plan can mean anything for this agent.
///
/// A plan is a list of shell commands and file edits, and executing one needs a
/// container. An agent whose whole tool set runs in the daemon has neither, so
/// planning for it produces steps it cannot run — and the planner starts a
/// container to explore the workspace before it even asks.
///
/// Checked here rather than only at the call sites because there are four of
/// them: the planner classifier's *question*, its prediction, the blind
/// fallback, and the resumer's re-plan. They were guarded one at a time, each
/// time because the archiviste was observed reaching something it should not:
/// first Docker, then — measured 2026-09-19 — 4.8 seconds per turn spent
/// asking a model whether it wanted a plan it could never run.
pub(crate) fn planning_is_possible(agent_config: &store::Agent) -> bool {
    needs_container(&tools_for_agent(agent_config))
}

/// One more inference that tells the person what the agent did, unless the
/// daemon is told to skip it or the budget has no step left.
#[allow(clippy::too_many_arguments)]
async fn synthesize(
    backend: &BackendInstance,
    model: &str,
    conversation_id: i64,
    request: &str,
    agent_result: String,
    skip_synthesis: bool,
    budget: &mut Budget,
    tx: &EventTx,
) -> Result<(String, Option<LlmTiming>), (StatusCode, String)> {
    Ok(if skip_synthesis || !budget.has_llm_steps() {
        if !budget.has_llm_steps() {
            info!(
                conversation_id,
                "orchestrator: synthesis skipped (budget exhausted)"
            );
            emit(
                tx,
                ChatStreamEvent::BudgetExhausted {
                    llm_steps_used: budget.llm_steps,
                    tool_calls_used: budget.tool_calls,
                    // Guarded by `!has_llm_steps()` just above, so
                    // this one is known without asking.
                    limit: "llm_steps".to_string(),
                },
            );
        } else {
            info!(
                conversation_id,
                "orchestrator: synthesis skipped (ALEXD_SKIP_SYNTHESIS)"
            );
        }
        (agent_result, None)
    } else {
        budget.use_llm_step();
        emit(tx, ChatStreamEvent::Synthesis);

        let synthesis_model = model;
        let synthesis_messages = vec![
            llm::ChatMessage::new(
                "system",
                "You summarize work done by a technical agent. Be concise and precise. Confirm what was accomplished.",
            ),
            llm::ChatMessage::new(
                "user",
                &format!(
                    "User request:\n{}\n\nCoding agent result:\n{}",
                    request, agent_result
                ),
            ),
        ];

        info!(
            conversation_id,
            model = synthesis_model,
            "orchestrator: sending synthesis request to LLM"
        );

        tokio::select! {
            result = backend.chat(
                synthesis_model,
                synthesis_messages,
                Some(AGENT_RESULT_SYNTHESIS_NUM_PREDICT_CAP),
                Some(false),
            ) => match result {
            Ok((reply, timing)) => {
                info!(
                    conversation_id,
                    reply_len = reply.len(),
                    "orchestrator: synthesized response"
                );
                debug!(reply = %reply, "orchestrator: synthesis content");
                (reply, Some(timing))
            }
            Err(e) => (format!("Error: {e}"), None),
            },
            _ = budget.cancelled_now() => {
                return Err(cancelled_turn_response());
            }
        }
    })
}

/// Run the agent on its task, keep its record, and recover once from a
/// failure: a resumer's report goes back to the agent, a bare error to the
/// planner.
///
/// The planner decomposes a task into shell commands and file edits,
/// and explores the workspace before planning — both need a
/// container. An agent whose whole tool set runs in the daemon has
/// none, so routing it here started Docker on its behalf and failed
/// there: observed on the archiviste, which has only the three vault
/// tools and still hit a Docker permission error.
#[allow(clippy::too_many_arguments)]
async fn run_agent_with_recovery(
    state: &Engine,
    agent_backend: &BackendInstance,
    conversation_id: i64,
    coding_model: &str,
    task_with_context: &str,
    agent_cfg: &store::Agent,
    tx: &EventTx,
    daemon_only_tools: bool,
    budget: &mut Budget,
    completion_evidence: &mut AttemptEvidence,
    woken_for_plan: &mut Option<i64>,
) -> Result<String, (StatusCode, String)> {
    let agent_result = {
        let result = match coding_agent_loop_continuing(
            agent_backend,
            &state.agent,
            &state.db,
            conversation_id,
            coding_model,
            task_with_context,
            agent_cfg,
            tx,
            budget,
            completion_evidence,
        )
        .await
        {
            Ok(r) => r,
            Err(e) => format!("Error in coding agent: {e}"),
        };

        info!(
            conversation_id,
            result_len = result.len(),
            result_preview = %log_preview(&result, 300),
            "orchestrator: coding agent returned result"
        );

        // Cancellation is control flow, not an agent failure. Turning
        // it into an `Error...` string used to enter the blind planner
        // fallback below and kept expired evaluations alive.
        //
        // But a cancelled loop returns the work it did, and dropping
        // that here left the person who pressed Escape with nothing:
        // the report went to a `tool` row, which every client filters
        // out. Empty is the only case with nothing to say.
        if budget.cancelled() && result.trim().is_empty() {
            return Err(cancelled_turn_response());
        }

        // Save delegation metadata to DB
        let _ = state
            .db
            .insert_message_with_metadata(
                conversation_id,
                "local",
                "tool",
                &result,
                &serde_json::json!({"tool": "coding_agent"}).to_string(),
            )
            .await;

        // If the agent returned AGENT_FAILED with resumer context, use it for recovery
        if let Some(resumer_output) = result.strip_prefix("AGENT_FAILED:") {
            info!(
                conversation_id,
                resumer_len = resumer_output.len(),
                "orchestrator: agent failed with resumer context, routing recovery"
            );
            // Store resumer output in conversation DB
            let _ = state
                .db
                .insert_message_with_metadata(
                    conversation_id,
                    "local",
                    "tool",
                    resumer_output,
                    &serde_json::json!({"tool": "recovery_resumer"}).to_string(),
                )
                .await;
            // The agent exhausted its budget, so give it back before
            // the retry.
            budget.reset();
            // No classifier here either, and no re-plan branch. It was
            // reached by asking a model whether the *resumer's report*
            // looked like a task worth planning -- with few-shot
            // examples that were all user requests, so nothing it was
            // shown ever resembled what it was given. Twelve calls over
            // two full runs, twelve NOs, and the branch never taken.
            //
            // What it always did is what it does now: hand the resumer's
            // account back to the agent and let it finish. Planning a
            // recovery is lawrence's to propose, through a question the
            // agent asks, not something the orchestrator decides for it.
            {
                info!(
                    conversation_id,
                    "orchestrator: resumer → retry agent with context"
                );
                let retry_task = retry_task(
                    task_with_context,
                    resumer_output,
                    "Context from previous attempt:",
                );
                match coding_agent_loop_continuing(
                    agent_backend,
                    &state.agent,
                    &state.db,
                    conversation_id,
                    coding_model,
                    &retry_task,
                    agent_cfg,
                    tx,
                    budget,
                    completion_evidence,
                )
                .await
                {
                    Ok(r) => r,
                    Err(e) => format!("Error in coding agent retry: {e}"),
                }
            }
        } else if (result.starts_with("Error") || result.trim().is_empty()) && !daemon_only_tools {
            // Legacy error format — blind planner fallback
            info!(
                conversation_id,
                "orchestrator: agent failed, trying planner fallback"
            );
            match ask_lawrence_to_plan(&state.db, conversation_id, task_with_context).await {
                Some((handover, planner_id)) => {
                    *woken_for_plan = Some(planner_id);
                    handover
                }
                None => "No agent here can plan this, and I cannot do it myself.".to_string(),
            }
        } else {
            result
        }
    };
    Ok(agent_result)
}
