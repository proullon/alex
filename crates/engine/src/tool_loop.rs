//! The tool loop an agent runs inside its turn, and how it decides it is done or stuck.

use crate::*;

/// Whether a turn that just produced prose has actually finished.
///
/// Three conditions, and the rule comes first. With the intent classifier
/// gone, a loop turn is not necessarily a delegated task — it can be plain
/// conversation — so demanding an action is something a row asks for rather
/// than something every turn owes.
///
/// `can_act` then guards the rule itself: an agent whose tool set only reads
/// cannot satisfy `Acted` however hard it is nudged. `veilleur` reported two
/// hosts down, correctly and from live data, was told to "call a tool and
/// actually do it", obeyed by calling its read-only tools again, reported
/// again, and the loop detector killed the turn.
///
/// And the write case is the one that let a spec agent ship an empty file
/// three times running: it had called `read_file`, so a guard asking only
/// "did it act" stayed quiet while the block it was asked to write went into
/// the chat reply instead of the file.
///
/// **A call that failed does not count.** `archeologue` ran a git command in a
/// directory that was not a repository, got its failure, and answered from
/// memory anyway — naming a commit and a message it had never seen. Its own
/// plan said so: "Je suis dans un dossier qui n'est pas un dépôt Git. Je dois
/// utiliser le hash fourni directement sans re-verifier l'historique."
///
/// The cost of that strictness is named rather than hidden: a shell command
/// that legitimately exits non-zero — `grep` finding nothing — also reads as
/// no success, and the agent gets one nudge before it may conclude. A second
/// look at an empty grep is cheap and often right; concluding from a failed
/// command never is.
pub(crate) fn turn_is_unfinished(
    any_tool_success: bool,
    can_act: bool,
    rule: store::CompletionRule,
    wrote_target: bool,
    planned_or_asked: bool,
) -> bool {
    (rule.needs_action() && can_act && !any_tool_success)
        || (rule.needs_write() && !wrote_target)
        // A planner that only listed the tasks has acted and produced nothing.
        || (rule.needs_plan_or_question() && !planned_or_asked)
}

/// Whether `agent`'s plan has run to the end, so a summary is the right reply.
///
/// `must_plan_or_ask` exists so a planner cannot end on a described plan.
/// Once its plan is over there is nothing left to plan, and the rule refused
/// the one reply that was owed: on 2026-10-20 (67) lawrence, woken by the last
/// proven task, was refused its summary and asked three questions about
/// finished work instead, until the exercise timed out.
///
/// Over means: it put at least one task on the conversation, none of its
/// tasks is still open, at least one was proven -- a plan it abandoned
/// entirely is not a result -- and no question is waiting on its answer.
pub(crate) fn plan_is_complete(agent: &str, tasks: &[store::ConversationTask]) -> bool {
    let is = |who: Option<&str>| who.is_some_and(|w| w.eq_ignore_ascii_case(agent));
    let plan: Vec<&store::ConversationTask> = tasks
        .iter()
        .filter(|t| t.kind == store::TASK_KIND_TASK && is(Some(&t.created_by)))
        .collect();
    let asked_of_it = tasks.iter().any(|t| {
        t.kind == store::TASK_KIND_QUESTION
            && t.status == store::TASK_STATUS_OPEN
            && is(t.assigned_to.as_deref())
    });
    !asked_of_it
        && plan.iter().any(|t| t.status == store::TASK_STATUS_PROVEN)
        && plan.iter().all(|t| t.status != store::TASK_STATUS_OPEN)
}

/// Validate and extract an agent's explicit completion request.
///
/// A prose response is ambiguous for a delegated task: it can be a final
/// summary or a narration of the next action. `finish_task` makes that choice
/// explicit, while these checks prevent the model from using it before it has
/// performed the work required by its completion rule.
pub(crate) fn finish_task_request(
    tool_call: &ToolCall,
    rule: store::CompletionRule,
    any_tool_success: bool,
    wrote_target: bool,
) -> Result<String, String> {
    let summary = tool_call
        .function
        .arguments
        .get("summary")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if summary.is_empty() {
        return Err("Error: finish_task requires a non-empty summary".to_string());
    }
    if rule.needs_action() && !any_tool_success {
        return Err(
            "Error: finish_task is premature; perform a successful action before finishing"
                .to_string(),
        );
    }
    if rule.needs_write() && !wrote_target {
        return Err(
            "Error: finish_task is premature; write the task's target file before finishing"
                .to_string(),
        );
    }
    Ok(summary.chars().take(4000).collect())
}

/// What to tell a model that stopped short, given why.
pub(crate) fn unfinished_turn_nudge(
    owes_a_write: bool,
    target: Option<&str>,
    tools: &[String],
    owes_a_plan: bool,
) -> String {
    // A planner is told what to produce, not told to "call a tool": it has
    // already called one -- `list` succeeds and plans nothing -- and the
    // generic nudge below would read as satisfied.
    if owes_a_plan {
        return "You described the plan instead of putting it on the conversation. A reply is not \
                a plan: nothing runs and nobody is told. Call conversation_task with action add \
                for each step, giving assign_to so the agent is told, or call question with \
                action ask if you are missing something you would otherwise have to assume. One \
                of the two, now."
            .to_string();
    }
    if !owes_a_write {
        // The tool names come from the agent, not from a list frozen in this
        // string. The frozen one offered `run_command / write_file / edit_file
        // / read_file` to an agent holding none of them, which is advice it
        // could only fail to follow.
        let available = if tools.is_empty() {
            String::new()
        } else {
            format!(" Your tools are: {}.", tools.join(", "))
        };
        return format!(
            "You were delegated to perform an action but only described options or asked a question. Do NOT ask the user or explain — call a tool now to actually do it.{available}"
        );
    }
    match target {
        // Naming the file matters: the failure is putting the right text in the
        // wrong place, so the nudge has to point at the place.
        Some(path) => format!(
            "You wrote that in your reply instead of in the file. The reply is not the deliverable: call edit_file or write_file on {path} now, with the exact text you just produced. Do not restate it here."
        ),
        None => "You described the change instead of making it. Call edit_file or write_file now, with the exact text you just produced.".to_string(),
    }
}

/// Continue the same logical task without forgetting successful work from an
/// earlier attempt. The prompt can be compacted or rebuilt; completion facts
/// are carried structurally in `evidence`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn coding_agent_loop_continuing(
    backend: &impl LlmProvider,
    agent_manager: &AgentManager,
    db: &Database,
    conversation_id: i64,
    model: &str,
    task_description: &str,
    agent_config: &store::Agent,
    tx: &EventTx,
    budget: &mut Budget,
    evidence: &mut AttemptEvidence,
) -> Result<String, anyhow::Error> {
    let agent = agent_config.name.clone();
    llm::metrics::with_conversation(
        conversation_id,
        llm::metrics::with_agent(
            &agent,
            Box::pin(coding_agent_loop_inner(
                backend,
                agent_manager,
                db,
                conversation_id,
                model,
                task_description,
                agent_config,
                tx,
                budget,
                evidence,
            )),
        ),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn coding_agent_loop_inner(
    backend: &impl LlmProvider,
    agent_manager: &AgentManager,
    db: &Database,
    conversation_id: i64,
    model: &str,
    task_description: &str,
    agent_config: &store::Agent,
    tx: &EventTx,
    budget: &mut Budget,
    evidence: &mut AttemptEvidence,
) -> Result<String, anyhow::Error> {
    info!(model, task = task_description, "starting coding agent loop");

    let mut tools = tools_for_agent(agent_config);
    // A task already assigned to this agent is a declaration that has already
    // happened — upstream, by whoever planned the work, with a check the daemon
    // verifies itself. Declaring again would be the agent restating its own
    // objective, and the prompt would carry two lists: what it is asked to do,
    // and what it says it is doing. Two mechanisms, one question.
    //
    // Cutting work into steps belongs to an agent whose job that is, not to the
    // one doing them. So `declare_task` goes, and with it the gate that refuses
    // to act before declaring: that gate reads the same tool set, so removing
    // the tool removes the gate.
    //
    // The budget is what makes this load-bearing. `start_task` is only ever
    // called by `declare_task`, so an agent without the tool could never refill
    // and would stop dead at twenty calls, told to call something it does not
    // have. The assignment refills it instead, and the conveyor refills it
    // again at the next link.
    let assigned_task = db
        .actionable_conversation_tasks(conversation_id)
        .await
        .map(|tasks| {
            tasks.iter().any(|t| {
                t.assigned_to
                    .as_deref()
                    .is_some_and(|owner| owner.eq_ignore_ascii_case(&agent_config.name))
            })
        })
        .unwrap_or(false);
    if assigned_task {
        // `conversation_task` goes with it. An agent holding a task of its own
        // is there to do it, not to manage the list — and an agent on both
        // sides manages instead of working: exercise 20 built the whole
        // workspace in thirteen calls, then spent seven more adding a task to
        // verify what it had just verified.
        //
        // Same rule, same reason as `declare_task` below: cutting work into
        // steps belongs to whoever is not doing them.
        tools.retain(|tool| {
            tool.function.name != "declare_task" && tool.function.name != "conversation_task"
        });
        budget.start_task();
        info!(
            agent = %agent_config.name,
            conversation_id,
            "coding agent: working from an assigned task, not declaring its own"
        );
    }
    let configured_tools = tools
        .iter()
        .map(|tool| tool.function.name.clone())
        .collect::<Vec<_>>();
    info!(
        agent = %agent_config.name,
        tool_count = tools.len(),
        tools = %tools.iter().map(|t| t.function.name.as_str()).collect::<Vec<_>>().join(","),
        "coding agent: tool set"
    );
    let mut working_dir = db
        .conversation_working_dir(conversation_id)
        .await
        .ok()
        .flatten()
        .filter(|dir| !dir.trim().is_empty())
        .unwrap_or_else(|| "/workspace".to_string());

    // No container tool in the set means no container at all: skip the create,
    // the volume and the MODEL.md probe.
    let model_context = if needs_container(&tools) {
        read_model_file(agent_manager, conversation_id, &agent_config.image).await
    } else {
        info!(agent = %agent_config.name, "agent has no container tool, skipping container");
        None
    };
    let base_prompt = coding_prompt_for(agent_config);
    let system_prompt_base = match &model_context {
        Some(ctx) => format!("{base_prompt}\n\n## Project Guidelines\n\n{ctx}"),
        None => base_prompt.to_string(),
    };
    // An agent that cannot act can only name somebody, so it is the one that
    // must not name blind. Same predicate the narration guard reads: for this
    // agent, "cannot act" and "must delegate" are one condition. An agent that
    // holds `write_file` has work to do and does not need the roster in every
    // prompt.
    let system_prompt_base = if agent_config
        .tools
        .iter()
        .any(|t| store::AgentTool::changes_state(*t))
    {
        system_prompt_base
    } else {
        let roster = db.list_agents().await.unwrap_or_default();
        format!(
            "{system_prompt_base}{}",
            roster_prompt(&roster, &agent_config.name)
        )
    };
    // The live cap, not a constant. This read `.min(8192)` while the coding
    // agent's window went 16384 -> 65536, so the skill budget stayed a quarter
    // of a window nobody used: 2048 tokens, and three skills of ~700 tokens no
    // longer fit. The second `min` below is what actually protects the task —
    // it subtracts the prompt, the tools and the message — so the ceiling only
    // has to track the window the agent really runs in.
    //
    // Same failure as `read_file`'s hardcoded 2000 characters: a limit written
    // once beside a window that later moved.
    let skill_window = backend
        .context_window(model)
        .min(llm::coding_agent_max_ctx());
    let skill_budget = (skill_window / 4).min(skill_window.saturating_sub(
        estimate_tokens_guard(&skill_aware_system_prompt(
            &system_prompt_base,
            &tools,
            &skills::Session::default(),
        )) + estimate_tokens_guard(task_description)
            + estimate_tools_tokens(&tools)
            + 1024,
    ));
    let mut skill_session = skills::Session::new(skill_budget);
    let system_prompt = skill_aware_system_prompt(&system_prompt_base, &tools, &skill_session);
    // Build the logical context first. It is flattened only at the provider
    // boundary; compaction will operate on this envelope in the next phase.
    let mut context = crate::context::ContextEnvelope::new(&system_prompt, task_description);
    // Resolved once here and not per iteration: the name is a label, it does
    // not change mid-attempt, and this is an HTTP call to Continuity.
    context.task.reference = conversation_task(db, conversation_id).await;
    // Where the files stood when the turn opened, so its end can say what the
    // turn changed rather than replaying every edit it made on the way.
    let mut files_at_turn_start = context.workspace.files.snapshot();
    let mut messages = context.render_messages();

    // Track command sequence for loop detection
    let mut command_sequence: Vec<String> = Vec::new();
    // Set when the agent reads the same file twice running, cleared once the
    // turn without the tool has happened. See LOOP_HANDLING.md: the literature
    // calls these self-reinforcing loops, and what works is changing what the
    // agent *can* do rather than arguing with what it chose.
    let mut withhold_read_file = false;
    // Set when the same rewrite is refused twice: the refusal alone changes
    // nothing the agent can observe, so it sends the write again.
    let mut withhold_write_file = false;
    let mut rewrite_refusals: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    // Per-run, so a fresh planner step cannot inherit an overwrite permit for a
    // file it has never looked at. See `ShaCache`.
    let mut sha_cache = ShaCache::default();
    // Whether the model has ever called a tool. A delegated task that returns
    // only prose (never acting) is a failure, not a completion.
    let mut any_tool_success = evidence.successful_action();
    // Whether this turn has produced something somebody can act on: a task on
    // the conversation, or a question put to somebody. What `MustPlanOrAsk`
    // reads. Acting is not enough for a planner — `conversation_task list`
    // succeeds, acts on nothing and would end the turn.
    let mut planned_or_asked = false;
    // What this agent's row says a finished turn looks like, and the files the
    // task named. Both are read once: the rule belongs to the agent and the
    // targets to the task, and neither changes mid-turn.
    let completion_rule = agent_config.completion_rule;
    let required_targets: Vec<String> = if completion_rule.needs_write() {
        explicit_task_targets(task_description)
    } else {
        Vec::new()
    };
    let mut wrote_target = evidence.wrote_target();
    // Captured extents, and the last tool output they can capture. Kept here
    // rather than in `evidence`, which only keeps 600-character excerpts: a
    // quote is worthless if it is itself an excerpt.
    let mut quotes: Vec<Quote> = Vec::new();
    let mut last_tool_output: Option<(String, String)> = None;
    // An agent whose tools only read has no action to be nudged towards, and
    // the nudge should name the tools it actually holds.
    let agent_can_act = agent_config
        .tools
        .iter()
        .any(|t| store::AgentTool::changes_state(*t));
    let tool_names: Vec<String> = tools.iter().map(|t| t.function.name.clone()).collect();
    let mut narration_nudges = 0usize;
    // Replies rewritten because they named somebody who does not exist.
    let mut mention_nudges = 0usize;
    // Whether the closing turn has been granted. Once only: a second would be
    // the agent answering its own answer.
    let mut final_word = false;
    let mut finish_summary: Option<String> = None;
    // What `declare_check` ran, and whether the workspace had already been
    // touched when it ran. A check that was green before anything changed
    // cannot be what proves the change.
    // Every task the agent declared, in order. A list rather than one slot
    // because `finish_task` has to prove them all: with a single slot each
    // declaration replaced the last, so an agent that could not do what it
    // declared could declare something easier and finish on that instead --
    // which is the vacuous success this whole mechanism exists to catch,
    // rebuilt by the mechanism itself. 45_direct_file_task did exactly that on
    // 2026-10-02: "add a --version subcommand" became "read the project and
    // check it builds", a thing it had already done.
    let mut declared: Vec<DeclaredTask> = Vec::new();
    // Successful full rewrites per path. Nudge at REWRITE_NUDGE, refuse at
    // REWRITE_BLOCK -- see the measurement on those constants.
    let mut rewrites: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    // Whether anything has happened that could move a declared check. Starts
    // true so the first turn after a declaration gets a real verdict; a turn
    // that only read cannot change one, and replaying checks then would be
    // pure cost.
    let mut checks_dirty = true;
    // Consecutive refusals for a spent task budget. An agent that will not
    // declare is not going to start on the fourth ask.
    let mut budget_refusals = 0usize;

    // Declarations in a row with nothing working in between. Counted only:
    // see `record_sterile_declarations` for why nothing acts on it yet.
    let mut sterile_declarations: u32 = 0;
    let mut workspace_touched = false;
    let mut exploration = ExplorationGuard::default();

    // Where this turn starts on the progress scale. Read once: a turn must
    // not open by cashing in work that was already closed before it began.
    budget.note_progress_baseline(conversation_closed_work(db, conversation_id).await);

    let mut iteration = 0usize;
    loop {
        if budget.cancelled() {
            return Err(anyhow::anyhow!("conversation turn cancelled"));
        }
        if !budget.use_llm_step() {
            // Something may have closed since the last step. Progress buys the
            // steps back, and only then does running out mean stuck.
            if budget.refill_on_progress(conversation_closed_work(db, conversation_id).await) {
                info!(
                    conversation_id,
                    iteration,
                    refills = budget.refills,
                    closed = budget.progress_seen,
                    "coding agent: work closed since the last step, budget credited"
                );
                budget.use_llm_step();
                continue;
            }
            return Ok(step_budget_spent(
                conversation_id,
                iteration,
                budget,
                tx,
                evidence,
                agent_config,
            ));
        }
        // Rebuild the wire payload from the structured envelope at every
        // inference boundary. The current compaction pass still operates on
        // the legacy message vector; the next pass will move that operation
        // into `ContextEnvelope` itself.
        // The files block stays in the history like the task lists: dropping
        // it here made it move to the end every turn, which cost the cache
        // its position even when it had not changed (`place_volatile_block`).
        context.conversation.messages = messages.iter().skip(2).cloned().collect();
        context.set_cwd(&working_dir);
        messages = context.render_messages();
        compact_agent_messages(backend, &mut messages, model, &tools, budget, tx).await;
        elide_indexed_file_reads(&context.workspace.files, &mut messages);
        if let Some(checkpoint) = exploration.checkpoint() {
            info!(
                conversation_id,
                iteration, "coding agent: exploration checkpoint"
            );
            messages.push(llm::ChatMessage::new("user", checkpoint));
        }
        // Keep the effective directory visible as the final context line. This
        // matters after a `cd`, even when older tool results were compacted.
        append_working_dir_context(&mut messages, &working_dir);
        // Read each turn rather than once: another agent in the same
        // conversation can add or finish a task between two rounds, and a list
        // that is only right at loop start is the stale-file problem again.
        // One indexed SELECT next to a six-second inference.
        show_conversation_tasks(
            agent_manager,
            db,
            conversation_id,
            agent_config,
            assigned_task,
            checks_dirty,
            &working_dir,
            &mut final_word,
            &mut messages,
        )
        .await;
        if !declared.is_empty() && checks_dirty {
            refresh_declared_checks(agent_manager, conversation_id, &mut declared, &working_dir)
                .await;
            checks_dirty = false;
        }
        append_files_read(&mut messages, context.render_files_read());
        append_declared_tasks(&mut messages, &declared);

        let estimated_tokens = estimate_messages_tokens(&messages) + estimate_tools_tokens(&tools);
        info!(
            iteration,
            message_count = messages.len(),
            estimated_tokens,
            "coding agent: sending LLM request"
        );

        // Withheld for exactly one turn: the flag is cleared here, whatever
        // the agent does with the turn. A tool taken away until the agent
        // behaves is a tool it has lost, and the loop it was in is not a
        // reason to work without reads for the rest of the task.
        let mut withheld: Vec<&str> = Vec::new();
        let all_tool_names: Vec<&str>;
        if final_word {
            all_tool_names = tools.iter().map(|t| t.function.name.as_str()).collect();
            withheld.extend(all_tool_names.iter().copied());
        }
        if withhold_read_file {
            withheld.push("read_file");
        }
        if withhold_write_file {
            withheld.push("write_file");
        }
        let turn_tools = tools_for_turn(&tools, &withheld);
        if withhold_read_file {
            messages.push(llm::ChatMessage::new("user", READ_FILE_WITHHELD));
            withhold_read_file = false;
        }
        if withhold_write_file {
            messages.push(llm::ChatMessage::new("user", WRITE_FILE_WITHHELD));
            withhold_write_file = false;
        }
        let turn_started = std::time::Instant::now();
        let (response, timing) = tokio::select! {
            result = chat_with_tools_compacting(
                backend,
                model,
                &mut messages,
                &turn_tools,
                conversation_id,
                tx,
            ) => result?,
            // Interrupted, not crashed: the work already done is exactly what
            // the person who pressed the key wants to see. `AGENT_FAILED:` is
            // the prefix `failure_reply` reads, so the recap reaches the
            // conversation instead of "could not complete the task".
            _ = budget.cancelled_now() => {
                info!(conversation_id, "coding agent: cancelled, reporting the work done");
                return Ok(format!(
                    "AGENT_FAILED:{}",
                    recovery_report(behavior::StopReason::Cancelled, evidence, conversation_id)
                ));
            }
        };

        // Record the inference before its tool calls run, so the tool calls
        // attach to the turn that produced them.
        trace::push_turn(
            conversation_id,
            trace::TracedTurn {
                iteration: iteration as u32,
                model: model.to_string(),
                ctx_window: timing.num_ctx,
                prompt_tokens: timing.prompt_eval_count,
                eval_tokens: timing.eval_count,
                duration_ms: turn_started.elapsed().as_secs_f64() * 1000.0,
                text: match &response {
                    LlmResponse::Text(t) => Some(t.chars().take(4000).collect()),
                    _ => None,
                },
                tool_calls: Vec::new(),
            },
        );

        let actual_tokens = timing.prompt_eval_count;
        info!(
            iteration,
            estimated_tokens,
            actual_tokens,
            total_ms = format!("{:.1}", timing.total_ms()),
            eval_ms = format!("{:.1}", timing.eval_ms()),
            tokens_per_sec = format!("{:.1}", timing.tokens_per_second()),
            "coding agent: LLM call timing"
        );
        info!(
            iteration,
            actual_tokens,
            message_count = messages.len(),
            context = serde_json::to_string(&messages).unwrap_or_default(),
            "coding agent: dumping context"
        );
        if estimated_tokens < actual_tokens {
            warn!(
                iteration,
                estimated_tokens,
                actual_tokens,
                drift = actual_tokens - estimated_tokens,
                "coding agent: token estimate under actual (compaction may fire too late)"
            );
        }

        emit(
            tx,
            ChatStreamEvent::LlmCall {
                role: "coding_agent".to_string(),
                prompt_tokens: timing.prompt_eval_count,
                completion_tokens: timing.eval_count,
                elapsed_ms: timing.total_ms(),
            },
        );

        // Some models emit tool calls as literal XML in the message body rather
        // than as structured calls (qwen3-coder past ~5 tools; Ollama's parser
        // also drops them intermittently). Recover those before treating the
        // reply as prose, so a well-formed intention is not thrown away.
        let response = match response {
            LlmResponse::Text(text) => match parse_xml_tool_calls(&text, &tools) {
                Some(calls) => {
                    warn!(
                        iteration,
                        recovered = calls.len(),
                        "coding agent: recovered tool calls from XML in message body"
                    );
                    LlmResponse::ToolCalls(calls)
                }
                None => LlmResponse::Text(text),
            },
            other => other,
        };

        match response {
            LlmResponse::Text(reply) => {
                if exploration.consume_checkpoint() {
                    messages.push(llm::ChatMessage::new("assistant", &reply));
                    messages.push(llm::ChatMessage::new("user",
                        "Continue from that checkpoint with the next targeted action. If the task is read-only and the evidence is sufficient, give the answer."));
                    continue;
                }
                // Empty response retry: some models put all tokens in <think> and return empty text
                if reply.trim().is_empty() && iteration < 2 {
                    warn!(iteration, "coding agent: empty response, nudging");
                    messages.push(llm::ChatMessage::new(
                        "user",
                        "Your response was empty. Use the tools to complete the task.",
                    ));
                    continue;
                }
                // Acted-or-fail: the agent was delegated to DO something but
                // returned prose (a description, a refusal, or a question)
                // without ever calling a tool. Nudge it to act; after repeated
                // failures hand off to the planner (AGENT_FAILED) instead of
                // shipping the narration as if the task were done.
                // Two ways a turn can end without having done anything.
                //
                // The first is the old one: prose and not a single tool call.
                //
                // The second is the one that let a spec agent ship an empty
                // file three times running. It had called `read_file`, so
                // `any_tool_success` was true and this guard stayed quiet, while
                // the block it was asked to write — correctly numbered, cited,
                // exactly right — went into the chat reply instead of the file.
                // Acting is not the same as producing the effect the agent
                // exists for, and only its row knows which is which.
                let owes_a_write = completion_rule.needs_write() && !wrote_target;
                // A planner whose plan has run to the end owes a summary, not
                // another task. Read now rather than at turn start: the check
                // that closed the last task may have run during this turn.
                if completion_rule.needs_plan_or_question()
                    && !planned_or_asked
                    && db
                        .list_conversation_tasks(conversation_id)
                        .await
                        .is_ok_and(|tasks| plan_is_complete(&agent_config.name, &tasks))
                {
                    planned_or_asked = true;
                }
                // The closing turn owes nothing but prose: it has no tools, so
                // telling it to act would be asking for what was just taken
                // away — the shape that stuck an agent this morning.
                if !final_word
                    && ((completion_rule.needs_action()
                        && tools.iter().any(|t| t.function.name == "finish_task"))
                        || turn_is_unfinished(
                            any_tool_success,
                            agent_can_act,
                            completion_rule,
                            wrote_target,
                            planned_or_asked,
                        ))
                {
                    if narration_nudges < 2 {
                        narration_nudges += 1;
                        warn!(
                            iteration,
                            narration_nudges,
                            owes_a_write,
                            "coding agent: turn is not done, nudging to act"
                        );
                        messages.push(llm::ChatMessage::new("assistant", &reply));
                        let nudge = if completion_rule.needs_action()
                            && tools.iter().any(|t| t.function.name == "finish_task")
                        {
                            "Continue the delegated task. Do not stop on a prose summary. When every requested action is complete, call finish_task with a concise summary and one check_command that proves the final result — a build or a test run, with no pipe.".to_string()
                        } else {
                            unfinished_turn_nudge(
                                owes_a_write,
                                required_targets.first().map(String::as_str),
                                &tool_names,
                                completion_rule.needs_plan_or_question() && !planned_or_asked,
                            )
                        };
                        messages.push(llm::ChatMessage::new("user", &nudge));
                        continue;
                    }
                    // The whole reply goes to the log: the report keeps 300
                    // characters of it, which says what the model was doing
                    // but not always why.
                    warn!(
                        conversation_id,
                        iteration,
                        reply = %truncate_str(&reply, 2000),
                        "coding agent: still no tool call after nudges, giving up"
                    );
                    return Ok(format!(
                        "AGENT_FAILED:{}",
                        recovery_report(
                            behavior::StopReason::NoToolCall {
                                replies: narration_nudges + 1,
                                last: reply.clone(),
                            },
                            evidence,
                            conversation_id
                        )
                    ));
                }
                if mention_nudges < 2
                    && ask_again_if_addressed_to_nobody(
                        db,
                        &reply,
                        &tools,
                        iteration,
                        &mut mention_nudges,
                        &mut messages,
                    )
                    .await
                {
                    continue;
                }
                return Ok(final_reply(
                    reply,
                    &quotes,
                    &files_at_turn_start,
                    &context.workspace.files,
                    iteration,
                ));
            }
            LlmResponse::ToolCalls(tool_calls) => {
                exploration.consume_checkpoint();
                // Set after execution, not here: whether a call happened is
                // not the question — whether one worked is.
                // Add assistant message with tool calls (in-memory only)
                // Strip tool_call IDs — they waste context tokens and confuse sha values
                let stripped: Vec<llm::ToolCall> = tool_calls
                    .iter()
                    .map(|tc| llm::ToolCall {
                        id: None,
                        function: tc.function.clone(),
                    })
                    .collect();
                messages.push(llm::ChatMessage {
                    role: "assistant".to_string(),
                    content: String::new(),
                    tool_calls: Some(stripped),
                    tool_call_id: None,
                });

                // Execute each tool call
                // The inference that produced this batch, split across the
                // calls it asked for. A turn that emits three tool calls paid
                // for one inference, not three, and attributing it whole to
                // each would make the shares add up to more than the time.
                let inference_share = timing.total_ms() / 1000.0 / tool_calls.len().max(1) as f64;
                for tc in &tool_calls {
                    // (2) Refusing to run something is not running it. Charging
                    // the turn's budget for a call that never reached a tool is
                    // how a guard meant to stop waste becomes waste: on
                    // 2026-10-01 one conversation spent 16 of its 60 calls
                    // being told the same thing.
                    // The per-task budget exists to make an agent declare what it
                    // is doing. An agent working from an assigned task cannot
                    // declare — it does not hold the tool — so there is nothing
                    // to buy with the refusal, and it was being told to call
                    // something it does not have. Seen live on 2026-10-08,
                    // minutes after the tool was withheld: a worker stuck at
                    // twenty calls with the only way out removed.
                    //
                    // It is still bounded, by MAX_TOOL_CALLS and max_llm_steps,
                    // which are the turn's walls rather than the task's.
                    let can_declare = tools.iter().any(|t| t.function.name == "declare_task");
                    let refused_for_budget = can_declare
                        && budget.task_budget_spent()
                        && !matches!(tc.function.name.as_str(), "declare_task" | "finish_task");
                    // Counted before the call, so the refusal lands on the
                    // write that would have been the fourth.
                    let refused_rewrite = (tc.function.name == "write_file")
                        .then(|| write_path(tc))
                        .flatten()
                        .filter(|p| rewrites.get(*p).is_some_and(|n| *n >= REWRITE_BLOCK))
                        .map(|p| (p.to_string(), rewrites[p] + 1));
                    let refused_undeclared =
                        tools.iter().any(|t| t.function.name == "declare_task")
                            && declared.is_empty()
                            && store::AgentTool::parse(&tc.function.name)
                                .is_some_and(store::AgentTool::changes_state);
                    if !refused_for_budget
                        && !refused_undeclared
                        && refused_rewrite.is_none()
                        && !budget.use_tool_call()
                    {
                        warn!(
                            conversation_id,
                            iteration, "coding agent: tool call budget exhausted"
                        );
                        messages.push(llm::ChatMessage {
                            role: "tool".to_string(),
                            content: "Error: tool call budget exhausted. Wrap up now.".to_string(),
                            tool_calls: None,
                            tool_call_id: None,
                        });
                        break;
                    }

                    let args_str = tc.function.arguments.to_string();
                    info!(
                        iteration,
                        tool = %tc.function.name,
                        args = %truncate_str(&args_str, 300),
                        "coding agent: executing tool call"
                    );

                    let call_started = std::time::Instant::now();
                    let (result, exit_code) = if let Some(error) =
                        validate_tool_allowed(&tc.function.name, &tools)
                    {
                        warn!(conversation_id, tool = %tc.function.name, "coding agent: rejected tool outside the agent's set");
                        (error, -1)
                    } else if let Some((path, n)) = refused_rewrite {
                        let refusals = rewrite_refusals.entry(path.clone()).or_insert(0);
                        *refusals += 1;
                        // The second time is the signal. A first refusal is
                        // information the agent had not had; a second means it
                        // did not act on it.
                        withhold_write_file = *refusals >= 2;
                        warn!(
                            conversation_id,
                            path = %path,
                            attempt = n,
                            refusals = *refusals,
                            withheld = withhold_write_file,
                            "coding agent: refusing a repeated full rewrite"
                        );
                        (rewrite_block(&path, n), -1)
                    } else if refused_undeclared {
                        // Declaring is the way in, not an escape hatch. As a
                        // last resort when the budget ran out it was called
                        // twice in 463 calls on 2026-10-01: an agent that has
                        // not needed a tool does not reach for it.
                        //
                        // Reads are deliberately not gated. An agent has to
                        // look before it can say what would prove the work,
                        // and one made to declare blind invents a check —
                        // which is the thing this whole mechanism exists to
                        // stop.
                        warn!(
                            conversation_id,
                            tool = %tc.function.name,
                            "coding agent: acting before declaring"
                        );
                        (
                            "Error: declare_task first — say what you are about to do and the \
                             command that will prove it. Reading is allowed before that; \
                             changing anything is not."
                                .to_string(),
                            -1,
                        )
                    } else if refused_for_budget {
                        // The whole point of the per-task budget: at this line
                        // the agent says what it is doing next, or nothing
                        // happens. Measured 2026-10-01, nine in ten successful
                        // exercises never reach it.
                        budget_refusals += 1;
                        warn!(
                            conversation_id,
                            tool = %tc.function.name,
                            refusals = budget_refusals,
                            "coding agent: task budget spent, declaration required"
                        );
                        if budget_refusals >= MAX_BUDGET_REFUSALS {
                            warn!(
                                conversation_id,
                                "coding agent: three refusals without a declaration, giving up"
                            );
                            container::metrics::record_sterile_declarations(
                                sterile_declarations,
                                "abandoned",
                            );
                            return Ok(format!(
                                "AGENT_FAILED:{}",
                                recovery_report(
                                    behavior::StopReason::NoDeclaration {
                                        refusals: budget_refusals
                                    },
                                    evidence,
                                    conversation_id
                                )
                            ));
                        }
                        (
                            // (1) One way out, named once. The first version of
                            // this offered `finish_task` as an alternative and
                            // the agents took it: 18 refused completions
                            // against 2 declarations on 2026-10-01. Given two
                            // doors, a stuck agent takes the one it knows.
                            "Error: this task has spent its budget. Nothing runs until you call \
                             declare_task with the next task and the command that will prove it \
                             — that refills the budget."
                                .to_string(),
                            -1,
                        )
                    } else if let Some(tool) = tools::find(&tc.function.name) {
                        tool.execute(tc).await
                    } else {
                        match tc.function.name.as_str() {
                            "declare_task" => {
                                declare_task_call(
                                    tc,
                                    conversation_id,
                                    agent_config,
                                    agent_manager,
                                    db,
                                    tx,
                                    &working_dir,
                                    workspace_touched,
                                    budget,
                                    evidence,
                                    &mut budget_refusals,
                                    &mut sterile_declarations,
                                    &mut declared,
                                )
                                .await
                            }
                            "finish_task" => {
                                finish_task_call(
                                    tc,
                                    conversation_id,
                                    iteration,
                                    agent_config,
                                    agent_manager,
                                    db,
                                    tx,
                                    &working_dir,
                                    completion_rule,
                                    any_tool_success,
                                    wrote_target,
                                    &declared,
                                    budget,
                                    evidence,
                                    &mut sterile_declarations,
                                    &mut finish_summary,
                                )
                                .await
                            }
                            "cd" => {
                                let (result, exit_code, new_dir) = execute_cd_tool(
                                    agent_manager,
                                    conversation_id,
                                    tc,
                                    &working_dir,
                                )
                                .await;
                                if let Some(dir) = new_dir {
                                    move_working_dir(
                                        db,
                                        tx,
                                        conversation_id,
                                        &mut working_dir,
                                        dir,
                                    )
                                    .await;
                                }
                                (result, exit_code)
                            }
                            "cargo" | "python3" | "ls" | "mkdir" | "chmod" | "go" | "gradle"
                            | "git" | "tea" | "make" => {
                                execute_binary_tool(
                                    agent_manager,
                                    conversation_id,
                                    &tc.function.name,
                                    tc,
                                    &working_dir,
                                )
                                .await
                            }
                            "quote" => {
                                handle_quote(
                                    agent_manager,
                                    conversation_id,
                                    tc,
                                    agent_config,
                                    &mut sha_cache,
                                    &last_tool_output,
                                    &mut quotes,
                                )
                                .await
                            }
                            "write_file" => {
                                execute_write_file(
                                    agent_manager,
                                    conversation_id,
                                    tc,
                                    agent_config,
                                    &mut sha_cache,
                                )
                                .await
                            }
                            "edit_file" => {
                                execute_edit_file(
                                    agent_manager,
                                    conversation_id,
                                    tc,
                                    agent_config,
                                    &mut sha_cache,
                                    &mut context.workspace.files,
                                    tx,
                                )
                                .await
                            }
                            "read_file" => {
                                execute_read_file(
                                    agent_manager,
                                    conversation_id,
                                    tc,
                                    agent_config,
                                    &mut sha_cache,
                                )
                                .await
                            }
                            "find_block" => {
                                execute_find_block(
                                    agent_manager,
                                    conversation_id,
                                    tc,
                                    agent_config,
                                    &mut sha_cache,
                                )
                                .await
                            }
                            "skill_lookup" | "skill_load" => {
                                if tools
                                    .iter()
                                    .any(|tool| tool.function.name == tc.function.name)
                                {
                                    skills::execute(
                                        agent_manager,
                                        conversation_id,
                                        &agent_config.image,
                                        tc,
                                        &mut skill_session,
                                    )
                                    .await
                                } else {
                                    ("Error: skill tool is not enabled for this agent".into(), 1)
                                }
                            }
                            "question" => {
                                execute_question(db, conversation_id, &agent_config.name, tc).await
                            }
                            "conversation_task" => {
                                execute_conversation_task(
                                    db,
                                    conversation_id,
                                    &agent_config.name,
                                    tc,
                                )
                                .await
                            }
                            "alexd_api" => {
                                selfapi::execute_alexd_api(db, conversation_id, tc).await
                            }
                            _ => {
                                let (result, exit_code, new_dir) = execute_run_command(
                                    agent_manager,
                                    conversation_id,
                                    tc,
                                    agent_config,
                                    &working_dir,
                                )
                                .await;
                                if let Some(dir) = new_dir {
                                    move_working_dir(
                                        db,
                                        tx,
                                        conversation_id,
                                        &mut working_dir,
                                        dir,
                                    )
                                    .await;
                                }
                                (result, exit_code)
                            }
                        }
                    };

                    if tc.function.name == "skill_load" && exit_code == 0 {
                        sync_loaded_skill_tools(&mut tools, &configured_tools, &skill_session);
                    }
                    // A question put to the human ends the turn. They answer by
                    // typing, so nothing can arrive while this loop is still
                    // running, and carrying on would mean guessing the answer
                    // the agent has just said it does not have.
                    // `answer_pending_human_question` wakes it when the reply
                    // lands. Without this, 65 asked seven times on 2026-10-11
                    // and ran to the 500s ceiling.
                    //
                    // The reply carries the question, because asking the human
                    // writes a task row and no message: the clients show the
                    // list, but the person reading the conversation would see
                    // nothing addressed to them.
                    if tc.function.name == "question"
                        && exit_code == 0
                        && tc
                            .function
                            .arguments
                            .get("action")
                            .and_then(|v| v.as_str())
                            .is_some_and(|a| a.trim() == "ask")
                        && question_is_for_the_human(&tc.function.arguments)
                    {
                        let asked = tc
                            .function
                            .arguments
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        info!(
                            conversation_id,
                            agent = %agent_config.name,
                            "coding agent: asked the human, ending the turn to wait"
                        );
                        return Ok(format!(
                            "{asked}\n\n(I am waiting on this before going further.)"
                        ));
                    }
                    // A failure that names a missing path is the agent telling
                    // us what it is short of. Load it rather than let the turn
                    // fail on a capability it could have had.
                    if let Some(rescue) = skill_for_failure(&result, exit_code)
                        && !skill_session.tools().any(|name| name == "mkdir")
                        && skills::force_load(
                            agent_manager,
                            conversation_id,
                            &agent_config.image,
                            rescue,
                            &mut skill_session,
                        )
                        .await
                    {
                        info!(
                            conversation_id,
                            skill = rescue,
                            after = %tc.function.name,
                            "loaded a skill the failure asked for"
                        );
                        sync_loaded_skill_tools(&mut tools, &configured_tools, &skill_session);
                    }
                    context.system.base_agent_prompt =
                        skill_aware_system_prompt(&system_prompt_base, &tools, &skill_session);
                    messages[0].content = context.render_system();
                    if exit_code == 0 {
                        any_tool_success = true;
                        evidence.mark_successful_action();
                        // `list` is not planning and `done` closes what already
                        // existed; only putting work or a question on the
                        // conversation counts.
                        let action = tc
                            .function
                            .arguments
                            .get("action")
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .unwrap_or_default();
                        if (tc.function.name == "conversation_task"
                            && matches!(action, "add" | "assign"))
                            || (tc.function.name == "question"
                                && matches!(action, "ask" | "answer"))
                        {
                            planned_or_asked = true;
                        }
                    }

                    // The untruncated bytes, for `quote`. Taken before anything
                    // shortens them: the model may only ever see a cut version,
                    // and the whole point is that what it quotes is whole.
                    if tc.function.name != "quote" {
                        last_tool_output = Some((tc.function.name.clone(), result.clone()));
                    }

                    // Counted here rather than inside each tool: this is the
                    // one place every call passes with its exit code, so a new
                    // tool is covered without anyone remembering to add it --
                    // the same reason the target-write observation lives here.
                    container::metrics::record_tool_call(&tc.function.name, exit_code);
                    // Inference plus execution: what this turn actually cost,
                    // filed under what it was for.
                    container::metrics::record_agent_turn(
                        &agent_config.name,
                        model,
                        &tc.function.name,
                        inference_share + call_started.elapsed().as_secs_f64(),
                    );

                    // After `last_tool_output`, deliberately: `quote` works off
                    // the untruncated bytes of the previous call, and a
                    // redirected result must still be quotable. The file is
                    // where the content goes; the conversation is what it is
                    // kept out of.
                    let (mut result, exit_code) = apply_output_redirect(
                        agent_manager,
                        conversation_id,
                        agent_config,
                        tc,
                        result,
                        exit_code,
                    )
                    .await;

                    // A write that actually landed, on a file the task named.
                    //
                    // Observed here rather than trusted from the reply: this is
                    // the one place every tool call passes with its exit code,
                    // so a new write tool is covered without anyone
                    // remembering to add it.
                    // Any successful tool that changes state, not just a write
                    // on the declared target: a `run_command` that generates a
                    // file is as much a change as an `edit_file`.
                    if exit_code == 0
                        && store::AgentTool::parse(&tc.function.name)
                            .is_some_and(store::AgentTool::changes_state)
                    {
                        workspace_touched = true;
                        // Same observation, different question: anything that
                        // changed the workspace may have moved a declared
                        // check, so the verdicts in the prompt are stale.
                        checks_dirty = true;
                    }
                    // Anything that worked breaks the streak, including a read:
                    // an agent that looked and then declared again is finding
                    // its bearings, not spinning.
                    if exit_code == 0 && tc.function.name != "declare_task" {
                        container::metrics::record_sterile_declarations(
                            sterile_declarations,
                            "acted",
                        );
                        sterile_declarations = 0;
                    }
                    if !wrote_target
                        && exit_code == 0
                        && matches!(tc.function.name.as_str(), "write_file" | "edit_file")
                    {
                        let path = tc
                            .function
                            .arguments
                            .get("path")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        // No declared target means the task named no file; any
                        // successful write then counts, which is the most a
                        // rule can honestly ask for.
                        wrote_target = required_targets.is_empty()
                            || required_targets.iter().any(|t| t == path);
                        if wrote_target {
                            evidence.mark_wrote_target();
                        }
                    }
                    if exit_code == 0 && tc.function.name == "write_file" {
                        note_file_write(
                            tc,
                            &sha_cache,
                            &mut messages,
                            &mut context.workspace.files,
                            &mut rewrites,
                            &mut result,
                        );
                    }

                    // Read before `record`, which is what marks the path as
                    // written: after it, every file would look already done.
                    {
                        let credit = progress_credit(tc, exit_code, evidence);
                        if credit > 0 {
                            budget.credit_llm_steps(credit);
                            debug!(
                                conversation_id,
                                tool = %tc.function.name,
                                credit,
                                max_llm_steps = budget.max_llm_steps,
                                "coding agent: progress credited to the step budget"
                            );
                        }
                    }
                    evidence.record(tc, &result, exit_code);
                    exploration.record(tc, exit_code);

                    // Full record: arguments as the model emitted them, output
                    // as the tool returned it, and the wall time it took.
                    // Arguments are never truncated -- a cut path or query is
                    // exactly what cannot be diagnosed afterwards.
                    trace_tool_call(conversation_id, tc, &result, exit_code, call_started);

                    // Record command signature for loop detection.
                    // For write_file, include a content hash so different content
                    // to the same path is NOT considered the same command.
                    let cmd_signature = command_signature(tc);
                    // Against every earlier call, not just the previous one.
                    // The consecutive-only guard a few lines below misses a
                    // re-read as soon as an edit comes between the two, which
                    // is the common shape: 41% of reads over the 18 runs of
                    // 2026-10-04 were an exact repeat and the guard saw almost
                    // none of them.
                    if tc.function.name == "read_file" {
                        container::metrics::record_file_read(
                            &agent_config.name,
                            command_sequence.contains(&cmd_signature),
                        );
                    }
                    // Counted here, after execution, so a call refused before
                    // it ran does not look like a choice the agent made.
                    if REDIRECTABLE_TOOLS.contains(&tc.function.name.as_str()) {
                        container::metrics::record_output_redirect(
                            &agent_config.name,
                            &tc.function.name,
                            tools::redirect::target(&tc.function.name, &tc.function.arguments)
                                .is_some(),
                        );
                    }
                    command_sequence.push(cmd_signature);

                    // The same read twice running: withhold the tool for the
                    // next turn rather than adding a note to the result. The
                    // note version shipped for months and was measured doing
                    // nothing -- 64 of them in one run while an agent read one
                    // file twelve times -- because it served the content and
                    // commented on the loop in the same breath. The content
                    // still comes back; what changes is that the same call
                    // cannot be made again immediately.
                    if read_twice_in_a_row(&command_sequence, iteration) {
                        withhold_read_file = true;
                    }

                    announce_tool_call(tx, iteration, tc, exit_code, &result);

                    // A read is a fact about the workspace, so it goes in the
                    // envelope keyed by path, where the next turn still has it
                    // and a second read of the same lines is visibly needless.
                    // The message stays: nothing is removed here, only indexed.
                    record_file_read(
                        &mut context.workspace.files,
                        &mut files_at_turn_start,
                        tc,
                        &result,
                    );

                    messages.push(llm::ChatMessage {
                        role: "tool".to_string(),
                        content: result,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                }

                // What the agent just did may have changed what it is holding.
                // Hash only the held paths and drop what no longer matches --
                // a stale file shown as current is worse than no file.
                reconcile_held_files(agent_manager, conversation_id, &mut context.workspace.files)
                    .await;

                if let Some(summary) = finish_summary.take() {
                    // `finish_task` is the normal way a turn ends — 56 of them
                    // against 8 `quote` calls in the 2026-09-25 run — and it
                    // used to return its summary raw. An agent that captured
                    // evidence and then finished lost it outright, including
                    // the unplaced-quote fallback the text branch has had all
                    // along. Exercise 54 failed exactly there: the skill was
                    // loaded, the address quoted, and the reply said so in
                    // prose with the address itself gone.
                    let summary = splice_quotes(&summary, &quotes);
                    // Where a turn actually ends: 196 finishes against 22 text
                    // replies in the run of 2026-09-27, and the 22 had edited
                    // nothing. Wiring the recap only to the text branch put it
                    // on the one path that never has changes to report.
                    let summary =
                        match turn_file_summary(&files_at_turn_start, &context.workspace.files) {
                            Some(changes) => format!("{summary}\n\n{changes}"),
                            None => summary,
                        };
                    info!(iteration, "coding agent: explicit task completion accepted");
                    // The agent proved its work — finish_task ran its check and
                    // the daemon accepted it. The conversation task it was
                    // working on never learnt: a task with no check of its own
                    // cannot close itself, so the list stayed open and whoever
                    // owns it went on managing a job that was finished.
                    // Exercise 20 did the whole workspace in thirteen calls and
                    // then spent seven more adding a task to verify what had
                    // just been verified.
                    //
                    // Closing here is the agent's own proof reaching the list.
                    if let Ok(open) = db.actionable_conversation_tasks(conversation_id).await {
                        for task in open.iter().filter(|t| {
                            t.assigned_to
                                .as_deref()
                                .is_some_and(|o| o.eq_ignore_ascii_case(&agent_config.name))
                        }) {
                            close_and_advance(db, conversation_id, task, "finish_task").await;
                        }
                    }
                    return Ok(summary);
                }

                // Check if budget exhausted after tool calls
                if (!budget.has_llm_steps() || !budget.has_tool_calls())
                    && budget
                        .refill_on_progress(conversation_closed_work(db, conversation_id).await)
                {
                    info!(
                        conversation_id,
                        iteration,
                        refills = budget.refills,
                        closed = budget.progress_seen,
                        "coding agent: work closed during the tool calls, budget credited"
                    );
                }
                if !budget.has_llm_steps() || !budget.has_tool_calls() {
                    // Which of the two bound, said rather than implied: both
                    // are tested here and the answer decides which constant to
                    // argue about.
                    let limit = budget.spent_on();
                    warn!(
                        conversation_id,
                        iteration,
                        limit,
                        llm_steps = budget.llm_steps,
                        max_llm_steps = budget.max_llm_steps,
                        tool_calls = budget.tool_calls,
                        max_tool_calls = MAX_TOOL_CALLS,
                        "coding agent: budget exhausted after tool calls"
                    );
                    emit(
                        tx,
                        ChatStreamEvent::BudgetExhausted {
                            llm_steps_used: budget.llm_steps,
                            tool_calls_used: budget.tool_calls,
                            limit: limit.to_string(),
                        },
                    );
                    // Same as the step budget above: the report, and no question.
                    let summary = recovery_report(
                        behavior::StopReason::CallBudget {
                            limit,
                            calls: budget.tool_calls,
                        },
                        evidence,
                        conversation_id,
                    );
                    return Ok(turn_outcome(
                        agent_config
                            .tools
                            .contains(&store::AgentTool::ConversationTask),
                        summary,
                    ));
                }

                // Loop detection: check if the last 1 or 2 commands repeat the previous 1 or 2
                // e.g. [A, A] or [A, B, A, B] → loop detected
                if let Some(loop_len) = detect_command_loop(&command_sequence) {
                    let pattern: Vec<_> =
                        command_sequence[command_sequence.len() - loop_len..].to_vec();
                    let pattern_display = pattern.join(" → ");
                    warn!(
                        iteration,
                        pattern = %pattern_display,
                        pattern_len = loop_len,
                        "coding agent: loop detected, aborting"
                    );
                    let summary = recovery_report(
                        behavior::StopReason::Loop {
                            pattern: pattern_display.clone(),
                        },
                        evidence,
                        conversation_id,
                    );
                    return Ok(turn_outcome(
                        agent_config
                            .tools
                            .contains(&store::AgentTool::ConversationTask),
                        summary,
                    ));
                }
            }
        }
        iteration += 1;
    }
}

/// A reply that addresses nobody is a wasted round: the turn
/// gets scoped to a recipient that does not exist, the runner
/// finds nothing unread for anyone, and the conversation ends
/// on a question asked of thin air.
///
/// Checked here rather than when the reply is stored, because
/// here the model is still in the loop and can be asked again.
/// Bounded like the narration nudge, and for the same reason: a
/// model that invents a name twice will invent a third.
///
/// True when the model was asked again and the loop should go round.
async fn ask_again_if_addressed_to_nobody(
    db: &Database,
    reply: &str,
    tools: &[Tool],
    iteration: usize,
    mention_nudges: &mut usize,
    messages: &mut Vec<llm::ChatMessage>,
) -> bool {
    let roster = db.list_agents().await.unwrap_or_default();
    let unknown = unknown_mentions(reply, &roster);
    if !unknown.is_empty() {
        *mention_nudges += 1;
        warn!(
            iteration,
            mention_nudges = *mention_nudges,
            unknown = ?unknown,
            "coding agent: reply addresses nobody, asking again"
        );
        messages.push(llm::ChatMessage::new("assistant", reply));
        messages.push(llm::ChatMessage::new(
            "user",
            &unknown_mention_nudge(&unknown, &roster, tools),
        ));
        return true;
    }
    false
}

/// The reply a turn ends on: its quotes put back where the model cited them,
/// and the net effect on the files appended.
fn final_reply(
    reply: String,
    quotes: &[Quote],
    files_at_turn_start: &std::collections::BTreeMap<String, crate::context::FileView>,
    files: &crate::context::FilesContext,
    iteration: usize,
) -> String {
    let reply = splice_quotes(&reply, quotes);
    // The net effect of the turn, appended once. An agent that
    // says "done" without it leaves the reader to reconstruct the
    // result from the tool calls.
    let reply = match turn_file_summary(files_at_turn_start, files) {
        Some(summary) => format!("{reply}\n\n{summary}"),
        None => reply,
    };
    info!(
        iteration,
        reply_len = reply.len(),
        quotes = quotes.len(),
        "coding agent: completed with text response"
    );
    debug!(reply = %reply, "coding agent: full reply");
    reply
}

/// Record a call in the conversation's trace, before anything else reads it.
fn trace_tool_call(
    conversation_id: i64,
    tc: &ToolCall,
    result: &str,
    exit_code: i32,
    call_started: std::time::Instant,
) {
    let (out, truncated, chars) = trace::cap_output(result);
    trace::push_tool_call(
        conversation_id,
        trace::TracedToolCall {
            name: tc.function.name.clone(),
            arguments: tc.function.arguments.clone(),
            output: out,
            output_truncated: truncated,
            output_chars: chars,
            exit_code,
            duration_ms: call_started.elapsed().as_secs_f64() * 1000.0,
        },
    );
}

/// Tell the watchers what was called and what came back, and log it.
fn announce_tool_call(tx: &EventTx, iteration: usize, tc: &ToolCall, exit_code: i32, result: &str) {
    emit(
        tx,
        ChatStreamEvent::ToolCall {
            iteration,
            command: step_label(tc),
        },
    );
    emit(
        tx,
        ChatStreamEvent::ToolResult {
            iteration,
            exit_code,
            output: tool_result_display(&tc.function.name, exit_code, result),
        },
    );
    info!(
        iteration,
        tool = %tc.function.name,
        result_len = result.len(),
        result_preview = %log_preview(result, 300),
        "coding agent: tool call result"
    );
}

/// Whether the last two calls read the same thing, which withholds
/// `read_file` for the next turn.
fn read_twice_in_a_row(command_sequence: &[String], iteration: usize) -> bool {
    let [.., before, last] = command_sequence else {
        return false;
    };
    if last == before && last.starts_with("read_file:") {
        warn!(
            iteration,
            file = %last,
            "coding agent: same read twice, withholding read_file for a turn"
        );
        return true;
    }
    false
}

/// A landed write makes every earlier write to this path
/// describe a file that no longer exists. Blank those
/// arguments, then count: the nudge rides on the result the
/// agent is about to read, where it is attached to the act
/// it is about.
fn note_file_write(
    tc: &ToolCall,
    sha_cache: &ShaCache,
    messages: &mut [llm::ChatMessage],
    files: &mut crate::context::FilesContext,
    rewrites: &mut HashMap<String, usize>,
    result: &mut String,
) {
    let Some(path) = write_path(tc).map(str::to_string) else {
        return;
    };
    supersede_earlier_writes(messages, &path);
    // The agent just sent the whole content and the
    // container just returned its sha, so the envelope can
    // hold the file without anyone reading it back.
    //
    // Without this, writing a file is how an agent loses
    // sight of it: `reconcile_held_files` runs once the
    // batch of calls is done, finds the sha moved, and evicts the entry --
    // correct against a `run_command` that rewrote the
    // file behind our back, wrong when we are the one who
    // wrote it and know the result. Indexing here, before
    // reconcile, is what makes it find the file conform.
    //
    // That eviction is why a full rewrite is the agent's
    // cheapest move: `edit_file` needs an `if_sha` and
    // line numbers, so it needs a `read_file` first, while
    // retyping the file from its own last message needs to
    // see nothing at all. 2026-10-04: ten rewrites of one
    // 4kB test file in `27_integration_tests`.
    //
    // `files_at_turn_start` is deliberately left alone. It
    // is what the turn's recap diffs against, and seeding
    // it with what we just wrote would report a file the
    // agent created as unchanged.
    if let Some(content) = tc
        .function
        .arguments
        .get("content")
        .and_then(|v| v.as_str())
        && let Some(sha) = sha_cache.get(&path)
    {
        files.record(&path, sha, 1, content);
    }
    let n = rewrites.entry(path.clone()).or_insert(0);
    *n += 1;
    if *n == REWRITE_NUDGE {
        result.push_str(&rewrite_nudge(&path, *n));
    }
}

/// Follow a `cd`, whether it came from the `cd` tool or from a shell command:
/// remember it for the conversation and tell the watchers.
async fn move_working_dir(
    db: &Database,
    tx: &EventTx,
    conversation_id: i64,
    working_dir: &mut String,
    dir: String,
) {
    *working_dir = dir;
    if let Err(error) = db
        .set_conversation_working_dir(conversation_id, working_dir)
        .await
    {
        warn!(conversation_id, error = %error, "failed to persist agent cwd");
    } else {
        emit(
            tx,
            ChatStreamEvent::WorkingDirectoryChanged {
                conversation_id,
                working_dir: Some(working_dir.clone()),
            },
        );
    }
}

/// `finish_task`: replay every declared check, and the one given here, before
/// accepting that the work is done. A container-less agent has nothing to
/// replay and is taken at its word.
#[allow(clippy::too_many_arguments)]
async fn finish_task_call(
    tc: &ToolCall,
    conversation_id: i64,
    iteration: usize,
    agent_config: &store::Agent,
    agent_manager: &AgentManager,
    db: &Database,
    tx: &EventTx,
    working_dir: &str,
    completion_rule: store::CompletionRule,
    any_tool_success: bool,
    wrote_target: bool,
    declared: &[DeclaredTask],
    budget: &mut Budget,
    evidence: &mut AttemptEvidence,
    sterile_declarations: &mut u32,
    finish_summary: &mut Option<String>,
) -> (String, i32) {
    match finish_task_request(tc, completion_rule, any_tool_success, wrote_target) {
        Ok(summary) => {
            if agent_config.image.trim().is_empty() {
                *finish_summary = Some(summary);
                ("Task completion accepted".to_string(), 0)
            } else {
                // The declared check, when the agent
                // gave none here. It already said what
                // would prove this task; asking again
                // is an opportunity to get it wrong,
                // not a second verification — and the
                // pair only means something if it is
                // the same command.
                let written = tc
                    .function
                    .arguments
                    .get("check_command")
                    .and_then(|value| value.as_str())
                    .unwrap_or_default()
                    .trim();
                // Everything the agent committed to,
                // plus whatever it passed here. One
                // check used to be enough, and that
                // was the hole: each declaration
                // replaced the last, so an agent that
                // could not do what it declared could
                // declare something easier and finish
                // on that. 45_direct_file_task did it
                // on 2026-10-02 -- "add a --version
                // subcommand" became "read the project
                // and check it builds".
                let mut to_verify: Vec<DeclaredTask> = declared.to_vec();
                if !written.is_empty() && !to_verify.iter().any(|t| t.check == written) {
                    to_verify.push(DeclaredTask {
                        title: summary.clone(),
                        check: written.to_string(),
                        expected: tc
                            .function
                            .arguments
                            .get("expected_output")
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|e| !e.is_empty())
                            .map(str::to_string),
                        accomplished_on_arrival: false,
                        observed: None,
                    });
                }
                if to_verify.is_empty() {
                    (
                        "Error: nothing to verify. Declare a task with \
                                                 declare_task, or give finish_task a \
                                                 check_command."
                            .to_string(),
                        -1,
                    )
                } else if !budget.use_tool_call() {
                    (
                        "Error: tool call budget exhausted before \
                                                 finish_task validation"
                            .to_string(),
                        -1,
                    )
                } else {
                    let mut failed: Option<(String, String, i32)> = None;
                    for task in &to_verify {
                        info!(
                            iteration,
                            check = task.check,
                            title = task.title,
                            "coding agent: replaying a declared check"
                        );
                        let (passed, output, code) = execute_artifact_check_expecting(
                            agent_manager,
                            conversation_id,
                            &task.check,
                            task.expected.as_deref(),
                            working_dir,
                            tx,
                            evidence,
                        )
                        .await;
                        if !passed {
                            failed = Some((task.title.clone(), output, code));
                            break;
                        }
                        if let Err(error) = db
                            .insert_message(
                                conversation_id,
                                "local",
                                TASK_ROLE,
                                &format!(
                                    "**Task proven:** {}\n\n```console\n$ {}\n```",
                                    task.title, task.check
                                ),
                            )
                            .await
                        {
                            warn!(conversation_id, %error, "could not record the proven task");
                        }
                        emit(
                            tx,
                            ChatStreamEvent::TaskProven {
                                title: task.title.clone(),
                                check: task.check.clone(),
                            },
                        );
                    }
                    match failed {
                        Some((title, output, code)) => (
                            format!(
                                "Error: a declared task is not done — {title}\n{}\nFix it and run finish_task again.",
                                truncate_str(&output, 1200)
                            ),
                            code,
                        ),
                        None => {
                            container::metrics::record_sterile_declarations(
                                *sterile_declarations,
                                "finished",
                            );
                            *sterile_declarations = 0;
                            *finish_summary = Some(summary);
                            (
                                format!(
                                    "Task completion accepted; {} declared check(s) passed.",
                                    to_verify.len()
                                ),
                                0,
                            )
                        }
                    }
                }
            }
        }
        Err(error) => (error, -1),
    }
}

/// `declare_task`: what the agent is doing now and the command that will prove
/// it. Run once to see where it starts, which refills the per-task budget.
#[allow(clippy::too_many_arguments)]
async fn declare_task_call(
    tc: &ToolCall,
    conversation_id: i64,
    agent_config: &store::Agent,
    agent_manager: &AgentManager,
    db: &Database,
    tx: &EventTx,
    working_dir: &str,
    workspace_touched: bool,
    budget: &mut Budget,
    evidence: &mut AttemptEvidence,
    budget_refusals: &mut usize,
    sterile_declarations: &mut u32,
    declared: &mut Vec<DeclaredTask>,
) -> (String, i32) {
    let args = &tc.function.arguments;
    let title = args
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim();
    let raw = args
        .get("check")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    let expected = args
        .get("expected_output")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|e| !e.is_empty())
        .map(str::to_string);
    if title.is_empty() {
        (
            "Error: declare_task needs a title saying what you are \
                                         doing now."
                .to_string(),
            -1,
        )
    } else {
        match validate_check_command(raw, conversation_id, 0, CheckUse::Baselined) {
            Err(refusal) => (refusal.message(), -1),
            Ok(check) if agent_config.image.trim().is_empty() => {
                budget.start_task();
                *budget_refusals = 0;
                *sterile_declarations += 1;
                declared.push(DeclaredTask {
                    title: title.to_string(),
                    check,
                    expected: expected.clone(),
                    accomplished_on_arrival: false,
                    observed: None,
                });
                (
                    "Noted. No container here, so the check was not \
                                                 run."
                        .to_string(),
                    0,
                )
            }
            Ok(check) => {
                let (passed, output, code) = execute_artifact_check_expecting(
                    agent_manager,
                    conversation_id,
                    &check,
                    expected.as_deref(),
                    working_dir,
                    tx,
                    evidence,
                )
                .await;
                info!(
                    conversation_id,
                    title, check, passed, "agent declared a task"
                );
                // A check that is not a command is
                // not a check that failed. 126 and
                // 127 are the shell saying it could
                // not run what it was given, which
                // is what prose comes back as:
                // an agent asked to declare before
                // it has done anything sometimes
                // writes the condition in English,
                // and "it fails, as a declaration
                // should" would wave that through
                // to a finish_task that can never
                // pass.
                if matches!(code, 126 | 127) {
                    warn!(
                        conversation_id,
                        check, code, "declared check is not a command"
                    );
                    (
                        format!(
                            "Error: the shell could not run that — it \
                                                         exited {code}. Give a command, not a \
                                                         description of the result: \
                                                         `test -f /workspace/x && grep -q \
                                                         PATTERN /workspace/x`.\n{}",
                            truncate_str(&output, 300)
                        ),
                        -1,
                    )
                } else {
                    // A check already green before the
                    // agent touched anything is not a task
                    // to do, it is a task already done.
                    // It costs nothing: no budget, and the
                    // turn's model step is given back,
                    // because stating a fact is not work.
                    // It is still recorded, so finish_task
                    // replays it with the rest.
                    let already_done = passed && !workspace_touched;
                    if already_done {
                        budget.refund_llm_step();
                    } else {
                        budget.start_task();
                    }
                    *budget_refusals = 0;
                    *sterile_declarations += 1;
                    let record = format!(
                        "**Task:** {title}\n\n```console\n$ {check}\n```\n{}{}",
                        match expected.as_deref() {
                            Some(e) => format!("Expecting: `{e}`\n"),
                            None => String::new(),
                        },
                        if passed && !workspace_touched {
                            "The check already passes and nothing has \
                                                     been changed yet — it cannot prove this task."
                        } else if passed {
                            "The check passes already."
                        } else {
                            "The check fails, as a declaration should."
                        }
                    );
                    if let Err(error) = db
                        .insert_message(conversation_id, "local", TASK_ROLE, &record)
                        .await
                    {
                        warn!(conversation_id, %error, "could not record the declared task");
                    }
                    emit(
                        tx,
                        ChatStreamEvent::TaskDeclared {
                            title: title.to_string(),
                            check: check.clone(),
                            expected: expected.clone(),
                            // Already green *and* nothing
                            // touched is the case worth
                            // seeing; green after work has
                            // started says less.
                            baseline_passed: passed && !workspace_touched,
                        },
                    );
                    declared.push(DeclaredTask {
                        title: title.to_string(),
                        check: check.clone(),
                        expected: expected.clone(),
                        accomplished_on_arrival: already_done,
                        // Left empty on purpose: the
                        // refresh at the top of the next
                        // turn fills it, and it runs
                        // before the agent sees anything.
                        observed: None,
                    });
                    let verdict = if already_done {
                        // Not an error and not a scolding:
                        // the condition holds, so the task
                        // is noted as already met and the
                        // agent moves on. It will be
                        // replayed at the end like any
                        // other.
                        "Already true — noted as done, and it cost you \
                                                 nothing. It will be checked again when you \
                                                 finish. Declare the next thing."
                    } else if passed {
                        // Work done and its condition met. An agent
                        // redeclaring here is usually trying to end
                        // the loop and has not found the door: seven
                        // declarations and no action at all on
                        // 12_git_clone_push, 2026-10-02.
                        "Budget refilled — but this check passes and you \
                                                 have already done work, so the task may be done: \
                                                 call finish_task, which reuses this check. \
                                                 Declare again only if there is more to do."
                    } else {
                        "Budget refilled. The check fails, which is what \
                                                 a declaration should do: finish_task with this \
                                                 same command once it passes."
                    };
                    (format!("{verdict}\n{}", truncate_str(&output, 600)), 0)
                }
            }
        }
    }
}

/// The turn's report once its model steps are spent and nothing closed to buy
/// them back.
fn step_budget_spent(
    conversation_id: i64,
    iteration: usize,
    budget: &Budget,
    tx: &EventTx,
    evidence: &AttemptEvidence,
    agent_config: &store::Agent,
) -> String {
    warn!(
        conversation_id,
        iteration,
        limit = "llm_steps",
        llm_steps = budget.llm_steps,
        max_llm_steps = budget.max_llm_steps,
        tool_calls = budget.tool_calls,
        max_tool_calls = MAX_TOOL_CALLS,
        "coding agent: LLM step budget exhausted"
    );
    emit(
        tx,
        ChatStreamEvent::BudgetExhausted {
            llm_steps_used: budget.llm_steps,
            tool_calls_used: budget.tool_calls,
            limit: "llm_steps".to_string(),
        },
    );
    // A spent budget ends the turn on its report, like a detected loop,
    // and asks nobody anything. It used to post a question to the
    // planner -- "I ran out of budget before finishing" -- which woke
    // lawrence for a turn, and once answered restarted this agent on a
    // fresh budget. The agent's turn has three outcomes: it answers the
    // questions put to it, it closes its tasks, or it asks one. Running
    // out is none of them, and turning it into a question made failure
    // a way to buy more turn: 21 such questions in the run of
    // 2026-10-14, 5 in the first 50 exercises of 10-15.
    //
    // Nothing done is lost by stopping. The files are on disk, the task
    // is still on the list with the check that will close it, and the
    // orchestrator retries a failed worker once with this report.
    let summary = recovery_report(
        behavior::StopReason::StepBudget {
            used: budget.llm_steps,
        },
        evidence,
        conversation_id,
    );
    turn_outcome(
        agent_config
            .tools
            .contains(&store::AgentTool::ConversationTask),
        summary,
    )
}

/// Put the conversation's task list in front of the agent, closing what the
/// last step proved first, and grant the closing turn when every task of its
/// own is done.
///
/// Read each turn rather than once: another agent in the same conversation can
/// add or finish a task between two rounds, and a list that is only right at
/// loop start is the stale-file problem again. One indexed SELECT next to a
/// six-second inference.
#[allow(clippy::too_many_arguments)]
async fn show_conversation_tasks(
    agent_manager: &AgentManager,
    db: &Database,
    conversation_id: i64,
    agent_config: &store::Agent,
    assigned_task: bool,
    checks_dirty: bool,
    working_dir: &str,
    final_word: &mut bool,
    messages: &mut Vec<llm::ChatMessage>,
) {
    match db.list_conversation_tasks(conversation_id).await {
        Ok(tasks) => {
            // Only when something moved. A turn that read a file cannot
            // have made a check pass, and the checks are cheap but not
            // free: `checks_dirty` is the same guard the declared ones use.
            // A task of this agent's that is already proven ends its turn.
            // Closing a task happened in the background and the agent knew
            // nothing of it: the daemon called the work done while the
            // agent, whose own finish_task was being refused, went on
            // rewriting the file — eleven shell commands on 2026-10-08.
            // Two notions of finished that never spoke.
            let actionable = db
                .actionable_conversation_tasks(conversation_id)
                .await
                .unwrap_or_default();
            if turn_is_done(&agent_config.name, &tasks, &actionable) && assigned_task {
                // One more inference, with no tools, so the agent says what
                // it did in its own words. Returning a sentence the daemon
                // wrote ends the turn with nobody having spoken: the work
                // is done and the conversation learns nothing from the one
                // that did it — and for a reporting agent the report *is*
                // the deliverable.
                if !*final_word {
                    *final_word = true;
                    info!(
                        conversation_id,
                        agent = %agent_config.name,
                        "coding agent: every actionable task of its own is proven, one turn to say so"
                    );
                    messages.push(llm::ChatMessage::new(
                        "user",
                        "The check for your task passes: it is done. Say what you did and \
                         what you found, in one message. No tools this turn — this is \
                         your answer to the conversation.",
                    ));
                }
            }
            let tasks = if checks_dirty && !tasks.is_empty() {
                close_proven_conversation_tasks(
                    agent_manager,
                    db,
                    conversation_id,
                    &tasks,
                    working_dir,
                )
                .await;
                // Re-read so the block shows what the pass just closed,
                // rather than the state it had before running.
                db.list_conversation_tasks(conversation_id)
                    .await
                    .unwrap_or(tasks)
            } else {
                tasks
            };
            // After the pass, not before: a task it just closed has
            // released the next one, which is "now" from this turn on.
            let ready: Vec<i64> = db
                .actionable_conversation_tasks(conversation_id)
                .await
                .unwrap_or_default()
                .iter()
                .map(|t| t.id)
                .collect();
            append_conversation_tasks(
                messages,
                &tasks,
                &ready,
                &agent_config.name,
                agent_config
                    .tools
                    .contains(&store::AgentTool::ConversationTask),
            )
        }
        Err(error) => warn!(
            conversation_id,
            %error,
            "could not read the conversation task list"
        ),
    }
}

/// The call as the step list and the event stream show it.
///
/// A tool from `tools` labels itself; the arms below are the loop's own tools.
/// An arm missing here is a call that streams as an empty label, so an event
/// log cannot say what the agent did.
fn step_label(tc: &ToolCall) -> String {
    match tools::find(&tc.function.name) {
        Some(tool) => tool.label(&tc.function.arguments),
        None => match tc.function.name.as_str() {
            "skill_lookup" | "skill_load" => format!(
                "{} {}",
                tc.function.name,
                tc.function
                    .arguments
                    .get("name")
                    .or_else(|| tc.function.arguments.get("query"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("all")
            ),
            "write_file" => {
                let path = tc
                    .function
                    .arguments
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                format!("write_file {path}")
            }
            "edit_file" => {
                let path = tc
                    .function
                    .arguments
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                let sl = tc
                    .function
                    .arguments
                    .get("start_line")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let el = tc
                    .function
                    .arguments
                    .get("end_line")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let sha = tc
                    .function
                    .arguments
                    .get("if_sha")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                format!("edit_file {path} L{sl}:{el} sha={sha}")
            }
            "read_file" => {
                let path = tc
                    .function
                    .arguments
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                let lb = tc
                    .function
                    .arguments
                    .get("line_begin")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let le = tc
                    .function
                    .arguments
                    .get("line_end")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                format!("read_file {path}:{lb}:{le}")
            }
            "find_block" => {
                let path = tc
                    .function
                    .arguments
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                let query = tc
                    .function
                    .arguments
                    .get("query")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                format!("find_block {path} '{query}'")
            }
            "conversation_task" => {
                // Unlabelled until 2026-10-08, so every call showed
                // as a bare `tool_call:` in the trace and in the
                // TUI — the one tool whose whole purpose is to be
                // read by a human was the one nobody could see.
                let action = tc
                    .function
                    .arguments
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                let id = tc
                    .function
                    .arguments
                    .get("id")
                    .and_then(|v| v.as_i64())
                    .map(|i| format!(" {i}"))
                    .unwrap_or_default();
                let who = tc
                    .function
                    .arguments
                    .get("assign_to")
                    .and_then(|v| v.as_str())
                    .map(|a| format!(" -> {a}"))
                    .unwrap_or_default();
                format!("conversation_task {action}{id}{who}")
            }
            "question" => {
                let action = tc
                    .function
                    .arguments
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                let id = tc
                    .function
                    .arguments
                    .get("id")
                    .and_then(|v| v.as_i64())
                    .map(|i| format!(" {i}"))
                    .unwrap_or_default();
                let who = tc
                    .function
                    .arguments
                    .get("to")
                    .and_then(|v| v.as_str())
                    .map(|t| format!(" -> {t}"))
                    .unwrap_or_default();
                // The question itself, short. A log that says only
                // `question ask -> command` cannot answer the one
                // thing these exercises ask: what was asked.
                let what = tc
                    .function
                    .arguments
                    .get("text")
                    .or_else(|| tc.function.arguments.get("answer"))
                    .and_then(|v| v.as_str())
                    .map(|t| format!(" '{}'", truncate_str(t, 80)))
                    .unwrap_or_default();
                format!("question {action}{id}{who}{what}")
            }
            // Without an arm here `quote` fell to the `command`
            // fallback below, which it has no argument for, so its
            // event label was the empty string: every `quote` call
            // ever made showed up as `tool_call:` and no exercise
            // could assert one. The path is in the label because
            // that is the distinction that matters -- quoting a
            // file is citing an EARLIER result, while quoting with
            // no path can only ever cite the previous call.
            "quote" => quote_label(&tc.function.arguments),
            "alexd_api" => format!(
                "alexd_api {}",
                tc.function
                    .arguments
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?")
            ),
            _ => tc
                .function
                .arguments
                .get("command")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
        },
    }
}

/// Detect repeating command patterns in the sequence.
/// Checks if the last `n` commands (for n=1..=2) repeat 3 times consecutively.
/// Requiring 3 repetitions allows one legitimate retry cycle before flagging.
/// Returns Some(pattern_length) if a loop is found, None otherwise.
/// What a tool call looks like to the loop detector.
///
/// **Every argument that distinguishes two calls has to be in here**, or the
/// detector abandons a turn for repeating something it never repeated. The
/// fallback used to read `arguments["command"]`, which only `run_command`
/// carries — so every argv tool signed as the empty string and three
/// consecutive calls to `cd`, `ls` and `mkdir` read as one command three
/// times. `04_git_init` died at iteration 2 on 2026-09-26 that way, the log
/// line printing `pattern=` with nothing after it.
///
/// It got worse the same day: `rustacean`, `gopher` and `kotliner` have no
/// `run_command` at all, so their entire tool use signed as the empty string.
pub(crate) fn command_signature(call: &ToolCall) -> String {
    let name = call.function.name.as_str();
    if let Some(tool) = tools::find(name) {
        return tool.signature(&call.function.arguments);
    }
    let arg = |key: &str| {
        call.function
            .arguments
            .get(key)
            .and_then(|value| value.as_str())
            .unwrap_or("?")
    };
    let num = |key: &str| {
        call.function
            .arguments
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0)
    };
    let hashed = |parts: &[&str]| {
        let mut hasher = DefaultHasher::new();
        for part in parts {
            part.hash(&mut hasher);
        }
        hasher.finish()
    };
    match name {
        "skill_lookup" | "skill_load" => format!("{name}:{}", call.function.arguments),
        "write_file" => format!(
            "write_file:{}#{:x}",
            arg("path"),
            hashed(&[call
                .function
                .arguments
                .get("content")
                .and_then(|value| value.as_str())
                .unwrap_or("")])
        ),
        "edit_file" => format!(
            "edit_file:{}#{:x}",
            arg("path"),
            hashed(&[
                &num("start_line").to_string(),
                &num("end_line").to_string(),
                call.function
                    .arguments
                    .get("new_content")
                    .and_then(|value| value.as_str())
                    .unwrap_or(""),
            ])
        ),
        // The line range is part of it: reading two different slices of one
        // file is two different calls, and a turn that walks a file section by
        // section is working, not looping.
        "read_file" => format!(
            "read_file:{}:{}:{}",
            arg("path"),
            num("line_begin"),
            num("line_end")
        ),
        "find_block" => format!(
            "find_block:{}:{}:{}",
            arg("path"),
            arg("query"),
            call.function
                .arguments
                .get("occurrence")
                .and_then(|value| value.as_u64())
                .unwrap_or(0)
        ),
        // The daemon-side readers. They carry neither `command` nor `args`,
        // so until 0.26.85 every one of them signed as `name::?`, and three
        // `web_fetch` on the same page -- `find` one word, then a window, then
        // another word, which is the method the persona prescribes -- read as
        // one call three times. `56_web_lookup` died that way at iteration 3
        // on 2026-10-03. The vault tools had the same hole and survived it
        // only because the archivist alternates search and read.
        // Narrowing one unit's window is progress, so `since`, `grep` and the
        // line count all belong in the key -- otherwise a second, tighter read
        // of the same unit reads as a repeat and the loop detector kills a turn
        // that was converging. Same reasoning as the three `web_fetch` above.
        "alexd_api" => format!("alexd_api:{}:{}", arg("action"), arg("conversation")),
        // Two different questions are two different steps. Without this the
        // fallback below yields `question::?` for every call, so three asks in
        // a row -- which is what a planner does before planning -- read as a
        // repeated pattern and `detect_command_loop` kills the turn. The text
        // is hashed rather than carried because a signature is compared, never
        // read.
        //
        // The text is hashed for `ask` and deliberately NOT for `answer`.
        // Answering question 7 twice is the same step whichever words are
        // used, and hashing the answer made every restatement a fresh key: on
        // the 2026-10-14 run one question was answered sixteen times, each
        // time slightly differently, and the detector saw sixteen distinct
        // calls. The target of an answer is the id, so the id is the key.
        "question" => {
            let action = arg("action");
            let body = if action == "answer" {
                0
            } else {
                hashed(&[arg("text"), arg("answer")])
            };
            format!("question:{}:{}:{}:{:x}", action, arg("to"), num("id"), body)
        }
        // lawrence's only real tool, and it carries neither `command` nor
        // `args`, so until here every call signed as `conversation_task::?`:
        // `list` then `add`, `add` then `assign`, two different tasks added in
        // a row -- all the same key, all read as one call repeated. Over
        // 2026-10-13 that was **22 of the 39 loop detections**, and lawrence
        // lost a quarter of its turns to it while its budget exhaustion rate
        // was lower than continuity's or rustacean's.
        //
        // Putting a plan down is several calls in a row by construction: the
        // persona says to cut the work into small steps and add one task per
        // step. The detector was reading the method as the pathology.
        "conversation_task" => format!(
            "conversation_task:{}:{}:{:x}",
            arg("action"),
            num("id"),
            hashed(&[arg("title"), arg("assign_to"), arg("check"), arg("text")])
        ),
        _ => tools::fallback_signature(name, &call.function.arguments),
    }
}

pub(crate) fn detect_command_loop(sequence: &[String]) -> Option<usize> {
    for pattern_len in 1..=2 {
        // Need at least 3 repetitions of the pattern
        if sequence.len() >= pattern_len * 3 {
            let tail = &sequence[sequence.len() - pattern_len..];
            let mid = &sequence[sequence.len() - pattern_len * 2..sequence.len() - pattern_len];
            let prev =
                &sequence[sequence.len() - pattern_len * 3..sequence.len() - pattern_len * 2];
            if tail == mid && mid == prev {
                return Some(pattern_len);
            }
        }
    }
    None
}

/// The messages to retry a refused chat with, or `None` to give up.
///
/// Pure on purpose. The tool-carrying path has its own handler, which also
/// summarises what it removes and writes the compaction back to the caller.
/// This one does neither: it cannot summarise because the summariser calls
/// `chat`, so a summary here would recurse into the call it is rescuing, and
/// it cannot write back because `LlmProvider::chat` takes its messages by
/// value.
///
/// Both are acceptable where this sits. A gate, a planner step or a one-shot
/// reply loses less by dropping its oldest turns than an agent loop does, and
/// the agent loops are not on this path. What is not acceptable is what
/// happened without it: the refusal propagated, the turn died before reaching
/// the model, and the exercise failed later on a missing file with nothing in
/// its report to say why — six of the twenty-one failures in the 2026-09-26
/// 03h50 run.
/// Test hook for [`chat_retry_messages`].
#[cfg(test)]
pub(crate) fn chat_retry_messages_for_test(
    messages: Vec<llm::ChatMessage>,
    error: &anyhow::Error,
    conversation_id: i64,
    tx: &Option<broadcast::Sender<ChatStreamEvent>>,
) -> Option<Vec<llm::ChatMessage>> {
    chat_retry_messages(messages, error, Some(1024), conversation_id, tx)
}

pub(crate) fn chat_retry_messages(
    mut messages: Vec<llm::ChatMessage>,
    error: &anyhow::Error,
    max_tokens: Option<u32>,
    conversation_id: i64,
    // The broadcast channel, not the mpsc one: this path runs inside
    // `BackendInstance`, which is where an inference is attempted and where
    // the SSE fan-out lives.
    tx: &Option<broadcast::Sender<ChatStreamEvent>>,
) -> Option<Vec<llm::ChatMessage>> {
    let &tier = error.downcast_ref::<llm::pool::ContextTierUnavailable>()?;
    let reserve = max_tokens.unwrap_or(0);
    let tools: [llm::Tool; 0] = [];
    let before = messages.len();

    // Same two passes as the tool path, and for the same reason: a planner
    // step carries its objective in the head, and that objective is where the
    // retry path piles its evidence.
    let mut compacted = context::compact_to_tier(
        &mut messages,
        &tools,
        tier.largest,
        reserve,
        context::HeadPolicy::Protected,
    );
    let needs_the_objective = match &compacted {
        Ok(done) => done.tokens_after > tier.largest,
        Err(_) => true,
    };
    if needs_the_objective
        && let Ok(second) = context::compact_to_tier(
            &mut messages,
            &tools,
            tier.largest,
            reserve,
            context::HeadPolicy::Compactable,
        )
    {
        compacted = Ok(second);
    }

    match compacted {
        Ok(done) if !done.removed.is_empty() && done.tokens_after <= tier.largest => {
            info!(
                conversation_id,
                requested = tier.requested,
                offered = tier.largest,
                messages_before = before,
                messages_after = messages.len(),
                tokens_after = done.tokens_after,
                "compacted a chat onto the window the pool can serve"
            );
            Some(messages)
        }
        outcome => {
            let reason = match &outcome {
                Err(_) => "no rung reachable",
                Ok(done) if done.removed.is_empty() => "nothing to remove",
                Ok(_) => "still over the offered window",
            };
            warn!(
                conversation_id,
                requested = tier.requested,
                offered = tier.largest,
                reason,
                "compaction cannot make this chat fit; not retrying"
            );
            emit_inference_event(
                tx,
                ChatStreamEvent::ContextTierUnreachable {
                    conversation_id,
                    requested: tier.requested,
                    offered: tier.largest,
                    reason: reason.to_string(),
                },
            );
            None
        }
    }
}

/// Compose the task for a retry without repeating the objective.
///
/// A recovery report opens with the objective it was given, and the retry path
/// used to prefix the objective again — so the task statement appeared twice,
/// and because each attempt feeds its own report into the next one, the copies
/// compounded. A dump from the 2026-09-26 run carried it four times inside an
/// 11454-character objective.
///
/// That objective is `messages[1]`, which compaction protects, so every copy
/// was floor: the part no cutting can reach and the part that walled six
/// conversations in the same run.
pub(crate) fn retry_task(
    objective: impl AsRef<str>,
    report: impl AsRef<str>,
    note: &str,
) -> String {
    // The report has carried no objective since 0.35.32, so there is exactly
    // one copy and it is this one.
    let (objective, report) = (objective.as_ref(), report.as_ref());
    format!("{objective}\n\n{note}\n{report}")
}

/// Recovery uses observations recorded before message compaction, without an
/// extra model call that could invent a blocker or replace the objective.
pub(crate) fn recovery_report(
    stop: behavior::StopReason,
    evidence: &AttemptEvidence,
    conversation_id: i64,
) -> String {
    let report = evidence.recovery(&stop);
    info!(conversation_id, output = %report, "recovery evidence");
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    #[test]
    fn three_questions_in_a_row_are_three_steps() {
        // `detect_command_loop` kills a pattern repeated three times. Every
        // `question` call fell into the fallback arm, which yields
        // `question::?` whatever was asked, so a planner asking three things
        // before planning -- the whole point of the tool -- would have been
        // stopped as a loop on its third question.
        let ask = |to: &str, text: &str| {
            serde_json::from_value::<ToolCall>(serde_json::json!({
                "function": {
                    "name": "question",
                    "arguments": {"action": "ask", "to": to, "text": text}
                }
            }))
            .expect("call")
        };
        let signatures: Vec<String> = [
            ask("command", "is /workspace/alex already a clone?"),
            ask("command", "which branch is it on?"),
            ask("human", "do you want it rebased?"),
        ]
        .iter()
        .map(command_signature)
        .collect();
        assert_eq!(
            detect_command_loop(&signatures),
            None,
            "three different questions read as a loop: {signatures:?}"
        );
        // And the same question twice is still the same step, which is what
        // the detector is for.
        let repeated = ask("command", "is it a clone?");
        assert_eq!(command_signature(&repeated), command_signature(&repeated));
    }

    /// A planner that only talked has not finished.
    #[test]
    fn a_planner_owes_a_task_or_a_question() {
        use store::CompletionRule::MustPlanOrAsk;
        // Nothing produced: unfinished, whatever else happened.
        assert!(turn_is_unfinished(false, true, MustPlanOrAsk, false, false));
        // A successful tool call is not a plan. This is the exact shape of the
        // 2026-10-12 failure: `conversation_task list` succeeds, plans nothing,
        // and `acted` would have called the turn done.
        assert!(
            turn_is_unfinished(true, true, MustPlanOrAsk, false, false),
            "listing the tasks closed the turn"
        );
        // A task or a question closes it.
        assert!(!turn_is_unfinished(false, true, MustPlanOrAsk, false, true));
        // And the rule only applies to the agents that carry it.
        assert!(!turn_is_unfinished(
            true,
            true,
            store::CompletionRule::Acted,
            false,
            false
        ));
    }

    /// Restating an answer is not a new step, so it must not be a new key.
    ///
    /// Measured on the 2026-10-14 run: question 1945 was answered sixteen
    /// times, each time in slightly different words. The key hashed the answer
    /// text, so the detector saw sixteen distinct calls and let every one of
    /// them through -- 18% of the run's LLM steps went into re-answering.
    /// Two different *questions* are still two different steps, which is why
    /// `ask` keeps hashing its text.
    #[test]
    fn answering_the_same_question_twice_is_one_key() {
        let call = |args: serde_json::Value| ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "question".to_string(),
                arguments: args,
            },
        };
        let first = call(serde_json::json!({
            "action": "answer", "id": 1945, "answer": "yes, it exists with that schema"
        }));
        let restated = call(serde_json::json!({
            "action": "answer", "id": 1945, "answer": "The file is there. Schema matches."
        }));
        assert_eq!(
            command_signature(&first),
            command_signature(&restated),
            "a restatement slipped past the detector as a new call"
        );

        // Another question is another step, text or no text.
        let other = call(serde_json::json!({
            "action": "answer", "id": 1946, "answer": "yes, it exists with that schema"
        }));
        assert_ne!(command_signature(&first), command_signature(&other));

        // And `ask` still tells two questions apart by what they ask.
        let ask_one = call(serde_json::json!({"action": "ask", "text": "does it exist?"}));
        let ask_two = call(serde_json::json!({"action": "ask", "text": "is it on main?"}));
        assert_ne!(
            command_signature(&ask_one),
            command_signature(&ask_two),
            "two asks in a row are a planner working, not a loop"
        );
    }

    #[test]
    fn test_loop_detection_no_loop() {
        let seq: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
        assert_eq!(detect_command_loop(&seq), None);
    }

    #[test]
    fn test_loop_detection_two_reps_not_enough() {
        // [A, A] — only 2 reps, need 3
        let seq: Vec<String> = vec!["a".into(), "a".into()];
        assert_eq!(detect_command_loop(&seq), None);
    }

    #[test]
    fn test_loop_detection_three_reps_single() {
        // [A, A, A] — 3 reps → loop
        let seq: Vec<String> = vec!["a".into(), "a".into(), "a".into()];
        assert_eq!(detect_command_loop(&seq), Some(1));
    }

    #[test]
    fn test_loop_detection_two_reps_pair_not_enough() {
        // [A, B, A, B] — only 2 reps of pair, need 3
        let seq: Vec<String> = vec!["a".into(), "b".into(), "a".into(), "b".into()];
        assert_eq!(detect_command_loop(&seq), None);
    }

    #[test]
    fn test_loop_detection_three_reps_pair() {
        // [A, B, A, B, A, B] — 3 reps of pair → loop
        let seq: Vec<String> = vec![
            "a".into(),
            "b".into(),
            "a".into(),
            "b".into(),
            "a".into(),
            "b".into(),
        ];
        assert_eq!(detect_command_loop(&seq), Some(2));
    }

    #[test]
    fn test_loop_detection_write_file_different_content() {
        // write_file with different hashes should NOT loop
        let seq: Vec<String> = vec![
            "write_file:/test.rs#aaa".into(),
            "cargo test".into(),
            "write_file:/test.rs#bbb".into(),
            "cargo test".into(),
            "write_file:/test.rs#ccc".into(),
            "cargo test".into(),
        ];
        assert_eq!(detect_command_loop(&seq), None);
    }

    #[test]
    fn test_loop_detection_write_file_same_content() {
        // write_file with same hash 3 times → loop
        let seq: Vec<String> = vec![
            "write_file:/test.rs#aaa".into(),
            "cargo test".into(),
            "write_file:/test.rs#aaa".into(),
            "cargo test".into(),
            "write_file:/test.rs#aaa".into(),
            "cargo test".into(),
        ];
        assert_eq!(detect_command_loop(&seq), Some(2));
    }

    #[test]
    fn test_loop_detection_edit_with_match_index_no_loop() {
        // edit_file without match_index, then with match_index → different hashes → no loop
        let seq: Vec<String> = vec![
            "edit_file:/main.rs#aaa".into(), // no match_index
            "edit_file:/main.rs#bbb".into(), // with match_index (different hash)
            "edit_file:/main.rs#ccc".into(), // different match_index
        ];
        assert_eq!(detect_command_loop(&seq), None);
    }

    #[test]
    fn test_loop_detection_identical_edit_loops() {
        // Same edit_file call 3 times → loop
        let seq: Vec<String> = vec![
            "edit_file:/main.rs#aaa".into(),
            "edit_file:/main.rs#aaa".into(),
            "edit_file:/main.rs#aaa".into(),
        ];
        assert_eq!(detect_command_loop(&seq), Some(1));
    }

    #[test]
    fn test_loop_detection_edit_read_edit_no_loop() {
        // edit, read, edit pattern with same edit hash should not loop
        // because read_file intervenes
        let seq: Vec<String> = vec![
            "edit_file:/main.rs#aaa".into(),
            "read_file:/main.rs".into(),
            "edit_file:/main.rs#aaa".into(),
            "read_file:/main.rs".into(),
            "edit_file:/main.rs#aaa".into(),
        ];
        // pattern_len=1: last 1 is "edit_file:#aaa", prev 1 is "read_file", not equal
        // pattern_len=2: last 2 is [read, edit], prev 2 is [edit, read], not equal
        // Actually let me check: [edit, read, edit, read, edit]
        // last 1: edit#aaa, prev 1: read, prev prev: edit#aaa — only last 2 match, not 3
        // last 2: [read, edit], mid 2: [edit, read] — different
        assert_eq!(detect_command_loop(&seq), None);
    }

    /// The rule decides, not the loop. `Acted` is what a coding agent carries:
    /// prose without a successful tool call has not done the job.
    #[test]
    fn prose_without_any_tool_call_is_unfinished_only_when_the_row_asks() {
        assert!(turn_is_unfinished(false, true, Acted, false, false));
        assert!(turn_is_unfinished(
            false,
            true,
            MustWriteTarget,
            false,
            false
        ));
        assert!(
            !turn_is_unfinished(false, true, Replied, false, false),
            "with the classifier gone a loop turn can be conversation; only a row that asks for an action gets one"
        );
    }

    /// The failure of 2026-09-20: `veilleur` reported two hosts down, from
    /// live data, and was told to "call a tool and actually do it". Its three
    /// tools only read. It obeyed, called them again, reported again, and the
    /// loop detector killed the turn.
    #[test]
    fn a_read_only_agent_is_finished_when_it_has_answered() {
        assert!(
            !turn_is_unfinished(false, false, Acted, false, false),
            "an agent with nothing to act with has already done its work"
        );
    }

    /// The write rule still holds for a read-only agent, because an agent that
    /// owes a write is by definition not read-only.
    #[test]
    fn the_write_rule_does_not_depend_on_can_act() {
        assert!(turn_is_unfinished(
            true,
            true,
            MustWriteTarget,
            false,
            false
        ));
        assert!(!turn_is_unfinished(
            true,
            true,
            MustWriteTarget,
            true,
            false
        ));
    }

    /// A call that failed is not a call that worked. archeologue ran git in a
    /// directory that was not a repository, got the failure, and answered from
    /// memory — a commit hash and a message it had never seen.
    #[test]
    fn a_failed_call_does_not_satisfy_the_action_rule() {
        assert!(
            turn_is_unfinished(false, true, Acted, false, false),
            "no successful call means the turn has nothing to stand on"
        );
        assert!(!turn_is_unfinished(true, true, Acted, false, false));
    }

    /// The case that shipped an empty spec three times: it read the file, so
    /// the old guard saw a tool call and let the turn end.
    #[test]
    fn reading_is_not_writing() {
        assert!(!turn_is_unfinished(true, true, Acted, false, false));
        assert!(
            turn_is_unfinished(true, true, MustWriteTarget, false, false),
            "acting without writing must not end a turn that owes a write"
        );
    }

    /// The nudge has to point at the file, because the failure is putting the
    /// right text in the wrong place.
    #[test]
    fn the_write_nudge_names_the_target() {
        let n = unfinished_turn_nudge(true, Some("/workspace/spec-arrosage.md"), &[], false);
        assert!(n.contains("/workspace/spec-arrosage.md"), "{n}");
        assert!(n.contains("edit_file") || n.contains("write_file"), "{n}");
        assert!(n.contains("Do not restate"), "{n}");
    }

    #[test]
    fn without_a_declared_target_the_nudge_still_asks_for_a_write() {
        let n = unfinished_turn_nudge(true, None, &[], false);
        assert!(n.contains("write_file"), "{n}");
        assert!(!n.contains("None"), "{n}");
    }

    /// The nudge must never offer a tool the agent does not hold: that is
    /// advice it can only fail to follow.
    #[test]
    fn the_plain_nudge_names_the_agents_own_tools() {
        let tools = vec!["service_status".to_string(), "infra_report".to_string()];
        let n = unfinished_turn_nudge(false, None, &tools, false);
        assert!(n.contains("service_status"), "{n}");
        assert!(n.contains("infra_report"), "{n}");
        for absent in ["run_command", "write_file", "edit_file", "read_file"] {
            assert!(
                !n.contains(absent),
                "{absent} is not this agent's tool: {n}"
            );
        }
    }

    #[test]
    fn with_no_tools_at_all_the_nudge_lists_none() {
        let n = unfinished_turn_nudge(false, None, &[], false);
        assert!(n.contains("call a tool"), "{n}");
        assert!(!n.contains("Your tools are"), "{n}");
    }

    #[test]
    fn finish_task_requires_a_successful_action_for_coding_agents() {
        let err = finish_task_request(&finish_call("done"), Acted, false, false)
            .expect_err("a coding agent must act before finishing");
        assert!(err.contains("premature"), "{err}");
        assert_eq!(
            finish_task_request(&finish_call("done"), Acted, true, false).unwrap(),
            "done"
        );
    }

    #[test]
    fn finish_task_requires_the_declared_target_for_write_agents() {
        let err = finish_task_request(&finish_call("done"), MustWriteTarget, true, false)
            .expect_err("a write agent must write its target before finishing");
        assert!(err.contains("target file"), "{err}");
        assert!(finish_task_request(&finish_call("done"), MustWriteTarget, true, true).is_ok());
    }

    #[test]
    fn finish_task_rejects_an_empty_summary() {
        let err = finish_task_request(&finish_call("  "), Replied, false, false)
            .expect_err("the final summary is required");
        assert!(err.contains("non-empty summary"), "{err}");
    }

    /// The retry path used to prefix the objective onto a report that already
    /// opened with it, and each attempt feeds its report into the next — so a
    /// dump from the 2026-09-26 run carried the task statement four times in
    /// an 11454-character objective, all of it floor. Since 0.35.32 the report
    /// carries no objective at all, and the retry supplies the one copy.
    #[test]
    fn a_retry_does_not_repeat_the_objective() {
        let report = AttemptEvidence::default().recovery(&behavior::StopReason::Cancelled);
        assert!(!report.contains("build the thing"), "{report}");
        let composed = retry_task("build the thing", &report, "Context from previous attempt:");
        assert_eq!(
            composed.matches("build the thing").count(),
            1,
            "the objective appears twice: {composed}"
        );
        assert!(composed.contains("Stopped: was cancelled."));
    }

    /// A report that does not carry the objective still needs it, or the retry
    /// is handed evidence with nothing to act on.
    #[test]
    fn a_retry_supplies_an_objective_the_report_lacks() {
        let composed = retry_task("build the thing", "it went wrong", "Context:");
        assert!(composed.starts_with("build the thing"), "{composed}");
        assert!(composed.contains("it went wrong"));
    }

    /// Every path that is not a coding loop reaches the model through
    /// `BackendInstance::chat`, and without this a refusal killed the turn
    /// outright: six of the twenty-one failures in the 2026-09-26 03h50 run
    /// were turns that never ran, and the exercise then failed on a missing
    /// file with nothing in its report to say why.
    #[test]
    fn a_refused_chat_comes_back_smaller() {
        let history = chat_history(12, 3_000);
        let before = history.len();
        let smaller = chat_retry_messages(history, &refusal(16_384, 8_192), Some(1024), 1, &None)
            .expect("a refused chat must be retried on the smaller window");
        assert!(smaller.len() < before, "{} -> {}", before, smaller.len());
        assert_eq!(smaller[0].content, "you answer questions");
    }

    /// Only a tier refusal is retried. Every other error is the caller's.
    #[test]
    fn another_error_is_not_compacted_away() {
        let history = chat_history(12, 3_000);
        assert!(
            chat_retry_messages(
                history,
                &anyhow::anyhow!("connection refused"),
                None,
                1,
                &None
            )
            .is_none()
        );
    }

    /// And a chat with nothing to drop is not retried: the second attempt
    /// would be the refused request again.
    #[test]
    fn a_chat_with_nothing_to_drop_is_not_retried() {
        let bare = vec![
            llm::ChatMessage::new("system", "you answer questions"),
            llm::ChatMessage::new("user", "the question"),
        ];
        assert!(chat_retry_messages(bare, &refusal(16_384, 8_192), Some(1024), 1, &None).is_none());
    }

    /// Argv tools all signed as the empty string, so three consecutive calls
    /// to `cd`, `ls` and `mkdir` read as one command repeated three times and
    /// the detector abandoned the turn. `04_git_init` died that way at
    /// iteration 2 on 2026-09-26, the log printing `pattern=` with nothing
    /// after it — and `rustacean` has no `run_command` at all, so this was its
    /// whole tool use.
    #[test]
    fn argv_tools_are_told_apart() {
        let signatures = [
            command_signature(&call("cd", serde_json::json!({"cwd": "/workspace/myrepo"}))),
            command_signature(&call("ls", serde_json::json!({"args": ["-la"]}))),
            command_signature(&call(
                "mkdir",
                serde_json::json!({"args": ["-p", "/workspace/x"]}),
            )),
        ];
        for signature in &signatures {
            assert!(!signature.is_empty(), "{signatures:?}");
        }
        assert_eq!(
            signatures
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            3,
            "two different calls share a signature: {signatures:?}"
        );
        assert!(detect_command_loop(&signatures).is_none(), "{signatures:?}");
    }

    /// `cd` into two directories is two calls, and the second is usually the
    /// correction of the first — the exact shape that was being killed.
    #[test]
    fn the_same_tool_on_a_different_target_is_a_different_call() {
        let there = command_signature(&call("cd", serde_json::json!({"cwd": "/workspace/myrepo"})));
        let back = command_signature(&call("cd", serde_json::json!({"cwd": "/workspace"})));
        assert_ne!(there, back);
        let walk = [
            command_signature(&call(
                "read_file",
                serde_json::json!({"path": "/a", "line_begin": 1, "line_end": 40}),
            )),
            command_signature(&call(
                "read_file",
                serde_json::json!({"path": "/a", "line_begin": 41, "line_end": 80}),
            )),
            command_signature(&call(
                "read_file",
                serde_json::json!({"path": "/a", "line_begin": 81, "line_end": 120}),
            )),
        ];
        assert!(
            detect_command_loop(&walk).is_none(),
            "walking a file section by section is working, not looping"
        );
    }

    /// The web agent's method is three `web_fetch` on one page: `find` a
    /// word, read a window around the hit, `find` another word. Signed by
    /// name alone that is a loop, and `56_web_lookup` was abandoned at
    /// iteration 3 on 2026-10-03 with `pattern=web_fetch::?`.
    #[test]
    fn reading_one_page_three_ways_is_not_a_loop() {
        let url = "https://www.rfc-editor.org/info/rfc1918/";
        let reading = [
            command_signature(&call(
                "web_search",
                serde_json::json!({"query": "RFC private IPv4 address ranges"}),
            )),
            command_signature(&call(
                "web_fetch",
                serde_json::json!({"url": url, "find": "10/8"}),
            )),
            command_signature(&call(
                "web_fetch",
                serde_json::json!({"url": url, "line_begin": 110, "line_end": 140}),
            )),
            command_signature(&call(
                "web_fetch",
                serde_json::json!({"url": url, "find": "private"}),
            )),
        ];
        assert_eq!(
            reading
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            4,
            "{reading:?}"
        );
        assert!(detect_command_loop(&reading).is_none(), "{reading:?}");
        // The same call three times is still a loop.
        let stuck = vec![reading[1].clone(); 3];
        assert_eq!(detect_command_loop(&stuck), Some(1));
        // The vault had the same hole.
        let a = command_signature(&call(
            "vault_read",
            serde_json::json!({"path": "setup.md", "line_begin": 1, "line_end": 40}),
        ));
        let b = command_signature(&call(
            "vault_read",
            serde_json::json!({"path": "setup.md", "line_begin": 41, "line_end": 80}),
        ));
        assert_ne!(a, b);
    }

    /// And a real loop is still caught: the same call three times over.
    #[test]
    fn a_genuine_repetition_is_still_a_loop() {
        let stuck: Vec<String> = std::iter::repeat_n(
            command_signature(&call("ls", serde_json::json!({"args": ["-la"]}))),
            3,
        )
        .collect();
        assert_eq!(detect_command_loop(&stuck), Some(1));
    }

    #[test]
    fn a_finished_plan_lets_the_planner_report() {
        let task = |id, status: &str| {
            let mut t = conv_task(id, status, Some("command"), "");
            t.created_by = "lawrence".to_string();
            t
        };
        // 67, 2026-10-20: four tasks proven, the first plan abandoned.
        let mut tasks = vec![
            task(2672, store::TASK_STATUS_ABANDONED),
            task(2678, store::TASK_STATUS_PROVEN),
            task(2681, store::TASK_STATUS_PROVEN),
        ];
        assert!(plan_is_complete("lawrence", &tasks));
        // Only its own plan counts, whoever else is speaking.
        assert!(!plan_is_complete("rustacean", &tasks));

        // A question waiting on it is still owed.
        let mut question = conv_task(2690, store::TASK_STATUS_OPEN, Some("lawrence"), "");
        question.kind = store::TASK_KIND_QUESTION.to_string();
        question.created_by = "command".to_string();
        tasks.push(question);
        assert!(!plan_is_complete("lawrence", &tasks));
        tasks.pop();

        // One step still open: the plan is running, not done.
        tasks.push(task(2682, store::TASK_STATUS_OPEN));
        assert!(!plan_is_complete("lawrence", &tasks));

        // Nothing planned yet, or everything dropped: no result to report.
        assert!(!plan_is_complete("lawrence", &[]));
        assert!(!plan_is_complete(
            "lawrence",
            &[task(1, store::TASK_STATUS_ABANDONED)]
        ));
    }
}
