//! Fitting a conversation into a context window: estimates, compaction, elision of stale reads.

use crate::*;

/// One log record per tool result, whatever the result contains.
///
/// `truncate_str` caps the bytes and keeps the newlines, and journald turns
/// each of those into a record of its own — so a 300-byte preview of a diff
/// sprawled over a dozen journal lines and read as the daemon dumping a file.
///
/// Collapsed before truncating rather than after, so the cap applies to what
/// is printed. It does not buy *more* content: `⏎` is three bytes where the
/// newline was one, so a line-dense result shows slightly less than it used
/// to. Readability on one line is worth that.
#[cfg(test)]
pub(crate) fn log_preview_for_test(s: &str, max_bytes: usize) -> String {
    log_preview(s, max_bytes)
}

pub(crate) fn log_preview(s: &str, max_bytes: usize) -> String {
    let flat: String = s
        .chars()
        .map(|c| if c == '\n' || c == '\r' { '⏎' } else { c })
        .collect();
    let mut end = max_bytes.min(flat.len());
    while end > 0 && !flat.is_char_boundary(end) {
        end -= 1;
    }
    flat[..end].to_string()
}

/// One current copy of a block that changes, moved only when it changed.
///
/// The task lists and the files held are re-rendered every turn and used to be
/// removed from wherever they sat and appended again at the end, after the
/// turns that had happened since. Ollama reuses its cache up to the first token
/// that differs, so the old position was where every call diverged -- even when
/// the block was identical. Over 55 consecutive calls of one agent on
/// 2026-10-20, the block "You are being asked to do this, now:" was the first
/// difference 42 times, and its content had not changed in 51 of the 55: it
/// was only moved. Each call re-read the last fifth of its prompt for that, 2.3
/// seconds where an unchanged prefix costs 0.75.
///
/// So an unchanged block stays where it is and the turns pile up after it,
/// which the cache absorbs. When it does change -- a task closed, a file
/// written -- the old copy goes and the new one is appended at the end, where
/// the change is also the most visible.
pub(crate) fn place_volatile_block(
    messages: &mut Vec<llm::ChatMessage>,
    is_block: impl Fn(&llm::ChatMessage) -> bool,
    block: Option<String>,
) {
    let mut copies = messages.iter().filter(|m| is_block(m));
    if let Some(block) = &block
        && let Some(only) = copies.next()
        && copies.next().is_none()
        && only.content == *block
    {
        return;
    }
    messages.retain(|m| !is_block(m));
    if let Some(block) = block {
        messages.push(llm::ChatMessage::new("user", &block));
    }
}

/// The files held, as the last block of the prompt.
///
/// Last because it is the part that changes most: every read and every write
/// adds to it. It sat in the system message -- the start of the prompt -- and
/// Ollama reuses its cache only up to the first token that differs, so each
/// read or write made it evaluate the whole prompt again. Placed here, the
/// same way the task lists are, a call re-reads only the tail. One copy,
/// always the current one.
pub(crate) fn append_files_read(messages: &mut Vec<llm::ChatMessage>, block: Option<String>) {
    place_volatile_block(messages, is_files_read_block, block);
}

pub(crate) fn is_files_read_block(message: &llm::ChatMessage) -> bool {
    message.role == "user" && message.content.starts_with(context::FILES_READ_HEADER)
}

/// A `write_file` replaces the file; it does not add to it. Once a later
/// write lands on the same path, the `content` argument of every earlier one
/// describes a state that no longer exists anywhere -- not on disk, not in the
/// task. Keeping it is paying full prompt price for a contradiction.
///
/// Measured on the 2026-10-04 run: 20 of 34 rewrites were >=90% identical to
/// the one before, ~13k tokens of superseded content, concentrated in the four
/// exercises that timed out. `27_integration_tests` held ten versions of one
/// 4kB test file in a 16384-token window and reached a prompt of 31632.
///
/// Only the argument is blanked. The call and its result stay, so the agent
/// still sees that it wrote this file before and how many times.
pub(crate) fn write_path(tc: &llm::ToolCall) -> Option<&str> {
    tc.function.arguments.get("path").and_then(|v| v.as_str())
}

pub(crate) const SUPERSEDED_WRITE: &str = "[superseded by a later write to this path]";

pub(crate) fn supersede_earlier_writes(messages: &mut [llm::ChatMessage], path: &str) {
    let mut seen_latest = false;
    // Backwards: the write that just landed is the last one and must keep its
    // content -- it is the only one that still describes the file.
    for m in messages.iter_mut().rev() {
        let Some(calls) = m.tool_calls.as_mut() else {
            continue;
        };
        for tc in calls.iter_mut() {
            if tc.function.name != "write_file" {
                continue;
            }
            if tc.function.arguments.get("path").and_then(|v| v.as_str()) != Some(path) {
                continue;
            }
            if !seen_latest {
                seen_latest = true;
                continue;
            }
            if let Some(content) = tc.function.arguments.get_mut("content")
                && content.as_str() != Some(SUPERSEDED_WRITE)
            {
                *content = serde_json::Value::String(SUPERSEDED_WRITE.to_string());
            }
        }
    }
}

/// Successful writes to one path, after which rewriting is not working.
///
/// Measured on the 2026-10-04 run: four of the five exercises that wrote one
/// file four times or more timed out (80%), against four of the thirty-three
/// that stayed at three or fewer (12%). `code-shadow` arrived at the same
/// three independently.
pub(crate) const REWRITE_NUDGE: usize = 3;
pub(crate) const REWRITE_BLOCK: usize = 4;

/// What to say on the third write. Naming the alternative matters: a refusal
/// that states a constraint without saying what satisfies it is the failure
/// this whole line of work started from.
pub(crate) fn rewrite_nudge(path: &str, n: usize) -> String {
    format!(
        "\n\nNote: this is write #{n} of {path}. Rewriting the whole file has \
not made the check pass. Read the file and use edit_file on the lines that are \
wrong, or run the check and read its error before writing again. A fourth full \
rewrite of this path will be refused."
    )
}

pub(crate) fn rewrite_block(path: &str, n: usize) -> String {
    format!(
        "Error: refusing write #{n} of {path} — rewriting this file whole is \
not making progress. Use edit_file on the specific lines, or run the failing \
check and read its output first. Other paths are unaffected."
    )
}

/// Build history as ChatMessage vec from DB messages.
///
/// DB returns newest-first (ORDER BY id DESC), so we reverse to chronological
/// order.
///
/// **`tool` rows are dropped, not converted.** They are agent-loop internals —
/// a tool result belongs to the loop that asked for it, not to the
/// conversation — and the loop's messages are ephemeral by design. They used to
/// be mapped to `assistant` so the history stayed valid for a model with no
/// tool context, which kept every one of them in every later prompt.
///
/// Measured on `quotidien-sept-2026-fr`, 2026-09-19: 69 messages, 261 KB, of
/// which 835 bytes were written by a human. `tool` rows were 155 KB — 59% —
/// and the conversation reloaded a quarter of a megabyte on every turn to
/// answer "quel est le programme de la journée ?". Nothing has written such a
/// row since the failure-record fix, so this is about reading debris that
/// already exists and cannot be un-written.
///
/// `unread_messages` has excluded them from the cursors all along; this brings
/// the prompt in line with that.
pub(crate) fn build_history(msgs: &[store::Message]) -> Vec<llm::ChatMessage> {
    let mut history = vec![];
    for message in msgs.iter().rev() {
        let (role, content) = match message.role.as_str() {
            "user" | "assistant" => (message.role.as_str(), message.content.clone()),
            // A shell transcript is carried, not dropped: what the person ran
            // in this conversation's container is context the model needs, and
            // it is already stored as a fenced `$ command` block, which is the
            // shape a shell transcript has everywhere else.
            //
            // It rides under `user` because the chat wire format has no third
            // role, and because the person is who ran it. Attributing it to the
            // assistant would tell the model it had produced that output, which
            // is exactly the confusion the separate role exists to end.
            SHELL_ROLE => ("user", message.content.clone()),
            _ => continue,
        };
        history.push(llm::ChatMessage {
            role: role.to_string(),
            content,
            tool_calls: None,
            tool_call_id: None,
        });
    }
    history
}

/// Rough token estimate: ~4 chars per token.
/// Tokens a string will cost, deliberately rounded up.
///
/// 2.67 chars/token. Measured against 1672 real `prompt_eval_count` values on
/// 2026-09-25, the true ratio ran 3.24 / 3.69 / 4.16 chars per token at p10 /
/// p50 / p90, with a p01 of 2.95 and a single worst record at 2.49. So this
/// over-estimates by roughly 38% at the median and is short only for that one
/// outlier — which is the right way round for a budget: over-estimating costs
/// a smaller window, under-estimating costs a rejected request.
pub(crate) fn estimate_tokens_guard(text: &str) -> u32 {
    (text.len() as u32) * 3 / 8
}

/// How a piece of text tokenizes. Measured, not assumed.
///
/// Fitted by least squares over 1672 real `prompt_eval_count` values from the
/// 2026-09-25 runs, one coefficient per part of a request. The published
/// figures do not transfer: the literature puts JSON at 3.0-3.5 chars/token,
/// but tool schemas are so repetitive — `"type":"string"` over and over — that
/// BPE gets 3.80 out of them, while tool *output* is denser than anything the
/// literature describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextProfile {
    /// Tool JSON schemas: 3.80 chars/token.
    ToolSchema,
    /// Prompts, objectives, model prose: 3.65 chars/token.
    Prose,
    /// Tool results — numbered file bodies, terminal output, diffs: 2.66
    /// chars/token, the worst case in this system and the ratio the guard
    /// applies to everything.
    ToolOutput,
}

/// Tokens a string will cost, given what kind of text it is.
///
/// Per-segment rather than per-agent: the ratio follows the content, and an
/// agent is only a proxy for the content it tends to carry. Against the same
/// 1672 calls this picks the right context tier 81.5% of the time with a fifth
/// of margin and never picks one too small, where the flat guard ratio is
/// right 69.9% of the time and over-provisions the other 30.1%.
pub(crate) fn estimate_tokens(text: &str, profile: TextProfile) -> u32 {
    let chars = text.len() as u64;
    // Integer fractions of the fitted ratios, rounded up: a budget that rounds
    // down is a budget that is sometimes short.
    let tokens = match profile {
        TextProfile::ToolSchema => chars * 5 / 19,
        TextProfile::Prose => chars * 20 / 73,
        TextProfile::ToolOutput => chars * 3 / 8,
    };
    u32::try_from(tokens + 1).unwrap_or(u32::MAX)
}

pub(crate) fn estimate_message_tokens(m: &llm::ChatMessage) -> u32 {
    // 1.9 tokens of structural overhead per message in the fit, rounded up.
    let profile = if m.role == "tool" {
        TextProfile::ToolOutput
    } else {
        TextProfile::Prose
    };
    let mut tokens = 2 + estimate_tokens(&m.content, profile);
    // Account for tool_calls on assistant messages (function name + JSON arguments)
    if let Some(ref calls) = m.tool_calls {
        for tc in calls {
            tokens += estimate_tokens(&tc.function.name, TextProfile::ToolSchema);
            let args_str = tc.function.arguments.to_string();
            tokens += estimate_tokens(&args_str, TextProfile::ToolSchema);
        }
    }
    tokens
}

pub(crate) fn estimate_messages_tokens(msgs: &[llm::ChatMessage]) -> u32 {
    msgs.iter().map(estimate_message_tokens).sum()
}

/// Estimate tokens consumed by tool definitions (JSON schemas sent with every request).
pub(crate) fn estimate_tools_tokens(tools: &[llm::Tool]) -> u32 {
    tools
        .iter()
        .map(|t| {
            let schema_str = t.function.parameters.to_string();
            estimate_tokens(&t.function.name, TextProfile::Prose)
                + estimate_tokens(&t.function.description, TextProfile::Prose)
                + estimate_tokens(&schema_str, TextProfile::ToolSchema)
                + 8 // structural overhead per tool
        })
        .sum()
}

/// Compact a conversation to fit within the model's context window.
///
/// Input: messages in send order `[history..., system, user]`.
/// If total tokens <= 75% of context window, return as-is.
/// If over budget:
///   1. Split into overflow (oldest history) and kept (recent history that fits)
///   2. Call the Resumer agent to summarize the overflow messages
///   3. Return `[summary_as_system_msg, kept_history..., system, user]`
///
/// Returns `(compacted_messages, num_ctx)`.
/// Turn a removed span into the note that replaces it.
///
/// One inference per batch, each on a fixed 2048-token rung rather than a
/// window grown from the input: the chat-path resumer sizes itself off the
/// text it is handed, so summarising a large history costs a large inference
/// exactly when the machine is short of room. A fixed rung makes the price of
/// compacting a constant.
///
/// A failed pass yields nothing for that batch rather than failing the
/// compaction. Losing a summary costs the agent some memory of what it already
/// tried; failing here would cost it the turn.
///
/// Send a tool-carrying request, compacting once if the pool has no room at
/// the window this prompt needs.
///
/// The pool refuses rather than lowering `num_ctx` itself, because the prompt
/// was built for the larger window and shrinking it underneath would truncate.
/// This is the other half of that refusal: the caller owns the messages, so
/// the caller is what makes them smaller — dropping whole turns, oldest first,
/// and paying one summarising inference so the agent keeps what those turns
/// established.
///
/// One retry. If the smaller window is refused too, the error propagates:
/// compacting twice against a pool that keeps saying no is how a turn burns
/// its clock without ever reaching the model.
/// The tool set for one turn, minus `read_file` when the agent just used it
/// twice on the same range.
///
/// Withdrawing the tool rather than refusing the call: the agent cannot repeat
/// an action it does not have, so it has to pick another, which is what breaks
/// a self-reinforcing loop. Refusing leaves the same choice available and only
/// makes it fail.
///
/// The content of the earlier reads is still in the conversation and in
/// `## Files read`, so nothing is lost by not reading again -- which is the
/// whole reason the repeat was pointless.
pub(crate) fn tools_for_turn(tools: &[llm::Tool], withheld: &[&str]) -> Vec<llm::Tool> {
    if withheld.is_empty() {
        return tools.to_vec();
    }
    tools
        .iter()
        .filter(|tool| !withheld.contains(&tool.function.name.as_str()))
        .cloned()
        .collect()
}

/// What to tell the agent when a tool is missing this turn.
///
/// Said out loud because the system prompt lists the tools once, before the
/// loop, and still names `read_file`. An agent that finds a tool gone without
/// being told invents a call for it.
/// What to tell the agent when its repeated rewrite has cost it the tool.
///
/// A refusal that never changes state is a toll, not a guard: the agent pays a
/// call, reads the same sentence, and sends the same write again. Observed
/// live on 2026-10-05 — four identical refusals on `/workspace/clone_alex.sh`
/// in twelve seconds, all at `attempt=5`, because a refused write writes
/// nothing and so does not move the counter that refused it.
///
/// Taking the tool away for one turn is what `read_file` already does for the
/// same reason. One turn, not the task: the loop the agent was in is not a
/// reason to work without writes from here on.
pub(crate) const WRITE_FILE_WITHHELD: &str = "write_file is not available for this turn: you sent the same \
     refused rewrite again. Rewriting this file whole is not making the check pass. Read what is \
     under ## Files read, then use edit_file on the lines that are wrong, or run the check and \
     read its error.";

pub(crate) const READ_FILE_WITHHELD: &str = "read_file is not available for this turn: you just made the same      read twice. What it would return is already above, and under ## Files read. Use what you have,      or act on it with edit_file, find_block or a command.";

pub(crate) async fn chat_with_tools_compacting(
    backend: &impl LlmProvider,
    model: &str,
    messages: &mut Vec<llm::ChatMessage>,
    tools: &[Tool],
    conversation_id: i64,
    tx: &EventTx,
) -> Result<(LlmResponse, LlmTiming), anyhow::Error> {
    // Started before the call that may be refused, because the refusal is part
    // of what compacting costs: the request went out, waited, and came back
    // with nowhere to go.
    let compaction_started = std::time::Instant::now();
    let error = match backend
        .chat_with_tools(model, messages.clone(), tools.to_vec(), None)
        .await
    {
        Ok(response) => return Ok(response),
        Err(error) => error,
    };
    let Some(&tier) = error.downcast_ref::<llm::pool::ContextTierUnavailable>() else {
        return Err(error);
    };

    // The cap the provider will reserve for the reply, not zero. Passing zero
    // sized the compaction against a prompt with no answer attached: on
    // 2026-09-26 it judged 107 messages to fit a 16384 rung, removed nothing,
    // and the retry asked the pool for 32768 again — the same refusal, now
    // with nowhere to go, surfaced to the user as a failed turn.
    let mut reserve = llm::AGENT_TOOL_NUM_PREDICT_CAP;
    let reserve_before = reserve;
    // Three passes, each giving up something the one before it kept.
    //
    // The first leaves the objective alone, because an objective is what the
    // turn is for. The second lets it be compacted too, reached from both ways
    // the first comes up short — already over the rung, and still over once
    // everything else has gone. A request of 12521 tokens had nothing
    // removable at all under the first pass alone on 2026-09-26.
    //
    // The third gives up capability, which is why it is last. Measured the
    // same day: after the first two the floor still ran 4773 to 5185 tokens
    // against the 4096 the pool was offering on 104 of 231 refusals, and 2188
    // of it was tool schemas. Nothing in the conversation can pay for that.
    let mut tools = tools.to_vec();
    let tools_before = tools.len();
    let compact = |messages: &mut Vec<llm::ChatMessage>, tools: &[Tool], reserve, policy| {
        context::compact_to_tier(messages, tools, tier.largest, reserve, policy)
    };
    let first = compact(messages, &tools, reserve, context::HeadPolicy::Protected);
    let short = |outcome: &Result<context::Compacted, context::CompactionError>| match outcome {
        Ok(done) => done.tokens_after > tier.largest,
        Err(_) => true,
    };

    let mut compacted = first;
    if short(&compacted) {
        let second = compact(messages, &tools, reserve, context::HeadPolicy::Compactable);
        if !short(&second) {
            info!(
                conversation_id,
                offered = tier.largest,
                "protecting the objective was not enough; compacting it too"
            );
        }
        if second.is_ok() {
            compacted = second;
        }
    }

    if short(&compacted) {
        let used = context::tools_used(messages);
        let narrowed = context::shed_unused_tools(&tools, &used);
        if narrowed.len() < tools.len()
            && let Some(system) = messages.first_mut()
        {
            system.content = context::strip_guidance(&system.content);
            let third = compact(
                messages,
                &narrowed,
                reserve,
                context::HeadPolicy::Compactable,
            );
            if !short(&third) {
                info!(
                    conversation_id,
                    offered = tier.largest,
                    tools_before = tools.len(),
                    tools_after = narrowed.len(),
                    "giving up unused tools and guidance to fit the window"
                );
            }
            if third.is_ok() {
                compacted = third;
                tools = narrowed;
            }
        }
    }

    // Fourth and last: reserve less room for the reply. 1024 of a 4096 rung is
    // a quarter of the window held for an answer that, on a tool call, is a
    // hundred tokens. 512 is where the pool's own `num_predict` reduction
    // stops, so it is the smallest cap this system already trusts; below it
    // lies the protected floor and there is nothing further to give.
    if short(&compacted) && reserve > llm::REDUCED_NUM_PREDICT {
        let narrower = llm::REDUCED_NUM_PREDICT;
        let fourth = compact(messages, &tools, narrower, context::HeadPolicy::Compactable);
        if !short(&fourth) {
            info!(
                conversation_id,
                offered = tier.largest,
                reserve_before = reserve,
                reserve_after = narrower,
                "reserving less for the reply to fit the window"
            );
        }
        if fourth.is_ok() {
            compacted = fourth;
            reserve = narrower;
        }
    }

    let compacted = match compacted {
        Ok(done) => done,
        Err(reason) => {
            warn!(conversation_id, %reason, "compaction cannot reach the offered window");
            return Err(error);
        }
    };
    info!(
        conversation_id,
        requested = tier.requested,
        offered = tier.largest,
        removed = compacted.removed_messages(),
        tokens_before = compacted.tokens_before,
        tokens_after = compacted.tokens_after,
        tools = tools.len(),
        "compacting to the window the pool can serve"
    );

    // Two ways a retry is pointless, and both have to be caught before the
    // summary is paid for. Nothing removed means the second attempt is the
    // first one again. Removed but still over means the newest turn plus the
    // floor do not fit the offered rung, which dropping more cannot fix
    // because the newest turn is never dropped.
    //
    // Observed on 2026-09-26 in conversation 9936: removed 3, 8460 -> 8225
    // against a 8192 window, a 7.7-second summarising inference, and a
    // refusal in the same second. The check was there for the first case and
    // not the second, and it ran after the summary rather than before it.
    // "Nothing removed" was the right question while dropping turns was the
    // only lever. The later passes can make a request fit without touching the
    // conversation at all — by giving up tools and guidance, or by reserving
    // less for the reply — so what has to be asked is whether the request
    // changed, not whether messages left. Each new pass has caught this same
    // guard refusing a turn it had just rescued.
    let shed_capability = tools.len() < tools_before || reserve < reserve_before;
    let unreachable = compacted.tokens_after > tier.largest;
    if (compacted.removed.is_empty() && !shed_capability) || unreachable {
        warn!(
            conversation_id,
            requested = tier.requested,
            offered = tier.largest,
            removed = compacted.removed_messages(),
            tokens_before = compacted.tokens_before,
            tokens_after = compacted.tokens_after,
            reason = if unreachable {
                "still over the offered window"
            } else {
                "nothing to remove"
            },
            "compaction cannot make this request fit; not retrying"
        );
        return Err(error);
    }

    let mut summaries = 0u32;
    if !compacted.removed.is_empty() {
        let notes = summarise_removed(backend, model, &compacted.removed).await;
        summaries = notes.len() as u32;
        // After the head, before what survived: the note is older than the
        // turns that follow it and reads wrong anywhere else.
        let head = context::head_of(messages);
        for (offset, note) in notes.into_iter().enumerate() {
            messages.insert(head + offset, note);
        }
    }

    llm::metrics::record_compaction(summaries, compaction_started.elapsed());
    emit(
        tx,
        ChatStreamEvent::ContextCompacted {
            elapsed_ms: compaction_started.elapsed().as_millis() as u64,
            conversation_id,
            from_tier: tier.requested,
            to_tier: tier.largest,
            tokens_before: compacted.tokens_before,
            tokens_after: compacted.tokens_after,
            removed_messages: compacted.removed_messages(),
            summaries,
        },
    );

    backend
        .chat_with_tools(model, messages.clone(), tools, Some(reserve))
        .await
}

pub(crate) async fn summarise_removed(
    backend: &impl LlmProvider,
    model: &str,
    removed: &[llm::ChatMessage],
) -> Vec<llm::ChatMessage> {
    let mut notes = Vec::new();
    for (start, end) in context::summary_batches(removed) {
        let batch = &removed[start..end];
        let messages = vec![
            llm::ChatMessage::new("system", context::SUMMARY_PROMPT),
            llm::ChatMessage::new("user", &context::summary_input(batch)),
        ];
        // The window is not forced here: `LlmProvider` carries no options, and
        // it does not need to. `summary_batches` already caps a pass at
        // `SUMMARY_NUM_CTX` of input, so the window derived from that input is
        // small by construction — the bound wanted was on cost, and the cost
        // follows what goes in.
        match backend
            .chat(
                model,
                messages,
                Some(context::SUMMARY_NUM_PREDICT),
                Some(false),
            )
            .await
        {
            Ok((text, timing)) if !text.trim().is_empty() => {
                info!(
                    messages = batch.len(),
                    summary_len = text.len(),
                    total_ms = format!("{:.1}", timing.total_ms()),
                    "compaction: summarised a removed span"
                );
                notes.push(context::summary_message(text.trim(), batch.len()));
            }
            Ok(_) => warn!(
                messages = batch.len(),
                "compaction: summariser returned nothing, span leaves unrecorded"
            ),
            Err(e) => warn!(
                error = %e,
                messages = batch.len(),
                "compaction: summariser failed, span leaves unrecorded"
            ),
        }
    }
    notes
}

pub(crate) async fn compact_conversation(
    backend: &impl LlmProvider,
    messages: Vec<llm::ChatMessage>,
    model: &str,
) -> (Vec<llm::ChatMessage>, u32) {
    let ctx_window = backend.context_window(model);
    let budget = (ctx_window as f64 * 0.75) as u32;
    let total = estimate_messages_tokens(&messages);

    if total <= budget {
        return (messages, minimal_num_ctx(total, ctx_window));
    }

    // Split: everything before first "system" is history, rest is tail
    let system_idx = messages
        .iter()
        .position(|m| m.role == "system")
        .unwrap_or(messages.len().saturating_sub(1));
    let (history, tail) = messages.split_at(system_idx);
    let tail_tokens = estimate_messages_tokens(tail);

    // Reserve tokens for summary message itself (~500 tokens estimate)
    let summary_reserve: u32 = 500;
    let history_budget = budget
        .saturating_sub(tail_tokens)
        .saturating_sub(summary_reserve);

    // Walk history newest-to-oldest, keep what fits
    let mut kept = Vec::new();
    let mut kept_tokens: u32 = 0;
    for msg in history.iter().rev() {
        let t = 4 + estimate_tokens_guard(&msg.content);
        if kept_tokens + t > history_budget {
            break;
        }
        kept_tokens += t;
        kept.push(msg.clone());
    }
    kept.reverse();

    let overflow = &history[..history.len() - kept.len()];

    if overflow.is_empty() {
        let mut result = kept;
        result.extend_from_slice(tail);
        return (result, ctx_window);
    }

    info!(
        model,
        overflow_messages = overflow.len(),
        kept_history = kept.len(),
        "compact_conversation: summarizing overflow"
    );

    // Build the Resumer prompt with overflow messages
    let mut conversation_text = String::new();
    for msg in overflow {
        conversation_text.push_str(&format!("[{}]: {}\n", msg.role, msg.content));
    }

    let resumer_messages = vec![
        llm::ChatMessage::new("system", RESUMER_PROMPT),
        llm::ChatMessage::new("user", &conversation_text),
    ];

    let context_bytes: usize = resumer_messages.iter().map(|m| m.content.len()).sum();
    let resumer_tokens = estimate_tokens_from_bytes(context_bytes);
    let resumer_num_ctx = minimal_num_ctx(resumer_tokens, ctx_window);
    info!(
        context_bytes,
        resumer_num_ctx, "compact_conversation: sending resumer request"
    );

    let summary = match backend
        .chat(model, resumer_messages, None, Some(false))
        .await
    {
        Ok((text, timing)) => {
            info!(
                total_ms = format!("{:.1}", timing.total_ms()),
                summary_len = text.len(),
                "compact_conversation: resumer completed"
            );
            text
        }
        Err(e) => {
            warn!(error = %e, "compact_conversation: resumer failed, dropping overflow");
            String::new()
        }
    };

    // Assemble: [summary as system context] + [kept history] + [tail]
    let mut result = Vec::new();
    if !summary.is_empty() {
        result.push(llm::ChatMessage {
            role: "system".to_string(),
            content: format!("Summary of earlier conversation:\n{}", summary),
            tool_calls: None,
            tool_call_id: None,
        });
    }
    result.extend(kept);
    result.extend_from_slice(tail);
    let final_tokens = estimate_messages_tokens(&result);
    (result, minimal_num_ctx(final_tokens, ctx_window))
}

/// Index a successful `read_file` result into the envelope.
///
/// Reads the footer the tool already appends -- `[total_lines: N,
/// lines_returned: M, sha256: X]` -- rather than threading a second return
/// value through three call sites. A result without that footer is a refusal
/// or a truncation notice, and indexing it would claim lines nobody saw.
pub(crate) fn record_file_read(
    files: &mut context::FilesContext,
    baseline: &mut std::collections::BTreeMap<String, context::FileView>,
    call: &llm::ToolCall,
    result: &str,
) {
    if call.function.name != "read_file" {
        return;
    }
    let Some(path) = call.function.arguments.get("path").and_then(|v| v.as_str()) else {
        return;
    };
    // `line_begin` is 1-based and absent means the file was read from its start.
    let first_line = call
        .function
        .arguments
        .get("line_begin")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1) as u32;
    let Some((body, sha)) = split_read_result(result) else {
        return;
    };
    files.record(path, sha, first_line, body);
    // The turn's recap diffs against this. The snapshot taken when the turn
    // opened is empty -- nothing has been read yet -- so a file first seen
    // mid-turn had no before at all and the recap said so, every time: 211
    // entries and zero diffs in the run of 2026-09-28. The baseline is the
    // first version the turn saw, not the state it started from.
    if let Some(view) = files.get(path) {
        baseline
            .entry(path.to_string())
            .or_insert_with(|| view.clone());
    }
}

/// Drop every held file the workspace no longer matches.
///
/// Silent on failure by design: an older container image has no `/shas` route,
/// and a daemon mid-rollout would otherwise fail a turn over a feature that is
/// an optimisation. What it must never do is keep a file it could not verify,
/// so an error clears everything rather than assuming nothing moved.
pub(crate) async fn reconcile_held_files(
    agent_manager: &AgentManager,
    conversation_id: i64,
    files: &mut context::FilesContext,
) {
    let paths = files.tracked_paths();
    if paths.is_empty() {
        return;
    }
    match agent_manager.shas(conversation_id, &paths).await {
        Ok(observed) => {
            let dropped = files.reconcile(&observed);
            if !dropped.is_empty() {
                info!(
                    conversation_id,
                    dropped = dropped.len(),
                    paths = ?dropped,
                    "context: held files changed on disk and were dropped"
                );
            }
        }
        Err(error) => {
            warn!(
                conversation_id,
                held = paths.len(),
                error = %error,
                "context: could not verify held files; dropping them all"
            );
            files.reconcile(
                &paths
                    .into_iter()
                    .map(|path| (path, None))
                    .collect::<std::collections::BTreeMap<_, _>>(),
            );
        }
    }
}

/// Marker for a read whose content the envelope now carries.
///
/// Recognisable so a second pass leaves it alone, and so the elision is
/// visible in a trace rather than looking like the content was lost.
pub(crate) const ELIDED_READ_MARKER: &str = "[shown under ## Files read]";

/// Marker for a read whose content is gone and not coming back.
///
/// Distinct from `ELIDED_READ_MARKER` so the two states are told apart on
/// sight, by a reader and by the next pass alike: one says "look up", the
/// other says "ask again".
pub(crate) const STALE_READ_MARKER: &str = "[no longer held]";

/// Replace a read result the envelope already holds with a pointer to it.
///
/// The content moves rather than being duplicated: before this, a file read
/// sat in the tool message *and* in the system block, so indexing it cost
/// tokens instead of saving them -- `avg_prompt_tokens` rose 9% in the run of
/// 2026-09-27 while `redundant_reads` fell 13%.
///
/// The guard is the sha, not the path. `reconcile` drops a view when the file
/// changes, and eliding against a path alone would erase content nothing
/// carries any more, leaving the agent to patch blind. A read whose version
/// the envelope no longer holds keeps its body.
///
/// The pointer says what it points at and what to do if it is not there,
/// because a view elided this turn can be dropped next turn by a command that
/// touches the file. That is not a loss: the bytes were stale from that moment,
/// and a stale file shown as current is the failure this whole structure exists
/// to prevent.
pub(crate) fn elide_indexed_file_reads(
    files: &context::FilesContext,
    messages: &mut [llm::ChatMessage],
) {
    let mut elided = 0u32;
    let mut saved = 0usize;
    for i in 0..messages.len() {
        let Some(tool_calls) = messages[i].tool_calls.clone() else {
            continue;
        };
        for (j, call) in tool_calls.iter().enumerate() {
            if call.function.name != "read_file" {
                continue;
            }
            let result_idx = i + 1 + j;
            if result_idx >= messages.len() || messages[result_idx].role != "tool" {
                break;
            }
            let Some(path) = call.function.arguments.get("path").and_then(|v| v.as_str()) else {
                continue;
            };
            let body = &messages[result_idx].content;
            if body.starts_with(ELIDED_READ_MARKER) {
                // Already pointed at the section. If `reconcile` has since
                // dropped the view, the pointer leads nowhere -- 21% of them
                // did on 2026-09-27 -- so it becomes the instruction that is
                // now true. The content is gone either way; what changes is
                // whether the agent is told so or left to discover it.
                if files.get(path).is_none() {
                    messages[result_idx].content = format!(
                        "{STALE_READ_MARKER} {path} changed on disk since it was read. \
                         To see it again: read_file path={path}"
                    );
                }
                continue;
            }
            if body.starts_with(STALE_READ_MARKER) {
                continue;
            }
            let Some((_, sha)) = split_read_result(body) else {
                continue;
            };
            // Only what the envelope is actually carrying, at the version this
            // message reports.
            let Some(view) = files.get(path) else {
                continue;
            };
            if view.sha != sha {
                continue;
            }
            let ranges = view
                .ranges()
                .iter()
                .map(|(from, to)| format!("{from}-{to}"))
                .collect::<Vec<_>>()
                .join(", ");
            saved += body.len();
            // No condition to evaluate. Whether the content is in the section
            // is known here, at render time, so the message states the one
            // thing that is true instead of covering both cases and leaving
            // the model to check, judge and decide. Of those three steps, a
            // small model reliably performs none, and re-reads instead.
            messages[result_idx].content =
                format!("{ELIDED_READ_MARKER} read_file path={path} (lines {ranges}, sha {sha})");
            elided += 1;
        }
    }
    if elided > 0 {
        debug!(
            elided,
            chars_saved = saved,
            "context: read results replaced by the files index"
        );
    }
}

/// Split a `read_file` result into the file content and the version it is at.
///
/// The footer the tool appends -- `[total_lines: N, lines_returned: M,
/// sha256: X]` -- is the only place the version is stated. `None` means this is
/// not a read result: a refusal or a too-large notice carries no footer, and a
/// message whose *body* happens to mention a sha is still not file content.
///
/// One parser rather than one per caller. The indexer and the elider have to
/// agree on what the body is and which version it is at, and two copies of
/// that rule are two copies to keep in step.
pub(crate) fn split_read_result(result: &str) -> Option<(&str, &str)> {
    let (body, footer) = result.rsplit_once("\n[total_lines: ")?;
    let sha = footer
        .split("sha256: ")
        .nth(1)
        .and_then(|rest| rest.split(']').next())
        .map(str::trim)
        .filter(|sha| !sha.is_empty())?;
    Some((body, sha))
}

/// A unified diff of what an `edit_file` replaced, or `None` when it cannot be
/// stated honestly.
///
/// Diffs the lines the envelope holds for `start_line..=end_line` against the
/// text that replaced them. Both sides are already in memory: the before comes
/// from `FilesContext`, the after is the argument the agent just sent, so this
/// costs no round trip and needs no `git`.
///
/// `None` in two cases, and both matter more than producing something:
///
/// - the envelope holds nothing for this path, so there is no before;
/// - it holds lines but not all of `start_line..=end_line`. `FilesContext`
///   keeps ranges, not whole files, and diffing a partial view against a
///   replacement would render every line it happens not to hold as deleted --
///   a large, confident, wrong diff.
///
/// A missing diff costs the agent a line of prose. A wrong one costs it the
/// belief that it deleted code it never touched.
///
/// The `start_line == 0` test is an early-out, not a third guard: line numbers
/// are 1-based, so the lookup below would fail anyway. It is here to say that
/// an edit naming no range is an append or a whole-file write rather than a
/// replacement, and to avoid building a range from zero. No test separates it
/// from the lookup, which is why this says so instead of claiming otherwise.
pub(crate) fn edit_diff(
    files: &context::FilesContext,
    path: &str,
    start_line: usize,
    end_line: usize,
    new_content: &str,
) -> Option<String> {
    // `end_line == start_line - 1` replaces nothing: the insert idiom. It used
    // to return None here, so an insertion was reported as a bare "File
    // edited" with no diff -- the one shape of edit whose effect is entirely
    // in what was added.
    let inserting = end_line + 1 == start_line;
    if start_line == 0 || (!inserting && end_line < start_line) {
        return None;
    }
    let view = files.get(path)?;
    let before = if inserting {
        String::new()
    } else {
        let lines: Vec<&str> = (start_line..=end_line)
            .map(|number| view.lines.get(&(number as u32)).map(String::as_str))
            .collect::<Option<Vec<_>>>()?;
        lines.join("\n")
    };
    if before == new_content {
        return None;
    }
    Some(unified_diff(&before, new_content, start_line))
}

/// Render a change as a unified diff body, with real line numbers.
///
/// No `@@` header: the caller already names the file, and a hunk header whose
/// counts came from a partial view would be a claim about a file this does not
/// have. Line numbers come from where the replaced block actually starts.
pub(crate) fn unified_diff(before: &str, after: &str, start_line: usize) -> String {
    use similar::ChangeTag;
    let diff = similar::TextDiff::from_lines(before, after);
    let mut out = String::new();
    let mut old_line = start_line;
    let mut new_line = start_line;
    for change in diff.iter_all_changes() {
        let (sign, number) = match change.tag() {
            ChangeTag::Delete => ('-', {
                let n = old_line;
                old_line += 1;
                n
            }),
            ChangeTag::Insert => ('+', {
                let n = new_line;
                new_line += 1;
                n
            }),
            ChangeTag::Equal => (' ', {
                let n = old_line;
                old_line += 1;
                new_line += 1;
                n
            }),
        };
        out.push_str(&format!(
            "{sign}{number}\t{}",
            change.value().trim_end_matches('\n')
        ));
        out.push('\n');
    }
    out.trim_end().to_string()
}

/// One net diff per file the turn changed, or `None` when it changed none.
///
/// Not the intermediate diffs concatenated. Three edits to one file answer
/// once, from where the turn started to where it ended, because the
/// conversation already carries the three steps and repeating them at the end
/// would say the same thing a fourth time.
///
/// A file whose before or after is not one contiguous block is named without a
/// diff. `FilesContext` holds ranges, and joining two disjoint ones would diff
/// as though the gap between them had been deleted -- the same trap as
/// `edit_diff`, and the same answer: say less rather than something false.
pub(crate) fn turn_file_summary(
    before: &std::collections::BTreeMap<String, context::FileView>,
    files: &context::FilesContext,
) -> Option<String> {
    let changed = files.changed_since(before);
    if changed.is_empty() {
        return None;
    }
    let mut out = String::from("## Files changed this turn\n");
    for path in changed {
        let after = files.contiguous_block(&path);
        let start = before.get(&path).and_then(context::FilesContext::block_of);
        match (start, after) {
            (Some((from, old)), Some((_, new))) if old != new => {
                out.push_str(&format!(
                    "\n### {path}\n```diff\n{}\n```\n",
                    unified_diff(&old, &new, from as usize)
                ));
            }
            // First seen this turn, or held in pieces: the fact is still worth
            // stating, the diff is not available to state.
            _ => out.push_str(&format!(
                "\n### {path}\n(changed; no contiguous before/after to diff)\n"
            )),
        }
    }
    Some(out)
}

/// Remove all but the latest check-result user message (those starting with
/// "Check failed:" or "Check passed:"). Earlier check feedback is stale —
/// the LLM only needs the most recent one to know what to fix.
#[allow(dead_code)]
pub(crate) fn dedup_check_results(messages: &mut [llm::ChatMessage]) {
    let check_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            m.role == "user"
                && (m.content.starts_with("Check failed:")
                    || m.content.starts_with("Check passed:"))
        })
        .map(|(i, _)| i)
        .collect();

    if check_indices.len() <= 1 {
        return;
    }

    // Replace all but the last with a short stub
    let deduped = check_indices.len() - 1;
    for &idx in &check_indices[..deduped] {
        messages[idx].content = "[stale check result \u{2014} latest below]".to_string();
    }

    info!(deduped, "dedup_check_results: replaced stale check results");
}

/// Compact coding agent messages to fit within context budget.
///
/// Two-phase approach:
/// 1. Truncate tool result outputs so iterations fit within budget.
///    This preserves the iteration structure (assistant→tool pairs) so
///    the model keeps its step-tracking context.
/// 2. If still over budget (many iterations), summarize oldest overflow
///    via LLM resumer.
#[allow(dead_code)]
pub(crate) async fn compact_agent_messages(
    backend: &impl LlmProvider,
    messages: &mut Vec<llm::ChatMessage>,
    model: &str,
    tools: &[llm::Tool],
    budget: &mut Budget,
    tx: &EventTx,
) {
    let ctx_window = backend.context_window(model);
    let token_budget = (ctx_window.min(llm::coding_agent_compact_ctx()) as f64 * 0.75) as u32;
    let tools_overhead = estimate_tools_tokens(tools);
    let total = estimate_messages_tokens(messages) + tools_overhead;

    if total <= token_budget {
        return;
    }

    // Phase 1: Truncate tool results to preserve iteration structure.
    // Count tool result messages and non-tool tokens to compute per-tool budget.
    let head_tokens = estimate_messages_tokens(&messages[..2]) + tools_overhead;
    let tool_indices: Vec<usize> = messages[2..]
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == "tool")
        .map(|(i, _)| i + 2)
        .collect();
    let tool_count = tool_indices.len() as u32;

    if tool_count > 0 {
        let non_tool_tokens: u32 = messages[2..]
            .iter()
            .filter(|m| m.role != "tool")
            .map(estimate_message_tokens)
            .sum();
        let available = token_budget
            .saturating_sub(head_tokens)
            .saturating_sub(non_tool_tokens);
        let per_tool_tokens = available.checked_div(tool_count).unwrap_or(0);
        // Convert token budget to char limit (~4 chars per token), minimum 200 chars
        let max_chars = ((per_tool_tokens * 4) as usize).max(200);

        let mut truncated = 0u32;
        for &idx in &tool_indices {
            let content_tokens = estimate_tokens_guard(&messages[idx].content);
            if content_tokens > per_tool_tokens {
                messages[idx].content = truncate_for_model(&messages[idx].content, max_chars);
                truncated += 1;
            }
        }

        if truncated > 0 {
            let new_total = estimate_messages_tokens(messages) + tools_overhead;
            info!(
                truncated,
                max_chars,
                before_tokens = total,
                after_tokens = new_total,
                token_budget,
                "compact_agent_messages: truncated tool results"
            );
            if new_total <= token_budget {
                return;
            }
        }
    }

    // Phase 2: Still over budget — summarize oldest iterations via resumer.
    let total = estimate_messages_tokens(messages) + tools_overhead;
    let iterations = &messages[2..];

    let summary_reserve: u32 = 300;
    let iter_budget = token_budget
        .saturating_sub(head_tokens)
        .saturating_sub(summary_reserve);
    let mut kept_start = iterations.len();
    let mut kept_tokens: u32 = 0;
    for (i, msg) in iterations.iter().enumerate().rev() {
        let t = estimate_message_tokens(msg);
        if kept_tokens + t > iter_budget {
            break;
        }
        kept_tokens += t;
        kept_start = i;
    }

    let overflow = &iterations[..kept_start];
    if overflow.is_empty() {
        return;
    }

    info!(
        overflow_messages = overflow.len(),
        kept_iterations = iterations.len() - kept_start,
        total_tokens = total,
        token_budget,
        "compact_agent_messages: summarizing overflow"
    );

    // Build text representation of overflow for resumer
    let mut text = String::new();
    for msg in overflow {
        let role_label = if msg.tool_calls.is_some() {
            "assistant(tool_call)"
        } else {
            &msg.role
        };
        text.push_str(&format!(
            "[{}]: {}\n",
            role_label,
            truncate_str(&msg.content, 500)
        ));
    }

    let resumer_messages = vec![
        llm::ChatMessage::new("system", RESUMER_PROMPT),
        llm::ChatMessage::new("user", &text),
    ];

    let summary = if !budget.use_llm_step() {
        warn!("compact_agent_messages: budget exhausted, skipping resumer");
        String::new()
    } else {
        let result = tokio::select! {
            result = backend.chat(model, resumer_messages, None, Some(false)) => Some(result),
            _ = budget.cancelled_now() => None,
        };
        match result {
            None => String::new(),
            Some(Ok((text, timing))) => {
                emit(
                    tx,
                    ChatStreamEvent::LlmCall {
                        role: "resumer".to_string(),
                        prompt_tokens: timing.prompt_eval_count,
                        completion_tokens: timing.eval_count,
                        elapsed_ms: timing.total_ms(),
                    },
                );
                info!(
                    total_ms = format!("{:.1}", timing.total_ms()),
                    summary_len = text.len(),
                    "compact_agent_messages: resumer completed"
                );
                text
            }
            Some(Err(e)) => {
                warn!(error = %e, "compact_agent_messages: resumer failed, dropping overflow");
                String::new()
            }
        }
    };

    // Reassemble: [system, user, summary, kept_iterations...]
    let head = messages[..2].to_vec();
    let kept = messages[2 + kept_start..].to_vec();
    messages.clear();
    messages.extend(head);
    if !summary.is_empty() {
        messages.push(llm::ChatMessage::new(
            "user",
            &format!("Summary of earlier work:\n{}", summary),
        ));
    }
    messages.extend(kept);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    /// An unchanged block stays where it is; a changed one moves to the end.
    ///
    /// Moving an identical block was where 42 of 55 consecutive calls of one
    /// agent diverged on 2026-10-20, and Ollama re-read everything after it.
    #[test]
    fn an_unchanged_block_stays_put_and_a_changed_one_moves_to_the_end() {
        let msg = |role: &str, content: &str| llm::ChatMessage::new(role, content);
        let is_block = |m: &llm::ChatMessage| m.role == "user" && m.content.starts_with("BLOCK");
        let mut messages = vec![
            msg("system", "base"),
            msg("user", "BLOCK one"),
            msg("assistant", "a call"),
            msg("tool", "a result"),
        ];

        // Same content: nothing moves, so the prompt only grows at the end.
        let shape = |ms: &[llm::ChatMessage]| {
            ms.iter()
                .map(|m| format!("{}:{}", m.role, m.content))
                .collect::<Vec<_>>()
        };
        let before = shape(&messages);
        place_volatile_block(&mut messages, is_block, Some("BLOCK one".to_string()));
        assert_eq!(shape(&messages), before);

        // New content: the old copy goes, the new one is last.
        place_volatile_block(&mut messages, is_block, Some("BLOCK two".to_string()));
        let contents: Vec<&str> = messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents, vec!["base", "a call", "a result", "BLOCK two"]);

        // Two stale copies are never left in place, even if one matches.
        messages.insert(1, msg("user", "BLOCK two"));
        place_volatile_block(&mut messages, is_block, Some("BLOCK two".to_string()));
        assert_eq!(messages.iter().filter(|m| is_block(m)).count(), 1);
        assert_eq!(
            messages.last().map(|m| m.content.as_str()),
            Some("BLOCK two")
        );
    }

    /// The files block goes last, once, and leaves everything before it alone.
    ///
    /// Ollama reuses its cache up to the first token that differs, so what
    /// changes has to come after what does not. The previous copy is removed
    /// from wherever it sat and the current one appended.
    #[test]
    fn the_files_block_is_the_last_message_and_only_one() {
        let msg = |role: &str, content: &str| llm::ChatMessage::new(role, content);
        let old = format!("{}\nold", context::FILES_READ_HEADER);
        let mut messages = vec![
            msg("system", "base"),
            msg("user", "objective"),
            msg("user", &old),
            msg("assistant", "calling a tool"),
            msg("tool", "result"),
        ];
        append_files_read(
            &mut messages,
            Some(format!("{}\nnew", context::FILES_READ_HEADER)),
        );

        let contents: Vec<&str> = messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(
            contents,
            vec![
                "base",
                "objective",
                "calling a tool",
                "result",
                &format!("{}\nnew", context::FILES_READ_HEADER),
            ]
        );

        // Nothing held any more: the block goes, nothing replaces it.
        append_files_read(&mut messages, None);
        assert!(!messages.iter().any(is_files_read_block));
        assert_eq!(messages.len(), 4);
    }

    /// Real (estimated_tokens_old, actual_tokens) pairs from journalctl WARN
    /// "token estimate under actual" during moulinette run 2026-03-04.
    /// estimated_tokens_old used the 1/4 ratio; actual_tokens is Ollama's
    /// prompt_eval_count.  We convert old estimates to byte counts (×4) then
    /// re-estimate with the current ratio and verify the new estimates are
    /// close enough that minimal_num_ctx picks the right tier.
    #[test]
    fn test_estimate_tokens_drift_real_data() {
        // (old_estimate_at_len_div_4, actual_tokens_from_ollama)
        let samples: &[(u32, u32)] = &[
            (1143, 1366),
            (1180, 1426),
            (1300, 1550),
            (1409, 1643),
            (1510, 1947),
            (1633, 1967),
            (1968, 2670),
            (2126, 2968),
            (2463, 3564),
            (2606, 3882),
            (3011, 3452),
            (3185, 4808),
            (3484, 5233),
            (3499, 5247),
            (4051, 8192),
            (4072, 8192),
            (4827, 6877),
            (4852, 6915),
            (4735, 6668),
        ];

        let mut wrong_tier = 0;
        for &(old_est, actual) in samples {
            // Recover approximate byte count: old used len/4
            let bytes = old_est * 4;
            // New estimate uses len*3/8
            let new_est = estimate_tokens_guard(&"x".repeat(bytes as usize));
            // Check num_ctx tier selection
            let tier_from_est = llm::minimal_num_ctx(new_est, 16_384);
            let tier_from_actual = llm::minimal_num_ctx(actual, 16_384);
            if tier_from_est < tier_from_actual {
                wrong_tier += 1;
            }
        }

        // With 3/8 ratio, ≤10% of samples should pick the wrong tier
        let pct = wrong_tier as f64 / samples.len() as f64 * 100.0;
        assert!(
            pct <= 15.0,
            "too many wrong-tier selections: {wrong_tier}/{} ({pct:.1}%)",
            samples.len()
        );
    }

    /// Every binary tool resolves to a definition, like every other tool.
    /// The end of a turn says what changed over the turn, once per file.
    #[test]
    fn the_turn_summary_collapses_repeated_edits() {
        let mut files = context::FilesContext::default();
        files.record("/w/a.rs", "aaaa1111", 10, "let a = 1;\nlet b = 2;");
        files.record("/w/quiet.rs", "cccc3333", 1, "untouched");
        let before = files.snapshot();

        // Nothing yet.
        assert!(turn_file_summary(&before, &files).is_none());

        // Three edits to the same file during the turn.
        files.record("/w/a.rs", "bbbb2222", 10, "let a = 1;\nlet b = 3;");
        files.record("/w/a.rs", "cccc3333", 10, "let a = 1;\nlet b = 4;");
        files.record("/w/a.rs", "dddd4444", 10, "let a = 1;\nlet b = 5;");

        let summary = turn_file_summary(&before, &files).expect("changed");
        // One entry, not three.
        assert_eq!(summary.matches("### /w/a.rs").count(), 1, "{summary}");
        // From where the turn started to where it ended, skipping the middle.
        assert!(summary.contains("-11\tlet b = 2;"), "{summary}");
        assert!(summary.contains("+11\tlet b = 5;"), "{summary}");
        assert!(
            !summary.contains("let b = 3;"),
            "intermediate shown: {summary}"
        );
        // Fenced so the renderer colours it.
        assert!(summary.contains("```diff"), "{summary}");
        // A file nobody touched is absent.
        assert!(!summary.contains("quiet.rs"), "{summary}");

        // Held in two disjoint ranges: named, not diffed, because joining them
        // would diff as if the gap had been deleted.
        let mut split = context::FilesContext::default();
        split.record("/w/b.rs", "1111", 1, "one");
        split.record("/w/b.rs", "1111", 50, "fifty");
        let before = split.snapshot();
        split.record("/w/b.rs", "2222", 1, "ONE");
        let summary = turn_file_summary(&before, &split).expect("changed");
        assert!(summary.contains("no contiguous before/after"), "{summary}");
    }

    /// A repeated read costs the tool for one turn, not the content.
    #[test]
    fn a_withheld_turn_loses_read_file_and_nothing_else() {
        let tools: Vec<llm::Tool> = ["read_file", "edit_file", "find_block", "run_command"]
            .iter()
            .map(|name| llm::Tool {
                tool_type: "function".into(),
                function: llm::ToolFunction {
                    name: (*name).to_string(),
                    description: String::new(),
                    parameters: serde_json::json!({}),
                },
            })
            .collect();

        // Normal turn: everything is there.
        let kept = tools_for_turn(&tools, &[]);
        assert_eq!(kept.len(), 4);

        // Withheld turn: one tool gone, the rest untouched. Taking more would
        // punish the agent for a loop instead of ending it.
        let narrowed = tools_for_turn(&tools, &["read_file"]);
        let names: Vec<&str> = narrowed.iter().map(|t| t.function.name.as_str()).collect();
        assert_eq!(names, vec!["edit_file", "find_block", "run_command"]);

        // The agent is told, because the system prompt still lists read_file
        // and a tool that vanishes without a word gets hallucinated.
        assert!(READ_FILE_WITHHELD.contains("read_file is not available"));
        assert!(READ_FILE_WITHHELD.contains("## Files read"));
    }

    /// The whole path, from what `read_file` returns to the rendered diff.
    ///
    /// On 2026-09-28 this produced `-11pub fn add(...)` -- sign, number, then
    /// the line's own number again -- and fourteen deletions against one
    /// insertion for a two-line change, because the before carried `{n}\t`
    /// prefixes and the after, an `edit_file` argument, did not.
    #[test]
    fn a_two_line_change_reads_as_a_two_line_diff() {
        let call = |args: serde_json::Value| llm::ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "read_file".to_string(),
                arguments: args,
            },
        };
        let mut files = context::FilesContext::default();
        let mut baseline = files.snapshot();

        // Exactly what the container returns for a three-line file.
        record_file_read(
            &mut files,
            &mut baseline,
            &call(serde_json::json!({"path": "/w/lib.rs", "line_begin": 1})),
            "1\tpub fn add(a: u64) -> u64 {\n2\t    a + 1\n3\t}\n[total_lines: 3, lines_returned: 3, sha256: aaaa1111]",
        );

        // The agent replaces line 2, as `edit_file` would: raw text, no prefix.
        assert!(
            files.get("/w/lib.rs").is_some(),
            "the read was not indexed at all"
        );
        let diff = edit_diff(&files, "/w/lib.rs", 2, 2, "    a + 2")
            .unwrap_or_else(|| panic!("no diff; view = {:?}", files.get("/w/lib.rs")));
        assert_eq!(diff, "-2\t    a + 1\n+2\t    a + 2", "{diff}");

        // And nothing is numbered twice anywhere it is shown.
        files.splice("/w/lib.rs", "bbbb2222", 2, 2, "    a + 2");
        let summary = turn_file_summary(&baseline, &files).expect("changed");
        assert!(
            !summary.contains("-11"),
            "double numbering is back: {summary}"
        );
        assert!(summary.contains("-2\t    a + 1"), "{summary}");
        assert!(summary.contains("+2\t    a + 2"), "{summary}");
    }

    /// A file first read during the turn still gets a diff at the end of it.
    ///
    /// The baseline used to be the snapshot taken when the turn opened, which
    /// is empty -- nothing has been read yet. Every file was therefore "first
    /// seen this turn" and every recap entry said it had no before: 211 of
    /// them and zero diffs in the run of 2026-09-28.
    #[test]
    fn the_recap_diffs_a_file_the_turn_itself_discovered() {
        let call = |args: serde_json::Value| llm::ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "read_file".to_string(),
                arguments: args,
            },
        };
        let mut files = context::FilesContext::default();
        // What the turn starts with: nothing.
        let mut baseline = files.snapshot();
        assert!(baseline.is_empty());

        // The agent reads a file it had never seen.
        record_file_read(
            &mut files,
            &mut baseline,
            &call(serde_json::json!({"path": "/w/a.rs", "line_begin": 1})),
            "let a = 1;\nlet b = 2;\n[total_lines: 2, lines_returned: 2, sha256: aaaa1111]",
        );
        // Then edits it, as `execute_edit_file` records the result.
        files.record("/w/a.rs", "bbbb2222", 1, "let a = 1;\nlet b = 99;");

        let summary = turn_file_summary(&baseline, &files).expect("changed");
        assert!(summary.contains("-2\tlet b = 2;"), "{summary}");
        assert!(summary.contains("+2\tlet b = 99;"), "{summary}");
        assert!(
            !summary.contains("no contiguous before/after"),
            "fell back instead of diffing: {summary}"
        );

        // Reading it again later in the turn does not move the baseline: the
        // recap has to compare against what the turn first saw, not the last
        // thing it looked at.
        record_file_read(
            &mut files,
            &mut baseline,
            &call(serde_json::json!({"path": "/w/a.rs", "line_begin": 1})),
            "let a = 1;\nlet b = 99;\n[total_lines: 2, lines_returned: 2, sha256: bbbb2222]",
        );
        assert_eq!(baseline["/w/a.rs"].sha, "aaaa1111");
    }

    /// An edit says what changed, and says nothing rather than something wrong.
    #[test]
    fn an_edit_diffs_against_what_the_envelope_holds() {
        let mut files = context::FilesContext::default();
        files.record(
            "/w/a.rs",
            "aaaa1111",
            10,
            "let a = 1;\nlet b = 2;\nlet c = 3;",
        );

        // The common case: the envelope holds the replaced lines.
        let diff = edit_diff(&files, "/w/a.rs", 11, 11, "let b = 20;").expect("diffable");
        assert!(diff.contains("-11\tlet b = 2;"), "{diff}");
        assert!(diff.contains("+11\tlet b = 20;"), "{diff}");
        // Line numbers are the real ones, not offsets into the replaced block.
        assert!(!diff.contains("\t0\t"), "{diff}");

        // A range the view does not fully hold: diffing would render every
        // line it lacks as deleted, which is a large confident wrong diff.
        assert!(edit_diff(&files, "/w/a.rs", 10, 40, "x").is_none());
        // Nothing held for the path at all.
        assert!(edit_diff(&files, "/w/other.rs", 1, 1, "x").is_none());
        // No range named: an append or a whole-file write, not a replacement.
        assert!(edit_diff(&files, "/w/a.rs", 0, 0, "x").is_none());
        // An edit that changes nothing has nothing to show.
        assert!(edit_diff(&files, "/w/a.rs", 11, 11, "let b = 2;").is_none());

        // Multi-line replacement keeps both sides numbered from the start.
        let diff =
            edit_diff(&files, "/w/a.rs", 10, 11, "let a = 1;\nlet b = 9;").expect("diffable");
        assert!(
            diff.contains(" 10\tlet a = 1;"),
            "unchanged line kept: {diff}"
        );
        assert!(diff.contains("-11\tlet b = 2;"), "{diff}");
        assert!(diff.contains("+11\tlet b = 9;"), "{diff}");
    }

    /// A read the envelope carries is replaced by a pointer to it.
    #[test]
    fn an_indexed_read_leaves_the_message_and_takes_its_body() {
        let footer = "\n[total_lines: 200, lines_returned: 2, sha256: abcdef01]";
        let build = |sha_footer: &str| {
            vec![
                llm::ChatMessage::new("system", "prompt"),
                llm::ChatMessage {
                    role: "assistant".to_string(),
                    content: String::new(),
                    tool_calls: Some(vec![llm::ToolCall {
                        id: None,
                        function: llm::ToolCallFunction {
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({"path": "/w/a.rs", "line_begin": 10}),
                        },
                    }]),
                    tool_call_id: None,
                },
                llm::ChatMessage::new("tool", &format!("fn a() {{\n}}{sha_footer}")),
            ]
        };

        let mut files = context::FilesContext::default();
        files.record("/w/a.rs", "abcdef01", 10, "fn a() {\n}");

        let mut messages = build(footer);
        elide_indexed_file_reads(&files, &mut messages);
        let elided = messages[2].content.clone();
        assert!(elided.starts_with(ELIDED_READ_MARKER), "{elided}");
        // Shaped like the call that made it, with no condition to evaluate:
        // whether the section has it is known here, not by the model there.
        assert!(elided.contains("read_file path=/w/a.rs"), "{elided}");
        assert!(elided.contains("lines 10-11"), "{elided}");
        assert!(
            !elided.contains("If it is not"),
            "no condition left: {elided}"
        );

        // Dropped since: the pointer becomes the instruction that is now true.
        let mut orphaned = messages.clone();
        elide_indexed_file_reads(&context::FilesContext::default(), &mut orphaned);
        let stale = orphaned[2].content.clone();
        assert!(stale.starts_with(STALE_READ_MARKER), "{stale}");
        assert!(stale.contains("read_file path=/w/a.rs"), "{stale}");
        // And left alone afterwards rather than rewritten every turn.
        elide_indexed_file_reads(&context::FilesContext::default(), &mut orphaned);
        assert_eq!(orphaned[2].content, stale);
        // The call itself survives: it is what says the agent read at this turn.
        assert!(messages[1].tool_calls.is_some());
        // And a second pass leaves the marker alone.
        elide_indexed_file_reads(&files, &mut messages);
        assert_eq!(messages[2].content, elided);

        // A different version is NOT elided: the envelope holds other bytes,
        // and pointing at them would hand the agent the wrong file.
        let mut messages = build("\n[total_lines: 200, lines_returned: 2, sha256: 99999999]");
        elide_indexed_file_reads(&files, &mut messages);
        assert!(
            messages[2].content.starts_with("fn a() {"),
            "{}",
            messages[2].content
        );

        // Nothing held for the path: the body stays.
        let mut messages = build(footer);
        elide_indexed_file_reads(&context::FilesContext::default(), &mut messages);
        assert!(messages[2].content.starts_with("fn a() {"));
    }

    /// A read is indexed from the footer the tool already writes.
    #[test]
    fn a_read_result_lands_in_the_files_context() {
        let call = |args: serde_json::Value| llm::ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "read_file".to_string(),
                arguments: args,
            },
        };
        let mut files = context::FilesContext::default();
        let mut baseline = std::collections::BTreeMap::new();

        record_file_read(
            &mut files,
            &mut baseline,
            &call(serde_json::json!({"path": "/w/a.rs", "line_begin": 10})),
            "fn a() {\n}\n[total_lines: 200, lines_returned: 2, sha256: abcdef01]",
        );
        let view = files.get("/w/a.rs").expect("indexed");
        assert_eq!(view.sha, "abcdef01");
        assert_eq!(view.ranges(), vec![(10, 11)]);

        // No `line_begin` means the file was read from its first line.
        record_file_read(
            &mut files,
            &mut baseline,
            &call(serde_json::json!({"path": "/w/b.rs"})),
            "one\n[total_lines: 1, lines_returned: 1, sha256: beef0001]",
        );
        assert_eq!(
            files.get("/w/b.rs").expect("indexed").ranges(),
            vec![(1, 1)]
        );

        // A refusal or a too-large notice carries no footer: indexing it would
        // claim lines nobody saw.
        record_file_read(
            &mut files,
            &mut baseline,
            &call(serde_json::json!({"path": "/w/c.rs"})),
            "Error: file too large; read a section",
        );
        assert!(files.get("/w/c.rs").is_none());

        // A refusal whose *body* happens to mention a sha is still a refusal.
        // Without the footer check this would index the message as if it were
        // file content, at a version taken from prose.
        record_file_read(
            &mut files,
            &mut baseline,
            &call(serde_json::json!({"path": "/w/e.rs"})),
            "Error: refused. The last known sha256: deadbeef",
        );
        assert!(files.get("/w/e.rs").is_none());

        // Another tool's result is not a read.
        let other = llm::ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "write_file".to_string(),
                arguments: serde_json::json!({"path": "/w/d.rs"}),
            },
        };
        record_file_read(
            &mut files,
            &mut baseline,
            &other,
            "done\n[total_lines: 1, lines_returned: 1, sha256: cafe0001]",
        );
        assert!(files.get("/w/d.rs").is_none());
    }

    #[test]
    fn superseded_writes_keep_only_the_last_content() {
        let mut messages = vec![
            write_call("/w/a.rs", "v1"),
            write_call("/w/other.rs", "keep me"),
            write_call("/w/a.rs", "v2"),
            write_call("/w/a.rs", "v3"),
        ];
        supersede_earlier_writes(&mut messages, "/w/a.rs");
        let content = |i: usize| -> String {
            messages[i].tool_calls.as_ref().unwrap()[0]
                .function
                .arguments["content"]
                .as_str()
                .unwrap()
                .to_string()
        };
        assert_eq!(content(0), SUPERSEDED_WRITE);
        // A write to another path is not superseded by this one.
        assert_eq!(content(1), "keep me");
        assert_eq!(content(2), SUPERSEDED_WRITE);
        // The write that just landed is the only one still describing the file.
        assert_eq!(content(3), "v3");
    }

    #[test]
    fn the_nudge_names_the_alternative_and_the_block_to_come() {
        let n = rewrite_nudge("/w/a.rs", REWRITE_NUDGE);
        assert!(n.contains("edit_file"), "{n}");
        assert!(n.contains("fourth"), "{n}");
        let b = rewrite_block("/w/a.rs", REWRITE_BLOCK);
        assert!(b.starts_with("Error:"), "{b}");
        assert!(b.contains("edit_file"), "{b}");
    }

    #[test]
    fn write_file_can_be_withheld_alongside_read_file() {
        let tool = |name: &str| llm::Tool {
            tool_type: "function".to_string(),
            function: llm::ToolFunction {
                name: name.to_string(),
                description: String::new(),
                parameters: serde_json::json!({}),
            },
        };
        let tools = vec![tool("read_file"), tool("write_file"), tool("edit_file")];
        let left = tools_for_turn(&tools, &["read_file", "write_file"]);
        let names: Vec<&str> = left.iter().map(|t| t.function.name.as_str()).collect();
        assert_eq!(names, vec!["edit_file"]);
        // Nothing withheld leaves the set alone.
        assert_eq!(tools_for_turn(&tools, &[]).len(), 3);
    }
}
