//! Helpers shared by the unit tests of several modules.

#![allow(dead_code)]

use crate::*;
pub(crate) use store::CompletionRule::{Acted, MustWriteTarget, Replied};

pub(crate) fn message(metadata: Option<&str>) -> store::Message {
    store::Message {
        id: 1,
        conversation_id: 1,
        user: "local".into(),
        role: "user".into(),
        content: String::new(),
        metadata: metadata.map(str::to_owned),
        agent_id: None,
        created_at: String::new(),
    }
}

pub(crate) fn task(id: i64, owner: &str, status: &str, check: &str) -> store::ConversationTask {
    store::ConversationTask {
        id,
        conversation_id: 1,
        scope: "conversation".into(),
        title: format!("task {id}"),
        details: None,
        check_command: check.to_string(),
        check_tool: None,
        check_args: None,
        expected_output: None,
        status: status.to_string(),
        created_by: "lawrence".into(),
        assigned_to: Some(owner.to_string()),
        created_at: String::new(),
        proven_at: (status == store::TASK_STATUS_PROVEN).then(|| "now".to_string()),
        kind: store::TASK_KIND_TASK.to_string(),
        answer: None,
    }
}

pub(crate) fn agent_with_tools(tools: &str) -> store::Agent {
    store::Agent {
        id: 1,
        name: "test".to_string(),
        enabled: true,
        prompt: String::new(),
        model: Vec::new(),
        power_mode: "normal".to_string(),
        summary: String::new(),
        tools: store::AgentTool::parse_list(tools),
        completion_rule: store::CompletionRule::Replied,
        created_at: String::new(),
        image: "command-agent:latest".to_string(),
    }
}

pub(crate) fn names(tools: &[Tool]) -> Vec<String> {
    tools.iter().map(|t| t.function.name.clone()).collect()
}

/// The real coding-agent tool set, so coercion is exercised against the
/// same schemas the agent actually sees.
pub(crate) fn agent_tools() -> Vec<llm::Tool> {
    vec![
        run_command_tool(),
        write_file_tool(),
        edit_file_tool(),
        read_file_tool(),
        find_block_tool(),
        tools::find("continuity").expect("registered").definition(),
    ]
}

/// Verbatim from the daemon logs of run 16h45 — the exact text
/// qwen3-coder produced instead of a structured tool call, including the
/// unmatched </tool_call> it appends.
pub(crate) const XML_WRITE_FILE: &str = "<function=write_file>
<parameter=path>
/workspace/fib.py
</parameter>
<parameter=content>
#!/usr/bin/env python3

a, b = 0, 1
for _ in range(10):
    print(a)
    a, b = b, a + b
</parameter>
</function>
</tool_call>";

pub(crate) fn finish_call(summary: &str) -> ToolCall {
    ToolCall {
        id: None,
        function: llm::ToolCallFunction {
            name: "finish_task".to_string(),
            arguments: serde_json::json!({"summary": summary}),
        },
    }
}

pub(crate) fn q(n: usize, label: &str, body: &str) -> Quote {
    Quote {
        handle: format!("[[quote:{n}]]"),
        label: label.to_string(),
        body: body.to_string(),
        output: None,
    }
}

/// The guard that keeps a second quote off a path the first one holds.
///
/// Exercise 60 lost its evidence this way on 2026-10-20: 4270 bytes of
/// RFC 1918 at /scratch/rfc.txt, then 164 bytes of the agent's own
/// paraphrase over the top, both receipts reading "The text is also at".
pub(crate) fn output_is_taken(quotes: &[Quote], target: &str) -> bool {
    quotes
        .iter()
        .rev()
        .skip(1)
        .any(|q| q.output.as_deref() == Some(target))
}

pub(crate) fn assistant_from(agent: Option<i64>, mentions: &[i64]) -> store::Message {
    let metadata =
        (!mentions.is_empty()).then(|| serde_json::json!({ "mentions": mentions }).to_string());
    store::Message {
        id: 1,
        conversation_id: 1,
        user: "local".to_string(),
        role: "assistant".to_string(),
        content: "@rustacean can you take this".to_string(),
        metadata,
        agent_id: agent,
        created_at: String::new(),
    }
}

pub(crate) fn argv(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

pub(crate) fn refusal(requested: u32, largest: u32) -> anyhow::Error {
    anyhow::Error::new(llm::pool::ContextTierUnavailable { requested, largest })
}

pub(crate) fn chat_history(turns: usize, size: usize) -> Vec<llm::ChatMessage> {
    let mut messages = vec![
        llm::ChatMessage::new("system", "you answer questions"),
        llm::ChatMessage::new("user", "the question"),
    ];
    for index in 0..turns {
        messages.push(llm::ChatMessage::new("assistant", &"x".repeat(size)));
        messages.push(llm::ChatMessage::new("user", &format!("follow up {index}")));
    }
    messages
}

pub(crate) fn call(name: &str, arguments: serde_json::Value) -> ToolCall {
    ToolCall {
        id: None,
        function: llm::ToolCallFunction {
            name: name.to_string(),
            arguments,
        },
    }
}

/// The container's own ceiling, duplicated here on purpose.
///
/// It lives in `command-agent`, which is a separate crate with its own
/// version because it ships inside the image. A value above it would be
/// silently clamped, so the test states the number and this comment says
/// where the real one is.
pub(crate) const CONTAINER_CEILING_SECS: u64 = 900;

pub(crate) fn write_call(path: &str, content: &str) -> llm::ChatMessage {
    llm::ChatMessage {
        role: "assistant".to_string(),
        content: String::new(),
        tool_calls: Some(vec![llm::ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "write_file".to_string(),
                arguments: serde_json::json!({"path": path, "content": content}),
            },
        }]),
        tool_call_id: None,
    }
}

pub(crate) fn task_step_label_tests(
    title: &str,
    observed: Option<CheckObservation>,
) -> DeclaredTask {
    DeclaredTask {
        title: title.to_string(),
        check: "pytest -q".to_string(),
        expected: None,
        accomplished_on_arrival: false,
        observed,
    }
}

pub(crate) fn conv_task(
    id: i64,
    status: &str,
    assigned: Option<&str>,
    check: &str,
) -> store::ConversationTask {
    store::ConversationTask {
        id,
        conversation_id: 1,
        scope: store::TASK_SCOPE_CONVERSATION.to_string(),
        title: "Port the parser to the new API".to_string(),
        details: None,
        check_command: check.to_string(),
        check_tool: None,
        check_args: None,
        expected_output: None,
        status: status.to_string(),
        created_by: "lawrence".to_string(),
        assigned_to: assigned.map(str::to_string),
        created_at: "2026-10-06 10:00".to_string(),
        proven_at: None,
        kind: store::TASK_KIND_TASK.to_string(),
        answer: None,
    }
}

pub(crate) fn roster(names: &[(&str, bool)]) -> Vec<store::Agent> {
    names
        .iter()
        .enumerate()
        .map(|(i, (name, enabled))| store::Agent {
            id: i as i64 + 1,
            name: (*name).to_string(),
            enabled: *enabled,
            prompt: String::new(),
            model: Vec::new(),
            power_mode: "normal".to_string(),
            summary: String::new(),
            tools: Vec::new(),
            completion_rule: store::CompletionRule::Replied,
            created_at: String::new(),
            image: "command-agent:latest".to_string(),
        })
        .collect()
}

pub(crate) fn tool_named(name: &str) -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: llm::ToolFunction {
            name: name.to_string(),
            description: String::new(),
            parameters: serde_json::json!({}),
        },
    }
}

pub(crate) fn agent_named(name: &str, summary: &str, enabled: bool) -> store::Agent {
    store::Agent {
        id: 1,
        name: name.to_string(),
        enabled,
        prompt: String::new(),
        model: Vec::new(),
        power_mode: "normal".to_string(),
        summary: summary.to_string(),
        tools: Vec::new(),
        completion_rule: store::CompletionRule::Replied,
        created_at: String::new(),
        image: "command-agent:latest".to_string(),
    }
}
