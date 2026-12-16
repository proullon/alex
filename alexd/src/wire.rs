//! From the store's rows to the protocol's bodies.
//!
//! The handlers used to serialise store rows directly, which made the
//! database schema the wire format by accident. The conversions are spelled
//! out field by field so a column added to a row does not reach clients unless
//! someone decides it should; the tests check that today's JSON is unchanged.

use serde::Serialize;

/// How an enum value is written on the wire: whatever serde makes of it.
///
/// Read off serde rather than off `as_str`, because the two disagree for at
/// least one tool (`python` against `python3`) and the wire has always carried
/// the serde spelling.
fn wire_name<T: Serialize>(value: &T) -> String {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(s)) => s,
        Ok(other) => other.to_string(),
        Err(_) => String::new(),
    }
}

pub fn conversation(c: store::Conversation) -> api::Conversation {
    api::Conversation {
        id: c.id,
        title: c.title,
        path: c.path,
        backend: c.backend,
        model: c.model,
        system_prompt: c.system_prompt,
        image: c.image,
        working_dir: c.working_dir,
        max_planner_depth: c.max_planner_depth,
        created_at: c.created_at,
        updated_at: c.updated_at,
    }
}

pub fn message(m: store::Message) -> api::Message {
    api::Message {
        id: m.id,
        conversation_id: m.conversation_id,
        user: m.user,
        role: m.role,
        content: m.content,
        metadata: m.metadata,
        agent_id: m.agent_id,
        created_at: m.created_at,
    }
}

pub fn task(t: store::ConversationTask) -> api::ConversationTask {
    api::ConversationTask {
        id: t.id,
        conversation_id: t.conversation_id,
        scope: t.scope,
        title: t.title,
        details: t.details,
        check_command: t.check_command,
        check_tool: t.check_tool,
        check_args: t.check_args,
        expected_output: t.expected_output,
        status: t.status,
        created_by: t.created_by,
        assigned_to: t.assigned_to,
        created_at: t.created_at,
        proven_at: t.proven_at,
        kind: t.kind,
        answer: t.answer,
    }
}

pub fn agent(a: store::Agent) -> api::Agent {
    api::Agent {
        id: a.id,
        name: a.name,
        enabled: a.enabled,
        prompt: a.prompt,
        model: a.model,
        power_mode: a.power_mode,
        summary: a.summary,
        tools: a.tools.iter().map(wire_name).collect(),
        completion_rule: wire_name(&a.completion_rule),
        created_at: a.created_at,
    }
}

/// Functions rather than `From` impls: the rows belong to `store` and the
/// bodies to `api`, so the orphan rule refuses an impl here, and putting one in
/// either crate would make it know about the other.
pub fn exec_result(r: container::api::ExecResult) -> api::ExecResult {
    api::ExecResult {
        stdout: r.stdout,
        stderr: r.stderr,
        exit_code: r.exit_code,
        timed_out: r.timed_out,
    }
}

/// Convert every row of a list.
pub fn all<S, T>(rows: Vec<S>, convert: fn(S) -> T) -> Vec<T> {
    rows.into_iter().map(convert).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The row and its wire body must serialise to the same JSON: that is the
    /// whole promise of this module to clients that predate it.
    fn same_json<S: Serialize, T: Serialize>(row: S, convert: fn(S) -> T) {
        let before = serde_json::to_value(&row).expect("row serialises");
        let after = serde_json::to_value(convert(row)).expect("body serialises");
        assert_eq!(before, after);
    }

    #[tokio::test]
    async fn every_agent_of_a_fresh_database_keeps_its_json() {
        let db = store::Database::init(":memory:")
            .await
            .expect("in-memory database");
        let agents = db.list_agents().await.expect("agents");
        assert!(!agents.is_empty());
        for agent in agents {
            same_json(agent, super::agent);
        }
    }

    #[tokio::test]
    async fn conversations_messages_and_tasks_keep_their_json() {
        let db = store::Database::init(":memory:")
            .await
            .expect("in-memory database");
        let conversation = db
            .create_conversation(
                "t",
                "ollama",
                "qwen3.5:9b",
                Some("prompt"),
                Some(2),
                Some("/work/t"),
                None,
            )
            .await
            .expect("conversation");
        let id = conversation.id;
        same_json(conversation, super::conversation);

        db.insert_message_full(id, "human", "assistant", "hello", Some("{}"), Some(1))
            .await
            .expect("message");
        for message in db.load_history(id, 10).await.expect("history") {
            same_json(message, super::message);
        }

        db.add_conversation_task(store::NewConversationTask {
            conversation_id: id,
            scope: store::TASK_SCOPE_CONVERSATION,
            title: "a task",
            details: Some("details"),
            check_command: "true",
            check_tool: None,
            check_args: None,
            expected_output: None,
            created_by: "alex",
            assigned_to: Some("coder"),
            kind: store::TASK_KIND_TASK,
        })
        .await
        .expect("task");
        for task in db.list_conversation_tasks(id).await.expect("tasks") {
            same_json(task, super::task);
        }
    }

    #[test]
    fn an_exec_result_keeps_its_json() {
        let row = container::api::ExecResult {
            stdout: "out".into(),
            stderr: "err".into(),
            exit_code: 3,
            timed_out: true,
        };
        let before = serde_json::to_value(&row).expect("row serialises");
        let after = serde_json::to_value(exec_result(row)).expect("body serialises");
        assert_eq!(before, after);
    }
}
