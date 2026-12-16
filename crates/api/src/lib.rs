//! The HTTP protocol between `alexd` and its clients.
//!
//! One definition of every body that crosses the wire, so the daemon and the
//! clients cannot disagree about a field without the compiler noticing. Before
//! this crate, the CLI, the TUI and moulinette each declared their own copy,
//! and each copy was a subset that drifted on its own.
//!
//! Requests leave out the optional fields they do not set; responses always
//! write every field, `null` included, because the Android and Neovim clients
//! read them without a schema.
//!
//! Responses are read leniently: every field defaults. A client struct that
//! drops a whole roster over one field is worse than one that drops the field
//! -- the TUI once rendered every author as `agent<id>` because `model` had
//! become a list and the whole `GET /agents` body failed to parse.

mod agent;
mod chat;
mod config;
mod conversation;
mod event;
mod list;

pub use agent::*;
pub use chat::*;
pub use config::*;
pub use conversation::*;
pub use event::*;
pub use list::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_event_from_a_newer_daemon_is_unknown_rather_than_an_error() {
        let event: ChatStreamEvent =
            serde_json::from_str(r#"{"type":"something_new","field":1}"#).expect("parses");
        assert!(matches!(event, ChatStreamEvent::Unknown));
    }

    #[test]
    fn a_classification_from_an_older_daemon_ran() {
        let event: ChatStreamEvent =
            serde_json::from_str(r#"{"type":"classification","delegate":true,"elapsed_ms":1.0}"#)
                .expect("parses");
        assert!(matches!(
            event,
            ChatStreamEvent::Classification { ran: true, .. }
        ));
    }

    #[test]
    fn a_request_leaves_out_what_it_does_not_set() {
        let body = serde_json::to_value(ChatRequest {
            content: "hi".into(),
            conversation_id: Some(3),
            timeout_secs: None,
            cancel_on_disconnect: false,
        })
        .expect("serialises");
        assert_eq!(
            body,
            serde_json::json!({"content": "hi", "conversation_id": 3})
        );
    }

    #[test]
    fn a_shell_answer_is_told_apart_from_a_reply() {
        let shell: ChatAnswer = serde_json::from_str(
            r#"{"conversation_id":1,"transcript":"$ ls\n","exit_code":2,"elapsed_ms":5}"#,
        )
        .expect("parses");
        assert!(matches!(
            shell,
            ChatAnswer::Shell(ShellResponse { exit_code: 2, .. })
        ));
        let reply: ChatAnswer =
            serde_json::from_str(r#"{"reply":"hi","conversation_id":1,"elapsed_ms":5}"#)
                .expect("parses");
        assert!(
            matches!(reply, ChatAnswer::Reply(ChatResponse { ref reply, .. }) if reply == "hi")
        );
    }

    #[test]
    fn an_agent_missing_a_field_still_parses() {
        let agent: Agent = serde_json::from_str(r#"{"id":3,"name":"coder"}"#).expect("parses");
        assert_eq!((agent.id, agent.name.as_str()), (3, "coder"));
    }

    #[test]
    fn a_response_writes_every_field() {
        let body = serde_json::to_value(ExecResult {
            stdout: String::new(),
            stderr: String::new(),
            exit_code: 0,
            timed_out: false,
        })
        .expect("serialises");
        assert_eq!(body.as_object().map(|o| o.len()), Some(4));
    }
}
