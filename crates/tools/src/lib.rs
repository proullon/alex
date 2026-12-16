//! The tools an agent calls that need nothing from the conversation: they read
//! the web, the vault, the journal, a database, a remote host, the inference
//! pool or the task tracker, and answer.
//!
//! Each one is a [`Tool`]: its schema, how a call is shown, what makes two
//! calls the same, whether its result can prove a task, and how it runs. Those
//! used to be five `match` arms in five places in `alexd`, and missing one had
//! a cost that showed up nowhere near the omission -- a tool with no dedup key
//! signed every call alike, and the loop detector killed the turn on the
//! second, narrower one.
//!
//! The tools that act inside a conversation's container, or on the
//! conversation itself, stay with the agent loop: they share its file cache,
//! its budget and its task list.

pub mod continuity;
pub mod infra;
pub mod logs;
pub mod redirect;
pub mod sql;
pub mod ssh;
pub mod system;
mod text;
pub mod vault;
pub mod web;

use std::future::Future;
use std::pin::Pin;

use llm::ToolCall;
use serde_json::Value;

pub use text::{truncate_for_model, truncate_str};

/// What a tool answers: the text the model reads, and an exit code where 0 is
/// success.
pub type Output = (String, i32);

/// A boxed future, because a trait object cannot have an `async fn`.
pub type Running<'a> = Pin<Box<dyn Future<Output = Output> + Send + 'a>>;

pub trait Tool: Send + Sync {
    /// The name the model calls, and the one `agents.tools` stores.
    fn name(&self) -> &'static str;

    /// The schema handed to the model.
    fn definition(&self) -> llm::Tool;

    /// The call as the step list and the event stream show it.
    fn label(&self, args: &Value) -> String;

    /// The call as the loop detector compares it: two calls with the same
    /// signature are the same call repeated. Required, with no default, so a
    /// new tool cannot reach the loop without one.
    fn signature(&self, args: &Value) -> String;

    /// Whether a result of this tool can prove a task, as a declared check.
    /// Only tools that observe without changing anything qualify.
    fn observes(&self) -> bool {
        false
    }

    fn execute<'a>(&'a self, call: &'a ToolCall) -> Running<'a>;
}

/// Every tool this crate provides.
pub fn all() -> &'static [&'static dyn Tool] {
    &[
        &vault::Search,
        &vault::Read,
        &vault::List,
        &system::ServiceStatus,
        &system::InfraReport,
        &system::GpuStatus,
        &logs::Logs,
        &sql::SqlQuery,
        &ssh::SshExec,
        &web::Search,
        &web::Fetch,
        &continuity::Continuity,
    ]
}

/// The tool called `name`, when this crate provides it.
pub fn find(name: &str) -> Option<&'static dyn Tool> {
    all().iter().copied().find(|tool| tool.name() == name)
}

/// A string argument, `?` when absent: how labels and signatures have always
/// spelt a missing value.
pub fn arg<'a>(args: &'a Value, key: &str) -> &'a str {
    args.get(key).and_then(Value::as_str).unwrap_or("?")
}

/// A numeric argument, 0 when absent.
pub fn num(args: &Value, key: &str) -> u64 {
    args.get(key).and_then(Value::as_u64).unwrap_or(0)
}

/// The label of a call no tool describes better: its `command`, or nothing.
pub fn fallback_label(args: &Value) -> String {
    args.get("command")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

/// The signature of a call no tool distinguishes better.
///
/// `run_command` carries `command`, an argv tool carries `args`, and a tool
/// with neither is still told apart by its name. `cwd` is in because `cd`
/// into two different directories is two different calls — and the second is
/// usually the correction of the first.
pub fn fallback_signature(name: &str, args: &Value) -> String {
    let detail = args
        .get("command")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| args.get("args").map(Value::to_string))
        .unwrap_or_default();
    format!("{name}:{detail}:{}", arg(args, "cwd"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tool_is_found_by_its_own_name() {
        for tool in all() {
            let found = find(tool.name()).expect("registered");
            assert_eq!(found.name(), tool.name());
            assert_eq!(tool.definition().function.name, tool.name());
        }
    }

    #[test]
    fn no_two_tools_share_a_name() {
        let mut names: Vec<_> = all().iter().map(|t| t.name()).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(before, names.len());
    }
}
