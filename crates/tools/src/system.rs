//! What the machine is doing: systemd units, the declared infrastructure and
//! the inference pool. All three run in the daemon: the agent containers sit
//! on a bridge network and cannot reach Ollama or the host's systemd.

use llm::{Tool, ToolCall, ToolFunction};

use crate::truncate_for_model;

/// Read-only systemd state, for an agent that watches the machine.
///
/// **Read-only by construction, not by instruction.** There are no free-form
/// arguments: `action` picks one of three fixed queries and `unit` is
/// validated against a character set that cannot express a flag. An agent
/// cannot reach `systemctl stop alexd` by wording a request differently,
/// which is the only guarantee worth having when the caller is a model.
///
/// No journal. `alexd` runs as `User=alex`, which is in the `alex` and
/// `docker` groups and not in `systemd-journal`, so unit logs are unreadable
/// here. Saying so in the description costs one line and saves the agent from
/// asking for something it will never get. Reading them would mean putting the
/// daemon's credentials within reach of every system log, and that trade has
/// not been made.
fn service_status_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "service_status".to_string(),
            description: "Read systemd state on the host. `failed` lists every unit in a failed state — that is the one that answers \"is anything broken\". `unit` reports one unit's active state, last result and last start time; it needs `name`. `timers` lists timers with their last and next run, which is how a nightly job that stopped running shows itself.\n\nRead-only: this tool cannot start, stop or restart anything. It does not read logs either: that is the `logs` tool, and an agent that has both should check the state here and then read the journal there.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["failed", "unit", "timers"],
                        "description": "Which query to run"
                    },
                    "name": {
                        "type": "string",
                        "description": "Unit name, required for action=unit (e.g. alex-backup.service)"
                    }
                },
                "required": ["action"]
            }),
        },
    }
}

/// A unit name, or nothing.
///
/// The whole point of the tool's safety is here: `systemctl show -- <name>`
/// with an unvalidated name is an argument injection waiting to happen, and a
/// model that has been asked to "check the unit --version" would supply one.
/// Only the characters systemd itself allows in a unit name pass.
fn valid_unit_name(name: &str) -> bool {
    // A leading dash is the hole this closes. `-` is legitimate *inside* a unit
    // name (`alex-backup.service`), so a plain character-set check accepts
    // `--version` and `-H` — and `systemctl show --version` would have run.
    // Caught by the test, not by reading the code.
    !name.is_empty()
        && !name.starts_with('-')
        && name.len() <= 128
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '@' | '\\'))
}

async fn execute_service_status(tc: &ToolCall) -> (String, i32) {
    let arg = |k: &str| {
        tc.function
            .arguments
            .get(k)
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string()
    };
    let action = arg("action");
    let name = arg("name");

    let args: Vec<String> = match action.as_str() {
        "failed" => vec![
            "--failed".into(),
            "--no-legend".into(),
            "--plain".into(),
            "--no-pager".into(),
        ],
        "timers" => vec![
            "list-timers".into(),
            "--all".into(),
            "--no-legend".into(),
            "--no-pager".into(),
        ],
        "unit" => {
            if !valid_unit_name(&name) {
                return (
                    format!(
                        "Error: {name:?} is not a unit name. Pass one like alex-backup.service."
                    ),
                    -1,
                );
            }
            vec![
                "show".into(),
                name.clone(),
                "-p".into(),
                "ActiveState,SubState,Result,ExecMainStatus,ActiveEnterTimestamp,Description"
                    .into(),
                "--no-pager".into(),
            ]
        }
        other => {
            return (
                format!("Error: unknown action {other:?}. Use failed, unit or timers."),
                -1,
            );
        }
    };

    match tokio::process::Command::new("systemctl")
        .args(&args)
        .output()
        .await
    {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            if stdout.is_empty() && action == "failed" {
                // An empty list is an answer, and a blank one reads as a broken
                // tool.
                return ("No failed units.".to_string(), 0);
            }
            if stdout.is_empty() && !stderr.is_empty() {
                return (format!("systemctl: {stderr}"), -1);
            }
            (truncate_for_model(&stdout, 8000), 0)
        }
        Err(e) => (format!("Error: cannot run systemctl: {e}"), -1),
    }
}

/// The infrastructure snapshot, read on demand rather than injected.
///
/// The poller has always kept this; what changed is who asks for it. It used
/// to be pasted into every system prompt, in every conversation, whether
/// anyone wanted it or not. An agent that wants it calls for it.
fn infra_report_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "infra_report".to_string(),
            description: "The current state of every monitored host and service: up or down, and how the last probe went. This is a snapshot taken by the daemon's poller, with its age — it is not a live probe, and it covers only what the inventory lists. It says nothing about systemd units, timers or backups; use service_status for those.".to_string(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
        },
    }
}

fn execute_infra_report() -> (String, i32) {
    match crate::infra::current().and_then(|s| s.render_summary()) {
        Some(text) => (text, 0),
        // Not an error: a daemon with no inventory is a configuration, and
        // reporting it as a failure would send the agent looking for a fault.
        None => (
            "No infrastructure inventory on this daemon (/var/lib/alex/infra.toml absent or empty)."
                .to_string(),
            0,
        ),
    }
}

/// What each inference worker is doing right now.
///
/// The gap it fills is measured: a moulinette run on 2026-09-20 took 153
/// seconds to produce 491 tokens — 3.2 tok/s against the ~35 the card does
/// when it is not shared — because it ran alongside live conversations.
/// Nothing could see that, so nothing could say "wait".
///
/// Read-only, and daemon-side because the agent containers are on a bridge
/// network and cannot reach Ollama at all.
fn gpu_status_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "gpu_status".to_string(),
            description: "The inference workers: which model each one holds, how much VRAM is free, whether it is busy right now, and the largest model it accepts. Use it to answer whether heavy work should start now or wait — a worker that is already running an inference will share the card, and sharing is what turns 35 tokens a second into 3.".to_string(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
        },
    }
}

async fn execute_gpu_status() -> (String, i32) {
    let Some(manager) = llm::current() else {
        return ("No inference pool on this daemon.".to_string(), 0);
    };
    let statuses = manager.endpoint_statuses().await;
    if statuses.is_empty() {
        return ("No Ollama endpoint is configured.".to_string(), 0);
    }
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let mut out = String::new();
    for s in &statuses {
        let free = s
            .free_gpu_bytes
            .map(|b| format!("{:.1} GiB free", b as f64 / GIB))
            .unwrap_or_else(|| "free VRAM unknown".to_string());
        let ceiling = s
            .model_ceiling_bytes
            .map(|b| format!("accepts up to {:.1} GiB", b as f64 / GIB))
            .unwrap_or_else(|| "no declared ceiling".to_string());
        let busy = if s.inference_running {
            "BUSY — an inference is running"
        } else {
            "idle"
        };
        let loaded = s.loaded_model.as_deref().unwrap_or("nothing loaded");
        out.push_str(&format!(
            "- {}: {busy}, holds {loaded}, {free}, {ceiling}\n",
            s.name
        ));
        if let Some(err) = &s.last_error {
            out.push_str(&format!("  last error: {err}\n"));
        }
    }
    (out, 0)
}

pub struct ServiceStatus;

impl crate::Tool for ServiceStatus {
    fn name(&self) -> &'static str {
        "service_status"
    }
    fn definition(&self) -> Tool {
        service_status_tool()
    }
    fn label(&self, args: &serde_json::Value) -> String {
        crate::fallback_label(args)
    }
    fn signature(&self, args: &serde_json::Value) -> String {
        crate::fallback_signature(self.name(), args)
    }
    fn execute<'a>(&'a self, call: &'a ToolCall) -> crate::Running<'a> {
        Box::pin(execute_service_status(call))
    }
}

pub struct InfraReport;

impl crate::Tool for InfraReport {
    fn name(&self) -> &'static str {
        "infra_report"
    }
    fn definition(&self) -> Tool {
        infra_report_tool()
    }
    fn label(&self, args: &serde_json::Value) -> String {
        crate::fallback_label(args)
    }
    fn signature(&self, args: &serde_json::Value) -> String {
        crate::fallback_signature(self.name(), args)
    }
    fn execute<'a>(&'a self, _call: &'a ToolCall) -> crate::Running<'a> {
        Box::pin(async { execute_infra_report() })
    }
}

pub struct GpuStatus;

impl crate::Tool for GpuStatus {
    fn name(&self) -> &'static str {
        "gpu_status"
    }
    fn definition(&self) -> Tool {
        gpu_status_tool()
    }
    fn label(&self, args: &serde_json::Value) -> String {
        crate::fallback_label(args)
    }
    fn signature(&self, args: &serde_json::Value) -> String {
        crate::fallback_signature(self.name(), args)
    }
    fn execute<'a>(&'a self, _call: &'a ToolCall) -> crate::Running<'a> {
        Box::pin(execute_gpu_status())
    }
}

#[cfg(test)]
mod service_status_tests {
    use super::*;

    /// The guard that makes the tool safe. `systemctl show <name>` with an
    /// unvalidated name is argument injection, and a model asked to "check the
    /// unit --version" would happily supply one.
    #[test]
    fn a_unit_name_cannot_express_a_flag() {
        for bad in [
            "",
            "--version",
            "-H",
            "alex.service --now",
            "alex.service;reboot",
            "alex.service\nstop",
            "a b",
            "$(id)",
            "../../etc/passwd",
        ] {
            assert!(!valid_unit_name(bad), "{bad:?} must be refused");
        }
    }

    #[test]
    fn real_unit_names_pass() {
        for ok in [
            "alexd.service",
            "alex-backup.service",
            "alex-backup.timer",
            "user@1000.service",
            "syncthing.service",
        ] {
            assert!(valid_unit_name(ok), "{ok:?} must be accepted");
        }
    }

    #[test]
    fn a_name_longer_than_a_unit_name_is_refused() {
        assert!(!valid_unit_name(&"a".repeat(129)));
        assert!(valid_unit_name(&"a".repeat(128)));
    }

    #[tokio::test]
    async fn an_unknown_action_names_the_ones_that_exist() {
        let tc = ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "service_status".to_string(),
                arguments: serde_json::json!({"action": "restart"}),
            },
        };
        let (out, code) = execute_service_status(&tc).await;
        assert_eq!(code, -1);
        assert!(out.contains("failed"), "{out}");
        assert!(out.contains("timers"), "{out}");
    }

    /// `unit` without a name must not fall through to a systemctl call.
    #[tokio::test]
    async fn action_unit_without_a_name_is_refused() {
        let tc = ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "service_status".to_string(),
                arguments: serde_json::json!({"action": "unit"}),
            },
        };
        let (out, code) = execute_service_status(&tc).await;
        assert_eq!(code, -1);
        assert!(out.contains("not a unit name"), "{out}");
    }
}
