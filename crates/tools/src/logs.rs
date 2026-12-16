//! Logs and metrics, read-only, from the daemon.
//!
//! One tool, two sources, because the question is the same one: *what did
//! this service do*. `journal` reads systemd's journal through `journalctl`;
//! `metric` asks Prometheus an instant query. An agent debugging a unit wants
//! both -- the counter that moved and the line that explains it -- and making
//! them two tools would cost a second slot in a tool set that small models
//! already struggle to format past roughly five.
//!
//! Measured need: across 146 Claude Code transcripts (2026-08-22 to
//! 2026-10-10) there are 1866 `journalctl` invocations -- billing 860, alexd
//! 559, continuity 96, gitea-runner 44, rhizomed 33, caddy 15. Reading a
//! journal is the primitive of debugging, and no agent had it. Worse, the
//! `service_status` description told them to stop asking.
//!
//! The shape follows `web.rs` and the vault:
//!
//! - **Daemon-side, no container.** `journalctl` runs on the host as the
//!   daemon's own user; the agent never gets a shell to run it in.
//! - **Read-only by construction.** There is no write path, and `journalctl`
//!   is invoked with an argv the model does not control the program part of.
//! - **Whitelisted.** The config lists the units that may be read. A unit not
//!   in it is refused by name, so adding a service is an edit to one file and
//!   not a code change -- the same contract `ssh.toml` and `sql.toml` use.
//! - **Bounded.** A journal is unbounded by nature and a turn is not, so
//!   every read is capped in lines and in characters, and `grep` exists so an
//!   agent can ask for the ten lines it needs instead of the last thousand.
//!
//! **The journal needs a group.** `User=alex` in `alexd.service` is not in
//! `systemd-journal`, and without it `journalctl -u billing` returns the
//! daemon's own messages and nothing else -- silently, with a hint on stderr
//! rather than an error. `make install-journal-access` grants it. The hint is
//! detected below and turned into that sentence, because a tool that answers
//! "no entries" when it means "not allowed to look" is worse than one that
//! does not exist.

use llm::{Tool, ToolCall, ToolFunction};
use serde::Deserialize;
use std::time::Duration;
use tracing::warn;

/// Where the config lives. Absent means the tool refuses every call and says
/// so, the same way a missing `web.toml` disables `web_search` rather than
/// stopping the daemon.
const LOGS_CONFIG_PATH: &str = "/var/lib/alex/logs.toml";

/// Lines returned when the model does not ask for a number.
///
/// Fifty: enough to carry a panic and the lines that led to it, and at ~120
/// bytes a line it stays under 6 KB against a 16k-token window.
pub const DEFAULT_LINES: usize = 50;

/// Ceiling on lines. A model asked to "check the logs" will type 10000; a
/// thousand journal lines is 120 KB and would evict the conversation that
/// asked for them.
pub const MAX_LINES: usize = 300;

/// Characters kept of a rendered result, after the line cap.
///
/// A single journal line can be a whole JSON payload or a Rust backtrace, so
/// the line cap alone does not bound the output.
pub const MAX_OUTPUT_CHARS: usize = 8000;

/// What journalctl prints, on stdout, when nothing matched.
const NO_ENTRIES_MARKER: &str = "-- No entries --";

/// Longest `since` and `grep` accepted. Both are passed to `journalctl` as
/// argv, never through a shell, so this is about a model pasting a paragraph
/// rather than about injection.
const MAX_ARG_CHARS: usize = 120;

#[derive(Debug, Clone, Deserialize)]
pub struct LogsConfig {
    /// Units the tool may read, without the `.service` suffix or with it --
    /// both forms are accepted when matching, since that is how they are
    /// typed in practice.
    ///
    /// A whitelist and not a blacklist: the journal holds `sudo`, `sshd` and
    /// every user session on this box, and an agent that can grep all of it
    /// can read secrets that were only ever meant to pass through a terminal.
    #[serde(default)]
    pub units: Vec<String>,
    /// Base URL of the Prometheus instance, e.g. `http://server.lan:9090`.
    /// Absent means `metric` is unavailable and says so.
    #[serde(default)]
    pub prometheus_url: Option<String>,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
}

fn default_timeout_secs() -> u64 {
    15
}

impl LogsConfig {
    /// Read per call, like the vault and web configs: adding a unit takes
    /// effect on the next tool call with no restart. It is a handful of bytes.
    pub fn load() -> Option<Self> {
        let path =
            std::env::var("ALEXD_LOGS_CONFIG").unwrap_or_else(|_| LOGS_CONFIG_PATH.to_string());
        Self::from_path(&path)
    }

    fn from_path(path: &str) -> Option<Self> {
        let raw = std::fs::read_to_string(path).ok()?;
        match toml::from_str::<LogsConfig>(&raw) {
            Ok(mut cfg) => {
                if let Some(url) = &mut cfg.prometheus_url {
                    while url.ends_with('/') {
                        url.pop();
                    }
                }
                Some(cfg)
            }
            Err(e) => {
                warn!(error = %e, path, "logs.toml is malformed, the logs tool is disabled");
                None
            }
        }
    }

    /// Resolve a requested unit against the whitelist.
    ///
    /// `billing` and `billing.service` are the same unit and both get typed,
    /// so the comparison ignores the suffix on either side rather than making
    /// the agent guess which spelling the config used.
    fn allows(&self, unit: &str) -> bool {
        let bare = |u: &str| u.trim_end_matches(".service").to_ascii_lowercase();
        let wanted = bare(unit);
        self.units.iter().any(|u| bare(u) == wanted)
    }
}

pub fn logs_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "logs".to_string(),
            description: "Read what a service actually did. `journal` returns the most recent journal lines for one `unit`, newest last, and is the tool that answers \"why did it fail\" -- pass `grep` to keep only the lines containing a word, which is how you find a panic in a log you cannot afford to read whole. `metric` runs one Prometheus instant query, for the counters and gauges a log line does not carry. `units` lists what may be read and whether Prometheus is configured; call it first if a unit name is refused.\n\nRead-only, and limited to the units declared on this host: there is no way from here to start, stop or restart anything, and a unit that is not listed cannot be read at all. Start narrow -- one unit, a short `since`, a `grep` -- and widen only if it comes back empty.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["journal", "metric", "units"],
                        "description": "Which source to read. journal needs unit; metric needs query; units needs nothing."
                    },
                    "unit": {
                        "type": "string",
                        "description": "Unit to read, for action=journal. e.g. alexd, billing, caddy. The .service suffix is optional."
                    },
                    "since": {
                        "type": "string",
                        "description": "How far back, for action=journal. journalctl syntax: '2 hours ago', 'today', '2026-10-10 08:00'. Default: the last hour."
                    },
                    "lines": {
                        "type": "integer",
                        "description": "How many lines at most, 1 to 300 (default 50)."
                    },
                    "grep": {
                        "type": "string",
                        "description": "Keep only lines matching this, for action=journal. A plain word works and is what you want; it is a regex, not a shell pattern."
                    },
                    "query": {
                        "type": "string",
                        "description": "PromQL instant query, for action=metric. e.g. up, or rate(http_requests_total[5m])."
                    }
                },
                "required": ["action"]
            }),
        },
    }
}

fn client(timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(timeout)
        .build()
        .unwrap_or_default()
}

/// Reject an argument that cannot be what it claims to be.
///
/// `journalctl` takes these as argv and never through a shell, so a quote or a
/// semicolon is harmless. What is not harmless is a leading dash: `--since`
/// and `-u` are flags, and `since="--output=json"` would reach journalctl as
/// one. Same hole `valid_unit_name` closes for `systemctl`.
fn plain_argument(value: &str) -> bool {
    !value.is_empty() && !value.starts_with('-') && value.len() <= MAX_ARG_CHARS
}

/// Whether journalctl told us it is only showing our own messages.
///
/// Without the `systemd-journal` group, `journalctl -u billing` exits 0 with
/// no entries and this sentence on stderr. Returning "no entries" there would
/// be a tool reporting silence when it means it was not allowed to listen.
fn lacks_journal_access(stderr: &str) -> bool {
    stderr.contains("not seeing messages from other users")
}

pub async fn execute_logs(tc: &ToolCall) -> (String, i32) {
    let arg = |key: &str| {
        tc.function
            .arguments
            .get(key)
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim()
            .to_string()
    };
    let Some(config) = LogsConfig::load() else {
        return (
            "Error: logs are not configured on this host (/var/lib/alex/logs.toml is missing \
             or malformed), so there is nothing this tool can read. Report that rather than \
             trying another way."
                .to_string(),
            -1,
        );
    };

    match arg("action").as_str() {
        "units" => {
            let mut out = if config.units.is_empty() {
                "No units are declared, so action=journal cannot read anything.".to_string()
            } else {
                format!("Readable units: {}", config.units.join(", "))
            };
            out.push_str(&match &config.prometheus_url {
                Some(url) => format!("\nPrometheus: {url} (action=metric is available)"),
                None => "\nPrometheus: not configured, so action=metric is unavailable".to_string(),
            });
            (out, 0)
        }
        "journal" => {
            journal(
                &config,
                &arg("unit"),
                &arg("since"),
                &arg("grep"),
                lines(tc),
            )
            .await
        }
        "metric" => metric(&config, &arg("query")).await,
        other => (
            format!("Error: unknown action {other:?}. Use journal, metric or units."),
            -1,
        ),
    }
}

/// The requested line count, clamped.
///
/// Clamped rather than refused: a model that asks for 10000 lines wants the
/// log, not an error, and 300 of them is an answer. Out-of-range is the
/// expected case, so it is not worth a failed call.
fn lines(tc: &ToolCall) -> usize {
    tc.function
        .arguments
        .get("lines")
        .and_then(|v| v.as_u64())
        .map(|n| (n as usize).clamp(1, MAX_LINES))
        .unwrap_or(DEFAULT_LINES)
}

async fn journal(
    config: &LogsConfig,
    unit: &str,
    since: &str,
    grep: &str,
    lines: usize,
) -> (String, i32) {
    if unit.is_empty() {
        return (
            "Error: 'unit' is required for action=journal. Call action=units to see which \
             ones can be read."
                .to_string(),
            -1,
        );
    }
    if !plain_argument(unit) {
        return (format!("Error: {unit:?} is not a unit name."), -1);
    }
    if !config.allows(unit) {
        // Naming the allowed set, rather than only refusing: the agent's next
        // call is then a correct one instead of a second guess.
        return (
            format!(
                "Error: {unit:?} is not a unit this host exposes. Readable units: {}. \
                 This is a whitelist -- there is no other way in, so do not try a variant \
                 of the name.",
                if config.units.is_empty() {
                    "none".to_string()
                } else {
                    config.units.join(", ")
                }
            ),
            -1,
        );
    }

    let since = if since.is_empty() {
        "1 hour ago"
    } else {
        since
    };
    if !plain_argument(since) {
        return (
            format!("Error: {since:?} is not a time journalctl will take. Try '2 hours ago'."),
            -1,
        );
    }

    let mut args: Vec<String> = vec![
        "-u".into(),
        unit.to_string(),
        "--since".into(),
        since.to_string(),
        "-n".into(),
        lines.to_string(),
        "--no-pager".into(),
        "--output".into(),
        "short-iso".into(),
    ];
    if !grep.is_empty() {
        if !plain_argument(grep) {
            return (format!("Error: {grep:?} cannot be used as a pattern."), -1);
        }
        args.push("--grep".into());
        args.push(grep.to_string());
    }

    let output = match tokio::process::Command::new("journalctl")
        .args(&args)
        .output()
        .await
    {
        Ok(output) => output,
        Err(e) => return (format!("Error: cannot run journalctl: {e}"), -1),
    };
    let mut stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    // journalctl prints its own empty marker on STDOUT and exits 1 -- measured
    // 2026-10-10, `--grep` on a pattern that matches nothing. Treating that as
    // content would hand the agent "-- No entries --" as the log, and a
    // non-zero exit would read as a broken tool; both are wrong, so the marker
    // is normalised to the empty case below.
    if stdout == NO_ENTRIES_MARKER {
        stdout.clear();
    }

    if lacks_journal_access(&stderr) {
        return (
            "Error: the daemon is not allowed to read other units' journals -- it is not in \
             the systemd-journal group, so this answer would be empty whatever the unit. \
             This is a host configuration problem, not a wrong unit name: report it and say \
             `make install-journal-access` fixes it."
                .to_string(),
            -1,
        );
    }
    if stdout.is_empty() {
        if !stderr.is_empty() {
            return (format!("journalctl: {stderr}"), -1);
        }
        // Not an error: a quiet service is an answer, and exit code 0 is what
        // says so. Phrased so it cannot be read as a failure to look.
        return (
            format!(
                "No lines for {unit} since {since}{}. The unit was readable and the journal \
                 held nothing matching -- that is an answer, not a failed lookup.",
                if grep.is_empty() {
                    String::new()
                } else {
                    format!(" matching {grep:?}")
                }
            ),
            0,
        );
    }

    let header = format!("{unit}, since {since}, newest last:\n");
    (
        header + &crate::truncate_for_model(&stdout, MAX_OUTPUT_CHARS),
        0,
    )
}

/// One Prometheus instant query.
#[derive(Debug, Deserialize)]
struct PromResponse {
    status: String,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    data: Option<PromData>,
}

#[derive(Debug, Deserialize)]
struct PromData {
    #[serde(default)]
    result: Vec<PromResult>,
}

#[derive(Debug, Deserialize)]
struct PromResult {
    #[serde(default)]
    metric: std::collections::BTreeMap<String, String>,
    /// `[timestamp, "value"]` -- the value is a string in Prometheus's JSON.
    #[serde(default)]
    value: Vec<serde_json::Value>,
}

async fn metric(config: &LogsConfig, query: &str) -> (String, i32) {
    let Some(base) = &config.prometheus_url else {
        return (
            "Error: Prometheus is not configured on this host, so action=metric cannot work. \
             Use action=journal, or report that the metric is not available from here."
                .to_string(),
            -1,
        );
    };
    if query.is_empty() {
        return (
            "Error: 'query' is required for action=metric.".to_string(),
            -1,
        );
    }

    let url = format!("{base}/api/v1/query");
    let response = client(Duration::from_secs(config.timeout_secs))
        .get(&url)
        .query(&[("query", query)])
        .send()
        .await;
    let body = match response {
        Ok(r) => match r.json::<PromResponse>().await {
            Ok(body) => body,
            Err(e) => {
                return (
                    format!("Error: Prometheus returned unreadable JSON: {e}"),
                    -1,
                );
            }
        },
        Err(e) => return (format!("Error contacting Prometheus at {base}: {e}"), -1),
    };

    if body.status != "success" {
        return (
            format!(
                "Prometheus refused the query: {}",
                body.error.unwrap_or_else(|| body.status.clone())
            ),
            -1,
        );
    }
    let results = body.data.map(|d| d.result).unwrap_or_default();
    if results.is_empty() {
        // Same reasoning as an empty journal: no series is an answer, and a
        // model told "error" here goes looking for a different query.
        return (
            format!("{query} matched no series. That is an answer: nothing is reporting it."),
            0,
        );
    }

    let mut out = format!("{query}:\n");
    for result in results.iter().take(MAX_LINES) {
        let value = result.value.get(1).and_then(|v| v.as_str()).unwrap_or("?");
        let labels = result
            .metric
            .iter()
            .filter(|(k, _)| k.as_str() != "__name__")
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" ");
        if labels.is_empty() {
            out.push_str(&format!("  {value}\n"));
        } else {
            out.push_str(&format!("  {labels}  {value}\n"));
        }
    }
    if results.len() > MAX_LINES {
        out.push_str(&format!(
            "  ... {} more series, not shown. Narrow the query with a label selector.\n",
            results.len() - MAX_LINES
        ));
    }
    (crate::truncate_for_model(&out, MAX_OUTPUT_CHARS), 0)
}

pub struct Logs;

impl crate::Tool for Logs {
    fn name(&self) -> &'static str {
        "logs"
    }
    fn definition(&self) -> Tool {
        logs_tool()
    }
    fn label(&self, args: &serde_json::Value) -> String {
        let at = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or_default();
        match at("action") {
            "metric" => format!("logs metric {}", at("query")),
            "units" => "logs units".to_string(),
            _ => {
                let grep = at("grep");
                let suffix = if grep.is_empty() {
                    String::new()
                } else {
                    format!(" grep='{grep}'")
                };
                format!("logs {}{suffix}", at("unit"))
            }
        }
    }
    fn signature(&self, args: &serde_json::Value) -> String {
        format!(
            "logs:{}:{}:{}:{}:{}",
            crate::arg(args, "action"),
            crate::arg(args, "unit"),
            crate::arg(args, "since"),
            crate::arg(args, "grep"),
            crate::arg(args, "query")
        )
    }
    /// A journal line is real evidence: "the unit logged the restart" is
    /// checkable in a way a model's report is not.
    fn observes(&self) -> bool {
        true
    }
    fn execute<'a>(&'a self, call: &'a ToolCall) -> crate::Running<'a> {
        Box::pin(execute_logs(call))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn config(toml: &str) -> LogsConfig {
        let dir = std::env::temp_dir().join(format!("alexd-logs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        // One file per fixture, so two tests running in parallel in the same
        // process do not overwrite each other's config.
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(toml, &mut hasher);
        let path = dir.join(format!(
            "logs-{:x}.toml",
            std::hash::Hasher::finish(&hasher)
        ));
        std::fs::write(&path, toml).expect("write config");
        LogsConfig::from_path(path.to_str().unwrap()).expect("config parses")
    }

    fn call(arguments: serde_json::Value) -> ToolCall {
        ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "logs".to_string(),
                arguments,
            },
        }
    }

    /// `billing` and `billing.service` name the same unit and both get typed
    /// by hand, so neither spelling may depend on how the config wrote it.
    #[test]
    fn a_unit_matches_with_or_without_the_service_suffix() {
        let cfg = config("units = [\"billing\", \"caddy.service\"]");
        for name in ["billing", "billing.service", "caddy", "caddy.service"] {
            assert!(cfg.allows(name), "{name} should be allowed");
        }
        assert!(!cfg.allows("sshd"), "sshd is not in the list");
        assert!(!cfg.allows("billing-worker"), "a prefix is not a match");
    }

    /// The hole a plain character-set check leaves open: `journalctl` takes
    /// these as argv, so a value beginning with a dash arrives as a flag.
    /// `since="--output=json"` would have changed the output format, and
    /// `unit="--user"` would have read a different journal entirely.
    #[test]
    fn an_argument_that_starts_like_a_flag_is_refused() {
        assert!(plain_argument("billing"));
        assert!(plain_argument("2 hours ago"));
        assert!(!plain_argument("--output=json"));
        assert!(!plain_argument("-u"));
        assert!(!plain_argument(""));
        assert!(!plain_argument(&"x".repeat(MAX_ARG_CHARS + 1)));
    }

    /// Without the `systemd-journal` group journalctl exits 0 with no entries
    /// and only a hint on stderr. A tool that reported "no lines" there would
    /// be claiming a service was quiet when it was never allowed to listen.
    #[test]
    fn the_missing_journal_group_is_recognised_rather_than_read_as_silence() {
        let hint = "Hint: You are currently not seeing messages from other users and the system.\n\
                          Users in groups 'adm', 'systemd-journal' can see all messages.";
        assert!(lacks_journal_access(hint));
        assert!(!lacks_journal_access(
            "Failed to add match: Invalid argument"
        ));
    }

    /// A refusal that only says no costs a second call. Naming the set means
    /// the agent's next call is a correct one.
    #[tokio::test]
    async fn a_unit_outside_the_whitelist_is_refused_by_name() {
        let cfg = config("units = [\"alexd\", \"billing\"]");
        let (output, exit_code) = journal(&cfg, "sshd", "", "", 50).await;
        assert_eq!(exit_code, -1, "{output}");
        assert!(output.contains("alexd, billing"), "{output}");
        assert!(output.contains("whitelist"), "{output}");
    }

    /// Clamped, not refused: a model told to "check the logs" types 10000, and
    /// 300 lines is an answer where an error is a wasted iteration.
    #[test]
    fn an_absurd_line_count_is_clamped_to_the_ceiling() {
        assert_eq!(lines(&call(serde_json::json!({"lines": 10000}))), MAX_LINES);
        assert_eq!(lines(&call(serde_json::json!({"lines": 0}))), 1);
        assert_eq!(lines(&call(serde_json::json!({}))), DEFAULT_LINES);
    }

    /// `metric` must say Prometheus is absent rather than fail obscurely --
    /// otherwise the agent retries the query, which is the shape of every
    /// loop-detector kill in the transcripts.
    #[tokio::test]
    async fn metric_without_prometheus_says_so_instead_of_failing() {
        let cfg = config("units = [\"alexd\"]");
        let (output, exit_code) = metric(&cfg, "up").await;
        assert_eq!(exit_code, -1, "{output}");
        assert!(output.contains("not configured"), "{output}");
    }

    #[test]
    fn units_lists_what_can_be_read_and_whether_prometheus_is_there() {
        let cfg = config("units = [\"alexd\"]\nprometheus_url = \"http://server.lan:9090/\"");
        assert_eq!(
            cfg.prometheus_url.as_deref(),
            Some("http://server.lan:9090")
        );
    }

    /// A host with no config, and a malformed one, must both come back as
    /// "nothing to read" rather than take the daemon down -- same contract as
    /// a missing `web.toml`. `execute_logs` turns that `None` into a refusal
    /// that tells the agent to stop looking for another way in, because there
    /// is none and a shell is what it would reach for.
    #[test]
    fn an_absent_or_malformed_config_disables_the_tool_without_failing() {
        assert!(LogsConfig::from_path("/nonexistent/logs.toml").is_none());
        let dir = std::env::temp_dir().join(format!("alexd-logs-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("bad.toml");
        std::fs::write(&path, "units = not-a-list").expect("write");
        assert!(LogsConfig::from_path(path.to_str().unwrap()).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod journalctl_contract_tests {
    use super::tests::config;
    use super::*;

    /// Pinned against the real binary, because the behaviour is surprising
    /// enough that a reader will not believe the comment: `journalctl --grep`
    /// on a pattern that matches nothing prints `-- No entries --` to STDOUT
    /// and exits **1**. Measured 2026-10-10 with journalctl from systemd on
    /// desktop, by redirecting the two streams to separate files.
    ///
    /// Both halves matter. Reading the marker as content hands the agent
    /// "-- No entries --" as if it were the log; reading the exit code as
    /// failure tells it the tool is broken when the answer is "nothing
    /// happened". `journal` normalises the marker and reports 0.
    #[tokio::test]
    #[ignore = "runs journalctl against this host's journal"]
    async fn an_empty_journal_reports_silence_and_not_a_failure() {
        let cfg = config("units = [\"alexd\"]");
        let (output, exit_code) =
            journal(&cfg, "alexd", "2 hours ago", "zzzz-no-such-pattern", 5).await;
        assert_eq!(exit_code, 0, "{output}");
        assert!(!output.contains(NO_ENTRIES_MARKER), "{output}");
        assert!(output.contains("that is an answer"), "{output}");
    }

    /// The example is what someone without this deployment starts from, and
    /// nothing else reads it: a field renamed in `LogsConfig` would leave it
    /// silently disabling the tool on its first install.
    #[test]
    fn the_shipped_example_parses() {
        let cfg: LogsConfig =
            toml::from_str(include_str!("../../../config/logs.example.toml")).expect("parses");
        assert_eq!(cfg.units[0], "alexd");
    }
}
