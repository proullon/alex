//! Other machines, read-only, through a whitelist.
//!
//! Measured need: 1391 `ssh` invocations across 146 Claude Code transcripts
//! (2026-08-22 to 2026-10-10), roughly 430 of them to `server.lan`. The home
//! lab is four machines and only one of them runs the daemon, so a tool that
//! stops at desktop's edge cannot answer half the questions asked of it:
//! `caddy` and `rhizomed` are on server, Prometheus is on metrics.
//!
//! **This is the dangerous one, and its shape is the mitigation.** An agent
//! with a shell on a 24/7 server is a different category of risk from an agent
//! that can read a journal, so there is no shell here:
//!
//! - **The model never supplies a program.** The config declares named
//!   commands, each with its own fixed argv. A call says `command = "uptime"`,
//!   and the daemon runs the argv that name maps to. A name that is not
//!   declared cannot be run, and there is no action that takes a command line.
//! - **One argument at most, and it is validated.** A declared command may
//!   accept a single argument -- a unit name, a path -- vetted against a
//!   character allowlist.
//! - **And quoted anyway.** `ssh` does not take an argv for the remote side:
//!   whatever it is given is joined and handed to the remote login shell. So
//!   validation alone is not enough, and every element is single-quoted here
//!   before it leaves. Both locks, because either one alone has been the bug
//!   in somebody's code.
//! - **A dedicated remote account.** The config names the user to connect as.
//!   It is meant to be an `alex` account on the far side with its own
//!   authorized key, not the user's -- so what the key can do is bounded on the
//!   remote machine too, where this module has no say.
//! - **No agent forwarding, no tty, batch mode.** A forwarded agent would let
//!   the far side reach further; `BatchMode=yes` means a host that wants a
//!   password fails instead of hanging a turn.
//!
//! What this module cannot promise is that a declared command is harmless.
//! `systemctl restart` as a declared command would be a write, and nothing
//! here would stop it -- the file says what is allowed, so the file is the
//! security boundary. That is why the shipped config declares only readers and
//! says so.

use llm::{Tool, ToolCall, ToolFunction};
use serde::Deserialize;
use std::time::Duration;
use tracing::warn;

const SSH_CONFIG_PATH: &str = "/var/lib/alex/ssh.toml";

/// The one directory a key for this tool may NOT live in.
///
/// `agent/src/docker.rs` runs `docker cp /var/lib/alex/ssh/. <container>:
/// /home/agent/.ssh` when it creates a conversation's container -- the whole
/// directory, every file in it, into every agent container. That is deliberate
/// and it is how an agent authenticates to the forge to clone.
///
/// It also means a key placed there is handed to every agent that gets a
/// container, including every agent holding `run_command`. Such an agent could
/// then simply run `ssh alex@server.lan <anything>` and the whitelist in this
/// module would be worth nothing: it would no longer be the only path to those
/// machines, just the polite one.
///
/// So the key for `ssh_exec` lives in a sibling directory that is not copied,
/// and a config pointing back into the shared one is refused with the reason.
/// Caught on 2026-10-10, after `make install-ssh-key` was written to install
/// it straight into the shared directory.
const CONTAINER_SHARED_SSH_DIR: &str = "/var/lib/alex/ssh/";

/// Seconds a remote command may take before it is abandoned.
pub const COMMAND_TIMEOUT_SECS: u64 = 30;

/// Seconds to establish the connection. Short on purpose: a machine that is
/// off should be reported as off inside a turn, not waited on.
pub const CONNECT_TIMEOUT_SECS: u64 = 5;

pub const MAX_OUTPUT_CHARS: usize = 8000;

/// Longest argument accepted for a declared command.
const MAX_ARGUMENT_CHARS: usize = 128;

#[derive(Debug, Clone, Deserialize)]
pub struct SshConfig {
    #[serde(default)]
    pub hosts: Vec<Host>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Host {
    /// What the model passes, e.g. `server`.
    pub name: String,
    /// What ssh connects to, e.g. `server.lan`.
    pub hostname: String,
    /// The account on the far side. Meant to be a dedicated `alex` user with
    /// its own authorized key and its own limits, not a personal account:
    /// whatever this module allows, the remote account is the second bound.
    pub user: String,
    /// Private key to use. Explicit rather than left to ssh's defaults,
    /// because the daemon's account has no usable home (`--no-create-home`
    /// plus `ProtectHome=true`), so `~/.ssh/id_*` does not exist for it.
    pub key: String,
    #[serde(default)]
    pub description: String,
    /// The commands this host exposes. Empty means the host is declared but
    /// can run nothing, which is a useless row and is reported as such rather
    /// than silently refusing every call.
    #[serde(default)]
    pub commands: Vec<Command>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Command {
    /// What the model passes, e.g. `service_status`.
    pub name: String,
    /// The exact argv. The model contributes nothing to this.
    pub argv: Vec<String>,
    /// Whether this command takes the caller's one argument, appended to
    /// `argv`. Default false, so a command is argument-free unless it says
    /// otherwise -- a missing field must not widen what a command accepts.
    #[serde(default)]
    pub takes_argument: bool,
    #[serde(default)]
    pub description: String,
}

impl SshConfig {
    pub fn load() -> Option<Self> {
        let path =
            std::env::var("ALEXD_SSH_CONFIG").unwrap_or_else(|_| SSH_CONFIG_PATH.to_string());
        Self::from_path(&path)
    }

    fn from_path(path: &str) -> Option<Self> {
        let raw = std::fs::read_to_string(path).ok()?;
        match toml::from_str::<SshConfig>(&raw) {
            Ok(cfg) => Some(cfg),
            Err(e) => {
                warn!(error = %e, path, "ssh.toml is malformed, the ssh_exec tool is disabled");
                None
            }
        }
    }

    fn find(&self, name: &str) -> Option<&Host> {
        self.hosts
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(name.trim()))
    }

    fn names(&self) -> String {
        if self.hosts.is_empty() {
            return "none".to_string();
        }
        self.hosts
            .iter()
            .map(|h| h.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

impl Host {
    fn find(&self, name: &str) -> Option<&Command> {
        self.commands
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(name.trim()))
    }

    fn command_names(&self) -> String {
        if self.commands.is_empty() {
            return "none".to_string();
        }
        self.commands
            .iter()
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

pub fn ssh_exec_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "ssh_exec".to_string(),
            description: "Run one declared command on another machine in this home lab. `hosts` lists the machines and, for each, the commands it exposes and what they report -- call it first, because you cannot guess either name. `run` needs `host` and `command`, and `argument` when that command takes one.\n\nThis is not a shell and there is no way to make it one: you choose a command by NAME from a list someone wrote, and the machine runs the arguments that name maps to. You cannot pass a command line, add a flag, pipe, or chain with && -- a call that tries reads as an unknown command name. If what you need is not on the list, say so and report what you would have run; that is the useful answer, and looking for a way around this is not.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["hosts", "run"],
                        "description": "hosts needs nothing; run needs host and command."
                    },
                    "host": {
                        "type": "string",
                        "description": "Which machine, by name. Get the names from action=hosts."
                    },
                    "command": {
                        "type": "string",
                        "description": "Which declared command, by name -- not a command line."
                    },
                    "argument": {
                        "type": "string",
                        "description": "The single argument, for a command that takes one (e.g. a unit name). Letters, digits, dash, underscore, dot, slash and colon only."
                    }
                },
                "required": ["action"]
            }),
        },
    }
}

/// Whether this can be the one argument of a declared command.
///
/// An allowlist of characters, not a blacklist of dangerous ones: the values
/// that belong here are unit names, paths and host:port pairs, and nothing
/// legitimate needs a space, a quote, a backtick or a semicolon. Everything
/// that gets through is single-quoted anyway by [`quote`] -- this check exists
/// so a refusal arrives before a connection is opened, and so the remote shell
/// is never the only thing standing between a model and a metacharacter.
/// Refuse a key the agent containers are given a copy of.
///
/// See [`CONTAINER_SHARED_SSH_DIR`]. This is checked at call time rather than
/// at load time on purpose: the config is re-read on every call, so a later
/// edit that moves the key back into the shared directory has to be caught
/// then, not only at the restart that never happens.
pub fn vet_key_path(key: &str) -> Result<(), String> {
    if key.trim().is_empty() {
        return Err("Error: this host declares no key, so it cannot be reached.".to_string());
    }
    if key.starts_with(CONTAINER_SHARED_SSH_DIR) {
        return Err(format!(
            "Error: refusing to use {key:?}. Everything under \
             {CONTAINER_SHARED_SSH_DIR} is copied into every agent container's ~/.ssh, so a \
             key there is held by every agent that has a shell -- which would make this \
             tool's command whitelist meaningless. Move it outside that directory and \
             point `key` at the new path. This is a host configuration problem; report it \
             rather than trying another host."
        ));
    }
    Ok(())
}

pub fn valid_argument(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_ARGUMENT_CHARS
        && !value.starts_with('-')
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | '@'))
}

/// Single-quote one argv element for a POSIX shell.
///
/// This is required, not defensive. `ssh host a b c` does **not** exec `a` with
/// arguments: ssh joins the words with spaces and hands the string to the
/// remote login shell, so a space or a semicolon anywhere in them is the
/// remote shell's to interpret. Wrapping in single quotes and escaping an
/// embedded quote as `'\''` is the only form a POSIX shell cannot look inside.
pub fn quote(argument: &str) -> String {
    format!("'{}'", argument.replace('\'', "'\\''"))
}

pub async fn execute_ssh_exec(tc: &ToolCall) -> (String, i32) {
    let Some(config) = SshConfig::load() else {
        return (
            "Error: no remote machines are configured on this host \
             (/var/lib/alex/ssh.toml is missing or malformed), so this tool can reach nothing. \
             Report that rather than trying another way."
                .to_string(),
            -1,
        );
    };
    dispatch(&config, tc).await
}

/// Everything after the config is loaded.
///
/// Split out so the tests can pass a fixture instead of writing a file and
/// pointing a process-wide environment variable at it. That is not only
/// tidier: two such tests running concurrently read each other's config, and
/// the serialising mutex cannot be held across an `await`.
async fn dispatch(config: &SshConfig, tc: &ToolCall) -> (String, i32) {
    let arg = |key: &str| {
        tc.function
            .arguments
            .get(key)
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim()
            .to_string()
    };

    let action = arg("action");
    if action == "hosts" {
        if config.hosts.is_empty() {
            return (
                "No remote machines are declared, so this tool can run nothing.".to_string(),
                0,
            );
        }
        let mut out = String::from("Machines that can be reached, and what each one exposes:\n");
        for host in &config.hosts {
            out.push_str(&format!(
                "\n{} ({}) -- {}\n",
                host.name,
                host.hostname,
                if host.description.is_empty() {
                    "(no description)"
                } else {
                    &host.description
                }
            ));
            if host.commands.is_empty() {
                out.push_str("  no commands declared, so nothing can be run here\n");
            }
            for command in &host.commands {
                out.push_str(&format!(
                    "  {}{} -- {}\n",
                    command.name,
                    if command.takes_argument {
                        " <argument>"
                    } else {
                        ""
                    },
                    if command.description.is_empty() {
                        "(no description)"
                    } else {
                        &command.description
                    }
                ));
            }
        }
        return (out, 0);
    }
    if action != "run" {
        return (
            format!("Error: unknown action {action:?}. Use hosts or run."),
            -1,
        );
    }

    let Some(host) = config.find(&arg("host")) else {
        return (
            format!(
                "Error: {:?} is not a declared machine. Declared: {}. Call action=hosts to see \
                 what each one exposes.",
                arg("host"),
                config.names()
            ),
            -1,
        );
    };
    if let Err(refusal) = vet_key_path(&host.key) {
        return (refusal, -1);
    }
    let Some(command) = host.find(&arg("command")) else {
        // The refusal names the list, because a model that passed a command
        // LINE here lands exactly on this message, and the useful correction
        // is seeing that names are what this takes.
        return (
            format!(
                "Error: {:?} is not a command {} exposes. It exposes, by name: {}. This takes a \
                 NAME from that list and never a command line -- there is no other way to run \
                 something here.",
                arg("command"),
                host.name,
                host.command_names()
            ),
            -1,
        );
    };

    let argument = arg("argument");
    let mut argv = command.argv.clone();
    if command.takes_argument {
        if argument.is_empty() {
            return (
                format!(
                    "Error: {} takes an argument and none was given.",
                    command.name
                ),
                -1,
            );
        }
        if !valid_argument(&argument) {
            return (
                format!(
                    "Error: {argument:?} cannot be used as an argument. Letters, digits, dash, \
                     underscore, dot, slash, colon and @ only, and it may not begin with a dash."
                ),
                -1,
            );
        }
        argv.push(argument);
    } else if !argument.is_empty() {
        // Not ignored: a model that passed an argument meant it to have an
        // effect, and silently dropping it would make the result a lie about
        // what ran.
        return (
            format!(
                "Error: {} takes no argument, but one was given. Running it without would not \
                 be what you asked for, so nothing was run.",
                command.name
            ),
            -1,
        );
    }

    run(host, command, &argv).await
}

async fn run(host: &Host, command: &Command, argv: &[String]) -> (String, i32) {
    // One shell word per argv element, each quoted. See `quote`: ssh hands the
    // remote side a string, not an argv, so this is what makes the elements
    // stay separate words over there.
    let remote = argv.iter().map(|a| quote(a)).collect::<Vec<_>>().join(" ");

    let future = tokio::process::Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            "-o",
            &format!("ConnectTimeout={CONNECT_TIMEOUT_SECS}"),
            // The far side must not be able to reach further than itself, and
            // must not be trusted to describe this one.
            "-o",
            "ForwardAgent=no",
            "-o",
            "RequestTTY=no",
            "-i",
            &host.key,
            "-l",
            &host.user,
            &host.hostname,
            "--",
        ])
        .arg(&remote)
        .output();

    let output = match tokio::time::timeout(Duration::from_secs(COMMAND_TIMEOUT_SECS), future).await
    {
        Ok(Ok(output)) => output,
        Ok(Err(e)) => return (format!("Error: cannot run ssh: {e}"), -1),
        Err(_) => {
            return (
                format!(
                    "Error: {} on {} did not finish within {COMMAND_TIMEOUT_SECS} seconds. It \
                     may still be running over there; do not simply retry.",
                    command.name, host.name
                ),
                -1,
            );
        }
    };

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    let code = output.status.code().unwrap_or(-1);

    // A non-zero exit is often the answer rather than a failure --
    // `systemctl is-active` on a stopped unit exits 3 and prints `inactive` --
    // so the output comes back either way and the code is reported with it.
    let mut out = format!("{} on {}, exit {code}\n", command.name, host.name);
    if !stdout.is_empty() {
        out.push_str(&stdout);
        out.push('\n');
    }
    if !stderr.is_empty() {
        out.push_str(&format!("stderr: {stderr}\n"));
    }
    if stdout.is_empty() && stderr.is_empty() {
        out.push_str("(no output)\n");
    }
    (crate::truncate_for_model(&out, MAX_OUTPUT_CHARS), 0)
}

pub struct SshExec;

impl crate::Tool for SshExec {
    fn name(&self) -> &'static str {
        "ssh_exec"
    }
    fn definition(&self) -> Tool {
        ssh_exec_tool()
    }
    fn label(&self, args: &serde_json::Value) -> String {
        let at = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or_default();
        format!(
            "ssh_exec {} {} {}",
            at("host"),
            at("command"),
            at("argument")
        )
    }
    fn signature(&self, args: &serde_json::Value) -> String {
        format!(
            "ssh_exec:{}:{}:{}",
            crate::arg(args, "host"),
            crate::arg(args, "command"),
            crate::arg(args, "argument")
        )
    }
    fn execute<'a>(&'a self, call: &'a ToolCall) -> crate::Running<'a> {
        Box::pin(execute_ssh_exec(call))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(toml: &str) -> SshConfig {
        toml::from_str(toml).expect("fixture parses")
    }

    const FIXTURE: &str = r#"
[[hosts]]
name = "server"
hostname = "server.lan"
user = "alex"
key = "/var/lib/alex/ssh-exec/id_alex"
description = "the 24/7 server"
[[hosts.commands]]
name = "uptime"
argv = ["uptime"]
[[hosts.commands]]
name = "service_status"
argv = ["systemctl", "is-active"]
takes_argument = true
"#;

    fn call(arguments: serde_json::Value) -> ToolCall {
        ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "ssh_exec".to_string(),
                arguments,
            },
        }
    }

    /// The reason this module quotes at all. `ssh host a b c` does not exec
    /// `a` with arguments -- ssh joins the words and the REMOTE login shell
    /// parses the result. So a semicolon reaching the far side unquoted is a
    /// second command, and single quotes are the only wrapper a POSIX shell
    /// will not look inside.
    #[test]
    fn every_argv_element_leaves_as_one_quoted_shell_word() {
        assert_eq!(quote("uptime"), "'uptime'");
        assert_eq!(quote("alexd.service"), "'alexd.service'");
        // The dangerous shapes, neutralised rather than rejected here: the
        // validator refuses them first, and this is the second lock.
        assert_eq!(quote("a; rm -rf /"), "'a; rm -rf /'");
        assert_eq!(quote("$(whoami)"), "'$(whoami)'");
        // An embedded single quote must close, escape and reopen, or the
        // quoting ends early and everything after it is shell again.
        assert_eq!(quote("it's"), r"'it'\''s'");
    }

    /// Belt to the quoting's braces. Nothing legitimate here -- a unit name, a
    /// path, a host:port -- needs a space or a metacharacter, so the allowlist
    /// costs nothing and refuses before a connection is opened.
    #[test]
    fn an_argument_with_a_metacharacter_or_a_leading_dash_is_refused() {
        for good in [
            "alexd.service",
            "rhizome",
            "/var/lib/alex",
            "server.lan:5432",
            "a@b",
        ] {
            assert!(valid_argument(good), "{good} should be accepted");
        }
        for bad in [
            "a; rm -rf /",
            "$(whoami)",
            "a b",
            "`id`",
            "a|b",
            "a&&b",
            "--version",
            "",
            "a'b",
        ] {
            assert!(!valid_argument(bad), "{bad} should be refused");
        }
        assert!(!valid_argument(&"x".repeat(MAX_ARGUMENT_CHARS + 1)));
    }

    /// A command line is what a model will try first, and the refusal has to
    /// teach it that names are the vocabulary -- otherwise it rephrases the
    /// command line, which is the shape of every loop-detector kill.
    #[tokio::test]
    async fn a_command_line_is_refused_as_an_unknown_name() {
        let cfg = config(FIXTURE);
        let (output, exit_code) = dispatch(
            &cfg,
            &call(serde_json::json!({
                "action": "run",
                "host": "server",
                "command": "systemctl is-active caddy && uptime"
            })),
        )
        .await;
        assert_eq!(exit_code, -1, "{output}");
        assert!(output.contains("uptime, service_status"), "{output}");
        assert!(output.contains("never a command line"), "{output}");
    }

    /// Dropping an argument the caller gave would make the result a lie about
    /// what ran -- the model reads "exit 0" and believes it asked about the
    /// unit it named.
    #[tokio::test]
    async fn an_argument_passed_to_a_command_that_takes_none_fails_rather_than_being_ignored() {
        let cfg = config(FIXTURE);
        let (output, exit_code) = dispatch(
            &cfg,
            &call(serde_json::json!({
                "action": "run",
                "host": "server",
                "command": "uptime",
                "argument": "caddy"
            })),
        )
        .await;
        assert_eq!(exit_code, -1, "{output}");
        assert!(output.contains("takes no argument"), "{output}");
        assert!(output.contains("nothing was run"), "{output}");
    }

    /// The whole chain, against the real machines.
    ///
    /// Distinct from the unit tests above, which pin refusals without opening
    /// a connection. This one runs declared commands on server and metrics, so it
    /// catches what a fixture cannot: a missing remote account, a key the far
    /// side does not accept, a `from=` that no longer matches desktop's address,
    /// a command whose argv is wrong, and the remote shell receiving the
    /// arguments as separate words rather than one string.
    ///
    /// It reads the repository's `config/ssh.toml` -- `/var/lib/alex` is 0700
    /// alex -- and overrides the key with the user's own copy, since the
    /// installed one is 0600 alex:alex. Same key, different path.
    ///
    ///     cargo test -p alexd ssh::tests::reaches_the_real_machines -- --ignored --nocapture
    #[tokio::test]
    #[ignore]
    async fn reaches_the_real_machines() {
        // Overridable so one host can be exercised while another is still
        // being configured: ALEX_SSH_TEST_CONFIG=/path/to/subset.toml
        let declared = std::env::var("ALEX_SSH_TEST_CONFIG").unwrap_or_else(|_| {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../config/ssh.toml").to_string()
        });
        let mut config = SshConfig::from_path(&declared).expect("config/ssh.toml parses");
        let key = format!("{}/.ssh/id_alex_remote", std::env::var("HOME").unwrap());
        assert!(
            std::path::Path::new(&key).exists(),
            "{key} is missing -- run ssh-keygen and scripts/alex-remote-account first"
        );
        for host in &mut config.hosts {
            host.key = key.clone();
        }

        let run = async |cfg: &SshConfig, arguments: serde_json::Value| {
            dispatch(
                cfg,
                &ToolCall {
                    id: None,
                    function: llm::ToolCallFunction {
                        name: "ssh_exec".to_string(),
                        arguments,
                    },
                },
            )
            .await
        };

        let (out, code) = run(&config, serde_json::json!({"action": "hosts"})).await;
        println!("--- hosts ---\n{out}");
        assert_eq!(code, 0, "{out}");

        for host in config.hosts.clone() {
            let (out, code) = run(
                &config,
                serde_json::json!({"action": "run", "host": host.name, "command": "uptime"}),
            )
            .await;
            println!("--- {} uptime ---\n{out}", host.name);
            assert_eq!(code, 0, "{out}");
            // The failure worth naming, because it looks like a broken key and
            // is not: sshd's `AllowUsers` is a global allowlist, and a host
            // whose list does not include the account refuses it whatever key
            // it offers. server had `AllowUsers human git` on 2026-10-11 --
            // deliberate, its port 22 is forwarded from the Bbox and took 2478
            // failed authentications in two hours -- so the account existed,
            // the key was offered and accepted nowhere.
            assert!(
                !out.contains("Permission denied (publickey)"),
                "{} refused the account. If the key is installed and \
                 `restrict,from=` matches, check sshd's AllowUsers on that host: \
                 it is an allowlist, and a missing name refuses every key. {out}",
                host.name
            );
            assert!(
                out.contains("exit 0"),
                "{} did not answer: {out}",
                host.name
            );
            assert!(
                out.contains("load average") || out.contains("up "),
                "{} answered but not with uptime: {out}",
                host.name
            );
        }

        // A command that returns something only the far side can know. On metrics
        // that is `prometheus_targets`: Prometheus binds 127.0.0.1 and the
        // docker0 gateway only, deliberately, so this path is the ONLY way to
        // ask it anything from desktop -- which is why the `logs` tool reports
        // `action=metric` as unavailable instead of pretending.
        if let Some(host) = config
            .hosts
            .iter()
            .find(|h| h.find("prometheus_targets").is_some())
            .map(|h| h.name.clone())
        {
            let (out, code) = run(
                &config,
                serde_json::json!({
                    "action": "run", "host": host, "command": "prometheus_targets"
                }),
            )
            .await;
            println!(
                "--- {host} prometheus_targets ---\n{}",
                &out[..out.len().min(400)]
            );
            assert_eq!(code, 0, "{out}");
            assert!(out.contains("\"status\":\"success\""), "{out}");
        }

        // One argument, through the remote login shell. A unit name is the
        // simplest thing that proves the argv arrived as its own word rather
        // than being re-split over there. Driven off the config instead of a
        // hardcoded host, so a subset config exercises whatever it declares.
        let with_argument = config.hosts.iter().find_map(|h| {
            h.commands
                .iter()
                .find(|c| c.takes_argument)
                .map(|c| (h.name.clone(), c.name.clone()))
        });
        let Some((host, command)) = with_argument else {
            println!("(no declared command takes an argument; quoting not exercised)");
            return;
        };

        let (out, code) = run(
            &config,
            serde_json::json!({
                "action": "run", "host": host, "command": command, "argument": "sshd"
            }),
        )
        .await;
        println!("--- {host} {command} sshd ---\n{out}");
        assert_eq!(code, 0, "{out}");
        // This is the assertion that proves the argument arrived as its own
        // shell word, and it is the absence of a string rather than the
        // presence of one. Measured on server, 2026-10-11:
        //
        //   systemctl is-active            -> "Too few arguments."  exit 1
        //   systemctl is-active zzz-nope   -> "inactive"            exit 4
        //   systemctl is-active ssh        -> "active"              exit 0
        //
        // So "Too few arguments" is what an argument that got lost in the
        // quoting looks like, and anything else means a unit name was looked
        // up. `sshd` is deliberately not assumed to exist: on Ubuntu the unit
        // is `ssh`, which is why this probe legitimately comes back exit 4.
        assert!(
            !out.contains("Too few arguments"),
            "the argument never reached the remote command, which means the \
             quoting in `quote` is broken: {out}"
        );
        // A non-zero exit is often the answer rather than a failure, so the
        // tool reports the output either way and only the transport failing is
        // an error.
        assert!(out.contains("active") || out.contains("unknown"), "{out}");

        // The metacharacter case, for real. The validator refuses it before a
        // connection opens, which is the point -- and `quote` behind it is why
        // the refusal is belt-and-braces rather than the only lock.
        let (out, code) = run(
            &config,
            serde_json::json!({
                "action": "run", "host": host, "command": command, "argument": "x; uptime"
            }),
        )
        .await;
        println!("--- {host} injection attempt ---\n{out}");
        assert_eq!(code, -1, "{out}");
        assert!(!out.contains("load average"), "uptime ran: {out}");
    }

    /// The hole that `make install-ssh-key` originally dug.
    ///
    /// `/var/lib/alex/ssh` is copied wholesale into every agent container by
    /// `agent/src/docker.rs`. A key for this tool placed there is held by every
    /// agent with a shell, and `ssh alex@server.lan <anything>` becomes
    /// available to all of them -- so the whitelist here would stop being the
    /// only way to those machines.
    ///
    /// Checked per call, not at load: the config is re-read every time, so an
    /// edit that moves the key back has to be caught on the next call rather
    /// than at a restart nobody performs.
    #[tokio::test]
    async fn a_key_the_containers_also_hold_is_refused() {
        let cfg = config(
            "[[hosts]]\nname = \"server\"\nhostname = \"server.lan\"\nuser = \"alex\"\n\
             key = \"/var/lib/alex/ssh/id_ed25519\"\n\
             [[hosts.commands]]\nname = \"uptime\"\nargv = [\"uptime\"]\n",
        );
        let (output, exit_code) = dispatch(
            &cfg,
            &call(serde_json::json!({
                "action": "run", "host": "server", "command": "uptime"
            })),
        )
        .await;
        assert_eq!(exit_code, -1, "{output}");
        assert!(output.contains("every agent container"), "{output}");
        // It must not suggest shopping for another host.
        assert!(
            output.contains("rather than trying another host"),
            "{output}"
        );

        assert!(vet_key_path("/var/lib/alex/ssh-exec/id_alex").is_ok());
        assert!(vet_key_path("/var/lib/alex/ssh/id_alex").is_err());
        // The directory itself, not just files under it.
        assert!(vet_key_path("/var/lib/alex/ssh/").is_err());
        assert!(vet_key_path("").is_err());
        // A sibling whose name merely starts the same way is fine.
        assert!(vet_key_path("/var/lib/alex/ssh-exec/sub/k").is_ok());
    }

    #[tokio::test]
    async fn an_undeclared_host_is_refused_by_name() {
        let cfg = config(FIXTURE);
        let (output, exit_code) = dispatch(
            &cfg,
            &call(serde_json::json!({
                "action": "run",
                "host": "bastion",
                "command": "uptime"
            })),
        )
        .await;
        assert_eq!(exit_code, -1, "{output}");
        assert!(output.contains("Declared: server"), "{output}");
    }

    /// `takes_argument` defaults to false, so a config that forgets the field
    /// gets the narrow reading. A missing field must never widen what a
    /// command accepts.
    #[test]
    fn a_command_without_the_field_takes_no_argument() {
        let cfg = config(FIXTURE);
        let host = cfg.find("server").expect("declared");
        assert!(!host.find("uptime").expect("declared").takes_argument);
        assert!(
            host.find("service_status")
                .expect("declared")
                .takes_argument
        );
        assert!(host.find("systemctl").is_none(), "the binary is not a name");
    }

    #[tokio::test]
    async fn hosts_lists_the_commands_and_marks_the_one_taking_an_argument() {
        let cfg = config(FIXTURE);
        let (output, exit_code) =
            dispatch(&cfg, &call(serde_json::json!({"action": "hosts"}))).await;
        assert_eq!(exit_code, 0, "{output}");
        assert!(output.contains("server (server.lan)"), "{output}");
        assert!(output.contains("service_status <argument>"), "{output}");
        assert!(!output.contains("uptime <argument>"), "{output}");
    }

    /// The example is what someone without this deployment starts from, and
    /// nothing else reads it: a field renamed in `SshConfig` would leave it
    /// silently disabling the tool on its first install.
    #[test]
    fn the_shipped_example_parses() {
        let cfg: SshConfig =
            toml::from_str(include_str!("../../../config/ssh.example.toml")).expect("parses");
        assert_eq!(cfg.hosts[0].name, "server");
    }
}
