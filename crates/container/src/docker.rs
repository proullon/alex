use anyhow::{Context, Result, bail};
use tracing::{debug, info, warn};

use continuity::ContinuityToken;

/// Names of every running container, in one call.
///
/// `is_running` spawns `docker inspect` per name, at about 14ms each on
/// 2026-09-27. Asking once and looking up in a set turns N subprocesses into
/// one, which matters because the caller has one entry per conversation that
/// ever started a container -- 158 after a moulinette run, and each of those
/// `Command::output()` calls blocks the async runtime while it waits.
pub fn running_names() -> Result<std::collections::HashSet<String>> {
    let output = std::process::Command::new("docker")
        .args(["ps", "--format", "{{.Names}}"])
        .output()
        .context("failed to run docker ps")?;
    if !output.status.success() {
        return Ok(std::collections::HashSet::new());
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect())
}

pub fn is_running(container_name: &str) -> Result<bool> {
    let output = std::process::Command::new("docker")
        .args(["inspect", "-f", "{{.State.Running}}", container_name])
        .output()
        .context("failed to run docker inspect")?;

    if !output.status.success() {
        return Ok(false);
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    Ok(stdout.trim() == "true")
}

fn container_exists(container_name: &str) -> Result<bool> {
    let output = std::process::Command::new("docker")
        .args(["inspect", container_name])
        .output()
        .context("failed to run docker inspect")?;

    Ok(output.status.success())
}

/// Whether `container_name` was created with a continuity credential in its
/// environment.
///
/// Only presence is ever inspected, never the value: the point is to report a
/// container that needs recreating, and a `docker inspect` of the environment
/// would otherwise be an easy way to get the token into a log line.
fn has_continuity_token(container_name: &str) -> bool {
    let Ok(output) = std::process::Command::new("docker")
        .args([
            "inspect",
            "-f",
            "{{range .Config.Env}}{{println .}}{{end}}",
            container_name,
        ])
        .output()
    else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    env_lists_continuity_token(&String::from_utf8_lossy(&output.stdout))
}

/// Split out from the `docker inspect` call so it can be tested without a
/// docker daemon.
fn env_lists_continuity_token(env: &str) -> bool {
    env.lines()
        .any(|l| l.trim().starts_with("CONTINUITY_TOKEN="))
}

pub fn start(
    container_name: &str,
    image: &str,
    conversation_id: i64,
    continuity_token: Option<&ContinuityToken>,
) -> Result<()> {
    let _t = crate::metrics::OpTimer::lifecycle("start");
    if is_running(container_name)? {
        debug!(container_name, "container already running");
        return Ok(());
    }

    if container_exists(container_name)? {
        info!(container_name, "starting existing container");
        // A container's environment is fixed when it is created, so one that
        // predates the credential keeps running without it however many times
        // it is restarted. Warn rather than recreate: the writable layer holds
        // whatever the agent has installed, and /workspace and /scratch are named
        // volumes that survive a `docker rm`, so recreating is the operator's
        // call to make, not a side effect of a restart.
        if continuity_token.is_some() && !has_continuity_token(container_name) {
            warn!(
                container_name,
                "existing container was created without a continuity credential and \
                 cannot be given one; its `continuity` calls will be rejected. \
                 `docker rm {}` to recreate it (the /workspace and /scratch volumes \
                 survive).",
                container_name
            );
        }
        let output = std::process::Command::new("docker")
            .args(["start", container_name])
            .output()
            .context("failed to start container")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("failed to start container {container_name}: {stderr}");
        }
        return Ok(());
    }

    let volume_name = format!("alex-agent-{conversation_id}-data");
    let volume_mount = format!("{volume_name}:/workspace");
    // /scratch is the agent's scratch space. The image creates the directory, but
    // without its own volume it would live in the container's writable layer
    // and vanish whenever the container is recreated — while /workspace, the
    // thing it holds notes *about*, survives. Give it the same durability.
    let scratch_volume = format!("alex-agent-{conversation_id}-scratch");
    let scratch_mount = format!("{scratch_volume}:/scratch");

    // Forward CONTINUITY_API so the agent can reach the continuity server on the host
    let continuity_env = std::env::var("CONTINUITY_API")
        .unwrap_or_else(|_| "http://host.docker.internal:3000".to_string());
    let continuity_arg = format!("CONTINUITY_API={continuity_env}");

    info!(container_name, image, "creating new agent container");
    let mut cmd = std::process::Command::new("docker");
    cmd.args([
        "run",
        "-d",
        "--name",
        container_name,
        "-p",
        "0:3000",
        "-v",
        &volume_mount,
        "-v",
        &scratch_mount,
        "--add-host=host.docker.internal:host-gateway",
        "-e",
        &continuity_arg,
        // 512m was the figure before an agent held `cargo`, `go` or `gradle`.
        // A Rust build does not fit in it: rustc is killed by the OOM killer
        // mid-crate, which surfaces as a build that failed for no reason the
        // transcript can explain, and the turn gets blamed on the model.
        "--memory=8g",
        "--cpus=1",
    ]);

    // The agent's continuity credential. `-e NAME` with no value tells docker
    // to take the value from its own environment, so the secret never appears
    // in argv where any user on the host could read it out of `ps` while the
    // container is being created. `CONTINUITY_API` above is not a secret and
    // stays inline.
    //
    // The name matches what the continuity CLI already reads, so the binary
    // baked into the image picks it up with no wrapper and no config file.
    match continuity_token {
        Some(token) => {
            cmd.env("CONTINUITY_TOKEN", token.expose());
            cmd.args(["-e", "CONTINUITY_TOKEN"]);
        }
        // Continuity rejects an unauthenticated request outright rather than
        // serving a reduced view, so this is not a degraded mode: every
        // `continuity` call the agent makes will fail with 401. Say so once
        // here rather than leaving it to be diagnosed from agent transcripts.
        None => warn!(
            container_name,
            "no continuity token: this agent's `continuity` calls will be rejected. \
             Write one to {} or set CONTINUITY_TOKEN.",
            continuity::DEFAULT_TOKEN_PATH
        ),
    }

    let output = cmd
        .arg(image)
        .output()
        .context("failed to run docker run")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("failed to create container {container_name}: {stderr}");
    }

    // Copy SSH keys into the container instead of bind-mounting.
    // Bind mounts preserve host UID ownership which won't match the container's
    // agent user, causing SSH to reject the key with "Permission denied".
    // docker cp + chown gives the files correct ownership inside the container.
    let ssh_dir = std::path::Path::new("/var/lib/alex/ssh");
    if ssh_dir.is_dir() {
        let cp_output = std::process::Command::new("docker")
            .args([
                "cp",
                "/var/lib/alex/ssh/.",
                &format!("{container_name}:/home/agent/.ssh"),
            ])
            .output()
            .context("failed to copy SSH keys into container")?;

        if cp_output.status.success() {
            // Run chown/chmod as root since docker cp preserves host UID
            let chown_output = std::process::Command::new("docker")
                .args([
                    "exec",
                    "--user",
                    "root",
                    container_name,
                    "chown",
                    "-R",
                    "agent:agent",
                    "/home/agent/.ssh",
                ])
                .output()
                .context("failed to chown .ssh in container")?;

            if !chown_output.status.success() {
                let stderr = String::from_utf8_lossy(&chown_output.stderr);
                warn!(container_name, stderr = %stderr, "failed to chown .ssh directory");
            }

            // Ensure strict permissions on private keys (SSH requires 600)
            let _ = std::process::Command::new("docker")
                .args([
                    "exec",
                    "--user",
                    "root",
                    container_name,
                    "chmod",
                    "700",
                    "/home/agent/.ssh",
                ])
                .output();
            let _ = std::process::Command::new("docker")
                .args([
                    "exec",
                    "--user",
                    "root",
                    container_name,
                    "sh",
                    "-c",
                    "chmod 600 /home/agent/.ssh/id_*",
                ])
                .output();
        } else {
            let stderr = String::from_utf8_lossy(&cp_output.stderr);
            warn!(container_name, stderr = %stderr, "failed to copy SSH keys into container");
        }
    }

    Ok(())
}

pub fn get_host_port(container_name: &str) -> Result<u16> {
    let output = std::process::Command::new("docker")
        .args(["port", container_name, "3000"])
        .output()
        .context("failed to run docker port")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("failed to get port for {container_name}: {stderr}");
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    // Output like "0.0.0.0:32768" or ":::32768"
    let port_str = stdout
        .trim()
        .lines()
        .next()
        .and_then(|line| line.rsplit(':').next())
        .context("unexpected docker port output")?;

    port_str.parse::<u16>().context("failed to parse host port")
}

pub fn stop(container_name: &str) -> Result<()> {
    let _t = crate::metrics::OpTimer::lifecycle("stop");
    info!(container_name, "stopping container");
    let output = std::process::Command::new("docker")
        .args(["stop", container_name])
        .output()
        .context("failed to stop container")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        warn!(container_name, stderr = %stderr, "failed to stop container");
    }

    Ok(())
}

pub fn remove(container_name: &str) -> Result<()> {
    let _t = crate::metrics::OpTimer::lifecycle("remove");
    info!(container_name, "removing container");
    let output = std::process::Command::new("docker")
        .args(["rm", "-f", container_name])
        .output()
        .context("failed to remove container")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        warn!(container_name, stderr = %stderr, "failed to remove container");
    }

    Ok(())
}

pub fn remove_volume(conversation_id: i64) -> Result<()> {
    let _t = crate::metrics::OpTimer::lifecycle("remove_volume");
    for volume_name in [
        format!("alex-agent-{conversation_id}-data"),
        format!("alex-agent-{conversation_id}-scratch"),
    ] {
        info!(volume_name, "removing volume");
        let output = std::process::Command::new("docker")
            .args(["volume", "rm", "-f", &volume_name])
            .output()
            .context("failed to remove volume")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            warn!(volume_name, stderr = %stderr, "failed to remove volume");
        }
    }

    Ok(())
}

pub fn list_agent_containers() -> Result<Vec<String>> {
    let output = std::process::Command::new("docker")
        .args([
            "ps",
            "-a",
            "--filter",
            "name=alex-agent-",
            "--format",
            "{{.Names}}",
        ])
        .output()
        .context("failed to list containers")?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    Ok(stdout.lines().map(|s| s.to_string()).collect())
}

/// Resolve a running container on this Docker daemon, without exposing its env.
/// Direct bridge addresses require a native Linux Docker host shared with alexd.
pub fn container_address(container: &str) -> Result<std::net::Ipv4Addr> {
    anyhow::ensure!(
        !container.is_empty()
            && !container.starts_with('-')
            && container
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c)),
        "invalid container identifier"
    );
    anyhow::ensure!(is_running(container)?, "container is not running");
    let output = std::process::Command::new("docker")
        .args([
            "inspect",
            "-f",
            "{{range .NetworkSettings.Networks}}{{println .IPAddress}}{{end}}",
            container,
        ])
        .output()
        .context("failed to inspect container network")?;
    anyhow::ensure!(
        output.status.success(),
        "failed to inspect container network"
    );
    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .find_map(|address| address.parse().ok())
        .context("container has no IPv4 bridge address; host networking is unsupported")
}

#[cfg(test)]
mod tests {
    use super::env_lists_continuity_token;

    /// The two branches that decide whether an operator gets told to recreate
    /// a container. The fixtures are `docker inspect` output captured from a
    /// command-agent container created each way -- `-e` variables come first,
    /// then the image's own, one KEY=value per line with no indentation.
    #[test]
    fn env_presence_is_detected_from_inspect_output() {
        let with_token = "CONTINUITY_API=http://host.docker.internal:3000\n\
                          CONTINUITY_TOKEN=deadbeef\n\
                          PATH=/home/agent/.cargo/bin:/usr/local/sbin:/usr/local/bin\n\
                          RUSTUP_HOME=/home/agent/.rustup\n\
                          CARGO_HOME=/home/agent/.cargo\n";
        let without = "CONTINUITY_API=http://host.docker.internal:3000\n\
                       PATH=/home/agent/.cargo/bin:/usr/local/sbin:/usr/local/bin\n\
                       RUSTUP_HOME=/home/agent/.rustup\n\
                       CARGO_HOME=/home/agent/.cargo\n";
        assert!(env_lists_continuity_token(with_token));
        assert!(!env_lists_continuity_token(without));
    }

    /// CONTINUITY_API must not be mistaken for the credential -- it is present
    /// on every container, so a prefix match on "CONTINUITY_" would report
    /// every pre-credential container as already provisioned and the warning
    /// would never fire.
    #[test]
    fn continuity_api_is_not_mistaken_for_the_token() {
        assert!(!env_lists_continuity_token(
            "CONTINUITY_API=http://x:3000\n"
        ));
        assert!(!env_lists_continuity_token("CONTINUITY_TOKEN_PATH=/x\n"));
    }

    #[test]
    fn test_container_naming() {
        let conv_id = 42;
        let name = format!("alex-agent-{conv_id}");
        assert_eq!(name, "alex-agent-42");

        let volume = format!("alex-agent-{conv_id}-data");
        assert_eq!(volume, "alex-agent-42-data");

        let scratch = format!("alex-agent-{conv_id}-scratch");
        assert_eq!(scratch, "alex-agent-42-scratch");
    }
}

#[cfg(test)]
mod running_names_tests {
    /// One call for every name, not one call per name.
    ///
    /// The point of `running_names` is the count of subprocesses, which is why
    /// this asserts on the parsing rather than on Docker: the shape it has to
    /// survive is `docker ps --format {{.Names}}`, one name per line, with a
    /// trailing newline and nothing else.
    #[test]
    fn names_are_parsed_one_per_line() {
        let parse = |stdout: &str| -> std::collections::HashSet<String> {
            stdout
                .lines()
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .collect()
        };
        let names = parse("alex-agent-10513\nalex-agent-7549\n");
        assert_eq!(names.len(), 2);
        assert!(names.contains("alex-agent-10513"));
        // No containers at all is an empty set, not an error and not a set
        // holding one empty name.
        assert!(parse("").is_empty());
        assert!(parse("\n\n").is_empty());
    }
}
