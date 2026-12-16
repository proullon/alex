pub mod api;
pub mod docker;
pub mod metrics;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

#[derive(Debug, Clone)]
struct ContainerInfo {
    name: String,
    host_port: u16,
    external_url: Option<String>,
    detached: bool,
}

impl ContainerInfo {
    fn base_url(&self) -> Result<String> {
        anyhow::ensure!(!self.detached, "execution environment has been detached");
        Ok(self
            .external_url
            .clone()
            .unwrap_or_else(|| format!("http://127.0.0.1:{}", self.host_port)))
    }
}

#[derive(Clone)]
pub struct AgentManager {
    containers: Arc<RwLock<HashMap<i64, ContainerInfo>>>,
    /// Handed to every container this manager creates. Loaded once by the
    /// caller rather than read per container, so a token file that goes
    /// unreadable after boot cannot turn into a per-conversation surprise --
    /// and so a misconfigured one is reported once, at boot, by whoever
    /// constructed the manager.
    continuity_token: Option<continuity::ContinuityToken>,
}

impl AgentManager {
    /// `continuity_token` is a required argument, not a builder step: an agent
    /// with no continuity credential cannot use the CLI baked into its image
    /// at all, so forgetting to wire it should be a compile error.
    pub fn new(continuity_token: Option<continuity::ContinuityToken>) -> Self {
        Self {
            containers: Arc::new(RwLock::new(HashMap::new())),
            continuity_token,
        }
    }

    /// Scan existing alex-agent-* containers and recover state.
    pub async fn recover(&self) -> Result<()> {
        info!("recovering existing agent containers");
        let names = docker::list_agent_containers()?;
        let mut containers = self.containers.write().await;

        for name in names {
            // Parse conversation_id from "alex-agent-{id}"
            let id_str = match name.strip_prefix("alex-agent-") {
                Some(s) => s,
                None => continue,
            };
            let conversation_id: i64 = match id_str.parse() {
                Ok(id) => id,
                Err(_) => continue,
            };

            if !docker::is_running(&name)? {
                continue;
            }

            match docker::get_host_port(&name) {
                Ok(port) => {
                    info!(conversation_id, port, "recovered agent container");
                    containers.insert(
                        conversation_id,
                        ContainerInfo {
                            name,
                            host_port: port,
                            external_url: None,
                            detached: false,
                        },
                    );
                }
                Err(e) => {
                    warn!(conversation_id, error = %e, "failed to get port for recovered container");
                }
            }
        }

        Ok(())
    }

    /// Attach an execution service inside a caller-owned local Docker container.
    /// Stop detaches it; only the benchmark may destroy its environment.
    pub async fn attach(&self, conversation_id: i64, container: &str, port: u16) -> Result<()> {
        anyhow::ensure!(port != 0, "port must be nonzero");
        let address = docker::container_address(container)?;
        let info = ContainerInfo {
            name: container.to_string(),
            host_port: port,
            external_url: Some(format!("http://{address}:{port}")),
            detached: false,
        };
        anyhow::ensure!(
            api::health_check(&info.base_url()?).await?,
            "execution service is not healthy"
        );
        let mut containers = self.containers.write().await;
        anyhow::ensure!(
            !containers.contains_key(&conversation_id),
            "conversation already has an execution environment"
        );
        containers.insert(conversation_id, info);
        Ok(())
    }

    /// Ensure the agent container is running for a conversation.
    /// Uses the image from the Agent config.
    pub async fn ensure_running(&self, conversation_id: i64, image: &str) -> Result<()> {
        debug!(conversation_id, image, "ensure_running agent container");
        // An empty image is not a container to start, it is a caller that
        // should not have asked. Saying so beats `docker: invalid reference
        // format`, which is what it produced — a Docker syntax error for a
        // question nobody meant to ask.
        anyhow::ensure!(
            !image.trim().is_empty(),
            "conversation {conversation_id} has no container image; \
             this agent should not need a container"
        );
        // Check if already tracked and running
        {
            let containers = self.containers.read().await;
            if let Some(info) = containers.get(&conversation_id) {
                if info.external_url.is_some() {
                    // A benchmark owns this environment. Never silently switch
                    // to a fresh Alex container after it fails or is stopped.
                    anyhow::ensure!(
                        api::health_check(&info.base_url()?).await?,
                        "attached execution environment is unavailable"
                    );
                    return Ok(());
                }
                if docker::is_running(&info.name)? {
                    return Ok(());
                }
            }
        }

        let container_name = format!("alex-agent-{conversation_id}");
        let host_port = self.start_and_publish(&container_name, image, conversation_id)?;

        let info = ContainerInfo {
            name: container_name,
            host_port,
            external_url: None,
            detached: false,
        };

        // Wait for health check
        self.wait_healthy(&info, 30).await?;

        self.containers.write().await.insert(conversation_id, info);

        Ok(())
    }

    /// Start the container and read the port it published, retrying a start
    /// that produced a container with no port.
    ///
    /// Docker allocates an ephemeral host port by walking the range in order,
    /// and a container killed outright keeps its port bound for a while after
    /// it is gone -- so the allocator comes back round to one that is still
    /// held and the bind fails. The container then exits, and `docker port` on
    /// an exited container fails, which is what the caller sees.
    ///
    /// The cause of those lingering ports was `command-agent` running as PID 1
    /// with no SIGTERM handler, so every `docker stop` ended in a force kill;
    /// that is fixed in the image. This stays because the collision is
    /// Docker's allocator racing itself, not something the image can promise
    /// never happens: the run of 2026-09-29 lost nine exercises out of
    /// fifty-five to it, each one a whole agent turn thrown away for a retry
    /// that costs a second.
    ///
    /// The failed container is removed rather than restarted. It is dead with
    /// no port, nothing in it is worth keeping, and the volumes that hold
    /// /workspace and /scratch are named -- they survive `docker rm` and are
    /// reattached by the next `docker run`.
    fn start_and_publish(
        &self,
        container_name: &str,
        image: &str,
        conversation_id: i64,
    ) -> Result<u16> {
        const ATTEMPTS: usize = 3;
        let mut last: Option<anyhow::Error> = None;
        for attempt in 1..=ATTEMPTS {
            if attempt > 1 {
                warn!(
                    container_name,
                    attempt, "container came up without a published port; recreating"
                );
                let _ = docker::remove(container_name);
            }
            docker::start(
                container_name,
                image,
                conversation_id,
                self.continuity_token.as_ref(),
            )?;
            match docker::get_host_port(container_name) {
                Ok(port) => return Ok(port),
                Err(error) => last = Some(error),
            }
        }
        Err(last.expect("a failed attempt leaves its error"))
            .context("failed to get host port after starting container")
    }

    async fn wait_healthy(&self, info: &ContainerInfo, timeout_secs: u64) -> Result<()> {
        let base_url = info.base_url()?;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);

        while tokio::time::Instant::now() < deadline {
            if api::health_check(&base_url).await.unwrap_or(false) {
                info!(container = %info.name, "agent container healthy");
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }

        bail!(
            "agent container {} failed to become healthy within {timeout_secs}s",
            info.name
        )
    }

    /// Look up or load a skill without routing through a shell command.
    pub async fn skills(
        &self,
        conversation_id: i64,
        request: &serde_json::Value,
    ) -> Result<serde_json::Value> {
        let base_url = {
            let containers = self.containers.read().await;
            containers
                .get(&conversation_id)
                .context("no agent container for this conversation")?
                .base_url()?
        };
        api::skills(&base_url, request).await
    }

    /// Execute a command in the conversation's agent container.
    /// Run a program without a shell, in this conversation's container.
    pub async fn exec_argv(
        &self,
        conversation_id: i64,
        argv: &[String],
        working_dir: Option<&str>,
        timeout_secs: Option<u64>,
    ) -> Result<api::ExecResult> {
        info!(conversation_id, ?argv, "exec argv in agent container");
        let base_url = {
            let containers = self.containers.read().await;
            let info = containers
                .get(&conversation_id)
                .context("no agent container for this conversation")?;
            info.base_url()?
        };

        api::exec_argv(&base_url, argv, working_dir, timeout_secs).await
    }

    pub async fn exec(
        &self,
        conversation_id: i64,
        command: &str,
        working_dir: Option<&str>,
        timeout_secs: Option<u64>,
    ) -> Result<api::ExecResult> {
        info!(conversation_id, command, "exec in agent container");
        let base_url = {
            let containers = self.containers.read().await;
            let info = containers
                .get(&conversation_id)
                .context("no agent container for this conversation")?;
            info.base_url()?
        };

        api::exec(&base_url, command, working_dir, timeout_secs).await
    }

    /// Run a command a human typed, in the conversation's container.
    ///
    /// Same container, same shell as [`exec`]; the origin travels so the two
    /// are separable downstream. Kept as its own method rather than a boolean
    /// on `exec` so the call sites read as what they are.
    pub async fn shell(
        &self,
        conversation_id: i64,
        command: &str,
        working_dir: Option<&str>,
        timeout_secs: Option<u64>,
    ) -> Result<api::ExecResult> {
        info!(conversation_id, command, "shell command in agent container");
        let base_url = {
            let containers = self.containers.read().await;
            let info = containers
                .get(&conversation_id)
                .context("no agent container for this conversation")?;
            info.base_url()?
        };

        api::exec_with_origin(&base_url, command, working_dir, timeout_secs, "shell").await
    }

    /// Write a file in the conversation's agent container.
    pub async fn write_file(
        &self,
        conversation_id: i64,
        path: &str,
        content: &str,
        if_sha: Option<&str>,
    ) -> Result<api::WriteFileResult> {
        info!(
            conversation_id,
            path,
            content_len = content.len(),
            "write_file in agent container"
        );
        let base_url = {
            let containers = self.containers.read().await;
            let info = containers
                .get(&conversation_id)
                .context("no agent container for this conversation")?;
            info.base_url()?
        };

        api::write_file(&base_url, path, content, if_sha).await
    }

    /// Edit a file in the conversation's agent container using line-range + SHA256 CAS.
    #[allow(clippy::too_many_arguments)]
    pub async fn edit_file(
        &self,
        conversation_id: i64,
        path: &str,
        start_line: usize,
        end_line: usize,
        new_content: &str,
        if_sha: &str,
        allow_delete: bool,
    ) -> Result<api::EditFileResult> {
        info!(
            conversation_id,
            path, start_line, end_line, "edit_file in agent container"
        );
        let base_url = {
            let containers = self.containers.read().await;
            let info = containers
                .get(&conversation_id)
                .context("no agent container for this conversation")?;
            info.base_url()?
        };

        api::edit_file(
            &base_url,
            path,
            start_line,
            end_line,
            new_content,
            if_sha,
            allow_delete,
        )
        .await
    }

    /// Read a file in the conversation's agent container.
    pub async fn read_file(
        &self,
        conversation_id: i64,
        path: &str,
        offset: Option<usize>,
        limit: Option<usize>,
    ) -> Result<api::ReadFileResult> {
        info!(
            conversation_id,
            path,
            ?offset,
            ?limit,
            "read_file in agent container"
        );
        let base_url = {
            let containers = self.containers.read().await;
            let info = containers
                .get(&conversation_id)
                .context("no agent container for this conversation")?;
            info.base_url()?
        };

        api::read_file(&base_url, path, offset, limit).await
    }

    /// Current sha of each held path, for deciding what to discard.
    pub async fn shas(
        &self,
        conversation_id: i64,
        paths: &[String],
    ) -> Result<std::collections::BTreeMap<String, Option<String>>> {
        if paths.is_empty() {
            return Ok(std::collections::BTreeMap::new());
        }
        let base_url = {
            let containers = self.containers.read().await;
            let info = containers
                .get(&conversation_id)
                .context("no agent container for this conversation")?;
            info.base_url()?
        };
        api::shas(&base_url, paths).await
    }

    /// Find a block in a file in the conversation's agent container.
    pub async fn find_block(
        &self,
        conversation_id: i64,
        path: &str,
        query: &str,
        occurrence: Option<usize>,
        max_lines: Option<usize>,
        glob: Option<&str>,
    ) -> Result<api::FindBlockResult> {
        info!(
            conversation_id,
            path,
            query,
            ?occurrence,
            ?max_lines,
            ?glob,
            "find_block in agent container"
        );
        let base_url = {
            let containers = self.containers.read().await;
            let info = containers
                .get(&conversation_id)
                .context("no agent container for this conversation")?;
            info.base_url()?
        };

        api::find_block(&base_url, path, query, occurrence, max_lines, glob).await
    }

    /// Check if a container is running for a conversation.
    /// Which conversations have a live container, asked once for all of them.
    ///
    /// `is_running` is the single-conversation answer and costs a `docker
    /// inspect` -- 14ms, blocking -- every time. A caller holding one entry per
    /// conversation paid that per entry: 158 of them after a moulinette run,
    /// serially, inside an async handler, which is why listing conversations
    /// took 229ms and grew with every conversation ever opened.
    ///
    /// Remote containers still answer one at a time: they are reached over
    /// HTTP, there are few, and `docker ps` here says nothing about a daemon
    /// running somewhere else.
    pub async fn running_conversations(&self) -> std::collections::HashSet<i64> {
        let containers = self.containers.read().await;
        let local_names = if containers.values().any(|info| info.external_url.is_none()) {
            docker::running_names().unwrap_or_default()
        } else {
            std::collections::HashSet::new()
        };
        let mut live = std::collections::HashSet::new();
        for (conversation_id, info) in containers.iter() {
            let running = match (&info.external_url, info.base_url()) {
                (Some(_), Ok(url)) => api::health_check(&url).await.unwrap_or(false),
                (Some(_), Err(_)) => false,
                (None, _) => local_names.contains(&info.name),
            };
            if running {
                live.insert(*conversation_id);
            }
        }
        live
    }

    pub async fn is_running(&self, conversation_id: i64) -> bool {
        debug!(conversation_id, "checking agent container status");
        let containers = self.containers.read().await;
        if let Some(info) = containers.get(&conversation_id) {
            if info.external_url.is_some() {
                match info.base_url() {
                    Ok(url) => api::health_check(&url).await.unwrap_or(false),
                    Err(_) => false,
                }
            } else {
                docker::is_running(&info.name).unwrap_or(false)
            }
        } else {
            false
        }
    }

    /// Stop the container for a conversation.
    pub async fn stop(&self, conversation_id: i64) -> Result<()> {
        info!(conversation_id, "stopping agent container");
        let info = {
            let mut containers = self.containers.write().await;
            if let Some(info) = containers.get_mut(&conversation_id)
                && info.external_url.is_some()
            {
                // Keep a tombstone: an in-flight or later turn must never fall
                // back to a new Docker container after trial teardown.
                info.detached = true;
                return Ok(());
            }
            containers.remove(&conversation_id)
        };

        if let Some(info) = info.filter(|info| info.external_url.is_none()) {
            docker::stop(&info.name)?;
            docker::remove(&info.name)?;
        }

        Ok(())
    }

    /// Stop all agent containers.
    pub async fn stop_all(&self) {
        let containers: Vec<(i64, ContainerInfo)> = {
            let mut map = self.containers.write().await;
            map.drain().collect()
        };

        // docker::stop/remove are synchronous subprocess calls. Running them
        // directly in this async loop serialized Docker's default 10-second
        // stop timeout for every conversation during shutdown. Drain the map
        // first, then perform each independent teardown on Tokio's blocking
        // pool so all containers can stop and be removed concurrently.
        let handles: Vec<_> = containers
            .into_iter()
            .filter_map(|(conv_id, info)| {
                if info.external_url.is_some() {
                    return None;
                }
                Some(tokio::task::spawn_blocking(move || {
                    stop_and_remove_container(conv_id, info)
                }))
            })
            .collect();

        for handle in handles {
            if let Err(e) = handle.await {
                warn!(error = %e, "container teardown task failed");
            }
        }
    }
}

/// Stop and remove one daemon-owned container. Kept synchronous because the
/// Docker wrapper deliberately uses `std::process::Command`; callers that run
/// several teardowns should place this function on Tokio's blocking pool.
fn stop_and_remove_container(conv_id: i64, info: ContainerInfo) {
    info!(conversation_id = conv_id, container = %info.name, "stopping agent container");
    if let Err(e) = docker::stop(&info.name) {
        warn!(error = %e, "failed to stop container");
    }
    if let Err(e) = docker::remove(&info.name) {
        warn!(error = %e, "failed to remove container");
    }
}

impl Default for AgentManager {
    /// Token-less, so only appropriate where continuity is not exercised.
    fn default() -> Self {
        Self::new(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn detaching_external_environment_never_starts_or_destroys_a_container() {
        let manager = AgentManager::default();
        manager.containers.write().await.insert(
            123,
            ContainerInfo {
                name: "not-an-alex-owned-container".into(),
                host_port: 1,
                external_url: Some("http://127.0.0.1:1".into()),
                detached: false,
            },
        );
        manager.stop(123).await.unwrap();
        assert!(!manager.is_running(123).await);
        let error = manager
            .ensure_running(123, "must-not-be-started")
            .await
            .unwrap_err();
        assert!(error.to_string().contains("detached"));
        assert!(
            manager
                .exec(123, "touch /must-not-exist", None, None)
                .await
                .is_err()
        );
        manager.stop(123).await.unwrap();
        manager.stop_all().await; // No docker stop/remove on caller-owned containers.
    }

    #[tokio::test]
    async fn failed_external_service_never_falls_back_to_docker() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let manager = AgentManager::default();
        manager.containers.write().await.insert(
            124,
            ContainerInfo {
                name: "external".into(),
                host_port: address.port(),
                external_url: Some(format!("http://{address}")),
                detached: false,
            },
        );
        let error = manager
            .ensure_running(124, "must-not-be-started")
            .await
            .unwrap_err();
        assert!(error.to_string().contains("unavailable"));
    }

    #[test]
    fn test_container_info_base_url() {
        let info = ContainerInfo {
            name: "alex-agent-1".to_string(),
            host_port: 32768,
            external_url: None,
            detached: false,
        };
        assert_eq!(info.base_url().unwrap(), "http://127.0.0.1:32768");
    }
}
