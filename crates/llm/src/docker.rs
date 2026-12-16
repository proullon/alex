use anyhow::{Context, Result, bail};
use tokio::process::Command;
use tracing::{debug, info};

/// Check if a container with the given name exists and is running.
pub async fn is_running(container_name: &str) -> Result<bool> {
    let output = Command::new("docker")
        .args(["inspect", "-f", "{{.State.Running}}", container_name])
        .output()
        .await
        .context("failed to execute docker inspect")?;

    if !output.status.success() {
        // Container doesn't exist
        return Ok(false);
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    Ok(stdout.trim() == "true")
}

/// Check if a container exists (running or stopped).
async fn container_exists(container_name: &str) -> Result<bool> {
    let output = Command::new("docker")
        .args(["inspect", container_name])
        .output()
        .await
        .context("failed to execute docker inspect")?;

    Ok(output.status.success())
}

/// Pull the Ollama Docker image.
pub async fn pull(image: &str) -> Result<()> {
    info!("pulling docker image: {}", image);

    let output = Command::new("docker")
        .args(["pull", image])
        .output()
        .await
        .context("failed to execute docker pull")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("docker pull failed: {}", stderr.trim());
    }

    debug!("docker pull succeeded for {}", image);
    Ok(())
}

/// Start an Ollama container.
///
/// If a container with the given name already exists (stopped), it will be started.
/// Otherwise a new container is created with the host port mapped to 11434
/// and a named volume for model storage.
pub async fn start(container_name: &str, image: &str, host_port: u16) -> Result<()> {
    if is_running(container_name).await? {
        debug!("container {} is already running", container_name);
        return Ok(());
    }

    if container_exists(container_name).await? {
        info!("starting existing container: {}", container_name);
        let output = Command::new("docker")
            .args(["start", container_name])
            .output()
            .await
            .context("failed to execute docker start")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("docker start failed: {}", stderr.trim());
        }

        return Ok(());
    }

    info!("creating new container: {}", container_name);
    let port_mapping = format!("{}:11434", host_port);
    let volume_name = format!("{}-data", container_name);
    let volume_mapping = format!("{}:/root/.ollama", volume_name);

    let output = Command::new("docker")
        .args([
            "run",
            "-d",
            "--name",
            container_name,
            "-p",
            &port_mapping,
            "-v",
            &volume_mapping,
            image,
        ])
        .output()
        .await
        .context("failed to execute docker run")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("docker run failed: {}", stderr.trim());
    }

    info!("container {} started on port {}", container_name, host_port);
    Ok(())
}

/// Stop a running container.
pub async fn stop(container_name: &str) -> Result<()> {
    info!("stopping container: {}", container_name);

    let output = Command::new("docker")
        .args(["stop", container_name])
        .output()
        .await
        .context("failed to execute docker stop")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("docker stop failed: {}", stderr.trim());
    }

    Ok(())
}

/// Remove a container.
pub async fn remove(container_name: &str) -> Result<()> {
    info!("removing container: {}", container_name);

    let output = Command::new("docker")
        .args(["rm", container_name])
        .output()
        .await
        .context("failed to execute docker rm")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("docker rm failed: {}", stderr.trim());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_container_name_formats() {
        // Verify our format strings produce expected values
        let port_mapping = format!("{}:11434", 11434u16);
        assert_eq!(port_mapping, "11434:11434");

        let volume_name = format!("{}-data", "alex-ollama");
        assert_eq!(volume_name, "alex-ollama-data");

        let volume_mapping = format!("{}:/root/.ollama", volume_name);
        assert_eq!(volume_mapping, "alex-ollama-data:/root/.ollama");
    }
}
