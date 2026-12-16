//! Structured skill access. The shared catalogue helper owns discovery/YAML parsing.
use axum::Json;
use serde_json::{Value, json};
use std::{process::Stdio, time::Duration};
use tokio::{io::AsyncWriteExt, process::Command};

pub async fn handle(Json(request): Json<Value>) -> Json<Value> {
    let result = tokio::time::timeout(Duration::from_secs(10), async {
        let mut child = Command::new("/usr/local/bin/alex-skills")
            .arg("--request")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        stdin.write_all(request.to_string().as_bytes()).await?;
        drop(stdin);
        let output = child.wait_with_output().await?;
        if !output.status.success() {
            return Err(std::io::Error::other("skill helper failed"));
        }
        serde_json::from_slice::<Value>(&output.stdout).map_err(std::io::Error::other)
    })
    .await;
    Json(match result {
        Ok(Ok(value)) => value,
        _ => json!({"success": false, "error": "skills_unavailable"}),
    })
}
