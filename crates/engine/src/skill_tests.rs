use crate::*;
use std::time::Duration;

struct SkillAgent {
    calls: Mutex<usize>,
}

impl LlmProvider for SkillAgent {
    async fn ensure_ready(&self, _: &str) -> anyhow::Result<()> {
        Ok(())
    }
    async fn chat(
        &self,
        _: &str,
        _: Vec<llm::ChatMessage>,
        _: Option<u32>,
        _: Option<bool>,
    ) -> anyhow::Result<(String, LlmTiming)> {
        panic!("skill workflow does not need a separate model call")
    }
    async fn chat_with_tools(
        &self,
        _: &str,
        messages: Vec<llm::ChatMessage>,
        tools: Vec<Tool>,
        _: Option<u32>,
    ) -> anyhow::Result<(LlmResponse, LlmTiming)> {
        assert!(
            tools
                .iter()
                .any(|tool| tool.function.name == "skill_lookup")
        );
        assert!(tools.iter().any(|tool| tool.function.name == "skill_load"));
        let mut count = self.calls.lock().unwrap();
        let response = match *count {
            0 => {
                assert!(!messages[0].content.contains("git push -u origin HEAD"));
                LlmResponse::ToolCalls(vec![serde_json::from_value(serde_json::json!({
                    "function": {"name": "skill_lookup", "arguments": {"query": "gitea"}}
                }))?])
            }
            1 => {
                let result: serde_json::Value =
                    serde_json::from_str(&messages.last().unwrap().content)?;
                assert_eq!(result["success"], true);
                assert_eq!(result["skills"][0]["name"], "gitea-feature-pr");
                assert!(
                    !messages
                        .iter()
                        .any(|message| message.content.contains("git push -u origin HEAD"))
                );
                LlmResponse::ToolCalls(vec![serde_json::from_value(serde_json::json!({
                    "function": {"name": "skill_load", "arguments": {"name": "gitea-feature-pr"}}
                }))?])
            }
            2 => {
                let result: serde_json::Value =
                    serde_json::from_str(&messages.last().unwrap().content)?;
                assert_eq!(result["success"], true, "{result}");
                assert!(messages[0].content.contains("git push -u origin HEAD"));
                assert!(
                    messages[0]
                        .content
                        .contains("/opt/alex/skills/gitea-feature-pr")
                );
                assert!(
                    !messages
                        .last()
                        .unwrap()
                        .content
                        .contains("git push -u origin HEAD")
                );
                LlmResponse::Text("Skill loaded and available".into())
            }
            _ => panic!("unexpected extra inference"),
        };
        *count += 1;
        Ok((response, LlmTiming::default()))
    }
    fn context_window(&self, _: &str) -> u32 {
        65536
    }
}

struct Container(String);
impl Drop for Container {
    fn drop(&mut self) {
        let _ = std::process::Command::new("docker")
            .args(["rm", "-f", &self.0])
            .output();
    }
}

#[tokio::test]
#[ignore = "requires Docker and the rebuilt command-agent:latest image"]
async fn skills_work_in_both_agent_loops() {
    let name = format!("alex-skills-test-{}", std::process::id());
    let output = std::process::Command::new("docker")
        .args(["run", "--rm", "-d", "--name", &name, "command-agent:latest"])
        .output()
        .unwrap();
    assert!(output.status.success(), "container failed to start");
    let _container = Container(name.clone());
    let manager = AgentManager::new(None);
    let db = Database::init(":memory:").await.unwrap();
    let id = -99201;
    let mut attached = false;
    for _ in 0..50 {
        if manager.attach(id, &name, 3000).await.is_ok() {
            attached = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(attached, "test container failed to become healthy");
    let config = store::Agent {
        id: 1,
        name: "skill-test".into(),
        enabled: true,
        prompt: String::new(),
        model: Vec::new(),
        power_mode: "normal".into(),
        summary: String::new(),
        tools: vec![store::AgentTool::SkillLookup, store::AgentTool::SkillLoad],
        completion_rule: store::CompletionRule::Replied,
        created_at: String::new(),
        image: "command-agent:latest".into(),
    };
    {
        let backend = SkillAgent {
            calls: Mutex::new(0),
        };
        let mut budget = Budget {
            llm_steps: 0,
            tool_calls: 0,
            task_llm_steps: 0,
            task_tool_calls: 0,
            max_llm_steps: 4,
            step_ceiling: 4,
            progress_seen: 0,
            refills: 0,
            cancellation: Arc::new(TurnCancellation::new()),
        };
        // One loop since the planner went: the checked variant has no caller
        // in the daemon any more, so a test of it tests nothing that runs.
        let result = coding_agent_loop_continuing(
            &backend,
            &manager,
            &db,
            id,
            "scripted",
            "Load the Gitea PR workflow",
            &config,
            &None,
            &mut budget,
            &mut AttemptEvidence::default(),
        )
        .await
        .unwrap();
        assert_eq!(result, "Skill loaded and available");
        assert_eq!(budget.tool_calls, 2);
        assert_eq!(budget.llm_steps, 3);
    }
}
