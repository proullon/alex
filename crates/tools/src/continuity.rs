//! The `continuity` tool: the task tracker, read and written through its HTTP
//! API under the `alex` account's credential.

use llm::{Tool, ToolCall, ToolFunction};
use serde::Deserialize;
use tracing::warn;

use crate::redirect::SCRATCH_ROOT;
use crate::text::truncate_str;

/// Where the continuity API listens: `CONTINUITY_API`, or continuityd on this
/// host. Same default as the moulinette's, so the two agree without either
/// naming a machine.
pub fn api_base() -> String {
    std::env::var("CONTINUITY_API").unwrap_or_else(|_| "http://127.0.0.1:3000".to_string())
}

/// Subset of continuity API task fields.
#[derive(Deserialize)]
pub struct Task {
    pub id: Option<String>,
    pub name: Option<String>,
    description: Option<String>,
    #[allow(dead_code)]
    parent: Option<String>,
    complete: bool,
    #[allow(dead_code)]
    completed_at: Option<String>,
}

/// The tasks an identifier designates, exact name first.
///
/// A name that *is* a task's name designates that task, even when it is also
/// the start of others'. "Alex" and "AlexRobot" both contain "alex", and
/// asking for "Alex" used to come back as an ambiguity the caller could not
/// resolve: every longer name it could offer belonged to a different task. On
/// 2026-10-05 `25_continuity_recap` took that advice literally, retried with
/// "AlexRobot", and wrote a recap of a wooden-laptop robot project — having
/// already resolved the right UUID two calls earlier.
///
/// Substring matching stays for everything else: "Ale" still finds both, which
/// is the case the ambiguity message is for.
fn resolve_task_matches<'a>(tasks: &'a [Task], identifier: &str) -> Vec<&'a Task> {
    let needle = identifier.trim().to_lowercase();
    let named = |t: &&Task| t.name.as_deref().map(str::to_lowercase);
    let exact: Vec<&Task> = tasks
        .iter()
        .filter(|t| named(t).as_deref() == Some(needle.as_str()))
        .collect();
    if !exact.is_empty() {
        return exact;
    }
    tasks
        .iter()
        .filter(|t| named(t).is_some_and(|n| n.contains(&needle)))
        .collect()
}

/// Resolve a task identifier (UUID or name substring) to a UUID via the continuity API.
/// Bearer token for the continuity API, or `None` to call it unauthenticated.
///
/// Delegates to `container::continuity`, which is also what hands the credential to
/// the agent containers -- the daemon's own tool calls and the CLI inside a
/// container must act as the same account, so the lookup has to be one
/// function, not two that agree by coincidence.
///
/// Unlike the daemon's own token an unreadable file is not fatal here:
/// continuity is one tool among several, and losing it should degrade that tool
/// rather than stop alexd from booting. The 401 is reported to the agent as a
/// tool error.
///
/// Read per call rather than cached, so fixing the file's ownership takes effect
/// on the next tool call instead of needing a restart. It is logged rather than
/// swallowed: a `chmod`-wrong token used to look exactly like no token at all.
fn token() -> Option<String> {
    match continuity::load() {
        Ok(token) => token.map(|t| t.expose().to_string()),
        Err(e) => {
            warn!("continuity token unusable, calling the API unauthenticated: {e}");
            None
        }
    }
}

/// A client that carries the continuity bearer token on every request.
///
/// The token goes on as a default header rather than at each call site: the
/// continuity tool makes seven different requests, and one of them silently
/// missing the header is exactly the kind of bug that shows up as a single
/// mysterious 401 much later.
pub fn client() -> reqwest::Client {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Some(token) = token()
        && let Ok(mut value) = reqwest::header::HeaderValue::from_str(&format!("Bearer {token}"))
    {
        value.set_sensitive(true);
        headers.insert(reqwest::header::AUTHORIZATION, value);
    }
    reqwest::Client::builder()
        .default_headers(headers)
        .build()
        .unwrap_or_default()
}

async fn resolve_continuity_id(
    client: &reqwest::Client,
    api_base: &str,
    identifier: &str,
) -> Result<String, String> {
    // If it looks like a UUID, use directly
    if identifier.len() == 36 && identifier.chars().filter(|c| *c == '-').count() == 4 {
        return Ok(identifier.to_string());
    }

    // Otherwise search by name
    let url = format!("{api_base}/tasks/all");
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("Error contacting continuity API: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Continuity API error: {}", resp.status()));
    }
    let tasks: Vec<Task> = resp
        .json()
        .await
        .map_err(|e| format!("Error parsing continuity response: {e}"))?;

    let matches = resolve_task_matches(&tasks, identifier);

    match matches.len() {
        0 => Err(format!("No task found matching '{identifier}'")),
        1 => Ok(matches[0].id.clone().unwrap_or_default()),
        _ => {
            let list: Vec<String> = matches
                .iter()
                .map(|t| {
                    format!(
                        "{}\t{}",
                        t.id.as_deref().unwrap_or("?"),
                        t.name.as_deref().unwrap_or("?")
                    )
                })
                .collect();
            // Name the way out, and say which one. The previous wording asked
            // for "a longer piece of the name", which reads as an invitation to
            // invent one — and the only longer names on offer are the other
            // candidates'. A full name is exact and now wins outright.
            Err(format!(
                "'{identifier}' matches {} tasks and none is named exactly that. \
                 Call it again with one task's full name, copied from this list — \
                 a full name designates that task even if it is also the start of \
                 another's:\n{}",
                matches.len(),
                list.join("\n")
            ))
        }
    }
}

/// Render a task list for a tool result, bounded.
///
/// Three actions had this loop copied out; `list`, `today` and `deadlines`
/// would have made six. The cap is on the rendered text rather than the count
/// because one task with a long name costs what ten short ones do, and the
/// result goes into a context window.
///
/// **No UUIDs.** They used to be on every line, and the model transcribed them
/// into its reply by hand. Measured 2026-09-19 on a fifteen-task list from
/// `qwen3.5:4b`: one came back malformed — thirteen hex in the last group —
/// and one was invented outright, head from nowhere and tail copied off a real
/// neighbour in the same list. Asked to close that invented task an hour
/// later, the agent correctly reported it did not exist, which is a confusing
/// way to learn that the earlier answer had been wrong.
///
/// A prompt rule cannot fix this: "je n'invente jamais un UUID" was already in
/// the persona, and copying thirty-six hex characters is transcription, not
/// reasoning. So the identifier stops travelling through the model.
/// `resolve_continuity_id` takes a name substring, and an ambiguous one is
/// refused with the candidates rather than resolved to the first match.
/// How many bytes of task list come back, when it comes back into the
/// conversation.
///
/// Doubled from 1800 when the UUID joined each line: a 36-character id plus a
/// name is about twice a name, and the budget is there to bound the context,
/// not the number of tasks.
const CONTINUITY_LIST_BUDGET: usize = 4_000;

/// The same, for `children`, which was 1000.
const CONTINUITY_CHILDREN_BUDGET: usize = 2_500;

/// Render a task list: one line per task, `[x]` when complete, then the UUID,
/// then the name.
///
/// **The UUID is on the line.** It used to be dropped, although the API
/// returns it and `Task` carries it, so the only way to get an id
/// was `show` on every name — 182 calls under `Alex` on 2026-09-28, against a
/// `max_tool_calls` of 60. The tool's own description told the model to do
/// exactly that. A list that names things it will not identify forces a second
/// call per row.
///
/// `budget` of `None` means no limit, for a result being written to a file
/// rather than into the conversation: truncating on the way to disk would
/// defeat the redirection.
///
/// And what is left out is counted rather than elided. `... (truncated)` told
/// the agent neither how many it was missing nor how to reach them, so half
/// the tree was refused in silence and the turn could not know it.
fn render_continuity_tasks(tasks: &[Task], empty: &str, budget: Option<usize>) -> (String, i32) {
    if tasks.is_empty() {
        return (empty.to_string(), 0);
    }
    let mut out = String::new();
    let mut shown = 0usize;
    for t in tasks {
        let line = format!(
            "[{}] {}\t{}\n",
            if t.complete { "x" } else { " " },
            t.id.as_deref().unwrap_or("?"),
            t.name.as_deref().unwrap_or("?"),
        );
        if budget.is_some_and(|max| out.len() + line.len() > max) {
            break;
        }
        out.push_str(&line);
        shown += 1;
    }
    if shown < tasks.len() {
        out.push_str(&format!(
            "... {} more of {} not shown. To get them all: add output={SCRATCH_ROOT}<file> to this call.",
            tasks.len() - shown,
            tasks.len()
        ));
    }
    (out, 0)
}

/// Fetch a task list from continuity and render it.
async fn continuity_list(
    client: &reqwest::Client,
    url: &str,
    empty: &str,
    budget: Option<usize>,
) -> (String, i32) {
    match client.get(url).send().await {
        Ok(resp) if resp.status().is_success() => match resp.json::<Vec<Task>>().await {
            Ok(tasks) => render_continuity_tasks(&tasks, empty, budget),
            Err(e) => (format!("Error parsing response: {e}"), -1),
        },
        Ok(resp) => (format!("Continuity API error: {}", resp.status()), -1),
        Err(e) => (format!("Error contacting continuity API: {e}"), -1),
    }
}

const CONTINUITY_TOOL_USAGE: &str = "continuity is a structured tool, not a CLI. Use one of: \
{\"action\":\"show\",\"id\":\"task name\"}; \
{\"action\":\"children\",\"id\":\"parent name\"}; \
{\"action\":\"add\",\"name\":\"new task\",\"description\":\"details\",\"parent\":\"parent name\"}; \
{\"action\":\"update\",\"id\":\"task name\",\"description\":\"new text\"}; \
{\"action\":\"complete\",\"id\":\"task name\"}; or {\"action\":\"list\"}.";

#[derive(Debug, PartialEq)]
struct ContinuityInvocation {
    action: String,
    arguments: serde_json::Map<String, serde_json::Value>,
}

/// Accept the advertised schema and a small, read-safe compatibility surface
/// for calls emitted by the small local models. Missing actions never infer a
/// mutation: `id` alone means show, and `list: "parent"` means children.
fn normalize_continuity_arguments(raw: &serde_json::Value) -> Result<ContinuityInvocation, String> {
    let Some(raw) = raw.as_object() else {
        return Err(format!(
            "Error: continuity arguments must be an object. {CONTINUITY_TOOL_USAGE}"
        ));
    };
    let mut arguments = raw.clone();

    // CLI-shaped tool calls use {command, arguments:{...}}. Flatten the nested
    // object first, without allowing it to overwrite explicit top-level keys.
    if let Some(nested) = raw.get("arguments").and_then(|value| value.as_object()) {
        for (key, value) in nested {
            arguments
                .entry(key.clone())
                .or_insert_with(|| value.clone());
        }
    }

    let explicit_action = arguments
        .get("action")
        .and_then(|value| value.as_str())
        .or_else(|| arguments.get("command").and_then(|value| value.as_str()))
        .map(str::to_lowercase);
    let action = if let Some(action) = explicit_action {
        action
    } else if let Some(value) = arguments.get("list").cloned() {
        if let Some(parent) = value.as_str().filter(|value| !value.trim().is_empty()) {
            arguments
                .entry("id".to_string())
                .or_insert_with(|| serde_json::Value::String(parent.to_string()));
            "children".to_string()
        } else {
            "list".to_string()
        }
    } else if arguments.contains_key("id") {
        "show".to_string()
    } else {
        return Err(format!(
            "Error: missing required continuity 'action'. {CONTINUITY_TOOL_USAGE}"
        ));
    };

    // Models often use `name` for a task being read or completed. `name`
    // remains distinct for add, where it names the new task.
    if matches!(action.as_str(), "show" | "children" | "complete" | "share")
        && !arguments.contains_key("id")
        && let Some(name) = arguments.get("name").cloned()
    {
        arguments.insert("id".to_string(), name);
    }
    if action == "add"
        && !arguments.contains_key("name")
        && let Some(id) = arguments.get("id").cloned()
    {
        arguments.insert("name".to_string(), id);
    }

    Ok(ContinuityInvocation { action, arguments })
}

fn continuity_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "continuity".to_string(),
            description: "Structured access to the continuity task tracker; this is NOT a shell or CLI. Always pass `action`. Examples: {\"action\":\"show\",\"id\":\"task name\"}, {\"action\":\"children\",\"id\":\"parent name\"}, {\"action\":\"add\",\"name\":\"new task\",\"description\":\"details\",\"parent\":\"parent name\"}, {\"action\":\"complete\",\"id\":\"task name\"}.\n\nReading: help (this usage), list (every open task), today, deadlines, status, done, show (one task and description), children (direct subtasks). `id` accepts a UUID or a unique name substring. Lists and children give `[x] <uuid> <name>` per task, so an id needs no second call; show adds the description.\n\nWriting: add, update, complete, share. update takes `id` and only the fields to change -- {\"action\":\"update\",\"id\":\"task name\",\"description\":\"what was found\"} -- and leaves the rest alone; it cannot move a task between parents. Start with show or children before mutating tasks.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["help", "list", "today", "deadlines", "status", "show", "children", "done", "add", "update", "complete", "share"],
                        "description": "Required operation. Use show/children with id; add with name; update with id and the fields to change; complete with id."
                    },
                    "id": {
                        "type": "string",
                        "description": "Task UUID or name substring (for show, update, complete, children)"
                    },
                    "name": {
                        "type": "string",
                        "description": "Task name (for add, or the new name for update)"
                    },
                    "parent": {
                        "type": "string",
                        "description": "Parent task UUID or name (for add)"
                    },
                    "description": {
                        "type": "string",
                        "description": "Task description (for add, or the new description for update)"
                    },
                    "importance": {
                        "type": "string",
                        "description": "Importance (for update): one of vital, recurring, structural, desire, noise."
                    },
                    "deadline": {
                        "type": "string",
                        "description": "Hard deadline (for update), RFC3339 e.g. 2026-10-31T18:00:00Z."
                    },
                    "login": {
                        "type": "string",
                        "description": "Account to share with (for share). Omit to list who already has access."
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Extend the share to every descendant task (for share). Default false."
                    }
                },
                "required": ["action"]
            }),
        },
    }
}

async fn execute_continuity(tc: &ToolCall) -> (String, i32) {
    let api_base = api_base();
    let client = client();

    let invocation = match normalize_continuity_arguments(&tc.function.arguments) {
        Ok(invocation) => invocation,
        Err(error) => return (error, -1),
    };
    let action = invocation.action.as_str();
    let arguments = &invocation.arguments;
    // A result on its way to /alex is not on its way into the conversation, so
    // the context budget does not apply to it. Truncating before the
    // redirection would write a truncated file and defeat the whole point.
    let redirected = matches!(
        crate::redirect::target("continuity", &tc.function.arguments),
        Some(Ok(_))
    );
    let budget_for = |max: usize| if redirected { None } else { Some(max) };

    match action {
        "help" => (CONTINUITY_TOOL_USAGE.to_string(), 0),
        "show" => {
            let id_raw = arguments.get("id").and_then(|v| v.as_str()).unwrap_or("");
            if id_raw.is_empty() {
                return ("Error: 'id' is required for show".to_string(), -1);
            }
            let uuid = match resolve_continuity_id(&client, &api_base, id_raw).await {
                Ok(u) => u,
                Err(e) => return (e, -1),
            };
            let url = format!("{api_base}/tasks/{uuid}");
            match client.get(&url).send().await {
                Ok(resp) if resp.status().is_success() => {
                    match resp.json::<Task>().await {
                        Ok(task) => {
                            let mut out = format!(
                                "Name: {}\nID: {}\nStatus: {}\n",
                                task.name.as_deref().unwrap_or("?"),
                                task.id.as_deref().unwrap_or("?"),
                                if task.complete { "complete" } else { "open" },
                            );
                            if let Some(desc) = &task.description
                                && !desc.is_empty()
                            {
                                out.push_str(&format!("Description: {desc}\n"));
                            }
                            // Fetch children
                            let children_url = format!("{api_base}/tasks/{uuid}/children");
                            if let Ok(cr) = client.get(&children_url).send().await
                                && let Ok(children) = cr.json::<Vec<Task>>().await
                                && !children.is_empty()
                            {
                                out.push_str("Children:\n");
                                for c in &children {
                                    out.push_str(&format!(
                                        "  [{}] {}\n",
                                        if c.complete { "x" } else { " " },
                                        c.name.as_deref().unwrap_or("?"),
                                    ));
                                }
                            }
                            (out, 0)
                        }
                        Err(e) => (format!("Error parsing response: {e}"), -1),
                    }
                }
                Ok(resp) => (format!("Task not found: {}", resp.status()), -1),
                Err(e) => (format!("Error contacting continuity API: {e}"), -1),
            }
        }
        "add" => {
            let name = arguments.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if name.is_empty() {
                return ("Error: 'name' is required for add".to_string(), -1);
            }
            let parent_raw = arguments
                .get("parent")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let parent_uuid = if parent_raw.is_empty() {
                None
            } else {
                match resolve_continuity_id(&client, &api_base, parent_raw).await {
                    Ok(u) => Some(u),
                    Err(e) => return (e, -1),
                }
            };
            let description = arguments
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("");

            let mut body = serde_json::json!({ "name": name });
            if let Some(p) = &parent_uuid {
                body["parent"] = serde_json::json!(p);
            }
            if !description.is_empty() {
                body["description"] = serde_json::json!(description);
            }

            let url = format!("{api_base}/tasks");
            match client.post(&url).json(&body).send().await {
                Ok(resp) if resp.status().is_success() => match resp.json::<Task>().await {
                    Ok(task) => (
                        format!(
                            "Created: {}\t{}",
                            task.id.as_deref().unwrap_or("?"),
                            task.name.as_deref().unwrap_or("?")
                        ),
                        0,
                    ),
                    Err(e) => (format!("Error parsing response: {e}"), -1),
                },
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    (format!("Error creating task: {status} {body}"), -1)
                }
                Err(e) => (format!("Error contacting continuity API: {e}"), -1),
            }
        }
        // `parent` is deliberately not accepted here, although the API takes
        // it: on continuity's PATCH it REPLACES the whole parent set, so one
        // call detaches a task from the container it was filed under and the
        // planner silently reorders. Adding a link is a different endpoint
        // (`/tasks/:id/parents`), and an agent that needs one can say so.
        "update" => {
            let id_raw = arguments.get("id").and_then(|v| v.as_str()).unwrap_or("");
            if id_raw.is_empty() {
                return ("Error: 'id' is required for update".to_string(), -1);
            }
            let mut body = serde_json::Map::new();
            for field in ["name", "description", "importance", "deadline"] {
                if let Some(value) = arguments.get(field).and_then(|v| v.as_str())
                    && !value.trim().is_empty()
                {
                    body.insert(field.to_string(), serde_json::json!(value));
                }
            }
            // An empty PATCH succeeds against the API and changes nothing,
            // which reads to the agent as a done task. Refuse instead, and
            // name the fields -- a model that passed `parent` lands here.
            if body.is_empty() {
                return (
                    "Error: update needs at least one of name, description, importance, deadline."
                        .to_string(),
                    -1,
                );
            }
            let uuid = match resolve_continuity_id(&client, &api_base, id_raw).await {
                Ok(u) => u,
                Err(e) => return (e, -1),
            };
            let url = format!("{api_base}/tasks/{uuid}");
            match client.patch(&url).json(&body).send().await {
                Ok(resp) if resp.status().is_success() => (
                    format!(
                        "Updated {uuid}: {}.",
                        body.keys().cloned().collect::<Vec<_>>().join(", ")
                    ),
                    0,
                ),
                Ok(resp) => {
                    let status = resp.status();
                    let detail = resp.text().await.unwrap_or_default();
                    (format!("Error updating task: {status} {detail}"), -1)
                }
                Err(e) => (format!("Error contacting continuity API: {e}"), -1),
            }
        }
        "complete" => {
            let id_raw = arguments.get("id").and_then(|v| v.as_str()).unwrap_or("");
            if id_raw.is_empty() {
                return ("Error: 'id' is required for complete".to_string(), -1);
            }
            let uuid = match resolve_continuity_id(&client, &api_base, id_raw).await {
                Ok(u) => u,
                Err(e) => return (e, -1),
            };
            let url = format!("{api_base}/tasks/{uuid}/complete");
            match client.post(&url).send().await {
                Ok(resp) if resp.status().is_success() => ("Task marked complete.".to_string(), 0),
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    (format!("Error completing task: {status} {body}"), -1)
                }
                Err(e) => (format!("Error contacting continuity API: {e}"), -1),
            }
        }
        "done" => {
            let url = format!("{api_base}/tasks/done?days=7");
            match client.get(&url).send().await {
                Ok(resp) if resp.status().is_success() => match resp.json::<Vec<Task>>().await {
                    Ok(tasks) => {
                        if tasks.is_empty() {
                            return ("No recently completed tasks.".to_string(), 0);
                        }
                        let mut out = String::new();
                        for t in &tasks {
                            let name = t.name.as_deref().unwrap_or("?");
                            if out.len() + name.len() + 1 > 1000 {
                                out.push_str("... (truncated)");
                                break;
                            }
                            out.push_str(name);
                            out.push('\n');
                        }
                        (out, 0)
                    }
                    Err(e) => (format!("Error parsing response: {e}"), -1),
                },
                Ok(resp) => (format!("Continuity API error: {}", resp.status()), -1),
                Err(e) => (format!("Error contacting continuity API: {e}"), -1),
            }
        }
        "children" => {
            let id_raw = arguments.get("id").and_then(|v| v.as_str()).unwrap_or("");
            if id_raw.is_empty() {
                return ("Error: 'id' is required for children".to_string(), -1);
            }
            let uuid = match resolve_continuity_id(&client, &api_base, id_raw).await {
                Ok(u) => u,
                Err(e) => return (e, -1),
            };
            let url = format!("{api_base}/tasks/{uuid}/children");
            match client.get(&url).send().await {
                Ok(resp) if resp.status().is_success() => match resp.json::<Vec<Task>>().await {
                    Ok(tasks) => render_continuity_tasks(
                        &tasks,
                        "No children found.",
                        budget_for(CONTINUITY_CHILDREN_BUDGET),
                    ),
                    Err(e) => (format!("Error parsing response: {e}"), -1),
                },
                Ok(resp) => (format!("Task not found: {}", resp.status()), -1),
                Err(e) => (format!("Error contacting continuity API: {e}"), -1),
            }
        }
        "list" => {
            continuity_list(
                &client,
                &format!("{api_base}/tasks"),
                "No open tasks.",
                budget_for(CONTINUITY_LIST_BUDGET),
            )
            .await
        }
        "today" => {
            continuity_list(
                &client,
                &format!("{api_base}/tasks/today"),
                "Nothing planned for today.",
                budget_for(CONTINUITY_LIST_BUDGET),
            )
            .await
        }
        "deadlines" => {
            continuity_list(
                &client,
                &format!("{api_base}/deadlines"),
                "No task carries a deadline.",
                budget_for(CONTINUITY_LIST_BUDGET),
            )
            .await
        }
        "status" => {
            let url = format!("{api_base}/status");
            match client.get(&url).send().await {
                Ok(resp) if resp.status().is_success() => match resp.text().await {
                    Ok(body) => (truncate_str(&body, 1800).to_string(), 0),
                    Err(e) => (format!("Error reading response: {e}"), -1),
                },
                Ok(resp) => (format!("Continuity API error: {}", resp.status()), -1),
                Err(e) => (format!("Error contacting continuity API: {e}"), -1),
            }
        }
        "share" => {
            let id_raw = arguments.get("id").and_then(|v| v.as_str()).unwrap_or("");
            if id_raw.is_empty() {
                return ("Error: 'id' is required for share".to_string(), -1);
            }
            let login = arguments
                .get("login")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let uuid = match resolve_continuity_id(&client, &api_base, id_raw).await {
                Ok(u) => u,
                Err(e) => return (e, -1),
            };
            let url = format!("{api_base}/tasks/{uuid}/shares");

            // No `login` lists who it is shared with rather than sharing with
            // nobody, which is what the CLI does and the only reading that
            // cannot destroy anything by accident.
            if login.is_empty() {
                return match client.get(&url).send().await {
                    Ok(resp) if resp.status().is_success() => match resp.text().await {
                        Ok(body) => (truncate_str(&body, 1200).to_string(), 0),
                        Err(e) => (format!("Error reading response: {e}"), -1),
                    },
                    Ok(resp) => (format!("Continuity API error: {}", resp.status()), -1),
                    Err(e) => (format!("Error contacting continuity API: {e}"), -1),
                };
            }

            let recursive = arguments
                .get("recursive")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            match client
                .post(&url)
                .json(&serde_json::json!({ "login": login, "recursive": recursive }))
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => (
                    format!(
                        "Shared with {login}{}.",
                        if recursive {
                            ", and every descendant"
                        } else {
                            ""
                        }
                    ),
                    0,
                ),
                // An unknown account is a 404 naming it, which is worth
                // passing through verbatim: the agent can correct a typo, and
                // a silent no-op would look like success.
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    (
                        format!(
                            "Continuity API error {status}: {}",
                            truncate_str(&body, 300)
                        ),
                        -1,
                    )
                }
                Err(e) => (format!("Error contacting continuity API: {e}"), -1),
            }
        }
        _ => (
            format!("Error: unknown continuity action '{action}'. {CONTINUITY_TOOL_USAGE}"),
            -1,
        ),
    }
}

pub struct Continuity;

impl crate::Tool for Continuity {
    fn name(&self) -> &'static str {
        "continuity"
    }
    fn definition(&self) -> Tool {
        continuity_tool()
    }
    fn label(&self, args: &serde_json::Value) -> String {
        format!("continuity {}", crate::arg(args, "action"))
    }
    fn signature(&self, args: &serde_json::Value) -> String {
        let id = args
            .get("id")
            .and_then(|value| value.as_str())
            .or_else(|| args.get("name").and_then(|value| value.as_str()))
            .unwrap_or("");
        format!("continuity:{}:{id}", crate::arg(args, "action"))
    }
    fn execute<'a>(&'a self, call: &'a ToolCall) -> crate::Running<'a> {
        Box::pin(execute_continuity(call))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuity_normalizes_the_invalid_forms_seen_in_the_moulinette() {
        let show = normalize_continuity_arguments(&serde_json::json!({"id": "Alex"})).unwrap();
        assert_eq!(show.action, "show");
        assert_eq!(show.arguments["id"], "Alex");

        let children =
            normalize_continuity_arguments(&serde_json::json!({"list": "Alex"})).unwrap();
        assert_eq!(children.action, "children");
        assert_eq!(children.arguments["id"], "Alex");

        let add = normalize_continuity_arguments(&serde_json::json!({
            "command": "add",
            "arguments": {"name": "task", "description": "details", "parent": "Alex"}
        }))
        .unwrap();
        assert_eq!(add.action, "add");
        assert_eq!(add.arguments["name"], "task");
        assert_eq!(add.arguments["description"], "details");
        assert_eq!(add.arguments["parent"], "Alex");

        let add_with_id = normalize_continuity_arguments(
            &serde_json::json!({"action": "add", "id": "task", "parent": "Alex"}),
        )
        .unwrap();
        assert_eq!(add_with_id.arguments["name"], "task");

        let complete = normalize_continuity_arguments(&serde_json::json!({
            "command": "complete",
            "arguments": {"name": "task"}
        }))
        .unwrap();
        assert_eq!(complete.action, "complete");
        assert_eq!(complete.arguments["id"], "task");
    }

    #[test]
    fn continuity_missing_action_never_infers_a_mutation() {
        let inferred = [
            serde_json::json!({"id": "task"}),
            serde_json::json!({"list": "parent"}),
            serde_json::json!({"list": true}),
        ]
        .map(|arguments| normalize_continuity_arguments(&arguments).unwrap().action);
        assert_eq!(inferred, ["show", "children", "list"]);

        let error =
            normalize_continuity_arguments(&serde_json::json!({"name": "task"})).unwrap_err();
        assert!(error.contains("missing required continuity 'action'"));
        assert!(error.contains(r#"{"action":"add""#));
    }

    #[test]
    fn continuity_schema_names_the_structured_contract() {
        let tool = continuity_tool();
        assert_eq!(
            tool.function.parameters["required"],
            serde_json::json!(["action"])
        );
        let actions = tool.function.parameters["properties"]["action"]["enum"]
            .as_array()
            .unwrap();
        assert!(actions.contains(&serde_json::json!("help")));
        assert!(
            tool.function
                .description
                .to_lowercase()
                .contains("not a shell or cli")
        );
        assert!(tool.function.description.contains(r#"{"action":"show""#));
    }

    /// `continuity update` is the user's third-most-used subcommand -- 640 calls
    /// across 146 Claude Code transcripts, 2026-08-22 to 2026-10-10 -- and the
    /// tool's enum did not have it, so the one thing an agent could not do to a
    /// task it had created was correct it.
    ///
    /// `parent` stays out on purpose, and the test pins that: continuity's
    /// PATCH replaces the whole parent set, so exposing it would let a model
    /// detach a task from the tree with a call that looks like an edit.
    #[test]
    fn continuity_can_update_a_task_but_not_reparent_it() {
        let tool = continuity_tool();
        let actions = tool.function.parameters["properties"]["action"]["enum"]
            .as_array()
            .unwrap();
        assert!(
            actions.contains(&serde_json::json!("update")),
            "update is missing from the enum: {actions:?}"
        );
        let properties = tool.function.parameters["properties"].as_object().unwrap();
        for field in ["id", "name", "description", "importance", "deadline"] {
            assert!(properties.contains_key(field), "{field} is not a parameter");
        }
        assert!(
            tool.function
                .description
                .contains("cannot move a task between parents"),
            "the description must say reparenting is out: {}",
            tool.function.description
        );
    }

    /// The importance vocabulary is continuity's, not one I invented.
    ///
    /// `continuity add --help` says: vital, recurring, structural, desire,
    /// noise. The first version of this schema offered "trivial, normal,
    /// structural, critical" -- three of which do not exist. A model following
    /// it would send a value the API rejects, and the tool would look broken.
    /// Checked against the CLI on 2026-10-11, after `--importance critical`
    /// made the real `continuity` binary panic.
    #[test]
    fn the_importance_values_are_the_ones_continuity_accepts() {
        let described =
            continuity_tool().function.parameters["properties"]["importance"]["description"]
                .as_str()
                .unwrap()
                .to_string();
        for real in ["vital", "recurring", "structural", "desire", "noise"] {
            assert!(described.contains(real), "{real} missing from {described}");
        }
        for invented in ["trivial", "normal", "critical"] {
            assert!(
                !described.contains(invented),
                "{invented} is not a continuity importance: {described}"
            );
        }
    }

    /// An update with nothing to set must fail. The API accepts an empty PATCH
    /// with a 200, which would read back to the agent as a task it had just
    /// edited -- the one failure mode a check cannot catch.
    #[tokio::test]
    async fn an_update_with_no_field_to_change_is_refused() {
        let call = ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "continuity".to_string(),
                arguments: serde_json::json!({"action": "update", "id": "some task"}),
            },
        };
        let (output, exit_code) = execute_continuity(&call).await;
        assert_eq!(exit_code, -1, "{output}");
        assert!(output.contains("at least one of"), "{output}");
    }

    fn ctask(id: &str, name: &str) -> Task {
        Task {
            id: Some(id.to_string()),
            name: Some(name.to_string()),
            description: None,
            parent: None,
            complete: false,
            completed_at: None,
        }
    }

    #[test]
    fn an_exact_name_wins_over_the_tasks_it_prefixes() {
        let tasks = vec![ctask("u-alex", "Alex"), ctask("u-robot", "AlexRobot")];

        // "Alex" is a task's whole name: it designates that task, full stop.
        let m = resolve_task_matches(&tasks, "Alex");
        assert_eq!(
            m.len(),
            1,
            "{:?}",
            m.iter().map(|t| &t.name).collect::<Vec<_>>()
        );
        assert_eq!(m[0].id.as_deref(), Some("u-alex"));

        // Case and surrounding space do not change that.
        assert_eq!(
            resolve_task_matches(&tasks, "  alex ")[0].id.as_deref(),
            Some("u-alex")
        );

        // A prefix that is nobody's whole name stays ambiguous — that is the
        // case the message is written for.
        assert_eq!(resolve_task_matches(&tasks, "Ale").len(), 2);

        // And a substring that only one carries still resolves.
        assert_eq!(
            resolve_task_matches(&tasks, "Robot")[0].id.as_deref(),
            Some("u-robot")
        );
    }

    #[test]
    fn two_tasks_sharing_one_exact_name_are_still_ambiguous() {
        // Three "Recap generator" rows exist in the real tree, created by the
        // exercise itself. An exact match must not silently pick the first.
        let tasks = vec![
            ctask("u-1", "Recap generator"),
            ctask("u-2", "Recap generator"),
        ];
        assert_eq!(resolve_task_matches(&tasks, "Recap generator").len(), 2);
    }
}

#[cfg(test)]
mod render_tests {
    use super::{Task, render_continuity_tasks};

    fn task(id: &str, name: &str, complete: bool) -> Task {
        Task {
            id: Some(id.to_string()),
            name: Some(name.to_string()),
            description: None,
            parent: None,
            complete,
            completed_at: None,
        }
    }

    /// The id is on the line, so an id never costs a second call.
    ///
    /// It used to be dropped, and the tool's own description told the model to
    /// call `show` on every name to recover it: 182 calls under `Alex` against
    /// a `max_tool_calls` of 60.
    #[test]
    fn a_listed_task_carries_its_uuid_and_its_state() {
        let tasks = vec![
            task("620af5b4-533b-4941-9ef5-bb7b8a4e3eb4", "Done thing", true),
            task("fea3ffe6-08da-4f15-8345-1e904b7e1367", "Open thing", false),
        ];
        let (out, code) = render_continuity_tasks(&tasks, "none", Some(4_000));
        assert_eq!(code, 0);
        assert_eq!(
            out,
            "[x] 620af5b4-533b-4941-9ef5-bb7b8a4e3eb4\tDone thing\n\
             [ ] fea3ffe6-08da-4f15-8345-1e904b7e1367\tOpen thing\n"
        );
    }

    /// What is left out is counted and its way out is named. `... (truncated)`
    /// said neither how many were missing nor how to reach them, so half a tree
    /// was refused in silence and the turn could not know it.
    #[test]
    fn what_does_not_fit_is_counted_not_elided() {
        let tasks: Vec<_> = (0..40)
            .map(|i| {
                task(
                    &format!("{i:08}-0000-0000-0000-000000000000"),
                    "task",
                    false,
                )
            })
            .collect();
        let (out, _) = render_continuity_tasks(&tasks, "none", Some(500));
        assert!(!out.contains("(truncated)"), "{out}");
        assert!(out.contains("more of 40 not shown"), "{out}");
        assert!(out.contains("output=/scratch/"), "{out}");
    }

    /// A result on its way to a file is not on its way into the conversation,
    /// so the context budget must not cut it. Truncating before the
    /// redirection would write a truncated file.
    #[test]
    fn a_redirected_list_is_never_cut() {
        let tasks: Vec<_> = (0..400)
            .map(|i| {
                task(
                    &format!("{i:08}-0000-0000-0000-000000000000"),
                    "task",
                    false,
                )
            })
            .collect();
        let (out, _) = render_continuity_tasks(&tasks, "none", None);
        assert_eq!(out.lines().count(), 400);
        assert!(!out.contains("not shown"), "{out}");
    }
}
