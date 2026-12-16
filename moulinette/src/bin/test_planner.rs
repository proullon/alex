//! Tests recursive plan decomposition: generates plans from complex prompts,
//! classifies each step, and recursively decomposes steps classified as complex.
//!
//! Usage:
//!   cargo run -p moulinette --bin test_planner
//!   cargo run -p moulinette --bin test_planner -- --model qwen3.5:9b --max-depth 3

use anyhow::{Context, Result};
use clap::Parser;
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

#[derive(Parser)]
#[command(name = "test_planner")]
struct Cli {
    /// Ollama base URL
    #[arg(long, default_value = "http://127.0.0.1:11434")]
    ollama_url: String,

    /// Model to use for plan generation and classification
    #[arg(long, default_value = "qwen3.5:9b")]
    model: String,

    /// Maximum recursion depth for plan decomposition
    #[arg(long, default_value = "3")]
    max_depth: u32,

    /// Directory containing exercise TOML files and AGENT_*.md model files
    #[arg(long, default_value = "moulinette/exercises")]
    exercises_dir: PathBuf,

    /// Only run exercises with difficulty >= this value (planner tests need complex tasks)
    #[arg(long, default_value = "3")]
    min_difficulty: u32,

    /// Run only these exercise numbers (e.g. --ex 6 7 18 20). Overrides min-difficulty.
    #[arg(long = "ex", num_args = 1..)]
    exercises: Vec<u32>,
}

// --- Exercise TOML types ---

#[derive(Debug, Deserialize)]
struct ExerciseFile {
    model_file: Option<String>,
    exercise: ExerciseMeta,
    task: TaskDef,
}

#[derive(Debug, Deserialize)]
struct ExerciseMeta {
    #[allow(dead_code)]
    id: String,
    name: String,
    difficulty: u32,
    #[allow(dead_code)]
    timeout_secs: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct TaskDef {
    prompt: Option<String>,
    prompts: Option<Vec<String>>,
}

struct ExercisePrompt {
    name: String,
    prompt: String,
    model_file: Option<String>,
}

fn load_exercises(
    dir: &std::path::Path,
    min_difficulty: u32,
    filter: &[u32],
) -> Result<Vec<ExercisePrompt>> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "toml"))
        .collect();
    entries.sort_by_key(|e| e.file_name());

    let mut prompts = Vec::new();
    for entry in entries {
        let path = entry.path();
        let fname = path.file_stem().unwrap_or_default().to_string_lossy();

        // If filter is set, match by leading number (e.g. "06_python_unittest" -> 6)
        if !filter.is_empty() {
            let num: u32 = fname.split('_').next().unwrap_or("0").parse().unwrap_or(0);
            if !filter.contains(&num) {
                continue;
            }
        }

        let content = std::fs::read_to_string(&path)?;
        let ex: ExerciseFile =
            toml::from_str(&content).with_context(|| format!("parsing {}", path.display()))?;

        if filter.is_empty() && ex.exercise.difficulty < min_difficulty {
            continue;
        }

        // Use first prompt from prompts array, or single prompt field
        let prompt = if let Some(ref p) = ex.task.prompt {
            p.clone()
        } else if let Some(ref ps) = ex.task.prompts {
            ps.first().cloned().unwrap_or_default()
        } else {
            continue;
        };

        if prompt.is_empty() {
            continue;
        }

        prompts.push(ExercisePrompt {
            name: ex.exercise.name,
            prompt,
            model_file: ex.model_file,
        });
    }
    Ok(prompts)
}

// --- Plan JSON types ---

#[derive(Debug, Deserialize)]
struct Plan {
    #[allow(dead_code)]
    schema_version: u32,
    steps: Vec<Step>,
}

#[derive(Debug, Deserialize)]
struct Step {
    #[allow(dead_code)]
    id: u32,
    title: String,
    prompt: String,
    #[serde(default)]
    #[allow(dead_code)]
    read_targets: Vec<String>,
    #[allow(dead_code)]
    targets: Vec<String>,
    check: String,
}

// --- Planner system prompt (synced with alexd JSON_PLANNER_PROMPT) ---

const PLANNER_PROMPT: &str = r#"You are a task planner. Break the task into 3 to 6 self-contained steps as STRICT JSON (no markdown). Each step is a complete read-modify-check cycle: the agent reads context, makes changes, and the check verifies the result. Never put reading and modifying in separate steps.

Example output:
{"schema_version":1,"steps":[
  {"id":1,"title":"Initialize workspace and library crate","prompt":"Create a Rust workspace at /workspace/myapp with a library crate 'parser' (cargo init --lib). Add a parse_csv() function that reads CSV from stdin and returns Vec<Vec<String>>","read_targets":[],"targets":["/workspace/myapp/Cargo.toml","/workspace/myapp/parser/Cargo.toml","/workspace/myapp/parser/src/lib.rs"],"check":"cargo build --manifest-path /workspace/myapp/Cargo.toml"},
  {"id":2,"title":"Implement JSON output module","prompt":"In /workspace/myapp/parser/src/lib.rs, add a to_json() function that converts Vec<Vec<String>> to JSON string. Add unit tests for to_json","read_targets":["/workspace/myapp/parser/src/lib.rs"],"targets":["/workspace/myapp/parser/src/lib.rs"],"check":"cargo test --manifest-path /workspace/myapp/Cargo.toml"},
  {"id":3,"title":"Add CLI binary crate","prompt":"Add a binary crate 'cli' to the workspace that depends on 'parser'. It calls parse_csv() then to_json() and prints to stdout","read_targets":["/workspace/myapp/parser/src/lib.rs"],"targets":["/workspace/myapp/Cargo.toml","/workspace/myapp/cli/Cargo.toml","/workspace/myapp/cli/src/main.rs"],"check":"cargo run -p cli --manifest-path /workspace/myapp/Cargo.toml < /dev/null"}
]}

Fields:
- prompt: Logical goal of the step. The executor only sees this prompt — it cannot see the original task. Rewrite all necessary context: absolute paths, filenames, function signatures, expected values, constraints from the original task. Be explicit and self-contained.
- read_targets: files to pre-load for context (existing code to extend). Empty array if none.
- targets: files this step may create/modify.
- check: Read-only shell command that exits 0 only on success. Must be idempotent and side-effect-free (no writes, no state changes). Use the tool's own exit code (`cargo build`, `pytest`, `test -s file`). Never pipe through head/grep/wc/echo — they mask exit codes. Never use `|| true`. Never include `continuity` commands.

Rules:
- Absolute paths only (/workspace/...).
- Always produce at least 2 steps. A single step means the task was not properly decomposed. When the task mentions N distinct functions, modules, or components, produce one step per unit.
- Each step must be self-contained: read context, make changes, check passes. Never split reading and modifying into separate steps.
- Decompose by logical unit, not by action type. Each step should fully complete one unit (e.g. "implement function X and its tests", "add tests for Y") rather than one phase across all units (e.g. "create all files" then "write all logic" then "run tests").
- No pure diagnostic or verification-only steps. Every step must produce new code or artifacts. The check field already verifies the result — do not create a separate step just to "verify" or "validate".
- Only keys: schema_version, steps, id, title, prompt, read_targets, targets, check."#;

// --- Classifier system prompt (adapted from alexd needs_planner) ---

const CLASSIFIER_SYSTEM: &str = "You are a binary classifier. Given a coding agent task step, \
     answer YES if ANY of these apply:\n\
     - The step requires creating 3+ files that must work together\n\
     - The step involves a build/test cycle (cargo build, cargo test, pytest, etc.)\n\
     - The step has multiple sub-components that must integrate\n\
     - The step requires both code and configuration that must be consistent\n\
     Answer NO for: single file creation, running one command, small edits, \
     writing documentation, creating config files, simple scaffolding.\n\
     Answer with ONLY the word YES or NO.";

// --- Validation ---

#[derive(Debug)]
enum ValidationError {
    InvalidJson(String),
    SchemaError(String),
    BadSchemaVersion(u32),
    BadStepCount(usize),
    EmptyField { step: u32, field: &'static str },
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ValidationError::InvalidJson(e) => write!(f, "invalid JSON: {e}"),
            ValidationError::SchemaError(e) => write!(f, "schema error: {e}"),
            ValidationError::BadSchemaVersion(v) => {
                write!(f, "schema_version {v}, expected 1")
            }
            ValidationError::BadStepCount(n) => {
                write!(f, "steps count {n} not in range [1, 10)")
            }
            ValidationError::EmptyField { step, field } => {
                write!(f, "step {step}: empty {field} field")
            }
        }
    }
}

/// Strip markdown code fences if present (```json ... ```)
fn strip_markdown_fences(s: &str) -> &str {
    let trimmed = s.trim();
    if let Some(rest) = trimmed.strip_prefix("```json") {
        rest.strip_suffix("```").unwrap_or(rest).trim()
    } else if let Some(rest) = trimmed.strip_prefix("```") {
        let rest = if let Some(pos) = rest.find('\n') {
            &rest[pos + 1..]
        } else {
            rest
        };
        let rest = rest.trim_end();
        rest.strip_suffix("```").unwrap_or(rest)
    } else {
        trimmed
    }
}

fn validate_plan(raw: &str) -> (Option<Plan>, Vec<ValidationError>) {
    let mut errors = Vec::new();
    let content = strip_markdown_fences(raw);

    let json_value: serde_json::Value = match serde_json::from_str(content) {
        Ok(v) => v,
        Err(e) => {
            errors.push(ValidationError::InvalidJson(e.to_string()));
            return (None, errors);
        }
    };

    let plan: Plan = match serde_json::from_value(json_value) {
        Ok(p) => p,
        Err(e) => {
            errors.push(ValidationError::SchemaError(e.to_string()));
            return (None, errors);
        }
    };

    if plan.schema_version != 1 {
        errors.push(ValidationError::BadSchemaVersion(plan.schema_version));
    }

    if plan.steps.is_empty() || plan.steps.len() >= 10 {
        errors.push(ValidationError::BadStepCount(plan.steps.len()));
    }

    for step in &plan.steps {
        if step.title.trim().is_empty() {
            errors.push(ValidationError::EmptyField {
                step: step.id,
                field: "title",
            });
        }
        if step.prompt.trim().is_empty() {
            errors.push(ValidationError::EmptyField {
                step: step.id,
                field: "prompt",
            });
        }
        if step.check.trim().is_empty() {
            errors.push(ValidationError::EmptyField {
                step: step.id,
                field: "check",
            });
        }
    }

    (Some(plan), errors)
}

// --- Tree data structure ---

struct PlanNode {
    title: String,
    #[allow(dead_code)]
    prompt: String,
    check: String,
    classified_yes: bool,
    children: Vec<PlanNode>,
}

struct DecompStats {
    planner_calls: AtomicU32,
    classifier_calls: AtomicU32,
}

impl DecompStats {
    fn new() -> Self {
        Self {
            planner_calls: AtomicU32::new(0),
            classifier_calls: AtomicU32::new(0),
        }
    }
}

// --- LLM calls ---

async fn generate_plan(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    user_message: &str,
    model_context: Option<&str>,
    stats: &DecompStats,
) -> Result<String> {
    stats.planner_calls.fetch_add(1, Ordering::Relaxed);

    let system_prompt = match model_context {
        Some(ctx) if !ctx.is_empty() => {
            format!("{PLANNER_PROMPT}\n\n## Project Guidelines\n\n{ctx}")
        }
        _ => PLANNER_PROMPT.to_string(),
    };

    let body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        "stream": false,
        "options": {
            "num_ctx": 8192,
            "num_predict": 8192
        },
        "think": false
    });

    let resp = client
        .post(format!("{base_url}/api/chat"))
        .json(&body)
        .send()
        .await?;

    let status = resp.status();
    if !status.is_success() {
        let body_text = resp.text().await.unwrap_or_default();
        anyhow::bail!("Ollama returned HTTP {status}: {body_text}");
    }

    let json: serde_json::Value = resp.json().await?;
    let content = json["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_string();

    Ok(content)
}

async fn classify_step(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    step_prompt: &str,
    stats: &DecompStats,
) -> Result<bool> {
    stats.classifier_calls.fetch_add(1, Ordering::Relaxed);

    let messages = serde_json::json!([
        {"role": "system", "content": CLASSIFIER_SYSTEM},
        // Few-shot: simple tasks → NO
        {"role": "user", "content": "Write a Python script that prints hello world"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Create a Makefile with build and test targets"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Write a README.md documenting the project"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Create a Dockerfile that builds the project"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Initialize a Rust project with cargo init"},
        {"role": "assistant", "content": "NO"},
        // Complex multi-component tasks → YES
        {"role": "user", "content": "Implement an HTTP server with axum that has 3 endpoints, SQLite storage, and error handling"},
        {"role": "assistant", "content": "YES"},
        {"role": "user", "content": "Create a Rust library with modules in separate files, integration tests, and make cargo test pass"},
        {"role": "assistant", "content": "YES"},
        {"role": "user", "content": "Build a CLI with subcommands, config file parsing, and unit tests"},
        {"role": "assistant", "content": "YES"},
        {"role": "user", "content": "Implement JWT authentication middleware with token generation, validation, and refresh"},
        {"role": "assistant", "content": "YES"},
        // Actual step
        {"role": "user", "content": step_prompt}
    ]);

    let body = serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": false,
        "options": {
            "num_ctx": 4096,
            "num_predict": 32
        },
        "think": false
    });

    let resp = client
        .post(format!("{base_url}/api/chat"))
        .json(&body)
        .send()
        .await?;

    let status = resp.status();
    if !status.is_success() {
        let body_text = resp.text().await.unwrap_or_default();
        anyhow::bail!("Ollama classifier returned HTTP {status}: {body_text}");
    }

    let json: serde_json::Value = resp.json().await?;
    let content = json["message"]["content"]
        .as_str()
        .unwrap_or("NO")
        .trim()
        .to_uppercase();

    Ok(content.starts_with("YES"))
}

// --- Recursive decomposition ---

#[allow(clippy::too_many_arguments)]
fn decompose<'a>(
    client: &'a reqwest::Client,
    base_url: &'a str,
    model: &'a str,
    prompt: &'a str,
    model_context: Option<&'a str>,
    depth: u32,
    max_depth: u32,
    stats: &'a DecompStats,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Vec<PlanNode>>> + Send + 'a>> {
    Box::pin(async move {
        let raw = generate_plan(client, base_url, model, prompt, model_context, stats).await?;
        let (plan, errors) = validate_plan(&raw);

        let Some(plan) = plan else {
            let err_msg = errors
                .iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; ");
            eprintln!("    [depth {depth}] Plan validation failed: {err_msg}");
            return Ok(vec![]);
        };

        if !errors.is_empty() {
            for err in &errors {
                eprintln!("    [depth {depth}] Warning: {err}");
            }
        }

        let mut nodes = Vec::with_capacity(plan.steps.len());

        for step in plan.steps {
            let classified_yes = if depth < max_depth {
                classify_step(client, base_url, model, &step.prompt, stats)
                    .await
                    .unwrap_or(false)
            } else {
                false // At max depth, treat everything as leaf
            };

            let children = if classified_yes {
                decompose(
                    client,
                    base_url,
                    model,
                    &step.prompt,
                    model_context,
                    depth + 1,
                    max_depth,
                    stats,
                )
                .await
                .unwrap_or_default()
            } else {
                vec![]
            };

            nodes.push(PlanNode {
                title: step.title,
                prompt: step.prompt,
                check: step.check,
                classified_yes,
                children,
            });
        }

        Ok(nodes)
    }) // Box::pin
}

// --- Tree display ---

fn print_tree(nodes: &[PlanNode], prefix: &str, step_prefix: &str) {
    let count = nodes.len();
    for (i, node) in nodes.iter().enumerate() {
        let is_last = i + 1 == count;
        let connector = if is_last {
            "\u{2514}\u{2500}"
        } else {
            "\u{251c}\u{2500}"
        };
        let class_tag = if node.classified_yes {
            "YES \u{2192} decomposed"
        } else {
            "NO \u{2192} leaf"
        };
        let step_num = format!("{}{}", step_prefix, i + 1);

        println!(
            "{prefix}{connector} Step {step_num}: {} [{class_tag}]",
            node.title
        );

        let child_prefix = if is_last {
            format!("{prefix}   ")
        } else {
            format!("{prefix}\u{2502}  ")
        };

        // Show check for all nodes
        println!("{child_prefix}  check: {}", node.check);

        if !node.children.is_empty() {
            print_tree(&node.children, &child_prefix, &format!("{step_num}."));
        }
    }
}

fn count_nodes(nodes: &[PlanNode]) -> (u32, u32) {
    let mut total = 0u32;
    let mut leaves = 0u32;
    for node in nodes {
        total += 1;
        if node.children.is_empty() {
            leaves += 1;
        }
        let (sub_total, sub_leaves) = count_nodes(&node.children);
        total += sub_total;
        leaves += sub_leaves;
    }
    (total, leaves)
}

fn max_tree_depth(nodes: &[PlanNode], current: u32) -> u32 {
    let mut max = current;
    for node in nodes {
        if !node.children.is_empty() {
            let child_max = max_tree_depth(&node.children, current + 1);
            if child_max > max {
                max = child_max;
            }
        }
    }
    max
}

// --- Main ---

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let client = client::auth::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .context("building HTTP client")?;

    let exercises = load_exercises(&cli.exercises_dir, cli.min_difficulty, &cli.exercises)?;
    if exercises.is_empty() {
        anyhow::bail!(
            "No exercises with difficulty >= {} found in {}",
            cli.min_difficulty,
            cli.exercises_dir.display()
        );
    }

    println!(
        "Recursive plan decomposition test\n\
         Model: {}  Max depth: {}  Ollama: {}\n\
         Exercises: {} (difficulty >= {})\n",
        cli.model,
        cli.max_depth,
        cli.ollama_url,
        exercises.len(),
        cli.min_difficulty
    );

    let global_start = Instant::now();
    let mut total_nodes = 0u32;
    let mut total_leaves = 0u32;
    let mut total_planner_calls = 0u32;
    let mut total_classifier_calls = 0u32;

    for (i, ex) in exercises.iter().enumerate() {
        let stats = DecompStats::new();
        let t0 = Instant::now();

        println!("\n{}", "\u{2501}".repeat(70));
        println!("Task {}: {}", i + 1, ex.name);
        println!("{}", "\u{2501}".repeat(70));

        // Load model context from AGENT_*.md file if specified
        let model_context = ex.model_file.as_ref().and_then(|mf| {
            // model_file is relative (e.g. "./AGENT_RUST.md"), resolve from exercises dir
            let mf_clean = mf.strip_prefix("./").unwrap_or(mf);
            let path = cli.exercises_dir.join(mf_clean);
            match std::fs::read_to_string(&path) {
                Ok(content) => {
                    println!("  Model file: {mf_clean} ({} bytes)", content.len());
                    Some(content)
                }
                Err(e) => {
                    eprintln!("  Warning: could not load {}: {e}", path.display());
                    None
                }
            }
        });

        // Truncate prompt display
        let prompt_display = if ex.prompt.len() > 120 {
            format!("{}...", &ex.prompt[..117])
        } else {
            ex.prompt.clone()
        };
        println!("  {prompt_display}\n");

        let nodes = decompose(
            &client,
            &cli.ollama_url,
            &cli.model,
            &ex.prompt,
            model_context.as_deref(),
            0,
            cli.max_depth,
            &stats,
        )
        .await?;

        let elapsed = t0.elapsed();
        let planner_calls = stats.planner_calls.load(Ordering::Relaxed);
        let classifier_calls = stats.classifier_calls.load(Ordering::Relaxed);
        let (node_count, leaf_count) = count_nodes(&nodes);
        let depth_reached = max_tree_depth(&nodes, 0);

        // Print tree
        print_tree(&nodes, "", "");

        // Per-prompt stats
        let time_str = if elapsed.as_millis() >= 1000 {
            format!("{:.1}s", elapsed.as_secs_f64())
        } else {
            format!("{}ms", elapsed.as_millis())
        };
        println!(
            "\n  Nodes: {node_count}  Leaves: {leaf_count}  \
             Max depth: {depth_reached}  \
             LLM calls: {planner_calls} planner + {classifier_calls} classifier  \
             Time: {time_str}"
        );

        total_nodes += node_count;
        total_leaves += leaf_count;
        total_planner_calls += planner_calls;
        total_classifier_calls += classifier_calls;
    }

    // Global summary
    let total_elapsed = global_start.elapsed();
    println!("\n{}", "\u{2501}".repeat(70));
    println!("Summary");
    println!("{}", "\u{2501}".repeat(70));
    println!("  Exercises: {}", exercises.len());
    println!("  Total nodes: {total_nodes}  Total leaves: {total_leaves}");
    println!(
        "  Total LLM calls: {} ({total_planner_calls} planner + {total_classifier_calls} classifier)",
        total_planner_calls + total_classifier_calls
    );
    println!("  Total time: {:.1}s", total_elapsed.as_secs_f64());
    println!(
        "  Avg time/exercise: {:.1}s",
        total_elapsed.as_secs_f64() / exercises.len() as f64
    );

    Ok(())
}
