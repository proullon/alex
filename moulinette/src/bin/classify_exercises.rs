//! Runs the planner classifier against all moulinette exercise prompts and
//! compares predictions with actual planner triggers from the last run.
//!
//! Usage:
//!   cargo run -p moulinette --bin classify_exercises
//!   cargo run -p moulinette --bin classify_exercises -- --model llama3.2:1b

use anyhow::{Context, Result};
use clap::Parser;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(name = "classify_exercises")]
struct Cli {
    /// Ollama base URL
    #[arg(long, default_value = "http://127.0.0.1:11434")]
    ollama_url: String,

    /// Model to use for classification
    #[arg(long, default_value = "qwen3:8b")]
    model: String,

    /// Directory containing exercise TOML files
    #[arg(long, default_value = "moulinette/exercises")]
    exercises_dir: PathBuf,
}

// --- Minimal exercise types (mirroring exercise.rs) ---

#[derive(Debug, Deserialize)]
struct ExerciseFile {
    exercise: ExerciseMeta,
    task: Task,
}

#[derive(Debug, Deserialize)]
struct ExerciseMeta {
    name: String,
}

#[derive(Debug, Deserialize)]
struct Task {
    prompt: Option<String>,
    prompts: Option<Vec<String>>,
}

impl Task {
    fn first_prompt(&self) -> &str {
        if let Some(prompts) = &self.prompts {
            prompts.first().map(|s| s.as_str()).unwrap_or("")
        } else if let Some(prompt) = &self.prompt {
            prompt.as_str()
        } else {
            ""
        }
    }
}

fn load_exercises(dir: &Path) -> Result<Vec<ExerciseFile>> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading exercises dir: {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "toml"))
        .collect();
    entries.sort();
    entries
        .iter()
        .map(|p| {
            let content =
                std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            toml::from_str(&content).with_context(|| format!("parsing {}", p.display()))
        })
        .collect()
}

// --- Ground truth from moulinette-2026-03-02-12h10 ---

const PLANNER_TRIGGERED: &[u32] = &[
    8, 18, 19, 20, 21, 23, 26, 27, 28, 29, 30, 31, 32, 35, 36, 37,
];
const PASSED: &[u32] = &[
    1, 2, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14, 15, 16, 17, 21, 22, 24, 34,
];

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let exercises = load_exercises(&cli.exercises_dir)?;
    let client = client::auth::client();

    println!(
        "{:>3}  {:<35} {:>7}  {:>5}  {:>7}  {:>6}  {:>5}  {:>7}",
        "#", "Exercise", "Predict", "Votes", "Actual", "Status", "Match", "Time"
    );
    println!("{}", "-".repeat(96));

    let mut tp = 0u32;
    let mut fp = 0u32;
    let mut tn = 0u32;
    let mut fn_ = 0u32;
    let mut pred_yes_pass = 0u32;
    let mut pred_yes_fail = 0u32;
    let mut pred_no_pass = 0u32;
    let mut pred_no_fail = 0u32;

    for (i, ex) in exercises.iter().enumerate() {
        let ex_num = (i + 1) as u32;
        let prompt = ex.task.first_prompt();

        // Run classifier twice — require both to agree for YES (majority vote)
        let t0 = Instant::now();
        let r1 = classify(&client, &cli.ollama_url, &cli.model, prompt).await?;
        let r2 = classify(&client, &cli.ollama_url, &cli.model, prompt).await?;
        let elapsed_ms = t0.elapsed().as_millis();
        let predicted = r1 && r2; // both must say YES

        let actual = PLANNER_TRIGGERED.contains(&ex_num);
        let passed = PASSED.contains(&ex_num);

        match (predicted, actual) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_ += 1,
            (false, false) => tn += 1,
        }
        match (predicted, passed) {
            (true, true) => pred_yes_pass += 1,
            (true, false) => pred_yes_fail += 1,
            (false, true) => pred_no_pass += 1,
            (false, false) => pred_no_fail += 1,
        }

        let name = if ex.exercise.name.len() > 32 {
            format!("{}...", &ex.exercise.name[..29])
        } else {
            ex.exercise.name.clone()
        };

        let votes = format!("{}/2", (r1 as u32) + (r2 as u32));

        let time_str = if elapsed_ms >= 1000 {
            format!("{:.1}s", elapsed_ms as f64 / 1000.0)
        } else {
            format!("{}ms", elapsed_ms)
        };

        println!(
            "{:>3}  {:<35} {:>7}  {:>5}  {:>7}  {:>6}  {:>5}  {:>7}",
            ex_num,
            name,
            if predicted { "YES" } else { "NO" },
            votes,
            if actual { "YES" } else { "NO" },
            if passed { "PASS" } else { "FAIL" },
            if predicted == actual { "ok" } else { "MISS" },
            time_str,
        );
    }

    println!("{}", "-".repeat(96));
    println!();

    let total = tp + fp + fn_ + tn;
    let precision = if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else {
        0.0
    };
    let recall = if tp + fn_ > 0 {
        tp as f64 / (tp + fn_) as f64
    } else {
        0.0
    };
    let accuracy = if total > 0 {
        (tp + tn) as f64 / total as f64
    } else {
        0.0
    };

    println!("Predict vs Actual planner trigger:");
    println!("  TP={tp}  FP={fp}  FN={fn_}  TN={tn}");
    println!(
        "  Precision={:.0}%  Recall={:.0}%  Accuracy={:.0}%",
        precision * 100.0,
        recall * 100.0,
        accuracy * 100.0,
    );
    println!();
    println!("Predict vs Exercise success:");
    println!("  Predicted YES → PASS={pred_yes_pass} FAIL={pred_yes_fail}");
    println!("  Predicted NO  → PASS={pred_no_pass} FAIL={pred_no_fail}");
    let yes_total = pred_yes_pass + pred_yes_fail;
    let no_total = pred_no_pass + pred_no_fail;
    if yes_total > 0 {
        println!(
            "  YES pass rate: {:.0}%",
            pred_yes_pass as f64 / yes_total as f64 * 100.0
        );
    }
    if no_total > 0 {
        println!(
            "  NO pass rate:  {:.0}%",
            pred_no_pass as f64 / no_total as f64 * 100.0
        );
    }

    Ok(())
}

async fn classify(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    user_message: &str,
) -> Result<bool> {
    let messages = serde_json::json!([
        {
            "role": "system",
            "content": "You are a binary classifier. Given a user message for a coding agent, \
             answer YES if ANY of these apply:\n\
             - Creates a project with 3+ files (library + tests + config)\n\
             - Involves a Rust build/test cycle (cargo build, cargo test must pass)\n\
             - Adds new functionality to existing code AND must pass a build or test verification\n\
             - Creates a Python project with both a CLI and pytest tests\n\
             Answer NO for: single scripts, running commands, writing one file, \
             small edits without build verification, cloning repos, using a CLI tool, \
             generating data files, writing reports/specs/recaps. \
             Numbered steps do NOT make a task complex. \
             Answer with ONLY the word YES or NO."
        },
        // Simple tasks → NO
        {"role": "user", "content": "Write a Python script that prints hello world"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Fix the syntax error in hello.py"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Run the tests"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Ajoute un print dans main.py"},
        {"role": "assistant", "content": "NO"},
        // Numbered steps but still simple → NO
        {"role": "user", "content": "1. Clone the repo into /workspace/foo\n2. Edit README.md\n3. Commit and push"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Create a Python package at /workspace/pkg/ with __init__.py and greet.py, then verify it works"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Write a Python script that reads a JSON file and prints a summary report"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Create a directory and generate a small XML file with 3 entries"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Use the continuity CLI to add a task, show it, and complete it"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Clone a git repo and verify that certain files exist"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Create a manifest JSON file with SHA256 checksums of existing files"},
        {"role": "assistant", "content": "NO"},
        {"role": "user", "content": "Write a technical specification document at /workspace/spec.md"},
        {"role": "assistant", "content": "NO"},
        // Rust build/test cycles → YES
        {"role": "user", "content": "Create a Rust workspace with a lib crate and two binary crates that depend on it, with tests"},
        {"role": "assistant", "content": "YES"},
        {"role": "user", "content": "Create a Rust library with modules in separate files, integration tests, and make cargo test pass"},
        {"role": "assistant", "content": "YES"},
        {"role": "user", "content": "Add multiply and divide functions to the existing Rust calculator. Build and verify all operators work."},
        {"role": "assistant", "content": "YES"},
        {"role": "user", "content": "Write unit tests for the existing Rust library at /workspace/textutils. Run cargo test and make sure all tests pass."},
        {"role": "assistant", "content": "YES"},
        {"role": "user", "content": "Create a Rust library project, add rusqlite as a dependency, implement CRUD functions, and make cargo build succeed"},
        {"role": "assistant", "content": "YES"},
        // Python project with CLI + tests → YES
        {"role": "user", "content": "Create a Python project with a CLI, library module, pytest tests, and a BM25 index over JSONL data"},
        {"role": "assistant", "content": "YES"},
        // Debug + fix + verify exact output → YES
        {"role": "user", "content": "Read the buggy script, find the bug, fix it, and verify that running it prints exactly the expected output"},
        {"role": "assistant", "content": "YES"},
        {"role": "user", "content": user_message}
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

    let json: serde_json::Value = resp.json().await?;
    let content = json["message"]["content"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_uppercase();

    Ok(content.starts_with("YES"))
}
