//! Compare moulinette JSON reports side-by-side.
//!
//! Usage:
//!   cargo run -p moulinette --bin compare                          # baseline vs last run
//!   cargo run -p moulinette --bin compare -- a.json b.json c.json  # explicit files

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "compare", about = "Compare moulinette JSON reports")]
struct Cli {
    /// JSON report files to compare (default: baseline + last run from analysis/)
    files: Vec<PathBuf>,

    /// Analysis directory
    #[arg(long, default_value = "analysis")]
    dir: PathBuf,

    /// Baseline directory (default: {dir}/baseline/)
    #[arg(long)]
    baseline_dir: Option<PathBuf>,
}

// ── Deserialization types (standalone, mirrors report.rs schema) ─────

#[derive(Debug, Deserialize)]
struct Report {
    version: String,
    timestamp: String,
    configuration: Configuration,
    cli_overrides: Option<CliOverrides>,
    summary: Summary,
    exercises: Vec<Exercise>,
}

#[derive(Debug, Deserialize)]
struct Configuration {
    default_model: Option<String>,
    #[allow(dead_code)]
    classifier_model: Option<String>,
    agents: Vec<Agent>,
}

#[derive(Debug, Deserialize)]
struct Agent {
    name: String,
    model: String,
    #[allow(dead_code)]
    image: String,
}

#[derive(Debug, Deserialize)]
struct CliOverrides {
    #[allow(dead_code)]
    backend: Option<String>,
    model: Option<String>,
    #[allow(dead_code)]
    max_planner_depth: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct Summary {
    total: usize,
    passed: usize,
    failed: usize,
    timeout: usize,
    flaky: usize,
    #[allow(dead_code)]
    skipped: usize,
    total_elapsed_secs: f64,
}

#[derive(Debug, Deserialize)]
struct Exercise {
    id: String,
    name: String,
    status: String,
    elapsed_secs: f64,
    metrics: Option<Metrics>,
    #[allow(dead_code)]
    inference: Option<Inference>,
}

#[derive(Debug, Deserialize)]
struct Metrics {
    edit_success_rate: f64,
    churn: usize,
    planner_calls: usize,
    read_file_calls: usize,
    find_block_calls: usize,
    #[allow(dead_code)]
    continuity_calls: usize,
    #[serde(default)]
    redundant_reads: usize,
    #[serde(default)]
    fblock_after_read: usize,
    #[serde(default)]
    read_after_fblock: usize,
    #[serde(default)]
    delegated: bool,
}

#[derive(Debug, Deserialize)]
struct Inference {
    call_count: usize,
    avg_elapsed_ms: f64,
    p95_elapsed_ms: f64,
    avg_prompt_tokens: f64,
    p95_prompt_tokens: u32,
    avg_completion_tokens: f64,
    p95_completion_tokens: u32,
}

// ── Auto-discovery ──────────────────────────────────────────────────

/// List moulinette-*.json files in a directory, sorted by name (oldest first).
fn list_report_jsons(dir: &PathBuf) -> Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        bail!("Directory not found: {}", dir.display());
    }
    let mut jsons: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension().is_some_and(|ext| ext == "json")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("moulinette-"))
        })
        .collect();
    jsons.sort();
    Ok(jsons)
}

/// Extract the model from a report JSON without fully deserializing.
fn peek_model(path: &PathBuf) -> Result<String> {
    let data = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&data)
        .with_context(|| format!("Failed to parse {}", path.display()))?;
    // The coding agent's model is what actually differs between runs.
    // cli_overrides.model names the *conversation* model, which has been
    // identical across runs that compared entirely different agents — keying
    // on it made every run look like the same configuration.
    //
    // Ordered so older reports still match: the top-level field exists only in
    // newer runs, but configuration.agents has been present since at least the
    // March 2026 baseline, so the second branch covers the whole archive.
    let model = v
        .get("agent_model")
        .and_then(|m| m.as_str())
        .or_else(|| {
            v.get("configuration")
                .and_then(|c| c.get("agents"))
                .and_then(|a| a.as_array())
                .and_then(|agents| {
                    agents
                        .iter()
                        .find(|a| a.get("name").and_then(|n| n.as_str()) == Some("command"))
                })
                .and_then(|a| a.get("model"))
                .and_then(|m| m.as_str())
        })
        .or_else(|| {
            v.get("cli_overrides")
                .and_then(|o| o.get("model"))
                .and_then(|m| m.as_str())
        })
        .or_else(|| {
            v.get("configuration")
                .and_then(|c| c.get("default_model"))
                .and_then(|m| m.as_str())
        })
        .unwrap_or("unknown");
    Ok(model.to_string())
}

fn find_default_files(dir: &PathBuf, baseline_dir: Option<&PathBuf>) -> Result<Vec<PathBuf>> {
    let baseline_dir = baseline_dir
        .cloned()
        .unwrap_or_else(|| dir.join("baseline"));

    // Find the latest report in the analysis directory
    let jsons = list_report_jsons(dir)?;
    let current = jsons
        .last()
        .cloned()
        .with_context(|| format!("No moulinette-*.json files in {}", dir.display()))?;

    // Extract its model
    let model = peek_model(&current)?;
    eprintln!("Auto-detected coding-agent model: {model}");

    // Find previous run with same model (second-to-last match)
    let previous = jsons
        .iter()
        .rev()
        .skip(1) // skip the current one
        .find(|p| peek_model(p).ok().as_deref() == Some(model.as_str()))
        .cloned();

    // Find latest baseline with same model
    let baseline_jsons = list_report_jsons(&baseline_dir)?;
    let baseline = baseline_jsons
        .iter()
        .rev()
        .find(|p| peek_model(p).ok().as_deref() == Some(model.as_str()))
        .cloned()
        .with_context(|| {
            format!(
                "No baseline moulinette-*.json for model '{model}' in {}",
                baseline_dir.display()
            )
        })?;

    let mut files = vec![baseline.clone()];
    if let Some(prev) = &previous {
        files.push(prev.clone());
    }
    files.push(current.clone());

    eprintln!("  Baseline: {}", baseline.display());
    if let Some(prev) = &previous {
        eprintln!("  Previous: {}", prev.display());
    }
    eprintln!("  Current:  {}", current.display());

    Ok(files)
}

// ── Display helpers ─────────────────────────────────────────────────

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        let end = s
            .char_indices()
            .map(|(i, _)| i)
            .take_while(|&i| i <= max - 3)
            .last()
            .unwrap_or(0);
        format!("{}...", &s[..end])
    }
}

fn status_upper(s: &str) -> &str {
    match s {
        "pass" => "PASS",
        "fail" => "FAIL",
        "timeout" => "TIMEOUT",
        "flaky" => "FLAKY",
        "skipped" => "SKIP",
        other => other,
    }
}

fn delta_str(a: f64, b: f64) -> String {
    let d = b - a;
    if d >= 0.0 {
        format!("+{d:.1}")
    } else {
        format!("{d:.1}")
    }
}

fn delta_int(a: isize, b: isize) -> String {
    let d = b - a;
    if d >= 0 {
        format!("+{d}")
    } else {
        format!("{d}")
    }
}

fn col_label(idx: usize, count: usize) -> String {
    match count {
        2 => {
            if idx == 0 {
                "Baseline".to_string()
            } else {
                "Current".to_string()
            }
        }
        3 => ["Baseline", "Previous", "Current"][idx].to_string(),
        _ => {
            let c = (b'A' + idx as u8) as char;
            c.to_string()
        }
    }
}

// ── Aggregation ─────────────────────────────────────────────────────

struct Agg {
    edit_success_pct: f64,
    churn: f64,
    reads: f64,
    fblock: f64,
    planner: f64,
    redundant_reads: f64,
    fblock_after_read: f64,
    read_after_fblock: f64,
    not_delegated: usize,
    metric_count: usize,
    llm_calls: usize,
    avg_elapsed_ms: f64,
    p95_elapsed_ms: f64,
    avg_prompt_tokens: f64,
    p95_prompt_tokens: f64,
    avg_completion_tokens: f64,
    p95_completion_tokens: f64,
    inference_count: usize,
}

fn agg_exercises(exercises: &[&Exercise]) -> Agg {
    let mut sum_edit = 0.0f64;
    let mut sum_churn = 0usize;
    let mut sum_reads = 0usize;
    let mut sum_fblock = 0usize;
    let mut sum_planner = 0usize;
    let mut sum_redundant_reads = 0usize;
    let mut sum_fblock_after_read = 0usize;
    let mut sum_read_after_fblock = 0usize;
    let mut not_delegated = 0usize;
    let mut metric_count = 0usize;

    let mut total_llm_calls = 0usize;
    let mut sum_avg_elapsed = 0.0f64;
    let mut sum_p95_elapsed = 0.0f64;
    let mut sum_avg_prompt = 0.0f64;
    let mut sum_p95_prompt = 0.0f64;
    let mut sum_avg_completion = 0.0f64;
    let mut sum_p95_completion = 0.0f64;
    let mut inference_count = 0usize;

    for e in exercises {
        if let Some(m) = &e.metrics {
            sum_edit += m.edit_success_rate;
            sum_churn += m.churn;
            sum_reads += m.read_file_calls;
            sum_fblock += m.find_block_calls;
            sum_planner += m.planner_calls;
            sum_redundant_reads += m.redundant_reads;
            sum_fblock_after_read += m.fblock_after_read;
            sum_read_after_fblock += m.read_after_fblock;
            if !m.delegated {
                not_delegated += 1;
            }
            metric_count += 1;
        }
        if let Some(inf) = &e.inference
            && inf.call_count > 0
        {
            total_llm_calls += inf.call_count;
            sum_avg_elapsed += inf.avg_elapsed_ms;
            sum_p95_elapsed += inf.p95_elapsed_ms;
            sum_avg_prompt += inf.avg_prompt_tokens;
            sum_p95_prompt += inf.p95_prompt_tokens as f64;
            sum_avg_completion += inf.avg_completion_tokens;
            sum_p95_completion += inf.p95_completion_tokens as f64;
            inference_count += 1;
        }
    }

    let mc = metric_count.max(1) as f64;
    let ic = inference_count.max(1) as f64;
    Agg {
        edit_success_pct: sum_edit / mc,
        churn: sum_churn as f64 / mc,
        reads: sum_reads as f64 / mc,
        fblock: sum_fblock as f64 / mc,
        planner: sum_planner as f64 / mc,
        redundant_reads: sum_redundant_reads as f64 / mc,
        fblock_after_read: sum_fblock_after_read as f64 / mc,
        read_after_fblock: sum_read_after_fblock as f64 / mc,
        not_delegated,
        metric_count,
        llm_calls: total_llm_calls,
        avg_elapsed_ms: sum_avg_elapsed / ic,
        p95_elapsed_ms: sum_p95_elapsed / ic,
        avg_prompt_tokens: sum_avg_prompt / ic,
        p95_prompt_tokens: sum_p95_prompt / ic,
        avg_completion_tokens: sum_avg_completion / ic,
        p95_completion_tokens: sum_p95_completion / ic,
        inference_count,
    }
}

// ── Main ────────────────────────────────────────────────────────────

fn main() -> Result<()> {
    let cli = Cli::parse();

    let files = if cli.files.is_empty() {
        find_default_files(&cli.dir, cli.baseline_dir.as_ref())?
    } else {
        cli.files.clone()
    };

    if files.len() < 2 {
        bail!("Need at least 2 JSON report files to compare");
    }

    // Load reports
    let reports: Vec<(PathBuf, Report)> = files
        .iter()
        .map(|path| {
            let data = std::fs::read_to_string(path)
                .with_context(|| format!("Failed to read {}", path.display()))?;
            let report: Report = serde_json::from_str(&data)
                .with_context(|| format!("Failed to parse {}", path.display()))?;
            Ok((path.clone(), report))
        })
        .collect::<Result<Vec<_>>>()?;

    let n = reports.len();

    // ── Header ──────────────────────────────────────────────────────
    println!("=== Moulinette Report Comparison ===\n");
    for (i, (path, r)) in reports.iter().enumerate() {
        let label = col_label(i, n);
        let model = r
            .cli_overrides
            .as_ref()
            .and_then(|o| o.model.as_deref())
            .or(r.configuration.default_model.as_deref())
            .unwrap_or("?");
        println!(
            "  {label}: {} (v{}, {}, model: {})",
            path.display(),
            r.version,
            r.timestamp,
            model,
        );
        if !r.configuration.agents.is_empty() {
            for a in &r.configuration.agents {
                println!("    agent: {} ({})", a.name, a.model);
            }
        }
    }

    // ── Summary comparison ──────────────────────────────────────────
    println!("\n--- Summary ---\n");

    // Column headers
    let col_width = 14;
    print!("{:>20}", "");
    for i in 0..n {
        print!("{:>width$}", col_label(i, n), width = col_width);
    }
    if n >= 3 {
        print!(
            "{:>width$}{:>width$}",
            "vs base",
            "vs prev",
            width = col_width
        );
    } else if n >= 2 {
        print!("{:>width$}", "Delta", width = col_width);
    }
    println!();

    let print_summary_int = |label: &str, getter: &dyn Fn(&Summary) -> usize| {
        print!("{:>20}", label);
        for (_, r) in &reports {
            let s = &r.summary;
            print!(
                "{:>width$}",
                format!("{}/{}", getter(s), s.total),
                width = col_width
            );
        }
        if n >= 3 {
            let cur = getter(&reports[n - 1].1.summary) as isize;
            print!(
                "{:>width$}",
                delta_int(getter(&reports[0].1.summary) as isize, cur),
                width = col_width
            );
            print!(
                "{:>width$}",
                delta_int(getter(&reports[n - 2].1.summary) as isize, cur),
                width = col_width
            );
        } else if n >= 2 {
            print!(
                "{:>width$}",
                delta_int(
                    getter(&reports[0].1.summary) as isize,
                    getter(&reports[n - 1].1.summary) as isize
                ),
                width = col_width
            );
        }
        println!();
    };

    print_summary_int("Passed:", &|s| s.passed);
    print_summary_int("Failed:", &|s| s.failed);
    print_summary_int("Flaky:", &|s| s.flaky);
    print_summary_int("Timeout:", &|s| s.timeout);

    // Time
    print!("{:>20}", "Time:");
    for (_, r) in &reports {
        print!(
            "{:>width$}",
            format!("{:.1}s", r.summary.total_elapsed_secs),
            width = col_width
        );
    }
    if n >= 3 {
        let cur = reports[n - 1].1.summary.total_elapsed_secs;
        print!(
            "{:>width$}",
            format!(
                "{}s",
                delta_str(reports[0].1.summary.total_elapsed_secs, cur)
            ),
            width = col_width
        );
        print!(
            "{:>width$}",
            format!(
                "{}s",
                delta_str(reports[n - 2].1.summary.total_elapsed_secs, cur)
            ),
            width = col_width
        );
    } else if n >= 2 {
        print!(
            "{:>width$}",
            format!(
                "{}s",
                delta_str(
                    reports[0].1.summary.total_elapsed_secs,
                    reports[n - 1].1.summary.total_elapsed_secs
                )
            ),
            width = col_width
        );
    }
    println!();

    // ── Status changes ──────────────────────────────────────────────
    // Build exercise maps by id for each report
    let maps: Vec<BTreeMap<&str, &Exercise>> = reports
        .iter()
        .map(|(_, r)| r.exercises.iter().map(|e| (e.id.as_str(), e)).collect())
        .collect();

    // Collect all exercise IDs in order (from first report, then any extras)
    let mut all_ids: Vec<&str> = Vec::new();
    for map in &maps {
        for id in map.keys() {
            if !all_ids.contains(id) {
                all_ids.push(id);
            }
        }
    }

    if n >= 2 {
        let changes: Vec<_> = all_ids
            .iter()
            .filter_map(|id| {
                let a = maps[0].get(id);
                let b = maps[n - 1].get(id);
                match (a, b) {
                    (Some(ea), Some(eb)) if ea.status != eb.status => Some((*id, ea, eb)),
                    _ => None,
                }
            })
            .collect();

        if !changes.is_empty() {
            println!("\n--- Status Changes (vs baseline) ---\n");
            for (id, ea, eb) in &changes {
                let num = id.split('_').next().unwrap_or(id);
                let name = truncate(&ea.name, 28);
                println!(
                    "  {num:>2} {name:<30} {:<7} -> {:<7}  ({:>7.1}s -> {:>7.1}s)",
                    status_upper(&ea.status),
                    status_upper(&eb.status),
                    ea.elapsed_secs,
                    eb.elapsed_secs,
                );
            }
        }
    }

    // ── Full exercise table ─────────────────────────────────────────
    println!("\n--- Exercises ---\n");

    // Header
    print!("  {:>2}  {:<30}", "#", "Exercise");
    for i in 0..n {
        let label = col_label(i, n);
        print!("  {:<7} {:>7}", label, "Time");
    }
    if n >= 3 {
        print!("  {:>9} {:>9}", "vs base", "vs prev");
    } else if n >= 2 {
        print!("  {:>7}", "Delta");
    }
    println!();

    for id in &all_ids {
        let num = id.split('_').next().unwrap_or(id);
        // Get name from whichever report has this exercise
        let name = maps
            .iter()
            .find_map(|m| m.get(id))
            .map(|e| truncate(&e.name, 28))
            .unwrap_or_default();

        print!("  {num:>2}  {name:<30}");

        for map in &maps {
            if let Some(e) = map.get(id) {
                print!("  {:<7} {:>6.1}s", status_upper(&e.status), e.elapsed_secs);
            } else {
                print!("  {:<7} {:>7}", "-", "-");
            }
        }

        if n >= 3 {
            let cur = maps[n - 1].get(id);
            let base = maps[0].get(id);
            let prev = maps[n - 2].get(id);
            match (base, cur) {
                (Some(ea), Some(eb)) => print!(
                    "  {:>9}",
                    format!("{}s", delta_str(ea.elapsed_secs, eb.elapsed_secs))
                ),
                _ => print!("  {:>9}", "-"),
            }
            match (prev, cur) {
                (Some(ea), Some(eb)) => print!(
                    "  {:>9}",
                    format!("{}s", delta_str(ea.elapsed_secs, eb.elapsed_secs))
                ),
                _ => print!("  {:>9}", "-"),
            }
        } else if n >= 2 {
            let a = maps[0].get(id);
            let b = maps[n - 1].get(id);
            match (a, b) {
                (Some(ea), Some(eb)) => print!(
                    "  {:>7}",
                    format!("{}s", delta_str(ea.elapsed_secs, eb.elapsed_secs))
                ),
                _ => print!("  {:>7}", "-"),
            }
        }
        println!();
    }

    // ── Metrics comparison ─────────────────────────────────────────
    let aggs: Vec<Agg> = reports
        .iter()
        .map(|(_, r)| {
            let refs: Vec<&Exercise> = r.exercises.iter().collect();
            agg_exercises(&refs)
        })
        .collect();

    // Helper: print delta columns for a metric row
    let print_deltas = |aggs: &[Agg], getter: &dyn Fn(&Agg) -> f64, is_int: bool| {
        let cur = getter(&aggs[n - 1]);
        if n >= 3 {
            let base = getter(&aggs[0]);
            let prev = getter(&aggs[n - 2]);
            if is_int {
                print!(
                    "{:>width$}",
                    delta_int(base as isize, cur as isize),
                    width = col_width
                );
                print!(
                    "{:>width$}",
                    delta_int(prev as isize, cur as isize),
                    width = col_width
                );
            } else {
                print!("{:>width$}", delta_str(base, cur), width = col_width);
                print!("{:>width$}", delta_str(prev, cur), width = col_width);
            }
        } else if n >= 2 {
            let base = getter(&aggs[0]);
            if is_int {
                print!(
                    "{:>width$}",
                    delta_int(base as isize, cur as isize),
                    width = col_width
                );
            } else {
                print!("{:>width$}", delta_str(base, cur), width = col_width);
            }
        }
    };

    let print_delta_header = || {
        if n >= 3 {
            print!("{:>width$}", "vs base", width = col_width);
            print!("{:>width$}", "vs prev", width = col_width);
        } else if n >= 2 {
            print!("{:>width$}", "Delta", width = col_width);
        }
    };

    if aggs
        .iter()
        .any(|a| a.metric_count > 0 || a.inference_count > 0)
    {
        println!("\n--- Metrics ---\n");

        print!("{:>24}", "");
        for i in 0..n {
            print!("{:>width$}", col_label(i, n), width = col_width);
        }
        print_delta_header();
        println!();

        #[allow(clippy::type_complexity)]
        let rows: Vec<(&str, Box<dyn Fn(&Agg) -> f64>, bool)> = vec![
            (
                "Edit success %:",
                Box::new(|a: &Agg| a.edit_success_pct),
                false,
            ),
            ("Churn:", Box::new(|a: &Agg| a.churn), false),
            ("Reads:", Box::new(|a: &Agg| a.reads), false),
            ("FBlock:", Box::new(|a: &Agg| a.fblock), false),
            (
                "Redundant reads:",
                Box::new(|a: &Agg| a.redundant_reads),
                false,
            ),
            (
                "FBlock after read:",
                Box::new(|a: &Agg| a.fblock_after_read),
                false,
            ),
            (
                "Read after FBlock:",
                Box::new(|a: &Agg| a.read_after_fblock),
                false,
            ),
            (
                "Not delegated:",
                Box::new(|a: &Agg| a.not_delegated as f64),
                true,
            ),
            ("Planner:", Box::new(|a: &Agg| a.planner), false),
            ("LLM calls:", Box::new(|a: &Agg| a.llm_calls as f64), true),
            (
                "Avg latency (ms):",
                Box::new(|a: &Agg| a.avg_elapsed_ms),
                true,
            ),
            (
                "P95 latency (ms):",
                Box::new(|a: &Agg| a.p95_elapsed_ms),
                true,
            ),
            (
                "Avg prompt tok:",
                Box::new(|a: &Agg| a.avg_prompt_tokens),
                true,
            ),
            (
                "P95 prompt tok:",
                Box::new(|a: &Agg| a.p95_prompt_tokens),
                true,
            ),
            (
                "Avg compl tok:",
                Box::new(|a: &Agg| a.avg_completion_tokens),
                true,
            ),
            (
                "P95 compl tok:",
                Box::new(|a: &Agg| a.p95_completion_tokens),
                true,
            ),
        ];

        for (label, getter, is_int) in &rows {
            print!("{:>24}", label);
            for agg in &aggs {
                if *is_int {
                    print!("{:>width$.0}", getter(agg), width = col_width);
                } else {
                    print!("{:>width$.1}", getter(agg), width = col_width);
                }
            }
            print_deltas(&aggs, getter.as_ref(), *is_int);
            println!();
        }
    }

    // ── Per-status metrics breakdown ──────────────────────────────
    // Group exercises by their status in the *last* report, show metrics per group
    let statuses = ["pass", "flaky", "fail", "timeout"];
    let mut has_any = false;

    for status in &statuses {
        // Compute per-status aggregates for each report
        let status_aggs: Vec<Agg> = reports
            .iter()
            .enumerate()
            .map(|(ri, (_, r))| {
                // Use the last report's status grouping for consistency
                let last_report = &reports[n - 1].1;
                let status_ids: std::collections::HashSet<&str> = last_report
                    .exercises
                    .iter()
                    .filter(|e| e.status == *status)
                    .map(|e| e.id.as_str())
                    .collect();

                let filtered: Vec<&Exercise> = r
                    .exercises
                    .iter()
                    .filter(|e| status_ids.contains(e.id.as_str()))
                    .collect();

                let _ = ri; // suppress unused warning
                agg_exercises(&filtered)
            })
            .collect();

        if status_aggs
            .iter()
            .all(|a| a.metric_count == 0 && a.inference_count == 0)
        {
            continue;
        }

        if !has_any {
            println!("\n--- Metrics by status (grouped by current) ---");
            has_any = true;
        }

        let count = status_aggs.last().map(|a| a.metric_count).unwrap_or(0);
        println!("\n  {} ({count} exercises):", status.to_uppercase(),);

        print!("{:>24}", "");
        for i in 0..n {
            print!("{:>width$}", col_label(i, n), width = col_width);
        }
        print_delta_header();
        println!();

        #[allow(clippy::type_complexity)]
        let rows: Vec<(&str, Box<dyn Fn(&Agg) -> f64>, bool)> = vec![
            ("LLM calls:", Box::new(|a: &Agg| a.llm_calls as f64), true),
            (
                "Avg latency (ms):",
                Box::new(|a: &Agg| a.avg_elapsed_ms),
                true,
            ),
            (
                "P95 latency (ms):",
                Box::new(|a: &Agg| a.p95_elapsed_ms),
                true,
            ),
            (
                "Avg prompt tok:",
                Box::new(|a: &Agg| a.avg_prompt_tokens),
                true,
            ),
            (
                "P95 prompt tok:",
                Box::new(|a: &Agg| a.p95_prompt_tokens),
                true,
            ),
            ("Churn:", Box::new(|a: &Agg| a.churn), false),
            ("Reads:", Box::new(|a: &Agg| a.reads), false),
            ("FBlock:", Box::new(|a: &Agg| a.fblock), false),
            (
                "Redundant reads:",
                Box::new(|a: &Agg| a.redundant_reads),
                false,
            ),
            (
                "FBlock after read:",
                Box::new(|a: &Agg| a.fblock_after_read),
                false,
            ),
            (
                "Read after FBlock:",
                Box::new(|a: &Agg| a.read_after_fblock),
                false,
            ),
            (
                "Not delegated:",
                Box::new(|a: &Agg| a.not_delegated as f64),
                true,
            ),
        ];

        for (label, getter, is_int) in &rows {
            print!("{:>24}", label);
            for agg in &status_aggs {
                if *is_int {
                    print!("{:>width$.0}", getter(agg), width = col_width);
                } else {
                    print!("{:>width$.1}", getter(agg), width = col_width);
                }
            }
            print_deltas(&status_aggs, getter.as_ref(), *is_int);
            println!();
        }
    }

    Ok(())
}
