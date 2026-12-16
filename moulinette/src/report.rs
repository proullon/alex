use std::io::Write;
use std::path::PathBuf;

use serde::Serialize;

use crate::runner::{ExerciseResult, ExerciseStatus};

// ── JSON report schema ──────────────────────────────────────────────

#[derive(Debug, Serialize)]
pub struct MoulinetteReport {
    /// This binary's version, from `CARGO_PKG_VERSION`.
    ///
    /// **Not the daemon's** -- see `daemon_version`. On 2026-10-13 a report
    /// headed `v0.35.11` described a daemon still on 0.35.5, and the number
    /// was read as the thing under test for a whole afternoon.
    pub version: String,
    /// The version the daemon reported at startup, which is the thing being
    /// measured. `None` when `/status` could not be read.
    pub daemon_version: Option<String>,
    pub timestamp: String,
    /// Model backing the `command` agent — the coding agent that actually does
    /// the work. Promoted to the top level because it is the variable being
    /// compared between runs, while `cli_overrides.model` only names the
    /// conversation model and is identical across runs that differ entirely.
    pub agent_model: Option<String>,
    /// The coding agent's context cap for this run. Promoted for the same
    /// reason as `agent_model`: it is a variable deliberately changed between
    /// runs, and a comparison that has to dig for it will be made without it.
    pub coding_agent_max_ctx: Option<u64>,
    /// Exercises run at once. Promoted for the same reason again, and with a
    /// sharper edge: concurrent exercises queue behind each other on the same
    /// GPU, so a per-exercise duration measured at 4 is not the same quantity
    /// as one measured at 1. A report that does not say so invites exactly
    /// that comparison.
    pub concurrency: usize,
    pub configuration: ReportConfiguration,
    pub cli_overrides: Option<CliOverrides>,
    pub summary: ReportSummary,
    pub exercises: Vec<ReportExercise>,
}

#[derive(Debug, Serialize)]
pub struct ReportConfiguration {
    pub classifier_model: Option<String>,
    pub default_model: Option<String>,
    pub max_llm_steps: Option<u64>,
    pub coding_agent_max_ctx: Option<u64>,
    pub max_tool_calls: Option<u64>,
    pub skip_synthesis: Option<bool>,
    pub agents: Vec<ReportAgent>,
}

#[derive(Debug, Serialize)]
pub struct ReportAgent {
    pub name: String,
    pub model: String,
    pub image: String,
}

#[derive(Debug, Serialize)]
pub struct CliOverrides {
    pub backend: Option<String>,
    pub model: Option<String>,
    pub max_planner_depth: Option<u32>,
}

#[derive(Debug, Serialize)]
pub struct ReportSummary {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub timeout: usize,
    pub flaky: usize,
    pub skipped: usize,
    /// The sum of the exercises' own durations.
    pub total_elapsed_secs: f64,
    /// The run from end to end. Equal to the sum at `concurrency = 1`; below it
    /// whenever exercises overlapped, and `total_elapsed_secs / wall_clock_secs`
    /// is how much overlap was actually obtained.
    ///
    /// Recorded because without it a report cannot say whether concurrency made
    /// the suite faster -- exercises slow each other down, so more overlap and
    /// less wall clock are not the same claim.
    pub wall_clock_secs: f64,
}

#[derive(Debug, Serialize)]
pub struct ReportExercise {
    pub id: String,
    pub name: String,
    pub status: String,
    pub elapsed_secs: f64,
    /// Wall clock of the attempts before the last one, zero when there was
    /// only one.
    ///
    /// `elapsed_secs` sums every attempt while the phases below describe only
    /// the last, so without this the two disagree and nothing says why. On the
    /// 2026-09-29 19h48 run eleven exercises were retried and 7515 seconds —
    /// 36% of the total — sat in that gap, including three that ended up
    /// passing and cost twice.
    #[serde(default)]
    pub retried_secs: f64,
    /// `elapsed_secs` split by phase, for the **last attempt**. They do not sum
    /// to it: earlier attempts are in `retried_secs`, and conversation creation
    /// and agent seating sit before the first phase.
    #[serde(default)]
    pub setup_secs: f64,
    #[serde(default)]
    pub agent_secs: f64,
    #[serde(default)]
    pub validation_secs: f64,
    /// Fetching history and the trace, then stopping the container. Outside
    /// the exercise timeout, so unbounded.
    #[serde(default)]
    pub teardown_secs: f64,
    pub detail: Option<String>,
    pub metrics: Option<ReportMetrics>,
    pub inference: Option<ReportInference>,
    /// The daemon's full record of the attempt: every inference with its
    /// context window, prompt tokens and duration, and every tool call with its
    /// whole arguments, whole output and duration.
    ///
    /// Only in the JSON, never in the text report — one attempt can be
    /// megabytes. It is what makes a comparison between two configurations
    /// answerable afterwards instead of re-run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct ReportMetrics {
    pub edit_total: usize,
    pub edit_success: usize,
    pub edit_success_rate: f64,
    pub ambiguity_rate: f64,
    pub churn: usize,
    pub planner_calls: usize,
    pub read_file_calls: usize,
    pub find_block_calls: usize,
    pub continuity_calls: usize,
    pub redundant_reads: usize,
    pub fblock_after_read: usize,
    pub read_after_fblock: usize,
    pub delegated: bool,
}

#[derive(Debug, Serialize)]
pub struct ReportInference {
    pub call_count: usize,
    pub avg_elapsed_ms: f64,
    pub p95_elapsed_ms: f64,
    pub avg_prompt_tokens: f64,
    pub p95_prompt_tokens: u32,
    pub avg_completion_tokens: f64,
    pub p95_completion_tokens: u32,
}

// ── Shared timestamp ────────────────────────────────────────────────

pub struct ReportTimestamp {
    pub year: u64,
    pub month: u64,
    pub day: u64,
    pub hour: u64,
    pub minute: u64,
}

impl ReportTimestamp {
    pub fn now() -> Self {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let (year, month, day, hour, minute) = unix_to_datetime(secs);
        Self {
            year,
            month,
            day,
            hour,
            minute,
        }
    }

    pub fn file_stem(&self) -> String {
        format!(
            "moulinette-{:04}-{:02}-{:02}-{:02}h{:02}",
            self.year, self.month, self.day, self.hour, self.minute
        )
    }

    pub fn iso8601(&self) -> String {
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:00Z",
            self.year, self.month, self.day, self.hour, self.minute
        )
    }
}

pub fn print_table(results: &[ExerciseResult], total: usize, wall_clock_secs: f64) {
    println!(
        "\n=== Moulinette v{} Results ===\n",
        env!("CARGO_PKG_VERSION")
    );
    println!(
        " {:>2}  {:<30} {:<8} {:>8}",
        "#", "Exercise", "Status", "Time"
    );

    for (i, r) in results.iter().enumerate() {
        let status_str = match &r.status {
            ExerciseStatus::Pass => "PASS",
            ExerciseStatus::Fail(d) if d.contains("timed out") => "TIMEOUT",
            ExerciseStatus::Fail(_) => "FAIL",
            ExerciseStatus::Flaky(_) => "FLAKY",
            ExerciseStatus::Skipped => "SKIP",
        };
        println!(
            " {:>2}  {:<30} {:<8} {:>7.1}s",
            i + 1,
            truncate(&r.name, 30),
            status_str,
            r.elapsed_secs
        );
    }

    // Who answered, and who was called in.
    //
    // Only `alex` is seated now, so this is the dispatch: an exercise that
    // passed with the wrong agent passed by accident, and one where nobody but
    // alex ever spoke did not dispatch at all.
    if results.iter().any(|r| !r.speakers.is_empty()) {
        println!("\nDispatch:");
        println!(
            " {:>2}  {:<30} {:<28} Mentioned",
            "#", "Exercise", "Answered"
        );
        for (i, r) in results.iter().enumerate() {
            let answered = if r.speakers.is_empty() {
                "— nobody".to_string()
            } else {
                r.speakers.join(", ")
            };
            let mentioned = if r.mentioned.is_empty() {
                "—".to_string()
            } else {
                r.mentioned.join(", ")
            };
            println!(
                " {:>2}  {:<30} {:<28} {}",
                i + 1,
                truncate(&r.name, 30),
                truncate(&answered, 28),
                mentioned
            );
        }
    }

    // Tool Usage Metrics
    let has_metrics = results.iter().any(|r| r.metrics.is_some());
    if has_metrics {
        println!("\nTool Usage Metrics:");
        println!(
            " {:>2}  {:<30} {:>5}  {:>6}  {:>5}  {:>7}  {:>5}  {:>6}  {:>6}",
            "#", "Exercise", "Edit%", "Ambig%", "Churn", "Planner", "Reads", "FBlock", "Contin"
        );
        let mut sum_edit_rate = 0.0f64;
        let mut sum_ambig_rate = 0.0f64;
        let mut sum_churn = 0usize;
        let mut sum_planner = 0usize;
        let mut sum_reads = 0usize;
        let mut sum_fblock = 0usize;
        let mut sum_contin = 0usize;
        let mut count = 0usize;
        for (i, r) in results.iter().enumerate() {
            if let Some(m) = &r.metrics {
                println!(
                    " {:>2}  {:<30} {:>5.1}  {:>6.1}  {:>5}  {:>7}  {:>5}  {:>6}  {:>6}",
                    i + 1,
                    truncate(&r.name, 30),
                    m.edit_success_rate() * 100.0,
                    m.ambiguity_rate() * 100.0,
                    m.churn,
                    m.planner_calls,
                    m.read_file_calls,
                    m.find_block_calls,
                    m.continuity_calls,
                );
                sum_edit_rate += m.edit_success_rate() * 100.0;
                sum_ambig_rate += m.ambiguity_rate() * 100.0;
                sum_churn += m.churn;
                sum_planner += m.planner_calls;
                sum_reads += m.read_file_calls;
                sum_fblock += m.find_block_calls;
                sum_contin += m.continuity_calls;
                count += 1;
            }
        }
        if count > 0 {
            println!(
                "     {:<30} {:>5.1}  {:>6.1}  {:>5}  {:>7}  {:>5}  {:>6}  {:>6}",
                "AVERAGE",
                sum_edit_rate / count as f64,
                sum_ambig_rate / count as f64,
                sum_churn / count,
                sum_planner / count,
                sum_reads / count,
                sum_fblock / count,
                sum_contin / count,
            );
        }
    }

    // Inference Metrics
    let has_inference = results
        .iter()
        .any(|r| r.metrics.as_ref().is_some_and(|m| m.inference.count() > 0));
    if has_inference {
        println!("\nInference Metrics:");
        println!(
            " {:>2}  {:<30} {:>5} {:>7} {:>7}  {:>7} {:>7}  {:>6} {:>6}",
            "#", "Exercise", "Calls", "Avg ms", "P95 ms", "Avg in", "P95 in", "Avg ou", "P95 ou"
        );
        for (i, r) in results.iter().enumerate() {
            if let Some(m) = &r.metrics
                && m.inference.count() > 0
            {
                println!(
                    " {:>2}  {:<30} {:>5} {:>7.0} {:>7.0}  {:>7.0} {:>7}  {:>6.0} {:>6}",
                    i + 1,
                    truncate(&r.name, 30),
                    m.inference.count(),
                    m.inference.avg_elapsed_ms(),
                    m.inference.p95_elapsed_ms(),
                    m.inference.avg_prompt_tokens(),
                    m.inference.p95_prompt_tokens(),
                    m.inference.avg_completion_tokens(),
                    m.inference.p95_completion_tokens(),
                );
            }
        }
    }

    // Print failure details
    for r in results {
        match &r.status {
            ExerciseStatus::Fail(detail) => {
                println!("\nFAIL: {}", r.id);
                for line in detail.lines() {
                    println!("  {line}");
                }
            }
            ExerciseStatus::Flaky(detail) => {
                println!("\nFLAKY: {} (first run failed)", r.id);
                for line in detail.lines() {
                    println!("  {line}");
                }
            }
            _ => {}
        }
    }

    let passed = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Pass))
        .count();
    let flaky = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Flaky(_)))
        .count();
    let timed_out = results
        .iter()
        .filter(|r| matches!(&r.status, ExerciseStatus::Fail(d) if d.contains("timed out")))
        .count();
    let failed = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Fail(_)))
        .count();
    let skipped = total - passed - flaky - failed;

    println!(
        "\nPassed: {passed}/{total}  |  Failed: {}/{total}  |  Flaky: {flaky}/{total}  |  Timeout: {timed_out}/{total}  |  Skipped: {skipped}/{total}",
        failed - timed_out
    );

    // Wall clock beside the sum, because the two answer different questions and
    // only their ratio says what the concurrency bought.
    let sum: f64 = results.iter().map(|r| r.elapsed_secs).sum();
    println!(
        "Wall clock: {:.0}s  |  Somme des exercices: {:.0}s  |  Recouvrement: {:.2}x",
        wall_clock_secs,
        sum,
        if wall_clock_secs > 0.0 {
            sum / wall_clock_secs
        } else {
            1.0
        }
    );
}

pub fn print_json(results: &[ExerciseResult], total: usize) {
    let entries: Vec<serde_json::Value> = results
        .iter()
        .map(|r| {
            serde_json::json!({
                "id": r.id,
                "name": r.name,
                "status": match &r.status {
                    ExerciseStatus::Pass => "pass",
                    ExerciseStatus::Fail(d) if d.contains("timed out") => "timeout",
                    ExerciseStatus::Fail(_) => "fail",
                    ExerciseStatus::Flaky(_) => "flaky",
                    ExerciseStatus::Skipped => "skipped",
                },
                "elapsed_secs": r.elapsed_secs,
                "detail": match &r.status {
                    ExerciseStatus::Fail(d) | ExerciseStatus::Flaky(d) => Some(d.clone()),
                    _ => None,
                },
            })
        })
        .collect();

    let passed = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Pass))
        .count();
    let flaky = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Flaky(_)))
        .count();
    let failed = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Fail(_)))
        .count();

    let output = serde_json::json!({
        "total": total,
        "passed": passed,
        "failed": failed,
        "flaky": flaky,
        "skipped": total - passed - flaky - failed,
        "exercises": entries,
    });

    println!("{}", serde_json::to_string_pretty(&output).unwrap());
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        // Find the last char boundary at or before max-3 to avoid splitting multi-byte chars
        let end = s
            .char_indices()
            .map(|(i, _)| i)
            .take_while(|&i| i <= max - 3)
            .last()
            .unwrap_or(0);
        format!("{}...", &s[..end])
    }
}

// ── build_report ────────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn build_report(
    results: &[ExerciseResult],
    total: usize,
    server_status: Option<&serde_json::Value>,
    cli_backend: Option<&str>,
    cli_model: Option<&str>,
    cli_max_planner_depth: Option<u32>,
    concurrency: usize,
    ts: &ReportTimestamp,
    wall_clock_secs: f64,
) -> MoulinetteReport {
    // Configuration from server status
    let configuration = if let Some(s) = server_status {
        let agents = s
            .get("agents")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|a| ReportAgent {
                        name: a
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("?")
                            .to_string(),
                        model: a
                            .get("model")
                            .map(|v| {
                                v.as_str()
                                    .map(|s| s.to_string())
                                    .unwrap_or_else(|| format!("{v}"))
                            })
                            .unwrap_or_else(|| "default".to_string()),
                        image: a
                            .get("image")
                            .and_then(|v| v.as_str())
                            .unwrap_or("?")
                            .to_string(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        ReportConfiguration {
            classifier_model: s
                .get("classifier_model")
                .and_then(|v| v.as_str())
                .map(String::from),
            default_model: s
                .get("default_model")
                .and_then(|v| v.as_str())
                .map(String::from),
            max_llm_steps: s.get("max_llm_steps").and_then(|v| v.as_u64()),
            coding_agent_max_ctx: s.get("coding_agent_max_ctx").and_then(|v| v.as_u64()),
            max_tool_calls: s.get("max_tool_calls").and_then(|v| v.as_u64()),
            skip_synthesis: s.get("skip_synthesis").and_then(|v| v.as_bool()),
            agents,
        }
    } else {
        ReportConfiguration {
            classifier_model: None,
            default_model: None,
            max_llm_steps: None,
            coding_agent_max_ctx: None,
            max_tool_calls: None,
            skip_synthesis: None,
            agents: Vec::new(),
        }
    };

    let cli_overrides =
        if cli_backend.is_some() || cli_model.is_some() || cli_max_planner_depth.is_some() {
            Some(CliOverrides {
                backend: cli_backend.map(String::from),
                model: cli_model.map(String::from),
                max_planner_depth: cli_max_planner_depth,
            })
        } else {
            None
        };

    // Summary counts
    let passed = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Pass))
        .count();
    let flaky = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Flaky(_)))
        .count();
    let timed_out = results
        .iter()
        .filter(|r| matches!(&r.status, ExerciseStatus::Fail(d) if d.contains("timed out")))
        .count();
    let failed = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Fail(_)))
        .count();
    let skipped = total - passed - flaky - failed;
    let total_elapsed: f64 = results.iter().map(|r| r.elapsed_secs).sum();

    let exercises = results
        .iter()
        .map(|r| {
            let status = match &r.status {
                ExerciseStatus::Pass => "pass",
                ExerciseStatus::Fail(d) if d.contains("timed out") => "timeout",
                ExerciseStatus::Fail(_) => "fail",
                ExerciseStatus::Flaky(_) => "flaky",
                ExerciseStatus::Skipped => "skipped",
            };
            let detail = match &r.status {
                ExerciseStatus::Fail(d) | ExerciseStatus::Flaky(d) => Some(d.clone()),
                _ => None,
            };
            let (metrics, inference) = if let Some(m) = &r.metrics {
                let rm = ReportMetrics {
                    edit_total: m.edit_total,
                    edit_success: m.edit_success,
                    edit_success_rate: m.edit_success_rate() * 100.0,
                    ambiguity_rate: m.ambiguity_rate() * 100.0,
                    churn: m.churn,
                    planner_calls: m.planner_calls,
                    read_file_calls: m.read_file_calls,
                    find_block_calls: m.find_block_calls,
                    continuity_calls: m.continuity_calls,
                    redundant_reads: m.redundant_reads,
                    fblock_after_read: m.fblock_after_read,
                    read_after_fblock: m.read_after_fblock,
                    delegated: m.delegated,
                };
                let ri = if m.inference.count() > 0 {
                    Some(ReportInference {
                        call_count: m.inference.count(),
                        avg_elapsed_ms: m.inference.avg_elapsed_ms(),
                        p95_elapsed_ms: m.inference.p95_elapsed_ms(),
                        avg_prompt_tokens: m.inference.avg_prompt_tokens(),
                        p95_prompt_tokens: m.inference.p95_prompt_tokens(),
                        avg_completion_tokens: m.inference.avg_completion_tokens(),
                        p95_completion_tokens: m.inference.p95_completion_tokens(),
                    })
                } else {
                    None
                };
                (Some(rm), ri)
            } else {
                (None, None)
            };
            ReportExercise {
                id: r.id.clone(),
                name: r.name.clone(),
                status: status.to_string(),
                elapsed_secs: r.elapsed_secs,
                retried_secs: r.retry_first_elapsed_secs,
                setup_secs: r.setup_secs,
                agent_secs: r.agent_secs,
                validation_secs: r.validation_secs,
                teardown_secs: r.teardown_secs,
                detail,
                metrics,
                inference,
                trace: r.trace.clone(),
            }
        })
        .collect();

    let agent_model = configuration
        .agents
        .iter()
        .find(|a| a.name == "command")
        .map(|a| a.model.clone());

    MoulinetteReport {
        version: env!("CARGO_PKG_VERSION").to_string(),
        daemon_version: server_status
            .and_then(|s| s.get("version"))
            .and_then(|v| v.as_str())
            .map(str::to_owned),
        timestamp: ts.iso8601(),
        agent_model,
        coding_agent_max_ctx: configuration.coding_agent_max_ctx,
        concurrency,
        configuration,
        cli_overrides,
        summary: ReportSummary {
            total,
            passed,
            failed: failed - timed_out,
            timeout: timed_out,
            flaky,
            skipped,
            total_elapsed_secs: total_elapsed,
            wall_clock_secs,
        },
        exercises,
    }
}

// ── write_json_report ───────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
pub fn write_json_report(
    results: &[ExerciseResult],
    total: usize,
    output_dir: &std::path::Path,
    server_status: Option<&serde_json::Value>,
    cli_backend: Option<&str>,
    cli_model: Option<&str>,
    cli_max_planner_depth: Option<u32>,
    concurrency: usize,
    ts: &ReportTimestamp,
    wall_clock_secs: f64,
) -> anyhow::Result<PathBuf> {
    let report = build_report(
        results,
        total,
        server_status,
        cli_backend,
        cli_model,
        cli_max_planner_depth,
        concurrency,
        ts,
        wall_clock_secs,
    );
    let path = output_dir.join(format!("{}.json", ts.file_stem()));
    std::fs::create_dir_all(output_dir)?;
    std::fs::write(&path, serde_json::to_string_pretty(&report)?)?;
    Ok(path)
}

// ── write_report (text) ─────────────────────────────────────────────

/// Write results to a text file in `output_dir` using the shared timestamp.
/// Returns the path of the written file.
#[allow(clippy::too_many_arguments)]
pub fn write_report(
    results: &[ExerciseResult],
    total: usize,
    output_dir: &std::path::Path,
    server_status: Option<&serde_json::Value>,
    cli_backend: Option<&str>,
    cli_model: Option<&str>,
    cli_max_planner_depth: Option<u32>,
    concurrency: usize,
    ts: &ReportTimestamp,
) -> anyhow::Result<PathBuf> {
    let path = output_dir.join(ts.file_stem());

    std::fs::create_dir_all(output_dir)?;
    let mut f = std::fs::File::create(&path)?;

    writeln!(
        f,
        "=== Moulinette v{} Results ===",
        env!("CARGO_PKG_VERSION")
    )?;
    writeln!(f, "  concurrency: {concurrency}")?;
    writeln!(f)?;

    // Configuration header
    if let Some(status) = server_status {
        writeln!(f, "Configuration:")?;
        // First, because it is the thing under test. The header above carries
        // this binary's version, which is a different number and was read as
        // this one for a whole afternoon on 2026-10-13.
        if let Some(version) = status.get("version").and_then(|v| v.as_str()) {
            writeln!(f, "  alexd: {version}")?;
        }
        if let Some(model) = status.get("classifier_model").and_then(|v| v.as_str()) {
            writeln!(f, "  classifier_model: {model}")?;
        }
        if let Some(model) = status.get("default_model").and_then(|v| v.as_str()) {
            writeln!(f, "  default_model: {model}")?;
        }
        if let Some(n) = status.get("max_llm_steps").and_then(|v| v.as_u64()) {
            writeln!(f, "  max_llm_steps: {n}")?;
        }
        if let Some(n) = status.get("coding_agent_max_ctx").and_then(|v| v.as_u64()) {
            writeln!(f, "  coding_agent_max_ctx: {n}")?;
        }
        if let Some(n) = status.get("max_tool_calls").and_then(|v| v.as_u64()) {
            writeln!(f, "  max_tool_calls: {n}")?;
        }
        if let Some(v) = status.get("skip_synthesis").and_then(|v| v.as_bool()) {
            writeln!(f, "  skip_synthesis: {v}")?;
        }
        if let Some(agents) = status.get("agents").and_then(|v| v.as_array()) {
            for a in agents {
                let name = a.get("name").and_then(|v| v.as_str()).unwrap_or("?");
                let model = a
                    .get("model")
                    .map(|v| {
                        v.as_str()
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| format!("{v}"))
                    })
                    .unwrap_or_else(|| "default".to_string());
                let image = a.get("image").and_then(|v| v.as_str()).unwrap_or("?");
                writeln!(f, "  agent: {name} (model: {model}, image: {image})")?;
            }
        }
        writeln!(f)?;
    }
    // Show CLI overrides so the report reflects what actually ran
    if cli_backend.is_some() || cli_model.is_some() || cli_max_planner_depth.is_some() {
        writeln!(f, "CLI overrides:")?;
        if let Some(b) = cli_backend {
            writeln!(f, "  backend: {b}")?;
        }
        if let Some(m) = cli_model {
            writeln!(f, "  model: {m}")?;
        }
        if let Some(d) = cli_max_planner_depth {
            writeln!(f, "  max_planner_depth: {d}")?;
        }
        writeln!(f)?;
    }
    writeln!(
        f,
        " {:>2}  {:<30} {:<8} {:>8}",
        "#", "Exercise", "Status", "Time"
    )?;

    for (i, r) in results.iter().enumerate() {
        let status_str = match &r.status {
            ExerciseStatus::Pass => "PASS",
            ExerciseStatus::Fail(d) if d.contains("timed out") => "TIMEOUT",
            ExerciseStatus::Fail(_) => "FAIL",
            ExerciseStatus::Flaky(_) => "FLAKY",
            ExerciseStatus::Skipped => "SKIP",
        };
        writeln!(
            f,
            " {:>2}  {:<30} {:<8} {:>7.1}s",
            i + 1,
            truncate(&r.name, 30),
            status_str,
            r.elapsed_secs
        )?;
    }

    // Tool Usage Metrics
    let has_metrics = results.iter().any(|r| r.metrics.is_some());
    if has_metrics {
        writeln!(f)?;
        writeln!(f, "Tool Usage Metrics:")?;
        writeln!(
            f,
            " {:>2}  {:<30} {:>5}  {:>6}  {:>5}  {:>7}  {:>5}  {:>6}  {:>6}",
            "#", "Exercise", "Edit%", "Ambig%", "Churn", "Planner", "Reads", "FBlock", "Contin"
        )?;
        let mut sum_edit_rate = 0.0f64;
        let mut sum_ambig_rate = 0.0f64;
        let mut sum_churn = 0usize;
        let mut sum_planner = 0usize;
        let mut sum_reads = 0usize;
        let mut sum_fblock = 0usize;
        let mut sum_contin = 0usize;
        let mut count = 0usize;
        for (i, r) in results.iter().enumerate() {
            if let Some(m) = &r.metrics {
                writeln!(
                    f,
                    " {:>2}  {:<30} {:>5.1}  {:>6.1}  {:>5}  {:>7}  {:>5}  {:>6}  {:>6}",
                    i + 1,
                    truncate(&r.name, 30),
                    m.edit_success_rate() * 100.0,
                    m.ambiguity_rate() * 100.0,
                    m.churn,
                    m.planner_calls,
                    m.read_file_calls,
                    m.find_block_calls,
                    m.continuity_calls,
                )?;
                sum_edit_rate += m.edit_success_rate() * 100.0;
                sum_ambig_rate += m.ambiguity_rate() * 100.0;
                sum_churn += m.churn;
                sum_planner += m.planner_calls;
                sum_reads += m.read_file_calls;
                sum_fblock += m.find_block_calls;
                sum_contin += m.continuity_calls;
                count += 1;
            }
        }
        if count > 0 {
            writeln!(
                f,
                "     {:<30} {:>5.1}  {:>6.1}  {:>5}  {:>7}  {:>5}  {:>6}  {:>6}",
                "AVERAGE",
                sum_edit_rate / count as f64,
                sum_ambig_rate / count as f64,
                sum_churn / count,
                sum_planner / count,
                sum_reads / count,
                sum_fblock / count,
                sum_contin / count,
            )?;
        }
    }

    // Inference Metrics
    let has_inference = results
        .iter()
        .any(|r| r.metrics.as_ref().is_some_and(|m| m.inference.count() > 0));
    if has_inference {
        writeln!(f)?;
        writeln!(f, "Inference Metrics:")?;
        writeln!(
            f,
            " {:>2}  {:<30} {:>5} {:>7} {:>7}  {:>7} {:>7}  {:>6} {:>6}",
            "#", "Exercise", "Calls", "Avg ms", "P95 ms", "Avg in", "P95 in", "Avg ou", "P95 ou"
        )?;
        for (i, r) in results.iter().enumerate() {
            if let Some(m) = &r.metrics
                && m.inference.count() > 0
            {
                writeln!(
                    f,
                    " {:>2}  {:<30} {:>5} {:>7.0} {:>7.0}  {:>7.0} {:>7}  {:>6.0} {:>6}",
                    i + 1,
                    truncate(&r.name, 30),
                    m.inference.count(),
                    m.inference.avg_elapsed_ms(),
                    m.inference.p95_elapsed_ms(),
                    m.inference.avg_prompt_tokens(),
                    m.inference.p95_prompt_tokens(),
                    m.inference.avg_completion_tokens(),
                    m.inference.p95_completion_tokens(),
                )?;
            }
        }
    }

    // Failure details
    for r in results {
        match &r.status {
            ExerciseStatus::Fail(detail) => {
                writeln!(f)?;
                writeln!(f, "FAIL: {}", r.id)?;
                for line in detail.lines() {
                    writeln!(f, "  {line}")?;
                }
            }
            ExerciseStatus::Flaky(detail) => {
                writeln!(f)?;
                writeln!(f, "FLAKY: {} (first run failed)", r.id)?;
                for line in detail.lines() {
                    writeln!(f, "  {line}")?;
                }
            }
            _ => {}
        }
    }

    // Full conversation logs
    writeln!(f)?;
    writeln!(f, "=== Conversation Logs ===")?;
    for r in results {
        let status_label = match &r.status {
            ExerciseStatus::Pass => "PASS",
            ExerciseStatus::Fail(d) if d.contains("timed out") => "TIMEOUT",
            ExerciseStatus::Fail(_) => "FAIL",
            ExerciseStatus::Flaky(_) => "FLAKY",
            ExerciseStatus::Skipped => "SKIP",
        };
        writeln!(f)?;
        writeln!(f, "--- {} ({}) ---", r.id, status_label)?;

        // A retry succeeded, so run 1 exists and is worth reading next to it.
        // This is no longer Flaky-only: two successful retries produce a PASS
        // that still began with a failure.
        if r.retry_first_elapsed_secs > 0.0 {
            writeln!(
                f,
                "=== Run 1 (FAIL, {:.1}s) ===",
                r.retry_first_elapsed_secs
            )?;
            write_conversation_log(&mut f, &r.retry_first_conversation)?;
            write_events_log(&mut f, &r.retry_first_events)?;
            writeln!(f)?;
            // There may have been several retries; elapsed_secs is the total,
            // so attribute the remainder to the retries as a group rather than
            // pretending it belongs to a single "Run 2".
            writeln!(
                f,
                "=== Successful retry (retries totalled {:.1}s) ===",
                r.elapsed_secs - r.retry_first_elapsed_secs
            )?;
            write_conversation_log(&mut f, &r.conversation)?;
            write_events_log(&mut f, &r.events)?;
        } else {
            write_conversation_log(&mut f, &r.conversation)?;
            write_events_log(&mut f, &r.events)?;
        }
    }

    let passed = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Pass))
        .count();
    let flaky = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Flaky(_)))
        .count();
    let timed_out = results
        .iter()
        .filter(|r| matches!(&r.status, ExerciseStatus::Fail(d) if d.contains("timed out")))
        .count();
    let failed = results
        .iter()
        .filter(|r| matches!(r.status, ExerciseStatus::Fail(_)))
        .count();
    let skipped = total - passed - flaky - failed;

    writeln!(f)?;
    writeln!(
        f,
        "Passed: {passed}/{total}  |  Failed: {}/{total}  |  Flaky: {flaky}/{total}  |  Timeout: {timed_out}/{total}  |  Skipped: {skipped}/{total}",
        failed - timed_out
    )?;

    Ok(path)
}

fn write_conversation_log(
    f: &mut impl Write,
    conversation: &[crate::client::HistoryMessage],
) -> anyhow::Result<()> {
    if conversation.is_empty() {
        writeln!(f, "  (no conversation recorded)")?;
    } else {
        let mut msgs = conversation.to_vec();
        msgs.reverse();
        for msg in &msgs {
            writeln!(f)?;
            writeln!(f, "[{}] {}:", msg.role, msg.created_at)?;
            for line in msg.content.lines() {
                writeln!(f, "  {line}")?;
            }
            if let Some(meta) = &msg.metadata {
                writeln!(f, "  (metadata: {meta})")?;
            }
        }
    }
    Ok(())
}

fn write_events_log(
    f: &mut impl Write,
    events: &[crate::client::AgentEvent],
) -> anyhow::Result<()> {
    if !events.is_empty() {
        writeln!(f)?;
        writeln!(f, "[SSE Events] ({} events)", events.len())?;
        for event in events {
            use crate::client::AgentEvent;
            match event {
                AgentEvent::Classification {
                    delegate,
                    elapsed_ms,
                } => {
                    writeln!(
                        f,
                        "  classification: delegate={delegate} ({elapsed_ms:.0}ms)"
                    )?;
                }
                AgentEvent::ToolCall { iteration, command } => {
                    writeln!(f, "  [iter {iteration}] tool_call: {command}")?;
                }
                AgentEvent::Passed { agent } => {
                    writeln!(f, "  passed: {agent}")?;
                }
                AgentEvent::Message {
                    role,
                    agent,
                    content,
                } => {
                    writeln!(
                        f,
                        "  message [{role}/{}]: {}",
                        agent.as_deref().unwrap_or("humain"),
                        content.chars().take(100).collect::<String>()
                    )?;
                }
                AgentEvent::ToolResult {
                    iteration,
                    exit_code,
                    output,
                } => {
                    writeln!(
                        f,
                        "  [iter {iteration}] tool_result (exit {exit_code}): {output}"
                    )?;
                }
                AgentEvent::PlannerStart => {
                    writeln!(f, "  planner_start")?;
                }
                AgentEvent::PlanStep { step, description } => {
                    writeln!(f, "  plan_step {step}: {description}")?;
                }
                AgentEvent::PlanStepComplete { step, elapsed_ms } => {
                    writeln!(f, "  plan_step_complete {step}: {elapsed_ms:.0}ms")?;
                }
                AgentEvent::LlmCall {
                    role,
                    prompt_tokens,
                    completion_tokens,
                    elapsed_ms,
                } => {
                    writeln!(
                        f,
                        "  llm_call ({role}): {prompt_tokens} in, {completion_tokens} out, {elapsed_ms:.0}ms"
                    )?;
                }
                AgentEvent::Reply { content, .. } => {
                    let preview = truncate(content, 200);
                    writeln!(f, "  reply: {preview}")?;
                }
                AgentEvent::Error { message } => {
                    writeln!(f, "  ERROR: {message}")?;
                }
                AgentEvent::Other(data) => {
                    writeln!(f, "  other: {}", truncate(data, 200))?;
                }
            }
        }
    }
    Ok(())
}

/// Convert a Unix timestamp (seconds since epoch, UTC) to (year, month, day, hour, minute).
fn unix_to_datetime(ts: u64) -> (u64, u64, u64, u64, u64) {
    let secs_per_minute = 60;
    let secs_per_hour = 3600;
    let secs_per_day = 86400;

    let minute = (ts % secs_per_hour) / secs_per_minute;
    let hour = (ts % secs_per_day) / secs_per_hour;

    // Days since epoch
    let mut days = ts / secs_per_day;

    // Compute year
    let mut year = 1970u64;
    loop {
        let days_in_year = if is_leap(year) { 366 } else { 365 };
        if days < days_in_year {
            break;
        }
        days -= days_in_year;
        year += 1;
    }

    // Compute month and day
    let days_in_months: [u64; 12] = if is_leap(year) {
        [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    } else {
        [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    };

    let mut month = 1u64;
    for &dim in &days_in_months {
        if days < dim {
            break;
        }
        days -= dim;
        month += 1;
    }

    let day = days + 1;
    (year, month, day, hour, minute)
}

fn is_leap(y: u64) -> bool {
    (y.is_multiple_of(4) && !y.is_multiple_of(100)) || y.is_multiple_of(400)
}
