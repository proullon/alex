mod auth;
mod client;
mod exercise;
mod metrics;
mod report;
mod runner;

use anyhow::{Context, Result, bail};
use clap::Parser;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::task::JoinSet;

use client::Client;
use exercise::ExerciseFile;
use runner::{ExerciseResult, ExerciseStatus};

/// Retries attempted after a non-timeout failure.
const MAX_RETRIES: usize = 4;
/// Successful retries required to call the exercise a PASS. One success is
/// FLAKY: on a suite this noisy, a single lucky run is not evidence.
const SUCCESSES_FOR_PASS: usize = 2;
/// Exercises run at once by default.
///
/// One, deliberately: every report in `analysis/` was measured sequentially,
/// and silently changing what a bare `moulinette` means would make the whole
/// archive incomparable. Raise it per run with `--concurrency`, which the
/// report records.
const EXERCISE_CONCURRENCY: usize = 1;

/// Benchmark conversations are disposable just like Moulinette's own runs.
/// Keep this title-based because older benchmark conversations predate any
/// dedicated metadata field.
fn is_disposable_conversation(title: &str) -> bool {
    let normalized = title.to_ascii_lowercase().replace(['_', ' '], "-");
    normalized.starts_with("moulinette-")
        || normalized.contains("ifeval")
        || normalized.contains("terminal-bench")
}

#[derive(Parser)]
#[command(name = "moulinette", about = "Exercise runner for Alex coding agent")]
struct Cli {
    /// alexd base URL
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    url: String,

    /// Run a single exercise by ID (e.g. 01_echo)
    #[arg(long)]
    exercise: Option<String>,

    /// Run a subset of exercises by number: comma-separated, with optional ranges (e.g. "1,5,25-31")
    #[arg(long)]
    exercises: Option<String>,

    /// Directory containing exercise TOML files
    #[arg(long, default_value = "moulinette/exercises")]
    exercises_dir: PathBuf,

    /// Stop running after the first failure
    #[arg(long)]
    stop_on_failure: bool,

    /// Output results as JSON
    #[arg(long)]
    json: bool,

    /// Directory to write the report file (default: analysis/)
    #[arg(long, default_value = "analysis")]
    output_dir: PathBuf,

    /// LLM backend (e.g. ollama, openai)
    #[arg(long)]
    backend: Option<String>,

    /// LLM model name (e.g. gpt-4.1-mini, llama3.1)
    #[arg(long)]
    model: Option<String>,

    /// Maximum planner recursion depth (default: 2, 0 disables recursive planning)
    #[arg(long)]
    max_planner_depth: Option<u32>,

    /// Exercises to run at once.
    ///
    /// What it buys depends entirely on the endpoint pool. With one worker the
    /// pool serialises inference, so concurrency only recovers the wall clock
    /// that is *not* inference — container lifecycle, file tools, daemon work,
    /// measured at some 14%. With several workers the exercises land on
    /// different GPUs and the inference itself overlaps.
    #[arg(long, default_value_t = EXERCISE_CONCURRENCY)]
    concurrency: usize,

    /// Cap on the coding agent's context window, applied to the daemon before
    /// the run (e.g. 16384, 32768, 65536). Global and persisted, so it stays
    /// in force until something changes it again.
    #[arg(long)]
    max_ctx: Option<u32>,
}

/// Parse a subset spec like "1,5,25-31" into a set of exercise numbers.
fn parse_exercise_subset(spec: &str) -> Result<std::collections::HashSet<u32>> {
    let mut nums = std::collections::HashSet::new();
    for part in spec.split(',') {
        let part = part.trim();
        if let Some((start, end)) = part.split_once('-') {
            let start: u32 = start
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid range start: {start:?}"))?;
            let end: u32 = end
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid range end: {end:?}"))?;
            if start > end {
                bail!("Invalid range: {start}-{end}");
            }
            for n in start..=end {
                nums.insert(n);
            }
        } else {
            let n: u32 = part
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid exercise number: {part:?}"))?;
            nums.insert(n);
        }
    }
    Ok(nums)
}

/// Delete leftover continuity task subtrees from previous moulinette runs.
/// Matches root tasks named "moulinette-test-*" or "moulinette-continuity-test".
/// Deletes leaves first (bottom-up) since the API rejects deleting parents with children.
async fn cleanup_continuity_tasks() {
    let continuity_url =
        std::env::var("CONTINUITY_API").unwrap_or_else(|_| "http://127.0.0.1:3000".to_string());

    let http = auth::continuity_client();

    // Fetch all tasks
    let tasks: Vec<serde_json::Value> = match http
        .get(format!("{continuity_url}/tasks/all"))
        .send()
        .await
        .and_then(|r| r.error_for_status())
    {
        Ok(resp) => match resp.json().await {
            Ok(t) => t,
            Err(e) => {
                eprintln!("Warning: could not parse continuity tasks: {e}");
                return;
            }
        },
        Err(e) => {
            eprintln!("Warning: could not fetch continuity tasks: {e}");
            return;
        }
    };

    // Build parent→children map and find root tasks to delete
    let mut children_map: HashMap<String, Vec<String>> = HashMap::new();
    let mut roots_to_delete: Vec<String> = Vec::new();

    for task in &tasks {
        let id = task["id"].as_str().unwrap_or_default().to_string();
        let name = task["name"].as_str().unwrap_or_default();
        let parent = task["parent"].as_str().unwrap_or_default().to_string();

        if !parent.is_empty() {
            children_map.entry(parent).or_default().push(id.clone());
        }

        if name.starts_with("moulinette-test-")
            || name.starts_with("moulinette-project-")
            || name == "moulinette-continuity-test"
        {
            roots_to_delete.push(id);
        }
    }

    if roots_to_delete.is_empty() {
        return;
    }

    // Collect all task IDs in the subtrees (BFS from roots)
    let mut to_delete: HashSet<String> = HashSet::new();
    let mut queue = roots_to_delete.clone();
    while let Some(id) = queue.pop() {
        to_delete.insert(id.clone());
        if let Some(kids) = children_map.get(&id) {
            for kid in kids {
                if to_delete.insert(kid.clone()) {
                    queue.push(kid.clone());
                }
            }
        }
    }

    // Topological delete: leaves first. A leaf has no children in to_delete.
    let mut deleted = 0usize;
    while !to_delete.is_empty() {
        let leaves: Vec<String> = to_delete
            .iter()
            .filter(|id| {
                children_map
                    .get(*id)
                    .map(|kids| kids.iter().all(|k| !to_delete.contains(k)))
                    .unwrap_or(true)
            })
            .cloned()
            .collect();

        if leaves.is_empty() {
            eprintln!(
                "Warning: continuity cleanup stuck with {} tasks remaining",
                to_delete.len()
            );
            break;
        }

        for id in &leaves {
            match http
                .delete(format!("{continuity_url}/tasks/{id}"))
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => {
                    deleted += 1;
                }
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    eprintln!("Warning: DELETE continuity task {id} failed ({status}): {body}");
                }
                Err(e) => {
                    eprintln!("Warning: DELETE continuity task {id}: {e}");
                }
            }
            to_delete.remove(id);
        }
    }

    if deleted > 0 {
        eprintln!("Cleaned up {deleted} leftover continuity tasks");
    }
}

/// Everything an exercise task needs from the CLI, cloned once and shared.
struct RunOpts {
    backend: Option<String>,
    model: Option<String>,
    exercises_dir: PathBuf,
    max_planner_depth: Option<u32>,
    /// `--json` suppresses the human progress lines; the report is the output.
    quiet: bool,
}

/// One exercise: first attempt, then retries, returning what goes in the report.
///
/// Progress is accumulated and printed as one line when the exercise finishes.
/// The sequential version printed it piecewise (`Running 27...`, ` FAIL,
/// retrying...`, ` ok1`) which reads well only because nothing else is running:
/// with several exercises in flight the fragments interleave into nonsense.
async fn run_with_retries(
    client: &Client,
    ex: &ExerciseFile,
    opts: &RunOpts,
) -> Result<ExerciseResult> {
    let attempt_once = || {
        runner::run_exercise(
            client,
            ex,
            opts.backend.as_deref(),
            opts.model.as_deref(),
            &opts.exercises_dir,
            opts.max_planner_depth,
        )
    };

    let mut line = format!("  {}", ex.exercise.id);
    let result = attempt_once().await?;

    // Retry on non-timeout FAIL.
    //
    // A single retry could only distinguish "failed twice" from "passed once",
    // which says little about a suite this noisy. Retrying up to MAX_RETRIES
    // times and requiring SUCCESSES_FOR_PASS wins separates a genuine pass from
    // a lucky one: 2+ successes is PASS, exactly 1 is FLAKY, none is FAIL.
    //
    // Timeouts are never retried, and a timeout *during* retries stops the
    // loop — at ~730s each they would dominate the run without telling us
    // anything a failure has not already said.
    /// `agent/validation/teardown`, omitted when nothing was measured.
    fn phases(result: &ExerciseResult) -> String {
        let total = result.agent_secs + result.validation_secs + result.teardown_secs;
        if total < 0.05 {
            return String::new();
        }
        format!(
            " = setup {:.0} + agent {:.0} + valid {:.0} + teardown {:.0}{}",
            result.setup_secs,
            result.agent_secs,
            result.validation_secs,
            result.teardown_secs,
            // Earlier attempts are in the total and in none of the phases, so
            // a retried exercise looked like a minute of wall clock nobody
            // spent. Named rather than folded in: two attempts of six minutes
            // is a different fact from one of twelve.
            if result.retry_first_elapsed_secs > 0.0 {
                format!(" + retried {:.0}", result.retry_first_elapsed_secs)
            } else {
                String::new()
            }
        )
    }

    let is_non_timeout_fail =
        matches!(&result.status, ExerciseStatus::Fail(d) if !d.contains("timed out"));
    if !is_non_timeout_fail {
        match &result.status {
            // The breakdown, not just the total: a total says an exercise was
            // slow, and the phases say which part of it was.
            ExerciseStatus::Pass => {
                line.push_str(&format!(
                    " PASS ({:.1}s{})",
                    result.elapsed_secs,
                    phases(&result)
                ));
            }
            ExerciseStatus::Fail(_) => {
                line.push_str(&format!(
                    " FAIL ({:.1}s{})",
                    result.elapsed_secs,
                    phases(&result)
                ));
            }
            ExerciseStatus::Flaky(_) => unreachable!("a single attempt is never flaky"),
            ExerciseStatus::Skipped => line.push_str(" SKIP"),
        }
        if !opts.quiet {
            eprintln!("{line}");
        }
        return Ok(result);
    }

    line.push_str(" FAIL, retrying...");
    let first_result = result;
    let first_detail = match &first_result.status {
        ExerciseStatus::Fail(d) => d.clone(),
        _ => unreachable!("guarded by is_non_timeout_fail"),
    };

    let mut total_elapsed = first_result.elapsed_secs;
    let mut successes = 0usize;
    let mut last_success: Option<ExerciseResult> = None;
    let mut attempts = 1usize;

    for attempt in 1..=MAX_RETRIES {
        let retry_result = attempt_once().await?;
        attempts += 1;
        total_elapsed += retry_result.elapsed_secs;
        let timed_out =
            matches!(&retry_result.status, ExerciseStatus::Fail(d) if d.contains("timed out"));

        match retry_result.status {
            ExerciseStatus::Pass => {
                successes += 1;
                line.push_str(&format!(" ok{attempt}"));
                last_success = Some(retry_result);
                if successes >= SUCCESSES_FOR_PASS {
                    break;
                }
            }
            _ => {
                line.push_str(&format!(" x{attempt}"));
                if timed_out {
                    break;
                }
            }
        }
    }

    // The successful run is the interesting artifact when there is one;
    // otherwise keep the first failure. When a retry succeeded, run 1 is
    // carried alongside it so both sides stay inspectable in the report.
    let mut final_result = match last_success {
        Some(mut r) => {
            r.retry_first_elapsed_secs = first_result.elapsed_secs;
            r.retry_first_conversation = first_result.conversation;
            r.retry_first_events = first_result.events;
            r
        }
        None => first_result,
    };
    final_result.status = if successes >= SUCCESSES_FOR_PASS {
        ExerciseStatus::Pass
    } else if successes == 1 {
        ExerciseStatus::Flaky(first_detail)
    } else {
        ExerciseStatus::Fail(first_detail)
    };
    let label = match &final_result.status {
        ExerciseStatus::Pass => "PASS",
        ExerciseStatus::Flaky(_) => "FLAKY",
        _ => "FAIL",
    };
    line.push_str(&format!(
        " {label} ({successes}/{} ok over {attempts} runs, {:.1}s)",
        attempts - 1,
        total_elapsed
    ));
    if !opts.quiet {
        eprintln!("{line}");
    }
    final_result.elapsed_secs = total_elapsed;
    Ok(final_result)
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    // Wall clock for the whole run. The summary's `total_elapsed_secs` is
    // the *sum* of the exercises, which equals the wall clock only when
    // they run one at a time -- so the report could not say what
    // concurrency actually bought, which is the one thing it is for.
    let run_start = std::time::Instant::now();
    let client = Client::new(&cli.url);

    // Clean up leftover continuity tasks from previous runs
    cleanup_continuity_tasks().await;

    // Clean up leftover moulinette conversations (and their containers/volumes)
    match client.list_conversations().await {
        Ok(conversations) => {
            for conv in conversations {
                if is_disposable_conversation(&conv.title)
                    && let Err(e) = client.delete_conversation(conv.id).await
                {
                    eprintln!("Warning: failed to delete conversation {}: {e}", conv.id);
                }
            }
        }
        Err(e) => eprintln!("Warning: could not list conversations for cleanup: {e}"),
    }

    let exercises = exercise::load_all_exercises(&cli.exercises_dir)?;
    if exercises.is_empty() {
        bail!("No exercises found in {}", cli.exercises_dir.display());
    }

    // Filter exercises if requested
    let exercises: Vec<_> = if let Some(target) = &cli.exercise {
        let filtered: Vec<_> = exercises
            .into_iter()
            .filter(|e| e.exercise.id == *target)
            .collect();
        if filtered.is_empty() {
            bail!("Exercise {target:?} not found");
        }
        filtered
    } else if let Some(subset) = &cli.exercises {
        let nums = parse_exercise_subset(subset)?;
        let filtered: Vec<_> = exercises
            .into_iter()
            .filter(|e| {
                // Extract leading number from exercise ID (e.g. "25_continuity_recap" -> 25)
                e.exercise
                    .id
                    .split('_')
                    .next()
                    .and_then(|n| n.parse::<u32>().ok())
                    .map(|n| nums.contains(&n))
                    .unwrap_or(false)
            })
            .collect();
        if filtered.is_empty() {
            bail!("No exercises matched subset {subset:?}");
        }
        filtered
    } else {
        exercises
    };

    // Apply the context cap before reading the status, so the report header
    // describes the run rather than the daemon's previous configuration.
    // Fatal on failure: a suite that quietly ran at the wrong window is a
    // measurement that will be compared against the others as if it were valid.
    if let Some(v) = cli.max_ctx {
        client
            .set_coding_agent_max_ctx(v)
            .await
            .context("setting the coding agent context cap")?;
        if !cli.json {
            eprintln!("coding_agent_max_ctx set to {v}");
        }
    }

    // Fetch daemon configuration for report header
    let server_status = match client.status().await {
        Ok(s) => Some(s),
        Err(e) => {
            eprintln!("Warning: could not fetch server status: {e}");
            None
        }
    };

    // The daemon's own version, which is not the moulinette's: the report
    // header carries `CARGO_PKG_VERSION`, the version of *this binary*, and on
    // 2026-10-13 a report headed `v0.35.11` described a daemon that had not
    // been upgraded.
    //
    // Re-read between exercises. A push to main redeploys alexd since 0.35.18,
    // and a restart is seconds: if no request happens to land in that window
    // the run never sees an error, carries on, and produces one report for
    // results that came from two versions. Stopping is the only honest answer
    // -- surviving the restart would make the mixture invisible instead of
    // loud.
    let daemon_version = server_status
        .as_ref()
        .and_then(|s| s.get("version"))
        .and_then(|v| v.as_str())
        .map(str::to_owned);
    if let Some(version) = &daemon_version
        && !cli.json
    {
        eprintln!("  alexd {version}");
    }

    let total = exercises.len();
    let stop_on_failure = cli.stop_on_failure;
    let mut interrupted = false;

    // Exercises are independent: each owns its conversation, its container and
    // its event collector, so concurrent runs share nothing mutable.
    //
    // The unit of concurrency is the whole first-attempt-plus-retries pipeline,
    // not a single attempt. An exercise that burns four retries must not hold
    // back the ones queued behind it, and retries of the *same* exercise stay
    // sequential because each one is evidence about the previous.
    //
    // Measured 2026-09-17 on the two-worker pool (desktop + laptop, both with
    // qwen3.5:9b resident): exercises 1 and 3 at concurrency 2 summed 111.0s of
    // work and the run took 75.2s. The gain is the second GPU, not scheduling
    // cleverness — on a single worker the pool serialises inference and only
    // the ~14% that is not inference overlaps.
    //
    // `--stop-on-failure` promises that nothing runs after the first failure.
    // With N in flight, N-1 exercises past the failing one have already
    // started, so the flag would be a lie. Honour the flag over the knob.
    let concurrency = if stop_on_failure && cli.concurrency > 1 {
        if !cli.json {
            eprintln!("--stop-on-failure runs one exercise at a time; ignoring --concurrency");
        }
        1
    } else {
        cli.concurrency.max(1)
    };

    let opts = Arc::new(RunOpts {
        backend: cli.backend.clone(),
        model: cli.model.clone(),
        exercises_dir: cli.exercises_dir.clone(),
        max_planner_depth: cli.max_planner_depth,
        quiet: cli.json,
    });
    let client = Arc::new(client);
    let exercises = Arc::new(exercises);

    if !cli.json && concurrency > 1 {
        eprintln!("  running {concurrency} exercises at a time");
    }

    // Tasks finish out of order; the index restores input order afterwards so
    // the report is identical whatever the scheduling did.
    let mut indexed: Vec<(usize, ExerciseResult)> = Vec::new();
    let mut tasks: JoinSet<(usize, Result<ExerciseResult>)> = JoinSet::new();
    let mut next = 0usize;
    let mut stopping = false;

    let spawn_at = |tasks: &mut JoinSet<(usize, Result<ExerciseResult>)>, idx: usize| {
        let client = Arc::clone(&client);
        let exercises = Arc::clone(&exercises);
        let opts = Arc::clone(&opts);
        tasks.spawn(async move {
            let result = run_with_retries(&client, &exercises[idx], &opts).await;
            (idx, result)
        });
    };

    while next < total && tasks.len() < concurrency {
        spawn_at(&mut tasks, next);
        next += 1;
    }

    while !tasks.is_empty() {
        tokio::select! {
            joined = tasks.join_next() => {
                let Some(joined) = joined else { break };
                let (idx, result) = match joined {
                    Ok(v) => v,
                    // Only our own abort_all cancels a task, and that path has
                    // already set `interrupted` and broken out.
                    Err(e) if e.is_cancelled() => continue,
                    Err(e) => return Err(e).context("exercise task panicked"),
                };
                // An exercise that returns an error used to abort the whole
                // process through `?`, past the report. On 2026-10-14 a push
                // to main redeployed alexd -- it does on every push since
                // 0.35.18 -- and the restart killed the run on
                // `POST /conversations: Connection refused`. Forty minutes of
                // GPU, 302 inferences and every exercise already measured went
                // with it, because the only path that writes the report is the
                // one below.
                //
                // So an error ends the run the way Ctrl-C does: wind up what
                // is still running, keep what is already measured, and record
                // the exercise that died with the error that killed it.
                let result = match result {
                    Ok(result) => result,
                    Err(error) => {
                        interrupted = true;
                        let detail = format!("the run stopped here: {error:#}");
                        eprintln!("\n{}: {detail}", exercises[idx].exercise.id);
                        let live = runner::live_conversation_ids();
                        if !live.is_empty() {
                            eprintln!("asking {} running exercise(s) to stop...", live.len());
                            for id in live {
                                let _ = client.cancel_turn(id).await;
                            }
                        }
                        tasks.abort_all();
                        indexed.push((idx, runner::stopped(&exercises[idx], detail)));
                        break;
                    }
                };
                let failed = matches!(result.status, ExerciseStatus::Fail(_));
                indexed.push((idx, result));

                if failed && stop_on_failure {
                    stopping = true;
                }
                // Asked here rather than on a timer: between two exercises is
                // the one moment where stopping costs nothing already spent.
                if !stopping
                    && let Some(expected) = &daemon_version
                    && let Some(found) = client.daemon_version().await
                    && &found != expected
                {
                    stopping = true;
                    interrupted = true;
                    eprintln!(
                        "\nalexd changed under the run: {expected} -> {found}. \
                         Stopping; what follows would not be the same measurement."
                    );
                }
                if !stopping && next < total {
                    spawn_at(&mut tasks, next);
                    next += 1;
                }
            }
            _ = tokio::signal::ctrl_c() => {
                interrupted = true;
                // Aborting the task stops this process waiting; it does not
                // stop the daemon working. Every conversation still mid-turn
                // is asked to wind up first — cooperatively, so each agent
                // finishes the inference it is in and reports what it did
                // rather than being left running for nobody.
                let live = runner::live_conversation_ids();
                eprintln!(
                    "\nCtrl-C received, asking {} running exercise(s) to stop...",
                    live.len()
                );
                for id in live {
                    let _ = client.cancel_turn(id).await;
                }
                // The containers and conversations themselves are left for the
                // next run's cleanup, which collects them by title.
                tasks.abort_all();
                break;
            }
        }
    }

    indexed.sort_by_key(|(idx, _)| *idx);
    let results: Vec<ExerciseResult> = indexed.into_iter().map(|(_, r)| r).collect();

    if cli.json {
        report::print_json(&results, total);
    } else {
        report::print_table(&results, total, run_start.elapsed().as_secs_f64());
    }

    // Write report files (text + JSON share the same timestamp)
    let ts = report::ReportTimestamp::now();
    let report_path = report::write_report(
        &results,
        total,
        &cli.output_dir,
        server_status.as_ref(),
        cli.backend.as_deref(),
        cli.model.as_deref(),
        cli.max_planner_depth,
        concurrency,
        &ts,
    )?;
    let json_path = report::write_json_report(
        &results,
        total,
        &cli.output_dir,
        server_status.as_ref(),
        cli.backend.as_deref(),
        cli.model.as_deref(),
        cli.max_planner_depth,
        concurrency,
        &ts,
        run_start.elapsed().as_secs_f64(),
    )?;
    eprintln!("\nReport written to {}", report_path.display());
    eprintln!("JSON written to {}", json_path.display());

    if interrupted {
        std::process::exit(130);
    }

    let any_failed = results
        .iter()
        .any(|r| matches!(r.status, ExerciseStatus::Fail(_)));
    if any_failed {
        std::process::exit(1);
    }

    Ok(())
}
