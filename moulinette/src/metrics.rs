use std::collections::HashSet;

use crate::client::AgentEvent;

#[derive(Debug, Clone)]
pub struct InferenceStats {
    pub elapsed_ms: Vec<f64>,
    pub prompt_tokens: Vec<u32>,
    pub completion_tokens: Vec<u32>,
}

impl InferenceStats {
    fn new() -> Self {
        Self {
            elapsed_ms: Vec::new(),
            prompt_tokens: Vec::new(),
            completion_tokens: Vec::new(),
        }
    }

    fn push(&mut self, elapsed_ms: f64, prompt_tokens: u32, completion_tokens: u32) {
        self.elapsed_ms.push(elapsed_ms);
        self.prompt_tokens.push(prompt_tokens);
        self.completion_tokens.push(completion_tokens);
    }

    pub fn count(&self) -> usize {
        self.elapsed_ms.len()
    }

    pub fn avg_elapsed_ms(&self) -> f64 {
        if self.elapsed_ms.is_empty() {
            return 0.0;
        }
        self.elapsed_ms.iter().sum::<f64>() / self.elapsed_ms.len() as f64
    }

    pub fn p95_elapsed_ms(&self) -> f64 {
        percentile_f64(&self.elapsed_ms, 95.0)
    }

    pub fn avg_prompt_tokens(&self) -> f64 {
        if self.prompt_tokens.is_empty() {
            return 0.0;
        }
        self.prompt_tokens.iter().map(|v| *v as f64).sum::<f64>() / self.prompt_tokens.len() as f64
    }

    pub fn p95_prompt_tokens(&self) -> u32 {
        percentile_u32(&self.prompt_tokens, 95.0)
    }

    pub fn avg_completion_tokens(&self) -> f64 {
        if self.completion_tokens.is_empty() {
            return 0.0;
        }
        self.completion_tokens
            .iter()
            .map(|v| *v as f64)
            .sum::<f64>()
            / self.completion_tokens.len() as f64
    }

    pub fn p95_completion_tokens(&self) -> u32 {
        percentile_u32(&self.completion_tokens, 95.0)
    }
}

fn percentile_f64(data: &[f64], pct: f64) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((pct / 100.0) * (sorted.len() as f64 - 1.0)).ceil() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn percentile_u32(data: &[u32], pct: f64) -> u32 {
    if data.is_empty() {
        return 0;
    }
    let mut sorted = data.to_vec();
    sorted.sort();
    let idx = ((pct / 100.0) * (sorted.len() as f64 - 1.0)).ceil() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Debug, Clone)]
pub struct ExerciseMetrics {
    pub edit_total: usize,
    pub edit_success: usize,
    pub edit_not_found: usize,
    pub edit_ambiguous: usize,
    pub churn: usize,
    pub planner_calls: usize,
    pub read_file_calls: usize,
    pub find_block_calls: usize,
    pub continuity_calls: usize,
    pub redundant_reads: usize,
    pub fblock_after_read: usize,
    pub read_after_fblock: usize,
    pub delegated: bool,
    pub inference: InferenceStats,
}

impl ExerciseMetrics {
    pub fn edit_success_rate(&self) -> f64 {
        if self.edit_total == 0 {
            return 0.0;
        }
        self.edit_success as f64 / self.edit_total as f64
    }

    pub fn ambiguity_rate(&self) -> f64 {
        if self.edit_total == 0 {
            return 0.0;
        }
        (self.edit_not_found + self.edit_ambiguous) as f64 / self.edit_total as f64
    }
}

pub fn compute_metrics(events: &[AgentEvent]) -> ExerciseMetrics {
    let mut edit_total = 0usize;
    let mut edit_success = 0usize;
    let mut edit_not_found = 0usize;
    let mut edit_ambiguous = 0usize;
    let mut churn = 0usize;
    let mut planner_calls = 0usize;
    let mut read_file_calls = 0usize;
    let mut find_block_calls = 0usize;
    let mut continuity_calls = 0usize;
    let mut redundant_reads = 0usize;
    let mut fblock_after_read = 0usize;
    let mut read_after_fblock = 0usize;
    let mut delegated = false;
    let mut inference = InferenceStats::new();

    // Track which paths have been read_file'd or find_block'd
    let mut read_paths: HashSet<String> = HashSet::new();
    let mut fblock_paths: HashSet<String> = HashSet::new();

    // Collect tool calls and results by iteration for pairing
    let mut pending_edits: Vec<usize> = Vec::new(); // iterations with edit_file calls

    for event in events {
        match event {
            AgentEvent::Classification { delegate, .. } => {
                delegated = *delegate;
            }
            AgentEvent::ToolCall { iteration, command } => {
                if command.starts_with("edit_file") {
                    edit_total += 1;
                    churn += 1;
                    pending_edits.push(*iteration);
                } else if command.starts_with("write_file") || command.starts_with("writer") {
                    churn += 1;
                }
                if command.starts_with("read_file") {
                    read_file_calls += 1;
                    let path = command.strip_prefix("read_file ").unwrap_or("").to_string();
                    if !path.is_empty() {
                        if read_paths.contains(&path) {
                            redundant_reads += 1;
                        }
                        if fblock_paths.contains(&path) {
                            read_after_fblock += 1;
                        }
                        read_paths.insert(path);
                    }
                } else if command.starts_with("find_block") {
                    find_block_calls += 1;
                    // "find_block /path 'query'" — extract path (second token)
                    let rest = command.strip_prefix("find_block ").unwrap_or("");
                    let path = rest.split_whitespace().next().unwrap_or("").to_string();
                    if !path.is_empty() {
                        if read_paths.contains(&path) {
                            fblock_after_read += 1;
                        }
                        fblock_paths.insert(path);
                    }
                } else if command.starts_with("continuity") {
                    continuity_calls += 1;
                }
            }
            AgentEvent::ToolResult {
                iteration,
                exit_code,
                output,
            } => {
                if pending_edits.contains(iteration) {
                    pending_edits.retain(|i| i != iteration);
                    if *exit_code == 0 {
                        edit_success += 1;
                    } else {
                        let lower = output.to_lowercase();
                        if lower.contains("not found") {
                            edit_not_found += 1;
                        } else if lower.contains("found") && lower.contains("times") {
                            edit_ambiguous += 1;
                        }
                    }
                }
            }
            AgentEvent::PlannerStart => {
                planner_calls += 1;
            }
            AgentEvent::LlmCall {
                elapsed_ms,
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                inference.push(*elapsed_ms, *prompt_tokens, *completion_tokens);
            }
            _ => {}
        }
    }

    ExerciseMetrics {
        edit_total,
        edit_success,
        edit_not_found,
        edit_ambiguous,
        churn,
        planner_calls,
        read_file_calls,
        find_block_calls,
        continuity_calls,
        redundant_reads,
        fblock_after_read,
        read_after_fblock,
        delegated,
        inference,
    }
}
