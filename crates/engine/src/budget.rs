//! What one agent attempt may spend, and what earns more.

use crate::*;

// Agent direct conversation reply token cap
pub(crate) const AGENT_DIRECT_CONVERSATION_NUM_PREDICT_CAP: u32 = 512;

// Agent result synthesis token cap
pub(crate) const AGENT_RESULT_SYNTHESIS_NUM_PREDICT_CAP: u32 = 256;

// Agent planning token cap

/// How deep the inference queue must be before an agent gives up power.
///
/// `queue > 0` until 2026-10-03, which fired on any wait at all. Over two days
/// that was 659 downgrades:
///
/// | queue depth | count | share |
/// |---|---|---|
/// | 1 | 411 | **62.4%** |
/// | 2 | 144 | 21.9% |
/// | 3 | 71 | 10.8% |
/// | 4 | 27 | 4.1% |
/// | 5 | 6 | 0.9% |
///
/// Two thirds fired on a queue of one — one request waiting, which is the
/// normal state of two workers serving three, not congestion. The relief
/// bought is a few seconds; what it costs is the whole turn, because the
/// downgrade lowers `num_predict` and a tool call cut mid-JSON executes
/// nothing. Under pressure the mechanism meant to relieve the GPU hands it
/// twice the work.
///
/// 3 is the p90: past it the queue is unusual rather than structural. This
/// removes 84% of the downgrades and keeps the ones where waiting is real.
pub(crate) const PRESSURE_QUEUE_DEPTH: usize = 3;

/// Tool calls are likewise capped so repeated failed probes become a normal
/// agent failure instead of a several-minute timeout.
///
/// Lowered from 60 on 2026-10-12, with the step budget and in the same ratio.
/// 36 covers 99.6% of the passing attempts since 10-11 and 98.6% of every one
/// in October, so it is a wall for runaways rather than a constraint on work.
/// `63_lawrence_asks_if_it_is_already_done` that day is what the wall is for:
/// 106 consecutive `ls -la /workspace` against a dead container, every one
/// returning `os error 2`, for the full 500 s.
pub const MAX_TOOL_CALLS: usize = 36;

/// What one declared task may spend before it has to say where it is.
///
/// Not a wall -- `MAX_TOOL_CALLS` and `max_llm_steps` are still the wall. This
/// is the point at which an agent must call `declare_task`, which refills it.
/// An agent that cannot say what it is doing next fails here instead of
/// discovering it at the exercise timeout.
///
/// 12 since 2026-10-12, down from 20, which came from 206 exercises of
/// 2026-09-30 and 10-01 and described a system without `question` or
/// `conversation_task`. On the 270 passing attempts since 10-11, 90.4% spend
/// twelve tool calls or fewer; the median spends four.
///
/// Lowering a checkpoint is not lowering a wall: an attempt that wants more
/// says what it is doing and carries on. Roughly one passing attempt in ten
/// now has to declare once, which is the behaviour this constant exists to
/// buy, not a cost.
pub(crate) const TASK_TOOL_CALLS: usize = 12;

/// The same, in model turns. No longer equal to `TASK_TOOL_CALLS`: a turn that
/// spends no tool call is an agent talking to itself, and that is the cheaper
/// symptom to catch, so it gets the tighter number.
///
/// 8 rather than 12 so the checkpoint stays *inside* `DEFAULT_MAX_LLM_STEPS`.
/// At 20 against a ceiling of 12 it could never fire at all -- the turn would
/// hit its wall first and `declare_task` would become dead code. Any future
/// change to the ceiling has to keep this one below it.
pub(crate) const TASK_LLM_STEPS: usize = 8;

/// Consecutive refusals before the turn ends.
///
/// An agent that has been told three times what the only way forward is, and
/// has not taken it, is not going to take it on the fourth. Measured
/// 2026-10-01: one conversation absorbed 16 refusals in a row and another 12,
/// neither ever calling `declare_task`. Ending there is the fail-fast the
/// per-task budget exists for -- a turn that cannot say what it is doing is
/// worth less than the time it would spend not saying it.
pub(crate) const MAX_BUDGET_REFUSALS: usize = 3;

/// The steps a tool call earns, read before the evidence records it.
pub(crate) fn progress_credit(tc: &ToolCall, exit_code: i32, evidence: &AttemptEvidence) -> usize {
    if exit_code != 0 {
        return 0;
    }
    match tc.function.name.as_str() {
        "write_file" if write_path(tc).is_some_and(|p| !evidence.has_written(p)) => {
            NEW_FILE_STEP_CREDIT
        }
        "edit_file" => EDIT_STEP_CREDIT,
        _ => 0,
    }
}

/// Model steps a turn earns for writing a file it had not written before.
///
/// The step budget is 12, and with the question to the planner gone since
/// 0.35.31, an agent working alone gets 12 and the orchestrator's one retry --
/// a hard ceiling. On 2026-10-18 four of the hard exercises (18, 26, 28, 30)
/// stopped on it with one tool call per step, nothing wasted: rustacean and
/// pythoner were writing as many files as gpt-5.2 did in March (15 on 26
/// against its 12) and were cut off in the middle. gpt-5.2 had 50 steps then,
/// and used 21 at the median, 45 at most.
///
/// So writing pays for itself: a new file buys two steps, the one it cost and
/// one more. An agent laying down a project a file every other call keeps
/// going; one that writes nothing for twelve steps stops exactly as before,
/// because the budget measures spinning, not effort.
pub(crate) const NEW_FILE_STEP_CREDIT: usize = 2;

/// Model steps a turn earns for an edit that landed. One: the edit pays for
/// itself and no more, so editing in place costs nothing and buys nothing. A
/// turn that only edits is bounded by `MAX_TOOL_CALLS`, which no credit
/// touches.
pub(crate) const EDIT_STEP_CREDIT: usize = 1;
pub(crate) struct Budget {
    pub(crate) llm_steps: usize,
    pub(crate) tool_calls: usize,
    /// Spent since the last `declare_task`, against [`TASK_TOOL_CALLS`] and
    /// [`TASK_LLM_STEPS`]. Separate from the totals above, which still bound
    /// the whole turn.
    pub(crate) task_tool_calls: usize,
    pub(crate) task_llm_steps: usize,
    /// Ceiling in force right now.
    pub(crate) max_llm_steps: usize,
    /// Ceiling `reset()` restores. Mid-step recovery paths call `reset()`
    /// freely; without a sticky value they would hand a capped step a fresh
    /// full budget, which is exactly how the cap was defeated in run 16h45.
    pub(crate) step_ceiling: usize,
    /// Closed work seen the last time the budget was credited: tasks proven
    /// plus questions answered, as [`closed_work`] counts them.
    ///
    /// Set to what the conversation had already closed when the turn started,
    /// so a turn does not open by cashing in somebody else's work.
    pub(crate) progress_seen: usize,
    /// How many times progress has paid for more steps. Logged, not capped --
    /// see [`Budget::refill_on_progress`].
    pub(crate) refills: usize,
    pub(crate) cancellation: Arc<TurnCancellation>,
}

impl Budget {
    pub(crate) fn new() -> Self {
        Self {
            llm_steps: 0,
            tool_calls: 0,
            task_tool_calls: 0,
            task_llm_steps: 0,
            max_llm_steps: max_llm_steps(),
            step_ceiling: max_llm_steps(),
            progress_seen: 0,
            refills: 0,
            cancellation: Arc::new(TurnCancellation::new()),
        }
    }

    pub(crate) fn with_cancellation(cancellation: Arc<TurnCancellation>) -> Self {
        let mut budget = Self::new();
        budget.cancellation = cancellation;
        budget
    }

    pub(crate) fn cancelled(&self) -> bool {
        self.cancellation.is_cancelled()
    }

    pub(crate) async fn cancelled_now(&self) {
        self.cancellation.cancelled_now().await;
    }

    pub(crate) fn has_llm_steps(&self) -> bool {
        self.llm_steps < self.max_llm_steps
    }

    pub(crate) fn has_tool_calls(&self) -> bool {
        self.tool_calls < MAX_TOOL_CALLS
    }

    pub(crate) fn use_llm_step(&mut self) -> bool {
        if self.llm_steps >= self.max_llm_steps {
            return false;
        }
        self.llm_steps += 1;
        self.task_llm_steps += 1;
        true
    }

    pub(crate) fn use_tool_call(&mut self) -> bool {
        if self.tool_calls >= MAX_TOOL_CALLS {
            return false;
        }
        self.tool_calls += 1;
        self.task_tool_calls += 1;
        true
    }

    /// More turn, bought with work.
    ///
    /// Raises this turn's ceiling rather than refunding: the steps spent stay
    /// spent, and `reset` puts the ceiling back for the next turn.
    pub(crate) fn credit_llm_steps(&mut self, steps: usize) {
        self.max_llm_steps += steps;
    }

    /// Give back the step a turn spent, when that turn did no work.
    ///
    /// Declaring something that is already true is stating a fact, not doing
    /// anything, and charging a model step for it would make an honest
    /// observation cost as much as an action. Saturating, so a refund without
    /// a matching spend cannot wrap the counter.
    pub(crate) fn refund_llm_step(&mut self) {
        self.llm_steps = self.llm_steps.saturating_sub(1);
        self.task_llm_steps = self.task_llm_steps.saturating_sub(1);
    }

    /// Whether the current declared task has spent what it was given.
    ///
    /// True means the agent may only `declare_task` or `finish_task`: say what
    /// it is doing next, or say it is done. Anything else is refused.
    pub(crate) fn task_budget_spent(&self) -> bool {
        self.task_tool_calls >= TASK_TOOL_CALLS || self.task_llm_steps >= TASK_LLM_STEPS
    }

    /// A new declared task starts with a full allowance. The turn totals are
    /// untouched: declaring does not buy more turn, it buys more of this one.
    pub(crate) fn start_task(&mut self) {
        self.task_tool_calls = 0;
        self.task_llm_steps = 0;
    }

    pub(crate) fn reset(&mut self) {
        self.llm_steps = 0;
        self.tool_calls = 0;
        self.task_tool_calls = 0;
        self.task_llm_steps = 0;
        self.max_llm_steps = self.step_ceiling;
    }

    /// Which ceiling is spent, named rather than implied.
    ///
    /// `has_llm_steps()` and `has_tool_calls()` are tested together at the one
    /// place a turn gives up, so the answer existed and was thrown away. It is
    /// the difference between "lower `max_llm_steps`" and "lower
    /// `MAX_TOOL_CALLS`", which is a whole day of argument.
    pub(crate) fn spent_on(&self) -> &'static str {
        match (self.has_llm_steps(), self.has_tool_calls()) {
            (false, false) => "both",
            (false, true) => "llm_steps",
            (true, false) => "tool_calls",
            (true, true) => "neither",
        }
    }

    /// What the conversation had already closed when this turn started.
    ///
    /// Without it the first refill is free, bought with work somebody else
    /// finished before the turn opened.
    pub(crate) fn note_progress_baseline(&mut self, closed: usize) {
        self.progress_seen = closed;
    }

    /// Give the steps back when work has actually closed.
    ///
    /// **The budget is a measure of spinning, not of effort.** A number alone
    /// cannot tell the two apart: twelve steps cuts off an agent that is
    /// closing a task every third step, and still feeds one that has closed
    /// nothing in fifty. So the counter is not a quota to be rationed, it is
    /// the distance since the last thing that worked -- and anything that
    /// works sets it back to zero.
    ///
    /// Closed means proven or answered, counted by [`closed_work`], and the
    /// questions a spent budget asks are excluded there: the planner saying
    /// "carry on" must not be what pays for carrying on.
    ///
    /// Deliberately uncapped. A turn that closes a task every twelve steps is
    /// working, and there is no number of tasks at which that stops being
    /// true; what bounds it is the wall clock the caller already holds, and
    /// the fact that an agent closing nothing stops within one budget.
    pub(crate) fn refill_on_progress(&mut self, closed: usize) -> bool {
        if closed <= self.progress_seen {
            return false;
        }
        self.progress_seen = closed;
        self.refills += 1;
        self.llm_steps = 0;
        self.tool_calls = 0;
        true
    }
}

/// What a spent budget opens its report with.
///
/// A constant because two places depend on the exact words: the question it
/// writes, and [`closed_work`], which has to recognise its own kind to leave
/// it out of the count.
pub(crate) const SPENT_BUDGET_PREFIX: &str = "I ran out of budget before finishing.";

#[cfg(test)]
mod tests {
    use super::*;

    /// A new file buys two steps, a landed edit one, and nothing else buys any.
    ///
    /// On 2026-10-18 four hard exercises stopped on the 12-step ceiling with a
    /// tool call per step and as many files written as gpt-5.2 wrote in March
    /// with 50 steps. Work now pays for more turn; spinning still does not.
    #[test]
    fn writing_a_new_file_buys_steps_and_rewriting_it_does_not() {
        let call = |name: &str, args: serde_json::Value| ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: name.to_string(),
                arguments: args,
            },
        };
        let write = call(
            "write_file",
            serde_json::json!({"path": "/workspace/a.py", "content": "x"}),
        );
        let mut evidence = AttemptEvidence::default();

        assert_eq!(progress_credit(&write, 0, &evidence), NEW_FILE_STEP_CREDIT);
        evidence.record(&write, "File written", 0);
        // The same file again is not progress -- and this has to hold across
        // the orchestrator's retry, which is why it reads the evidence.
        assert_eq!(progress_credit(&write, 0, &evidence), 0);

        let edit = call("edit_file", serde_json::json!({"path": "/workspace/a.py"}));
        assert_eq!(progress_credit(&edit, 0, &evidence), EDIT_STEP_CREDIT);

        // A refused or failed call buys nothing.
        let other = call(
            "write_file",
            serde_json::json!({"path": "/workspace/b.py", "content": "x"}),
        );
        assert_eq!(progress_credit(&other, -1, &evidence), 0);
        assert_eq!(progress_credit(&edit, 1, &evidence), 0);
        // Nor does reading, running, or asking.
        let read = call("read_file", serde_json::json!({"path": "/workspace/a.py"}));
        assert_eq!(progress_credit(&read, 0, &evidence), 0);

        // And the credit raises this turn's ceiling, which `reset` restores.
        let mut budget = Budget::new();
        let ceiling = budget.max_llm_steps;
        while budget.use_llm_step() {}
        assert!(!budget.has_llm_steps());
        budget.credit_llm_steps(NEW_FILE_STEP_CREDIT);
        assert!(
            budget.has_llm_steps(),
            "a credited turn can take another step"
        );
        budget.reset();
        assert_eq!(budget.max_llm_steps, ceiling);
    }

    /// The per-task budget stops everything except declaring or finishing.
    ///
    /// 20 because that is where the two populations separate. Over 206
    /// exercises from 2026-09-30 and 10-01, nine in ten passing runs finished
    /// inside 22 tool calls while the median timeout was at 34 — so this fires
    /// where an agent has stopped working and started thrashing, and almost
    /// never on one that is getting somewhere.
    #[test]
    fn a_spent_task_budget_leaves_only_declaring_and_finishing() {
        let mut budget = Budget::new();
        assert!(!budget.task_budget_spent());
        for _ in 0..crate::TASK_TOOL_CALLS {
            assert!(budget.use_tool_call());
        }
        assert!(budget.task_budget_spent(), "20 calls is the allowance");

        // Declaring refills it, in the same turn: the totals are untouched.
        let spent_before = budget.tool_calls;
        budget.start_task();
        assert!(!budget.task_budget_spent());
        assert_eq!(
            budget.tool_calls, spent_before,
            "declaring buys more of this turn, not more turn"
        );

        // And the turn's own wall is still there behind it.
        while budget.use_tool_call() {
            budget.start_task();
        }
        assert_eq!(budget.tool_calls, crate::MAX_TOOL_CALLS);
    }

    /// Talking to itself spends the allowance too: twenty turns with no tool
    /// call is the same symptom as twenty failed ones.
    #[test]
    fn turns_without_tool_calls_spend_the_task_budget() {
        let mut budget = Budget::new();
        for _ in 0..crate::TASK_LLM_STEPS {
            assert!(budget.use_llm_step());
        }
        assert!(budget.task_budget_spent());
    }

    /// The budget is a distance since the last thing that worked.
    ///
    /// Not a quota: twelve steps cuts off an agent closing a task every third
    /// step and still feeds one that has closed nothing in fifty. So anything
    /// that closes sets the counter back to zero, and only a turn that closes
    /// nothing runs out.
    /// A budget exhaustion names the ceiling that bound it.
    ///
    /// Both are tested in one condition, so the event and the log said only
    /// "exhausted". Over 2026-10-13 all 41 exhaustions came out that way, and
    /// a day was spent arguing about `max_llm_steps` without being able to
    /// check whether it, or `MAX_TOOL_CALLS`, was the wall. The moulinette
    /// renders an unknown event as its raw JSON, so the field reaches the
    /// report without the suite having to learn about it.
    #[test]
    fn an_exhausted_budget_says_which_ceiling() {
        let mut budget = Budget::new();
        assert_eq!(budget.spent_on(), "neither");

        budget.llm_steps = budget.max_llm_steps;
        assert_eq!(budget.spent_on(), "llm_steps");

        budget.llm_steps = 0;
        budget.tool_calls = MAX_TOOL_CALLS;
        assert_eq!(budget.spent_on(), "tool_calls");

        budget.llm_steps = budget.max_llm_steps;
        assert_eq!(budget.spent_on(), "both");

        let rendered = serde_json::to_value(ChatStreamEvent::BudgetExhausted {
            llm_steps_used: 12,
            tool_calls_used: 36,
            limit: "tool_calls".to_string(),
        })
        .expect("serialises");
        assert_eq!(rendered["type"], "budget_exhausted");
        assert_eq!(rendered["limit"], "tool_calls");
    }

    #[test]
    fn progress_credits_the_budget_and_nothing_else_does() {
        let mut budget = Budget::new();
        // The conversation had already closed three things before this turn.
        budget.note_progress_baseline(3);
        for _ in 0..budget.max_llm_steps {
            assert!(budget.use_llm_step());
        }
        assert!(!budget.use_llm_step(), "the budget is spent");

        // Those three are somebody else's work and buy nothing.
        assert!(!budget.refill_on_progress(3));
        // Nor does losing one, which a dropped task would look like.
        assert!(!budget.refill_on_progress(2));

        // A fourth closes: the steps come back.
        assert!(budget.refill_on_progress(4));
        assert_eq!(budget.refills, 1);
        assert!(budget.use_llm_step(), "credited");

        // And the same four do not pay twice.
        budget.llm_steps = budget.max_llm_steps;
        assert!(!budget.refill_on_progress(4));
        assert!(budget.refill_on_progress(5));
        assert_eq!(budget.refills, 2);
    }
}
