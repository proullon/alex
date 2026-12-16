//! Stopping a turn: who asked, and how a running loop notices.

use crate::*;

/// How a turn was started.
///
/// A caller hitting `POST /chat` hands over content that is not in the database
/// yet. The conversation runner, draining messages posted while it was busy,
/// hands over content that already is — and its history must stop short of the
/// very messages it is answering, or the turn sees them twice.
#[derive(Clone, Debug)]
pub(crate) struct TurnSource {
    /// Persist the payload as the user message. False when it is already there.
    pub(crate) persist_user: bool,
    /// How far this agent had read when the turn started. History becomes
    /// what it had read by then plus what it wrote itself, so the messages the
    /// turn is answering are not also in its context.
    ///
    /// Not an `Option` any more. It carried `None` for a direct turn, and the
    /// only direct turns left were `!` commands, which no longer come through
    /// here at all -- they go to `conversation_shell`. Every turn this function
    /// sees is now a runner turn with a cursor.
    pub(crate) read_through: i64,
    /// Author recorded on the reply. `None` is a conversation without an agent.
    pub(crate) agent_id: Option<i64>,
    /// Agents this turn is addressed to, propagated onto the reply so a turn
    /// scoped by an `@mention` does not broadcast again at the next round.
    pub(crate) mentions: Option<Vec<i64>>,
}

/// Cancellation shared by the turn runner, its participant loops and the
/// explicit stop endpoint.  The flag makes cheap polling possible; the
/// notification wakes an inference that is currently waiting on Ollama.
pub(crate) struct TurnCancellation {
    pub(crate) cancelled: AtomicBool,
    pub(crate) changed: tokio::sync::watch::Sender<bool>,
}

impl TurnCancellation {
    pub(crate) fn new() -> Self {
        let (changed, _) = tokio::sync::watch::channel(false);
        Self {
            cancelled: AtomicBool::new(false),
            changed,
        }
    }
    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.changed.send_replace(true);
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub(crate) async fn cancelled_now(&self) {
        // A watch value is sticky and wakes every participant. Notify's
        // `notify_waiters` retained no permit, leaving a race where a waiter
        // created just after cancellation slept forever.
        let mut changed = self.changed.subscribe();
        if self.is_cancelled() {
            return;
        }
        while changed.changed().await.is_ok() {
            if *changed.borrow_and_update() {
                return;
            }
        }
    }
}

pub(crate) static TURN_CANCELLATIONS: std::sync::OnceLock<
    Mutex<HashMap<i64, Arc<TurnCancellation>>>,
> = std::sync::OnceLock::new();

pub(crate) fn turn_cancellations() -> &'static Mutex<HashMap<i64, Arc<TurnCancellation>>> {
    TURN_CANCELLATIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) const TURN_CANCELLED_MESSAGE: &str = "conversation turn cancelled";

pub(crate) fn turn_is_cancelled(conversation_id: i64) -> bool {
    turn_cancellations()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&conversation_id)
        .is_some_and(|cancellation| cancellation.is_cancelled())
}

pub fn signal_turn_cancellation(conversation_id: i64) -> bool {
    let cancellation = turn_cancellations()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&conversation_id)
        .cloned();
    if let Some(cancellation) = cancellation {
        cancellation.cancel();
        true
    } else {
        false
    }
}

/// Stop the turn running on this conversation, if there is one.
///
/// Cooperative: it sets the flag and lets the loop reach its next checkpoint,
/// which is after the inference in flight. Killing mid-inference would leave a
/// half-written file and a conversation whose last message promises work that
/// did not happen — the same reasoning the drain is built on.
pub async fn cancel_turn(state: &Engine, conversation_id: i64, source: &str) -> bool {
    if !signal_turn_cancellation(conversation_id) {
        return false;
    }
    info!(conversation_id, source, "turn cancellation requested");
    let sender = {
        let buses = state.event_buses.lock().unwrap_or_else(|p| p.into_inner());
        buses.get(&conversation_id).cloned()
    };
    emit_inference_event(
        &sender,
        ChatStreamEvent::TurnCancelled {
            conversation_id,
            source: source.to_string(),
        },
    );
    true
}

/// Ask every running turn to stop. Returns how many were asked.
pub async fn cancel_all_turns(state: &Engine, source: &str) -> usize {
    let ids: Vec<i64> = match state.turns.lock() {
        Ok(t) => t.keys().copied().collect(),
        Err(poisoned) => poisoned.into_inner().keys().copied().collect(),
    };
    let mut asked = 0;
    for id in ids {
        if cancel_turn(state, id, source).await {
            asked += 1;
        }
    }
    asked
}

pub async fn cancel_running_turn(state: &Engine, conversation_id: i64) {
    if signal_turn_cancellation(conversation_id) {
        info!(conversation_id, "cancelled in-flight conversation turn");
    }
    if let Err(error) = state.agent.stop(conversation_id).await {
        warn!(conversation_id, error = %error, "failed to stop cancelled agent container");
    }
}

pub(crate) fn cancelled_turn_response() -> (StatusCode, String) {
    (
        StatusCode::REQUEST_TIMEOUT,
        TURN_CANCELLED_MESSAGE.to_string(),
    )
}

/// Ask the daemon to stop: finish what it started, take nothing new.
///
/// **Why a drain and not just `handle.shutdown()`.** The old handler cut the
/// server and called `stop_all()` in the same breath, which kills the
/// containers of turns that were mid-task. A turn here is not a request that
/// returns in milliseconds: it can be several minutes of inference and a dozen
/// tool calls, and cutting it leaves a half-written file and a conversation
/// whose last message promises work that never happened.
pub fn begin_drain(state: &Engine) {
    state
        .draining
        .store(true, std::sync::atomic::Ordering::SeqCst);
}

/// True once the daemon has been asked to stop.
pub fn is_draining(state: &Engine) -> bool {
    state.draining.load(std::sync::atomic::Ordering::SeqCst)
}

/// How many conversations are mid-turn.
///
/// Read off the turn registry rather than a second counter: the registry is
/// already the mutual exclusion for "is a runner going", so a separate count
/// could disagree with it, and the one that disagreed would be the one the
/// shutdown trusted.
pub fn turns_in_flight(state: &Engine) -> usize {
    match state.turns.lock() {
        Ok(t) => t.len(),
        Err(poisoned) => poisoned.into_inner().len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    #[tokio::test]
    async fn cancellation_is_sticky_for_late_waiters() {
        let cancellation = TurnCancellation::new();
        cancellation.cancel();

        tokio::time::timeout(Duration::from_millis(50), cancellation.cancelled_now())
            .await
            .expect("a waiter created after cancel must return immediately");
        assert!(cancellation.is_cancelled());
    }

    #[test]
    fn budget_reset_cannot_clear_cancellation() {
        let cancellation = Arc::new(TurnCancellation::new());
        let mut budget = Budget::with_cancellation(Arc::clone(&cancellation));
        cancellation.cancel();

        budget.reset();

        // The invariant is that reset does not clear it; the message it used to
        // be asked for went with the planner that was the last caller.
        assert!(budget.cancelled());
    }
}
