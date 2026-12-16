use serde::Serialize;
use sqlx::{Result, prelude::FromRow};
use tracing::{debug, warn};

use crate::Database;

/// A task on a conversation: what someone said would be done, and what proves it.
///
/// `scope` separates two lifetimes that share every column. `turn` is the
/// promise of proof an agent makes to itself, replayed into its prompt each
/// turn and dead when the task is. `conversation` is a unit of work put on the
/// conversation — by alex, lawrence or the planner — for an agent to pick up,
/// and it outlives any single loop.
///
/// `created_by` and `assigned_to` are both agent *names* and both matter:
/// lawrence can put a task on the conversation for rustacean, and the list has
/// to say who asked as well as who owes.
/// What a new task needs, named rather than positional.
///
/// Four `&str` in a row is a signature where two can be swapped and nothing
/// says so — `title` and `check_command` are both strings and both plausible
/// in either slot. The field names make the call site read like the row it
/// writes.
pub struct NewConversationTask<'a> {
    pub conversation_id: i64,
    pub scope: &'a str,
    pub title: &'a str,
    pub details: Option<&'a str>,
    pub check_command: &'a str,
    pub check_tool: Option<&'a str>,
    pub check_args: Option<&'a str>,
    pub expected_output: Option<&'a str>,
    pub created_by: &'a str,
    pub assigned_to: Option<&'a str>,
    /// `task` or `question`. Defaulted by the column, so a caller that does
    /// not care about the distinction sets `TASK_KIND_TASK` and reads the same.
    pub kind: &'a str,
}

#[derive(Serialize, FromRow, Debug, Clone)]
pub struct ConversationTask {
    pub id: i64,
    pub conversation_id: i64,
    pub scope: String,
    pub title: String,
    /// The self-contained context whoever picks this up will need: absolute
    /// paths, signatures, expected values. The planner writes it because the
    /// agent that takes the task never sees the request that produced it.
    pub details: Option<String>,
    pub check_command: String,
    /// The tool that proves this task, when the proof is a tool call rather
    /// than a shell line. Exclusive with `check_command`.
    pub check_tool: Option<String>,
    /// That tool's arguments, as the JSON object the tool takes.
    pub check_args: Option<String>,
    pub expected_output: Option<String>,
    pub status: String,
    pub created_by: String,
    pub assigned_to: Option<String>,
    pub created_at: String,
    pub proven_at: Option<String>,
    /// `task` or `question`. A question is a task in every structural way --
    /// an owner, an ordering, a terminal state -- and differs only in how it
    /// closes: somebody writes an answer instead of a tool proving something.
    /// Sharing the table is what lets `after` order a plan behind a question
    /// and lets the conveyor wake the asker when the answer lands.
    pub kind: String,
    /// What was answered, for a question. `None` while it is still open.
    pub answer: Option<String>,
}

/// Task lifetimes. The strings are the column values; nothing parses them back
/// into an enum because SQL filters on them directly.
pub const TASK_SCOPE_TURN: &str = "turn";
pub const TASK_SCOPE_CONVERSATION: &str = "conversation";

pub const TASK_STATUS_OPEN: &str = "open";
pub const TASK_STATUS_PROVEN: &str = "proven";
pub const TASK_STATUS_ABANDONED: &str = "abandoned";
/// A question that has been answered. Distinct from `proven` because nothing
/// was proved: somebody said something. Any status other than `open` clears a
/// blocker, so an answered question releases whatever waited on it.
pub const TASK_STATUS_ANSWERED: &str = "answered";
pub const TASK_KIND_TASK: &str = "task";
pub const TASK_KIND_QUESTION: &str = "question";

impl Database {
    /// Record a task on a conversation and return it with its id.
    pub async fn add_conversation_task(
        &self,
        new: NewConversationTask<'_>,
    ) -> Result<ConversationTask> {
        let NewConversationTask {
            conversation_id,
            scope,
            title,
            details,
            check_command,
            check_tool,
            check_args,
            expected_output,
            created_by,
            assigned_to,
            kind,
        } = new;
        debug!(conversation_id, scope, title, "db: add_conversation_task");
        let task = sqlx::query_as::<_, ConversationTask>(
            "INSERT INTO conversation_tasks
                 (conversation_id, scope, title, details, check_command, check_tool,
                  check_args, expected_output, status, created_by, assigned_to, kind)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
             RETURNING id, conversation_id, scope, title, details, check_command,
                       check_tool, check_args, expected_output,
                       status, created_by, assigned_to, created_at, proven_at, kind, answer",
        )
        .bind(conversation_id)
        .bind(scope)
        .bind(title)
        .bind(details)
        .bind(check_command)
        .bind(check_tool)
        .bind(check_args)
        .bind(expected_output)
        .bind(TASK_STATUS_OPEN)
        .bind(created_by)
        .bind(assigned_to)
        .bind(kind)
        .fetch_one(&self.pool)
        .await?;
        Ok(task)
    }

    /// Every task on a conversation, oldest first.
    ///
    /// Not filtered by scope or status: the clients show all of them, and an
    /// agent reading its own list needs the proven ones to know what it no
    /// longer has to do. Callers that want one slice filter it themselves,
    /// which keeps the one query honest about what it returns.
    pub async fn list_conversation_tasks(
        &self,
        conversation_id: i64,
    ) -> Result<Vec<ConversationTask>> {
        debug!(conversation_id, "db: list_conversation_tasks");
        let tasks = sqlx::query_as::<_, ConversationTask>(
            "SELECT id, conversation_id, scope, title, details, check_command, expected_output,
                    check_tool, check_args, status, created_by, assigned_to, created_at, proven_at,
                    kind, answer
             FROM conversation_tasks
             WHERE conversation_id = ?1
             ORDER BY id",
        )
        .bind(conversation_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(tasks)
    }

    /// Move a task to `status`, stamping `proven_at` when it is proven.
    pub async fn set_conversation_task_status(&self, id: i64, status: &str) -> Result<()> {
        debug!(id, status, "db: set_conversation_task_status");
        sqlx::query(
            "UPDATE conversation_tasks
             SET status = ?2,
                 proven_at = CASE WHEN ?2 = 'proven' THEN datetime('now') ELSE NULL END
             WHERE id = ?1",
        )
        .bind(id)
        .bind(status)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Close a question by writing the answer.
    ///
    /// `proven_at` is stamped even though nothing was proven: it is the column
    /// that says when the row stopped being open, and the clients already sort
    /// on it. The status tells the two apart.
    ///
    /// Only an open question moves, so a second answer to the same question is
    /// a no-op rather than an overwrite of the first -- two agents racing to
    /// answer must not silently lose one of the two.
    pub async fn answer_conversation_question(&self, id: i64, answer: &str) -> Result<bool> {
        debug!(id, "db: answer_conversation_question");
        let affected = sqlx::query(
            "UPDATE conversation_tasks
             SET status = 'answered', answer = ?2, proven_at = datetime('now')
             WHERE id = ?1 AND kind = 'question' AND status = 'open'",
        )
        .bind(id)
        .bind(answer)
        .execute(&self.pool)
        .await?
        .rows_affected();
        Ok(affected > 0)
    }

    /// The questions waiting on `who`, oldest first.
    ///
    /// Used for the human: they answer by typing, not by calling a tool, so
    /// the next message they send closes the question they were asked.
    pub async fn open_questions_for(
        &self,
        conversation_id: i64,
        who: &str,
    ) -> Result<Vec<ConversationTask>> {
        debug!(conversation_id, who, "db: open_questions_for");
        let tasks = sqlx::query_as::<_, ConversationTask>(
            "SELECT id, conversation_id, scope, title, details, check_command, expected_output,
                    check_tool, check_args, status, created_by, assigned_to, created_at, proven_at,
                    kind, answer
             FROM conversation_tasks
             WHERE conversation_id = ?1
               AND kind = 'question'
               AND status = 'open'
               AND LOWER(COALESCE(assigned_to, '')) = LOWER(?2)
             ORDER BY id",
        )
        .bind(conversation_id)
        .bind(who)
        .fetch_all(&self.pool)
        .await?;
        Ok(tasks)
    }

    /// Record one moment in a task's life.
    ///
    /// Never fails a caller: an analysis record that breaks the thing it
    /// measures is worse than a gap in the record. Logged and dropped.
    pub async fn record_task_event(
        &self,
        task_id: i64,
        conversation_id: i64,
        event: &str,
        actor: &str,
        detail: Option<&str>,
    ) {
        if let Err(error) = sqlx::query(
            "INSERT INTO task_events (task_id, conversation_id, event, actor, detail)
             VALUES (?1, ?2, ?3, ?4, ?5)",
        )
        .bind(task_id)
        .bind(conversation_id)
        .bind(event)
        .bind(actor)
        .bind(detail)
        .execute(&self.pool)
        .await
        {
            warn!(task_id, event, %error, "could not record a task event");
        }
    }

    /// Make `task_id` wait for `blocked_by`.
    ///
    /// Refuses a link that would close a cycle: two tasks waiting for each
    /// other are unschedulable for ever and nothing downstream would complain
    /// — continuity refuses the same shape for the same reason.
    pub async fn block_conversation_task(
        &self,
        task_id: i64,
        blocked_by: i64,
    ) -> anyhow::Result<()> {
        debug!(task_id, blocked_by, "db: block_conversation_task");
        if task_id == blocked_by {
            anyhow::bail!("a task cannot wait for itself");
        }
        if self.task_reaches(blocked_by, task_id).await? {
            anyhow::bail!("that would make {task_id} and {blocked_by} wait for each other");
        }
        sqlx::query(
            "INSERT OR IGNORE INTO conversation_task_blockers (task_id, blocked_by)
             VALUES (?1, ?2)",
        )
        .bind(task_id)
        .bind(blocked_by)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Whether `from` already waits, directly or not, for `target`.
    async fn task_reaches(&self, from: i64, target: i64) -> anyhow::Result<bool> {
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![from];
        while let Some(current) = stack.pop() {
            if current == target {
                return Ok(true);
            }
            if !seen.insert(current) {
                continue;
            }
            let blockers: Vec<(i64,)> = sqlx::query_as(
                "SELECT blocked_by FROM conversation_task_blockers WHERE task_id = ?1",
            )
            .bind(current)
            .fetch_all(&self.pool)
            .await?;
            stack.extend(blockers.into_iter().map(|(id,)| id));
        }
        Ok(false)
    }

    /// The open tasks nothing is holding up: what can be worked on now.
    ///
    /// A blocker that is proven or abandoned no longer holds anything: the
    /// first is done and the second is not going to happen, and a chain that
    /// stops dead on a dropped step is worse than one that moves on.
    pub async fn actionable_conversation_tasks(
        &self,
        conversation_id: i64,
    ) -> Result<Vec<ConversationTask>> {
        debug!(conversation_id, "db: actionable_conversation_tasks");
        let tasks = sqlx::query_as::<_, ConversationTask>(
            "SELECT t.id, t.conversation_id, t.scope, t.title, t.details, t.check_command,
                    t.check_tool, t.check_args, t.expected_output, t.status, t.created_by, t.assigned_to, t.created_at,
                    t.proven_at, t.kind, t.answer
             FROM conversation_tasks t
             WHERE t.conversation_id = ?1
               AND t.status = 'open'
               AND NOT EXISTS (
                   SELECT 1 FROM conversation_task_blockers b
                   JOIN conversation_tasks d ON d.id = b.blocked_by
                   WHERE b.task_id = t.id AND d.status = 'open'
               )
             ORDER BY t.id",
        )
        .bind(conversation_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(tasks)
    }

    /// The tasks that were waiting for `task_id` and now wait for nothing.
    pub async fn tasks_unblocked_by(&self, task_id: i64) -> Result<Vec<ConversationTask>> {
        debug!(task_id, "db: tasks_unblocked_by");
        let tasks = sqlx::query_as::<_, ConversationTask>(
            "SELECT t.id, t.conversation_id, t.scope, t.title, t.details, t.check_command,
                    t.check_tool, t.check_args, t.expected_output, t.status, t.created_by, t.assigned_to, t.created_at,
                    t.proven_at, t.kind, t.answer
             FROM conversation_tasks t
             JOIN conversation_task_blockers b ON b.task_id = t.id
             WHERE b.blocked_by = ?1
               AND t.status = 'open'
               AND NOT EXISTS (
                   SELECT 1 FROM conversation_task_blockers b2
                   JOIN conversation_tasks d ON d.id = b2.blocked_by
                   WHERE b2.task_id = t.id AND d.status = 'open'
               )
             ORDER BY t.id",
        )
        .bind(task_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(tasks)
    }

    /// Hand a task to an agent, or take it back with `None`.
    pub async fn assign_conversation_task(&self, id: i64, assigned_to: Option<&str>) -> Result<()> {
        debug!(id, assigned_to, "db: assign_conversation_task");
        sqlx::query("UPDATE conversation_tasks SET assigned_to = ?2 WHERE id = ?1")
            .bind(id)
            .bind(assigned_to)
            .execute(&self.pool)
            .await?;
        Ok(())
    }
}
