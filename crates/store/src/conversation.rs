use serde::Serialize;
use sqlx::{Result, prelude::FromRow};
use tracing::debug;

use crate::Database;

#[derive(Serialize, FromRow, Debug)]
pub struct Conversation {
    pub id: i64,
    pub title: String,
    /// Workspace path this conversation is bound to — a Hugo page bundle
    /// directory, or the file when the post is a single `.md`. Lets a client
    /// reopen a file and find the same conversation, from any machine.
    pub path: Option<String>,
    pub backend: String,
    pub model: String,
    pub system_prompt: Option<String>,
    /// Container image for this conversation, or `None` for no container.
    ///
    /// One container per conversation, used by whichever participants need one.
    /// It used to live on the agent, where it also had to mean "this agent is
    /// delegable" — two jobs, and the second had no answer once a conversation
    /// could hold several container agents.
    pub image: Option<String>,
    /// Last validated working directory in the conversation container. It is
    /// exposed to clients only while that container is running.
    pub working_dir: Option<String>,
    pub max_planner_depth: i32,
    pub created_at: String,
    pub updated_at: String,
}

impl Database {
    /// The conversation bound to `path`, if any. The client reopens a file and
    /// finds the same conversation rather than starting a new one.
    pub async fn get_conversation_by_path(&self, path: &str) -> Result<Option<Conversation>> {
        debug!(path, "db: get_conversation_by_path");
        let c = sqlx::query_as::<_, Conversation>(
            // `working_dir` is not optional here: `Conversation` carries the
            // column, so leaving it out of the projection makes `query_as` fail
            // the mapping with `ColumnNotFound`, which the handler reports as a
            // 500. Every other read of this table selects it; this one did not,
            // and `GET /conversations/by-path` had answered 500 to every call
            // since the column was added.
            "SELECT id, title, path, backend, model, system_prompt, image, working_dir, max_planner_depth, created_at, updated_at
             FROM conversations WHERE path = ?1"
        )
        .bind(path.trim())
        .fetch_optional(&self.pool)
        .await?;
        Ok(c)
    }

    // Consistent with the codebase, which already allows this on the agent
    // loop functions. A params struct would touch every call site for no gain.
    #[allow(clippy::too_many_arguments)]
    /// The conversation bound to a Continuity task, if any.
    ///
    /// `conversations.task_id` has had no lookup since it was added: it could
    /// be set and read for a conversation already in hand, but not searched.
    /// Anything driving conversations from the tracker -- `alex-sync` handing
    /// out actionable tasks -- needs exactly this question answered to know
    /// whether a task has been handed out already, and without it had to
    /// squat `path`, which means the workspace the agent should be working in.
    ///
    /// Trimmed and empty-checked on the way in, because `set_conversation_task`
    /// stores `NULL` for an empty string and a blank search must not match
    /// every conversation that never had a task.
    pub async fn get_conversation_by_task(&self, task_id: &str) -> Result<Option<Conversation>> {
        let task_id = task_id.trim();
        debug!(task_id, "db: get_conversation_by_task");
        if task_id.is_empty() {
            return Ok(None);
        }
        let c = sqlx::query_as::<_, Conversation>(
            "SELECT id, title, path, backend, model, system_prompt, image, working_dir, max_planner_depth, created_at, updated_at
             FROM conversations WHERE TRIM(task_id) = ?1
             ORDER BY id LIMIT 1"
        )
        .bind(task_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(c)
    }

    // Consistent with the agent loops, which already allow this. A params
    // struct would touch every call site for no gain.
    #[allow(clippy::too_many_arguments)]
    pub async fn create_conversation(
        &self,
        title: &str,
        backend: &str,
        model: &str,
        system_prompt: Option<&str>,
        max_planner_depth: Option<i32>,
        path: Option<&str>,
        image: Option<&str>,
    ) -> Result<Conversation> {
        debug!(title, backend, model, path, "db: create_conversation");
        let depth = max_planner_depth.unwrap_or(2);
        let path = path.map(str::trim).filter(|p| !p.is_empty());
        // RETURNING the whole row, not just the id.
        //
        // This used to INSERT ... RETURNING id and then SELECT that id back.
        // The pool holds 5 connections against a database in SQLite's default
        // DELETE journal mode, so the follow-up SELECT could land on a
        // connection that had not yet seen the commit: the insert succeeded,
        // the row id was consumed, and creation still failed with
        // sqlx::Error::RowNotFound — "no rows returned by a query that expected
        // to return at least one row".
        //
        // Rare but not harmless: it surfaced as an intermittent 500 on
        // POST /conversations (2 of 58 in one benchmark run) and eventually
        // killed a run outright when three retries hit it in a row. The
        // giveaway was that a failed create still consumed its id.
        //
        // One statement cannot race with itself, so the read-back is gone
        // rather than defended with a retry.
        sqlx::query_as::<_, Conversation>(
            "INSERT INTO conversations (title, path, backend, model, system_prompt, \
                                        max_planner_depth, image) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) \
             RETURNING id, title, path, backend, model, system_prompt, image, working_dir, max_planner_depth, created_at, updated_at"
        )
        .bind(title)
        .bind(path)
        .bind(backend)
        .bind(model)
        .bind(system_prompt)
        .bind(depth)
        .bind(image.map(str::trim).filter(|i| !i.is_empty()))
        .fetch_one(&self.pool)
        .await
    }

    pub async fn get_conversation(&self, id: i64) -> Result<Option<Conversation>> {
        debug!(id, "db: get_conversation");
        let conv = sqlx::query_as::<_, Conversation>(
            "SELECT id, title, path, backend, model, system_prompt, image, working_dir, max_planner_depth, created_at, updated_at
             FROM conversations WHERE id = ?1"
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;

        Ok(conv)
    }

    pub async fn list_conversations(&self) -> Result<Vec<Conversation>> {
        debug!("db: list_conversations");
        let rows = sqlx::query_as::<_, Conversation>(
            "SELECT id, title, path, backend, model, system_prompt, image, working_dir, max_planner_depth, created_at, updated_at
             FROM conversations ORDER BY updated_at DESC"
        )
        .fetch_all(&self.pool)
        .await?;

        Ok(rows)
    }

    /// The Continuity task this conversation is for, if any.
    pub async fn conversation_task(&self, id: i64) -> Result<Option<String>> {
        let value: Option<String> =
            sqlx::query_scalar("SELECT NULLIF(TRIM(task_id), '') FROM conversations WHERE id = ?1")
                .bind(id)
                .fetch_optional(&self.pool)
                .await?
                .flatten();
        Ok(value)
    }

    /// Bind a conversation to a task, or unbind it with `None`.
    ///
    /// Unbinding is a real operation, not an oversight: a conversation that
    /// wandered off its task should stop claiming it rather than keep an
    /// objective nobody is working on.
    pub async fn set_conversation_task(&self, id: i64, task_id: Option<&str>) -> Result<()> {
        let task_id = task_id.map(str::trim).filter(|value| !value.is_empty());
        sqlx::query(
            "UPDATE conversations SET task_id = ?1, updated_at = CURRENT_TIMESTAMP WHERE id = ?2",
        )
        .bind(task_id)
        .bind(id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Return the last validated cwd for a conversation.
    pub async fn conversation_working_dir(&self, id: i64) -> Result<Option<String>> {
        let value: Option<String> = sqlx::query_scalar(
            "SELECT NULLIF(TRIM(working_dir), '') FROM conversations WHERE id = ?1",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(value)
    }

    /// Persist a validated cwd. Empty paths are never stored.
    pub async fn set_conversation_working_dir(&self, id: i64, working_dir: &str) -> Result<()> {
        let working_dir = working_dir.trim();
        if working_dir.is_empty() {
            return Err(sqlx::Error::Protocol(
                "working directory cannot be empty".into(),
            ));
        }
        sqlx::query(
            "UPDATE conversations SET working_dir = ?1, updated_at = CURRENT_TIMESTAMP WHERE id = ?2",
        )
        .bind(working_dir)
        .bind(id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    // --- Agent operations ---

    /// Add an agent to a conversation, or clear the list.
    ///
    /// `PATCH /conversations/:id {"agent_id": n}` predates the participant
    /// list and used to set a column that no longer exists. It now seats that
    /// agent, which is what callers meant: `alex enable`, the Android picker
    /// and the TUI all use it to put an agent in a conversation.
    ///
    /// `None` empties the list rather than clearing one field, because there
    /// is no longer a field to clear.
    pub async fn set_conversation_agent(
        &self,
        conversation_id: i64,
        agent_id: Option<i64>,
    ) -> Result<()> {
        debug!(conversation_id, agent_id, "db: set_conversation_agent");
        match agent_id {
            Some(agent_id) => {
                let mut participants = self.conversation_agents(conversation_id).await?;
                if !participants.contains(&agent_id) {
                    participants.push(agent_id);
                    self.set_conversation_agents(conversation_id, &participants)
                        .await?;
                }
            }
            None => {
                self.set_conversation_agents(conversation_id, &[]).await?;
            }
        }
        sqlx::query("UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?1")
            .bind(conversation_id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    /// Delete a conversation and everything keyed on it.
    ///
    /// The participant list and the read cursors are included: they arrived
    /// with v11 and v12, after this function was written, and it kept deleting
    /// only what it knew about. The rows outlived their conversation — a
    /// deleted one still answered `GET /conversations/:id/agents` with a
    /// participant list, which is how this was found.
    ///
    /// There are no foreign keys with `ON DELETE CASCADE` here, so a new table
    /// keyed on `conversation_id` has to be added to this list by hand.
    pub async fn delete_conversation(&self, id: i64) -> Result<bool> {
        debug!(id, "db: delete_conversation");
        for table in ["messages", "conversation_agents", "conversation_cursors"] {
            sqlx::query(&format!("DELETE FROM {table} WHERE conversation_id = ?1"))
                .bind(id)
                .execute(&self.pool)
                .await?;
        }
        let result = sqlx::query("DELETE FROM conversations WHERE id = ?1")
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(result.rows_affected() > 0)
    }

    /// Give a conversation a container image.
    ///
    /// Used when `!` starts one in a conversation that had none: the container
    /// then belongs to the conversation visibly, rather than existing only for
    /// as long as someone remembers it was created.
    pub async fn set_conversation_image(&self, id: i64, image: &str) -> Result<()> {
        debug!(id, image, "db: set_conversation_image");
        sqlx::query("UPDATE conversations SET image = ?2 WHERE id = ?1")
            .bind(id)
            .bind(image)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    pub async fn touch_conversation(&self, id: i64) -> Result<()> {
        debug!(id, "db: touch_conversation");
        sqlx::query("UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?1")
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    /// The agents taking part in a conversation, in id order.
    pub async fn conversation_agents(&self, conversation_id: i64) -> Result<Vec<i64>> {
        let rows: Vec<(i64,)> = sqlx::query_as(
            "SELECT agent_id FROM conversation_agents WHERE conversation_id = ?1 \
             ORDER BY agent_id ASC",
        )
        .bind(conversation_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.0).collect())
    }

    /// Replace the participant list wholesale.
    ///
    /// A cursor is seeded for each newcomer at the conversation's current head:
    /// an agent invited to a long conversation should join it, not answer its
    /// entire back catalogue.
    pub async fn set_conversation_agents(
        &self,
        conversation_id: i64,
        agent_ids: &[i64],
    ) -> Result<()> {
        debug!(conversation_id, ?agent_ids, "db: set_conversation_agents");
        let head = self.max_message_id(conversation_id).await?;
        let mut tx = self.pool.begin().await?;
        sqlx::query("DELETE FROM conversation_agents WHERE conversation_id = ?1")
            .bind(conversation_id)
            .execute(&mut *tx)
            .await?;
        for agent_id in agent_ids {
            sqlx::query(
                "INSERT INTO conversation_agents (conversation_id, agent_id) VALUES (?1, ?2)",
            )
            .bind(conversation_id)
            .bind(agent_id)
            .execute(&mut *tx)
            .await?;
            sqlx::query(
                "INSERT INTO conversation_cursors (conversation_id, agent_id, last_read_message_id) \
                 VALUES (?1, ?2, ?3) ON CONFLICT(conversation_id, agent_id) DO NOTHING",
            )
            .bind(conversation_id)
            .bind(agent_id)
            .bind(head)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }
}
