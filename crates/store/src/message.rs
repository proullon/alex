use serde::Serialize;
use sqlx::{Result, prelude::FromRow};
use tracing::debug;

use crate::notify::emit_desktop_event;

use crate::Database;

#[derive(Serialize, FromRow, Debug)]
pub struct Message {
    pub id: i64,
    pub conversation_id: i64,
    pub user: String,
    pub role: String,
    pub content: String,
    pub metadata: Option<String>,
    /// Which agent wrote this. `None` is the human -- and also every row
    /// written before schema v11, where authorship was never recorded.
    pub agent_id: Option<i64>,
    pub created_at: String,
}

impl Database {
    /// Insert a message and return its id.
    ///
    /// The id is what makes a message addressable: a read cursor stores one,
    /// and an SSE subscriber needs it to tell a message it already has from a
    /// new one. `agent_id` is the author, `None` for the human.
    pub async fn insert_message_full(
        &self,
        conversation_id: i64,
        user: &str,
        role: &str,
        content: &str,
        metadata: Option<&str>,
        agent_id: Option<i64>,
    ) -> Result<i64> {
        debug!(conversation_id, role, agent_id, "db: insert_message");
        let row: (i64,) = sqlx::query_as(
            "INSERT INTO messages (conversation_id, user, role, content, metadata, agent_id) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6) RETURNING id",
        )
        .bind(conversation_id)
        .bind(user)
        .bind(role)
        .bind(content)
        .bind(metadata)
        .bind(agent_id)
        .fetch_one(&self.pool)
        .await?;

        if role == "assistant" {
            let title: Option<String> =
                sqlx::query_scalar("SELECT title FROM conversations WHERE id = ?1")
                    .bind(conversation_id)
                    .fetch_optional(&self.pool)
                    .await
                    .ok()
                    .flatten();
            let speaker: Option<String> = match agent_id {
                Some(id) => sqlx::query_scalar("SELECT name FROM agents WHERE id = ?1")
                    .bind(id)
                    .fetch_optional(&self.pool)
                    .await
                    .ok()
                    .flatten(),
                None => None,
            };
            emit_desktop_event(title.as_deref(), speaker.as_deref(), content, metadata);
        }
        Ok(row.0)
    }

    pub async fn insert_message(
        &self,
        conversation_id: i64,
        user: &str,
        role: &str,
        content: &str,
    ) -> Result<()> {
        self.insert_message_full(conversation_id, user, role, content, None, None)
            .await?;
        Ok(())
    }

    pub async fn insert_message_with_metadata(
        &self,
        conversation_id: i64,
        user: &str,
        role: &str,
        content: &str,
        metadata: &str,
    ) -> Result<()> {
        self.insert_message_full(conversation_id, user, role, content, Some(metadata), None)
            .await?;
        Ok(())
    }

    /// Messages an agent has not seen yet, oldest first.
    ///
    /// An agent never reads its own: it wrote them, and treating them as unread
    /// is how a conversation of one agent answering itself starts. That is not
    /// hypothetical -- it ran 32 times against a live daemon before the
    /// predicate below was right.
    ///
    /// The **role** decides, not the author id. Testing `agent_id != ?2` alone
    /// looks equivalent and is not: a conversation with no agent writes its
    /// replies with author 0, the same value its cursor uses, while the human's
    /// messages are NULL -- so either the replies come back as unread for ever,
    /// or COALESCE swallows the human along with them. Role plus author is the
    /// only pair that separates the three cases.
    ///
    /// `tool` rows are excluded outright. They are an agent's internal trace --
    /// a tool result, a failure dump -- written with no author, so the author
    /// test above never matched them and they were unread to *everyone*. In a
    /// one-agent conversation that was merely noise in its own context; with
    /// several, one agent's `AGENT_FAILED` dump became every other agent's
    /// input, and the objective grew with each turn. Observed on conversation
    /// 7291, where the archiviste's failure was handed round as if it were
    /// something someone had said.
    pub async fn unread_messages(
        &self,
        conversation_id: i64,
        agent_id: i64,
    ) -> Result<Vec<Message>> {
        let rows = sqlx::query_as::<_, Message>(
            "SELECT m.id, m.conversation_id, m.user, m.role, m.content, m.metadata, m.agent_id, \
                    m.created_at
             FROM messages m
             WHERE m.conversation_id = ?1
               AND m.role != 'tool'
               -- A shell command is not addressed to anyone. Leaving it here is
               -- what let `!ls`, typed while a turn was running, be picked up as
               -- work: the runner joined it with the unread messages and handed
               -- the result to a path that executed anything starting with `!`.
               -- Its own error output was then unread on the round after, and
               -- ran too.
               AND m.role != 'shell'
               -- A declared task is a record for whoever reads the
               -- conversation, not a turn anyone owes an answer to. Left in,
               -- an agent would read its own declaration as an unanswered
               -- message and reply to itself.
               AND m.role != 'task'
               AND NOT (m.role = 'assistant' AND COALESCE(m.agent_id, 0) = ?2)
               AND m.id > COALESCE(
                     (SELECT last_read_message_id FROM conversation_cursors
                      WHERE conversation_id = ?1 AND agent_id = ?2), 0)
             ORDER BY m.id ASC",
        )
        .bind(conversation_id)
        .bind(agent_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    /// Mark everything up to `message_id` as read by `agent_id`.
    ///
    /// Monotonic: `MAX` keeps a late writer from rewinding a cursor another
    /// round has already advanced, which would replay messages as unread.
    pub async fn set_cursor(
        &self,
        conversation_id: i64,
        agent_id: i64,
        message_id: i64,
    ) -> Result<()> {
        debug!(conversation_id, agent_id, message_id, "db: set_cursor");
        sqlx::query(
            "INSERT INTO conversation_cursors (conversation_id, agent_id, last_read_message_id) \
             VALUES (?1, ?2, ?3) \
             ON CONFLICT(conversation_id, agent_id) DO UPDATE SET \
               last_read_message_id = MAX(last_read_message_id, excluded.last_read_message_id)",
        )
        .bind(conversation_id)
        .bind(agent_id)
        .bind(message_id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// The newest assistant message in a conversation, 0 when there is none.
    ///
    /// This is where cursors land when a turn's round budget runs out. Using
    /// the conversation head instead would swallow a message the user posted
    /// during the last round; stopping at the last agent reply leaves anything
    /// they said after it unread, which is what opens the next turn.
    pub async fn last_assistant_message_id(&self, conversation_id: i64) -> Result<i64> {
        let row: (i64,) = sqlx::query_as(
            "SELECT COALESCE(MAX(id), 0) FROM messages \
             WHERE conversation_id = ?1 AND role = 'assistant'",
        )
        .bind(conversation_id)
        .fetch_one(&self.pool)
        .await?;
        Ok(row.0)
    }

    /// The newest assistant message, whole.
    ///
    /// `last_assistant_message_id` beside it returns only the id, which is
    /// what closing a turn needs. Deciding whether that turn handed off needs
    /// the row: the author, to know it was alex, and the metadata, where the
    /// names it used were already resolved.
    pub async fn last_assistant_message(&self, conversation_id: i64) -> Result<Option<Message>> {
        let message = sqlx::query_as::<_, Message>(
            "SELECT id, conversation_id, user, role, content, metadata, agent_id, created_at \
             FROM messages WHERE conversation_id = ?1 AND role = 'assistant' \
             ORDER BY id DESC LIMIT 1",
        )
        .bind(conversation_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(message)
    }

    /// The assistant messages written after `after_id`, oldest first.
    ///
    /// A round writes more than one: `wake_assignee` inserts the mention
    /// mid-turn and the speaker's own reply lands after it, so whoever asks
    /// "was the work handed on" has to read the run rather than the last row.
    pub async fn assistant_messages_since(
        &self,
        conversation_id: i64,
        after_id: i64,
    ) -> Result<Vec<Message>> {
        let messages = sqlx::query_as::<_, Message>(
            "SELECT id, conversation_id, user, role, content, metadata, agent_id, created_at \
             FROM messages WHERE conversation_id = ?1 AND role = 'assistant' AND id > ?2 \
             ORDER BY id ASC",
        )
        .bind(conversation_id)
        .bind(after_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(messages)
    }

    /// The newest message id in a conversation, 0 when it is empty.
    pub async fn max_message_id(&self, conversation_id: i64) -> Result<i64> {
        let row: (i64,) =
            sqlx::query_as("SELECT COALESCE(MAX(id), 0) FROM messages WHERE conversation_id = ?1")
                .bind(conversation_id)
                .fetch_one(&self.pool)
                .await?;
        Ok(row.0)
    }

    pub async fn load_history(
        &self,
        conversation_id: i64,
        limit: i64,
    ) -> Result<Vec<Message>, sqlx::Error> {
        debug!(conversation_id, limit, "db: load_history");
        let rows = sqlx::query_as::<_, Message>(
            "SELECT id, conversation_id, user, role, content, metadata, agent_id, created_at
             FROM messages
             WHERE conversation_id = ?1
             ORDER BY id DESC
             LIMIT ?2",
        )
        .bind(conversation_id)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows)
    }

    /// History as one agent knows it: everything it had already read by
    /// `read_through`, plus its own replies whatever their id.
    ///
    /// The runner needs this because the messages it is answering are already
    /// stored, so a plain history would contain them twice -- once as the
    /// turn's content, once as context. A simple `id < first_unread` cutoff
    /// looks like it solves that and quietly breaks something else: a reply
    /// written during the previous pass has a *higher* id than a message the
    /// user queued mid-inference, so the cutoff drops the agent's own last
    /// answer and it reopens a subject it has just closed.
    pub async fn load_history_for_turn(
        &self,
        conversation_id: i64,
        limit: i64,
        read_through: i64,
        agent_id: i64,
    ) -> Result<Vec<Message>, sqlx::Error> {
        debug!(
            conversation_id,
            read_through, agent_id, "db: load_history_for_turn"
        );
        let rows = sqlx::query_as::<_, Message>(
            "SELECT id, conversation_id, user, role, content, metadata, agent_id, created_at
             FROM messages
             WHERE conversation_id = ?1
               AND (id <= ?3 OR (role = 'assistant' AND COALESCE(agent_id, 0) = ?4))
             ORDER BY id DESC
             LIMIT ?2",
        )
        .bind(conversation_id)
        .bind(limit)
        .bind(read_through)
        .bind(agent_id)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows)
    }

    /// How far an agent has read, 0 when it has never read anything.
    pub async fn get_cursor(&self, conversation_id: i64, agent_id: i64) -> Result<i64> {
        let row: (i64,) = sqlx::query_as(
            "SELECT COALESCE((SELECT last_read_message_id FROM conversation_cursors \
                              WHERE conversation_id = ?1 AND agent_id = ?2), 0)",
        )
        .bind(conversation_id)
        .bind(agent_id)
        .fetch_one(&self.pool)
        .await?;
        Ok(row.0)
    }
}
