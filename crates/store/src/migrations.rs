//! Schema migrations, from an empty file to the current version.
//!
//! The schema starts at a baseline, v1: every table as 101 chained migrations
//! left it, and the roster in `personas::ROSTER`. The chain itself is in the
//! history of this repository before 0.35.67; a database it brought to v101
//! is the baseline already, and is relabelled rather than rebuilt.
//!
//! Add a step rather than editing the baseline -- the daemons in the field are
//! already past it. A step goes after the baseline in `run`, re-reading
//! `preferences.schema_version` before testing it: skipping that re-read is
//! why a database once needed several starts to catch up. A step that only
//! UPDATEs an agent does nothing on a database where that agent was never
//! inserted, and a deployment's roster is not `ROSTER`.

use sqlx::{Result, SqlitePool};
use tracing::info;

use crate::personas::ROSTER;

/// The version the baseline writes, and the one this binary leaves behind.
const CURRENT: &str = "1";

/// The last version of the chained migrations. Its schema is the baseline's.
const LAST_CHAINED: &str = "101";

/// Bring the database at `pool` to the current schema.
pub(crate) async fn run(pool: &SqlitePool) -> Result<()> {
    match schema_version(pool).await?.as_str() {
        "0" => baseline(pool).await?,
        LAST_CHAINED => {
            info!("schema v{LAST_CHAINED} is the v{CURRENT} baseline: relabelling");
            set_version(pool, CURRENT).await?;
        }
        _ => {}
    }
    match schema_version(pool).await?.as_str() {
        CURRENT => Ok(()),
        other => Err(sqlx::Error::Configuration(
            format!(
                "schema version {other} is not one this alexd can open: \
                 a chained version below {LAST_CHAINED} has to be brought there by \
                 alex 0.35.66 first, and a version above {CURRENT} was written by a \
                 newer alexd"
            )
            .into(),
        )),
    }
}

async fn schema_version(pool: &SqlitePool) -> Result<String> {
    sqlx::query_scalar(
        "SELECT COALESCE((SELECT value FROM preferences WHERE key = 'schema_version'), '0')",
    )
    .fetch_one(pool)
    .await
}

async fn set_version(pool: &SqlitePool, version: &str) -> Result<()> {
    sqlx::query(
        "INSERT INTO preferences (key, value) VALUES ('schema_version', ?1)
         ON CONFLICT(key) DO UPDATE SET value = ?1",
    )
    .bind(version)
    .execute(pool)
    .await?;
    Ok(())
}

/// Every table, in the column order the chain left them in, so a row read by
/// position means the same thing on a database from either path.
const SCHEMA: &[&str] = &[
    "CREATE TABLE conversations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL DEFAULT '',
        path TEXT UNIQUE,
        backend TEXT NOT NULL DEFAULT 'ollama',
        model TEXT NOT NULL DEFAULT 'llama3.1',
        system_prompt TEXT,
        max_planner_depth INTEGER NOT NULL DEFAULT 2,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        image TEXT,
        working_dir TEXT,
        task_id TEXT
    )",
    "CREATE TABLE messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id INTEGER NOT NULL,
        user TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        metadata TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        agent_id INTEGER,
        FOREIGN KEY (conversation_id) REFERENCES conversations(id)
    )",
    // Where each agent stopped reading a conversation; agent 0 is the human.
    "CREATE TABLE conversation_cursors (
        conversation_id INTEGER NOT NULL,
        agent_id INTEGER NOT NULL DEFAULT 0,
        last_read_message_id INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (conversation_id, agent_id)
    )",
    // A conversation sets context; its participants carry identity.
    "CREATE TABLE conversation_agents (
        conversation_id INTEGER NOT NULL,
        agent_id INTEGER NOT NULL,
        PRIMARY KEY (conversation_id, agent_id)
    )",
    // No backend column: it is read off the model name. No image: the
    // container belongs to the conversation. Tools are always explicit.
    "CREATE TABLE agents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE,
        enabled INTEGER NOT NULL DEFAULT 1,
        prompt TEXT NOT NULL DEFAULT '',
        model TEXT NOT NULL DEFAULT '',
        summary TEXT NOT NULL DEFAULT '',
        tools TEXT NOT NULL DEFAULT '',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        completion_rule TEXT NOT NULL DEFAULT '',
        power_mode TEXT NOT NULL DEFAULT 'normal'
    )",
    "CREATE TABLE conversation_tasks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id INTEGER NOT NULL,
        scope TEXT NOT NULL DEFAULT 'turn',
        title TEXT NOT NULL,
        details TEXT,
        check_command TEXT NOT NULL DEFAULT '',
        expected_output TEXT,
        status TEXT NOT NULL DEFAULT 'open',
        created_by TEXT NOT NULL DEFAULT '',
        assigned_to TEXT,
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        proven_at TEXT,
        check_tool TEXT,
        check_args TEXT,
        kind TEXT NOT NULL DEFAULT 'task',
        answer TEXT
    )",
    "CREATE TABLE conversation_task_blockers (
        task_id INTEGER NOT NULL,
        blocked_by INTEGER NOT NULL,
        PRIMARY KEY (task_id, blocked_by)
    )",
    "CREATE TABLE task_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        task_id INTEGER NOT NULL,
        conversation_id INTEGER NOT NULL,
        at TEXT NOT NULL DEFAULT (datetime('now')),
        event TEXT NOT NULL,
        actor TEXT NOT NULL,
        detail TEXT
    )",
    // A conversation's messages, read in id order on every turn.
    "CREATE INDEX idx_messages_conversation_id ON messages(conversation_id, id)",
    // The conversation list, most recent first.
    "CREATE INDEX idx_conversations_updated_at ON conversations(updated_at DESC)",
    "CREATE INDEX idx_cursors_conversation_agent ON conversation_cursors(conversation_id, agent_id)",
    // Participants of a conversation, and the reverse question of which
    // conversations an agent is in.
    "CREATE INDEX idx_conversation_agents_conversation ON conversation_agents(conversation_id, agent_id)",
    "CREATE INDEX idx_conversation_agents_agent ON conversation_agents(agent_id)",
    // The unread paths that ask what an agent has said.
    "CREATE INDEX idx_messages_agent_id ON messages(agent_id)",
    "CREATE INDEX idx_conversation_tasks_conv ON conversation_tasks (conversation_id, status)",
    "CREATE INDEX idx_task_blockers_by ON conversation_task_blockers (blocked_by)",
    "CREATE INDEX idx_task_events_task ON task_events (task_id)",
    "CREATE INDEX idx_task_events_conversation ON task_events (conversation_id, at)",
];

/// An empty file to v1: the schema, the roster, and conversation 1 with
/// `alex` seated in it.
///
/// One transaction, so a failure leaves the file empty and the next start
/// tries again, rather than a half-built schema no version describes.
async fn baseline(pool: &SqlitePool) -> Result<()> {
    info!("creating schema v{CURRENT}");
    let mut tx = pool.begin().await?;
    for statement in SCHEMA {
        sqlx::query(statement).execute(&mut *tx).await?;
    }
    for seed in ROSTER {
        sqlx::query(
            "INSERT INTO agents (name, model, prompt, summary, tools, completion_rule)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )
        .bind(seed.name)
        .bind(seed.model)
        .bind(seed.prompt())
        .bind(seed.summary)
        .bind(seed.tools)
        .bind(seed.completion_rule)
        .execute(&mut *tx)
        .await?;
    }
    sqlx::query("INSERT INTO conversations (id, title) VALUES (1, 'Default')")
        .execute(&mut *tx)
        .await?;
    sqlx::query(
        "INSERT INTO conversation_agents (conversation_id, agent_id)
         SELECT 1, id FROM agents WHERE name = 'alex'",
    )
    .execute(&mut *tx)
    .await?;
    sqlx::query("INSERT INTO preferences (key, value) VALUES ('schema_version', ?1)")
        .bind(CURRENT)
        .execute(&mut *tx)
        .await?;
    tx.commit().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentTool, Database};

    #[tokio::test]
    async fn a_fresh_database_is_the_baseline() {
        let db = Database::init(":memory:").await.unwrap();
        assert_eq!(schema_version(&db.pool).await.unwrap(), CURRENT);
        let agents = db.list_agents().await.unwrap();
        assert_eq!(agents.len(), ROSTER.len());
        let alex = db.get_agent_by_name("alex").await.unwrap().unwrap();
        let seated: Vec<i64> = sqlx::query_scalar(
            "SELECT agent_id FROM conversation_agents WHERE conversation_id = 1",
        )
        .fetch_all(&db.pool)
        .await
        .unwrap();
        assert_eq!(seated, vec![alex.id]);
    }

    /// `AgentTool::parse_list` drops a name it does not recognise and only
    /// warns, so a typo in `ROSTER` is a capability silently not granted.
    #[test]
    fn every_seeded_tool_is_one_the_daemon_knows() {
        for seed in ROSTER {
            for name in seed.tools.split(',').filter(|t| !t.is_empty()) {
                assert!(
                    AgentTool::ALL.iter().any(|t| t.as_str() == name),
                    "{}: unknown tool {name}",
                    seed.name
                );
            }
        }
    }

    #[test]
    fn every_seed_has_a_prompt() {
        for seed in ROSTER {
            assert!(!seed.prompt().is_empty(), "{} has no prompt", seed.name);
        }
    }

    #[tokio::test]
    async fn the_last_chained_version_is_relabelled_not_rebuilt() {
        let db = Database::init(":memory:").await.unwrap();
        db.set_preference("schema_version", LAST_CHAINED)
            .await
            .unwrap();
        sqlx::query("INSERT INTO agents (name) VALUES ('made_by_hand')")
            .execute(&db.pool)
            .await
            .unwrap();
        run(&db.pool).await.unwrap();
        assert_eq!(schema_version(&db.pool).await.unwrap(), CURRENT);
        assert!(
            db.get_agent_by_name("made_by_hand")
                .await
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn an_older_chained_version_is_refused() {
        let db = Database::init(":memory:").await.unwrap();
        db.set_preference("schema_version", "100").await.unwrap();
        let err = run(&db.pool).await.unwrap_err().to_string();
        assert!(err.contains("schema version 100"), "{err}");
    }
}
