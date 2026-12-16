//! The SQLite store: conversations, their messages and tasks, the agents, and
//! the migrations that build the schema.
//!
//! Each table's rows and queries live in the module named after it; they all
//! extend the one `Database`.

mod agent;
mod conversation;
mod message;
mod migrations;
mod notify;
mod personas;
mod task;

pub use agent::*;
pub use conversation::*;
pub use message::*;
pub use notify::human_handle;
pub use personas::{ALEX_AGENT_PROMPT, english_persona_for_agent};
pub use task::*;

use sqlx::{
    Result, SqlitePool,
    sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteSynchronous},
};
use std::time::Duration;
use tracing::{debug, info};

#[derive(Clone)]
pub struct Database {
    pub pool: SqlitePool,
}

impl Database {
    /// Open or create the database and run migrations
    pub async fn init(path: &str) -> Result<Self> {
        let db_url = format!("sqlite://{path}");
        info!("opening {db_url}");

        if path != ":memory:" && !std::path::Path::new(path).exists() {
            std::fs::File::create(path).expect("Failed to create SQLite database file");
        }

        // In-memory SQLite: each connection gets its own database,
        // so limit to 1 connection to keep state consistent.
        let is_memory = path == ":memory:";
        let max_conn = if is_memory { 1 } else { 5 };

        let mut opts: SqliteConnectOptions = db_url.parse()?;

        // Wait instead of failing when another connection holds the write lock.
        // The default is zero: a concurrent writer returns SQLITE_BUSY
        // immediately, which surfaces as a 500 rather than a short pause.
        opts = opts.busy_timeout(Duration::from_secs(5));

        if !is_memory {
            // WAL: readers no longer block the writer, and a reader no longer
            // has to be excluded for a write to land. It also makes online
            // backup honest — `VACUUM INTO` can take a consistent snapshot of a
            // live database without stopping the daemon, which is what
            // alex-backup relies on.
            //
            // NORMAL rather than FULL: under WAL that only risks losing the
            // last transactions on an OS-level crash, not corruption. This is
            // conversation history on a home server, not the bag database.
            //
            // Not applied to :memory:, which cannot use WAL.
            opts = opts
                .journal_mode(SqliteJournalMode::Wal)
                .synchronous(SqliteSynchronous::Normal);
        }

        let pool = SqlitePoolOptions::new()
            .max_connections(max_conn)
            .connect_with(opts)
            .await?;

        // Ensure preferences table exists
        sqlx::query(
            "CREATE TABLE IF NOT EXISTS preferences (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )",
        )
        .execute(&pool)
        .await?;

        migrations::run(&pool).await?;

        Ok(Self { pool })
    }

    /// Read a preference value, or `None` when unset.
    pub async fn get_preference(&self, key: &str) -> Result<Option<String>> {
        let v: Option<String> = sqlx::query_scalar("SELECT value FROM preferences WHERE key = ?1")
            .bind(key)
            .fetch_optional(&self.pool)
            .await?;
        Ok(v)
    }

    /// Write a preference value, replacing any existing one.
    pub async fn set_preference(&self, key: &str, value: &str) -> Result<()> {
        debug!(key, value, "db: set_preference");
        sqlx::query(
            "INSERT INTO preferences (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = ?2",
        )
        .bind(key)
        .bind(value)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// The connection pool, for a test that needs to assert on a table this
    /// API deliberately does not expose — that no row still claims author 0.
    pub fn pool(&self) -> &sqlx::SqlitePool {
        &self.pool
    }

    /// Seed the database with demo conversations and messages for testing.
    #[allow(dead_code)]
    pub async fn seed_demo_data(&self) -> Result<()> {
        // Conversation 1: "General" (already created by init as id=1, update it)
        sqlx::query("UPDATE conversations SET title = 'General', backend = 'ollama', model = 'llama3' WHERE id = 1")
            .execute(&self.pool)
            .await?;

        // Conversation 2: "Rust Help"
        sqlx::query("INSERT INTO conversations (title, backend, model) VALUES ('Rust Help', 'ollama', 'llama3')")
            .execute(&self.pool)
            .await?;

        // Conversation 3: "Creative Writing" with custom system_prompt
        sqlx::query("INSERT INTO conversations (title, backend, model, system_prompt) VALUES ('Creative Writing', 'ollama', 'llama3', 'You are a creative writing assistant.')")
            .execute(&self.pool)
            .await?;

        // Messages for conversation 1 (3 pairs)
        for (user_msg, assistant_msg) in [
            ("Hello Alex", "Hello, how can I help you today?"),
            (
                "What is Rust?",
                "Rust is a systems programming language focused on safety, speed, and concurrency.",
            ),
            (
                "How do I use pattern matching?",
                "Pattern matching in Rust uses the `match` keyword. It allows you to compare a value against a series of patterns.",
            ),
        ] {
            self.insert_message(1, "local", "user", user_msg).await?;
            self.insert_message(1, "local", "assistant", assistant_msg)
                .await?;
        }

        // Messages for conversation 2 (2 pairs)
        for (user_msg, assistant_msg) in [
            (
                "How do I handle errors in Rust?",
                "Rust uses the Result<T, E> type for recoverable errors and panic! for unrecoverable ones.",
            ),
            (
                "What about the ? operator?",
                "The ? operator propagates errors. It returns the error from the current function if the Result is Err.",
            ),
        ] {
            self.insert_message(2, "local", "user", user_msg).await?;
            self.insert_message(2, "local", "assistant", assistant_msg)
                .await?;
        }

        // Messages for conversation 3 (1 pair)
        self.insert_message(3, "local", "user", "Write me a short poem about the sea.")
            .await?;
        self.insert_message(
            3,
            "local",
            "assistant",
            "The waves crash upon the shore,\na timeless rhythm, evermore.",
        )
        .await?;

        Ok(())
    }
}
