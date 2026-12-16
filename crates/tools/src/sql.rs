//! SQL, read-only, from the daemon.
//!
//! Measured need: across 146 Claude Code transcripts (2026-08-22 to
//! 2026-10-10) there are 3803 `psql` invocations, against `orders_prod` and
//! `postgres://rhizome@server.lan/rhizome`. It is the single most-used thing
//! in the corpus that no agent could do at all.
//!
//! **Read-only is enforced by PostgreSQL, not by this module.** The connection
//! carries `options=-c default_transaction_read_only=on`, so the server
//! refuses a write whatever arrives:
//!
//! ```text
//! $ psql "...?options=-c%20default_transaction_read_only%3Don" -c 'create table zzz(i int)'
//! ERROR:  cannot execute CREATE TABLE in a read-only transaction
//! ```
//!
//! That matters because the obvious design -- scan the query for `INSERT`,
//! `DROP`, `DELETE` -- is a blacklist, and a blacklist is wrong the first time
//! someone writes `SELECT dblink_exec(...)`, a `DO` block, or a function with
//! a side effect. The keyword check below still exists, but only to give a
//! model a useful sentence early; the guarantee is the server's.
//!
//! `statement_timeout` rides in the same option: a query that would run for
//! ten minutes holds a turn open and a connection with it.
//!
//! Shape follows `web.rs`, the vault and `logs.rs`:
//!
//! - **Daemon-side, no container.** `psql` runs on the host, as the daemon's
//!   own user; the agent never gets a shell.
//! - **Named connections only.** The config declares them. A model passes
//!   `connection = "rhizome"`, never a URL, so it cannot point the tool at a
//!   database nobody meant to expose -- nor at `127.0.0.1` to go looking.
//! - **No credentials in the prompt.** The URL never reaches the model, and
//!   never appears in an error either: passwords come from `~/.pgpass` on the
//!   daemon's account, and a URL echoed into a transcript is a leak that
//!   outlives the turn.
//! - **Bounded.** Rows and characters are both capped, and the tool says when
//!   it cut, so a model can add a `LIMIT` instead of guessing.

use llm::{Tool, ToolCall, ToolFunction};
use serde::Deserialize;
use tracing::warn;

const SQL_CONFIG_PATH: &str = "/var/lib/alex/sql.toml";

/// Where psql finds passwords, passed explicitly rather than left to libpq.
///
/// libpq defaults to `$HOME/.pgpass`, and the daemon has no usable home: the
/// account is created `useradd --system --no-create-home`, and the unit sets
/// `ProtectHome=true` on top, so `$HOME` is either unset or empty. Without
/// this, every connection needing a password fails with "no password
/// supplied" and the cause is invisible -- the file exists, just not where
/// libpq looked.
///
/// It lives beside the other daemon state, under the one `ReadWritePaths` the
/// unit grants, and must be 0600 owned by `alex` or libpq ignores it silently.
const PGPASS_PATH: &str = "/var/lib/alex/pgpass";

/// Rows rendered when the query does not limit itself.
///
/// Fifty: a page of a result set. Enough to see the shape of an answer and to
/// read a small one whole, and at ~80 bytes a row it stays near 4 KB.
pub const DEFAULT_ROWS: usize = 50;

/// Ceiling on rows. `SELECT * FROM trades` is 100k rows; a model asked for "the
/// trades" will write exactly that, and the ceiling is what keeps the turn.
pub const MAX_ROWS: usize = 500;

/// Characters kept of a rendered result, after the row cap. One row can hold a
/// whole JSON column, so the row cap alone does not bound the output.
pub const MAX_OUTPUT_CHARS: usize = 8000;

/// Seconds a query may run server-side before PostgreSQL cancels it.
pub const STATEMENT_TIMEOUT_SECS: u64 = 20;

#[derive(Debug, Clone, Deserialize)]
pub struct SqlConfig {
    #[serde(default)]
    pub connections: Vec<Connection>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Connection {
    /// What the model passes. Short and lowercase, e.g. `rhizome`.
    pub name: String,
    /// libpq URL. Password-free by convention -- `~/.pgpass` on the daemon's
    /// account supplies it -- and never shown to the model or put in an error.
    pub url: String,
    /// One line the model sees in `action=connections`. This is what tells it
    /// which database to ask, so it is worth writing properly.
    #[serde(default)]
    pub description: String,
}

impl SqlConfig {
    pub fn load() -> Option<Self> {
        let path =
            std::env::var("ALEXD_SQL_CONFIG").unwrap_or_else(|_| SQL_CONFIG_PATH.to_string());
        Self::from_path(&path)
    }

    fn from_path(path: &str) -> Option<Self> {
        let raw = match std::fs::read_to_string(path) {
            Ok(raw) => raw,
            // A file that is there but unreadable is NOT the same as no file,
            // and silently treating it as one is how a tool comes to report
            // that nothing is configured while the config sits on disk.
            // `/var/lib/alex` is 0700 alex, so this is the ordinary outcome
            // for anything that is not the daemon -- and the ordinary cause in
            // production is a config installed root-owned instead of alex.
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                warn!(
                    path,
                    "sql.toml exists but cannot be read (check it is owned by the daemon's \
                     user), the sql_query tool is disabled"
                );
                return None;
            }
            Err(_) => return None,
        };
        match toml::from_str::<SqlConfig>(&raw) {
            Ok(cfg) => Some(cfg),
            Err(e) => {
                warn!(error = %e, path, "sql.toml is malformed, the sql_query tool is disabled");
                None
            }
        }
    }

    fn find(&self, name: &str) -> Option<&Connection> {
        self.connections
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(name.trim()))
    }

    fn names(&self) -> String {
        if self.connections.is_empty() {
            return "none".to_string();
        }
        self.connections
            .iter()
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

pub fn sql_query_tool() -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "sql_query".to_string(),
            description: "Run one read-only SQL query against a declared database. `connections` lists what can be queried and what each one holds -- call it first, you cannot guess a connection name. `schema` lists a connection's tables, or one table's columns when you pass `table`; use it before writing a query rather than assuming column names. `query` runs one SELECT.\n\nRead-only is enforced by the server, not by this tool: a write fails with \"cannot execute ... in a read-only transaction\" however it is phrased, so do not try to find a way round it. One statement per call, no semicolons. Results are capped -- add your own LIMIT and ORDER BY rather than asking for a whole table, and if the output says it was cut, narrow the query instead of repeating it.".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["connections", "schema", "query"],
                        "description": "connections needs nothing; schema needs connection; query needs connection and sql."
                    },
                    "connection": {
                        "type": "string",
                        "description": "Which declared database, by name. Get the names from action=connections."
                    },
                    "sql": {
                        "type": "string",
                        "description": "One SELECT (or WITH ... SELECT, or EXPLAIN), for action=query. No semicolon, no second statement."
                    },
                    "table": {
                        "type": "string",
                        "description": "For action=schema: one table's columns and types instead of the table list."
                    },
                    "rows": {
                        "type": "integer",
                        "description": "How many rows at most, 1 to 500 (default 50)."
                    }
                },
                "required": ["action"]
            }),
        },
    }
}

/// Statements this tool will send.
///
/// An allowlist of opening keywords, not a blacklist of dangerous ones. The
/// server is the real guard (see the module comment), so this exists to fail
/// early with a sentence a model can act on, and to keep an obvious mistake
/// from costing a round trip.
const READ_ONLY_STARTS: [&str; 5] = ["select", "with", "explain", "show", "table"];

#[derive(Debug, PartialEq, Eq)]
pub enum SqlRefusal {
    Empty,
    NotARead(String),
    SeveralStatements,
}

impl std::fmt::Display for SqlRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SqlRefusal::Empty => write!(f, "Error: 'sql' is required for action=query."),
            SqlRefusal::NotARead(word) => write!(
                f,
                "Error: this tool only reads, and {word:?} does not start a read. Begin with \
                 SELECT, WITH, EXPLAIN, SHOW or TABLE. The database itself refuses writes, so \
                 there is no phrasing that would work -- report what you needed instead."
            ),
            SqlRefusal::SeveralStatements => write!(
                f,
                "Error: one statement per call, and no semicolon. Send the second query as a \
                 second call."
            ),
        }
    }
}

/// Vet a statement before it costs a connection.
///
/// The semicolon rule is about clarity rather than safety -- `psql -c` already
/// sends multiple statements in one implicit transaction, which the read-only
/// flag covers -- but a model that chains two queries gets one jumbled result
/// and no way to tell which half failed.
pub fn vet_sql(sql: &str) -> Result<&str, SqlRefusal> {
    let trimmed = sql.trim().trim_end_matches(';').trim();
    if trimmed.is_empty() {
        return Err(SqlRefusal::Empty);
    }
    if trimmed.contains(';') {
        return Err(SqlRefusal::SeveralStatements);
    }
    let first = trimmed
        .split(|c: char| c.is_whitespace() || c == '(')
        .find(|w| !w.is_empty())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !READ_ONLY_STARTS.contains(&first.as_str()) {
        return Err(SqlRefusal::NotARead(first));
    }
    Ok(trimmed)
}

/// Add the read-only and timeout settings to a libpq URL.
///
/// These travel in the connection string rather than as a leading `SET`,
/// because a `SET` is a statement the model's query could follow with its own
/// -- and because `default_transaction_read_only` applied at connection time
/// covers the implicit transaction `psql -c` opens.
fn read_only_url(url: &str) -> String {
    let options = format!(
        "options=-c%20default_transaction_read_only%3Don%20-c%20statement_timeout%3D{}",
        STATEMENT_TIMEOUT_SECS * 1000
    );
    let separator = if url.contains('?') { '&' } else { '?' };
    format!("{url}{separator}{options}")
}

/// Strip anything that could be a credential from a psql error.
///
/// psql puts the connection string in some failure messages, and a transcript
/// outlives the turn: a password echoed into a conversation is a leak nobody
/// goes back to clean up. The connection is named instead, which is all the
/// agent can act on anyway.
fn redact(message: &str, url: &str, name: &str) -> String {
    let mut out = message.replace(url, &format!("<connection {name}>"));
    if let Some(host) = url.split('@').nth(1) {
        out = out.replace(host, &format!("<connection {name}>"));
    }
    out
}

async fn run_psql(connection: &Connection, sql: &str, rows: usize) -> (String, i32) {
    let output = tokio::process::Command::new("psql")
        .env(
            "PGPASSFILE",
            std::env::var("ALEXD_PGPASSFILE").unwrap_or_else(|_| PGPASS_PATH.to_string()),
        )
        // A connection that needs a password must not sit there waiting for
        // one: psql prompts on a tty and the daemon has none, but this is the
        // difference between a clean failure and a 20-second timeout.
        .env("PGCONNECT_TIMEOUT", "10")
        .arg(read_only_url(&connection.url))
        .args([
            // No .psqlrc: the daemon's account could have one, and a pager or
            // a \timing in it would end up in the agent's context.
            "--no-psqlrc",
            "-v",
            "ON_ERROR_STOP=1",
            // Aligned output is prettier and costs columns of padding the
            // context pays for. Tab-separated reads fine and is compact.
            "-A",
            "-F",
            "\t",
            "--pset",
            "footer=off",
            "-c",
        ])
        .arg(sql)
        .output()
        .await;
    let output = match output {
        Ok(output) => output,
        Err(e) => return (format!("Error: cannot run psql: {e}"), -1),
    };
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();

    if !output.status.success() {
        let message = if stderr.is_empty() {
            "psql failed without a message".to_string()
        } else {
            stderr
        };
        return (redact(&message, &connection.url, &connection.name), -1);
    }
    if stdout.is_empty() {
        // Zero rows is an answer. Saying so in a sentence stops a model
        // re-running the same query looking for the output it expected.
        return (
            "0 rows. The query ran and matched nothing -- that is an answer, not a failure."
                .to_string(),
            0,
        );
    }

    // The header line is not a row, so the cap applies to what follows it.
    let mut lines = stdout.lines();
    let header = lines.next().unwrap_or_default().to_string();
    let body: Vec<&str> = lines.collect();
    let shown = body.len().min(rows);
    let mut out = String::new();
    out.push_str(&header);
    out.push('\n');
    for line in body.iter().take(shown) {
        out.push_str(line);
        out.push('\n');
    }
    if body.len() > shown {
        out.push_str(&format!(
            "... {} more rows, not shown. Add ORDER BY and LIMIT to the query rather than \
             asking again.\n",
            body.len() - shown
        ));
    }
    (crate::truncate_for_model(&out, MAX_OUTPUT_CHARS), 0)
}

/// The table list, or one table's columns.
///
/// A fixed query and not one the model writes: this is the call it makes
/// *before* it knows the schema, so it cannot be asked to name a catalog view
/// to read the catalog. `information_schema` rather than `pg_catalog` because
/// the column names are the ones a model has seen before.
fn schema_sql(table: &str) -> String {
    if table.is_empty() {
        "SELECT table_schema, table_name FROM information_schema.tables \
         WHERE table_schema NOT IN ('pg_catalog', 'information_schema') \
         ORDER BY table_schema, table_name"
            .to_string()
    } else {
        // The table name goes in as a parameter-shaped literal, quoted by
        // doubling, so a name with a quote in it cannot close the string. It
        // is read-only either way, but a broken query is a wasted iteration.
        // `table_schema` is projected, not filtered out: `table_name` alone is
        // ambiguous, and two tables of the same name in two schemas would come
        // back merged with nothing in the output to say so. Showing the schema
        // costs one narrow column and makes the ambiguity visible instead of
        // silent.
        format!(
            "SELECT table_schema, column_name, data_type, is_nullable \
             FROM information_schema.columns \
             WHERE table_name = '{}' ORDER BY table_schema, ordinal_position",
            table.replace('\'', "''")
        )
    }
}

pub async fn execute_sql_query(tc: &ToolCall) -> (String, i32) {
    let arg = |key: &str| {
        tc.function
            .arguments
            .get(key)
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim()
            .to_string()
    };
    let Some(config) = SqlConfig::load() else {
        return (
            "Error: no databases are configured on this host (/var/lib/alex/sql.toml is \
             missing or malformed), so there is nothing this tool can query. Report that \
             rather than trying another way."
                .to_string(),
            -1,
        );
    };
    let rows = tc
        .function
        .arguments
        .get("rows")
        .and_then(|v| v.as_u64())
        .map(|n| (n as usize).clamp(1, MAX_ROWS))
        .unwrap_or(DEFAULT_ROWS);

    let action = arg("action");
    if action == "connections" {
        if config.connections.is_empty() {
            return (
                "No databases are declared, so this tool cannot query anything.".to_string(),
                0,
            );
        }
        let mut out = String::from("Databases that can be queried, read-only:\n");
        for connection in &config.connections {
            out.push_str(&format!(
                "  {} -- {}\n",
                connection.name,
                if connection.description.is_empty() {
                    "(no description)"
                } else {
                    &connection.description
                }
            ));
        }
        return (out, 0);
    }

    let wanted = arg("connection");
    if wanted.is_empty() {
        return (
            format!(
                "Error: 'connection' is required. Declared: {}. Call action=connections to see \
                 what each one holds.",
                config.names()
            ),
            -1,
        );
    }
    let Some(connection) = config.find(&wanted) else {
        return (
            format!(
                "Error: {wanted:?} is not a declared database. Declared: {}. This is the whole \
                 list -- there is no other way to reach one, so do not try a URL.",
                config.names()
            ),
            -1,
        );
    };

    match action.as_str() {
        "schema" => run_psql(connection, &schema_sql(&arg("table")), MAX_ROWS).await,
        "query" => match vet_sql(&arg("sql")) {
            Ok(sql) => run_psql(connection, sql, rows).await,
            Err(refusal) => (refusal.to_string(), -1),
        },
        other => (
            format!("Error: unknown action {other:?}. Use connections, schema or query."),
            -1,
        ),
    }
}

pub struct SqlQuery;

impl crate::Tool for SqlQuery {
    fn name(&self) -> &'static str {
        "sql_query"
    }
    fn definition(&self) -> Tool {
        sql_query_tool()
    }
    fn label(&self, args: &serde_json::Value) -> String {
        let at = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or_default();
        match at("action") {
            "connections" => "sql_query connections".to_string(),
            "schema" => format!("sql_query schema {} {}", at("connection"), at("table")),
            _ => format!("sql_query {} {}", at("connection"), at("sql")),
        }
    }
    fn signature(&self, args: &serde_json::Value) -> String {
        format!(
            "sql_query:{}:{}:{}:{}",
            crate::arg(args, "action"),
            crate::arg(args, "connection"),
            crate::arg(args, "sql"),
            crate::arg(args, "table")
        )
    }
    /// A row count is evidence a model's report is not: "the table has the
    /// column" either comes back or it does not.
    fn observes(&self) -> bool {
        true
    }
    fn execute<'a>(&'a self, call: &'a ToolCall) -> crate::Running<'a> {
        Box::pin(execute_sql_query(call))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The allowlist, and the shapes that reach it. `with` has to be in --
    /// a CTE is how any real analytical query starts -- and the server is what
    /// stops `WITH x AS (DELETE ... RETURNING *) SELECT * FROM x`, which this
    /// check would happily pass. That division of labour is the design.
    #[test]
    fn only_a_statement_that_starts_a_read_is_sent() {
        for sql in [
            "SELECT 1",
            "select * from trades limit 5",
            "WITH t AS (SELECT 1) SELECT * FROM t",
            "EXPLAIN SELECT 1",
            "  (SELECT 1)  ",
            "SELECT 1;",
        ] {
            assert!(vet_sql(sql).is_ok(), "{sql} should be accepted");
        }
        for sql in [
            "DELETE FROM trades",
            "update trades set x = 1",
            "DROP TABLE trades",
            "CREATE TABLE t(i int)",
            "DO $$ BEGIN END $$",
            "COPY t FROM '/etc/passwd'",
        ] {
            assert!(
                matches!(vet_sql(sql), Err(SqlRefusal::NotARead(_))),
                "{sql} should be refused"
            );
        }
        assert_eq!(vet_sql("   ").unwrap_err(), SqlRefusal::Empty);
        assert_eq!(
            vet_sql("SELECT 1; SELECT 2").unwrap_err(),
            SqlRefusal::SeveralStatements
        );
    }

    /// The refusal has to close the door, not just shut it. A model told "no"
    /// tries another phrasing; told that the server refuses every phrasing, it
    /// reports instead -- which is the behaviour that ends a turn.
    #[test]
    fn the_refusal_tells_the_model_not_to_look_for_another_phrasing() {
        let message = vet_sql("DELETE FROM trades").unwrap_err().to_string();
        assert!(message.contains("refuses writes"), "{message}");
        assert!(message.contains("no phrasing"), "{message}");
    }

    /// Pinned because it is the actual guarantee, and because the escaping is
    /// easy to get wrong: `%20` for the space between the two `-c` settings,
    /// `%3D` for the equals inside the first one. Verified against PostgreSQL
    /// 18.6 on 2026-10-10 -- `create table` came back "cannot execute CREATE
    /// TABLE in a read-only transaction".
    #[test]
    fn the_connection_carries_read_only_and_a_timeout() {
        let url = read_only_url("postgres://rhizome@server.lan/rhizome");
        assert!(url.contains("?options="), "{url}");
        assert!(url.contains("default_transaction_read_only%3Don"), "{url}");
        assert!(url.contains("statement_timeout%3D20000"), "{url}");
        // A URL that already has a query string keeps it.
        let with_query = read_only_url("postgres://h/db?sslmode=require");
        assert!(
            with_query.contains("sslmode=require&options="),
            "{with_query}"
        );
    }

    /// A password in a transcript outlives the turn that leaked it. psql puts
    /// the connection string in some of its failures, so the URL is removed
    /// from every message before the agent sees one.
    #[test]
    fn a_connection_string_never_survives_into_an_error() {
        let url = "postgres://rhizome:s3cret@server.lan/rhizome";
        let message = format!("could not connect to server: {url}, host server.lan/rhizome down");
        let safe = redact(&message, url, "rhizome");
        assert!(!safe.contains("s3cret"), "{safe}");
        assert!(!safe.contains("server.lan"), "{safe}");
        assert!(safe.contains("<connection rhizome>"), "{safe}");
    }

    #[test]
    fn a_connection_is_found_by_name_whatever_the_case() {
        let cfg: SqlConfig = toml::from_str(
            "[[connections]]\nname = \"rhizome\"\nurl = \"postgres://h/r\"\n\
             [[connections]]\nname = \"orders\"\nurl = \"postgres://h/m\"\n",
        )
        .expect("parses");
        assert!(cfg.find("RHIZOME").is_some());
        assert!(cfg.find(" orders ").is_some());
        assert!(cfg.find("postgres://h/r").is_none(), "a URL is not a name");
        assert_eq!(cfg.names(), "rhizome, orders");
    }

    /// `schema` with no table must not need the model to know a catalog view,
    /// because this is the call it makes before it knows anything.
    /// The whole chain, against the real database, because every piece of it
    /// can be right while the assembly is wrong: the `options=` escaping, the
    /// explicit `PGPASSFILE` the daemon needs because its account has no
    /// usable home, the role's grants, and the rendering.
    ///
    /// Ignored: it needs `orders-postgres` up and a pgpass holding the
    /// `alex_ro` line. Run it after `scripts/alex-sql-role`:
    ///
    ///     cargo test -p alexd sql::tests::queries_orders_for_real -- --ignored --nocapture
    #[tokio::test]
    #[ignore]
    async fn queries_orders_for_real() {
        let dir = std::env::temp_dir().join(format!("alexd-sql-e2e-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sql.toml");
        std::fs::write(
            &path,
            "[[connections]]\nname = \"orders\"\n\
             url = \"postgres://alex_ro@127.0.0.1:5432/orders_prod\"\n\
             description = \"the live trading database\"\n",
        )
        .unwrap();
        // SAFETY: this test is ignored and is the only one reading either
        // variable, so nothing races it.
        unsafe {
            std::env::set_var("ALEXD_SQL_CONFIG", &path);
            std::env::set_var(
                "ALEXD_PGPASSFILE",
                format!("{}/alex-pgpass", std::env::var("HOME").unwrap()),
            );
        }

        let call = |arguments: serde_json::Value| ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: "sql_query".to_string(),
                arguments,
            },
        };

        let (out, code) = execute_sql_query(&call(serde_json::json!({
            "action": "connections"
        })))
        .await;
        println!("--- connections ---\n{out}");
        assert_eq!(code, 0, "{out}");
        assert!(out.contains("orders"), "{out}");

        let (out, code) = execute_sql_query(&call(serde_json::json!({
            "action": "query",
            "connection": "orders",
            "sql": "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY table_name",
            "rows": 5
        })))
        .await;
        println!("--- query ---\n{out}");
        assert_eq!(code, 0, "{out}");
        assert!(out.contains("table_name"), "the header is missing: {out}");
        assert!(
            out.contains("more rows, not shown"),
            "the cap did not apply: {out}"
        );

        // The guarantee, exercised rather than asserted about: a
        // data-modifying CTE gets past `vet_sql`, because `WITH` does open a
        // read, and the SERVER is what refuses it. This is the shape a keyword
        // blacklist would wave through.
        //
        // `WHERE false` is deliberate, and it is not decoration: this runs
        // against the live trading database, so the statement has to be
        // harmless in the world where the test FAILS. A `DELETE ... RETURNING`
        // would exercise the guard just as well and destroy real data the day
        // the flag stops arriving -- which is precisely the day this test is
        // supposed to tell us about. `CREATE TABLE` was the first attempt and
        // was worthless: it is a syntax error inside a CTE, so it never
        // reached the guard at all.
        let (out, code) = execute_sql_query(&call(serde_json::json!({
            "action": "query",
            "connection": "orders",
            "sql": "WITH x AS (INSERT INTO bags SELECT * FROM bags WHERE false RETURNING *) \
                    SELECT count(*) FROM x"
        })))
        .await;
        println!("--- write through a data-modifying CTE ---\n{out}");
        assert_eq!(code, -1, "a write must fail: {out}");
        assert!(
            out.contains("read-only transaction"),
            "it must be the server's read-only guard that refused, not a syntax \
             error or a missing table: {out}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every connection the HOST declares actually answers.
    ///
    /// Distinct from the test above, which pins the module against one
    /// hand-written fixture. This one reads `/var/lib/alex/sql.toml` -- the
    /// file the daemon will read -- so it catches the failures a unit test
    /// cannot: a typo in a database name, a role without CONNECT, a pgpass
    /// line whose host string does not match the URL (libpq compares the
    /// string, it does not resolve, so `localhost` never matches
    /// `127.0.0.1`), or a connection declared and never granted.
    ///
    /// It reads the pgpass from `$HOME` rather than `/var/lib/alex/pgpass`,
    /// which is 0600 alex:alex and unreadable by the user running the tests.
    ///
    ///     cargo test -p alexd sql::tests::every_declared_connection_answers -- --ignored --nocapture
    #[tokio::test]
    #[ignore]
    async fn every_declared_connection_answers() {
        // The repository copy, not `/var/lib/alex/sql.toml`: that directory is
        // 0700 alex, so the installed file is unreadable by whoever runs the
        // tests even though its own mode is 0644. `make install-sql-config`
        // copies this file verbatim, so the connections are the same ones.
        let declared = concat!(env!("CARGO_MANIFEST_DIR"), "/../config/sql.toml");
        let Some(config) = SqlConfig::from_path(declared) else {
            panic!("{declared} is missing or malformed");
        };
        assert!(
            !config.connections.is_empty(),
            "{declared} declares no connection"
        );
        // SAFETY: this test is ignored and is the only reader of either
        // variable, so nothing races it.
        unsafe {
            std::env::set_var("ALEXD_SQL_CONFIG", declared);
            std::env::set_var(
                "ALEXD_PGPASSFILE",
                format!("{}/alex-pgpass", std::env::var("HOME").unwrap()),
            );
        }

        for connection in &config.connections {
            let call = ToolCall {
                id: None,
                function: llm::ToolCallFunction {
                    name: "sql_query".to_string(),
                    arguments: serde_json::json!({
                        "action": "schema",
                        "connection": connection.name,
                    }),
                },
            };
            let (out, code) = execute_sql_query(&call).await;
            let tables = out.lines().count().saturating_sub(1);
            println!("{:<12} exit {code}, {tables} rows", connection.name);
            assert_eq!(code, 0, "{} failed: {out}", connection.name);
            assert!(
                tables > 0,
                "{} answered with no table at all, which means the role can \
                 connect but sees nothing -- check GRANT SELECT: {out}",
                connection.name
            );
            // Never, under any circumstances, in a result the model reads.
            assert!(
                !out.contains("password"),
                "{} leaked something about credentials: {out}",
                connection.name
            );
        }
    }

    #[test]
    fn schema_is_a_fixed_query_and_quotes_a_table_name() {
        assert!(schema_sql("").contains("information_schema.tables"));
        assert!(schema_sql("trades").contains("table_name = 'trades'"));
        // The schema travels in the projection. `table_name` alone matches in
        // every schema at once, and without this column two same-named tables
        // come back as one listing with nothing saying so.
        assert!(
            schema_sql("trades").contains("SELECT table_schema, column_name"),
            "{}",
            schema_sql("trades")
        );
        assert!(
            schema_sql("trades").contains("ORDER BY table_schema, ordinal_position"),
            "{}",
            schema_sql("trades")
        );
        assert!(
            schema_sql("it's").contains("'it''s'"),
            "{}",
            schema_sql("it's")
        );
    }

    /// The example is what someone without this deployment starts from, and
    /// nothing else reads it: a field renamed in `SqlConfig` would leave it
    /// silently disabling the tool on its first install.
    #[test]
    fn the_shipped_example_parses() {
        let cfg: SqlConfig =
            toml::from_str(include_str!("../../../config/sql.example.toml")).expect("parses");
        assert_eq!(cfg.connections[0].name, "app");
    }
}
