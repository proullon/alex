//! The Continuity credential Alex acts under.
//!
//! Continuity enforces bearer auth and scopes every query to the calling
//! account, so an unauthenticated request is not "less privileged" — it is
//! rejected outright. Agents that run `continuity` in a container therefore
//! need a real token, and the one they get is the `alex` account's: tasks the
//! agents create are owned by `alex`, visible to `human` through sharing
//! rather than because everyone uses one identity.
//!
//! This is a *different* credential from `/var/lib/alex/token`, and points the
//! other way: that one is what clients must present **to** alexd, this one is
//! what Alex presents **to** continuity. Reusing a single file would ship
//! alexd's own bearer token into every agent container, where an agent could
//! read it out of its environment and impersonate the daemon.

use std::sync::Arc;

/// Where the token lives when the environment does not override it.
///
/// Under `/var/lib/alex` because alexd runs as `User=alex` with
/// `ProtectHome=true`: `~/.config/continuity/token`, where the CLI keeps
/// the human's own token, is not merely the wrong identity — it is unreachable
/// from inside the unit.
pub const DEFAULT_TOKEN_PATH: &str = "/var/lib/alex/continuity-token";

/// A bearer token for continuity, kept out of logs.
#[derive(Clone)]
pub struct ContinuityToken(Arc<String>);

/// Hand-written so the token cannot reach a log line, a panic payload, or a
/// `tracing` field through a derived Debug.
impl std::fmt::Debug for ContinuityToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ContinuityToken(<redacted>)")
    }
}

impl ContinuityToken {
    /// The secret itself. Named to make every use site read as a deliberate
    /// disclosure.
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// Construct directly from a token. Intended for tests.
    pub fn from_token(token: &str) -> Self {
        Self(Arc::new(token.to_string()))
    }
}

/// Load from `CONTINUITY_TOKEN`, falling back to [`DEFAULT_TOKEN_PATH`].
pub fn load() -> Result<Option<ContinuityToken>, String> {
    load_from(DEFAULT_TOKEN_PATH)
}

/// Load from `CONTINUITY_TOKEN`, falling back to `path`.
///
/// The environment wins, matching the precedence the continuity CLI itself
/// uses, so `CONTINUITY_TOKEN=... alexd` acts as that account without
/// disturbing the deployed file.
pub fn load_from(path: &str) -> Result<Option<ContinuityToken>, String> {
    if let Some(t) = from_env() {
        return Ok(Some(t));
    }
    from_file(path)
}

fn from_env() -> Option<ContinuityToken> {
    let raw = std::env::var("CONTINUITY_TOKEN").ok()?;
    let t = raw.trim();
    if t.is_empty() {
        None
    } else {
        Some(ContinuityToken::from_token(t))
    }
}

/// Read the token file.
///
/// Reports a file it cannot read, or one that is empty, as an error rather
/// than as "no token": alexd runs as `User=alex`, so a token written with
/// `sudo tee` and then `chmod 600` ends up owned by root and unreadable by the
/// daemon. Swallowing that would leave every agent silently making
/// unauthenticated calls after the operator had explicitly configured a
/// credential — the same failure that hid a disabled auth layer on 2026-08-26.
///
/// A *missing* file is fine and means no token: that is what lets the daemon
/// be deployed before the credential is.
///
/// The error says "cannot be read", not "exists but cannot be read", because
/// it cannot tell the two apart. `/var/lib/alex` is `drwx------ alex:alex`, so
/// any process that is not alex gets `EACCES` from the directory traversal
/// whether or not the file is there — which is the normal case for a client
/// like moulinette, and why those clients should use `CONTINUITY_TOKEN`.
fn from_file(path: &str) -> Result<Option<ContinuityToken>, String> {
    match std::fs::read_to_string(path) {
        Ok(contents) => {
            let t = contents.trim();
            if t.is_empty() {
                return Err(format!(
                    "continuity token file {path} is empty — remove it to run without a \
                     continuity credential, or write a token into it"
                ));
            }
            Ok(Some(ContinuityToken::from_token(t)))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!(
            "continuity token file {path} cannot be read: {e}. alexd runs as the 'alex' \
             user — check that the file is owned by it (chown alex:alex {path}); note \
             that any other user gets this same error from the 0700 directory whether \
             the file exists or not"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// `from_file` rather than `load_from`, so the tests never touch process
    /// environment: `set_var` is unsafe in edition 2024 and would race the
    /// other tests in the same binary.
    fn write(dir: &tempfile::TempDir, name: &str, contents: &str) -> String {
        let path = dir.path().join(name);
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(contents.as_bytes()).unwrap();
        path.to_str().unwrap().to_string()
    }

    #[test]
    fn a_missing_file_means_no_token() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("absent");
        assert!(from_file(path.to_str().unwrap()).unwrap().is_none());
    }

    #[test]
    fn a_token_file_is_read_and_trimmed() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(&dir, "token", "  deadbeef\n");
        let token = from_file(&path).unwrap().expect("token");
        assert_eq!(token.expose(), "deadbeef");
    }

    /// The whole point of failing closed: an empty file is a misconfiguration,
    /// not consent to run without a credential.
    #[test]
    fn an_empty_file_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(&dir, "token", "\n  \n");
        let err = from_file(&path).expect_err("empty file must not be silently ignored");
        assert!(err.contains("is empty"), "{err}");
    }

    /// The 2026-08-26 failure mode: root-owned, mode 600, daemon runs as alex.
    #[test]
    #[cfg(unix)]
    fn an_unreadable_file_is_an_error_naming_the_owner() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = write(&dir, "token", "deadbeef");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
        if std::fs::File::open(&path).is_ok() {
            // Running as root, which ignores the permission bits. Nothing to
            // assert rather than a false pass.
            return;
        }
        let err = from_file(&path).expect_err("unreadable file must not read as 'no token'");
        assert!(err.contains("cannot be read"), "{err}");
        assert!(err.contains("chown alex:alex"), "{err}");
    }

    #[test]
    fn debug_redacts_the_secret() {
        let token = ContinuityToken::from_token("deadbeef");
        assert_eq!(format!("{token:?}"), "ContinuityToken(<redacted>)");
        assert!(!format!("{token:?}").contains("deadbeef"));
    }
}
