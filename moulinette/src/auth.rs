//! The continuity credential moulinette cleans up after itself with.
//!
//! alexd's own token comes from `client::auth`; this is the other one.

use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};

/// Where moulinette looks for the `alex` continuity token, in order.
///
/// `CONTINUITY_TOKEN` wins (handled inside the loader), then a copy under the
/// user's own config, then the daemon's file.
///
/// **The user copy is the one that matters here.** The daemon's token is
/// `0600 alex:alex` on purpose — it is the credential every agent container
/// acts under, and loosening it to satisfy a test harness would put it within
/// reach of anything running as this user. moulinette runs as this user, so it
/// gets its own copy or it gets nothing.
fn user_token_path() -> Option<String> {
    std::env::var("HOME")
        .ok()
        .map(|h| format!("{h}/.config/alex/continuity-token"))
}

/// A client authenticated against **continuity**, not alexd.
///
/// Two different credentials pointing at two different services. Reusing
/// `client::auth::client` here — which moulinette did until 2026-09-03 — both failed
/// (continuity rejects the token, so the cleanup silently found nothing to
/// delete) and handed alexd's own bearer token to continuity.
///
/// The identity has to be the `alex` account: the `moulinette-test-*` tasks
/// being cleaned up were created by agents running inside containers, so they
/// are owned by `alex`. The human's token in `~/.config/continuity/token` would
/// authenticate perfectly well and see none of them, which is why this reuses
/// the same lookup the daemon does rather than the CLI's.
pub fn continuity_client() -> reqwest::Client {
    let mut headers = HeaderMap::new();
    // `load_from` checks the environment before the path, so calling it with
    // the user copy covers both, and the daemon's file stays the last resort.
    let user_path = user_token_path();
    let loaded = match user_path.as_deref() {
        Some(path) => match continuity::load_from(path) {
            Ok(Some(t)) => Ok(Some(t)),
            // Absent or unreadable here is not an error: fall through to the
            // daemon's file, which is where it lives on the machine that runs
            // alexd.
            _ => continuity::load(),
        },
        None => continuity::load(),
    };

    match loaded {
        Ok(Some(token)) => {
            if let Ok(mut value) = HeaderValue::from_str(&format!("Bearer {}", token.expose())) {
                value.set_sensitive(true);
                headers.insert(AUTHORIZATION, value);
            }
        }
        // One message for both "absent" and "unreadable", because the fix is
        // the same and the previous wording sent the reader to `export
        // CONTINUITY_TOKEN` — which works for one shell and is forgotten by
        // the next run.
        Ok(None) | Err(_) => eprintln!(
            "Warning: no continuity token moulinette can read — leftover moulinette-test-* \
             tasks will not be cleaned up.\n\
             \x20        Looked at: $CONTINUITY_TOKEN, {}, {}\n\
             \x20        Fix it once with:  make install-moulinette-token",
            user_token_path().unwrap_or_else(|| "~/.config/alex/continuity-token".into()),
            continuity::DEFAULT_TOKEN_PATH
        ),
    }
    reqwest::Client::builder()
        .default_headers(headers)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}
