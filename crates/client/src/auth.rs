//! Bearer-token authentication for talking to alexd.
//!
//! The token is optional on purpose: alexd runs unauthenticated until one is
//! configured, so a client with no token must keep working against a daemon
//! that has not enabled auth yet.

use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};

/// Token from `ALEX_TOKEN`, falling back to `~/.config/alex/token`.
/// Empty or whitespace-only values count as absent.
pub fn token() -> Option<String> {
    if let Ok(t) = std::env::var("ALEX_TOKEN") {
        let t = t.trim().to_string();
        if !t.is_empty() {
            return Some(t);
        }
    }
    let home = std::env::var_os("HOME")?;
    let path = std::path::PathBuf::from(home).join(".config/alex/token");
    let t = std::fs::read_to_string(path).ok()?.trim().to_string();
    (!t.is_empty()).then_some(t)
}

/// Default headers carrying the bearer token, or empty when none is set.
pub fn headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    if let Some(t) = token()
        && let Ok(mut value) = HeaderValue::from_str(&format!("Bearer {t}"))
    {
        // Keep the token out of any logging that inspects headers.
        value.set_sensitive(true);
        headers.insert(AUTHORIZATION, value);
    }
    headers
}

/// A `ClientBuilder` pre-loaded with the auth header, for callers that need
/// to set timeouts or other options.
pub fn builder() -> reqwest::ClientBuilder {
    reqwest::Client::builder().default_headers(headers())
}

/// A ready-to-use authenticated client, built once and shared.
///
/// ⚠️ Returns a clone of a single `Client`, never a fresh one. `reqwest::Client`
/// is already an `Arc` around a connection pool and a TLS context: cloning is
/// cheap and is how the type is meant to be used, whereas building one per call
/// re-reads the whole CA store every time and throws away the pool, so every
/// request pays a new TCP and TLS handshake.
///
/// ⚠️ This is also a crash fix, not just a tidy-up. Until 2026-10-01 this
/// function built a new `Client` on each of its twelve call sites, and
/// `prefetch_conversation_histories` spawns one task per conversation without a
/// bound. That had several threads building and dropping TLS contexts at once,
/// and `alex tui` died five times in four days -- four SIGSEGV and one SIGABRT,
/// all with the same stack: `SSL_CTX_free` -> `X509_STORE_free` ->
/// `ASN1_item_free`, with glibc reporting heap corruption.
///
/// 💡 `OnceLock` and not `lazy_static`: the token is read at first use, so a
/// client created before the token file exists would keep empty headers for the
/// life of the process. First use happens after startup, which is when the
/// token is readable.
pub fn client() -> reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| builder().build().unwrap_or_else(|_| reqwest::Client::new()))
        .clone()
}
