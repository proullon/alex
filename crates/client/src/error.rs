use reqwest::StatusCode;

/// A request alexd answered with something other than a success.
///
/// Kept apart from transport errors so a caller can tell "alexd refused" from
/// "alexd is unreachable", and print the daemon's own words rather than a
/// generic failure: most refusals carry a JSON `{"error": "..."}` written for
/// a person to read.
#[derive(Debug)]
pub struct HttpError {
    /// The request, as `METHOD /path`.
    pub request: String,
    pub status: StatusCode,
    pub body: String,
}

impl HttpError {
    /// The daemon's `error` field when the body has one, the body otherwise.
    pub fn message(&self) -> String {
        serde_json::from_str::<serde_json::Value>(&self.body)
            .ok()
            .and_then(|v| v.get("error")?.as_str().map(str::to_owned))
            .unwrap_or_else(|| self.body.trim().to_string())
    }
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let body = self.body.trim();
        if body.is_empty() {
            write!(f, "{} failed ({}, empty body)", self.request, self.status)
        } else {
            write!(f, "{} failed ({}): {}", self.request, self.status, body)
        }
    }
}

impl std::error::Error for HttpError {}
