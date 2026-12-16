//! Reading a server-sent event stream.

use std::ops::ControlFlow;

use anyhow::{Context, Result};

/// Call `on_data` with the payload of every `data:` line of an SSE response,
/// until the stream ends or `on_data` breaks.
///
/// alexd writes one JSON object per event, on one line, so a line is the unit
/// and the blank line between events needs no special treatment. A payload is
/// handed over the moment its line is complete: a caller that stops early, on a
/// timeout for instance, keeps every event read until then.
pub async fn for_each_data(
    mut response: reqwest::Response,
    mut on_data: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<()> {
    let mut buffer = String::new();
    while let Some(chunk) = response.chunk().await.context("reading the event stream")? {
        buffer.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(pos) = buffer.find('\n') {
            if let Some(data) = data_of(&buffer[..pos])
                && on_data(data).is_break()
            {
                return Ok(());
            }
            buffer.drain(..=pos);
        }
    }
    // A last line the stream did not terminate.
    if let Some(data) = data_of(buffer.trim()) {
        let _ = on_data(data);
    }
    Ok(())
}

/// The payload of a `data:` line, with or without the space after the colon.
fn data_of(line: &str) -> Option<&str> {
    let data = line.trim_end_matches('\r').strip_prefix("data:")?.trim();
    (!data.is_empty()).then_some(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_data_line_is_read_with_or_without_its_space() {
        assert_eq!(data_of("data: {}"), Some("{}"));
        assert_eq!(data_of("data:{}"), Some("{}"));
        assert_eq!(data_of("data: {}\r"), Some("{}"));
        assert_eq!(data_of("event: message"), None);
        assert_eq!(data_of("data:"), None);
    }
}
