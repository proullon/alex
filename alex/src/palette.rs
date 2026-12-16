//! The palette, as tessera derives it from `alex.yaml` (`make palette`).
//!
//! One hue per participant, so a round of several agents reads as
//! several speakers. Assigned by position in the conversation's
//! participant list, not by agent id: the colours should stay stable
//! within a conversation rather than across the whole database.

use ratatui::style::Color;

/// tessera's output, included as it is written: every role of every scheme,
/// most of which the TUI does not draw with yet.
#[allow(dead_code)]
mod tessera {
    include!("../../docs/palette/tessera.rs");
}

/// The colour for the nth speaker in a conversation.
///
/// `bench`, because a terminal is dark -- the same reason it is the palette's
/// default. Wraps rather than running out: a seventh participant borrows the
/// first one's hue, which is better than a colour nobody chose.
pub fn voice(index: usize) -> Color {
    let (r, g, b) = tessera::bench::series(index);
    Color::Rgb(r, g, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The TUI's hues did not move when they started coming from tessera.
    #[test]
    fn the_first_voice_is_still_rose() {
        assert_eq!(voice(0), Color::Rgb(239, 148, 148));
        assert_eq!(voice(6), voice(0));
    }
}
