//! Cutting tool output to what a model can be shown.

/// Truncate a string to at most `max_bytes`, snapping to a char boundary.
/// Cut a tool result down to `max_bytes` **and say so**, for the one path that
/// feeds the model.
///
/// [`truncate_str`] cuts and appends nothing. That is right for the seventy-odd
/// log previews it serves, and wrong for the single call in
/// [`compact_agent_messages`] that rewrites what the model reads: a `read_file`
/// result then stops mid-line with no marker, so the model believes it has seen
/// the whole file and computes line numbers against a document it has not read.
/// That is how an edit lands in the middle of the wrong section.
///
/// The cut is a tail cut, which is the dangerous shape: the head survives and
/// looks complete. So the marker carries the last line number that survived,
/// which turns a silent amputation into an instruction the model can act on --
/// file tool results are line-numbered `N\tcontent`, and `offset` is exactly
/// what `read_file` takes to continue.
///
/// The partial last line is dropped rather than kept. A half-line numbered
/// `138` invites an edit against a line whose content the model only half saw.
pub fn truncate_for_model(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let cut = &s[..end];
    // Drop whatever is left of the line the cut landed in.
    let kept = match cut.rfind('\n') {
        Some(nl) => &cut[..nl],
        None => "",
    };
    let dropped = s.len() - kept.len();
    match last_numbered_line(kept) {
        Some(line) => format!(
            "{kept}\n[cut here: {dropped} bytes removed. This output stops at line \
             {line}; the file continues — read again with offset={} for the rest.]",
            line + 1
        ),
        None => {
            format!("{kept}\n[cut here: {dropped} bytes removed. This output is incomplete.]")
        }
    }
}

/// The number of the last `N\t…` line, for results that carry line numbers.
fn last_numbered_line(s: &str) -> Option<usize> {
    s.lines().rev().find_map(|line| {
        let (num, _) = line.split_once('\t')?;
        num.trim().parse::<usize>().ok()
    })
}

pub fn truncate_str(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[cfg(test)]
mod truncate_for_model_tests {
    use super::*;

    fn numbered(lines: usize) -> String {
        (1..=lines)
            .map(|n| format!("{n}\tligne numéro {n} avec du texte pour occuper la place"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn a_short_result_is_returned_untouched() {
        let s = numbered(3);
        assert_eq!(truncate_for_model(&s, 10_000), s);
    }

    /// The whole point: a cut result must not look like a complete one.
    #[test]
    fn a_cut_result_says_it_was_cut_and_where_to_resume() {
        let out = truncate_for_model(&numbered(200), 600);
        assert!(out.contains("cut here"), "no marker: {out}");
        assert!(out.contains("bytes removed"));
        assert!(
            out.contains("offset="),
            "the marker must be actionable: {out}"
        );
    }

    /// The resume offset is the line after the last one the model actually saw.
    #[test]
    fn the_offset_follows_the_last_surviving_line() {
        let out = truncate_for_model(&numbered(200), 600);
        let last = out
            .lines()
            .rfind(|l| l.contains('\t'))
            .and_then(|l| l.split_once('\t'))
            .and_then(|(n, _)| n.trim().parse::<usize>().ok())
            .unwrap();
        assert!(
            out.contains(&format!("offset={}", last + 1)),
            "last surviving line {last}, marker says otherwise: {out}"
        );
    }

    /// A half-read line invites an edit against content the model only half saw.
    #[test]
    fn the_partial_last_line_is_dropped() {
        let s = numbered(200);
        let out = truncate_for_model(&s, 600);
        for line in out.lines().filter(|l| l.contains('\t')) {
            assert!(
                s.contains(line),
                "a line survived in a form the file never had: {line:?}"
            );
        }
    }

    /// Not every tool result is line-numbered. It still must not look whole.
    #[test]
    fn output_without_line_numbers_still_declares_the_cut() {
        let out = truncate_for_model(&"du texte sans numéros\n".repeat(200), 300);
        assert!(out.contains("incomplet"), "{out}");
        assert!(!out.contains("offset="), "no line number to point at");
    }

    /// The cut lands on a char boundary, not inside a multi-byte character.
    #[test]
    fn a_cut_never_splits_a_character() {
        let s = "é".repeat(500);
        let out = truncate_for_model(&s, 301);
        assert!(out.contains("incomplet"));
    }
}
