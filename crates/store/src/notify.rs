/// One tab-separated line per assistant reply, for the desktop relay.
///
/// **Why here and not at the call sites.** `insert_message_full` is the single
/// place every message goes through; `lib.rs` alone reaches it, directly or via
/// its wrappers, from 31 places. Hooking those would mean a rule to remember at
/// every future insertion, and a rule written beside what it governs goes stale
/// silently -- which is how this codebase lost a window size, a skill budget
/// and a read limit. Derived from the choke point, a new call site is covered
/// by existing.
///
/// **Why a line and not a notification.** alexd runs as `User=alex` with
/// `ProtectHome=true`. The session bus it would need is `/run/user/1000/bus`,
/// mode 0700 and owned by the desktop user. Granting the daemon a route into
/// the graphical session, or the session a route into the daemon's
/// credentials, both widen what a process holding the alexd token can reach.
/// So nothing is granted: systemd captures this line into the journal, which
/// the desktop user can already read, and `scripts/alex-notify` turns it into
/// `notify-send` from inside the session.
///
/// Fields are tab-separated and newlines are folded, because the relay reads
/// one event per line. Both fields are escaped for Pango: the desktop renders
/// the body as markup, so a bare `<`, `>` or `&` would vanish or break the
/// parse.
pub(crate) fn emit_desktop_event(
    title: Option<&str>,
    speaker: Option<&str>,
    content: &str,
    metadata: Option<&str>,
) {
    if let Some(line) = desktop_event_line(title, speaker, content, metadata, &human_handle()) {
        println!("{line}");
    }
}

/// The handle the human answers to, for deciding that a reply is addressed to
/// them rather than to another agent.
///
/// An env var rather than a constant because a person's name has no business
/// being compiled in, and `Environment=` in the unit is where a deployment says
/// who it belongs to. Unset, it is `human`: the word an agent reaches for when
/// it has not been told a name.
pub fn human_handle() -> String {
    std::env::var("ALEXD_HUMAN").unwrap_or_else(|_| "human".to_string())
}

/// True when `content` addresses `handle` with an `@mention`.
///
/// The character after the handle has to be checked: without it `@human` is
/// found inside `@humanbot`, and every reply mentioning a hypothetical
/// namesake would interrupt. `@` alone is not enough either -- it appears in
/// every email address the agents quote -- so the match must start the token.
fn addresses_human(content: &str, handle: &str) -> bool {
    let needle = format!("@{handle}");
    let mut from = 0;
    while let Some(at) = content[from..].find(&needle) {
        let start = from + at;
        let before_ok = start == 0
            || !content[..start]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '@');
        let after = content[start + needle.len()..].chars().next();
        let after_ok = after.is_none_or(|c| !c.is_alphanumeric() && c != '_' && c != '-');
        if before_ok && after_ok {
            return true;
        }
        from = start + needle.len();
    }
    false
}

/// The line itself, or `None` when this reply is not worth relaying.
fn desktop_event_line(
    title: Option<&str>,
    speaker: Option<&str>,
    content: &str,
    metadata: Option<&str>,
    human: &str,
) -> Option<String> {
    // A moulinette run creates a conversation per exercise and answers in each
    // one. A full suite would be 55 notifications nobody asked for, so the
    // suite is excluded by the prefix it names its conversations with.
    let title = title.unwrap_or("conversation");
    if title.starts_with("moulinette-") {
        return None;
    }
    let speaker = speaker.unwrap_or("alex");
    let mut body: String = content.chars().take(180).collect();
    if content.chars().count() > 180 {
        body.push('\u{2026}');
    }
    // Urgency is the only lever that makes a notification persist -- mako
    // discards any expiry a sender asks for -- so `critical` has to mean
    // something or persistence stops meaning anything. Two cases earn it, and
    // both are things only the human can move forward:
    //
    //   - the turn failed. Read from the metadata rather than from the text:
    //     the failure reply is ordinary French prose, and matching on its
    //     wording would break the first time the wording changes.
    //   - the reply addresses the human by name, which is an agent handing
    //     something back rather than reporting.
    let failed = metadata
        .and_then(|m| serde_json::from_str::<serde_json::Value>(m).ok())
        .and_then(|v| v.get("failed").and_then(|f| f.as_bool()))
        .unwrap_or(false);
    let urgency = if failed || addresses_human(content, human) {
        "critical"
    } else {
        "normal"
    };
    Some(format!(
        "NOTIFY\t{urgency}\t{}\t{}",
        escape_desktop(&format!("{speaker} \u{2014} {title}")),
        escape_desktop(&body)
    ))
}

/// Pango-escape and fold to one line, so one event stays one journal line.
fn escape_desktop(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace(['\n', '\r', '\t'], " ")
}

#[cfg(test)]
mod desktop_event_tests {
    use super::*;

    fn line(content: &str, metadata: Option<&str>) -> Option<String> {
        desktop_event_line(Some("pando"), Some("coder"), content, metadata, "human")
    }

    #[test]
    fn a_reply_becomes_one_tab_separated_line() {
        let l = line("C'est fait.", None).unwrap();
        let fields: Vec<&str> = l.split('\t').collect();
        assert_eq!(fields.len(), 4, "the relay reads exactly four fields");
        assert_eq!(fields[0], "NOTIFY");
        assert_eq!(fields[1], "normal");
        assert_eq!(fields[2], "coder \u{2014} pando");
        assert_eq!(fields[3], "C'est fait.");
    }

    /// A full suite answers in 55 conversations. None of them is news.
    #[test]
    fn a_moulinette_conversation_is_not_relayed() {
        assert!(
            desktop_event_line(
                Some("moulinette-55_spec_agent"),
                Some("command"),
                "ok",
                None,
                "human"
            )
            .is_none()
        );
    }

    /// The desktop renders the body as markup. An unescaped `<` takes the rest
    /// of the line with it, and a tab would split one event into two fields.
    #[test]
    fn markup_and_newlines_cannot_break_the_line() {
        let l = line("a < b & c\nsuite\tfin", None).unwrap();
        let fields: Vec<&str> = l.split('\t').collect();
        assert_eq!(fields.len(), 4, "a tab in the body must not add a field");
        assert_eq!(fields[3], "a &lt; b &amp; c suite fin");
    }

    #[test]
    fn a_long_reply_is_cut_on_characters_not_bytes() {
        let content = "\u{e9}".repeat(400);
        let l = line(&content, None).unwrap();
        let body = l.split('\t').nth(3).unwrap();
        assert_eq!(
            body.chars().count(),
            181,
            "180 characters plus the ellipsis"
        );
        assert!(body.ends_with('\u{2026}'));
    }

    /// A turn that failed is read from the metadata, never from the wording.
    #[test]
    fn a_failed_turn_is_critical() {
        let l = line(
            "coder n'a pas pu mener la t\u{e2}che \u{e0} bien.",
            Some(r#"{"failed":true}"#),
        )
        .unwrap();
        assert_eq!(l.split('\t').nth(1), Some("critical"));
        // The same sentence without the flag is an ordinary reply.
        let l = line("coder n'a pas pu mener la t\u{e2}che \u{e0} bien.", None).unwrap();
        assert_eq!(l.split('\t').nth(1), Some("normal"));
    }

    #[test]
    fn metadata_without_the_flag_stays_normal() {
        let l = line("ok", Some(r#"{"mentions":[8]}"#)).unwrap();
        assert_eq!(l.split('\t').nth(1), Some("normal"));
        // Malformed metadata must not be read as a failure.
        let l = line("ok", Some("not json")).unwrap();
        assert_eq!(l.split('\t').nth(1), Some("normal"));
    }

    #[test]
    fn a_reply_addressed_to_the_human_is_critical() {
        let l = line("@human je bloque sur les droits.", None).unwrap();
        assert_eq!(l.split('\t').nth(1), Some("critical"));
    }

    /// The bug this guards: `@human` is a prefix of other handles, and `@`
    /// appears in every email address an agent quotes.
    #[test]
    fn a_near_miss_does_not_interrupt() {
        for text in [
            "@humanbot a r\u{e9}pondu",
            "\u{e9}crire \u{e0} jean@human.fr",
            "voir @human2 plus bas",
            "le compte human existe",
        ] {
            let l = line(text, None).unwrap();
            assert_eq!(
                l.split('\t').nth(1),
                Some("normal"),
                "{text:?} must not be critical"
            );
        }
    }

    #[test]
    fn the_handle_is_not_hardcoded() {
        let l = desktop_event_line(Some("t"), Some("a"), "@alice ?", None, "alice").unwrap();
        assert_eq!(l.split('\t').nth(1), Some("critical"));
    }
}
