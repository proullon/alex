//! Tool calls written as XML text by models that do not emit structured ones.

/// Recover tool calls that a model emitted as literal text instead of as
/// structured calls.
///
/// qwen3-coder does this once the tool count passes roughly five (ollama#11621,
/// goose#6883), and Ollama's own parser is intermittently unreliable even when
/// the model does emit the XML (ollama#17276). The text looks like:
///
/// ```text
/// <function=write_file>
/// <parameter=path>
/// /workspace/fib.py
/// </parameter>
/// <parameter=content>
/// print("hi")
/// </parameter>
/// </function>
/// </tool_call>
/// ```
///
/// Values are wrapped in newlines by the emitter, so exactly one leading and
/// one trailing newline is removed — the rest of the value is preserved
/// verbatim, because `content` is usually file content where whitespace and
/// blank lines matter. Every value stays a JSON string; the tool layer already
/// handles string arguments. Returns `None` when nothing parses, so the caller
/// can fall through to its normal handling.
pub(crate) fn parse_xml_tool_calls(text: &str, tools: &[llm::Tool]) -> Option<Vec<llm::ToolCall>> {
    const FN_OPEN: &str = "<function=";
    let mut calls = Vec::new();
    let mut rest = text;

    while let Some(start) = rest.find(FN_OPEN) {
        let after = &rest[start + FN_OPEN.len()..];
        let Some(name_end) = after.find('>') else {
            break;
        };
        let name = after[..name_end].trim();
        // The body runs to </function>, or to the end if the model truncated.
        let body_start = &after[name_end + 1..];
        let (body, consumed) = match body_start.find("</function>") {
            Some(end) => (&body_start[..end], end + "</function>".len()),
            None => (body_start, body_start.len()),
        };

        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            rest = &body_start[consumed..];
            continue;
        }

        let mut args = serde_json::Map::new();
        let mut param_rest = body;
        while let Some(p_start) = param_rest.find("<parameter=") {
            let after_p = &param_rest[p_start + "<parameter=".len()..];
            let Some(key_end) = after_p.find('>') else {
                break;
            };
            let key = after_p[..key_end].trim();
            let value_start = &after_p[key_end + 1..];
            let (raw, next) = match value_start.find("</parameter>") {
                Some(end) => (&value_start[..end], end + "</parameter>".len()),
                None => (value_start, value_start.len()),
            };
            if !key.is_empty() {
                let value = coerce_xml_arg(tools, name, key, strip_wrapping_newlines(raw));
                args.insert(key.to_string(), value);
            }
            param_rest = &value_start[next..];
        }

        calls.push(llm::ToolCall {
            id: None,
            function: llm::ToolCallFunction {
                name: name.to_string(),
                arguments: serde_json::Value::Object(args),
            },
        });
        rest = &body_start[consumed..];
    }

    (!calls.is_empty()).then_some(calls)
}

/// JSON type declared for `param` of `tool_name`, e.g. "integer" or "string".
pub(crate) fn declared_arg_type<'a>(
    tools: &'a [llm::Tool],
    tool_name: &str,
    param: &str,
) -> Option<&'a str> {
    tools
        .iter()
        .find(|t| t.function.name == tool_name)?
        .function
        .parameters
        .get("properties")?
        .get(param)?
        .get("type")?
        .as_str()
}

/// XML parameters arrive as text, but `edit_file` reads `start_line` with
/// `as_u64()`, which yields `None` for a JSON string and silently falls back to
/// line 0 — a wrong edit rather than a failed one. Coerce using the tool's own
/// declared schema so numeric params become numbers and everything else stays a
/// string verbatim (file content that happens to be "42" must not become a
/// number).
pub(crate) fn coerce_xml_arg(
    tools: &[llm::Tool],
    tool_name: &str,
    param: &str,
    raw: String,
) -> serde_json::Value {
    match declared_arg_type(tools, tool_name, param) {
        Some("integer") | Some("number") => match raw.trim().parse::<i64>() {
            Ok(n) => serde_json::Value::from(n),
            Err(_) => match raw.trim().parse::<f64>() {
                Ok(f) => serde_json::json!(f),
                Err(_) => serde_json::Value::String(raw),
            },
        },
        Some("boolean") => match raw.trim() {
            "true" => serde_json::Value::Bool(true),
            "false" => serde_json::Value::Bool(false),
            _ => serde_json::Value::String(raw),
        },
        _ => serde_json::Value::String(raw),
    }
}

/// Remove exactly one leading and one trailing newline (with an optional \r),
/// preserving all other whitespace in the value.
pub(crate) fn strip_wrapping_newlines(s: &str) -> String {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    let s = s
        .strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s);
    s.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::*;

    #[test]
    fn test_xml_edit_file_line_numbers_become_integers() {
        // The silent-corruption case: edit_file reads start_line with as_u64(),
        // so a JSON string would fall back to line 0 and edit the wrong place.
        let text = "<function=edit_file>\n<parameter=path>\n/workspace/a.rs\n</parameter>\n<parameter=start_line>\n5\n</parameter>\n<parameter=end_line>\n10\n</parameter>\n<parameter=new_content>\nfoo\n</parameter>\n</function>";
        let calls = parse_xml_tool_calls(text, &agent_tools()).expect("parses");
        let args = &calls[0].function.arguments;
        assert_eq!(
            args["start_line"].as_u64(),
            Some(5),
            "must be a JSON number"
        );
        assert_eq!(args["end_line"].as_u64(), Some(10));
        assert_eq!(args["path"], "/workspace/a.rs");
        assert_eq!(args["new_content"], "foo");
    }

    #[test]
    fn test_xml_numeric_looking_string_stays_a_string() {
        // write_file's content is declared a string: "42" must not become 42,
        // or the file would be written empty.
        let text = "<function=write_file>\n<parameter=path>\n/workspace/n.txt\n</parameter>\n<parameter=content>\n42\n</parameter>\n</function>";
        let calls = parse_xml_tool_calls(text, &agent_tools()).expect("parses");
        assert_eq!(calls[0].function.arguments["content"], "42");
        assert!(calls[0].function.arguments["content"].is_string());
    }

    #[test]
    fn test_parse_xml_tool_calls_real_write_file() {
        let calls = parse_xml_tool_calls(XML_WRITE_FILE, &agent_tools()).expect("should parse");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "write_file");
        let args = &calls[0].function.arguments;
        assert_eq!(args["path"], "/workspace/fib.py");
        // Content must survive verbatim: blank lines and indentation intact,
        // only the emitter's wrapping newlines removed.
        let content = args["content"].as_str().unwrap();
        assert!(content.starts_with("#!/usr/bin/env python3\n\na, b = 0, 1"));
        assert!(content.ends_with("a, b = b, a + b"));
        assert!(content.contains("    print(a)"), "indentation preserved");
    }

    #[test]
    fn test_parse_xml_tool_calls_real_run_command() {
        let text = "<function=run_command>\n<parameter=command>\nchmod +x /workspace/fib.py\n</parameter>\n</function>\n</tool_call>";
        let calls = parse_xml_tool_calls(text, &agent_tools()).expect("should parse");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "run_command");
        assert_eq!(
            calls[0].function.arguments["command"],
            "chmod +x /workspace/fib.py"
        );
    }

    #[test]
    fn test_parse_xml_tool_calls_multiple_and_truncated() {
        let two = "<function=run_command>\n<parameter=command>\nls\n</parameter>\n</function>\n<function=read_file>\n<parameter=path>\n/workspace/a.txt\n</parameter>\n</function>";
        let calls = parse_xml_tool_calls(two, &agent_tools()).expect("should parse");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "run_command");
        assert_eq!(calls[1].function.arguments["path"], "/workspace/a.txt");

        // A response cut off mid-emission still yields what it stated.
        let cut = "<function=run_command>\n<parameter=command>\nls -la\n";
        let calls = parse_xml_tool_calls(cut, &agent_tools()).expect("should salvage");
        assert_eq!(calls[0].function.arguments["command"], "ls -la");
    }

    #[test]
    fn test_parse_xml_tool_calls_rejects_prose() {
        // Ordinary prose must not be mistaken for a tool call — otherwise the
        // acted-or-fail nudge would never fire when it should.
        assert!(
            parse_xml_tool_calls("I will now create the file for you.", &agent_tools()).is_none()
        );
        assert!(parse_xml_tool_calls("", &agent_tools()).is_none());
        assert!(parse_xml_tool_calls("Use the <function> syntax", &agent_tools()).is_none());
        // Mentioning the marker in prose without a name yields nothing.
        assert!(parse_xml_tool_calls("<function=>", &agent_tools()).is_none());
        assert!(parse_xml_tool_calls("<function=not a name>", &agent_tools()).is_none());
    }

    #[test]
    fn test_parse_xml_tool_calls_no_params() {
        let calls = parse_xml_tool_calls("<function=read_file>\n</function>", &agent_tools())
            .expect("parses");
        assert_eq!(calls[0].function.name, "read_file");
        assert!(calls[0].function.arguments.as_object().unwrap().is_empty());
    }

    #[test]
    fn test_strip_wrapping_newlines_preserves_inner_whitespace() {
        assert_eq!(strip_wrapping_newlines("\nfoo\n"), "foo");
        assert_eq!(strip_wrapping_newlines("\r\nfoo\r\n"), "foo");
        // Only ONE newline each side: a deliberate trailing blank line stays.
        assert_eq!(strip_wrapping_newlines("\nfoo\n\n"), "foo\n");
        assert_eq!(strip_wrapping_newlines("  spaced  "), "  spaced  ");
        assert_eq!(strip_wrapping_newlines(""), "");
    }
}
