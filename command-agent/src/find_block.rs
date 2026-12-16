/// Block extraction logic for `find_block` tool.
///
/// Given a file's lines and a match line index, extracts the surrounding logical
/// block (function, class, struct, JSON object, XML element, etc.) with correct
/// boundaries.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockMode {
    BraceBlock,
    IndentBlock,
    JsonBlock,
    XmlBlock,
    Window,
}

impl std::fmt::Display for BlockMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BraceBlock => write!(f, "brace_block"),
            Self::IndentBlock => write!(f, "indent_block"),
            Self::JsonBlock => write!(f, "json_block"),
            Self::XmlBlock => write!(f, "xml_block"),
            Self::Window => write!(f, "window"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockResult {
    pub start_line: usize, // 0-based
    pub end_line: usize,   // 0-based inclusive
    pub mode: BlockMode,
}

/// Detect the block mode from a file extension.
pub fn detect_mode(extension: &str) -> BlockMode {
    match extension {
        "rs" | "go" | "c" | "cpp" | "h" | "hpp" | "java" | "js" | "ts" | "jsx" | "tsx" | "cs"
        | "swift" | "kt" | "kts" => BlockMode::BraceBlock,
        "py" | "pyi" => BlockMode::IndentBlock,
        "json" | "jsonl" => BlockMode::JsonBlock,
        "xml" | "html" | "htm" | "svg" => BlockMode::XmlBlock,
        _ => BlockMode::Window,
    }
}

/// Extract the block surrounding `match_line` (0-based index into `lines`).
/// `max_lines` caps the returned block size.
pub fn extract_block(
    lines: &[&str],
    match_line: usize,
    mode: BlockMode,
    max_lines: usize,
) -> BlockResult {
    let result = match mode {
        BlockMode::BraceBlock => extract_brace_block(lines, match_line),
        BlockMode::IndentBlock => extract_indent_block(lines, match_line),
        BlockMode::JsonBlock => extract_json_block(lines, match_line),
        BlockMode::XmlBlock => extract_xml_block(lines, match_line),
        BlockMode::Window => None,
    };

    match result {
        Some(mut br) => {
            clamp_block(&mut br, match_line, max_lines, lines.len());
            br
        }
        None => {
            // Fallback to window
            window_block(lines.len(), match_line, max_lines)
        }
    }
}

fn window_block(total_lines: usize, match_line: usize, max_lines: usize) -> BlockResult {
    if total_lines <= max_lines {
        return BlockResult {
            start_line: 0,
            end_line: total_lines.saturating_sub(1),
            mode: BlockMode::Window,
        };
    }
    let half = max_lines / 2;
    let start = if match_line < half {
        0
    } else if match_line + half >= total_lines {
        total_lines - max_lines
    } else {
        match_line - half
    };
    let end = (start + max_lines - 1).min(total_lines - 1);
    BlockResult {
        start_line: start,
        end_line: end,
        mode: BlockMode::Window,
    }
}

fn clamp_block(block: &mut BlockResult, match_line: usize, max_lines: usize, total: usize) {
    let block_size = block.end_line - block.start_line + 1;
    if block_size <= max_lines {
        return;
    }
    // Keep block start, ensure match line is included, truncate
    let mut end = block.start_line + max_lines - 1;
    if end < match_line {
        // Shift so match line is included
        let shift = match_line - end;
        block.start_line += shift;
        end = match_line;
    }
    block.end_line = end.min(total - 1);
}

// --- Brace block ---

/// Count unbalanced brackets in a line, skipping those inside strings and after // comments.
fn count_brackets(line: &str, open: char, close: char) -> i32 {
    let chars: Vec<char> = line.chars().collect();
    let len = chars.len();
    let mut depth = 0i32;
    let mut in_string = false;
    let mut i = 0;

    while i < len {
        let ch = chars[i];

        // Char literal detection: 'X' or '\X' (skip content to avoid '"' confusing in_string)
        // Distinguishes from lifetimes ('a, 'static) by requiring closing ' at position +2 or +3
        if ch == '\'' && !in_string {
            if i + 2 < len && chars[i + 1] == '\\' && i + 3 < len && chars[i + 3] == '\'' {
                // '\X' pattern (e.g., '\\', '\"', '\n')
                i += 4;
                continue;
            } else if i + 2 < len && chars[i + 2] == '\'' {
                // 'X' pattern (e.g., 'a', '"', '{')
                i += 3;
                continue;
            }
            // Lifetime or standalone ' — just skip it
            i += 1;
            continue;
        }
        if ch == '\\' && in_string {
            i += 2; // skip escaped char in string
            continue;
        }
        if ch == '"' {
            in_string = !in_string;
            i += 1;
            continue;
        }
        if in_string {
            i += 1;
            continue;
        }
        // Line comment — stop processing
        if ch == '/' && i + 1 < len && chars[i + 1] == '/' {
            break;
        }
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
        }
        i += 1;
    }
    depth
}

fn extract_brace_block(lines: &[&str], match_line: usize) -> Option<BlockResult> {
    // Scan up from match_line tracking brace depth (reversed: } = +1, { = -1)
    let mut depth = 0i32;
    let mut block_start = match_line;
    let mut found = false;

    for i in (0..=match_line).rev() {
        let d = count_brackets(lines[i], '}', '{');
        depth += d;
        if depth < 0 {
            // Found unmatched '{' — this is the block opener
            block_start = i;
            found = true;
            break;
        }
        block_start = i;
    }

    if !found {
        return None;
    }

    // Continue up past doc comments and attributes
    while block_start > 0 {
        let prev = lines[block_start - 1].trim_start();
        if prev.starts_with("///")
            || prev.starts_with("//!")
            || prev.starts_with("#[")
            || prev.starts_with("@")
        {
            block_start -= 1;
        } else {
            break;
        }
    }

    // From block_start, scan down tracking forward depth until balanced
    let mut fwd_depth = 0i32;
    let mut block_end = block_start;
    let mut seen_open = false;
    for (i, line) in lines.iter().enumerate().skip(block_start) {
        fwd_depth += count_brackets(line, '{', '}');
        block_end = i;
        if fwd_depth > 0 {
            seen_open = true;
        }
        if seen_open && fwd_depth <= 0 {
            break;
        }
    }

    // If still unbalanced, extend to end
    if fwd_depth > 0 {
        block_end = lines.len() - 1;
    }

    Some(BlockResult {
        start_line: block_start,
        end_line: block_end,
        mode: BlockMode::BraceBlock,
    })
}

// --- Indent block ---

fn line_indent(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

const INDENT_KEYWORDS: &[&str] = &[
    "def ",
    "class ",
    "async def ",
    "if ",
    "for ",
    "while ",
    "with ",
    "try:",
    "match ",
    "elif ",
    "else:",
    "except ",
    "except:",
    "finally:",
];

fn extract_indent_block(lines: &[&str], match_line: usize) -> Option<BlockResult> {
    let match_indent = line_indent(lines[match_line]);

    // Scan up for a line with less indent that starts with a keyword
    let mut block_start = match_line;
    for i in (0..match_line).rev() {
        let trimmed = lines[i].trim_start();
        if trimmed.is_empty() {
            continue;
        }
        let indent = line_indent(lines[i]);
        if indent < match_indent {
            let is_keyword = INDENT_KEYWORDS.iter().any(|kw| trimmed.starts_with(kw));
            if is_keyword {
                block_start = i;
                // Continue past decorators
                while block_start > 0 && lines[block_start - 1].trim_start().starts_with('@') {
                    block_start -= 1;
                }
                break;
            }
        }
    }

    if block_start == match_line {
        // The match line itself might be a keyword
        let trimmed = lines[match_line].trim_start();
        let is_keyword = INDENT_KEYWORDS.iter().any(|kw| trimmed.starts_with(kw));
        if !is_keyword {
            return None;
        }
    }

    let parent_indent = line_indent(lines[block_start]);

    // Scan down: skip blank lines, stop when non-blank line has indent <= parent
    let mut block_end = match_line;
    for (i, line) in lines.iter().enumerate().skip(match_line + 1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            // Include blank lines tentatively
            block_end = i;
            continue;
        }
        if line_indent(line) <= parent_indent {
            break;
        }
        block_end = i;
    }

    // Trim trailing blank lines
    while block_end > match_line && lines[block_end].trim().is_empty() {
        block_end -= 1;
    }

    Some(BlockResult {
        start_line: block_start,
        end_line: block_end,
        mode: BlockMode::IndentBlock,
    })
}

// --- JSON block ---

fn json_bracket_balance(line: &str) -> (i32, i32) {
    // Returns (brace_balance, bracket_balance)
    let mut braces = 0i32;
    let mut brackets = 0i32;
    let mut in_string = false;
    let mut escape = false;
    for ch in line.chars() {
        if escape {
            escape = false;
            continue;
        }
        if ch == '\\' && in_string {
            escape = true;
            continue;
        }
        if ch == '"' {
            in_string = !in_string;
            continue;
        }
        if in_string {
            continue;
        }
        match ch {
            '{' => braces += 1,
            '}' => braces -= 1,
            '[' => brackets += 1,
            ']' => brackets -= 1,
            _ => {}
        }
    }
    (braces, brackets)
}

fn extract_json_block(lines: &[&str], match_line: usize) -> Option<BlockResult> {
    // Scan up tracking combined balance (reversed for upward scan)
    let mut brace_depth = 0i32;
    let mut bracket_depth = 0i32;
    let mut block_start = match_line;
    let mut found = false;

    for i in (0..=match_line).rev() {
        let (bd, kd) = json_bracket_balance(lines[i]);
        // Negate for upward scanning: } counts as +1, { as -1
        brace_depth -= bd;
        bracket_depth -= kd;
        if brace_depth < 0 || bracket_depth < 0 {
            block_start = i;
            found = true;
            break;
        }
        block_start = i;
    }

    if !found {
        return None;
    }

    // Scan down from block_start tracking forward balance
    let mut fwd_brace = 0i32;
    let mut fwd_bracket = 0i32;
    let mut block_end = block_start;
    for (i, line) in lines.iter().enumerate().skip(block_start) {
        let (bd, kd) = json_bracket_balance(line);
        fwd_brace += bd;
        fwd_bracket += kd;
        block_end = i;
        if fwd_brace <= 0 && fwd_bracket <= 0 && i > block_start {
            break;
        }
    }

    Some(BlockResult {
        start_line: block_start,
        end_line: block_end,
        mode: BlockMode::JsonBlock,
    })
}

// --- XML block ---

/// Extract tag name from an opening tag like `<div class="foo">` → "div"
fn extract_tag_name(s: &str) -> Option<&str> {
    let s = s.trim();
    if !s.starts_with('<') || s.starts_with("</") || s.starts_with("<!") || s.starts_with("<?") {
        return None;
    }
    let inner = &s[1..];
    // Self-closing tags don't count
    if s.ends_with("/>") {
        return None;
    }
    let end = inner.find(|c: char| c.is_whitespace() || c == '>' || c == '/')?;
    Some(&inner[..end])
}

/// Extract tag name from closing tag `</div>` → "div"
fn extract_closing_tag_name(s: &str) -> Option<&str> {
    let s = s.trim();
    if !s.contains("</") {
        return None;
    }
    let start = s.find("</")?;
    let inner = &s[start + 2..];
    let end = inner.find('>')?;
    Some(inner[..end].trim())
}

fn extract_xml_block(lines: &[&str], match_line: usize) -> Option<BlockResult> {
    // Scan up for an unpaired opening tag
    let mut close_stack: Vec<String> = Vec::new();

    for i in (0..=match_line).rev() {
        let line = lines[i].trim();

        // Check for closing tags first
        if let Some(name) = extract_closing_tag_name(line) {
            close_stack.push(name.to_string());
        }

        // Check for opening tags
        if let Some(name) = extract_tag_name(line) {
            if let Some(pos) = close_stack.iter().rposition(|n| n == name) {
                close_stack.remove(pos);
            } else {
                // Unpaired opener — this is our enclosing element
                let block_start = i;
                // Scan down for matching close
                let mut nested = 0usize;
                for (j, jline_raw) in lines.iter().enumerate().skip(block_start + 1) {
                    let jline = jline_raw.trim();
                    if let Some(n) = extract_tag_name(jline)
                        && n == name
                    {
                        nested += 1;
                    }
                    if let Some(n) = extract_closing_tag_name(jline)
                        && n == name
                    {
                        if nested == 0 {
                            return Some(BlockResult {
                                start_line: block_start,
                                end_line: j,
                                mode: BlockMode::XmlBlock,
                            });
                        }
                        nested -= 1;
                    }
                }
                // No matching close found — return to end of file
                return Some(BlockResult {
                    start_line: block_start,
                    end_line: lines.len() - 1,
                    mode: BlockMode::XmlBlock,
                });
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- Mode detection ---

    #[test]
    fn test_detect_mode_rust() {
        assert_eq!(detect_mode("rs"), BlockMode::BraceBlock);
    }

    #[test]
    fn test_detect_mode_python() {
        assert_eq!(detect_mode("py"), BlockMode::IndentBlock);
    }

    #[test]
    fn test_detect_mode_json() {
        assert_eq!(detect_mode("json"), BlockMode::JsonBlock);
    }

    #[test]
    fn test_detect_mode_html() {
        assert_eq!(detect_mode("html"), BlockMode::XmlBlock);
    }

    #[test]
    fn test_detect_mode_txt() {
        assert_eq!(detect_mode("txt"), BlockMode::Window);
    }

    // --- Brace block ---

    #[test]
    fn test_brace_simple_function() {
        let src = "fn main() {\n    println!(\"hello\");\n}\n";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 1, BlockMode::BraceBlock, 120);
        assert_eq!(result.mode, BlockMode::BraceBlock);
        assert_eq!(result.start_line, 0);
        assert_eq!(result.end_line, 2);
    }

    #[test]
    fn test_brace_nested_fn_in_impl() {
        let src = "\
impl Foo {
    fn bar() {
        let x = 1;
    }

    fn baz() {
        let y = 2;
    }
}";
        let lines: Vec<&str> = src.lines().collect();
        // Match on "let x = 1" (line 2)
        let result = extract_block(&lines, 2, BlockMode::BraceBlock, 120);
        assert_eq!(result.mode, BlockMode::BraceBlock);
        assert_eq!(result.start_line, 1);
        assert_eq!(result.end_line, 3);
    }

    #[test]
    fn test_brace_go_function() {
        let src = "\
package main

func hello() {
\tfmt.Println(\"hello\")
}";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 3, BlockMode::BraceBlock, 120);
        assert_eq!(result.mode, BlockMode::BraceBlock);
        assert_eq!(result.start_line, 2);
        assert_eq!(result.end_line, 4);
    }

    #[test]
    fn test_brace_string_with_braces() {
        let src = "fn test() {\n    let s = \"{ not a block }\";\n}\n";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 1, BlockMode::BraceBlock, 120);
        assert_eq!(result.start_line, 0);
        assert_eq!(result.end_line, 2);
    }

    #[test]
    fn test_brace_doc_comments() {
        let src = "\
/// This is a doc comment.
/// More docs.
fn documented() {
    do_thing();
}";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 3, BlockMode::BraceBlock, 120);
        assert_eq!(result.start_line, 0); // includes doc comments
        assert_eq!(result.end_line, 4);
    }

    // --- Indent block ---

    #[test]
    fn test_indent_simple_def() {
        let src = "\
def hello():
    print('hello')
    print('world')

x = 1";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 1, BlockMode::IndentBlock, 120);
        assert_eq!(result.mode, BlockMode::IndentBlock);
        assert_eq!(result.start_line, 0);
        assert_eq!(result.end_line, 2);
    }

    #[test]
    fn test_indent_class_method() {
        let src = "\
class Foo:
    def bar(self):
        return 1

    def baz(self):
        return 2";
        let lines: Vec<&str> = src.lines().collect();
        // Match on "return 1" (line 2)
        let result = extract_block(&lines, 2, BlockMode::IndentBlock, 120);
        assert_eq!(result.mode, BlockMode::IndentBlock);
        assert_eq!(result.start_line, 1);
        assert_eq!(result.end_line, 2);
    }

    #[test]
    fn test_indent_decorator() {
        let src = "\
@staticmethod
def helper():
    pass";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 2, BlockMode::IndentBlock, 120);
        assert_eq!(result.mode, BlockMode::IndentBlock);
        assert_eq!(result.start_line, 0); // includes decorator
        assert_eq!(result.end_line, 2);
    }

    // --- JSON block ---

    #[test]
    fn test_json_simple_object() {
        let src = "{\n  \"name\": \"alex\",\n  \"version\": 1\n}";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 1, BlockMode::JsonBlock, 120);
        assert_eq!(result.mode, BlockMode::JsonBlock);
        assert_eq!(result.start_line, 0);
        assert_eq!(result.end_line, 3);
    }

    #[test]
    fn test_json_nested_object() {
        let src = "\
{
  \"outer\": {
    \"inner\": \"value\"
  }
}";
        let lines: Vec<&str> = src.lines().collect();
        // Match on "inner" (line 2)
        let result = extract_block(&lines, 2, BlockMode::JsonBlock, 120);
        assert_eq!(result.mode, BlockMode::JsonBlock);
        assert_eq!(result.start_line, 1);
        assert_eq!(result.end_line, 3);
    }

    // --- XML block ---

    #[test]
    fn test_xml_simple_element() {
        let src = "<div>\n  <p>Hello</p>\n</div>";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 1, BlockMode::XmlBlock, 120);
        assert_eq!(result.mode, BlockMode::XmlBlock);
        assert_eq!(result.start_line, 0);
        assert_eq!(result.end_line, 2);
    }

    #[test]
    fn test_xml_nested_element() {
        let src = "\
<html>
  <body>
    <div>Content</div>
  </body>
</html>";
        let lines: Vec<&str> = src.lines().collect();
        // Match on "Content" (line 2)
        let result = extract_block(&lines, 2, BlockMode::XmlBlock, 120);
        assert_eq!(result.mode, BlockMode::XmlBlock);
        assert_eq!(result.start_line, 1);
        assert_eq!(result.end_line, 3);
    }

    // --- Window ---

    #[test]
    fn test_window_centered() {
        let lines: Vec<&str> = (0..20).map(|_| "line").collect();
        let result = extract_block(&lines, 10, BlockMode::Window, 5);
        assert_eq!(result.mode, BlockMode::Window);
        assert_eq!(result.start_line, 8);
        assert_eq!(result.end_line, 12);
    }

    #[test]
    fn test_window_start_edge() {
        let lines: Vec<&str> = (0..20).map(|_| "line").collect();
        let result = extract_block(&lines, 1, BlockMode::Window, 5);
        assert_eq!(result.mode, BlockMode::Window);
        assert_eq!(result.start_line, 0);
        assert_eq!(result.end_line, 4);
    }

    #[test]
    fn test_window_end_edge() {
        let lines: Vec<&str> = (0..20).map(|_| "line").collect();
        let result = extract_block(&lines, 19, BlockMode::Window, 5);
        assert_eq!(result.mode, BlockMode::Window);
        assert_eq!(result.start_line, 15);
        assert_eq!(result.end_line, 19);
    }

    // --- Cross-cutting ---

    #[test]
    fn test_max_lines_clamp() {
        let src = "\
fn big() {
    line1;
    line2;
    line3;
    line4;
    line5;
    line6;
    line7;
    line8;
    line9;
    line10;
}";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 1, BlockMode::BraceBlock, 5);
        let block_lines = result.end_line - result.start_line + 1;
        assert!(block_lines <= 5);
        // Match line (1) must be included
        assert!(result.start_line <= 1 && result.end_line >= 1);
    }

    #[test]
    fn test_brace_fallback_to_window() {
        // Plain text with no braces — should fallback to Window
        let src = "hello\nworld\nfoo\nbar";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 1, BlockMode::BraceBlock, 120);
        assert_eq!(result.mode, BlockMode::Window);
    }

    // --- Real-world cases from live agent usage ---

    #[test]
    fn test_indent_class_with_multiple_methods() {
        // Based on BPE class from wiki_tokenizer/core.py
        let src = "\
class BPE:
    \"\"\"Byte-Pair Encoding class.\"\"\"

    def __init__(self):
        self.vocab = {}

    def train(self, text_file_path: str):
        \"\"\"Train BPE from a text file.\"\"\"
        with open(text_file_path) as f:
            raw = f.read()

    def encode(self, text: str) -> list:
        \"\"\"Encode text into token IDs.\"\"\"
        return []

    def decode(self, ids: list) -> str:
        \"\"\"Decode token IDs back to text.\"\"\"
        return ''

def standalone():
    pass";
        let lines: Vec<&str> = src.lines().collect();
        // Match on "class BPE" (line 0) — should get entire class
        let result = extract_block(&lines, 0, BlockMode::IndentBlock, 120);
        assert_eq!(result.mode, BlockMode::IndentBlock);
        assert_eq!(result.start_line, 0);
        assert_eq!(result.end_line, 17); // last line of class body (return '')
    }

    #[test]
    fn test_indent_inner_method_of_class() {
        // Match on a method inside a class — should get just that method
        let src = "\
class BPE:
    def __init__(self):
        self.vocab = {}

    def encode(self, text: str) -> list:
        result = []
        for char in text:
            result.append(self.vocab.get(char, 0))
        return result

    def decode(self, ids: list) -> str:
        return ''";
        let lines: Vec<&str> = src.lines().collect();
        // Match on "result = []" (line 5) — nearest enclosing block is def encode
        let result = extract_block(&lines, 5, BlockMode::IndentBlock, 120);
        assert_eq!(result.mode, BlockMode::IndentBlock);
        assert_eq!(result.start_line, 4); // def encode
        assert_eq!(result.end_line, 8); // return result
    }

    #[test]
    fn test_indent_standalone_function_after_class() {
        let src = "\
class Foo:
    def bar(self):
        pass

def standalone(x):
    return x + 1

def another():
    pass";
        let lines: Vec<&str> = src.lines().collect();
        // Match on "return x + 1" (line 5)
        let result = extract_block(&lines, 5, BlockMode::IndentBlock, 120);
        assert_eq!(result.mode, BlockMode::IndentBlock);
        assert_eq!(result.start_line, 4); // def standalone
        assert_eq!(result.end_line, 5);
    }

    #[test]
    fn test_indent_multiple_occurrences() {
        // Simulates occurrence selection — find "def " at different positions
        let src = "\
def encode(text):
    pass

def decode(tokens):
    pass";
        let lines: Vec<&str> = src.lines().collect();
        // First occurrence (line 0)
        let r0 = extract_block(&lines, 0, BlockMode::IndentBlock, 120);
        assert_eq!(r0.start_line, 0);
        assert_eq!(r0.end_line, 1);
        // Second occurrence (line 3)
        let r1 = extract_block(&lines, 3, BlockMode::IndentBlock, 120);
        assert_eq!(r1.start_line, 3);
        assert_eq!(r1.end_line, 4);
    }

    // --- Rust-specific brace block tests (from real-life find_block output) ---

    #[test]
    fn test_brace_enum_with_derive() {
        // Based on: pub enum BlockMode with #[derive(...)]
        let src = "\
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockMode {
    BraceBlock,
    IndentBlock,
    JsonBlock,
    Window,
}

pub fn other() {}";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 3, BlockMode::BraceBlock, 120);
        assert_eq!(result.mode, BlockMode::BraceBlock);
        assert_eq!(result.start_line, 2); // includes #[derive]
        assert_eq!(result.end_line, 8); // closing }
    }

    #[test]
    fn test_brace_impl_block() {
        // Based on: impl Display for BlockMode
        let src = "\
pub enum Foo { A, B }

impl std::fmt::Display for Foo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::A => write!(f, \"a\"),
            Self::B => write!(f, \"b\"),
        }
    }
}

fn other() {}";
        let lines: Vec<&str> = src.lines().collect();
        // Match on "impl" line
        let result = extract_block(&lines, 2, BlockMode::BraceBlock, 120);
        assert_eq!(result.mode, BlockMode::BraceBlock);
        assert_eq!(result.start_line, 2);
        assert_eq!(result.end_line, 9);
    }

    #[test]
    fn test_brace_nested_fn_in_impl_block() {
        // Based on: fn fmt inside impl Display — should find inner fn, not whole impl
        let src = "\
impl std::fmt::Display for Foo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::A => write!(f, \"a\"),
            Self::B => write!(f, \"b\"),
        }
    }
}";
        let lines: Vec<&str> = src.lines().collect();
        // Match on "fn fmt" (line 1) — should get inner fn, not the whole impl
        let result = extract_block(&lines, 1, BlockMode::BraceBlock, 120);
        assert_eq!(result.mode, BlockMode::BraceBlock);
        assert_eq!(result.start_line, 1); // fn fmt
        assert_eq!(result.end_line, 6); // closing } of fn
    }

    #[test]
    fn test_brace_struct_with_serde_attributes() {
        // Based on: FindBlockRequest struct with #[derive] and #[serde]
        let src = "\
fn other() {}

#[derive(Deserialize)]
struct FindBlockRequest {
    path: String,
    query: String,
    #[serde(default)]
    occurrence: Option<usize>,
    #[serde(default)]
    max_lines: Option<usize>,
}

fn another() {}";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 4, BlockMode::BraceBlock, 120);
        assert_eq!(result.mode, BlockMode::BraceBlock);
        assert_eq!(result.start_line, 2); // includes #[derive]
        assert_eq!(result.end_line, 10);
    }

    #[test]
    fn test_brace_async_fn_with_proc_macro() {
        // Based on: #[tokio::main] async fn main
        let src = "\
fn setup() {}

#[tokio::main]
async fn main() {
    let app = Router::new()
        .route(\"/health\", get(health));

    let listener = TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}";
        let lines: Vec<&str> = src.lines().collect();
        let result = extract_block(&lines, 3, BlockMode::BraceBlock, 120);
        assert_eq!(result.mode, BlockMode::BraceBlock);
        assert_eq!(result.start_line, 2); // includes #[tokio::main]
        assert_eq!(result.end_line, 9);
    }

    #[test]
    fn test_brace_char_literal_with_quote() {
        // Regression: '"' char literal was confusing count_brackets
        // The " inside a char literal should NOT toggle in_string
        let src = "\
fn process(ch: char) -> bool {
    let is_quote = ch == '\"';
    is_quote
}";
        let lines: Vec<&str> = src.lines().collect();
        // Match on line 1 (the '"' char literal line)
        let result = extract_block(&lines, 1, BlockMode::BraceBlock, 120);
        assert_eq!(result.mode, BlockMode::BraceBlock);
        assert_eq!(result.start_line, 0);
        assert_eq!(result.end_line, 3);
    }

    #[test]
    fn test_brace_match_on_signature_multiline() {
        // When match is on fn signature but { is on a later line, and there's nothing
        // above — no enclosing { found, falls back to Window. This matches real-life
        // behavior observed with `pub fn extract_block` at file top.
        let src = "\
pub fn extract_block(
    lines: &[&str],
    match_line: usize,
    mode: BlockMode,
) -> BlockResult {
    let result = match mode {
        BlockMode::BraceBlock => None,
        _ => None,
    };
    result.unwrap()
}";
        let lines: Vec<&str> = src.lines().collect();
        // Match on "pub fn extract_block" (line 0) — no enclosing { above → Window
        let result = extract_block(&lines, 0, BlockMode::BraceBlock, 120);
        assert_eq!(result.mode, BlockMode::Window);
        assert_eq!(result.start_line, 0);
        assert_eq!(result.end_line, 10); // Window covers entire small file
    }
}

/// Walking a directory tree for `find_block`.
///
/// Its own module because the question it answers is not the one the rest of
/// this file answers: where a block starts and ends is about syntax, which
/// files to even look at is about the tree.
pub mod tree {
    use std::path::{Path, PathBuf};

    /// Directories never worth searching: build output and vendored code.
    ///
    /// Not a preference. A cloned repository's `target/` holds more files than
    /// the source by two orders of magnitude, and every one of them would be
    /// read whole to look for a query that belongs to the source.
    pub const SKIPPED: &[&str] = &[
        ".git",
        "target",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".gradle",
        "build",
        "dist",
        ".next",
        ".cargo",
        ".idea",
    ];

    /// `*` and `?` only, matched against the file name.
    ///
    /// Deliberately not a glob library. The patterns this has to serve are
    /// `*.rs`, `Cargo.toml`, `test_*.py` — adding a dependency to the agent
    /// image for that means rebuilding the image to change a filter.
    pub fn matches(pattern: &str, name: &str) -> bool {
        fn go(p: &[u8], n: &[u8]) -> bool {
            match p.first() {
                None => n.is_empty(),
                Some(b'*') => go(&p[1..], n) || (!n.is_empty() && go(p, &n[1..])),
                Some(b'?') => !n.is_empty() && go(&p[1..], &n[1..]),
                Some(c) => n.first() == Some(c) && go(&p[1..], &n[1..]),
            }
        }
        go(pattern.as_bytes(), name.as_bytes())
    }

    /// Every file under `root`, depth-first, skipping [`SKIPPED`] directories
    /// and anything the pattern rejects.
    ///
    /// `limit` caps what is returned; `scanned` caps what is looked at, so a
    /// pattern that matches nothing in a huge tree still terminates.
    pub fn files(
        root: &Path,
        pattern: Option<&str>,
        limit: usize,
        scan_limit: usize,
    ) -> Vec<PathBuf> {
        let mut found = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        let mut scanned = 0usize;
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut batch: Vec<PathBuf> =
                entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
            // Stable order, so two runs over the same tree answer the same.
            batch.sort();
            for path in batch {
                scanned += 1;
                if scanned > scan_limit || found.len() >= limit {
                    return found;
                }
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if path.is_dir() {
                    if !SKIPPED.contains(&name) {
                        stack.push(path);
                    }
                } else if pattern.is_none_or(|p| matches(p, name)) {
                    found.push(path);
                }
            }
        }
        found
    }
}

#[cfg(test)]
mod tree_tests {
    use super::tree;

    #[test]
    fn a_pattern_matches_the_file_name() {
        assert!(tree::matches("*.rs", "lib.rs"));
        assert!(!tree::matches("*.rs", "lib.rss"));
        assert!(tree::matches("Cargo.toml", "Cargo.toml"));
        assert!(tree::matches("test_*.py", "test_pool.py"));
        assert!(!tree::matches("test_*.py", "pool.py"));
        assert!(tree::matches("?.rs", "a.rs"));
        assert!(!tree::matches("?.rs", "ab.rs"));
        assert!(tree::matches("*", "anything"));
    }

    /// The pathological case for a backtracking matcher: many stars against a
    /// long non-matching name. It must answer, not hang.
    #[test]
    fn many_stars_still_terminate() {
        assert!(!tree::matches("*a*a*a*a*b", &"a".repeat(24)));
    }

    #[test]
    fn build_output_is_never_searched() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("src")).unwrap();
        std::fs::create_dir_all(root.path().join("target/debug")).unwrap();
        std::fs::create_dir_all(root.path().join(".git")).unwrap();
        std::fs::write(root.path().join("src/lib.rs"), "fn a() {}").unwrap();
        std::fs::write(root.path().join("target/debug/lib.rs"), "fn a() {}").unwrap();
        std::fs::write(root.path().join(".git/config"), "x").unwrap();

        let found = tree::files(root.path(), Some("*.rs"), 100, 10_000);
        let names: Vec<String> = found
            .iter()
            .map(|p| p.strip_prefix(root.path()).unwrap().display().to_string())
            .collect();
        assert_eq!(names, vec!["src/lib.rs"]);
    }

    #[test]
    fn the_limit_is_honoured() {
        let root = tempfile::tempdir().unwrap();
        for i in 0..10 {
            std::fs::write(root.path().join(format!("f{i}.rs")), "x").unwrap();
        }
        assert_eq!(tree::files(root.path(), None, 3, 10_000).len(), 3);
    }
}
