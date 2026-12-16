# Rust Project Rules

## Setup
- `cargo init` or `cargo new`. Never write Cargo.toml by hand.
- Edition 2024: `ref mut` is forbidden in match ergonomics, use `&mut`.

## Dependencies
- `cargo add serde --features derive --manifest-path /workspace/<project>/Cargo.toml`.
  Never add a dependency by editing Cargo.toml.
- Edit Cargo.toml only for workspace members or to fix a cargo error.

## Editing
- `find_block` before `edit_file`, always. Counting lines by hand corrupts braces,
  and a corrupted file costs more turns than the lookup saves.
- If `cargo check` fails after an edit, `read_file` the file and rewrite it whole
  with `write_file` rather than patching the damage.

## Commands
- Pass `--manifest-path /workspace/<project>/Cargo.toml` rather than changing
  directory, so a command works wherever it runs from.

## Validation
All three must pass, run separately:
`cargo check`, `cargo clippy --no-deps -- -Dwarnings`, `cargo test`.
