---
name: rust-cargo
description: "Develop and validate Rust projects with Cargo and Clippy. Use when a task changes Rust code, Cargo manifests, workspace members, tests, or lint configuration."
tools:
  - cargo
---

# Rust, Cargo, and Clippy

Use the repository's existing Cargo layout and toolchain. Do not invent a new
workspace or rewrite manifests to make a check pass.

## Discover the project

1. Find the repository root and read its `AGENTS.md`, `AGENT.md`, `README.md`,
   and relevant `Cargo.toml` files.
2. Read the root `Cargo.toml` before running a workspace-wide command. Record
   the package name, workspace members, resolver, required Rust version, and
   declared features.
3. Preserve the current working tree. Inspect `git status --short` and use
   `git -C <repo>` when operating on a repository outside the current
   directory.

## Validation order

Run the narrowest relevant checks first, then broaden them:

```sh
cargo fmt --all -- --check
cargo check -p <package> --all-targets
cargo test -p <package>
cargo clippy -p <package> --all-targets -- -D warnings
```

For a workspace-level change, use the corresponding `--workspace` commands.
Use `--all-features` only when the task or project CI requires it; optional
features may require system dependencies that are intentionally absent.
When a package has examples, integration tests, or feature-specific targets,
include the target that exercises the changed code rather than claiming the
whole workspace is validated.

Never hide compiler or Clippy output. If a check fails, read the diagnostic,
make the smallest compatible fix, and rerun the failing check. Do not weaken
lint levels, delete tests, or add broad `allow` attributes merely to obtain a
green command.

## Cargo changes

- Keep dependency versions and feature flags consistent with the existing
  lockfile and workspace policy.
- Add a dependency only when the implementation needs it; prefer the standard
  library when the project already does.
- Preserve public API and error behavior unless the task explicitly changes
  them.
- Update tests when behavior changes. A compile-only check is not evidence that
  runtime behavior works.
- Do not commit generated `target/` artifacts, local databases, credentials,
  or unrelated lockfile churn.

## Clippy judgment

Treat warnings as actionable, but distinguish correctness from style. Fix
ownership, error handling, unreachable branches, needless allocations, and
incorrect async/concurrency patterns. For a lint that is intentionally
inapplicable, use the narrowest local attribute with a comment explaining the
invariant; do not disable Clippy globally.

## Handoff

Report the exact commands run, the package or workspace scope, and any checks
not run because of missing optional dependencies. Do not claim a test or build
passed when only `cargo check` was executed.
