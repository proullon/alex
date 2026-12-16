# Kotlin Project Rules

## Setup
- Start from `/opt/kotlin-template`, baked into the image: a Kotlin/JVM
  application on JDK 17 with `kotlin-test` and JUnit 5 wired and its
  dependencies pre-fetched, so the first build is fast. Copying it needs
  `run_command`; without that tool, say so rather than rebuilding it by hand.
- Then set `rootProject.name` in `settings.gradle.kts`.
- Never `gradle init`: it is interactive and will hang.

## Layout
- Sources in `src/main/kotlin/<project>/`, tests in `src/test/kotlin/`.
- `package <project>` at the top of every file. When the package changes, update
  `mainClass` in `build.gradle.kts` to `<project>.MainKt`.

## Dependencies
- `implementation("group:artifact:version")` in the `dependencies { }` block.
- Never touch `plugins { }`: the Kotlin plugin version must match the cached one
  or the build refetches everything.

## Code
- `val` over `var`, data classes for values, sealed classes for variants.
- No `!!`. Use `?.`, `?:`, or `requireNotNull` with a message.
- Tests with `kotlin.test`: `@Test`, `assertEquals`, `assertFailsWith`.

## Commands
- Always `-p /workspace/<project>` rather than changing directory, and always
  `--no-daemon`: the container is short-lived and a daemon only holds memory.

## Validation
`gradle -p /workspace/<project> build --no-daemon -q` must pass. `build`
compiles and runs the tests.
