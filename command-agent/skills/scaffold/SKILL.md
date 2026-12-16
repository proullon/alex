---
name: scaffold
description: "Lay out a project directory under /workspace and make its entrypoint executable. Use when a task asks to create a package, a project tree with tests, or a CLI script that must be runnable."
tools:
  - mkdir
  - chmod
---

# Laying out a project

Create the directory before writing into it. `write_file` does not create
parent directories, and a write into a path that does not exist fails with
`No such file or directory` — which reads like a permissions problem and is
not one.

```
mkdir ["-p", "/workspace/myproject"]
mkdir ["-p", "/workspace/myproject/tests"]
```

`-p` is what you want in almost every case: it creates parents and it does not
fail when the directory is already there, so a replayed step stays harmless.

## Making an entrypoint runnable

A CLI the task says must be executable needs the bit set explicitly. Writing a
shebang is not enough.

```
chmod ["+x", "/workspace/myproject/mycli"]
```

Set it after writing the file, not before: writing the file again can drop the
bit.

## What this skill does not do

It does not copy, move or delete anything. If a task needs a file gone or
moved and you have `run_command`, use that; if you do not, say so rather than
working around it.
