---
name: unix
description: "Create directories, set permissions and inspect the filesystem outside a shell. Use when a task needs a directory that does not exist yet, a file made executable, or a listing of what is actually on disk."
tools:
  - mkdir
  - chmod
  - ls
---

# Filesystem, without a shell

These tools run a program directly. Arguments go in a list, one element each:
there is no shell, so no pipes, no redirection, no `&&`, no globbing.

## Looking before acting

```
ls ["-la", "/workspace"]
```

Check what is on disk before assuming a layout. A task describing a project
does not mean the project exists yet.

## Creating directories

```
mkdir ["-p", "/workspace/project/tests"]
```

`-p` creates parents and succeeds when the directory already exists, so it is
safe to replay. `write_file` does not create parents; a write into a missing
directory fails with `No such file or directory`.

## Permissions

```
chmod ["+x", "/workspace/project/mycli"]
```

Only ever needed to make something runnable. Set the bit after the file is
written — rewriting the file can drop it.

## What this skill does not do

No copy, move or delete: those are not exposed here. No shell. If the task
needs them and you have `run_command`, use that; otherwise say what is
missing rather than improvising.
