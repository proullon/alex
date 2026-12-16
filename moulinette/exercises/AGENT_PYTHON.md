# Python Project Rules

## Layout
```
/workspace/<project>/__init__.py
/workspace/<project>/core.py
/workspace/<project>/conftest.py
/workspace/<project>/tests/test_*.py
```
Do not nest `/workspace/<project>/<project>/`.

## Imports
Absolute only: `from <project>.core import build_index`.

`conftest.py` is mandatory and puts the parent on the path:
```python
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
```

## Tests
- Files `test_*.py`, functions `test_*`, in `tests/`.
- `pytest -q` must run them and must not print `no tests ran`.
- Multi-line strings: triple quotes or explicit `\n`. A literal newline inside
  single quotes is a syntax error, and it is the most common one here.

## CLI
Place it at `/workspace/<project>/<cli-name>`, shebang `#!/usr/bin/env python3`,
`chmod +x` it after writing, and insert the parent directory on `sys.path` the
same way `conftest.py` does.

## Environment
Standard library only. No pip, no virtualenv, no network.

## Validation
`pytest -q` must pass, run from the project directory.
