# Go Project Rules

## Setup
- `go mod init <module>`. Never write go.mod by hand.
- `go mod tidy` after adding or removing an import.

## Layout
- `internal/` for private packages, `cmd/<name>/main.go` when there are several
  binaries. Tests beside the code: `handler.go` and `handler_test.go`.

## Code
- Check every error. Wrap with `fmt.Errorf("context: %w", err)`.
- No `panic()` or `log.Fatal()` in library code.
- Dependencies through constructors, not globals.
- Table-driven tests with `t.Run`.

## Validation
All three must pass, run separately:
`go build ./...`, `go vet ./...`, `go test ./...`.
