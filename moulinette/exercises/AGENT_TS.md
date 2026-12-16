# TypeScript Project Rules

## Setup
- `npm init -y`, then a `tsconfig.json` with `strict: true`,
  `module: "NodeNext"`, `outDir: "dist"`, `rootDir: "src"`.
- Sources in `src/`, tests as `*.test.ts`, ES modules throughout.

## Code
- No `any`. Prefer `unknown` with a type guard.
- `async`/`await` rather than raw promises, and handle every rejection.
- Typed error classes for domain errors.

## Testing
- `vitest`, or `jest` with `ts-jest`. `describe` and `it` blocks.
- Mock external dependencies at the boundary, not inside the unit.

## Validation
Both must pass, run separately: `npx tsc --noEmit`, then `npm test`.
