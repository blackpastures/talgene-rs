# Commit conventions

This repository follows the Conventional Commits specification
(https://www.conventionalcommits.org) with the project-specific rules below.

## Subject line

Format: `type: Capitalized description`

- The type is lowercase, followed by `: `. No scopes are used.
- The description starts with an uppercase letter.
- The description starts with a transitive verb in the imperative mood
  stating what the commit introduces (`Add` is the ordinary choice; pick a
  better-fitting verb when one exists — e.g. `Initialize`, `Exercise`,
  `Expand`).
- Keep the subject concise (preferably under ~72 characters).
- Don't merely repeat the type as a noun phrase.

Examples from this repository:

```text
build: Initialize the cargo crate
feat: Add island model with migration
bench: Add criterion benchmark suite
test: Exercise end-to-end bounds repair with the evolver
docs: Expand crate-level documentation
```

## Types

| Type       | Use for                                                     |
| ---------- | ----------------------------------------------------------- |
| `build`    | crate scaffolding, build system, manifest changes           |
| `bench`    | benchmark suites and benchmark infrastructure               |
| `ci`       | CI/CD configuration (e.g. GitHub Actions workflows)         |
| `chore`    | repository housekeeping: .gitignore, editor/tooling config, scratch files |
| `docs`     | documentation only: README, LICENSE, doc comments, examples |
| `feat`     | new user-visible functionality                              |
| `fix`      | bug fixes                                                   |
| `perf`     | performance improvements to existing code                   |
| `refactor` | restructuring that neither fixes a bug nor adds a feature   |
| `style`    | formatting-only changes (no logic change)                   |
| `release`  | version bumps / release preparation                         |
| `test`     | adding or correcting tests                                  |

## Body

- Optional, but explain non-obvious changes: separated by a blank line,
  wrapped at ~72 columns, focused on motivation and effect.

## Commit hygiene

- One logical change per commit; never mix multiple types in one commit.
- Tests may ride with the `feat` commit they cover; standalone test work
  uses `test`.
- Stage files explicitly (`git add path/to/file`); never `git add -A` or
  `git add --all`.
- Keep untracked scratch/planning docs out of commits.
- Review the full log (`git log`) before pushing to confirm typing and
  formatting.

## Per-commit verification

Match CI (`.github/workflows/ci.yml`):

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --all-features --all-targets -- -D warnings
cargo test --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
```

Offline environments: add `--offline --locked` and reuse the warm registry
under `$CARGO_HOME`.
