# Documentation style

How talgene's documentation is written. The README is the voice model:
plain, example-driven prose that gets a reader using the toolkit without
overwhelming them with unneeded information.

## Rule of thumb

A reader with no notion of design trade-offs should gain a grasp of how
to use the models and toolkit without feeling overwhelmed with unneeded
information. Lead with what a component does and how to use it; keep
rationale and trade-off material at the bottom of the module docs, in
plain prose.

## Punctuation and emphasis

- No em dashes. Use commas, colons, or parentheses instead.
- En dashes only inside proper names (Fisher–Yates, Box–Muller).
- No italics for emphasis. Single-letter math variables may use code
  formatting (`` `n` ``, `` `i` ``).
- Bold only for the optional feature flags (`rayon`, `serde`), mirroring
  the README. No bold-led bullets.

## Module documentation structure

Order: what the module is, a seeded example, then the catalogue of
built-ins. Design notes and trade-off discussion go at the bottom of the
module docs, as plain prose paragraphs rather than bold-led bullets.

## Examples

- Doctests must be deterministic: seed every RNG with
  `StdRng::seed_from_u64` and assert exact or bounded outcomes.
- Every public item needs a doc comment (`missing_docs` is denied in CI),
  and doctests compile and run under `cargo test`, so keep them current.

## Verification

Run the full CI set before committing documentation changes:
`cargo fmt --check`, both clippy runs, `cargo test --all-features`, and
`cargo doc` with `RUSTDOCFLAGS="-D warnings"` (the exact commands are
listed in `AGENTS.md`).