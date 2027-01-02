# AGENTS.md

Guidance for AI coding agents working in this repository.

## What this is

`talgene`: a single-crate Rust library (genetic algorithm framework)
published to crates.io. No workspace, no build scripts, no codegen.
Edition 2024, MSRV 1.85: do not use std/library APIs stabilized later.
Optional features: `rayon` (parallel evaluation) and `serde`
(serialization); default features are empty.

## Commands

Verification mirrors `.github/workflows/ci.yml`; run all before committing:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --all-features --all-targets -- -D warnings
cargo test --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
cargo run --example onemax        # CI example smoke test
```

- Always pass `--all-features` when testing: `tests/serde.rs` is gated
  behind `#![cfg(feature = "serde")]` and silently does nothing without it.
- Single test: `cargo test --all-features <name>` or
  `cargo test --all-features --test onemax`.
- Offline environments: add `--offline --locked`.
- Benchmarks: `cargo bench --bench operators` (see `benches/README.md`);
  `benches/parallel.rs` compiles to a stub unless `--features rayon`.

## Lint and doc constraints (CI denies warnings)

`Cargo.toml [lints]` enables `clippy::all` + `clippy::pedantic`,
`missing_docs`, and `unsafe_code` as warnings; CI escalates to
`-D warnings`. Therefore:

- Every public item needs a doc comment, and doctests inside doc comments
  are compiled and run by `cargo test`, so keep them current.
- Mark public constructors/getters `#[must_use]` (pedantic's
  `must_use_candidate`); the whole codebase follows this.
- Code under `#[cfg(feature = "rayon")]` / `#[cfg(feature = "serde")]` is
  linted in both feature configurations, so both clippy runs must pass.
- Documentation prose follows `.agents/DOC_STYLE.md`: the README is the
  voice model, no em dashes, design notes at the bottom of module docs.

## Layout

- `src/lib.rs`: crate docs, re-exports, `prelude`.
- `src/genome.rs`: `Genome` plus capability traits `Seq`, `BitGenome`,
  `Repairable` (opt-in random-gene redraws).
- `src/encoding/`: built-in genomes: `Bits`, `Permutation`, `Floats`.
- `src/individual.rs`: `Individual`/`Population`; fitness is cached and
  evaluated once per individual.
- `src/operator/`: `selection.rs`, `crossover.rs`, `mutation.rs`,
  `survival.rs`; the Pareto operators live with the scalar ones
  (`ParetoTournament`/`ParetoFrontSelection` in `selection.rs`,
  `ParetoSurvival` in `survival.rs`); `meta.rs` holds the
  meta-operators (`MetaSelection`/`MetaCrossover`/`MetaMutation`);
  `real.rs` holds the shared bounded real-coded helpers, `repair.rs`
  the repair strategies (`Repair`, `RepairFn`); `mod.rs` is the
  facade.
- `src/engine/`: the drivers and the run types: `core.rs` (the shared
  engine core and the `engine_api!` builder macro), `evolver.rs`
  (`Evolver`), `multi_objective.rs` (`MultiObjectiveEvolver`),
  `steady_state.rs` (`SteadyStateEvolver`), `islands.rs` (`Islands`),
  `migration.rs` (`Migrate`, the topologies, `MetaMigration`),
  `generation.rs` (snapshots), `result.rs` (run outcomes), `stop.rs`
  (termination conditions); `mod.rs` is the facade.
- `src/pareto.rs`: Pareto dominance and front utilities.
- `src/converge.rs` (adaptive rates), `src/scalarize.rs`,
  `src/minimize.rs`: helpers; `src/sampling.rs` is internal.
- Unit tests live in-module; `tests/` are end-to-end tests that use only
  the public API.

## Codebase rules

- Operators are stateless values: selection/crossover/mutation rates
  are gated by the evolver (`crossover_rate`/`mutation_rate`), never
  inside operators; see the design notes in `src/operator/mod.rs`. Do
  not add stateful gating to built-in operators.
- Determinism is a core promise: every component takes a `rand` RNG
  and seeded runs reproduce exactly. Tests use fixed seeds and strict
  float comparisons (`#![allow(clippy::float_cmp)]` atop test modules);
  keep test data exactly representable.
- Invalid constructor parameters panic (`assert!`) rather than being
  silently clamped: see `SimulatedBinary::new`, `Neighborhood::new`,
  `validate_bounds` in `src/operator/mod.rs`, and CHANGELOG 0.1.1.
  The reconstruction path is the deliberate exception: `Seq::from_genes`
  rebuilds leniently (the sequence may be temporarily invalid) and
  `Repairable::repair` restores the invariants; inherent constructors
  like `Permutation::new` stay strict.
- Bounded real-coded operators fold out-of-bounds values back into range
  by reflection (`mirror_into_bounds`), not by clamping.
- Multi-objective naming convention: "Pareto" marks mechanisms defined
  by the dominance relation or front (`pareto` module, `ParetoTournament`,
  `ParetoSurvival`, `ParetoFrontSelection`); "MultiObjective" marks
  track-level types (`MultiObjectiveEvolver`, `MultiObjectiveIslands`,
  `MultiObjectiveGeneration`, `MultiObjectiveRunResult`,
  `MultiObjectiveStopCondition`); scalar types carry no prefix. Prose
  says "multi-objective" for the track and reserves "vector" for
  literal `Vec<f64>` type contrast.
- Trait and operator naming: action traits carry the imperative verb
  of their method (`Select::select`, `Mutate::mutate`, `Cross::cross`,
  `Survive::survive`, `Migrate::migrate`, `Repair::repair`); the base
  marker (`Genome`) and the capability traits (`Seq`, `BitGenome`)
  keep noun names, the genome capability `Repairable` keeps its
  shipped name (its engine-side counterpart is the `Repair`
  operator); predicate traits (`StopCondition`,
  `MultiObjectiveStopCondition`) keep noun names, and a predicate
  trait's query method takes question form (`should_stop`). Concrete
  operators carry the mechanism's domain term (`Tournament`, `BitFlip`,
  `Gaussian`); when the bare term alone
  is ambiguous, the role's action noun completes the name
  (`MetaSelection`, `MetaMutation`, `MetaCrossover`, `MetaMigration`,
  `FitnessSurvival`, `ParetoSurvival`, `ParetoFrontSelection`). See
  the "Naming" section in `src/lib.rs`.

## Commits and releases

- Follow `.agents/COMMIT_CONVENTIONS.md`: Conventional Commits, subject
  `type: Capitalized imperative description`, no scopes, one logical
  change per commit, stage files explicitly (never `git add -A`).
- `CHANGELOG.md` follows Keep a Changelog; release commits (`release:`
  type) bump the version in `Cargo.toml`/`Cargo.lock` and record the
  changes there.
