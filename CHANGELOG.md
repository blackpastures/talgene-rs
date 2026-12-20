# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-20

Operator clean-up and documentation updates. The public API is
unchanged, except that two constructors now panic on invalid parameters
instead of silently clamping them.

### Changed

- Polynomial mutation now uses the canonical Deb perturbation
  (`δ = (2u)^(1/(η+1)) − 1` for `u ≤ 0.5`, `1 − (2(1 − u))^(1/(η+1))`
  otherwise), which depends only on the draw and `eta` — the previous
  position-dependent variant produced no perturbation at the bounds.
- `SimulatedBinary::new` validates that `eta` is positive and finite
  instead of clamping it to `[5, 50]`.
- `Neighborhood::new` validates that `n_nearest >= 1` instead of flooring
  it at 5.
- Blend crossover draws its uniforms per gene inside the loop, and
  prefix-order crossover samples its two cut points as distinct indices:
  seeded runs can produce different offspring than in 0.1.0.

### Documentation

- The crate is documented as an independent Rust implementation whose
  operators follow the published genetic-algorithm literature, with
  sources cited where they apply (e.g. Deb for polynomial mutation).

## [0.1.0] - 2026-12-19

First public release, published on [crates.io](https://crates.io/crates/talgene).

### Added

- Genome model: the `Genome` trait with capability traits (`Seq`, `BitGenome`,
  `Repairable`) and three built-in encodings: `Bits`, `Permutation`, `Floats`.
- `Individual` and `Population` with the objective evaluated once and cached.
- 28 built-in operators: 9 selection, 12 crossover, 7 mutation, plus
  `MetaSelector`, `MetaCrossover` and `MetaMutation` for random bundling.
- The generational `Evolver`: fluent builder, `Iterator` of generations, and
  composable stopping conditions.
- `SteadyStateEvolver` and the `Islands` engine with configurable `Migrator`s.
- Native multi-objective evolution preserving Pareto fronts.
- Helpers: `scalarize` (weighted sums, penalties), diversity-driven
  `AdaptiveRates`, and `minimize` for cost problems.
- Optional features: `rayon` for parallel fitness evaluation, `serde` for
  saving and restoring populations.
- Two runnable examples (OneMax, knapsack), a criterion benchmark suite, and
  a prelude module.