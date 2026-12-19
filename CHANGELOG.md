# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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