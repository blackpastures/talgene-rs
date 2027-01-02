# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2027-01-02

A small follow-up release: the closure-adapter family completes the
recipe `RepairFn` started in 0.3, and two API-shape changes align the
operator surface with it. Both breaks affect custom implementors only;
no RNG draw order changed, so seeded runs stay bit-identical.

### Added

- Closure adapters for every remaining operator trait, following the
  `RepairFn` precedent: `SelectFn`, `CrossFn`, `MutateFn`, `SurviveFn`
  and `MigrateFn` wrap an `Fn` closure that is `Send + Sync` and takes
  the method's arguments minus the receiver, RNG included. Each prints
  a fixed `Debug` label (`SelectFn(<closure>)` and so on), since
  closures are never `Debug`. `SurviveFn` carries an optional
  offspring quota: `new()` breeds a full generation, `with_quota`
  reserves carry-over slots, clamped to the population size like
  `FitnessSurvival` does. All five re-export at the crate root and in
  the prelude; end-to-end tests wire them into a seeded `Evolver` run
  and an `Islands` migration.

### Changed

- Breaking for custom `Select` implementors: `select` returns the
  picked individual's index (`usize`) instead of `&Individual`. The
  borrowed return carried no semantic information: with a `&self`
  receiver an impl can only return a reference into the passed
  population, so the index and the reference are the same information.
  The owned-in/owned-out shape also matches the other action traits,
  which makes `SelectFn` a transparent adapter: the higher-ranked
  bound a reference-returning closure needs is never satisfiable
  without an explicit type ascription. Every built-in already computed
  the pick as an index; the rank-based selectors (`Truncation`,
  `StochasticUniversal`, `LinearRank`, `Boltzmann`, `ExponentialRank`)
  sort population indices with the same comparator and input order as
  before, so the permutation and every RNG draw are unchanged. Call
  sites index with the result:
  `&pop.individuals()[sel.select(&pop, rng)]`.
- Breaking for `RepairFn` users: the closure bound becomes `Fn(G,
  &mut R) -> G`, completing the adapter recipe. `RepairFn` was the
  only adapter whose closure dropped the RNG, so a closure strategy
  could not draw and the docs had to point users who needed randomness
  at a direct `Repair` impl. Migration is mechanical:
  `RepairFn::new(|g: G| ...)` becomes `RepairFn::new(|g: G, _:
  &mut R| ...)`. No engine change and no RNG draw order change: the
  engines already passed the RNG, so seeded runs stay bit-identical
  unless a closure chooses to draw.

## [0.3.0] - 2027-01-02

Breaking release: the module tree is restructured, objective handling
is redesigned around survival operators, and the naming convention
codified in the crate docs lands. The breaking surface is API shape,
not behavior: every rename and move is behavior-preserving, the
engine refactor and the new Pareto front scan were verified
bit-identical against 0.2 on seeded runs, and seeded runs remain
exactly reproducible within a version.

### Added

- Survival operators: `Survive` decides how the next population is
  assembled from parents and offspring, replacing the sealed
  `Objective` trait with an open operator. Two built-ins:
  `FitnessSurvival` (scalar, carries an `elite_count`; the scalar
  default) and `ParetoSurvival` (vector, preserves the Pareto front
  of parents and offspring; the multi-objective default).
- The engines split by objective kind and share one private core and
  one builder surface: `Evolver` for scalar objectives,
  `MultiObjectiveEvolver` for vector objectives. The generation, run
  and stop types split with them: `Generation` /
  `MultiObjectiveGeneration`, `RunResult` / `MultiObjectiveRunResult`,
  `StopCondition` / `MultiObjectiveStopCondition`. Scalar search
  tracks a best-ever individual and stagnation, vector search tracks a
  Pareto front. The kind-agnostic stop conditions (`MaxGenerations`,
  `MaxEvaluations`, `SolutionFound`, `StopWhen`) implement both stop
  traits, so budgets and solution predicates work unchanged on either
  engine; a `StopWhen` closure annotates the generation type it
  receives.
- `MultiObjectiveIslands`: several `MultiObjectiveEvolver`s in
  lockstep, merging their populations into `MultiObjectiveGeneration`s
  whose front covers the pooled individuals; `run` returns a
  `MultiObjectiveRunResult` carrying the final merged front. Each
  migration round hands every policy one donor per island: a uniformly
  random member of the island's Pareto front, drawn in island order
  from the master RNG before any island is modified. `Islands` and
  `SteadyStateEvolver` stay scalar-only, as before.
- Selection and migration generalize to vector objectives wherever
  the algorithm allows it: `MetaSelection` takes the objective type
  parameter `Select` already carries (defaulted to `f64`), `Random`
  implements the vector instantiation (the uniform draw never reads
  the objective), and `Migrate`, `MetaMigration` and the
  objective-agnostic topologies (`Clockwise`, `RandomAssignment`) take
  the same defaulted parameter. The remaining scalar selectors and the
  worst-replacement topologies stay scalar-only: they need a total
  order on the objective, which `Vec<f64>` does not provide.
- Repair strategies: `Repair` is the fifth operator trait, restoring
  genome invariants after breeding (`fn repair(&self, genome: G,
  rng: &mut R) -> G`), and `RepairFn` adapts a plain closure. The
  engines' `repair` builder applies a configured strategy to every
  bred offspring and once to the seed population. A strategy may draw
  from the run's RNG; repair is never gated by a probability
  (correctness, not exploration), and a stochastic strategy shifts the
  draw stream exactly as `mutation_rate` does.
- The Pareto example gains a second phase on the island model, so the
  CI smoke test exercises the multi-objective driver end to end.

### Changed

- Breaking: the module tree is restructured so every module has one
  semantically correct scope, with singular names like `std::iter`:

  | Before (0.2)                                                       | After (0.3)            |
  | ------------------------------------------------------------------ | ---------------------- |
  | `talgene::evolve::*`, `talgene::island::*`, `talgene::steady_state::*` | `talgene::engine::*` |
  | `talgene::multiobjective::MultiObjectiveEvolver`                   | `talgene::engine::MultiObjectiveEvolver` |
  | `talgene::multiobjective::ParetoTournament` and the Pareto operators | `talgene::operator::*` |
  | `talgene::multiobjective::{dominates, pareto_front, pareto_front_indices, pareto_front_of}` | `talgene::pareto::*` |
  | `talgene::operators::*`                                            | `talgene::operator::*` |

  Only module paths move in this step; the renames are below. The
  crate root re-exports and the prelude are unchanged: `use
  talgene::prelude::*;` keeps working as-is, and every name that was
  at the root is still at the root.
- Breaking renames, landing the naming convention the crate docs and
  AGENTS.md now codify. Action traits carry the imperative verb of
  their method (`Select::select`, `Mutate::mutate`, `Cross::cross`,
  `Survive::survive`, `Migrate::migrate`, `Repair::repair`); the 0.2
  traits rename accordingly: `Selector` -> `Select`, `Mutator` ->
  `Mutate`, `Crossover` -> `Cross`, `Migrator` -> `Migrate`. The stop
  conditions' query method is `should_stop`, not `stop`; the trait
  names stay, predicate traits being the documented noun-name
  exception. The `-or`-suffixed operators join the action-noun family
  the rest already use: `MetaSelector` -> `MetaSelection`,
  `FrontSelector` -> `ParetoFrontSelection`. `Pareto` now marks only
  mechanisms defined by the dominance relation or front set, so
  track-level types carry the track name (`MultiObjectiveEvolver`,
  `MultiObjectiveIslands`, and the new run artifacts above), and the
  prose says "multi-objective evolution" where the old docs said
  "Pareto evolution". All renames are pure API changes: no behavior
  change, seeded runs reproduce exactly.
- Breaking for custom `Repairable` implementors: the genome
  reconstruction path becomes lenient and the capability's provided
  method a genome-level operation. `Seq::from_genes` no longer
  validates, so operators rebuild genomes through it without tripping
  a debug assertion when a crossover or redraw produces a temporarily
  invalid sequence; `Repairable::repair(self) -> Self` (default
  identity) replaces `repair_genes(&mut Vec<Gene>)` and restores the
  invariants. `Redraw` rebuilds through the lenient path and repairs
  the rebuilt genome; the RNG draw sequence is unchanged, so seeded
  runs reproduce exactly. The inherent constructors stay strict:
  `Permutation::new` still panics on invalid input, and the crossover
  docs no longer promise a panic for invalid permutation children.
- Breaking: the engines' `repair` builder takes a `Repair` strategy
  instead of a bare `Fn(&mut G)` closure. Migration is mechanical:
  `.repair(|g: &mut G| ...)` becomes `.repair(RepairFn::new(|g: G|
  ...))`. The seed pass is unchanged: a configured strategy is applied
  once to the seed population and re-evaluated, as in 0.2.

### Removed

- Breaking: the sealed `Objective` trait, the `.elitism(n)` and
  `.pareto_elitism(b)` shorthands, and the `O` objective parameter on
  the engines. `.survive(FitnessSurvival::new(n))` and
  `.survive(ParetoSurvival::new(b))` install exactly the operators the
  shorthands used to construct; scalar search is `Evolver<G, F, R>`
  and vector search is `MultiObjectiveEvolver<G, F, R>`, with the
  kind-split run types carrying the summaries the old `Vec<f64>`
  instantiations carried (`Generation<G, Vec<f64>>` ->
  `MultiObjectiveGeneration<G>`, and likewise for the run and stop
  types).

### Performance

- Two-objective Pareto fronts are computed with a sort sweep instead
  of the quadratic scan: sort by the first objective, then walk runs
  of equal first objective while tracking the best second objective
  strictly to the left and the run maximum. The sweep applies from 16
  points up; below that the double scan's few comparisons win, and any
  other component count or a NaN anywhere falls back to the general
  scan, preserving the documented NaN semantics. Output is identical
  (ascending index order, duplicate-on-front semantics, the
  -0.0/+0.0 edge included) and the sweep consumes no RNG, so seeded
  runs stay bit-identical. Criterion medians against 0.2: the front
  scan at n = 32 drops from 1.31 µs to 0.30 µs (4.4x) and at n = 128
  from 22.07 µs to 1.22 µs (18.1x); multi-objective runs speed up 2.5x
  to 4.1x. One regression, stated plainly: k-contendant tournament
  fronts sit below the sweep threshold and pay the dispatch check, a
  residual ~2% on that microbenchmark.

### Documentation

- The crate docs gain a Naming section, mirrored as a rule in
  AGENTS.md: `Pareto` names dominance/front-defined mechanisms,
  `MultiObjective` names track-level types, scalar types carry no
  prefix; action traits carry the imperative verb of their method;
  predicate traits keep noun names and their query takes question form
  (`should_stop`); concrete operators carry the mechanism's domain
  term, with the role's action noun completing the name when the bare
  term alone is ambiguous. The literature reserves "Pareto" for
  dominance-defined nouns and says "multi-objective" for the track.
- The crate docs separate the two repair mechanisms: the `Repairable`
  capability (`random_gene` + `repair`, used by `Redraw`) versus the
  engine's `repair` strategy (user-defined invariants applied to every
  bred offspring, seeds included). The operator module docs gain a
  Repair section and the design note that repair is never gated by a
  probability.

## [0.2.0] - 2026-12-28

Default hardening and seed repair. The public API is unchanged; the
scalar engines now apply fitness pressure out of the box, and a
configured repair hook also repairs the seed population.

### Added

- A runnable Pareto evolution example (`cargo run --example pareto`):
  two conflicting objectives over a bitset converge to the full
  trade-off front. Smoke-tested in CI alongside OneMax.

### Changed

- The scalar engines now apply fitness pressure by default: `Evolver`
  and `SteadyStateEvolver` select parents with a `Tournament` of size
  2 (previously uniform `Random` selection), and `Evolver` keeps one
  elite per generation (previously zero). This mirrors the
  vector-objective defaults (`ParetoTournament` of size 2 and
  Pareto-front survival), which already applied pressure out of the
  box. The 0.1.1 behavior stays one call away:
  `.select(Random).elitism(0)`.
- Selection consumes the RNG differently, so seeded runs without an
  explicit `.select()` produce different offspring than in 0.1.1.
  Seeded runs remain exactly reproducible within a version.

### Fixed

- When a repair hook is configured, `Evolver`, `SteadyStateEvolver`
  and `Islands` now repair and re-evaluate the seed population before
  the first generation is bred or yielded: a malformed seed can no
  longer be evaluated as-is or enter the best-ever tracking. Previously
  the seed population was assumed valid and callers had to repair
  every seed themselves. The re-evaluation is not counted in the
  evaluation budget.

### Documentation

- The README covers the defaults at a glance, the three engine entry
  points (`Evolver::random`, `Evolver::new`, `Islands`), and the
  thread bounds the `rayon` feature imposes on the objective.
- The island model is documented as scalar-only: migration moves
  single individuals ranked by one objective value, which vector
  objectives do not provide. `Islands::configure` documents the `Arc`
  pattern for state shared across islands.

## [0.1.1] - 2026-12-20

Operator clean-up and documentation updates. The public API is
unchanged, except that two constructors now panic on invalid parameters
instead of silently clamping them.

### Changed

- Polynomial mutation now uses the canonical Deb perturbation
  (`δ = (2u)^(1/(η+1)) − 1` for `u ≤ 0.5`, `1 − (2(1 − u))^(1/(η+1))`
  otherwise), which depends only on the draw and `eta`; the previous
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