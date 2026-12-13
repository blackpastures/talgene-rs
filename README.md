# talgene

A full-featured, ergonomic genetic algorithm framework for Rust. Compose a GA
in a handful of lines, or build your own evolution engine from interchangeable
operators.

```rust
use talgene::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

// Fitness: higher is better. Here, the count of set bits.
let fitness = |g: &Bits| g.count_ones() as f64;

let result = Evolver::random(64, |rng| Bits::random(24, rng), fitness, StdRng::seed_from_u64(42))
    .select(Tournament::new(3))
    .cross(SinglePoint)
    .mutate(BitFlip)
    .elitism(2)
    .max_generations(300)
    .run();

assert_eq!(result.best().fitness(), 24.0);
```

## Features

- **Ergonomic**: a fluent builder (`Evolver`) that is *also* an `Iterator` of
  generations, with composable termination conditions.
- **Full operator set**: 9 selection, 12 crossover and 7 mutation operators out
  of the box, plus meta-operators that pick among several at random.
- **Three encodings**: `Bits` (binary), `Permutation` (ordering problems such
  as TSP), `Floats` (continuous). Custom genomes implement small capability
  traits (`Genome` + `Seq` / `BitGenome`).
- **Performance first-class**: fitness is cached per individual and never
  re-evaluated; an optional `rayon` feature evaluates each generation's
  offspring in parallel.
- **Minimal dependencies**: `rand` by default; `rayon` is opt-in.
- **Deterministic**: every component takes a `rand` RNG, so runs are exactly
  reproducible from a seed.

## Installation

```toml
[dependencies]
talgene = "0.1"
rand = "0.9"
```

## Core concepts

- **Genome** — plain data (`Clone + Send + Sync`). Genomes carry no evolution
  logic of their own.
- **Individual / Population** — a genome paired with its *cached* fitness.
  Selection and comparisons never re-evaluate it.
- **Operators** — `Selector`, `Crossover` and `Mutator` are small, object-safe
  traits. Implement them to add your own; the evolver stores them as trait
  objects. Mutation is encoding-dependent: the built-ins cover bits
  (`BitFlip`), order-preserving sequence edits (`Swap`, `Shuffle`,
  `Inversion`), continuous noise (`Gaussian`, `Polynomial`) and random gene
  redraws (`Redraw`, driven by the opt-in `Repairable` capability); a custom
  `Mutator` covers anything else.
- **Evolver** — drives selection → recombination → mutation → evaluation each
  generation, tracks the best individual ever seen, and stops when any
  termination condition fires.

```text
Evolver::random(size, init, fitness, rng)   // builder …
    .select(..) .cross(..) .mutate(..)      // operators (all optional)
    .elitism(k) .crossover_rate(p) .mutation_rate(p)
    .max_generations(n) / .stop_on_fitness(t) / .stop_on_stagnation(k)
    .run()                                  // -> RunResult
```

Without `.cross(..)`, offspring are mutated clones of a single parent; without
`.mutate(..)`, they are exact clones. Both default rates are `1.0`.

Prefer trickle-over churn to whole-generation swaps? `SteadyStateEvolver` is the
steady-state engine: each step breeds one small family and replaces only the
least-fit members of the population (or the fittest / random ones). Its builder,
operators and termination conditions mirror `Evolver`'s, so switching between
the two is usually a one-word change.

Running several populations at once? `Islands` evolves independent `Evolver`s
in lockstep and periodically exchanges their best individuals through a
`Migrator` — `ClockwiseMigration`, `FullyConnectedMigration`,
`HypercubeMigration`, `RandomGraphMigration`, `StarConnectedMigration` or your
own, mixable with `MetaMigration`. To keep a run from stagnating, steer the
crossover/mutation rates from population diversity with `AdaptiveRates` and
`average_hamming_distance` (see `talgene::converge`).

Talgene always **maximizes** fitness. For minimization objectives, negate them
with `minimize(cost)`.

## Operators

### Selection

| Operator | Behaviour |
|---|---|
| `Random` | uniform random pick (the default) |
| `Tournament::new(size)` | `size` random contenders, fittest wins (sampled without replacement) |
| `Roulette` | fitness-proportionate, weights auto-shifted positive |
| `Truncation::new(k)` | uniform pick among the `k` fittest |
| `LinearRank::new(high, low)` | probability linear in fitness *rank* — robust to scaling |
| `ExponentialRank::new(c_base)` | rank probability decays as `c_base^rank` — scale-free, tunable pressure |
| `StochasticUniversal` | one-pointer stochastic universal sampling |
| `Boltzmann::new(temperature)` | `exp((f - f_max) / T)` weighting; low T exploits the fittest |
| `Neighborhood::new(n_nearest)` | fittest among the geometric nearest neighbours (scaled gene space) |

### Crossover

| Operator | Genome | Behaviour |
|---|---|---|
| `SinglePoint` | any `Seq` | swap tails after a random pivot |
| `MultiPoint::new(points)` | any `Seq` | alternate segments at several cuts |
| `Uniform` | any `Seq` | each gene from either parent, 50/50 |
| `HalfUniform` | any `Seq` | swap exactly half of the differing positions |
| `OrderCross` | `Permutation` | order crossover (OX1) |
| `PartialMatched` | `Permutation` | partially mapped crossover (PMX) |
| `Cycle` | `Permutation` | cycle crossover (CX) — preserves positional information |
| `PositionBased::new(count)` | `Permutation` | keep `count` positions, refill in parent order |
| `PrefixOrder` | `Permutation` | prefix-order crossover (POX/DPX) |
| `Arithmetic::new(lower, upper)` | `Seq<Gene = f64>` | convex combination of the parents' genes (α drawn per call) |
| `Blend::new(lower, upper, p_alpha)` | `Seq<Gene = f64>` | BLX-α: uniform draws from the extended parent interval |
| `SimulatedBinary::new(lower, upper, eta)` | `Seq<Gene = f64>` | SBX: shared spread distribution per gene pair |

> Segment-swapping crossovers (`SinglePoint`, `MultiPoint`, `Uniform`,
> `HalfUniform`) are not valid for `Permutation` genomes — use the order-based
> operators for ordering problems.

### Mutation

| Operator | Genome | Behaviour |
|---|---|---|
| `BitFlip` | `BitGenome` | flips exactly one random bit |
| `Swap` | any `Seq` | exchanges two distinct positions |
| `Shuffle::new(fraction)` | any `Seq` | shuffles a segment covering `fraction` of the genome |
| `Inversion` | any `Seq` | reverses a random segment |
| `Gaussian::new(sigma)` | any `Seq` | adds `N(0, sigma)` noise to every gene |
| `Polynomial::new(lower, upper, eta)` | `Seq<Gene = f64>` | polynomial perturbation of one gene, clamped into bounds |
| `Redraw` | `Repairable` | replaces one random gene with a fresh random value |

### Meta-operators

`MetaCrossover` / `MetaMutation` hold several operators and pick one at random
per application — useful for mixing exploration and exploitation.

## Termination

`max_generations(n)`, `stop_on_fitness(target)`, `stop_on_stagnation(limit)`,
`stop_on_solution()` (pairs with `solution_when(pred)`), or an arbitrary
predicate via `stop_when(StopWhen::new(..))`. Any combination stops the run as
soon as one fires. Stepping generation by generation instead? Iterate the
evolver directly:

```rust
for generation in evolver {
    println!("gen {} best {}", generation.index(), generation.best_fitness());
}
```

## Multi-objective evolution

Several objectives? Two ways forward:

- **Scalarize** — fold the objectives (and any constraint penalties) into one
  fitness with `weighted_sum`, `WeightedSum` or `penalize`
  (`talgene::scalarize`) and run the ordinary `Evolver`. Right when a single
  compromise solution is enough.
- **Keep the trade-off surface** — when the objectives genuinely conflict,
  `MultiObjectiveEvolver` carries a *vector* objective
  (`Individual<G, Vec<f64>>`) and preserves the **Pareto front** of parents and
  offspring each generation instead of ranking by one number. Its builder,
  termination conditions and `Iterator` interface mirror `Evolver`'s; selection
  uses a `VectorSelector` (`ParetoTournament`, `FrontSelector`) instead of a
  `Selector`.

```rust
use talgene::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

// Two conflicting objectives: reward the set bits and the zero bits.
let objectives = |g: &Bits| vec![g.count_ones() as f64, (g.len() - g.count_ones()) as f64];

let result = MultiObjectiveEvolver::random(
    32,
    |rng| Bits::random(16, rng),
    objectives,
    StdRng::seed_from_u64(7),
)
.select(ParetoTournament::new(3))
.cross(SinglePoint)
.mutate(BitFlip)
.max_generations(50)
.run();

// The run ends with the Pareto front of non-dominated solutions.
for ind in result.front() {
    println!("objectives: {:?}", ind.objective());
}
```

Standalone Pareto helpers — `dominates`, `pareto_front`, `pareto_front_indices`
and `pareto_front_of` — are public for custom engines and analysis.

## Feature flags

- **`rayon`** — evaluates each generation's offspring in parallel and enables
  `Population::evaluate_par`. The fitness function must then be `Sync`.

```toml
talgene = { version = "0.1", features = ["rayon"] }
```

- **`serde`** — derives `Serialize`/`Deserialize` for the built-in encodings
  (`Bits`, `Permutation`, `Floats`) and for `Individual`/`Population`, so
  populations can be saved to disk and a run resumed from them.

```toml
talgene = { version = "0.1", features = ["serde"] }
```

## Examples

```text
cargo run --release --example onemax    # 24-bit OneMax to the optimum
cargo run --release --example knapsack  # 0/1 knapsack with penalty fitness
```

## Benchmarks

Criterion benchmarks cover end-to-end run times (`benches/evolution.rs`),
per-operator costs (`benches/operators.rs`), and serial vs parallel
evaluation (`benches/parallel.rs`, needs `--features rayon`):

```text
cargo bench                                  # everything else
cargo bench --features rayon --bench parallel
```

## License

MIT