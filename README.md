# talgene

[![CI](https://img.shields.io/github/actions/workflow/status/blackpastures/talgene-rs/ci.yml.svg?style=flat-square&label=ci)](https://github.com/blackpastures/talgene-rs/actions/workflows/ci.yml)
[![msrv](https://img.shields.io/crates/msrv/talgene.svg?style=flat-square)](https://github.com/blackpastures/talgene-rs/blob/main/Cargo.toml)
[![crates.io](https://img.shields.io/crates/v/talgene.svg?style=flat-square)](https://crates.io/crates/talgene)
[![docs](https://img.shields.io/badge/docs-docs.rs-blue.svg?style=flat-square)](https://docs.rs/talgene)
[![License](https://img.shields.io/badge/license-MIT-informational.svg?style=flat-square)](https://github.com/blackpastures/talgene-rs/blob/main/LICENSE)

A genetic algorithm framework for Rust. [Genetic
algorithms](https://en.wikipedia.org/wiki/Genetic_algorithm) evolve a
population of candidate solutions toward better ones, recombining and
mutating them under the pressure of a fitness function. Talgene lets you
compose an evolution in a handful of lines or build your own engine from
interchangeable operators.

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
    .survive(FitnessSurvival::new(2))
    .max_generations(300)
    .run();

assert_eq!(*result.best().objective(), 24.0);
```

The snippet above solves OneMax: maximize the number of set bits in a
24-bit genome. Seeding the RNG makes the run exactly reproducible: every
component of talgene takes a `rand` RNG.

## Features

- A fluent builder that is also an iterator of generations, with
  composable termination conditions.
- 29 built-in operators: 9 selection, 12 crossover, 7 mutation, 1
  survival; plus meta-operators that pick among several at random.
- Three encodings (`Bits`, `Permutation`, `Floats`) and small capability
  traits for custom genomes.
- Generational, steady-state and island-model engines, plus native
  multi-objective evolution.
- Deterministic: seed the RNG and a run reproduces exactly.
- Minimal dependencies: `rand` by default; `rayon` and `serde` are opt-in.

## Installation

```toml
[dependencies]
talgene = "0.2"
rand = "0.9"
```

Two optional features: **`rayon`** evaluates each generation's offspring in
parallel, and **`serde`** derives `Serialize`/`Deserialize` for the built-in
encodings and populations, so a run can be saved to disk and resumed.

```toml
talgene = { version = "0.2", features = ["rayon", "serde"] }
```

## Core concepts

### Genome

A genome is plain data (`Clone + Send + Sync`), with no evolution logic of
its own. Behaviour comes from operators acting on genomes. Three built-in
encodings cover most problems:

- `Bits`: a bitset, for binary decisions and bitstring optimization.
- `Permutation`: an ordering of `0..n`, for ordering problems such as TSP.
- `Floats`: real numbers, for continuous domains.

```rust
use talgene::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

let mut rng = StdRng::seed_from_u64(0);
let bits = Bits::random(24, &mut rng);                     // 24 random bits
let route = Permutation::random(10, &mut rng);             // a random ordering of 0..10
let params = Floats::random_range(-1.0, 1.0, 4, &mut rng); // 4 values in [-1, 1]

assert_eq!(bits.len(), 24);
assert!(route.is_valid());
assert_eq!(params.len(), 4);
```

Need something else? Implement `Genome` plus the capability traits your
genome uses: `Seq` for sequence-shaped problems, `BitGenome` for bits,
`Repairable` to unlock random-gene redraws. A genome of `i32` genes that
recombines and mutates like any `Seq` is two small impls:

```rust
use talgene::prelude::*;

/// A genome of `i32` genes that recombines and mutates like any `Seq`.
#[derive(Clone, Debug)]
struct Counter(Vec<i32>);

impl Genome for Counter {}

impl Seq for Counter {
    type Gene = i32;

    fn genes(&self) -> &[i32] {
        &self.0
    }

    fn from_genes(genes: Vec<i32>) -> Self {
        Self(genes)
    }
}

let counter = Counter(vec![1, 2, 3]);
assert_eq!(counter.genes().len(), 3);
```

### Fitness

Fitness is the function that scores candidate solutions: a closure from
genome to `f64`, where higher is better. It is the selective pressure of
the whole run: the evolver uses it to rank individuals, choose parents
and keep track of the best solution ever seen. Talgene always maximizes;
to minimize a cost, negate it with `minimize`:

```rust
use talgene::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

let cost = |g: &Floats| g.genes().iter().map(|x| x * x).sum::<f64>();
let fitness = minimize(cost); // now maximizes -cost

let result = Evolver::random(32, |rng| Floats::random_range(-1.0, 1.0, 4, rng), fitness, StdRng::seed_from_u64(7))
    .cross(Uniform)
    .mutate(Gaussian::new(0.1))
    .survive(FitnessSurvival::new(1))
    .max_generations(100)
    .run();

// The negated cost is non-positive.
assert!(*result.best().objective() <= 0.0);
```

The accessor is `objective()` rather than `fitness()` because talgene
generalizes the score: an `Individual` carries an objective of type `O`,
defaulting to the scalar `f64` but able to be a vector (`Vec<f64>`) for
multi-objective evolution. A single fitness value is just the scalar
case, and `objective()` names it either way.

### Individuals and populations

A `Population` holds `Individual`s: a genome paired with its fitness.
Fitness is evaluated once per individual, and selection and comparisons
reuse that value rather than re-evaluating it.

### Operators

Four small traits cover everything that changes a population:

- `Selector` picks parents: by tournament (`Tournament`, the default),
  uniformly at random (`Random`), proportionally to fitness (`Roulette`,
  `Boltzmann`), by fitness rank (`LinearRank`, `ExponentialRank`,
  `StochasticUniversal`), or by proximity in gene space (`Neighborhood`).
- `Crossover` recombines two parents into two offspring: segment swaps
  (`SinglePoint`, `MultiPoint`, `Uniform`, `HalfUniform`), order-preserving
  mixes for permutations (`OrderCross`, `PartialMatched`, `Cycle`,
  `PositionBased`, `PrefixOrder`), or real-coded blends (`Arithmetic`,
  `Blend`, `SimulatedBinary`).
- `Mutator` returns a mutated copy of a genome: bit flips (`BitFlip`),
  position swaps, shuffles and inversions (`Swap`, `Shuffle`, `Inversion`),
  continuous noise (`Gaussian`, `Polynomial`), or random-gene redraws
  (`Redraw`).
- `Survival` decides which individuals reach the next generation: elite
  carry-over (`FitnessSurvival`, the default) or, for multi-objective
  runs, Pareto front preservation (`ParetoSurvival`).

Operators are interchangeable values: the evolver stores them as trait
objects, and the [operator module
docs](https://github.com/blackpastures/talgene-rs/blob/main/src/operator/mod.rs)
carry the full catalogue with a note on each. To add your own, implement
the trait. `MetaSelector`, `MetaCrossover` and `MetaMutation` bundle
several operators of one kind and pick one at random per application.

One encoding caveat worth knowing: segment-swapping crossovers are not
valid for `Permutation` genomes: use the order-preserving operators for
ordering problems.

### Evolver

The `Evolver` drives the loop: select parents, recombine, mutate,
evaluate one generation at a time. It tracks the best individual ever
seen and stops when any termination condition fires. The builder from the
top of this page shows the common shape:

```text
Evolver::random(size, init, fitness, rng)   // builder …
    .select(..) .cross(..) .mutate(..)      // operators (all optional)
    .survive(FitnessSurvival::new(k)) .crossover_rate(p) .mutation_rate(p)
    .max_generations(n) / .stop_on_fitness(t) / .stop_on_stagnation(k)
    .run()                                  // -> RunResult
```

The defaults keep a bare builder search-ready: tournament selection of
size 2 (a `ParetoTournament` of size 2 for multi-objective runs),
survival that carries one elite each generation (`ParetoSurvival`
preserving the front for multi-objective runs), and operator rates of
`1.0`. Crossover and
mutation are opt-in: without `.cross(..)`, offspring clone a single
parent, and without `.mutate(..)`, no new genetic material ever enters
the population, so configure at least a mutator for a run to search.

Three entry points cover the common shapes. `Evolver::random` draws the
initial population from the RNG; `Evolver::new` takes a `Population` you
built yourself, for warm starts and resumed runs; `Islands` runs several
evolvers at once and additionally requires `SeedableRng`, because it
splits the master RNG into independent per-island streams. Every engine
takes the `rand` RNG directly, so `StdRng::seed_from_u64` makes any run
exactly reproducible.

Prefer to watch the evolution unfold? The evolver is an iterator of
generations:

```rust
use talgene::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

let evolver = Evolver::random(64, |rng| Bits::random(24, rng), |g: &Bits| g.count_ones() as f64, StdRng::seed_from_u64(42))
    .cross(SinglePoint)
    .mutate(BitFlip)
    .max_generations(10);

for generation in evolver {
    println!("gen {} best {}", generation.index(), generation.best_fitness());
}
```

## Stopping a run

Any combination of conditions stops the run as soon as one fires:

- `max_generations(n)`: a hard budget on generations.
- `stop_on_evaluations(max)`: a budget on fitness evaluations.
- `stop_on_fitness(target)`: the objective is reached.
- `stop_on_stagnation(limit)`: no improvement for `limit` generations.
- `stop_on_solution()` with `solution_when(pred)`: the answer you define.
- `stop_when(StopWhen::new(..))`: any predicate over the generation
  (`MultiObjectiveGeneration` for multi-objective runs).

`run()` returns a `RunResult`: the best individual ever seen (`best()`),
the number of generations and evaluations it took, and the elapsed time.
A multi-objective run returns a `MultiObjectiveRunResult` instead: the same
counters, plus the final Pareto front (`front()`).

## Performance notes

Two build-level knobs move the needle more than anything else:

- The **`rayon`** feature parallelizes each generation's offspring
  evaluation. Enable it when evaluating one genome costs far more than
  rayon's task overhead (roughly a microsecond): on a workload with real
  per-genome work, evolution ran about 3.9x faster on four physical
  cores. On cheap fitness (OneMax-style `count_ones`) the
  per-generation synchronization dominates instead and runs get slower,
  so leave it off for small, fast objectives. Workers share the
  objective, so it must be `Sync` (`Send + Sync` for `Islands`, whose
  islands each run on a worker).
- `target-cpu=native`: when you build the binary yourself,
  `RUSTFLAGS="-C target-cpu=native"` lets the bit loops vectorize:
  measured up to 59% faster on hamming distance and 42% on uniform
  crossover. Tiny inner loops can occasionally codegen worse on a newer
  ISA, so measure your own workload first.

## Going further

- Steady-state evolution: [`SteadyStateEvolver`](https://github.com/blackpastures/talgene-rs/blob/main/src/engine/steady_state.rs)
  breeds one small family per step and replaces only the least-fit members
  of the population, instead of whole generations. Its builder, operators
  and termination conditions mirror `Evolver`'s, so switching between the
  two is usually a one-word change.
- Island model: [`Islands`](https://github.com/blackpastures/talgene-rs/blob/main/src/engine/islands.rs)
  evolves independent populations in lockstep and periodically exchanges
  their best individuals through a `Migrator`: ring, star, fully
  connected, hypercube, random graph, random assignment, or your own.
  [`MultiObjectiveIslands`](https://github.com/blackpastures/talgene-rs/blob/main/src/engine/multi_objective_islands.rs)
  is the multi-objective counterpart: it moves a randomly chosen member
  of each island's Pareto front instead of a single ranked individual,
  and the objective-agnostic topologies (ring, random assignment) place
  them.
- Adaptive rates: [`AdaptiveRates`](https://github.com/blackpastures/talgene-rs/blob/main/src/converge.rs)
  steers the crossover and mutation probabilities from population
  diversity, measured with `average_hamming_distance`.
- Constrained objectives: fold penalties and weighted objectives into
  one fitness with [`talgene::scalarize`](https://github.com/blackpastures/talgene-rs/blob/main/src/scalarize.rs)
  (`weighted_sum`, `WeightedSum`, `penalize`) and run the ordinary evolver.
- Multi-objective evolution: when the objectives genuinely conflict,
  [`MultiObjectiveEvolver`](https://github.com/blackpastures/talgene-rs/blob/main/src/engine/multi_objective.rs)
  carries a vector objective and preserves the Pareto front of
  non-dominated solutions instead of ranking by a single number.
  Iterations yield `MultiObjectiveGeneration`s and `run` returns the final front.

## Examples

```text
cargo run --release --example onemax    # 24-bit OneMax to the optimum
cargo run --release --example knapsack  # 0/1 knapsack with penalty fitness
cargo run --release --example pareto    # two conflicting objectives, Pareto front
```

## Acknowledgements

Talgene is inspired by
[PyGeneticAlgorithms](https://github.com/vrettasm/PyGeneticAlgorithms), a
Python library of classic genetic algorithms. It is an independent Rust
implementation: the operators follow the published literature on genetic
algorithms.

## Contributors

- [Elia Franzella](https://github.com/nin93) - creator and maintainer

## License

MIT
