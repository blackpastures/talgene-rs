//! # Talgene
//!
//! A full-featured, ergonomic genetic algorithm framework. Compose a GA in a
//! handful of lines, or build your own evolution engine from interchangeable
//! operators.
//!
//! ## Quick start
//!
//! [OneMax](https://en.wikipedia.org/wiki/OneMax): maximize the number of
//! set bits in a 24-bit genome.
//!
//! ```
//! use talgene::prelude::*;
//! use rand::rngs::StdRng;
//! use rand::SeedableRng;
//!
//! // Fitness: higher is better. Here, the count of set bits.
//! let fitness = |g: &Bits| g.count_ones() as f64;
//!
//! let rng = StdRng::seed_from_u64(42);
//! let result = Evolver::random(64, |rng| Bits::random(24, rng), fitness, rng)
//!     .select(Tournament::new(3))
//!     .cross(SinglePoint)
//!     .mutate(BitFlip)
//!     .survive(FitnessSurvival::new(2))
//!     .max_generations(300)
//!     .run();
//!
//! assert_eq!(*result.best().objective(), 24.0);
//! ```
//!
//! ## Core concepts
//!
//! - [`Genome`] (and the capability traits [`Seq`] / [`BitGenome`]): plain
//!   data. Genomes carry no evolution logic of their own.
//! - [`Individual`] / [`Population`]: a genome paired with its cached
//!   fitness. Fitness is computed once and never re-evaluated by selection
//!   or comparisons.
//! - [Operators](operator): [`Select`], [`Cross`], [`Mutate`],
//!   [`Survive`] and [`Repair`] are small, object-safe traits; the
//!   built-in implementations cover selection (tournament, roulette,
//!   rank, exponential-rank, neighborhood, …), recombination
//!   (single/multi point, uniform, half-uniform, cycle, prefix-order,
//!   order-based, arithmetic, blend, SBX), mutation (bit-flip, swap,
//!   shuffle, inversion, Gaussian, polynomial, random redraw),
//!   survival (elite carry-over) and repair; a `*Fn` adapter per trait
//!   turns a plain closure into an operator.
//! - [`Evolver`]: a fluent builder and an [`Iterator`] of
//!   [`Generation`]s, with composable termination [`StopCondition`]s.
//!   Out of the box it selects parents by tournament (size 2) and keeps
//!   one elite via [`FitnessSurvival`], so even a bare builder applies
//!   fitness pressure.
//! - [`SteadyStateEvolver`]: the steady-state engine, breeding one small
//!   family per step and replacing only the worst members of the
//!   population instead of whole generations.
//! - [`Islands`]: the island model, several [`Evolver`]s evolving
//!   independent populations in lockstep, exchanging their best individuals
//!   through a [`Migrate`] (ring, random, fully connected, hypercube,
//!   random-graph, star topologies; [`MetaMigration`] to mix) every few
//!   generations.
//! - [`AdaptiveRates`]: diversity-driven crossover/mutation probabilities.
//!   [`average_hamming_distance`] measures how spread out a population is;
//!   [`AdaptiveRates::adapt`] trades the two rates to keep a run exploring or
//!   converging as that diversity changes.
//! - [Multi-objective & constrained problems](scalarize): fold several
//!   objectives ([`weighted_sum`](scalarize::weighted_sum),
//!   [`WeightedSum`](scalarize::WeightedSum)) or constraint penalties
//!   ([`penalize`](scalarize::penalize)) into the single fitness an
//!   [`Evolver`] maximizes.
//! - Native multi-objective evolution: when the
//!   objectives genuinely conflict, carry a vector objective
//!   (`Individual<G, Vec<f64>>`) and let [`MultiObjectiveEvolver`] preserve the
//!   Pareto front instead of scalarizing, with [`ParetoTournament`],
//!   [`DominanceTournament`] and [`ParetoFrontSelection`] selectors,
//!   [`ParetoSurvival`] and [`CrowdingSurvival`] (the NSGA-II environmental
//!   selection) replacement, and [`dominates`](pareto::dominates) /
//!   [`pareto_front`](pareto::pareto_front) utilities. Iterations
//!   yield [`MultiObjectiveGeneration`]s and `run` returns a [`MultiObjectiveRunResult`].
//!
//! ## Naming
//!
//! Two prefixes mark the multi-objective track. `Pareto` names
//! mechanisms defined by the dominance relation or the front: the
//! [`pareto`] utilities, [`ParetoTournament`], [`ParetoSurvival`] and
//! [`ParetoFrontSelection`]. `MultiObjective` names track-level types:
//! the engines ([`MultiObjectiveEvolver`], [`MultiObjectiveIslands`])
//! and the artifacts a run produces ([`MultiObjectiveGeneration`],
//! [`MultiObjectiveRunResult`], [`MultiObjectiveStopCondition`]).
//! Scalar search carries no prefix: it is the default track.
//!
//! Action traits carry the imperative verb of the method they call:
//! [`Select::select`], [`Mutate::mutate`], [`Cross::cross`],
//! [`Survive::survive`], [`Migrate::migrate`] and [`Repair::repair`].
//! The base marker ([`Genome`]) and the capability traits ([`Seq`],
//! [`BitGenome`]) keep noun names; the genome capability [`Repairable`]
//! keeps its shipped name (its engine-side counterpart is the
//! [`Repair`] operator). Predicate traits ([`StopCondition`],
//! [`MultiObjectiveStopCondition`]) keep noun names, and a predicate
//! trait's query method takes question form (`should_stop`).
//!
//! Concrete operators carry the mechanism's domain term (`Tournament`,
//! `BitFlip`, `Gaussian`, `Clockwise`); when the bare term alone is
//! ambiguous, the role's action noun completes the name:
//! [`MetaSelection`], [`MetaMutation`], [`MetaCrossover`],
//! [`MetaMigration`], [`FitnessSurvival`], [`ParetoSurvival`],
//! [`CrowdingSurvival`], [`ParetoFrontSelection`]. Trait verbs pair with
//! action nouns: [`Select`]/selection, [`Mutate`]/mutation,
//! [`Survive`]/survival, [`Migrate`]/migration; [`Cross`]/crossover is
//! the exception, the compound being the established term.
//!
//! ## Encodings
//!
//! Three ready-made genomes cover most problems: [`Bits`] (binary),
//! [`Permutation`] (ordering problems such as TSP) and [`Floats`]
//! (continuous domains). Custom genomes implement [`Genome`] plus the
//! capability traits they need.
//!
//! ## Minimizing?
//!
//! Talgene always maximizes fitness. For minimization objectives, negate
//! them with [`minimize`](crate::minimize::minimize):
//!
//! ```
//! use talgene::prelude::*;
//!
//! let cost = |g: &Floats| g.genes().iter().map(|x| x * x).sum::<f64>();
//! let fitness = minimize(cost); // now maximizes -cost
//! ```
//!
//! ## Feature flags
//!
//! - **`rayon`**: evaluates each generation's offspring in parallel,
//!   enables `Population::evaluate_par`, and steps the [`Islands`] in
//!   parallel. The fitness function must then be `Send + Sync`.
//!   Parallel evaluation pays off only when one genome's evaluation
//!   costs far more than rayon's task overhead (roughly a microsecond):
//!   with cheap fitness the per-generation synchronization dominates
//!   and runs regress (measured 28% to 128% slower on cheap
//!   OneMax-style workloads), while workloads with real per-genome work
//!   scale well (about 3.9x on four physical cores).
//! - **`serde`**: derives `Serialize`/`Deserialize` for the built-in
//!   encodings ([`Bits`], [`Permutation`], [`Floats`]) plus [`Individual`]
//!   and [`Population`], so runs and populations can be saved and resumed.
//!
//! ## Building for speed
//!
//! A library cannot set codegen flags for downstream builds, so the
//! biggest remaining lever is on your side: build benchmark and release
//! binaries with `RUSTFLAGS="-C target-cpu=native"` on the target
//! machine. Bit-loop workloads then vectorize: measured up to 59%
//! faster on hamming distance and 42% on uniform crossover. Tiny inner
//! loops can occasionally codegen worse on a newer ISA, so measure your
//! own workload before shipping it.

pub mod converge;
pub mod encoding;
pub mod engine;
pub mod genome;
pub mod individual;
pub mod minimize;
pub mod operator;
pub mod pareto;
mod sampling;
pub mod scalarize;

pub use crate::converge::{AdaptiveRates, average_hamming_distance};
pub use crate::encoding::{Bits, Floats, Permutation};
pub use crate::engine::{
    Clockwise, Evolver, FitnessTarget, FullyConnected, Generation, Hypercube, IslandView, Islands,
    MaxEvaluations, MaxGenerations, MetaMigration, Migrate, MigrateFn, MultiObjectiveEvolver,
    MultiObjectiveGeneration, MultiObjectiveIslands, MultiObjectiveRunResult,
    MultiObjectiveStopCondition, NoImprovement, RandomAssignment, RandomGraph, RunResult,
    SolutionFound, Star, SteadyStateEvolver, StopCondition, StopWhen,
};
pub use crate::genome::{BitGenome, Genome, Repairable, Seq};
pub use crate::individual::{Individual, Population};
pub use crate::minimize::minimize;
pub use crate::operator::{
    Arithmetic, BitFlip, Blend, Boltzmann, Cross, CrossFn, CrowdingSurvival, Cycle,
    DominanceTournament, ExponentialRank, FitnessSurvival, Gaussian, HalfUniform, Inversion,
    LinearRank, MetaCrossover, MetaMutation, MetaSelection, MultiPoint, Mutate, MutateFn,
    Neighborhood, OrderCross, ParetoFrontSelection, ParetoSurvival, ParetoTournament,
    PartialMatched, Polynomial, PositionBased, PrefixOrder, Random, Redraw, Repair, RepairFn,
    Roulette, Select, SelectFn, Shuffle, SimulatedBinary, SinglePoint, StochasticUniversal,
    Survive, SurviveFn, Swap, Tournament, Truncation, Uniform,
};

/// The common imports for using talgene: `use talgene::prelude::*;`.
///
/// Brings in the core types, every built-in operator and encoding, the
/// [`minimize`](crate::minimize::minimize) adapter, and the `rand`
/// traits/types needed to seed an [`Evolver`].
pub mod prelude {
    pub use crate::converge::{AdaptiveRates, average_hamming_distance};
    pub use crate::encoding::{Bits, Floats, Permutation};
    pub use crate::engine::{
        Clockwise, Evolver, FitnessTarget, FullyConnected, Generation, Hypercube, IslandView,
        Islands, MaxEvaluations, MaxGenerations, MetaMigration, Migrate, MigrateFn,
        MultiObjectiveEvolver, MultiObjectiveGeneration, MultiObjectiveIslands,
        MultiObjectiveRunResult, MultiObjectiveStopCondition, NoImprovement, RandomAssignment,
        RandomGraph, RunResult, SolutionFound, Star, SteadyStateEvolver, StopCondition, StopWhen,
    };
    pub use crate::genome::{BitGenome, Genome, Repairable, Seq};
    pub use crate::individual::{Individual, Population};
    pub use crate::minimize::minimize;
    pub use crate::operator::{
        Arithmetic, BitFlip, Blend, Boltzmann, Cross, CrossFn, CrowdingSurvival, Cycle,
        DominanceTournament, ExponentialRank, FitnessSurvival, Gaussian, HalfUniform, Inversion,
        LinearRank, MetaCrossover, MetaMutation, MetaSelection, MultiPoint, Mutate, MutateFn,
        Neighborhood, OrderCross, ParetoFrontSelection, ParetoSurvival, ParetoTournament,
        PartialMatched, Polynomial, PositionBased, PrefixOrder, Random, Redraw, Repair, RepairFn,
        Roulette, Select, SelectFn, Shuffle, SimulatedBinary, SinglePoint, StochasticUniversal,
        Survive, SurviveFn, Swap, Tournament, Truncation, Uniform,
    };
    pub use rand::rngs::StdRng;
    pub use rand::{Rng, SeedableRng};
}

#[cfg(test)]
mod tests {
    #[test]
    fn prelude_exposes_core_types() {
        // Compile-time check that the prelude resolves the main API.
        use crate::prelude::*;
        let _g: Bits = Bits::new(1);
        let _p: Permutation = Permutation::identity(2);
        let _f: Floats = Floats::zeros(1);
        let _ = Random;
        let _ = SinglePoint;
        let _ = BitFlip;
    }
}
