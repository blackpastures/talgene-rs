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
//! - [Operators](operators): [`Selector`], [`Crossover`], [`Mutator`] and
//!   [`Survival`] are small, object-safe traits; the built-in
//!   implementations cover selection (tournament, roulette, rank,
//!   exponential-rank, neighborhood, …), recombination (single/multi
//!   point, uniform, half-uniform, cycle, prefix-order, order-based,
//!   arithmetic, blend, SBX), mutation (bit-flip, swap, shuffle,
//!   inversion, Gaussian, polynomial, random redraw) and survival (elite
//!   carry-over).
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
//!   through a [`Migrator`] (ring, random, fully connected, hypercube,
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
//! - Native multi-objective ([Pareto evolution](multiobjective)): when the
//!   objectives genuinely conflict, carry a vector objective
//!   (`Individual<G, Vec<f64>>`) and let [`MultiObjectiveEvolver`] preserve the
//!   Pareto front instead of scalarizing, with [`ParetoTournament`] and
//!   [`FrontSelector`] selectors, [`ParetoSurvival`] front preservation and
//!   [`dominates`](multiobjective::dominates) /
//!   [`pareto_front`](multiobjective::pareto_front) utilities. Iterations
//!   yield [`ParetoGeneration`]s and `run` returns a [`ParetoRunResult`].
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
//! them with [`minimize`]:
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
pub mod evolve;
pub mod genome;
pub mod individual;
pub mod island;
pub mod multiobjective;
pub mod operators;
mod sampling;
pub mod scalarize;
pub mod steady_state;

pub use crate::converge::{AdaptiveRates, average_hamming_distance};
pub use crate::encoding::{Bits, Floats, Permutation};
pub use crate::evolve::{
    Evolver, FitnessTarget, Generation, MaxEvaluations, MaxGenerations, NoImprovement,
    ParetoGeneration, ParetoRunResult, ParetoStopCondition, RunResult, SolutionFound,
    StopCondition, StopWhen,
};
pub use crate::genome::{BitGenome, Genome, Repairable, Seq};
pub use crate::individual::{Individual, Population};
pub use crate::island::{
    Clockwise, FullyConnected, Hypercube, IslandView, Islands, MetaMigration, Migrator,
    RandomAssignment, RandomGraph, Star,
};
pub use crate::multiobjective::{
    FrontSelector, MultiObjectiveEvolver, ParetoSurvival, ParetoTournament,
};
pub use crate::operators::{
    Arithmetic, BitFlip, Blend, Boltzmann, Crossover, Cycle, ExponentialRank, FitnessSurvival,
    Gaussian, HalfUniform, Inversion, LinearRank, MetaCrossover, MetaMutation, MetaSelector,
    MultiPoint, Mutator, Neighborhood, OrderCross, PartialMatched, Polynomial, PositionBased,
    PrefixOrder, Random, Redraw, Roulette, Selector, Shuffle, SimulatedBinary, SinglePoint,
    StochasticUniversal, Survival, Swap, Tournament, Truncation, Uniform,
};
pub use crate::steady_state::SteadyStateEvolver;

/// Adapt a minimization objective into talgene's maximize convention.
///
/// Talgene always treats higher fitness as better. Wrap a cost function
/// (lower is better) with [`minimize`] to negate it:
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// // Minimize the distance from the origin.
/// let cost = |g: &Floats| g.genes().iter().map(|x| x * x).sum::<f64>();
/// let fitness = minimize(cost); // maximizes -cost
///
/// let rng = StdRng::seed_from_u64(7);
/// let result = Evolver::random(32, |rng| Floats::random_range(-1.0, 1.0, 4, rng), fitness, rng)
///     .cross(Uniform)
///     .mutate(Gaussian::new(0.1))
///     .survive(FitnessSurvival::new(1))
///     .max_generations(100)
///     .run();
///
/// // Cost is non-negative, so the negated fitness is <= 0.
/// assert!(*result.best().objective() <= 0.0);
/// ```
// The returned closure type already carries `#[must_use]`.
pub fn minimize<G, F>(f: F) -> impl Fn(&G) -> f64
where
    G: Genome,
    F: Fn(&G) -> f64,
{
    move |g: &G| -f(g)
}

/// The common imports for using talgene: `use talgene::prelude::*;`.
///
/// Brings in the core types, every built-in operator and encoding, the
/// [`minimize`] adapter, and the `rand` traits/types needed to seed an
/// [`Evolver`].
pub mod prelude {
    pub use crate::converge::{AdaptiveRates, average_hamming_distance};
    pub use crate::encoding::{Bits, Floats, Permutation};
    pub use crate::evolve::{
        Evolver, FitnessTarget, Generation, MaxEvaluations, MaxGenerations, NoImprovement,
        ParetoGeneration, ParetoRunResult, ParetoStopCondition, RunResult, SolutionFound,
        StopCondition, StopWhen,
    };
    pub use crate::genome::{BitGenome, Genome, Repairable, Seq};
    pub use crate::individual::{Individual, Population};
    pub use crate::island::{
        Clockwise, FullyConnected, Hypercube, IslandView, Islands, MetaMigration, Migrator,
        RandomAssignment, RandomGraph, Star,
    };
    pub use crate::minimize;
    pub use crate::multiobjective::{
        FrontSelector, MultiObjectiveEvolver, ParetoSurvival, ParetoTournament,
    };
    pub use crate::operators::{
        Arithmetic, BitFlip, Blend, Boltzmann, Crossover, Cycle, ExponentialRank, FitnessSurvival,
        Gaussian, HalfUniform, Inversion, LinearRank, MetaCrossover, MetaMutation, MetaSelector,
        MultiPoint, Mutator, Neighborhood, OrderCross, PartialMatched, Polynomial, PositionBased,
        PrefixOrder, Random, Redraw, Roulette, Selector, Shuffle, SimulatedBinary, SinglePoint,
        StochasticUniversal, Survival, Swap, Tournament, Truncation, Uniform,
    };
    pub use crate::steady_state::SteadyStateEvolver;
    pub use rand::rngs::StdRng;
    pub use rand::{Rng, SeedableRng};
}

#[cfg(test)]
mod tests {
    // Tests use exactly representable values, so strict float comparison
    // is intentional.
    #![allow(clippy::float_cmp)]

    use super::*;
    use crate::encoding::Floats;

    #[test]
    fn minimize_negates_the_objective() {
        let cost = |g: &Floats| g.genes().iter().map(|x| x * x).sum::<f64>();
        let fitness = minimize(cost);
        let g = Floats::new(vec![3.0, 4.0]); // cost 25
        assert_eq!(fitness(&g), -25.0);
    }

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
