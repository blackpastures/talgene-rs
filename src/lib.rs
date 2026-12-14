//! # Talgene
//!
//! A full-featured, ergonomic genetic algorithm framework.

pub mod converge;
pub mod encoding;
pub mod evolve;
pub mod genome;
pub mod individual;
pub mod island;
pub mod multiobjective;
pub mod operators;
pub mod scalarize;
pub mod steady_state;

pub use crate::converge::{AdaptiveRates, average_hamming_distance};
pub use crate::encoding::{Bits, Floats, Permutation};
pub use crate::evolve::{
    Evolver, FitnessTarget, Generation, MaxEvaluations, MaxGenerations, NoImprovement, RunResult,
    SolutionFound, StopCondition, StopWhen,
};
pub use crate::genome::{BitGenome, Genome, Repairable, Seq};
pub use crate::individual::{Individual, Population};
pub use crate::island::{
    Clockwise, FullyConnected, Hypercube, IslandView, Islands, MetaMigration, Migrator,
    RandomAssignment, RandomGraph, Star,
};
pub use crate::multiobjective::{FrontSelector, MultiObjectiveEvolver, ParetoTournament};
pub use crate::operators::{
    Arithmetic, BitFlip, Blend, Boltzmann, Crossover, Cycle, ExponentialRank, Gaussian,
    HalfUniform, Inversion, LinearRank, MetaCrossover, MetaMutation, MetaSelector, MultiPoint,
    Mutator, Neighborhood, OrderCross, PartialMatched, Polynomial, PositionBased, PrefixOrder,
    Random, Redraw, Roulette, Selector, Shuffle, SimulatedBinary, SinglePoint, StochasticUniversal,
    Swap, Tournament, Truncation, Uniform,
};
pub use crate::steady_state::SteadyStateEvolver;

/// Adapt a **minimization** objective into talgene's maximize convention.
///
/// Talgene always treats *higher* fitness as better. Wrap a cost function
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
///     .elitism(1)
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
/// Brings in the core types and the `rand` traits needed to build,
/// seed and evaluate genomes.
pub mod prelude {
    pub use crate::converge::{AdaptiveRates, average_hamming_distance};
    pub use crate::encoding::{Bits, Floats, Permutation};
    pub use crate::evolve::{
        Evolver, FitnessTarget, Generation, MaxEvaluations, MaxGenerations, NoImprovement,
        RunResult, SolutionFound, StopCondition, StopWhen,
    };
    pub use crate::genome::{BitGenome, Genome, Repairable, Seq};
    pub use crate::individual::{Individual, Population};
    pub use crate::island::{
        Clockwise, FullyConnected, Hypercube, IslandView, Islands, MetaMigration, Migrator,
        RandomAssignment, RandomGraph, Star,
    };
    pub use crate::minimize;
    pub use crate::multiobjective::{FrontSelector, MultiObjectiveEvolver, ParetoTournament};
    pub use crate::operators::{
        Arithmetic, BitFlip, Blend, Boltzmann, Crossover, Cycle, ExponentialRank, Gaussian,
        HalfUniform, Inversion, LinearRank, MetaCrossover, MetaMutation, MetaSelector, MultiPoint,
        Mutator, Neighborhood, OrderCross, PartialMatched, Polynomial, PositionBased, PrefixOrder,
        Random, Redraw, Roulette, Selector, Shuffle, SimulatedBinary, SinglePoint,
        StochasticUniversal, Swap, Tournament, Truncation, Uniform,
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
