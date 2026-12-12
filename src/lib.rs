//! # Talgene
//!
//! A full-featured, ergonomic genetic algorithm framework.

pub mod encoding;
pub mod genome;
pub mod individual;
pub mod operators;

pub use crate::encoding::{Bits, Floats, Permutation};
pub use crate::genome::{BitGenome, Genome, Repairable, Seq};
pub use crate::individual::{Individual, Population};
pub use crate::operators::{
    Arithmetic, BitFlip, Blend, Boltzmann, Crossover, Cycle, ExponentialRank, Gaussian,
    HalfUniform, Inversion, LinearRank, MetaCrossover, MetaMutation, MetaSelector, MultiPoint,
    Mutator, Neighborhood, OrderCross, PartialMatched, Polynomial, PositionBased, PrefixOrder,
    Random, Redraw, Roulette, Selector, Shuffle, SimulatedBinary, SinglePoint, StochasticUniversal,
    Swap, Tournament, Truncation, Uniform,
};

/// The common imports for using talgene: `use talgene::prelude::*;`.
///
/// Brings in the core types and the `rand` traits needed to build,
/// seed and evaluate genomes.
pub mod prelude {
    pub use crate::encoding::{Bits, Floats, Permutation};
    pub use crate::genome::{BitGenome, Genome, Repairable, Seq};
    pub use crate::individual::{Individual, Population};
    pub use crate::operators::{
        Arithmetic, BitFlip, Blend, Boltzmann, Crossover, Cycle, ExponentialRank, Gaussian,
        HalfUniform, Inversion, LinearRank, MetaCrossover, MetaMutation, MetaSelector, MultiPoint,
        Mutator, Neighborhood, OrderCross, PartialMatched, Polynomial, PositionBased, PrefixOrder,
        Random, Redraw, Roulette, Selector, Shuffle, SimulatedBinary, SinglePoint,
        StochasticUniversal, Swap, Tournament, Truncation, Uniform,
    };
    pub use rand::rngs::StdRng;
    pub use rand::{Rng, SeedableRng};
}
