//! Evolution operators: selection, crossover, mutation, and meta-operators.
//!
//! All operators are plain values implementing small traits, so they are
//! interchangeable and freely composable.

mod selection;

pub use selection::{
    Boltzmann, ExponentialRank, LinearRank, Neighborhood, Random, Roulette, Selector,
    StochasticUniversal, Tournament, Truncation,
};
