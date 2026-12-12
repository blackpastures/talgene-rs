//! # Talgene
//!
//! A full-featured, ergonomic genetic algorithm framework.

pub mod encoding;
pub mod genome;

pub use crate::encoding::Bits;
pub use crate::genome::{BitGenome, Genome, Repairable, Seq};

/// The common imports for using talgene: `use talgene::prelude::*;`.
///
/// Brings in the core types and the `rand` traits needed to build,
/// seed and evaluate genomes.
pub mod prelude {
    pub use crate::encoding::Bits;
    pub use crate::genome::{BitGenome, Genome, Repairable, Seq};
    pub use rand::rngs::StdRng;
    pub use rand::{Rng, SeedableRng};
}
