//! Built-in genome encodings.
//!
//! - [`Bits`] — a compact bitset (`u64`-packed), for binary-encoded genomes.
//! - [`Permutation`] — a permutation of `0..n`, for ordering problems
//!   (TSP, assignment, QAP…).
//! - [`Floats`] — a vector of `f64`, for continuous domains.
//!
//! All three implement [`Seq`] (and [`Bits`] additionally implements
//! [`BitGenome`]), so every matching operator works with them out of the box.

mod bits;
mod floats;
mod permutation;

pub use bits::Bits;
pub use floats::Floats;
pub use permutation::Permutation;
