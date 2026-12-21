//! Built-in genome encodings.
//!
//! - [`Bits`]: a bit vector (`Vec<bool>`), for binary-encoded genomes.
//! - [`Permutation`]: a permutation of `0..n`, for ordering problems
//!   (TSP, assignment, QAP…).
//! - [`Floats`]: a vector of `f64`, for continuous domains.
//!
//! All three implement [`Seq`](crate::genome::Seq) (and [`Bits`] additionally
//! implements [`BitGenome`](crate::genome::BitGenome)), so every matching
//! operator works with them out of the box. [`Bits`] and [`Permutation`]
//! also implement [`Repairable`](crate::genome::Repairable), which unlocks
//! the [`Redraw`](crate::operators::Redraw) mutator; [`Floats`]
//! deliberately does not, since it stores no bounds.

mod bits;
mod floats;
mod permutation;

pub use bits::Bits;
pub use floats::Floats;
pub use permutation::Permutation;
