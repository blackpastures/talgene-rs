//! Built-in genome encodings.
//!
//! - [`Bits`] — a bit vector (`Vec<bool>`), for binary-encoded genomes.
//! - [`Floats`] — a vector of `f64`, for continuous domains.
//! - [`Permutation`] — a shuffled sequence of `usize` indices, for ordering
//!   problems.
//!
//! All three implement [`Seq`](crate::genome::Seq), so every matching operator
//! works with them out of the box; [`Bits`] additionally implements
//! [`BitGenome`](crate::genome::BitGenome), and [`Permutation`] implements
//! [`Repairable`](crate::genome::Repairable).

mod bits;
mod floats;
mod permutation;

pub use bits::Bits;
pub use floats::Floats;
pub use permutation::Permutation;
