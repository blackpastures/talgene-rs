//! Built-in genome encodings.
//!
//! - [`Bits`] — a bit vector (`Vec<bool>`), for binary-encoded genomes.
//! - [`Floats`] — a vector of `f64`, for continuous domains.
//!
//! Both implement [`Seq`](crate::genome::Seq), so every matching operator
//! works with them out of the box; [`Bits`] additionally implements
//! [`BitGenome`](crate::genome::BitGenome).

mod bits;
mod floats;

pub use bits::Bits;
pub use floats::Floats;
