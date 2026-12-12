//! Built-in genome encodings.
//!
//! - [`Bits`] — a bit vector (`Vec<bool>`), for binary-encoded genomes.
//!
//! [`Bits`] implements [`Seq`](crate::genome::Seq) (and additionally
//! implements [`BitGenome`](crate::genome::BitGenome)), so every matching
//! operator works with it out of the box.

mod bits;

pub use bits::Bits;
