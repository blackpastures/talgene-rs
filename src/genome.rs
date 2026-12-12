//! Core genetic-representation traits.
//!
//! A genome in talgene is plain data: it carries no evolution logic of its own.
//! Behaviour comes from *operators* ([`crate::operators`]) acting on genomes
//! through small capability traits:
//!
//! - [`Genome`] — the base marker: anything cloneable and shareable across
//!   threads can be an individual in a population.
//! - [`Seq`] — genomes whose genes form a sequence. Unlocks the whole
//!   family of sequence operators (single/multi-point and uniform crossover,
//!   swap/shuffle/inversion mutation, order-based permutation crossovers).
//! - [`BitGenome`] — genomes with random-access bits. Unlocks bit-flip
//!   mutation.
//!
//! # Implementing a custom genome
//!
//! ```
//! use talgene::prelude::*;
//!
//! /// A genome of `i32` genes that recombines and mutates like any `Seq`.
//! #[derive(Clone, Debug)]
//! struct Counter(Vec<i32>);
//!
//! impl Genome for Counter {}
//!
//! impl Seq for Counter {
//!     type Gene = i32;
//!
//!     fn genes(&self) -> &[i32] {
//!         &self.0
//!     }
//!
//!     fn from_genes(genes: Vec<i32>) -> Self {
//!         Self(genes)
//!     }
//! }
//!
//! let genome = Counter(vec![1, 2, 3]);
//! assert_eq!(genome.genes().len(), 3);
//! ```

use std::fmt::Debug;

/// Base trait for anything that can live in a [`crate::Population`].
///
/// The trait is intentionally a marker: genomes are plain data and all
/// evolutionary behaviour is supplied by operators. The bounds exist so that
/// genomes can be cloned during recombination and evaluated in parallel
/// (see the `rayon` feature).
pub trait Genome: Clone + Send + Sync + Debug + 'static {}

/// A genome whose genes form a sequence.
///
/// This is the key capability for recombination and sequence-shaped
/// mutations: operators read [`Self::genes`] and rebuild offspring with
/// [`Self::from_genes`].
pub trait Seq: Genome {
    /// The type of a single gene.
    type Gene: Clone + Send + Sync + Debug;

    /// Immutable access to the gene sequence.
    fn genes(&self) -> &[Self::Gene];

    /// Rebuild a genome from a gene sequence.
    ///
    /// Operators guarantee the structural validity of the sequence they
    /// produce (e.g. a permutation stays a permutation); implementations
    /// may [`debug_assert`] this invariant.
    fn from_genes(genes: Vec<Self::Gene>) -> Self;
}

/// A genome with random-access bits.
///
/// Unlocks bit-oriented mutation (e.g. [`crate::operators::BitFlip`]).
pub trait BitGenome: Genome {
    /// Number of bits.
    fn len(&self) -> usize;

    /// Whether the genome holds no bits.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Value of bit `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    fn get(&self, idx: usize) -> bool;

    /// Set bit `idx` to `value`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    fn set(&mut self, idx: usize, value: bool);

    /// Flip bit `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    fn flip(&mut self, idx: usize);
}
