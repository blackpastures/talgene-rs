//! Core genetic-representation traits.
//!
//! A genome in talgene is plain data: it carries no evolution logic of its own.
//! Behaviour comes from operators ([`crate::operator`]) acting on genomes
//! through small capability traits:
//!
//! - [`Genome`]: the base marker. Anything cloneable and shareable across
//!   threads can be an individual in a population.
//! - [`Seq`]: genomes whose genes form a sequence. Unlocks the whole
//!   family of sequence operators (single/multi-point and uniform crossover,
//!   swap/shuffle/inversion mutation, order-based permutation crossovers).
//! - [`BitGenome`]: genomes with random-access bits. Unlocks bit-flip
//!   mutation.
//! - [`Repairable`]: opt-in capability for genomes that can draw their
//!   own random genes and restore their invariants. Unlocks the
//!   [`Redraw`](crate::operator::Redraw) mutator.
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

use rand::Rng;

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
    /// This is the reconstruction path operators use, and it is
    /// lenient: the sequence may be temporarily invalid, and the
    /// implementation builds the genome without validating it.
    /// Genomes with structural invariants restore them through
    /// [`Repairable::repair`]; inherent constructors (e.g.
    /// [`Permutation::new`](crate::Permutation::new)) keep their
    /// validity checks.
    fn from_genes(genes: Vec<Self::Gene>) -> Self;
}

/// A genome with random-access bits.
///
/// Unlocks bit-oriented mutation (e.g. [`crate::operator::BitFlip`]).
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

/// Opt-in capability for genomes that can draw their own random genes
/// and restore their invariants.
///
/// This is the capability behind the [`Redraw`](crate::operator::Redraw)
/// mutator: [`random_gene`](Self::random_gene) says what a random gene
/// is for this genome's domain, and [`repair`](Self::repair) restores
/// the invariants the redraw may have broken. The engine's
/// [`Evolver::repair`](crate::engine::Evolver::repair) builder takes a
/// [`Repair`](crate::operator::Repair) strategy, a separate mechanism
/// for run-configured invariants; it does not consult this trait.
///
/// Genomes whose genes are valid in isolation (bits, say) only need
/// [`random_gene`](Self::random_gene); genomes with structural
/// invariants (permutations) also override [`repair`](Self::repair) so
/// a redraw can never leave an invalid genome behind.
///
/// [`Floats`](crate::Floats) deliberately does not implement this trait:
/// it stores no bounds, so any default draw range would be arbitrary.
/// Implement `Repairable` for such a genome with the domain your problem
/// actually uses:
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::Rng;
/// use rand::SeedableRng;
///
/// // A float genome that knows its own domain.
/// #[derive(Clone, Debug)]
/// struct Bounded(Vec<f64>);
///
/// impl Genome for Bounded {}
///
/// impl Seq for Bounded {
///     type Gene = f64;
///
///     fn genes(&self) -> &[f64] {
///         &self.0
///     }
///
///     fn from_genes(genes: Vec<f64>) -> Self {
///         Self(genes)
///     }
/// }
///
/// impl Repairable for Bounded {
///     fn random_gene<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
///         rng.random_range(0.0..10.0)
///     }
/// }
///
/// let mut rng = StdRng::seed_from_u64(0);
/// let genome = Bounded(vec![1.0, 2.0]);
/// let child = Redraw.mutate(&genome, &mut rng);
/// assert!(child.genes().iter().all(|&x| (0.0..10.0).contains(&x)));
/// ```
pub trait Repairable: Seq {
    /// Draw a uniformly random gene value for this genome.
    ///
    /// # Panics
    ///
    /// May panic on degenerate (e.g. empty) genomes; the
    /// [`Redraw`](crate::operator::Redraw) mutator never calls this on an
    /// empty genome.
    fn random_gene<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Gene;

    /// Restore this genome's invariants, consuming it.
    ///
    /// Called by the [`Redraw`](crate::operator::Redraw) mutator after
    /// the offspring is rebuilt, so the child is never left invalid.
    /// The default is the identity, correct for genomes whose genes
    /// are valid in isolation.
    #[must_use]
    fn repair(self) -> Self {
        self
    }
}
