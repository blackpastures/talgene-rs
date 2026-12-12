//! Evolution operators: selection, crossover, mutation, and meta-operators.
//!
//! All operators are plain values implementing small traits
//! ([`Selector`], [`Crossover`], [`Mutator`]), so they are interchangeable
//! and freely composable. The [`Evolver`](crate::Evolver) accepts any
//! combination; the meta-operators below bundle several operators of one
//! kind behind a single random choice.
//!
//! ```
//! use talgene::prelude::*;
//! use rand::rngs::StdRng;
//! use rand::SeedableRng;
//!
//! let mut rng = StdRng::seed_from_u64(0);
//! let a = Bits::from_bools(&[true, false, true, false]);
//! let b = Bits::from_bools(&[false, true, true, false]);
//!
//! // Pick between two crossovers uniformly at random, per call.
//! let cx = MetaCrossover::new(vec![
//!     Box::new(SinglePoint) as Box<dyn Crossover<Bits, StdRng> + Send + Sync>,
//!     Box::new(Uniform),
//! ]);
//! let (c1, c2) = cx.cross(&a, &b, &mut rng);
//! assert_eq!(c1.len(), 4);
//! assert_eq!(c2.len(), 4);
//! ```
//!
//! # Mutation is encoding-dependent
//!
//! "Change a gene" means something different for bits, orderings, and
//! floats, so the built-in mutators attach to whatever the genome can do.
//! There is deliberately no single "draw a fresh random gene" mutation that
//! works for every encoding, because drawing a random gene is the encoding's
//! job:
//!
//! - [`BitFlip`] works on any [`BitGenome`](crate::genome::BitGenome)
//!   (including [`Bits`](crate::Bits)); for uniform bits, redrawing a gene
//!   is exactly a bit flip.
//! - [`Swap`], [`Shuffle`], and [`Inversion`] work on any [`Seq`] genome and
//!   keep it valid by permuting existing genes — for a
//!   [`Permutation`](crate::Permutation) that preserves the permutation,
//!   which redrawing genes at random would not.
//! - [`Gaussian`] works on any [`Seq`] whose genes are `f64` (including
//!   [`Floats`](crate::Floats)).
//!
//! If your custom genome needs another mutation — say, one that redraws
//! genes from your own distribution — implement [`Mutator`] for it (the
//! trait is the extension point), then pass it to
//! [`Evolver::mutate`](crate::Evolver::mutate) or bundle it with the
//! built-ins via [`MetaMutation`].

mod crossover;
mod mutation;
mod selection;

pub use crossover::{
    Crossover, Cycle, HalfUniform, MultiPoint, OrderCross, PartialMatched, PositionBased,
    PrefixOrder, SinglePoint, Uniform,
};
pub use mutation::{BitFlip, Gaussian, Inversion, Mutator, Shuffle, Swap};
pub use selection::{
    Boltzmann, ExponentialRank, LinearRank, Neighborhood, Random, Roulette, Selector,
    StochasticUniversal, Tournament, Truncation,
};

use rand::Rng;

use crate::genome::{Genome, Seq};
use crate::individual::{Individual, Population};

/// A crossover that picks one of several [`Crossover`]s uniformly at
/// random per call.
///
/// Useful when no single recombination suits the whole run, or as a
/// substrate for adaptive operator selection (implement your own policy by
/// wrapping this type).
pub struct MetaCrossover<G: Genome, R: Rng> {
    operators: Vec<Box<dyn Crossover<G, R> + Send + Sync>>,
}

// Manual impl: the derive would add an `R: Debug` bound that the
// `Crossover` supertrait then demands at every use site.
impl<G: Genome, R: Rng> std::fmt::Debug for MetaCrossover<G, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetaCrossover")
            .field("operators", &self.operators)
            .finish()
    }
}

impl<G: Genome, R: Rng> MetaCrossover<G, R> {
    /// Create a meta-crossover from a non-empty list of operators.
    ///
    /// # Panics
    ///
    /// Panics if `operators` is empty.
    #[must_use]
    pub fn new(operators: Vec<Box<dyn Crossover<G, R> + Send + Sync>>) -> Self {
        assert!(
            !operators.is_empty(),
            "meta-crossover needs at least one operator"
        );
        Self { operators }
    }

    /// Number of bundled operators.
    #[must_use]
    pub fn len(&self) -> usize {
        self.operators.len()
    }

    /// Whether no operators are bundled. Always false (empty lists are
    /// rejected); kept for completeness.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.operators.is_empty()
    }
}

impl<G: Seq, R: Rng> Crossover<G, R> for MetaCrossover<G, R> {
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let idx = rng.random_range(0..self.operators.len());
        self.operators[idx].cross(a, b, rng)
    }
}

/// A mutation that picks one of several [`Mutator`]s uniformly at random
/// per call.
pub struct MetaMutation<G: Genome, R: Rng> {
    operators: Vec<Box<dyn Mutator<G, R> + Send + Sync>>,
}

// Manual impl: the derive would add an `R: Debug` bound that the
// `Mutator` supertrait then demands at every use site.
impl<G: Genome, R: Rng> std::fmt::Debug for MetaMutation<G, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetaMutation")
            .field("operators", &self.operators)
            .finish()
    }
}

impl<G: Genome, R: Rng> MetaMutation<G, R> {
    /// Create a meta-mutation from a non-empty list of operators.
    ///
    /// # Panics
    ///
    /// Panics if `operators` is empty.
    #[must_use]
    pub fn new(operators: Vec<Box<dyn Mutator<G, R> + Send + Sync>>) -> Self {
        assert!(
            !operators.is_empty(),
            "meta-mutation needs at least one operator"
        );
        Self { operators }
    }

    /// Number of bundled operators.
    #[must_use]
    pub fn len(&self) -> usize {
        self.operators.len()
    }

    /// Whether no operators are bundled. Always false (empty lists are
    /// rejected); kept for completeness.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.operators.is_empty()
    }
}

impl<G: Seq, R: Rng> Mutator<G, R> for MetaMutation<G, R> {
    fn mutate(&self, genome: &G, rng: &mut R) -> G {
        let idx = rng.random_range(0..self.operators.len());
        self.operators[idx].mutate(genome, rng)
    }
}

/// A selection that picks one of several [`Selector`]s uniformly at random
/// per call.
///
/// Mirrors [`MetaCrossover`] / [`MetaMutation`] for the selection stage.
pub struct MetaSelector<G: Genome, R: Rng> {
    operators: Vec<Box<dyn Selector<G, R> + Send + Sync>>,
}

// Manual impl: the derive would add an `R: Debug` bound that the
// `Selector` supertrait then demands at every use site.
impl<G: Genome, R: Rng> std::fmt::Debug for MetaSelector<G, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetaSelector")
            .field("operators", &self.operators)
            .finish()
    }
}

impl<G: Genome, R: Rng> MetaSelector<G, R> {
    /// Create a meta-selector from a non-empty list of operators.
    ///
    /// # Panics
    ///
    /// Panics if `operators` is empty.
    #[must_use]
    pub fn new(operators: Vec<Box<dyn Selector<G, R> + Send + Sync>>) -> Self {
        assert!(
            !operators.is_empty(),
            "meta-selection needs at least one operator"
        );
        Self { operators }
    }

    /// Number of bundled operators.
    #[must_use]
    pub fn len(&self) -> usize {
        self.operators.len()
    }

    /// Whether no operators are bundled. Always false (empty lists are
    /// rejected); kept for completeness.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.operators.is_empty()
    }
}

impl<G: Genome, R: Rng> Selector<G, R> for MetaSelector<G, R> {
    fn select<'a>(&self, population: &'a Population<G>, rng: &mut R) -> &'a Individual<G> {
        let idx = rng.random_range(0..self.operators.len());
        self.operators[idx].select(population, rng)
    }
}

#[cfg(test)]
mod tests {
    // Tests use fixed seeds and exactly representable fitness values, so
    // strict float comparisons are intentional.
    #![allow(clippy::float_cmp)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::{Bits, Permutation};

    #[test]
    #[should_panic(expected = "at least one operator")]
    fn empty_meta_crossover_panics() {
        let _ = MetaCrossover::<Bits, StdRng>::new(vec![]);
    }

    #[test]
    #[should_panic(expected = "at least one operator")]
    fn empty_meta_mutation_panics() {
        let _ = MetaMutation::<Bits, StdRng>::new(vec![]);
    }

    #[test]
    #[should_panic(expected = "at least one operator")]
    fn empty_meta_selector_panics() {
        let _ = MetaSelector::<Bits, StdRng>::new(vec![]);
    }

    #[test]
    fn meta_selector_picks_bundled_operators() {
        let mut rng = StdRng::seed_from_u64(4);
        let pop = Population::new(vec![
            Individual::new(Bits::from_bools(&[true]), 1.0),
            Individual::new(Bits::from_bools(&[false]), 2.0),
        ]);
        let sel = MetaSelector::<Bits, _>::new(vec![
            Box::new(Tournament::new(2)) as Box<dyn Selector<Bits, StdRng> + Send + Sync>,
            Box::new(Random),
        ]);
        assert_eq!(sel.len(), 2);
        assert!(!sel.is_empty());
        for _ in 0..20 {
            let f = sel.select(&pop, &mut rng).fitness();
            assert!(f == 1.0 || f == 2.0);
        }
    }

    #[test]
    fn meta_selector_is_seeded() {
        let mut a = StdRng::seed_from_u64(5);
        let mut b = StdRng::seed_from_u64(5);
        let pop = Population::new(vec![
            Individual::new(Bits::from_bools(&[true]), 1.0),
            Individual::new(Bits::from_bools(&[false]), 2.0),
        ]);
        let mk = || {
            MetaSelector::<Bits, _>::new(vec![
                Box::new(Tournament::new(2)) as Box<dyn Selector<Bits, StdRng> + Send + Sync>,
                Box::new(Random),
            ])
        };
        let x = mk();
        let y = mk();
        for _ in 0..20 {
            assert_eq!(
                x.select(&pop, &mut a).fitness(),
                y.select(&pop, &mut b).fitness()
            );
        }
    }

    #[test]
    fn meta_crossover_produces_valid_children() {
        let mut rng = StdRng::seed_from_u64(1);
        let cx = MetaCrossover::<Permutation, _>::new(vec![
            Box::new(OrderCross) as Box<dyn Crossover<Permutation, StdRng> + Send + Sync>,
            Box::new(PartialMatched),
        ]);
        assert_eq!(cx.len(), 2);
        assert!(!cx.is_empty());
        let a = Permutation::identity(10);
        let b = Permutation::random(10, &mut rng);
        for _ in 0..50 {
            let (c1, c2) = cx.cross(&a, &b, &mut rng);
            assert!(c1.is_valid() && c2.is_valid());
        }
    }

    #[test]
    fn meta_mutation_produces_valid_genomes() {
        let mut rng = StdRng::seed_from_u64(2);
        let mu = MetaMutation::<Bits, _>::new(vec![
            Box::new(BitFlip) as Box<dyn Mutator<Bits, StdRng> + Send + Sync>,
            Box::new(Swap),
        ]);
        assert_eq!(mu.len(), 2);
        let g = Bits::from_bools(&[true, false, true, true, false]);
        for _ in 0..50 {
            let m = mu.mutate(&g, &mut rng);
            assert_eq!(m.len(), 5);
        }
    }

    #[test]
    fn meta_selection_is_seeded() {
        let mut a = StdRng::seed_from_u64(3);
        let mut b = StdRng::seed_from_u64(3);
        let mk = || {
            MetaCrossover::<Bits, _>::new(vec![
                Box::new(SinglePoint) as Box<dyn Crossover<Bits, StdRng> + Send + Sync>,
                Box::new(MultiPoint::new(2)),
            ])
        };
        let x = mk();
        let y = mk();
        let p1 = Bits::random(8, &mut StdRng::seed_from_u64(9));
        let p2 = Bits::random(8, &mut StdRng::seed_from_u64(10));
        assert_eq!(x.cross(&p1, &p2, &mut a), y.cross(&p1, &p2, &mut b));
    }
}
