//! Evolution operators: selection, crossover, mutation, and meta-operators.
//!
//! All operators are plain values implementing small traits
//! ([`Selector`], [`Crossover`], [`Mutator`]), so they are interchangeable
//! and freely composable. The [`Evolver`](crate::Evolver) accepts any
//! combination; the meta-operators below bundle several operators of one
//! kind behind a single random choice.
//!
//! # Built-in operators
//!
//! ## Selection
//!
//! - [`Random`] — uniform random pick; the evolver's default.
//! - [`Tournament`] — `size` random contenders, the fittest wins, sampled
//!   without replacement.
//! - [`Roulette`] — fitness-proportionate wheel; weights are shifted
//!   positive automatically.
//! - [`Truncation`] — uniform pick among the `k` fittest individuals.
//! - [`LinearRank`] — probability linear in fitness *rank*, robust to
//!   fitness scaling.
//! - [`ExponentialRank`] — rank probability decaying as `c_base^rank`:
//!   scale-free, tunable selective pressure.
//! - [`StochasticUniversal`] — one-pointer stochastic universal sampling.
//! - [`Boltzmann`] — temperature-controlled weighting; a low temperature
//!   concentrates on the fittest.
//! - [`Neighborhood`] — fittest among the geometric nearest neighbours in
//!   scaled gene space: local exploitation, cluster diversity.
//!
//! ## Crossover
//!
//! The segment operators work on any [`Seq`] genome:
//!
//! - [`SinglePoint`] — swap the parents' tails after a random pivot.
//! - [`MultiPoint`] — alternate segments at several cut points.
//! - [`Uniform`] — each gene drawn from either parent, 50/50.
//! - [`HalfUniform`] — swap exactly half of the differing positions.
//!
//! Order-preserving operators, for [`Permutation`](crate::Permutation)
//! genomes:
//!
//! - [`OrderCross`] — order crossover (OX1).
//! - [`PartialMatched`] — partially mapped crossover (PMX).
//! - [`Cycle`] — cycle crossover (CX); preserves positional information.
//! - [`PositionBased`] — keep `count` positions, refill in parent order.
//! - [`PrefixOrder`] — prefix-order crossover (POX/DPX).
//!
//! Real-coded operators, for genomes whose genes are `f64`:
//!
//! - [`Arithmetic`] — convex combination of the parents' genes.
//! - [`Blend`] — BLX-α: uniform draws from the interval extended beyond
//!   the parents.
//! - [`SimulatedBinary`] — SBX: a shared spread distribution per gene pair.
//!
//! The segment-swapping operators (`SinglePoint`, `MultiPoint`, `Uniform`,
//! `HalfUniform`) are not valid for [`Permutation`](crate::Permutation)
//! genomes — use the order-preserving operators for ordering problems.
//!
//! ## Mutation
//!
//! Each built-in attaches to whatever the genome can do:
//!
//! - [`BitFlip`] — flips exactly one random bit (any
//!   [`BitGenome`](crate::BitGenome)).
//! - [`Swap`] — exchanges two distinct positions (any [`Seq`]).
//! - [`Shuffle`] — shuffles a segment covering `fraction` of the genome
//!   (any [`Seq`]).
//! - [`Inversion`] — reverses a random segment (any [`Seq`]).
//! - [`Gaussian`] — adds `N(0, sigma)` noise to every gene (genes are
//!   `f64`).
//! - [`Polynomial`] — polynomial perturbation of one gene, clamped into
//!   scalar bounds (genes are `f64`).
//! - [`Redraw`] — replaces one random gene with a fresh random value (any
//!   [`Repairable`](crate::Repairable) genome).
//!
//! ## Meta-operators
//!
//! [`MetaSelector`], [`MetaCrossover`] and [`MetaMutation`] hold several
//! operators of one kind and pick one at random per application — useful
//! for mixing exploration and exploitation:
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
//! Drawing a fresh random gene is the encoding's job, so [`Redraw`] reaches
//! it through the opt-in [`Repairable`](crate::genome::Repairable)
//! capability: genomes implementing it ([`Bits`](crate::Bits),
//! [`Permutation`](crate::Permutation)) get random-gene redraws, and the
//! encoding repairs any invariant violation on the way:
//!
//! - [`BitFlip`] works on any [`BitGenome`](crate::genome::BitGenome)
//!   (including [`Bits`](crate::Bits)); for uniform bits, redrawing a gene
//!   is exactly a bit flip.
//! - [`Swap`], [`Shuffle`], and [`Inversion`] work on any [`Seq`] genome and
//!   keep it valid by permuting existing genes — for a
//!   [`Permutation`](crate::Permutation) that preserves the permutation,
//!   which redrawing genes at random would not.
//! - [`Gaussian`] works on any [`Seq`] whose genes are `f64` (including
//!   [`Floats`](crate::Floats)); [`Polynomial`] does the same but keeps
//!   the result inside scalar bounds.
//! - [`Redraw`] works on any [`Repairable`](crate::genome::Repairable)
//!   genome: it replaces one uniformly chosen gene with a freshly drawn
//!   random value, repairing the sequence before rebuilding.
//!
//! [`Floats`](crate::Floats) deliberately does not implement the capability —
//! it stores no bounds, so any default draw range would be arbitrary;
//! implement [`Repairable`](crate::genome::Repairable) for a float genome
//! that knows its own domain instead.
//!
//! If your custom genome needs another mutation — say, one that redraws
//! genes from your own distribution — implement [`Mutator`] for it (the
//! trait is the extension point), then pass it to
//! [`Evolver::mutate`](crate::Evolver::mutate) or bundle it with the
//! built-ins via [`MetaMutation`].
//!
//! # Reference parity notes
//!
//! Ported from `PyGenAlgo`'s crossover, mutation and selection operators, with
//! two structural divergences:
//!
//! - **Operators are stateless; probabilities live on the evolver.** The
//!   reference gives every crossover and mutator its own `probability` and
//!   self-gates each application; talgene's operators are pure values, and
//!   the engine's `crossover_rate` / `mutation_rate` gate every draw
//!   instead. To gate an operator inside a composition (a meta-operator or
//!   a custom parent loop), wrap it in a stateful operator that draws its
//!   own coin.
//! - **No per-run stats dictionary.** The reference engine threads a
//!   mutable stats dict through the run (population mean / std fitness,
//!   the probabilities operators fired at); talgene generations carry the
//!   population plus best-ever and evaluation counts, and any further
//!   statistic is computed on demand from `generation.population()` — no
//!   hidden mutable state.

mod crossover;
mod mutation;
mod selection;

pub use crossover::{
    Arithmetic, Blend, Crossover, Cycle, HalfUniform, MultiPoint, OrderCross, PartialMatched,
    PositionBased, PrefixOrder, SimulatedBinary, SinglePoint, Uniform,
};
pub use mutation::{BitFlip, Gaussian, Inversion, Mutator, Polynomial, Redraw, Shuffle, Swap};
pub use selection::{
    Boltzmann, ExponentialRank, LinearRank, Neighborhood, Random, Roulette, Selector,
    StochasticUniversal, Tournament, Truncation,
};

use rand::Rng;

use crate::genome::{Genome, Seq};
use crate::individual::{Individual, Population};

/// Validates the scalar bound pair shared by the bounded real-coded
/// operators ([`Arithmetic`], [`Blend`], [`SimulatedBinary`],
/// [`Polynomial`]).
const fn validate_bounds(lower: f64, upper: f64) {
    assert!(
        lower.is_finite() && upper.is_finite() && lower < upper,
        "bounds must be finite with lower < upper"
    );
}

/// Mirrors an out-of-bounds value back into `[lower, upper]`.
///
/// Boundary handling for the bounded real-coded operators: draws that
/// fall outside the bounds are folded back in by reflection instead of
/// being clamped or rejected, so the operator's distribution extends
/// smoothly past the edges and no probability mass piles up at the
/// bounds.
///
/// The value is shifted relative to `lower` and wrapped within
/// `2 * (upper - lower)` — one full "bounce" (forth and back) cycle —
/// so values far outside the box land where repeated mirroring would
/// put them.
fn mirror_into_bounds(value: f64, lower: f64, upper: f64) -> f64 {
    let span = upper - lower;
    // `rem_euclid` keeps the remainder non-negative on both sides of
    // `lower`, so the bounce cycle works for values below the box too.
    let relative = (value - lower).rem_euclid(2.0 * span);
    if relative > span {
        // Second half of the cycle: reflecting back from `upper`.
        upper - (relative - span)
    } else {
        lower + relative
    }
}

/// Whether `a` and `b` are numerically equal: a relative slack of
/// `1e-9` of the larger magnitude, with an absolute floor of `1e-15`
/// for values near zero.
///
/// The bounded crossover operators skip gene pairs within these
/// tolerances, keeping the parents' values as-is.
fn nearly_equal(a: f64, b: f64) -> bool {
    (a - b).abs() <= (1e-9 * a.abs().max(b.abs())).max(1e-15)
}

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
            let f = *sel.select(&pop, &mut rng).objective();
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
                *x.select(&pop, &mut a).objective(),
                *y.select(&pop, &mut b).objective()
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

    #[test]
    fn mirror_into_bounds_folds_out_of_bounds_values() {
        // In-bounds values pass through untouched.
        assert_eq!(mirror_into_bounds(0.5, 0.0, 1.0), 0.5);
        assert_eq!(mirror_into_bounds(0.0, 0.0, 1.0), 0.0);
        assert_eq!(mirror_into_bounds(1.0, 0.0, 1.0), 1.0);
        // One bounce: 1.5 mirrors to 0.5, -0.5 wraps through the cycle
        // (relative 1.5 > span) to 0.5.
        assert_eq!(mirror_into_bounds(1.5, 0.0, 1.0), 0.5);
        assert_eq!(mirror_into_bounds(-0.5, 0.0, 1.0), 0.5);
        // Two bounces: 2.5 lands back at 0.5, -1.5 at 0.5.
        assert_eq!(mirror_into_bounds(2.5, 0.0, 1.0), 0.5);
        assert_eq!(mirror_into_bounds(-1.5, 0.0, 1.0), 0.5);
        // Offset box.
        assert_eq!(mirror_into_bounds(7.0, 2.0, 5.0), 3.0);
        assert_eq!(mirror_into_bounds(1.0, 2.0, 5.0), 3.0);
    }

    #[test]
    fn nearly_equal_respects_comparison_tolerances() {
        assert!(nearly_equal(1.0, 1.0));
        assert!(nearly_equal(0.0, 0.0));
        // Within the relative slack.
        assert!(nearly_equal(1.0, 1.0 + 1e-12));
        assert!(nearly_equal(1e6, 1e6 + 1e-4)); // 1e6 * 1e-9 = 1e-3 slack
        // Outside both tolerances.
        assert!(!nearly_equal(1.0, 1.0 + 1e-6));
        assert!(!nearly_equal(0.0, 1e-12)); // below the absolute floor
        assert!(!nearly_equal(1.0, -1.0));
    }

    #[test]
    #[should_panic(expected = "lower < upper")]
    fn validate_bounds_rejects_degenerate() {
        validate_bounds(1.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "lower < upper")]
    fn validate_bounds_rejects_inverted() {
        validate_bounds(2.0, -2.0);
    }
}
