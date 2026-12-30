//! Evolution operators: selection, crossover, mutation, survival, and
//! meta-operators.
//!
//! All operators are plain values implementing small traits
//! ([`Selector`], [`Crossover`], [`Mutator`], [`Survival`]), so they are
//! interchangeable and freely composable. The [`Evolver`](crate::Evolver)
//! accepts any combination; the meta-operators below bundle several
//! operators of one kind behind a single random choice.
//!
//! # Built-in operators
//!
//! ## Selection
//!
//! - [`Random`]: uniform random pick.
//! - [`Tournament`]: `size` random contenders, the fittest wins, sampled
//!   without replacement; the evolver's default (size 2).
//! - [`Roulette`]: fitness-proportionate wheel; weights are shifted
//!   positive automatically.
//! - [`Truncation`]: uniform pick among the `k` fittest individuals.
//! - [`LinearRank`]: probability linear in fitness rank, robust to
//!   fitness scaling.
//! - [`ExponentialRank`]: rank probability decaying as `c_base^rank`,
//!   scale-free, tunable selective pressure.
//! - [`StochasticUniversal`]: one-pointer stochastic universal sampling.
//! - [`Boltzmann`]: temperature-controlled weighting; a low temperature
//!   concentrates on the fittest.
//! - [`Neighborhood`]: fittest among the geometric nearest neighbours in
//!   scaled gene space, for local exploitation and cluster diversity.
//!
//! Two built-ins rank vector objectives (`Vec<f64>`) by dominance
//! instead of a scalar fitness:
//!
//! - [`ParetoTournament`]: `size` random contenders, a random one of
//!   those on the contestants' Pareto front.
//! - [`FrontSelector`]: uniform pick among the population's Pareto front.
//!
//! ## Crossover
//!
//! The segment operators work on any [`Seq`](crate::genome::Seq) genome:
//!
//! - [`SinglePoint`]: swap the parents' tails after a random pivot.
//! - [`MultiPoint`]: alternate segments at several cut points.
//! - [`Uniform`]: each gene drawn from either parent, 50/50.
//! - [`HalfUniform`]: swap exactly half of the differing positions.
//!
//! Order-preserving operators, for [`Permutation`](crate::Permutation)
//! genomes:
//!
//! - [`OrderCross`]: order crossover (OX1).
//! - [`PartialMatched`]: partially mapped crossover (PMX).
//! - [`Cycle`]: cycle crossover (CX); preserves positional information.
//! - [`PositionBased`]: keep `count` positions, refill in parent order.
//! - [`PrefixOrder`]: prefix-order crossover (POX/DPX).
//!
//! Real-coded operators, for genomes whose genes are `f64`:
//!
//! - [`Arithmetic`]: convex combination of the parents' genes.
//! - [`Blend`]: BLX-α, uniform draws from the interval extended beyond
//!   the parents.
//! - [`SimulatedBinary`]: SBX, a shared spread distribution per gene pair.
//!
//! The segment-swapping operators (`SinglePoint`, `MultiPoint`, `Uniform`,
//! `HalfUniform`) are not valid for [`Permutation`](crate::Permutation)
//! genomes; use the order-preserving operators for ordering problems.
//!
//! ## Mutation
//!
//! Each built-in attaches to whatever the genome can do:
//!
//! - [`BitFlip`]: flips exactly one random bit (any
//!   [`BitGenome`](crate::BitGenome)).
//! - [`Swap`]: exchanges two distinct positions (any [`Seq`](crate::genome::Seq)).
//! - [`Shuffle`]: shuffles a segment covering `fraction` of the genome
//!   (any [`Seq`](crate::genome::Seq)).
//! - [`Inversion`]: reverses a random segment (any [`Seq`](crate::genome::Seq)).
//! - [`Gaussian`]: adds `N(0, sigma)` noise to every gene (genes are
//!   `f64`).
//! - [`Polynomial`]: polynomial perturbation of one gene, clamped into
//!   scalar bounds (genes are `f64`).
//! - [`Redraw`]: replaces one random gene with a fresh random value (any
//!   [`Repairable`](crate::Repairable) genome).
//!
//! ## Survival
//!
//! Survival decides how the next generation is formed from the parents and
//! the offspring:
//!
//! - [`FitnessSurvival`]: keep the `elite_count` fittest parents unchanged,
//!   then add the offspring (scalar objectives).
//! - [`ParetoSurvival`]: preserve the
//!   Pareto front of parents and offspring (vector objectives).
//!
//! ## Meta-operators
//!
//! [`MetaSelector`], [`MetaCrossover`] and [`MetaMutation`] hold several
//! operators of one kind and pick one at random per application, useful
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
//! floats, so each built-in mutator attaches to whatever the genome can
//! do: [`BitFlip`] to bits, [`Swap`], [`Shuffle`], and [`Inversion`] to
//! any [`Seq`](crate::genome::Seq), [`Gaussian`] and [`Polynomial`] to `f64` genes, and
//! [`Redraw`] to genomes implementing the opt-in
//! [`Repairable`](crate::genome::Repairable) capability, since drawing a
//! fresh random gene is the encoding's job.
//! [`Floats`](crate::Floats) deliberately does not implement that
//! capability: it stores no bounds, so any default draw range would be
//! arbitrary; implement [`Repairable`](crate::genome::Repairable) for a
//! float genome that knows its own domain instead. For a custom
//! mutation, implement [`Mutator`] for your genome and pass it to
//! [`Evolver::mutate`](crate::Evolver::mutate) or bundle it with the
//! built-ins via [`MetaMutation`].
//!
//! # Design notes
//!
//! Operators are stateless: probabilities live on the evolver, not on
//! the operators. Every crossover, mutator and selector is a pure value
//! that never gates itself; the engine's `crossover_rate` and
//! `mutation_rate` gate every draw instead. To gate an operator inside a
//! composition (a meta-operator or a custom parent loop), wrap it in a
//! stateful operator that draws its own coin.
//!
//! There is no hidden run state. Generations carry the population plus
//! best-ever and evaluation counts; any further statistic (population
//! mean or std fitness, operator fire rates) is computed on demand from
//! `generation.population()` rather than threaded through the run.
//!
//! The mutator capabilities keep genomes valid by construction:
//! [`Swap`], [`Shuffle`], and [`Inversion`] permute existing genes,
//! which preserves a permutation in a way that redrawing genes at random
//! would not, and for uniform bits a [`Redraw`] is exactly a [`BitFlip`].

mod crossover;
mod meta;
mod mutation;
mod selection;
mod survival;

pub use crossover::{
    Arithmetic, Blend, Crossover, Cycle, HalfUniform, MultiPoint, OrderCross, PartialMatched,
    PositionBased, PrefixOrder, SimulatedBinary, SinglePoint, Uniform,
};
pub use meta::{MetaCrossover, MetaMutation, MetaSelector};
pub use mutation::{BitFlip, Gaussian, Inversion, Mutator, Polynomial, Redraw, Shuffle, Swap};
pub use selection::{
    Boltzmann, ExponentialRank, FrontSelector, LinearRank, Neighborhood, ParetoTournament, Random,
    Roulette, Selector, StochasticUniversal, Tournament, Truncation,
};
pub use survival::{FitnessSurvival, ParetoSurvival, Survival};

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
/// `2 * (upper - lower)`, one full "bounce" (forth and back) cycle, so
/// values far outside the box land where repeated mirroring would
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

#[cfg(test)]
mod tests {
    // Tests use fixed seeds and exactly representable fitness values, so
    // strict float comparisons are intentional.
    #![allow(clippy::float_cmp)]

    use super::*;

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
