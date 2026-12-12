//! Scalarization helpers: fold several objectives — or an objective plus
//! constraint penalties — into the single `fitness` a [`Evolver`](crate::Evolver)
//! maximizes.
//!
//! Scalarization is one way to handle *multi-objective* problems: combine the
//! criteria up front into a single fitness and run an ordinary single-objective
//! [`Evolver`](crate::Evolver). When the objectives genuinely conflict and you
//! want the whole trade-off surface instead of one compromise, reach for the
//! native Pareto machinery in [`crate::multiobjective`] instead. Two standard
//! scalarization combinations are provided:
//!
//! - [`weighted_sum`] — a weighted linear combination of several objectives.
//! - [`penalize`] — subtracts a weight times a violation score from an
//!   objective, turning a constraint into part of the fitness landscape.
//!
//! Both return a plain `Fn(&G) -> f64` closure, so the result drops straight
//! into [`Evolver::random`](crate::Evolver::random) or [`Evolver::new`](crate::Evolver::new).
//!
//! # Weighted sum
//!
//! ```
//! use talgene::prelude::*;
//! use talgene::scalarize::weighted_sum;
//!
//! // Two objectives over a bitset: reward set bits, reward the complement too
//! // (here just to illustrate the arithmetic; real objectives trade off).
//! let ones = |g: &Bits| g.count_ones() as f64;
//! let zeros = |g: &Bits| g.len() as f64 - g.count_ones() as f64;
//! let objectives: Vec<&dyn Fn(&Bits) -> f64> = vec![&ones, &zeros];
//!
//! let fitness = weighted_sum(&objectives, &[1.0, 0.5]);
//! let g = Bits::from_bools(&[true, false, true, false]); // 2 ones, 2 zeros
//! // 1.0 * 2 + 0.5 * 2 = 3.0
//! assert!((fitness(&g) - 3.0).abs() < 1e-12);
//! ```
//!
//! # Penalty method
//!
//! ```
//! use talgene::prelude::*;
//! use talgene::scalarize::penalize;
//!
//! // Maximize the sum, but each negative gene costs 2.0.
//! let objective = |g: &Floats| g.genes().iter().sum::<f64>();
//! let violation = |g: &Floats| g.genes().iter().filter(|&&x| x < 0.0).count() as f64;
//! let fitness = penalize(objective, violation, 2.0);
//!
//! let g = Floats::new(vec![1.0, -1.0, 2.0]); // sum = 2.0, one violation
//! // 2.0 - 2.0 * 1 = 0.0
//! assert!((fitness(&g) - 0.0).abs() < 1e-12);
//! ```

use std::fmt;

/// Combine several objectives into one fitness with a weighted sum.
///
/// The returned closure evaluates
/// `fitness(g) = Σᵢ weights[i] · objectives[i](g)`. Objectives follow
/// talgene's *maximize* convention: a larger objective value should mean a
/// better genome. To fold in a *minimization* objective, negate it first (see
/// [`minimize`](crate::minimize)) or give its weight a sign that reflects the
/// trade-off.
///
/// `objectives` and `weights` are paired by index, so they must have the same
/// (non-zero) length. Weights may be any finite values; positive weights
/// emphasise maximizing that objective.
///
/// # Panics
///
/// Panics if `objectives` is empty, if the two slices differ in length, or if
/// any weight is not finite.
///
/// The returned closure copies the objective references (and the weights) out
/// of the slices, so it only depends on the `dyn Fn` objects themselves living
/// long enough — not on the input slices.
pub fn weighted_sum<'a, G>(
    objectives: &[&'a dyn Fn(&G) -> f64],
    weights: &[f64],
) -> impl Fn(&G) -> f64 + 'a {
    assert!(
        !objectives.is_empty(),
        "weighted sum needs at least one objective"
    );
    assert_eq!(
        objectives.len(),
        weights.len(),
        "one weight per objective is required"
    );
    assert!(
        weights.iter().all(|w| w.is_finite()),
        "weights must be finite"
    );

    let objectives: Vec<&'a dyn Fn(&G) -> f64> = objectives.to_vec();
    let weights: Vec<f64> = weights.to_vec();
    move |g: &G| {
        objectives
            .iter()
            .zip(weights.iter())
            .map(|(objective, weight)| weight * objective(g))
            .sum()
    }
}

/// Turn a constraint into part of the fitness by penalizing violations.
///
/// The returned closure evaluates
/// `fitness(g) = objective(g) - weight · violation(g)`, where `violation(g)`
/// is expected to return `0.0` for feasible genomes and a positive amount for
/// infeasible ones (the helper does not clamp — the violation function owns
/// that convention). `weight` controls how heavily violations are punished:
/// large weights push the search hard toward feasibility, small weights let
/// the objective dominate.
///
/// Both functions follow talgene's *maximize* convention for the objective;
/// the violation term is always subtracted.
///
/// # Panics
///
/// Panics if `weight` is negative or not finite.
pub fn penalize<G>(
    objective: impl Fn(&G) -> f64,
    violation: impl Fn(&G) -> f64,
    weight: f64,
) -> impl Fn(&G) -> f64 {
    assert!(
        weight.is_finite() && weight >= 0.0,
        "penalty weight must be finite and non-negative"
    );

    move |g: &G| objective(g) - weight * violation(g)
}

/// A boxed objective function owned by a [`WeightedSum`].
type BoxedObjective<G> = Box<dyn Fn(&G) -> f64>;

/// A [`weighted_sum`] under construction, for chaining objectives.
///
/// ```
/// use talgene::prelude::*;
/// use talgene::scalarize::WeightedSum;
///
/// let distance = |g: &Floats| g.genes()[0].abs();
/// let smoothness = |g: &Floats| (g.genes()[1] - g.genes()[0]).abs();
///
/// let fitness = WeightedSum::new()
///     .add(0.7, distance)
///     .add(0.3, smoothness)
///     .build();
///
/// let g = Floats::new(vec![1.0, 2.0]);
/// // 0.7 * 1.0 + 0.3 * 1.0 = 1.0
/// assert!((fitness(&g) - 1.0).abs() < 1e-12);
/// ```
pub struct WeightedSum<G> {
    objectives: Vec<BoxedObjective<G>>,
    weights: Vec<f64>,
}

impl<G> WeightedSum<G> {
    /// An empty accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            objectives: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// Add an objective with the given weight.
    ///
    /// The objective is boxed, so it must be `'static` (own its captures).
    /// For objectives that borrow, use the [`weighted_sum`] free function
    /// instead.
    ///
    /// # Panics
    ///
    /// Panics if `weight` is not finite.
    #[must_use]
    pub fn add(mut self, weight: f64, objective: impl Fn(&G) -> f64 + 'static) -> Self {
        assert!(weight.is_finite(), "weights must be finite");
        self.objectives.push(Box::new(objective));
        self.weights.push(weight);
        self
    }

    /// Combine the accumulated objectives into a single fitness closure.
    ///
    /// # Panics
    ///
    /// Panics if no objective was added.
    pub fn build(self) -> impl Fn(&G) -> f64 {
        assert!(
            !self.objectives.is_empty(),
            "weighted sum needs at least one objective"
        );
        let objectives = self.objectives;
        let weights = self.weights;
        move |g: &G| {
            objectives
                .iter()
                .zip(&weights)
                .map(|(objective, weight)| weight * objective(g))
                .sum()
        }
    }
}

impl<G> Default for WeightedSum<G> {
    fn default() -> Self {
        Self::new()
    }
}

impl<G> fmt::Debug for WeightedSum<G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightedSum")
            .field("objectives", &self.objectives.len())
            .field("weights", &self.weights)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    // Scalarization arithmetic uses exactly representable values, so strict
    // float comparison is intentional; genome lengths are far below 2^53.
    #![allow(clippy::float_cmp, clippy::cast_precision_loss)]

    use super::*;
    use crate::encoding::{Bits, Floats};
    use crate::genome::Seq;

    #[test]
    fn weighted_sum_combines_by_index() {
        let a = |g: &Bits| g.count_ones() as f64;
        let b = |g: &Bits| g.len() as f64 - g.count_ones() as f64;
        let objectives: Vec<&dyn Fn(&Bits) -> f64> = vec![&a, &b];
        let fitness = weighted_sum(&objectives, &[1.0, 0.5]);
        let g = Bits::from_bools(&[true, false, true, false]); // 2 ones, 2 zeros
        assert_eq!(fitness(&g), 3.0);
    }

    #[test]
    fn weighted_sum_single_objective_is_scaled() {
        let a = |g: &Bits| g.count_ones() as f64;
        let objectives: Vec<&dyn Fn(&Bits) -> f64> = vec![&a];
        let fitness = weighted_sum(&objectives, &[2.5]);
        let g = Bits::from_bools(&[true, true, false]);
        assert_eq!(fitness(&g), 5.0);
    }

    #[test]
    fn weighted_sum_allows_negative_weights() {
        // A negative weight turns "maximize this" into "minimize this".
        let a = |g: &Bits| g.count_ones() as f64;
        let objectives: Vec<&dyn Fn(&Bits) -> f64> = vec![&a];
        let fitness = weighted_sum(&objectives, &[-1.0]);
        let g = Bits::from_bools(&[true, true, true]);
        assert_eq!(fitness(&g), -3.0);
    }

    #[test]
    #[should_panic(expected = "at least one objective")]
    fn empty_objectives_panic() {
        let objectives: Vec<&dyn Fn(&Bits) -> f64> = vec![];
        let _ = weighted_sum(&objectives, &[]);
    }

    #[test]
    #[should_panic(expected = "one weight per objective")]
    fn mismatched_lengths_panic() {
        let a = |g: &Bits| g.count_ones() as f64;
        let objectives: Vec<&dyn Fn(&Bits) -> f64> = vec![&a, &a];
        let _ = weighted_sum(&objectives, &[1.0]);
    }

    #[test]
    #[should_panic(expected = "weights must be finite")]
    fn non_finite_weight_panics() {
        let a = |g: &Bits| g.count_ones() as f64;
        let objectives: Vec<&dyn Fn(&Bits) -> f64> = vec![&a];
        let _ = weighted_sum(&objectives, &[f64::NAN]);
    }

    #[test]
    fn penalize_subtracts_violations() {
        let objective = |g: &Floats| g.genes().iter().sum::<f64>();
        let violation = |g: &Floats| g.genes().iter().filter(|&&x| x < 0.0).count() as f64;
        let fitness = penalize(objective, violation, 2.0);
        let g = Floats::new(vec![1.0, -1.0, 2.0]); // sum 2.0, one violation
        assert_eq!(fitness(&g), 0.0);
    }

    #[test]
    fn penalize_leaves_feasible_genomes_alone() {
        let objective = |g: &Floats| g.genes().iter().sum::<f64>();
        let violation = |g: &Floats| g.genes().iter().filter(|&&x| x < 0.0).count() as f64;
        let fitness = penalize(objective, violation, 5.0);
        let g = Floats::new(vec![1.0, 2.0, 3.0]); // feasible: violation 0
        assert_eq!(fitness(&g), 6.0);
    }

    #[test]
    #[should_panic(expected = "finite and non-negative")]
    fn negative_penalty_weight_panics() {
        let objective = |g: &Floats| g.genes().iter().sum::<f64>();
        let violation = |_g: &Floats| 0.0;
        let _ = penalize(objective, violation, -1.0);
    }

    #[test]
    fn weighted_sum_builder_chains() {
        let distance = |g: &Floats| g.genes()[0].abs();
        let smoothness = |g: &Floats| (g.genes()[1] - g.genes()[0]).abs();
        let fitness = WeightedSum::new()
            .add(0.7, distance)
            .add(0.3, smoothness)
            .build();
        let g = Floats::new(vec![1.0, 2.0]);
        assert_eq!(fitness(&g), 1.0);
    }

    #[test]
    #[should_panic(expected = "at least one objective")]
    fn empty_builder_panics() {
        let _ = WeightedSum::<Floats>::new().build();
    }

    #[test]
    #[should_panic(expected = "weights must be finite")]
    fn builder_non_finite_weight_panics() {
        let _ = WeightedSum::<Floats>::new().add(f64::NAN, |g: &Floats| g.len() as f64);
    }

    #[test]
    fn builder_default_matches_new() {
        let a = |g: &Floats| g.len() as f64;
        let from_default = WeightedSum::<Floats>::default().add(1.0, a).build();
        let g = Floats::new(vec![0.0; 3]);
        assert_eq!(from_default(&g), 3.0);
    }

    #[test]
    fn builder_debug_shows_counts() {
        let a = |g: &Floats| g.len() as f64;
        let sum = WeightedSum::new().add(1.0, a);
        let rendered = format!("{sum:?}");
        assert!(rendered.contains("WeightedSum"));
    }
}
