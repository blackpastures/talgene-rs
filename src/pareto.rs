//! Pareto dominance and front utilities over objective vectors.
//!
//! Every function follows the maximization convention: a larger objective
//! value is better, the same convention as the scalar
//! [`Evolver`](crate::engine::Evolver). Negate minimization objectives per
//! component with [`minimize`](crate::minimize::minimize).
//!
//! The utilities rank the vector-objective search of
//! [`MultiObjectiveEvolver`](crate::engine::MultiObjectiveEvolver) and the
//! Pareto operators: [`ParetoTournament`](crate::operators::ParetoTournament),
//! [`FrontSelector`](crate::operators::FrontSelector) and
//! [`ParetoSurvival`](crate::operators::ParetoSurvival).

use crate::genome::Genome;
use crate::individual::{Individual, Population};

/// Whether `a` dominates `b` under the maximization convention: `a` is at
/// least as good as `b` on every objective and strictly better on at
/// least one.
///
/// Vectors of different lengths never dominate (the comparison is undefined).
///
/// ```
/// use talgene::pareto::dominates;
///
/// assert!(dominates(&[3.0, 2.0], &[2.0, 1.0])); // better on both
/// assert!(dominates(&[2.0, 2.0], &[2.0, 1.0])); // equal + better
/// assert!(!dominates(&[1.0, 1.0], &[1.0, 1.0])); // identical never dominates
/// assert!(!dominates(&[3.0, 1.0], &[1.0, 3.0])); // conflicting objectives
/// ```
#[must_use]
pub fn dominates(a: &[f64], b: &[f64]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    // Single pass with early exit: one comparison per objective instead
    // of two. The negated `>=` is deliberate: it folds the `all(x >= y)`
    // test in NaN-inclusive, because NaN fails `>=` just as it fails
    // the original two-pass form. Rewriting it as `x < y` plus explicit
    // NaN checks would cost extra comparisons for no clarity.
    let mut strictly = false;
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    for (&x, &y) in a.iter().zip(b) {
        if !(x >= y) {
            return false;
        }
        strictly |= x > y;
    }
    strictly
}

/// Indices of the non-dominated points (the Pareto front), in ascending
/// order, under the maximization convention of [`dominates`].
///
/// A finite, non-empty set always has at least one non-dominated point, so the
/// result is never empty. Points with identical objectives do not dominate each
/// other, so duplicates all appear on the front.
///
/// NaN caveat: NaN never compares `>=`/`>`, so an objective vector carrying NaN
/// is dominated by nothing and always lands on the front. Avoid NaN
/// objectives (e.g. repair or penalize them in the fitness function).
///
/// ```
/// use talgene::pareto::pareto_front_indices;
///
/// let objectives = vec![vec![3.0, 1.0], vec![2.0, 2.0], vec![1.0, 1.0]];
/// assert_eq!(pareto_front_indices(&objectives), vec![0, 1]);
/// ```
#[must_use]
pub fn pareto_front_indices(objectives: &[Vec<f64>]) -> Vec<usize> {
    let n = objectives.len();
    let mut front = Vec::with_capacity(n);
    for i in 0..n {
        // `i` is on the front unless some other point dominates it.
        let dominated = (0..n).any(|j| j != i && dominates(&objectives[j], &objectives[i]));
        if !dominated {
            front.push(i);
        }
    }
    front
}

/// Same as [`pareto_front_indices`], over borrowed slices: callers whose
/// objectives already exist somewhere (population members, contestants)
/// borrow them instead of cloning every objective vector into a
/// temporary. The public function keeps its own direct loop so it does
/// not pay for the reference collection this core needs.
pub(crate) fn pareto_front_indices_refs(objectives: &[&[f64]]) -> Vec<usize> {
    let n = objectives.len();
    let mut front = Vec::with_capacity(n);
    for i in 0..n {
        let dominated = (0..n).any(|j| j != i && dominates(objectives[j], objectives[i]));
        if !dominated {
            front.push(i);
        }
    }
    front
}

/// The non-dominated points themselves (maximization convention), in the order
/// of [`pareto_front_indices`].
///
/// ```
/// use talgene::pareto::pareto_front;
///
/// let objectives = vec![vec![3.0, 1.0], vec![1.0, 1.0], vec![2.0, 2.0]];
/// assert_eq!(pareto_front(&objectives), vec![vec![3.0, 1.0], vec![2.0, 2.0]]);
/// ```
#[must_use]
pub fn pareto_front(objectives: &[Vec<f64>]) -> Vec<Vec<f64>> {
    pareto_front_indices(objectives)
        .into_iter()
        .map(|i| objectives[i].clone())
        .collect()
}

/// Indices of the individuals on the Pareto front of a vector-objective
/// population (maximization convention), in ascending order.
///
/// ```
/// use talgene::pareto::pareto_front_of;
/// use talgene::prelude::*;
///
/// let pop: Population<Bits, Vec<f64>> = Population::new(vec![
///     Individual::new(Bits::new(1), vec![3.0, 1.0]),
///     Individual::new(Bits::new(2), vec![2.0, 2.0]),
///     Individual::new(Bits::new(3), vec![1.0, 1.0]),
/// ]);
/// assert_eq!(pareto_front_of(&pop), vec![0, 1]);
/// ```
#[must_use]
pub fn pareto_front_of<G: Genome>(population: &Population<G, Vec<f64>>) -> Vec<usize> {
    pareto_front_of_pool(population.iter())
}

/// Pareto front of an iterable of individuals (maximization convention).
/// The single extraction path shared by [`pareto_front_of`] and
/// [`ParetoSurvival`](crate::operators::ParetoSurvival).
pub(crate) fn pareto_front_of_pool<'a, G: Genome>(
    pool: impl Iterator<Item = &'a Individual<G, Vec<f64>>>,
) -> Vec<usize> {
    // Borrow the objective slices instead of cloning them: the front
    // computation only reads, and this turns n objective-vector
    // allocations into one slice-reference vector.
    let objectives: Vec<&[f64]> = pool
        .map(|individual| individual.objective().as_slice())
        .collect();
    pareto_front_indices_refs(&objectives)
}

#[cfg(test)]
mod tests {
    // Tests use exactly representable values, so strict float comparisons
    // are intentional.
    #![allow(clippy::float_cmp, clippy::cast_precision_loss)]

    use super::*;
    use crate::encoding::Bits;

    /// A population whose Pareto front is indices 0, 1, 2 (mutually
    /// non-dominated); indices 3 and 4 are dominated by all three.
    fn mixed_pop() -> Population<Bits, Vec<f64>> {
        Population::new(vec![
            Individual::new(
                Bits::from_bools(&[true, false, false, false]),
                vec![3.0, 1.0],
            ),
            Individual::new(
                Bits::from_bools(&[true, true, false, false]),
                vec![2.0, 2.0],
            ),
            Individual::new(Bits::from_bools(&[true, true, true, false]), vec![1.0, 3.0]),
            Individual::new(
                Bits::from_bools(&[false, false, false, false]),
                vec![1.0, 1.0],
            ),
            Individual::new(Bits::new(0), vec![0.5, 0.5]),
        ])
    }

    #[test]
    fn dominance_basics() {
        // Strictly better on every objective.
        assert!(dominates(&[3.0, 2.0], &[2.0, 1.0]));
        // The reverse is false.
        assert!(!dominates(&[2.0, 1.0], &[3.0, 2.0]));
        // Equal on one, better on the other: still dominates.
        assert!(dominates(&[2.0, 2.0], &[2.0, 1.0]));
        // Identical points never dominate (irreflexive).
        assert!(!dominates(&[1.0, 1.0], &[1.0, 1.0]));
        // Conflicting objectives: neither dominates.
        assert!(!dominates(&[3.0, 1.0], &[1.0, 3.0]));
        assert!(!dominates(&[1.0, 3.0], &[3.0, 1.0]));
        // Mismatched lengths never dominate.
        assert!(!dominates(&[1.0], &[1.0, 1.0]));
    }

    #[test]
    fn pareto_front_indices_finds_non_dominated() {
        let objectives = vec![
            vec![3.0, 1.0], // 0: front
            vec![2.0, 2.0], // 1: front
            vec![1.0, 3.0], // 2: front
            vec![1.0, 1.0], // 3: dominated
            vec![0.0, 0.0], // 4: dominated
        ];
        assert_eq!(pareto_front_indices(&objectives), vec![0, 1, 2]);
    }

    #[test]
    fn pareto_front_returns_points() {
        let objectives = vec![vec![3.0, 1.0], vec![1.0, 1.0], vec![2.0, 2.0]];
        assert_eq!(
            pareto_front(&objectives),
            vec![vec![3.0, 1.0], vec![2.0, 2.0]]
        );
    }

    #[test]
    fn all_duplicates_stay_on_front() {
        let objectives = vec![vec![1.0, 1.0], vec![1.0, 1.0], vec![1.0, 1.0]];
        assert_eq!(pareto_front_indices(&objectives), vec![0, 1, 2]);
    }

    #[test]
    fn single_point_is_on_front() {
        assert_eq!(pareto_front_indices(&[vec![5.0]]), vec![0]);
    }

    #[test]
    fn pareto_front_of_population() {
        let pop = mixed_pop();
        // Front is {0,1,2}; indices 3 ([1,1]) and 4 ([0.5,0.5]) are dominated.
        assert_eq!(pareto_front_of(&pop), vec![0, 1, 2]);
    }
}
