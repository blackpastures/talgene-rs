//! Termination conditions: the [`StopCondition`] and
//! [`MultiObjectiveStopCondition`] traits, plus the built-in conditions.

use crate::genome::Genome;

use super::generation::{Generation, MultiObjectiveGeneration};

/// A termination condition checked after every scalar generation.
///
/// Composable: the evolver stops as soon as any condition returns `true`.
/// Implement this trait for custom stopping rules, or use
/// [`Evolver::stop_when`](crate::engine::Evolver::stop_when) with a
/// [`StopWhen`] closure.
///
/// The kind-agnostic conditions ([`MaxGenerations`], [`MaxEvaluations`],
/// [`SolutionFound`], [`StopWhen`]) also implement
/// [`MultiObjectiveStopCondition`] for multi-objective search; conditions built
/// on the scalar summary ([`FitnessTarget`], [`NoImprovement`]) are
/// scalar-only.
pub trait StopCondition<G: Genome>: Send + Sync {
    /// Whether evolution must stop after `generation`.
    fn should_stop(&self, generation: &Generation<G>) -> bool;
}

/// A termination condition checked after every multi-objective generation.
///
/// The [`MultiObjectiveGeneration`] counterpart of [`StopCondition`]: composable
/// in the same way, checked by the multi-objective engines
/// ([`MultiObjectiveEvolver`](crate::engine::MultiObjectiveEvolver),
/// [`MultiObjectiveIslands`](crate::engine::MultiObjectiveIslands)). The
/// kind-agnostic conditions ([`MaxGenerations`], [`MaxEvaluations`],
/// [`SolutionFound`], [`StopWhen`]) implement both traits; conditions
/// built on the scalar summary ([`FitnessTarget`], [`NoImprovement`]) do
/// not.
pub trait MultiObjectiveStopCondition<G: Genome>: Send + Sync {
    /// Whether evolution must stop after `generation`.
    fn should_stop(&self, generation: &MultiObjectiveGeneration<G>) -> bool;
}

/// Stop after `max` generations (including the starting population).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaxGenerations {
    max: usize,
}

impl MaxGenerations {
    /// Stop after at most `max` generations.
    ///
    /// # Panics
    ///
    /// Panics if `max < 1`.
    #[must_use]
    pub const fn new(max: usize) -> Self {
        assert!(max >= 1, "max generations must be at least 1");
        Self { max }
    }

    /// The generation budget.
    #[must_use]
    pub const fn max(&self) -> usize {
        self.max
    }
}

impl<G: Genome> StopCondition<G> for MaxGenerations {
    fn should_stop(&self, generation: &Generation<G>) -> bool {
        generation.index() + 1 >= self.max
    }
}

impl<G: Genome> MultiObjectiveStopCondition<G> for MaxGenerations {
    fn should_stop(&self, generation: &MultiObjectiveGeneration<G>) -> bool {
        generation.index() + 1 >= self.max
    }
}

/// Stop once the population's best fitness reaches `target`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitnessTarget {
    target: f64,
}

impl FitnessTarget {
    /// Stop when `best_fitness >= target`.
    #[must_use]
    pub const fn new(target: f64) -> Self {
        Self { target }
    }

    /// The fitness target.
    #[must_use]
    pub const fn target(&self) -> f64 {
        self.target
    }
}

impl<G: Genome> StopCondition<G> for FitnessTarget {
    fn should_stop(&self, generation: &Generation<G>) -> bool {
        generation.best_fitness() >= self.target
    }
}

/// Stop after `limit` consecutive generations without improvement
/// (stagnation / early stopping).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoImprovement {
    limit: usize,
}

impl NoImprovement {
    /// Stop after `limit` generations without improving the best-ever
    /// fitness.
    ///
    /// # Panics
    ///
    /// Panics if `limit < 1`.
    #[must_use]
    pub const fn new(limit: usize) -> Self {
        assert!(limit >= 1, "stagnation limit must be at least 1");
        Self { limit }
    }

    /// The stagnation budget.
    #[must_use]
    pub const fn limit(&self) -> usize {
        self.limit
    }
}

impl<G: Genome> StopCondition<G> for NoImprovement {
    fn should_stop(&self, generation: &Generation<G>) -> bool {
        generation.stagnation() >= self.limit
    }
}

/// Stop once the engine has spent `max` fitness evaluations (see
/// [`Generation::evaluations`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaxEvaluations {
    max: usize,
}

impl MaxEvaluations {
    /// Stop after at most `max` fitness evaluations.
    ///
    /// # Panics
    ///
    /// Panics if `max < 1`.
    #[must_use]
    pub const fn new(max: usize) -> Self {
        assert!(max >= 1, "evaluation budget must be at least 1");
        Self { max }
    }

    /// The evaluation budget.
    #[must_use]
    pub const fn max(&self) -> usize {
        self.max
    }
}

impl<G: Genome> StopCondition<G> for MaxEvaluations {
    fn should_stop(&self, generation: &Generation<G>) -> bool {
        generation.evaluations() >= self.max
    }
}

impl<G: Genome> MultiObjectiveStopCondition<G> for MaxEvaluations {
    fn should_stop(&self, generation: &MultiObjectiveGeneration<G>) -> bool {
        generation.evaluations() >= self.max
    }
}

/// Stop as soon as a solution is found (see
/// [`Evolver::solution_when`](crate::engine::Evolver::solution_when)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolutionFound;

impl<G: Genome> StopCondition<G> for SolutionFound {
    fn should_stop(&self, generation: &Generation<G>) -> bool {
        generation.has_solution()
    }
}

impl<G: Genome> MultiObjectiveStopCondition<G> for SolutionFound {
    fn should_stop(&self, generation: &MultiObjectiveGeneration<G>) -> bool {
        generation.has_solution()
    }
}

/// Stop based on an arbitrary predicate over the generation.
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let rng = StdRng::seed_from_u64(0);
/// let fitness = |g: &Bits| g.count_ones() as f64;
/// let mut evolver = Evolver::random(32, |rng| Bits::random(16, rng), fitness, rng)
///     .stop_when(StopWhen::new(|generation: &Generation<Bits>| generation.best_fitness() >= 10.0));
/// assert!(evolver.next().is_some());
/// ```
#[derive(Debug)]
pub struct StopWhen<F> {
    pred: F,
}

impl<F> StopWhen<F> {
    /// Create a condition from a predicate over generations.
    #[must_use]
    pub const fn new(pred: F) -> Self {
        Self { pred }
    }
}

impl<G: Genome, F> StopCondition<G> for StopWhen<F>
where
    F: Fn(&Generation<G>) -> bool + Send + Sync,
{
    fn should_stop(&self, generation: &Generation<G>) -> bool {
        (self.pred)(generation)
    }
}

impl<G: Genome, F> MultiObjectiveStopCondition<G> for StopWhen<F>
where
    F: Fn(&MultiObjectiveGeneration<G>) -> bool + Send + Sync,
{
    fn should_stop(&self, generation: &MultiObjectiveGeneration<G>) -> bool {
        (self.pred)(generation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "at least 1")]
    fn max_generations_zero_panics() {
        let _ = MaxGenerations::new(0);
    }

    #[test]
    #[should_panic(expected = "at least 1")]
    fn stagnation_zero_panics() {
        let _ = NoImprovement::new(0);
    }

    #[test]
    #[should_panic(expected = "at least 1")]
    fn max_evaluations_zero_panics() {
        let _ = MaxEvaluations::new(0);
    }
}
