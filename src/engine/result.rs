//! Run outcomes: [`RunResult`] for scalar runs and [`MultiObjectiveRunResult`]
//! for multi-objective runs, produced by the engines' `run` methods.

use std::time::Duration;

use crate::genome::Genome;
use crate::individual::Individual;

use super::generation::{Generation, MultiObjectiveGeneration};

/// The outcome of a completed scalar run
/// ([`Evolver::run`](crate::engine::Evolver::run)).
///
/// Carries the last generation, the best individual ever seen
/// ([`best`](Self::best)), the generation count, the objective evaluations
/// spent and the wall-clock duration. Multi-objective runs yield
/// [`MultiObjectiveRunResult`]s instead.
#[derive(Clone, Debug)]
pub struct RunResult<G: Genome> {
    generation: Generation<G>,
    best: Individual<G, f64>,
    generations_run: usize,
    evaluations: usize,
    elapsed: Duration,
}

impl<G: Genome> RunResult<G> {
    /// Crate-internal constructor for engines that report a best individual
    /// (scalar evolution, island model, steady state).
    pub(crate) fn new(
        generation: Generation<G>,
        best: Individual<G, f64>,
        generations_run: usize,
        evaluations: usize,
        elapsed: Duration,
    ) -> Self {
        Self {
            generation,
            best,
            generations_run,
            evaluations,
            elapsed,
        }
    }

    /// The last generation produced.
    #[must_use]
    pub const fn generation(&self) -> &Generation<G> {
        &self.generation
    }

    /// Consume the result, returning the last generation.
    #[must_use]
    pub fn into_generation(self) -> Generation<G> {
        self.generation
    }

    /// Number of generations produced (including the starting population).
    #[must_use]
    pub const fn generations_run(&self) -> usize {
        self.generations_run
    }

    /// Objective evaluations the run spent (offspring only; see
    /// [`Generation::evaluations`]).
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Wall-clock time the run took.
    #[must_use]
    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }

    /// The best individual found across the whole run.
    #[must_use]
    pub fn best(&self) -> &Individual<G, f64> {
        &self.best
    }

    /// Consume the result, returning the best individual.
    #[must_use]
    pub fn into_best(self) -> Individual<G, f64> {
        self.best
    }
}

/// The outcome of a completed multi-objective run
/// ([`MultiObjectiveEvolver::run`](crate::engine::MultiObjectiveEvolver::run),
/// [`MultiObjectiveIslands::run`](crate::engine::MultiObjectiveIslands::run)).
///
/// Carries the last generation, the final Pareto front
/// ([`front`](Self::front)), the generation count, the objective
/// evaluations spent and the wall-clock duration. Scalar runs yield
/// [`RunResult`]s instead.
#[derive(Clone, Debug)]
pub struct MultiObjectiveRunResult<G: Genome> {
    generation: MultiObjectiveGeneration<G>,
    front: Vec<Individual<G, Vec<f64>>>,
    generations_run: usize,
    evaluations: usize,
    elapsed: Duration,
}

impl<G: Genome> MultiObjectiveRunResult<G> {
    /// Crate-internal constructor for front-reporting engines
    /// (multi-objective evolution, the vector island model): no best
    /// individual, the front carries the run's result.
    pub(crate) fn new(
        generation: MultiObjectiveGeneration<G>,
        front: Vec<Individual<G, Vec<f64>>>,
        generations_run: usize,
        evaluations: usize,
        elapsed: Duration,
    ) -> Self {
        Self {
            generation,
            front,
            generations_run,
            evaluations,
            elapsed,
        }
    }

    /// The last generation produced.
    #[must_use]
    pub const fn generation(&self) -> &MultiObjectiveGeneration<G> {
        &self.generation
    }

    /// Consume the result, returning the last generation.
    #[must_use]
    pub fn into_generation(self) -> MultiObjectiveGeneration<G> {
        self.generation
    }

    /// Number of generations produced (including the starting population).
    #[must_use]
    pub const fn generations_run(&self) -> usize {
        self.generations_run
    }

    /// Objective evaluations the run spent (offspring only; see
    /// [`MultiObjectiveGeneration::evaluations`]).
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Wall-clock time the run took.
    #[must_use]
    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }

    /// The final Pareto front: the non-dominated individuals found.
    #[must_use]
    pub fn front(&self) -> &[Individual<G, Vec<f64>>] {
        &self.front
    }

    /// Consume the result, returning the final Pareto front.
    #[must_use]
    pub fn into_front(self) -> Vec<Individual<G, Vec<f64>>> {
        self.front
    }
}
