//! Generation snapshots: [`Generation`] for scalar runs,
//! [`MultiObjectiveGeneration`] for multi-objective runs.

use std::sync::Arc;

use crate::genome::Genome;
use crate::individual::{Individual, Population};

/// A snapshot of one generation of scalar evolution.
///
/// Yielded by the [`Evolver`](crate::engine::Evolver) iterator. Carries
/// the full population plus run-level context: the best individual ever
/// seen, the stagnation counter, the number of fitness evaluations spent
/// so far and whether any individual satisfied the
/// [`solution_when`](crate::engine::Evolver::solution_when) predicate.
/// Multi-objective search yields [`MultiObjectiveGeneration`]s instead.
#[derive(Clone, Debug)]
pub struct Generation<G: Genome> {
    index: usize,
    // Shared with the engine that produced this generation: handing the
    // population over costs a refcount bump instead of a deep clone.
    // `into_population` clones only when the engine still holds its handle.
    population: Arc<Population<G, f64>>,
    best_ever: Option<Individual<G, f64>>,
    stagnation: usize,
    evaluations: usize,
    has_solution: bool,
}

impl<G: Genome> Generation<G> {
    /// Crate-internal constructor for engines that track a best-ever
    /// individual (scalar evolution, island model, steady state).
    pub(crate) fn new(
        index: usize,
        population: Arc<Population<G, f64>>,
        best_ever: Option<Individual<G, f64>>,
        stagnation: usize,
        evaluations: usize,
        has_solution: bool,
    ) -> Self {
        Self {
            index,
            population,
            best_ever,
            stagnation,
            evaluations,
            has_solution,
        }
    }

    /// Zero-based generation index (0 = starting population).
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// The population of this generation.
    #[must_use]
    pub fn population(&self) -> &Population<G, f64> {
        &self.population
    }

    /// Consume the generation, returning its population.
    ///
    /// Moves the population out when this is the only handle to it, and
    /// clones otherwise (the engine keeps its own handle while it breeds
    /// the next generation).
    #[must_use]
    pub fn into_population(self) -> Population<G, f64> {
        Arc::unwrap_or_clone(self.population)
    }

    /// Objective evaluations the engine had spent when this generation was
    /// produced (offspring only; the initial population is evaluated by the
    /// caller or by [`Evolver::random`](crate::engine::Evolver::random) and
    /// is not counted).
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Whether at least one individual of this generation satisfied the
    /// [`solution_when`](crate::engine::Evolver::solution_when) predicate.
    #[must_use]
    pub const fn has_solution(&self) -> bool {
        self.has_solution
    }

    /// The best individual seen across all generations so far.
    ///
    /// # Panics
    ///
    /// Never panics in practice: scalar engines set `best_ever` with the
    /// first generation.
    #[must_use]
    pub fn best_ever(&self) -> &Individual<G, f64> {
        self.best_ever
            .as_ref()
            .expect("best_ever is set with the first generation")
    }

    /// Number of consecutive generations without improvement of
    /// [`best_ever`](Self::best_ever). Zero right after an improvement.
    #[must_use]
    pub const fn stagnation(&self) -> usize {
        self.stagnation
    }

    /// Best fitness within this generation (higher is better).
    #[must_use]
    pub fn best_fitness(&self) -> f64 {
        self.population.best_fitness()
    }
}

/// A snapshot of one generation of multi-objective evolution.
///
/// Yielded by the [`MultiObjectiveEvolver`](crate::engine::MultiObjectiveEvolver)
/// and [`MultiObjectiveIslands`](crate::engine::MultiObjectiveIslands)
/// iterators. Carries the full population plus run-level context: the
/// indices of the individuals on the Pareto front, the number of fitness
/// evaluations spent so far and whether any individual satisfied the
/// `solution_when` predicate. Scalar search yields [`Generation`]s
/// instead.
#[derive(Clone, Debug)]
pub struct MultiObjectiveGeneration<G: Genome> {
    index: usize,
    // Shared with the engine that produced this generation: handing the
    // population over costs a refcount bump instead of a deep clone.
    // `into_population` clones only when the engine still holds its handle.
    population: Arc<Population<G, Vec<f64>>>,
    evaluations: usize,
    has_solution: bool,
    front: Vec<usize>,
}

impl<G: Genome> MultiObjectiveGeneration<G> {
    /// Crate-internal constructor for front-reporting engines
    /// (multi-objective evolution, the vector island model).
    pub(crate) fn new(
        index: usize,
        population: Arc<Population<G, Vec<f64>>>,
        front: Vec<usize>,
        evaluations: usize,
        has_solution: bool,
    ) -> Self {
        Self {
            index,
            population,
            evaluations,
            has_solution,
            front,
        }
    }

    /// Zero-based generation index (0 = starting population).
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// The population of this generation.
    #[must_use]
    pub fn population(&self) -> &Population<G, Vec<f64>> {
        &self.population
    }

    /// Consume the generation, returning its population.
    ///
    /// Moves the population out when this is the only handle to it, and
    /// clones otherwise (the engine keeps its own handle while it breeds
    /// the next generation).
    #[must_use]
    pub fn into_population(self) -> Population<G, Vec<f64>> {
        Arc::unwrap_or_clone(self.population)
    }

    /// Objective evaluations the engine had spent when this generation was
    /// produced (offspring only; the initial population is evaluated by the
    /// caller or by
    /// [`MultiObjectiveEvolver::random`](crate::engine::MultiObjectiveEvolver::random)
    /// and is not counted.
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Whether at least one individual of this generation satisfied the
    /// [`solution_when`](crate::engine::MultiObjectiveEvolver::solution_when)
    /// predicate.
    #[must_use]
    pub const fn has_solution(&self) -> bool {
        self.has_solution
    }

    /// Indices (into [`population`](Self::population)) of the individuals
    /// on the Pareto front, in ascending order.
    #[must_use]
    pub fn front(&self) -> &[usize] {
        &self.front
    }

    /// The individuals on the Pareto front, in ascending index order.
    #[must_use]
    pub fn front_individuals(&self) -> Vec<&Individual<G, Vec<f64>>> {
        self.front
            .iter()
            .map(|&idx| &self.population.individuals()[idx])
            .collect()
    }

    /// Number of individuals on the Pareto front.
    #[must_use]
    pub fn front_size(&self) -> usize {
        self.front.len()
    }
}
