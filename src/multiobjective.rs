//! Native multi-objective evolution: Pareto dominance, front utilities,
//! Pareto selectors, and the [`MultiObjectiveEvolver`] engine.
//!
//! Talgene represents several objectives with the *generalized*
//! [`Individual`]/[`Population`] types: pass a vector objective type (here
//! `Vec<f64>`) instead of the scalar default `f64`, and the same genomes,
//! crossover and mutation operators keep working — they are fitness-agnostic.
//! Ranking, on the other hand, is inherently different: instead of one scalar
//! fitness there is **Pareto dominance**. This module provides the Pareto
//! machinery and an engine that mirrors [`Evolver`](crate::evolve::Evolver).
//!
//! # Quick start
//!
//! Two *conflicting* objectives over a bitset: reward the set bits **and** the
//! zero bits. Higher is better for both, so no single genome wins outright —
//! the run converges to a *front* of trade-off solutions.
//!
//! ```
//! use talgene::multiobjective::{MultiObjectiveEvolver, ParetoTournament};
//! use talgene::prelude::*;
//! use rand::rngs::StdRng;
//! use rand::SeedableRng;
//!
//! let objectives = |g: &Bits| vec![g.count_ones() as f64, (g.len() - g.count_ones()) as f64];
//!
//! let result = MultiObjectiveEvolver::random(
//!     32,
//!     |rng| Bits::random(16, rng),
//!     objectives,
//!     StdRng::seed_from_u64(7),
//! )
//! .select(ParetoTournament::new(3))
//! .cross(SinglePoint)
//! .mutate(BitFlip)
//! .max_generations(20)
//! .run();
//!
//! // The run ends with a Pareto front of non-dominated solutions.
//! assert!(!result.front().is_empty());
//! ```
//!
//! # Pareto utilities
//!
//! [`dominates`], [`pareto_front_indices`], [`pareto_front`] and
//! [`pareto_front_of`] implement the standard *maximization* convention (an
//! objective value is better when larger — the same convention as the scalar
//! [`Evolver`](crate::evolve::Evolver), so negate minimization objectives with
//! [`minimize`](crate::minimize) per component).
//!
//! # Selectors
//!
//! [`VectorSelector`] is the multi-objective counterpart of
//! [`Selector`](crate::operators::Selector): it returns one parent ranked by
//! dominance. [`ParetoTournament`] and [`ParetoFront`] are the built-ins.
//!
//! # Reference parity notes
//!
//! Ported from `PyGenAlgo`'s `MultiObjectiveGA`, `ParetoFrontSelector`,
//! `ParetoTournamentSelector` and the Pareto helpers in `utils/utilities.py`,
//! with deliberate divergences:
//!
//! - **Selectors return one parent.** The reference `ParetoFrontSelector` is a
//!   *population-level* operator (it returns the whole next generation: every
//!   front member plus stochastically sampled extras). Talgene's selectors all
//!   return a single parent, so [`ParetoFront`] is the natural single-parent
//!   analogue: a uniform pick from the current front.
//! - **Pareto-front elitism by default.** The reference `MultiObjectiveGA`
//!   accepts all offspring each generation (`update_population` with
//!   `only_the_best = false`) — no elitism at all. Talgene instead preserves
//!   the Pareto front of parents + offspring (`pareto_elitism(true)`, the
//!   default); `pareto_elitism(false)` reproduces the reference's accept-all
//!   behaviour.
//! - **Exact dominance.** The reference compares with a relative epsilon
//!   (`rel_eps = 1e-6`) and optionally drops duplicate points. Talgene uses
//!   exact dominance with no tolerance; duplicate objective vectors never
//!   dominate each other, so all copies stay on the front.
//! - **Front truncation is uniform.** When the front exceeds the population
//!   size, the reference has no principled truncation (no crowding distance);
//!   talgene subsamples the front uniformly. There is no NSGA-II crowding.
//! - **No `RunConfig` switches.** The reference's `shuffle` / `only_the_best`
//!   / `correction` / `parallel` / `adapt_probs` knobs are not reproduced;
//!   talgene uses composable [`VectorCriterion`]s and the existing repair hook.
//! - **Any selector.** The reference engine hard-requires a Pareto selector;
//!   [`MultiObjectiveEvolver`] accepts any [`VectorSelector`] and defaults to
//!   [`ParetoTournament`] of size 2.

use std::time::{Duration, Instant};

use rand::Rng;

use crate::genome::Genome;
use crate::individual::{Individual, Population};
use crate::operators::{Crossover, Mutator};

/// Whether `a` *dominates* `b` under the maximization convention: `a` is at
/// least as good as `b` on **every** objective and strictly better on **at
/// least one**.
///
/// Vectors of different lengths never dominate (the comparison is undefined).
///
/// ```
/// use talgene::multiobjective::dominates;
///
/// assert!(dominates(&[3.0, 2.0], &[2.0, 1.0])); // better on both
/// assert!(dominates(&[2.0, 2.0], &[2.0, 1.0])); // equal + better
/// assert!(!dominates(&[1.0, 1.0], &[1.0, 1.0])); // identical never dominates
/// assert!(!dominates(&[3.0, 1.0], &[1.0, 3.0])); // conflicting objectives
/// ```
#[must_use]
pub fn dominates(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| x >= y)
        && a.iter().zip(b).any(|(x, y)| x > y)
}

/// Indices of the **non-dominated** points (the Pareto front), in ascending
/// order, under the maximization convention of [`dominates`].
///
/// A finite, non-empty set always has at least one non-dominated point, so the
/// result is never empty. Points with identical objectives do not dominate each
/// other, so duplicates all appear on the front.
///
/// ```
/// use talgene::multiobjective::pareto_front_indices;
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

/// The non-dominated points themselves (maximization convention), in the order
/// of [`pareto_front_indices`].
///
/// ```
/// use talgene::multiobjective::pareto_front;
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
/// use talgene::multiobjective::pareto_front_of;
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
    let objectives: Vec<Vec<f64>> = population
        .iter()
        .map(|individual| individual.objective().clone())
        .collect();
    pareto_front_indices(&objectives)
}

/// Chooses one parent from a population with **vector** objectives.
///
/// The multi-objective counterpart of [`Selector`](crate::operators::Selector):
/// individuals are ranked by Pareto dominance instead of a scalar fitness. The
/// RNG is a trait parameter (keeping the trait object-safe), so
/// [`MultiObjectiveEvolver`] stores selectors as
/// `Box<dyn VectorSelector<G, R> + Send + Sync>`.
pub trait VectorSelector<G: Genome, R: Rng>: std::fmt::Debug {
    /// Select one parent individual from `population`.
    fn select<'a>(
        &self,
        population: &'a Population<G, Vec<f64>>,
        rng: &mut R,
    ) -> &'a Individual<G, Vec<f64>>;
}

/// Pareto tournament selection: pick `size` random contenders, then a random
/// one of those on the *contestants'* Pareto front.
///
/// This is the multi-objective analogue of [`Tournament`](crate::operators::Tournament): larger `size`
/// increases selection pressure. A tournament of one contestant degenerates to
/// a uniform pick (a single point is always on its own front).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParetoTournament {
    size: usize,
}

impl ParetoTournament {
    /// Create a Pareto tournament selector drawing `size` contenders per pick.
    ///
    /// # Panics
    ///
    /// Panics if `size < 1`.
    #[must_use]
    pub const fn new(size: usize) -> Self {
        assert!(size >= 1, "tournament size must be at least 1");
        Self { size }
    }

    /// Number of contenders per draw.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }
}

impl<G: Genome, R: Rng> VectorSelector<G, R> for ParetoTournament {
    fn select<'a>(
        &self,
        population: &'a Population<G, Vec<f64>>,
        rng: &mut R,
    ) -> &'a Individual<G, Vec<f64>> {
        let individuals = population.individuals();
        let len = individuals.len();
        // `size` distinct contenders, clamped to the population size.
        let k = self.size.min(len);
        let contestants: Vec<usize> = rand::seq::index::sample(rng, len, k).into_vec();
        let objectives: Vec<Vec<f64>> = contestants
            .iter()
            .map(|&idx| individuals[idx].objective().clone())
            .collect();
        // Pareto front *within the contenders* (local indices `0..k`); a single
        // non-dominated point always remains, so the front is never empty.
        let front = pareto_front_indices(&objectives);
        let pick = front[rng.random_range(0..front.len())];
        &individuals[contestants[pick]]
    }
}

/// Uniform selection from the population's Pareto front.
///
/// The single-parent analogue of the reference's population-level
/// `ParetoFrontSelector`: pick uniformly among the individuals on the current
/// front. When every individual is non-dominated this is exactly uniform
/// [`Random`](crate::operators::Random) selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParetoFront;

impl<G: Genome, R: Rng> VectorSelector<G, R> for ParetoFront {
    fn select<'a>(
        &self,
        population: &'a Population<G, Vec<f64>>,
        rng: &mut R,
    ) -> &'a Individual<G, Vec<f64>> {
        let individuals = population.individuals();
        let front = pareto_front_of(population);
        let pick = front[rng.random_range(0..front.len())];
        &individuals[pick]
    }
}

/// A snapshot of one generation of multi-objective evolution.
///
/// The vector-objective counterpart of [`Generation`](crate::evolve::Generation).
/// There is no single "best" individual, so instead of `best_ever` /
/// `stagnation` / `best_fitness` this carries the indices of the individuals on
/// the current **Pareto front** (the non-dominated set, maximization
/// convention).
#[derive(Clone, Debug)]
pub struct VectorGeneration<G: Genome> {
    index: usize,
    population: Population<G, Vec<f64>>,
    front: Vec<usize>,
    evaluations: usize,
    has_solution: bool,
}

impl<G: Genome> VectorGeneration<G> {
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
    #[must_use]
    pub fn into_population(self) -> Population<G, Vec<f64>> {
        self.population
    }

    /// Indices (into [`population`](Self::population)) of the individuals on
    /// the Pareto front, in ascending order.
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

    /// Objective evaluations the engine had spent when this generation was
    /// produced (offspring only — the initial population is evaluated by the
    /// caller or by [`MultiObjectiveEvolver::random`] and is not counted).
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Whether at least one individual of this generation satisfied the
    /// [`solution_when`](MultiObjectiveEvolver::solution_when) predicate.
    #[must_use]
    pub const fn has_solution(&self) -> bool {
        self.has_solution
    }
}

/// A termination condition for [`MultiObjectiveEvolver`], checked after every
/// generation.
///
/// The vector-objective counterpart of [`Criterion`](crate::evolve::Criterion).
/// Composable: the run stops as soon as any criterion returns `true`.
pub trait VectorCriterion<G: Genome>: Send + Sync {
    /// Whether evolution must stop after `generation`.
    fn stop(&self, generation: &VectorGeneration<G>) -> bool;
}

/// Stop after `max` generations (including the starting population).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaxVectorGenerations {
    max: usize,
}

impl MaxVectorGenerations {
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

impl<G: Genome> VectorCriterion<G> for MaxVectorGenerations {
    fn stop(&self, generation: &VectorGeneration<G>) -> bool {
        generation.index() + 1 >= self.max
    }
}

/// Stop once the engine has spent `max` objective evaluations (see
/// [`VectorGeneration::evaluations`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaxVectorEvaluations {
    max: usize,
}

impl MaxVectorEvaluations {
    /// Stop after at most `max` objective evaluations.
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

impl<G: Genome> VectorCriterion<G> for MaxVectorEvaluations {
    fn stop(&self, generation: &VectorGeneration<G>) -> bool {
        generation.evaluations() >= self.max
    }
}

/// Stop based on an arbitrary predicate over the generation.
///
/// ```
/// use talgene::multiobjective::{MultiObjectiveEvolver, VectorStopWhen};
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let objectives = |g: &Bits| vec![g.count_ones() as f64];
/// let mut evolver = MultiObjectiveEvolver::random(
///     16,
///     |rng| Bits::random(8, rng),
///     objectives,
///     StdRng::seed_from_u64(0),
/// )
/// .stop_when(VectorStopWhen::new(|generation: &talgene::multiobjective::VectorGeneration<Bits>| {
///     generation.front_size() >= 1
/// }));
/// assert!(evolver.next().is_some());
/// ```
#[derive(Debug)]
pub struct VectorStopWhen<F> {
    pred: F,
}

impl<F> VectorStopWhen<F> {
    /// Create a criterion from a predicate over vector generations.
    #[must_use]
    pub const fn new(pred: F) -> Self {
        Self { pred }
    }
}

impl<G: Genome, F> VectorCriterion<G> for VectorStopWhen<F>
where
    F: Fn(&VectorGeneration<G>) -> bool + Send + Sync,
{
    fn stop(&self, generation: &VectorGeneration<G>) -> bool {
        (self.pred)(generation)
    }
}

/// The outcome of a completed multi-objective run
/// ([`MultiObjectiveEvolver::run`]).
///
/// There is no single best individual: the result carries the final **Pareto
/// front** — the set of non-dominated solutions found.
#[derive(Clone, Debug)]
pub struct VectorRunResult<G: Genome> {
    generation: VectorGeneration<G>,
    front: Vec<Individual<G, Vec<f64>>>,
    generations_run: usize,
    evaluations: usize,
    elapsed: Duration,
}

impl<G: Genome> VectorRunResult<G> {
    /// The last generation produced.
    #[must_use]
    pub fn generation(&self) -> &VectorGeneration<G> {
        &self.generation
    }

    /// Consume the result, returning the last generation.
    #[must_use]
    pub fn into_generation(self) -> VectorGeneration<G> {
        self.generation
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

    /// Number of generations produced (including the starting population).
    #[must_use]
    pub const fn generations_run(&self) -> usize {
        self.generations_run
    }

    /// Objective evaluations the run spent (offspring only — see
    /// [`VectorGeneration::evaluations`]).
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Wall-clock time the run took.
    #[must_use]
    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }
}

/// The multi-objective genetic algorithm engine: a fluent builder *and* an
/// [`Iterator`] of [`VectorGeneration`]s.
///
/// `G` is the genome, `F` the vector objective (`Fn(&G) -> Vec<f64>`, every
/// component maximized), `R` the random number generator. Build with
/// [`MultiObjectiveEvolver::new`] or [`MultiObjectiveEvolver::random`],
/// configure with the consuming builder methods ([`MultiObjectiveEvolver::select`],
/// [`MultiObjectiveEvolver::cross`], [`MultiObjectiveEvolver::mutate`], …),
/// then either iterate generations or call [`MultiObjectiveEvolver::run`].
///
/// The API mirrors the scalar [`Evolver`](crate::evolve::Evolver); the
/// differences are that selection uses a [`VectorSelector`], and the next
/// generation preserves the **Pareto front** of parents and offspring rather
/// than the top-`n` by fitness.
///
/// # Defaults
///
/// - Selection: [`ParetoTournament`] of size 2.
/// - No crossover / no mutation until configured.
/// - `crossover_rate` / `mutation_rate`: `1.0`.
/// - Pareto-front elitism: enabled (see [`MultiObjectiveEvolver::pareto_elitism`]).
/// - Termination: none — add a criterion with [`MultiObjectiveEvolver::max_generations`],
///   [`MultiObjectiveEvolver::stop_on_evaluations`],
///   [`MultiObjectiveEvolver::stop_on_solution`] or
///   [`MultiObjectiveEvolver::stop_when`].
pub struct MultiObjectiveEvolver<G: Genome, F, R: Rng> {
    population: Population<G, Vec<f64>>,
    objective: F,
    rng: R,
    selector: Box<dyn VectorSelector<G, R> + Send + Sync>,
    crossover: Option<Box<dyn Crossover<G, R> + Send + Sync>>,
    mutation: Option<Box<dyn Mutator<G, R> + Send + Sync>>,
    crossover_rate: f64,
    mutation_rate: f64,
    pareto_elitism: bool,
    criteria: Vec<Box<dyn VectorCriterion<G> + Send + Sync>>,
    #[allow(clippy::type_complexity)] // boxed solution predicate; see `solution_when`
    solution_when: Option<Box<dyn Fn(&G) -> bool + Send + Sync>>,
    #[allow(clippy::type_complexity)] // boxed repair hook; see `repair`
    repair: Option<Box<dyn Fn(&mut G) + Send + Sync>>,
    evaluations: usize,
    index: usize,
    finished: bool,
    started: Instant,
}

impl<G: Genome, F, R: Rng> MultiObjectiveEvolver<G, F, R> {
    /// Create a multi-objective evolver over an already-evaluated population.
    ///
    /// Panics (via [`Population::new`]) if the population is empty.
    pub fn new(population: Population<G, Vec<f64>>, objective: F, rng: R) -> Self {
        Self {
            population,
            objective,
            rng,
            selector: Box::new(ParetoTournament::new(2)),
            crossover: None,
            mutation: None,
            crossover_rate: 1.0,
            mutation_rate: 1.0,
            pareto_elitism: true,
            criteria: Vec::new(),
            solution_when: None,
            repair: None,
            evaluations: 0,
            index: 0,
            finished: false,
            started: Instant::now(),
        }
    }

    /// Set the selection operator (default: [`ParetoTournament`] of size 2).
    #[must_use]
    pub fn select<S>(mut self, selector: S) -> Self
    where
        S: VectorSelector<G, R> + Send + Sync + 'static,
    {
        self.selector = Box::new(selector);
        self
    }

    /// Set the crossover operator. Without it, offspring are mutated clones of
    /// a single selected parent.
    #[must_use]
    pub fn cross<C>(mut self, crossover: C) -> Self
    where
        C: Crossover<G, R> + Send + Sync + 'static,
    {
        self.crossover = Some(Box::new(crossover));
        self
    }

    /// Set the mutation operator. Without it, offspring are exact clones.
    #[must_use]
    pub fn mutate<M>(mut self, mutation: M) -> Self
    where
        M: Mutator<G, R> + Send + Sync + 'static,
    {
        self.mutation = Some(Box::new(mutation));
        self
    }

    /// Probability that crossover fires per breeding attempt (default `1.0`).
    /// Must be within `[0.0, 1.0]`.
    ///
    /// # Panics
    ///
    /// Panics if `rate` is outside `[0.0, 1.0]` or not finite.
    #[must_use]
    pub fn crossover_rate(mut self, rate: f64) -> Self {
        assert!(
            rate.is_finite() && (0.0..=1.0).contains(&rate),
            "crossover rate must be within [0, 1]"
        );
        self.crossover_rate = rate;
        self
    }

    /// Probability that mutation fires per offspring (default `1.0`). Must be
    /// within `[0.0, 1.0]`.
    ///
    /// # Panics
    ///
    /// Panics if `rate` is outside `[0.0, 1.0]` or not finite.
    #[must_use]
    pub fn mutation_rate(mut self, rate: f64) -> Self {
        assert!(
            rate.is_finite() && (0.0..=1.0).contains(&rate),
            "mutation rate must be within [0, 1]"
        );
        self.mutation_rate = rate;
        self
    }

    /// Whether the next generation preserves the Pareto front of parents and
    /// offspring (default `true`).
    ///
    /// When `false`, the bred offspring simply replace the population — the
    /// accept-all behaviour of the reference `MultiObjectiveGA`. Turning
    /// elitism off removes the guarantee that no front individual is lost.
    #[must_use]
    pub const fn pareto_elitism(mut self, enabled: bool) -> Self {
        self.pareto_elitism = enabled;
        self
    }

    /// Add a termination criterion. The run stops as soon as any criterion
    /// fires.
    #[must_use]
    pub fn stop_when<C>(mut self, criterion: C) -> Self
    where
        C: VectorCriterion<G> + Send + Sync + 'static,
    {
        self.criteria.push(Box::new(criterion));
        self
    }

    /// Shorthand for `.stop_when(MaxVectorGenerations::new(max))`.
    #[must_use]
    pub fn max_generations(self, max: usize) -> Self {
        self.stop_when(MaxVectorGenerations::new(max))
    }

    /// Shorthand for `.stop_when(MaxVectorEvaluations::new(max))`.
    #[must_use]
    pub fn stop_on_evaluations(self, max: usize) -> Self {
        self.stop_when(MaxVectorEvaluations::new(max))
    }

    /// Shorthand for stopping as soon as a solution is found (see
    /// [`MultiObjectiveEvolver::solution_when`]).
    #[must_use]
    pub fn stop_on_solution(self) -> Self {
        self.stop_when(VectorStopWhen::new(|generation: &VectorGeneration<G>| {
            generation.has_solution()
        }))
    }

    /// Mark individuals satisfying `pred` as solutions: generations containing
    /// at least one report [`VectorGeneration::has_solution`] `true`, and
    /// [`MultiObjectiveEvolver::stop_on_solution`] then stops the run.
    #[must_use]
    pub fn solution_when<P>(mut self, pred: P) -> Self
    where
        P: Fn(&G) -> bool + Send + Sync + 'static,
    {
        self.solution_when = Some(Box::new(pred));
        self
    }

    /// Repair every bred offspring genome in place — after crossover and
    /// mutation, before objective evaluation.
    ///
    /// The engine-side counterpart of the scalar [`Evolver::repair`](crate::evolve::Evolver::repair).
    /// Elites (front survivors) and the initial population are *not* repaired —
    /// they are assumed valid already.
    #[must_use]
    pub fn repair<P>(mut self, repair: P) -> Self
    where
        P: Fn(&mut G) + Send + Sync + 'static,
    {
        self.repair = Some(Box::new(repair));
        self
    }

    /// The current population (for inspection between generations).
    #[must_use]
    pub fn population(&self) -> &Population<G, Vec<f64>> {
        &self.population
    }

    /// Whether the evolver has exhausted its criteria (or been exhausted by
    /// iteration).
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    /// Objective evaluations the evolver has spent so far (offspring only).
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.evaluations
    }
}

impl<G: Genome, F, R: Rng> MultiObjectiveEvolver<G, F, R>
where
    F: Fn(&G) -> Vec<f64>,
{
    /// Create an evolver over a fresh random population of `size` individuals
    /// drawn by `init` and evaluated with `objective`.
    pub fn random<I>(size: usize, init: I, objective: F, mut rng: R) -> Self
    where
        I: Fn(&mut R) -> G,
    {
        let population = Population::random(size, init, &objective, &mut rng);
        Self::new(population, objective, rng)
    }

    /// Apply mutation to one offspring genome, gated by `mutation_rate`.
    fn mutate_offspring(&mut self, genome: G) -> G {
        if let Some(mu) = &self.mutation {
            if self.rng.random::<f64>() < self.mutation_rate {
                return mu.mutate(&genome, &mut self.rng);
            }
        }
        genome
    }

    /// Breed exactly `size` offspring *genomes* (no elitism clones here — front
    /// survival is handled by [`next_population`](Self::next_population)).
    fn breed_genomes(&mut self) -> Vec<G> {
        let size = self.population.len();
        let mut genomes: Vec<G> = Vec::with_capacity(size);
        while genomes.len() < size {
            let p1 = self
                .selector
                .select(&self.population, &mut self.rng)
                .clone();
            let p2 = self
                .selector
                .select(&self.population, &mut self.rng)
                .clone();

            let crosses =
                self.crossover.is_some() && self.rng.random::<f64>() < self.crossover_rate;
            if crosses {
                let (c1, c2) = {
                    let cx = self.crossover.as_ref().expect("crossover presence checked");
                    cx.cross(p1.genome(), p2.genome(), &mut self.rng)
                };
                genomes.push(self.mutate_offspring(c1));
                if genomes.len() < size {
                    genomes.push(self.mutate_offspring(c2));
                }
            } else {
                genomes.push(self.mutate_offspring(p1.genome().clone()));
            }
        }

        // Repair hook: enforce genome invariants after breeding, before
        // evaluation (front survivors and the initial population skip this).
        if let Some(repair) = &self.repair {
            for genome in &mut genomes {
                repair(genome);
            }
        }

        genomes
    }

    /// Assemble the next population from freshly evaluated `offspring`.
    ///
    /// With Pareto elitism (the default) the parents and offspring are pooled
    /// and the **Pareto front** of the pool is kept: the whole front if it fits,
    /// a uniform subsample if it overflows, and — when the front is smaller than
    /// the population — the front plus uniformly sampled non-front members. With
    /// elitism off, the offspring simply replace the population.
    fn next_population(
        &mut self,
        offspring: Vec<Individual<G, Vec<f64>>>,
    ) -> Population<G, Vec<f64>> {
        let size = self.population.len();
        if !self.pareto_elitism {
            return Population::new(offspring.into_iter().take(size).collect());
        }

        // Pool parents and offspring.
        let mut pool: Vec<Individual<G, Vec<f64>>> = Vec::with_capacity(2 * size);
        pool.extend(self.population.iter().cloned());
        pool.extend(offspring);

        let front = pareto_front_of_pool(&pool);
        let mut next: Vec<Individual<G, Vec<f64>>> = Vec::with_capacity(size);

        if front.len() >= size {
            // The front covers (or overflows) the population: keep `size` of it.
            let chosen: Vec<usize> = if front.len() == size {
                front
            } else {
                let mut sub = rand::seq::index::sample(&mut self.rng, front.len(), size).into_vec();
                sub.sort_unstable();
                sub.into_iter().map(|j| front[j]).collect()
            };
            for idx in chosen {
                next.push(pool[idx].clone());
            }
        } else {
            // Keep the whole front, then fill the remainder from non-front pool
            // members. `need <= candidates` always holds here, so the fill is
            // sampling without replacement.
            let mut in_front = vec![false; pool.len()];
            for &idx in &front {
                in_front[idx] = true;
                next.push(pool[idx].clone());
            }
            let need = size - next.len();
            let candidates: Vec<usize> = (0..pool.len()).filter(|&i| !in_front[i]).collect();
            let mut fill =
                rand::seq::index::sample(&mut self.rng, candidates.len(), need).into_vec();
            fill.sort_unstable();
            for j in fill {
                next.push(pool[candidates[j]].clone());
            }
        }

        debug_assert_eq!(next.len(), size);
        Population::new(next)
    }

    /// Consume a finished population into a [`VectorGeneration`], computing its
    /// Pareto front and checking termination criteria.
    fn finish_generation(&mut self, population: Population<G, Vec<f64>>) -> VectorGeneration<G> {
        let front = {
            let objectives: Vec<Vec<f64>> = population
                .iter()
                .map(|individual| individual.objective().clone())
                .collect();
            pareto_front_indices(&objectives)
        };

        let has_solution = self
            .solution_when
            .as_ref()
            .is_some_and(|pred| population.iter().any(|ind| pred(ind.genome())));

        let generation = VectorGeneration {
            index: self.index,
            population,
            front,
            evaluations: self.evaluations,
            has_solution,
        };
        self.index += 1;

        if self.criteria.iter().any(|c| c.stop(&generation)) {
            self.finished = true;
        }

        generation
    }

    /// Produce the next generation (evaluating offspring serially).
    fn make_generation(&mut self) -> VectorGeneration<G> {
        if self.index == 0 {
            let population = self.population.clone();
            return self.finish_generation(population);
        }
        let genomes = self.breed_genomes();
        self.evaluations += genomes.len();
        let offspring: Vec<Individual<G, Vec<f64>>> = genomes
            .into_iter()
            .map(|genome| Individual::evaluate(genome, &self.objective))
            .collect();
        let population = self.next_population(offspring);
        self.finish_generation(population)
    }

    /// Run the multi-objective genetic algorithm to completion and return the
    /// result.
    ///
    /// Iterates until a criterion fires. The result carries the last generation,
    /// the final Pareto front, the generation count, the evaluations spent and
    /// the wall-clock duration.
    ///
    /// # Panics
    ///
    /// Never panics on its own, but loops forever if no termination criterion
    /// was configured.
    pub fn run(mut self) -> VectorRunResult<G> {
        let started = self.started;
        let mut last: Option<VectorGeneration<G>> = None;
        while !self.finished {
            last = Some(self.make_generation());
        }
        let generation = last.expect("an evolver always yields its initial generation");
        let front: Vec<Individual<G, Vec<f64>>> = generation
            .front_individuals()
            .into_iter()
            .cloned()
            .collect();
        VectorRunResult {
            generations_run: self.index,
            evaluations: self.evaluations,
            elapsed: started.elapsed(),
            generation,
            front,
        }
    }
}

impl<G: Genome, F, R: Rng> Iterator for MultiObjectiveEvolver<G, F, R>
where
    F: Fn(&G) -> Vec<f64>,
{
    type Item = VectorGeneration<G>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        Some(self.make_generation())
    }
}

/// Pareto front of a pool of individuals (maximization convention). Local helper
/// so [`MultiObjectiveEvolver::next_population`] and [`finish_generation`] share
/// one extraction path.
fn pareto_front_of_pool<G: Genome>(pool: &[Individual<G, Vec<f64>>]) -> Vec<usize> {
    let objectives: Vec<Vec<f64>> = pool
        .iter()
        .map(|individual| individual.objective().clone())
        .collect();
    pareto_front_indices(&objectives)
}

#[cfg(test)]
mod tests {
    // Tests use fixed seeds and exactly representable values, so strict float
    // comparisons and small index casts are intentional.
    #![allow(clippy::float_cmp, clippy::cast_precision_loss)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::Bits;
    use crate::operators::{BitFlip, SinglePoint};

    /// Two conflicting objectives: reward set bits and reward zero bits.
    fn two_objectives(g: &Bits) -> Vec<f64> {
        vec![g.count_ones() as f64, (g.len() - g.count_ones()) as f64]
    }

    /// `OneMax` padded with a constant second objective: dominance reduces to a
    /// strict order on the first, so the front is the argmax set.
    fn onemax_padded(g: &Bits) -> Vec<f64> {
        vec![g.count_ones() as f64, 0.0]
    }

    /// Objective vectors of [`mixed_pop`]'s three front members.
    const FRONT_OBJECTIVES: [[f64; 2]; 3] = [[3.0, 1.0], [2.0, 2.0], [1.0, 3.0]];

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

    /// Whether `obj` is one of [`FRONT_OBJECTIVES`].
    fn is_front_member(obj: &[f64]) -> bool {
        FRONT_OBJECTIVES.iter().any(|front| *front == obj)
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

    #[test]
    fn pareto_tournament_full_population_picks_a_front_member() {
        // With every individual a contestant, the contenders' front is the
        // whole-population front, so the winner is always a front member.
        let pop = mixed_pop();
        let mut rng = StdRng::seed_from_u64(1);
        let sel = ParetoTournament::new(pop.len());
        for _ in 0..64 {
            let picked = sel.select(&pop, &mut rng);
            assert!(
                is_front_member(picked.objective()),
                "picked {:?} must be a front member",
                picked.objective()
            );
        }
    }

    #[test]
    fn pareto_front_selector_picks_a_front_member() {
        let pop = mixed_pop();
        let mut rng = StdRng::seed_from_u64(2);
        let sel = ParetoFront;
        for _ in 0..64 {
            let picked = sel.select(&pop, &mut rng);
            assert!(is_front_member(picked.objective()));
        }
    }

    #[test]
    fn pareto_tournament_size_is_recorded() {
        assert_eq!(ParetoTournament::new(5).size(), 5);
    }

    #[test]
    #[should_panic(expected = "at least 1")]
    fn pareto_tournament_zero_panics() {
        let _ = ParetoTournament::new(0);
    }

    #[test]
    fn population_size_and_front_are_maintained() {
        let mut evolver = MultiObjectiveEvolver::random(
            24,
            |rng| Bits::random(10, rng),
            two_objectives,
            StdRng::seed_from_u64(3),
        )
        .cross(SinglePoint)
        .mutate(BitFlip)
        .max_generations(8);
        for generation in &mut evolver {
            assert_eq!(generation.population().len(), 24);
            assert!(generation.front_size() >= 1);
            assert!(!generation.front_individuals().is_empty());
        }
    }

    #[test]
    fn constant_objective_reduces_to_scalar_selection() {
        // With a constant second objective the front is the argmax of the
        // first, so the engine must behave like OneMax. Convergence is slower
        // than the scalar `Evolver` because the next generation keeps the whole
        // (possibly tied) front and fills the remainder uniformly from the
        // dominated pool, so the budget is generous.
        let result = MultiObjectiveEvolver::random(
            32,
            |rng| Bits::random(16, rng),
            onemax_padded,
            StdRng::seed_from_u64(4),
        )
        .cross(SinglePoint)
        .mutate(BitFlip)
        .max_generations(1000)
        .run();
        let best = result
            .front()
            .iter()
            .map(|ind| ind.objective()[0])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            best >= 14.0,
            "front must concentrate near the OneMax optimum, got {best}"
        );
    }

    #[test]
    fn max_generations_yields_exactly_n() {
        let mut evolver = MultiObjectiveEvolver::random(
            16,
            |rng| Bits::random(8, rng),
            two_objectives,
            StdRng::seed_from_u64(5),
        )
        .max_generations(6);
        let count = evolver.by_ref().count();
        assert_eq!(count, 6, "generations 0..=5 inclusive");
        assert!(evolver.is_finished());
        assert!(evolver.next().is_none());
    }

    #[test]
    fn without_elitism_offspring_replace_the_population() {
        let mut evolver = MultiObjectiveEvolver::random(
            16,
            |rng| Bits::random(8, rng),
            two_objectives,
            StdRng::seed_from_u64(6),
        )
        .pareto_elitism(false)
        .mutate(BitFlip)
        .max_generations(4);
        for generation in &mut evolver {
            assert_eq!(generation.population().len(), 16);
        }
    }

    #[test]
    fn evaluations_count_bred_offspring() {
        // Population 16 breeds exactly 16 offspring per generation; generation
        // 0 spends nothing.
        let mut evolver = MultiObjectiveEvolver::random(
            16,
            |rng| Bits::random(8, rng),
            two_objectives,
            StdRng::seed_from_u64(7),
        )
        .mutate(BitFlip)
        .max_generations(4);
        let mut last = None;
        for generation in &mut evolver {
            last = Some(generation);
        }
        let last = last.expect("generations");
        assert_eq!(last.evaluations(), 3 * 16);
        assert_eq!(evolver.evaluations(), 3 * 16);
    }

    #[test]
    fn first_generation_has_spent_nothing() {
        let mut evolver = MultiObjectiveEvolver::random(
            16,
            |rng| Bits::random(8, rng),
            two_objectives,
            StdRng::seed_from_u64(8),
        )
        .max_generations(2);
        let gen0 = evolver.next().expect("first generation");
        assert_eq!(gen0.evaluations(), 0);
        assert_eq!(evolver.evaluations(), 0);
    }

    #[test]
    fn max_evaluations_stops_the_run() {
        // Population 8 breeds 8 offspring per generation; a budget of 20 fires
        // during generation 3 (24 >= 20).
        let result = MultiObjectiveEvolver::random(
            8,
            |rng| Bits::random(6, rng),
            two_objectives,
            StdRng::seed_from_u64(9),
        )
        .mutate(BitFlip)
        .stop_on_evaluations(20)
        .run();
        assert_eq!(result.generations_run(), 4, "generations 0..=3");
        assert_eq!(result.evaluations(), 24);
    }

    #[test]
    fn solution_found_predicate_and_stop() {
        let mut evolver = MultiObjectiveEvolver::random(
            32,
            |rng| Bits::random(12, rng),
            onemax_padded,
            StdRng::seed_from_u64(10),
        )
        .cross(SinglePoint)
        .mutate(BitFlip)
        .solution_when(|g: &Bits| g.count_ones() >= 9)
        .stop_on_solution()
        .max_generations(400);
        let mut found_at = None;
        for generation in &mut evolver {
            if generation.has_solution() {
                found_at = Some(generation.index());
                break;
            }
        }
        let idx = found_at.expect("must find a 9-ones genome within 400 generations");
        assert!(evolver.is_finished(), "stop_on_solution must end the run");
        assert!(idx < 400);
    }

    #[test]
    fn repair_hook_constrains_bred_offspring() {
        // Bit 0 is "forbidden"; the repair hook clears it on every bred genome,
        // so no front member may carry it.
        let objectives = |g: &Bits| {
            vec![
                g.count_ones() as f64 - if g.get(0) { 1000.0 } else { 0.0 },
                0.0,
            ]
        };
        let clear_bit0 = |g: &mut Bits| g.set(0, false);
        let result = MultiObjectiveEvolver::random(
            16,
            |rng| Bits::random(8, rng),
            objectives,
            StdRng::seed_from_u64(11),
        )
        .cross(SinglePoint)
        .mutate(BitFlip)
        .repair(clear_bit0)
        .max_generations(60)
        .run();
        for ind in result.front() {
            assert!(
                !ind.genome().get(0),
                "front members must have bit 0 cleared by repair"
            );
        }
    }

    #[test]
    #[should_panic(expected = "at least 1")]
    fn max_vector_generations_zero_panics() {
        let _ = MaxVectorGenerations::new(0);
    }

    #[test]
    #[should_panic(expected = "at least 1")]
    fn max_vector_evaluations_zero_panics() {
        let _ = MaxVectorEvaluations::new(0);
    }

    #[test]
    #[should_panic(expected = "within [0, 1]")]
    fn crossover_rate_out_of_bounds_panics() {
        let evolver = MultiObjectiveEvolver::random(
            8,
            |rng| Bits::random(6, rng),
            two_objectives,
            StdRng::seed_from_u64(12),
        );
        let _ = evolver.crossover_rate(1.5);
    }

    #[test]
    #[should_panic(expected = "within [0, 1]")]
    fn mutation_rate_nan_panics() {
        let evolver = MultiObjectiveEvolver::random(
            8,
            |rng| Bits::random(6, rng),
            two_objectives,
            StdRng::seed_from_u64(13),
        );
        let _ = evolver.mutation_rate(f64::NAN);
    }

    #[test]
    fn run_result_reports_front_and_timing() {
        let result = MultiObjectiveEvolver::random(
            24,
            |rng| Bits::random(10, rng),
            two_objectives,
            StdRng::seed_from_u64(14),
        )
        .cross(SinglePoint)
        .mutate(BitFlip)
        .max_generations(30)
        .run();
        assert!(!result.front().is_empty());
        assert_eq!(result.generations_run(), 30);
        assert!(result.elapsed() < Duration::from_secs(10));
        // The front is consistent with the last generation.
        assert_eq!(result.front().len(), result.generation().front_size());
    }
}
