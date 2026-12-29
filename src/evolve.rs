//! The evolution engine: [`Generation`] and [`ParetoGeneration`]
//! snapshots, composable termination conditions ([`StopCondition`],
//! [`ParetoStopCondition`]), and the [`Evolver`] and
//! [`MultiObjectiveEvolver`] builder/iterators for scalar and vector
//! objectives.
//!
//! # The evolver as an iterator
//!
//! [`Evolver`] is a builder and an [`Iterator`]
//! of [`Generation`]s. Generation 0 is the (already evaluated) starting
//! population; every subsequent generation is bred from the previous one:
//!
//! ```
//! use talgene::prelude::*;
//! use rand::rngs::StdRng;
//! use rand::SeedableRng;
//!
//! let rng = StdRng::seed_from_u64(42);
//! let fitness = |g: &Bits| g.count_ones() as f64; // OneMax, maximize
//!
//! let mut evolver = Evolver::random(64, |rng| Bits::random(24, rng), fitness, rng)
//!     .cross(SinglePoint)
//!     .mutate(BitFlip)
//!     .survive(FitnessSurvival::new(2))
//!     .max_generations(50);
//!
//! for generation in &mut evolver {
//!     println!("gen {} best {}", generation.index(), generation.best_fitness());
//! }
//! ```
//!
//! Or run to completion in one call with [`Evolver::run`].
//!
//! # Design notes
//!
//! Scalar and multi-objective search live in two engines, [`Evolver`] and
//! [`MultiObjectiveEvolver`], because the two objective kinds summarize a
//! run differently: scalar search tracks a best-ever individual and a
//! stagnation counter, vector search tracks a Pareto front and has no
//! total order to rank by. The engines share the breeding mechanics in a
//! private core (selection, crossover, mutation, survival, evaluation
//! counting and the repair hook) and a shared builder surface, so both
//! accept the same operators and the same rates.
//!
//! The split extends to the types a run produces. Scalar iterations yield
//! [`Generation`]s and [`Evolver::run`] a [`RunResult`] owning the best
//! individual; multi-objective iterations yield [`ParetoGeneration`]s
//! carrying the front, and [`MultiObjectiveEvolver::run`] a
//! [`ParetoRunResult`] owning the final front. Termination follows the
//! same pattern: [`StopCondition`] and [`ParetoStopCondition`] are
//! separate traits, and the kind-agnostic conditions ([`MaxGenerations`],
//! [`MaxEvaluations`], [`SolutionFound`], [`StopWhen`]) implement both,
//! so a budget or a `solution_when` predicate works on either engine
//! unchanged.

use std::sync::Arc;
use std::time::{Duration, Instant};

use rand::Rng;

use crate::genome::Genome;
use crate::individual::{Individual, Population};
use crate::multiobjective::{ParetoSurvival, ParetoTournament, pareto_front_of};
use crate::operators::{Crossover, FitnessSurvival, Mutator, Selector, Survival, Tournament};

/// A snapshot of one generation of scalar evolution.
///
/// Yielded by the [`Evolver`] iterator. Carries the full population plus
/// run-level context: the best individual ever seen, the stagnation
/// counter, the number of fitness evaluations spent so far and whether
/// any individual satisfied the
/// [`solution_when`](Evolver::solution_when) predicate. Multi-objective
/// search yields [`ParetoGeneration`]s instead.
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
    /// produced (offspring only; the initial population is evaluated by
    /// the caller or by [`Evolver::random`] and is not counted).
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Whether at least one individual of this generation satisfied the
    /// [`solution_when`](Evolver::solution_when) predicate.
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
/// Yielded by the [`MultiObjectiveEvolver`] iterator. Carries the full
/// population plus run-level context: the indices of the individuals on
/// the Pareto front, the number of fitness evaluations spent so far and
/// whether any individual satisfied the
/// [`solution_when`](MultiObjectiveEvolver::solution_when) predicate.
/// Scalar search yields [`Generation`]s instead.
#[derive(Clone, Debug)]
pub struct ParetoGeneration<G: Genome> {
    index: usize,
    // Shared with the engine that produced this generation: handing the
    // population over costs a refcount bump instead of a deep clone.
    // `into_population` clones only when the engine still holds its handle.
    population: Arc<Population<G, Vec<f64>>>,
    evaluations: usize,
    has_solution: bool,
    front: Vec<usize>,
}

impl<G: Genome> ParetoGeneration<G> {
    /// Crate-internal constructor for front-reporting engines
    /// (multi-objective evolution).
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
    /// produced (offspring only; the initial population is evaluated by
    /// the caller or by [`MultiObjectiveEvolver::random`] and is not
    /// counted).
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

/// A termination condition checked after every scalar generation.
///
/// Composable: the evolver stops as soon as any condition returns `true`.
/// Implement this trait for custom stopping rules, or use
/// [`Evolver::stop_when`] with a [`StopWhen`] closure.
///
/// The kind-agnostic conditions ([`MaxGenerations`], [`MaxEvaluations`],
/// [`SolutionFound`], [`StopWhen`]) also implement
/// [`ParetoStopCondition`] for multi-objective search; conditions built
/// on the scalar summary ([`FitnessTarget`], [`NoImprovement`]) are
/// scalar-only.
pub trait StopCondition<G: Genome>: Send + Sync {
    /// Whether evolution must stop after `generation`.
    fn stop(&self, generation: &Generation<G>) -> bool;
}

/// A termination condition checked after every multi-objective generation.
///
/// The [`ParetoGeneration`] counterpart of [`StopCondition`]: composable
/// in the same way, checked by [`MultiObjectiveEvolver`]. The
/// kind-agnostic conditions ([`MaxGenerations`], [`MaxEvaluations`],
/// [`SolutionFound`], [`StopWhen`]) implement both traits; conditions
/// built on the scalar summary ([`FitnessTarget`], [`NoImprovement`]) do
/// not.
pub trait ParetoStopCondition<G: Genome>: Send + Sync {
    /// Whether evolution must stop after `generation`.
    fn stop(&self, generation: &ParetoGeneration<G>) -> bool;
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
    fn stop(&self, generation: &Generation<G>) -> bool {
        generation.index() + 1 >= self.max
    }
}

impl<G: Genome> ParetoStopCondition<G> for MaxGenerations {
    fn stop(&self, generation: &ParetoGeneration<G>) -> bool {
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
    fn stop(&self, generation: &Generation<G>) -> bool {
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
    fn stop(&self, generation: &Generation<G>) -> bool {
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
    fn stop(&self, generation: &Generation<G>) -> bool {
        generation.evaluations() >= self.max
    }
}

impl<G: Genome> ParetoStopCondition<G> for MaxEvaluations {
    fn stop(&self, generation: &ParetoGeneration<G>) -> bool {
        generation.evaluations() >= self.max
    }
}

/// Stop as soon as a solution is found (see
/// [`Evolver::solution_when`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolutionFound;

impl<G: Genome> StopCondition<G> for SolutionFound {
    fn stop(&self, generation: &Generation<G>) -> bool {
        generation.has_solution()
    }
}

impl<G: Genome> ParetoStopCondition<G> for SolutionFound {
    fn stop(&self, generation: &ParetoGeneration<G>) -> bool {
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
    fn stop(&self, generation: &Generation<G>) -> bool {
        (self.pred)(generation)
    }
}

impl<G: Genome, F> ParetoStopCondition<G> for StopWhen<F>
where
    F: Fn(&ParetoGeneration<G>) -> bool + Send + Sync,
{
    fn stop(&self, generation: &ParetoGeneration<G>) -> bool {
        (self.pred)(generation)
    }
}

/// The outcome of a completed scalar run ([`Evolver::run`]).
///
/// Carries the last generation, the best individual ever seen
/// ([`best`](Self::best)), the generation count, the objective evaluations
/// spent and the wall-clock duration. Multi-objective runs yield
/// [`ParetoRunResult`]s instead.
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
/// ([`MultiObjectiveEvolver::run`]).
///
/// Carries the last generation, the final Pareto front
/// ([`front`](Self::front)), the generation count, the objective
/// evaluations spent and the wall-clock duration. Scalar runs yield
/// [`RunResult`]s instead.
#[derive(Clone, Debug)]
pub struct ParetoRunResult<G: Genome> {
    generation: ParetoGeneration<G>,
    front: Vec<Individual<G, Vec<f64>>>,
    generations_run: usize,
    evaluations: usize,
    elapsed: Duration,
}

impl<G: Genome> ParetoRunResult<G> {
    /// Crate-internal constructor for front-reporting engines
    /// (multi-objective evolution): no best individual, the front carries
    /// the run's result.
    pub(crate) fn new(
        generation: ParetoGeneration<G>,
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
    pub const fn generation(&self) -> &ParetoGeneration<G> {
        &self.generation
    }

    /// Consume the result, returning the last generation.
    #[must_use]
    pub fn into_generation(self) -> ParetoGeneration<G> {
        self.generation
    }

    /// Number of generations produced (including the starting population).
    #[must_use]
    pub const fn generations_run(&self) -> usize {
        self.generations_run
    }

    /// Objective evaluations the run spent (offspring only; see
    /// [`ParetoGeneration::evaluations`]).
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

/// The engine mechanics shared by [`Evolver`] and
/// [`MultiObjectiveEvolver`](MultiObjectiveEvolver).
///
/// Holds everything that does not depend on the objective kind: the
/// population, the operators and their rates, the repair and solution
/// hooks, and the run counters. Each engine adds its kind-specific state
/// (the termination conditions, plus best-ever and stagnation tracking
/// for scalar search), breeds and evaluates through the core, and hands
/// the finished population to its own generation constructor.
struct EngineCore<G: Genome, F, R: Rng, O> {
    // Shared with each handed-out `Generation`: producing a generation
    // costs a refcount bump instead of a deep clone of the population.
    population: Arc<Population<G, O>>,
    objective: F,
    rng: R,
    selector: Box<dyn Selector<G, R, O> + Send + Sync>,
    crossover: Option<Box<dyn Crossover<G, R> + Send + Sync>>,
    mutation: Option<Box<dyn Mutator<G, R> + Send + Sync>>,
    survival: Box<dyn Survival<G, R, O> + Send + Sync>,
    crossover_rate: f64,
    mutation_rate: f64,
    #[allow(clippy::type_complexity)] // boxed solution predicate; see `solution_when`
    solution_when: Option<Box<dyn Fn(&G) -> bool + Send + Sync>>,
    #[allow(clippy::type_complexity)] // boxed repair hook; see `repair`
    repair: Option<Box<dyn Fn(&mut G) + Send + Sync>>,
    // One-shot flag: set by `repair`, consumed by the first generation
    // call, which repairs and re-evaluates the seed population.
    repair_pending: bool,
    evaluations: usize,
    index: usize,
    finished: bool,
    started: Instant,
}

impl<G: Genome, F, R: Rng, O> EngineCore<G, F, R, O> {
    /// Apply mutation to one offspring genome, gated by `mutation_rate`.
    fn mutate_offspring(&mut self, genome: G) -> G {
        if let Some(mu) = &self.mutation {
            if self.rng.random::<f64>() < self.mutation_rate {
                return mu.mutate(&genome, &mut self.rng);
            }
        }
        genome
    }

    /// Breed the next generation's genomes (no objective evaluation yet):
    /// returns the freshly bred, not-yet-evaluated genomes. The survival
    /// operator decides how many are bred via [`Survival::offspring_quota`],
    /// reserving the carry-over slots; splitting breeding from evaluation
    /// lets the `rayon` feature evaluate the genomes in parallel.
    fn breed_genomes(&mut self) -> Vec<G> {
        let size = self.population.len();
        // The survival operator reserves the carry-over slots (the elites for
        // scalar survival, the front members for Pareto survival) and the rest
        // are bred. Which individuals survive is decided inside the operator,
        // so this loop is objective-kind agnostic.
        let quota = self.survival.offspring_quota(size);

        let mut genomes: Vec<G> = Vec::with_capacity(quota);
        while genomes.len() < quota {
            // Keep the selected parents as borrowed references: crossover
            // reads their genes inside a scoped block, so neither parent
            // needs cloning. Only the no-crossover branch, which breeds a
            // copy of `p1`, clones the genome it consumes. The selection
            // and rate-draw order is unchanged, so seeded runs are
            // bit-identical to the cloning version.
            let p1 = self.selector.select(&self.population, &mut self.rng);
            let p2 = self.selector.select(&self.population, &mut self.rng);

            let crosses =
                self.crossover.is_some() && self.rng.random::<f64>() < self.crossover_rate;
            if crosses {
                let (c1, c2) = {
                    let cx = self.crossover.as_ref().expect("crossover presence checked");
                    cx.cross(p1.genome(), p2.genome(), &mut self.rng)
                };
                genomes.push(self.mutate_offspring(c1));
                if genomes.len() < quota {
                    genomes.push(self.mutate_offspring(c2));
                }
            } else {
                let genome = p1.genome().clone();
                genomes.push(self.mutate_offspring(genome));
            }
        }

        // Repair hook: enforce genome invariants after breeding, before
        // evaluation (carried-over individuals are already valid and skip
        // this).
        if let Some(repair) = &self.repair {
            for genome in &mut genomes {
                repair(genome);
            }
        }

        genomes
    }

    /// Whether any individual of `population` satisfies the
    /// `solution_when` predicate.
    fn has_solution(&self, population: &Population<G, O>) -> bool {
        self.solution_when
            .as_ref()
            .is_some_and(|pred| population.iter().any(|ind| pred(ind.genome())))
    }

    /// Form the next population from evaluated offspring through the
    /// survival operator and keep it as the breeding stock: one refcount
    /// bump instead of the deep clone this used to cost.
    fn survive_offspring(&mut self, evaluated: Vec<Individual<G, O>>) -> Arc<Population<G, O>> {
        let size = self.population.len();
        let population =
            Arc::new(
                self.survival
                    .survive(&self.population, evaluated, size, &mut self.rng),
            );
        self.population = Arc::clone(&population);
        population
    }
}

impl<G: Genome, F, R: Rng, O: Clone> EngineCore<G, F, R, O>
where
    F: Fn(&G) -> O,
{
    /// Repair and re-evaluate the seed population, once, when a repair
    /// hook is configured.
    ///
    /// Seeds are evaluated at construction, before any hook can be set,
    /// so without this pass a malformed genome could be evaluated and
    /// carried into the best-ever tracking unrepaired. The pass runs on
    /// the first generation call: before generation 0 is yielded, or
    /// before the first breeding step for engines that skip generation
    /// 0 (the island model merges generation 0 without breeding, so it
    /// runs the pass ahead of the merge too). The re-evaluation is not
    /// counted as an evaluation: seed evaluation never was.
    fn repair_seeds(&mut self) {
        self.repair_pending = false;
        let Some(repair) = self.repair.as_ref() else {
            return;
        };
        let mut genomes: Vec<G> = self
            .population
            .individuals()
            .iter()
            .map(|ind| ind.genome().clone())
            .collect();
        for genome in &mut genomes {
            repair(genome);
        }
        let objective = &self.objective;
        let individuals: Vec<Individual<G, O>> = genomes
            .into_iter()
            .map(|genome| Individual::evaluate(genome, objective))
            .collect();
        *Arc::make_mut(&mut self.population) = Population::new(individuals);
    }

    /// Crate-internal entry point: run [`repair_seeds`](Self::repair_seeds)
    /// when a repair hook is configured and the seeds have not been
    /// repaired yet. Idempotent: the one-shot flag makes later calls
    /// no-ops.
    fn repair_seeds_if_pending(&mut self) {
        if self.repair_pending {
            self.repair_seeds();
        }
    }
}

#[cfg(not(feature = "rayon"))]
impl<G: Genome, F, R: Rng, O> EngineCore<G, F, R, O>
where
    F: Fn(&G) -> O,
{
    /// Breed, evaluate and survive one generation, evaluating the offspring
    /// serially.
    fn next_population(&mut self) -> Arc<Population<G, O>> {
        let genomes = self.breed_genomes();
        self.evaluations += genomes.len();
        let evaluated: Vec<Individual<G, O>> = genomes
            .into_iter()
            .map(|g| Individual::evaluate(g, &self.objective))
            .collect();
        self.survive_offspring(evaluated)
    }
}

#[cfg(feature = "rayon")]
impl<G: Genome, F, R: Rng, O> EngineCore<G, F, R, O>
where
    F: Fn(&G) -> O + Sync,
    O: Send,
{
    /// Breed and survive one generation, evaluating the offspring genomes
    /// in parallel with rayon.
    fn next_population(&mut self) -> Arc<Population<G, O>> {
        let genomes = self.breed_genomes();
        self.evaluations += genomes.len();
        let evaluated: Vec<Individual<G, O>> = {
            use rayon::prelude::*;
            genomes
                .into_par_iter()
                .map(|g| Individual::evaluate(g, &self.objective))
                .collect()
        };
        self.survive_offspring(evaluated)
    }
}

/// The fluent configuration shared by the two evolution engines.
///
/// [`Evolver`] (scalar objectives) and [`MultiObjectiveEvolver`] (vector
/// objectives) expose the same builder: every method below configures the
/// shared [`EngineCore`] and is objective-kind agnostic, so it is written
/// once here and expanded into both engines instead of being duplicated.
/// The engine-specific parts (the constructors' defaults, the objective
/// type of [`stop_when`](Self::stop_when) and the run summaries) are
/// implemented per engine.
macro_rules! engine_api {
    ($engine:ident, $objective:ty) => {
        impl<G: Genome, F, R: Rng> $engine<G, F, R> {
            /// Set the selection operator (default: [`Tournament`] of size 2
            /// for scalar objectives;
            /// [`ParetoTournament`](crate::multiobjective::ParetoTournament)
            /// of size 2 for vector objectives).
            #[must_use]
            pub fn select<S>(mut self, selector: S) -> Self
            where
                S: Selector<G, R, $objective> + Send + Sync + 'static,
            {
                self.core.selector = Box::new(selector);
                self
            }

            /// Set the crossover operator. Without it, offspring are mutated
            /// clones of a single selected parent.
            #[must_use]
            pub fn cross<C>(mut self, crossover: C) -> Self
            where
                C: Crossover<G, R> + Send + Sync + 'static,
            {
                self.core.crossover = Some(Box::new(crossover));
                self
            }

            /// Set the mutation operator. Without it, offspring are exact
            /// clones.
            #[must_use]
            pub fn mutate<M>(mut self, mutation: M) -> Self
            where
                M: Mutator<G, R> + Send + Sync + 'static,
            {
                self.core.mutation = Some(Box::new(mutation));
                self
            }

            /// Set the survival operator, which decides how the next
            /// generation is formed from the parents and the offspring
            /// (default: [`FitnessSurvival`] carrying one elite for scalar
            /// objectives, [`ParetoSurvival`] preserving the front for
            /// vector objectives).
            #[must_use]
            pub fn survive<S>(mut self, survival: S) -> Self
            where
                S: Survival<G, R, $objective> + 'static,
            {
                self.core.survival = Box::new(survival);
                self
            }

            /// Probability that crossover fires per breeding attempt
            /// (default `1.0`). Must be within `[0.0, 1.0]`.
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
                self.core.crossover_rate = rate;
                self
            }

            /// Probability that mutation fires per offspring (default
            /// `1.0`). Must be within `[0.0, 1.0]`.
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
                self.core.mutation_rate = rate;
                self
            }

            /// Update the crossover probability in place.
            ///
            /// Unlike the [`crossover_rate`](Self::crossover_rate) builder,
            /// this takes `&mut self` so the rate can be changed between
            /// generations, the hook adaptive schemes such as
            /// [`AdaptiveRates`](crate::converge::AdaptiveRates) need.
            ///
            /// # Panics
            ///
            /// Panics if `rate` is outside `[0.0, 1.0]` or not finite.
            pub fn set_crossover_rate(&mut self, rate: f64) {
                assert!(
                    rate.is_finite() && (0.0..=1.0).contains(&rate),
                    "crossover rate must be within [0, 1]"
                );
                self.core.crossover_rate = rate;
            }

            /// Update the mutation probability in place.
            ///
            /// Unlike the [`mutation_rate`](Self::mutation_rate) builder,
            /// this takes `&mut self` so the rate can be changed between
            /// generations, the hook adaptive schemes such as
            /// [`AdaptiveRates`](crate::converge::AdaptiveRates) need.
            ///
            /// # Panics
            ///
            /// Panics if `rate` is outside `[0.0, 1.0]` or not finite.
            pub fn set_mutation_rate(&mut self, rate: f64) {
                assert!(
                    rate.is_finite() && (0.0..=1.0).contains(&rate),
                    "mutation rate must be within [0, 1]"
                );
                self.core.mutation_rate = rate;
            }

            /// Shorthand for `.stop_when(MaxGenerations::new(max))`.
            #[must_use]
            pub fn max_generations(self, max: usize) -> Self {
                self.stop_when(MaxGenerations::new(max))
            }

            /// Shorthand for `.stop_when(SolutionFound)`.
            #[must_use]
            pub fn stop_on_solution(self) -> Self {
                self.stop_when(SolutionFound)
            }

            /// Shorthand for `.stop_when(MaxEvaluations::new(max))`.
            #[must_use]
            pub fn stop_on_evaluations(self, max: usize) -> Self {
                self.stop_when(MaxEvaluations::new(max))
            }

            /// Mark individuals satisfying `pred` as solutions: generations
            /// containing at least one report [`Generation::has_solution`]
            /// `true`, and [`stop_on_solution`](Self::stop_on_solution) then
            /// stops the run.
            #[must_use]
            pub fn solution_when<P>(mut self, pred: P) -> Self
            where
                P: Fn(&G) -> bool + Send + Sync + 'static,
            {
                self.core.solution_when = Some(Box::new(pred));
                self
            }

            /// Repair every bred offspring genome in place, after crossover
            /// and mutation but before fitness evaluation.
            ///
            /// Use this to enforce genome invariants the operators can
            /// break (a segment-swap crossover on a permutation, say):
            /// this hook is where a [`Genome`]-level repair capability is
            /// applied.
            ///
            /// The initial population is held to the same invariant: when
            /// this hook is configured, the seeds are repaired and
            /// re-evaluated before the first generation is bred or yielded,
            /// so a malformed seed can never be evaluated or carried
            /// forward. The re-evaluation pass is not counted in
            /// [`evaluations`](Self::evaluations) (seed evaluation never
            /// was). Elites skip repair: everything the engine breeds or
            /// keeps is already valid.
            ///
            /// ```
            /// use talgene::prelude::*;
            /// use rand::SeedableRng;
            /// use rand::rngs::StdRng;
            ///
            /// // Keep permutation genomes valid after any crossover.
            /// let fitness = |g: &Permutation| g.len() as f64;
            /// let evolver = Evolver::random(
            ///     16,
            ///     |rng| Permutation::random(8, rng),
            ///     fitness,
            ///     StdRng::seed_from_u64(0),
            /// )
            /// .repair(|g: &mut Permutation| {
            ///     if !g.is_valid() {
            ///         *g = Permutation::identity(g.len());
            ///     }
            /// });
            /// ```
            #[must_use]
            pub fn repair<P>(mut self, repair: P) -> Self
            where
                P: Fn(&mut G) + Send + Sync + 'static,
            {
                self.core.repair = Some(Box::new(repair));
                self.core.repair_pending = true;
                self
            }

            /// The current population (for inspection between generations).
            #[must_use]
            pub fn population(&self) -> &Population<G, $objective> {
                &self.core.population
            }

            /// Mutable access to the current population.
            ///
            /// Mostly used by the island model's migration
            /// ([`crate::island::Migrator`]) to inject immigrants;
            /// mutations take effect in the next generation. The mutation
            /// clones the population first when a handed-out generation
            /// still shares it, so generations already yielded are never
            /// affected.
            pub fn population_mut(&mut self) -> &mut Population<G, $objective> {
                Arc::make_mut(&mut self.core.population)
            }

            /// Whether the engine has exhausted its conditions (or been
            /// exhausted by iteration).
            #[must_use]
            pub const fn is_finished(&self) -> bool {
                self.core.finished
            }

            /// Objective evaluations the engine has spent so far (offspring
            /// only; the initial population is evaluated by the caller or
            /// by [`random`](Self::random) and is not counted).
            #[must_use]
            pub const fn evaluations(&self) -> usize {
                self.core.evaluations
            }
        }
    };
}

/// The genetic algorithm engine: a fluent builder and an iterator of
/// [`Generation`]s.
///
/// `G` is the genome, `F` the fitness function (`Fn(&G) -> f64`, higher is
/// better) and `R` the random number generator. For genuinely conflicting
/// objectives use [`MultiObjectiveEvolver`], which selects by dominance and
/// preserves the Pareto front instead of ranking by one number.
///
/// Build with [`Evolver::new`] or [`Evolver::random`], configure with the
/// consuming builder methods ([`Evolver::cross`], [`Evolver::mutate`],
/// [`Evolver::survive`], …), then either iterate generations or call
/// [`Evolver::run`].
///
/// # Defaults
///
/// - Selection: [`Tournament`] of size 2.
/// - Survival: [`FitnessSurvival`] carrying one elite.
/// - No crossover / no mutation until configured. Without a mutation
///   operator, no new genetic material ever enters the population:
///   offspring only clone or recombine existing genomes, so configure
///   at least [`Evolver::mutate`] for a run to search.
/// - `crossover_rate` / `mutation_rate`: `1.0` (operators fire whenever
///   configured).
/// - Termination: none; an evolver without a condition runs forever. Add
///   one with [`Evolver::max_generations`], [`Evolver::stop_on_solution`],
///   [`Evolver::stop_when`] or the fitness shorthands
///   ([`Evolver::stop_on_fitness`] and [`Evolver::stop_on_stagnation`]).
pub struct Evolver<G: Genome, F, R: Rng> {
    core: EngineCore<G, F, R, f64>,
    conditions: Vec<Box<dyn StopCondition<G> + Send + Sync>>,
    // Scalar bookkeeping: the best individual ever seen and the number of
    // consecutive generations that failed to beat it.
    best_ever: Option<Individual<G, f64>>,
    stagnation: usize,
}

impl<G: Genome, F, R: Rng> Evolver<G, F, R> {
    /// Create an evolver over an already-evaluated population.
    ///
    /// Panics (via [`Population::new`]) if the population is empty.
    pub fn new(population: Population<G, f64>, objective: F, rng: R) -> Self {
        Self {
            core: EngineCore {
                population: Arc::new(population),
                objective,
                rng,
                selector: Box::new(Tournament::new(2)),
                crossover: None,
                mutation: None,
                survival: Box::new(FitnessSurvival::new(1)),
                crossover_rate: 1.0,
                mutation_rate: 1.0,
                solution_when: None,
                repair: None,
                repair_pending: false,
                evaluations: 0,
                index: 0,
                finished: false,
                started: Instant::now(),
            },
            conditions: Vec::new(),
            best_ever: None,
            stagnation: 0,
        }
    }

    /// Add a termination condition. The run stops as soon as any condition
    /// fires.
    ///
    /// Any [`StopCondition`] over scalar generations works, including a
    /// [`StopWhen`] closure:
    ///
    /// ```
    /// use talgene::prelude::*;
    /// use rand::rngs::StdRng;
    /// use rand::SeedableRng;
    ///
    /// let fitness = |g: &Bits| g.count_ones() as f64;
    /// let mut evolver = Evolver::random(
    ///     16,
    ///     |rng| Bits::random(8, rng),
    ///     fitness,
    ///     StdRng::seed_from_u64(0),
    /// )
    /// .stop_when(StopWhen::new(|generation: &Generation<Bits>| {
    ///     generation.best_fitness() >= 8.0
    /// }));
    /// assert!(evolver.next().is_some());
    /// ```
    #[must_use]
    pub fn stop_when<C>(mut self, condition: C) -> Self
    where
        C: StopCondition<G> + Send + Sync + 'static,
    {
        self.conditions.push(Box::new(condition));
        self
    }

    /// Shorthand for `.stop_when(FitnessTarget::new(target))`.
    #[must_use]
    pub fn stop_on_fitness(self, target: f64) -> Self {
        self.stop_when(FitnessTarget::new(target))
    }

    /// Shorthand for `.stop_when(NoImprovement::new(limit))`.
    #[must_use]
    pub fn stop_on_stagnation(self, limit: usize) -> Self {
        self.stop_when(NoImprovement::new(limit))
    }

    /// Consume the evolver's generation-0 snapshot without yielding it.
    ///
    /// The island model starts every island from its evaluated initial
    /// population and never surfaces an evolver-level generation 0, so
    /// the first [`make_generation`](Self::make_generation) call must
    /// breed immediately instead of re-yielding the starting population.
    pub(crate) fn skip_initial_generation(&mut self) {
        self.core.index = 1;
    }
}

engine_api!(Evolver, f64);

impl<G: Genome, F, R: Rng> Evolver<G, F, R>
where
    F: Fn(&G) -> f64,
{
    /// Create an evolver over a fresh random population of `size`
    /// individuals drawn by `init` and evaluated with `objective`.
    pub fn random<I>(size: usize, init: I, objective: F, mut rng: R) -> Self
    where
        I: Fn(&mut R) -> G,
    {
        let population = Population::random(size, init, &objective, &mut rng);
        Self::new(population, objective, rng)
    }

    /// Crate-internal entry point: run the seed repair pass when a repair
    /// hook is configured and the seeds have not been repaired yet.
    /// Idempotent: the one-shot flag makes later calls no-ops.
    pub(crate) fn repair_seeds_if_pending(&mut self) {
        self.core.repair_seeds_if_pending();
    }

    /// Consume a finished population into a [`Generation`], updating the
    /// best-ever / stagnation bookkeeping and checking termination
    /// conditions.
    fn finish_generation(&mut self, population: Arc<Population<G, f64>>) -> Generation<G> {
        let best = population.fittest();
        let stagnant = self
            .best_ever
            .as_ref()
            .is_some_and(|prev| *best.objective() <= *prev.objective());
        if !stagnant {
            self.best_ever = Some(best.clone());
        }
        self.stagnation = if stagnant { self.stagnation + 1 } else { 0 };

        let has_solution = self.core.has_solution(&population);
        let generation = Generation::new(
            self.core.index,
            population,
            self.best_ever.clone(),
            self.stagnation,
            self.core.evaluations,
            has_solution,
        );
        self.core.index += 1;
        self.check_finished(&generation);
        generation
    }

    /// Mark the run finished as soon as any termination condition fires on
    /// `generation`.
    fn check_finished(&mut self, generation: &Generation<G>) {
        if self.conditions.iter().any(|c| c.stop(generation)) {
            self.core.finished = true;
        }
    }
}

#[cfg(not(feature = "rayon"))]
impl<G: Genome, F, R: Rng> Evolver<G, F, R>
where
    F: Fn(&G) -> f64,
{
    /// Produce the next generation, evaluating offspring serially.
    pub(crate) fn make_generation(&mut self) -> Generation<G> {
        self.core.repair_seeds_if_pending();
        if self.core.index == 0 {
            // Share the starting population with the generation: the
            // engine keeps its handle, no deep clone needed.
            let population = Arc::clone(&self.core.population);
            return self.finish_generation(population);
        }
        let population = self.core.next_population();
        self.finish_generation(population)
    }

    /// Run the genetic algorithm to completion and return the result.
    ///
    /// Iterates until a condition fires. The result carries the last
    /// generation, the best individual ever seen, the generation count,
    /// the objective evaluations spent and the wall-clock duration.
    ///
    /// # Panics
    ///
    /// Never panics on its own, but loops forever if no termination
    /// condition was configured.
    pub fn run(mut self) -> RunResult<G> {
        let started = self.core.started;
        let mut last: Option<Generation<G>> = None;
        while !self.core.finished {
            last = Some(self.make_generation());
        }
        let generation = last.expect("an evolver always yields its initial generation");
        RunResult::new(
            generation,
            self.best_ever
                .expect("best_ever set with the first generation"),
            self.core.index,
            self.core.evaluations,
            started.elapsed(),
        )
    }
}

#[cfg(not(feature = "rayon"))]
impl<G: Genome, F, R: Rng> Iterator for Evolver<G, F, R>
where
    F: Fn(&G) -> f64,
{
    type Item = Generation<G>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.core.finished {
            return None;
        }
        Some(self.make_generation())
    }
}

#[cfg(feature = "rayon")]
impl<G: Genome, F, R: Rng> Evolver<G, F, R>
where
    F: Fn(&G) -> f64 + Sync,
{
    /// Produce the next generation, evaluating offspring genomes in
    /// parallel with rayon.
    pub(crate) fn make_generation(&mut self) -> Generation<G> {
        self.core.repair_seeds_if_pending();
        if self.core.index == 0 {
            // Share the starting population with the generation: the
            // engine keeps its handle, no deep clone needed.
            let population = Arc::clone(&self.core.population);
            return self.finish_generation(population);
        }
        let population = self.core.next_population();
        self.finish_generation(population)
    }

    /// Run the genetic algorithm to completion and return the result.
    ///
    /// Iterates until a condition fires, evaluating each generation's
    /// offspring in parallel (requires the `rayon` feature and a `Sync`
    /// objective function).
    ///
    /// # Panics
    ///
    /// Never panics on its own, but loops forever if no termination
    /// condition was configured.
    pub fn run(mut self) -> RunResult<G> {
        let started = self.core.started;
        let mut last: Option<Generation<G>> = None;
        while !self.core.finished {
            last = Some(self.make_generation());
        }
        let generation = last.expect("an evolver always yields its initial generation");
        RunResult::new(
            generation,
            self.best_ever
                .expect("best_ever set with the first generation"),
            self.core.index,
            self.core.evaluations,
            started.elapsed(),
        )
    }
}

#[cfg(feature = "rayon")]
impl<G: Genome, F, R: Rng> Iterator for Evolver<G, F, R>
where
    F: Fn(&G) -> f64 + Sync,
{
    type Item = Generation<G>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.core.finished {
            return None;
        }
        Some(self.make_generation())
    }
}

/// Multi-objective evolution: a fluent builder and an iterator of
/// [`Generation`]s over vector objectives.
///
/// `G` is the genome, `F` the vector objective (`Fn(&G) -> Vec<f64>`,
/// every component maximized) and `R` the random number generator. This is
/// the multi-objective counterpart of [`Evolver`]: the same builders, the
/// same iteration, the same `run`, but selection and survivor selection
/// work by Pareto dominance instead of a single fitness number.
///
/// Build with [`MultiObjectiveEvolver::new`] or
/// [`MultiObjectiveEvolver::random`], configure with the consuming builder
/// methods [`Evolver`] offers, then either iterate generations or call
/// [`MultiObjectiveEvolver::run`].
///
/// # Defaults
///
/// - Selection: [`ParetoTournament`] of size 2.
/// - Survival: [`ParetoSurvival`] preserving the Pareto front of parents
///   and offspring (`front_elitism` on).
/// - No crossover / no mutation until configured. Without a mutation
///   operator, no new genetic material ever enters the population:
///   offspring only clone or recombine existing genomes, so configure
///   at least [`MultiObjectiveEvolver::mutate`] for a run to search.
/// - `crossover_rate` / `mutation_rate`: `1.0` (operators fire whenever
///   configured).
/// - Termination: none; an evolver without a condition runs forever. Add
///   one with [`MultiObjectiveEvolver::max_generations`],
///   [`MultiObjectiveEvolver::stop_on_solution`] or
///   [`MultiObjectiveEvolver::stop_when`].
pub struct MultiObjectiveEvolver<G: Genome, F, R: Rng> {
    core: EngineCore<G, F, R, Vec<f64>>,
    conditions: Vec<Box<dyn ParetoStopCondition<G> + Send + Sync>>,
}

impl<G: Genome, F, R: Rng> MultiObjectiveEvolver<G, F, R> {
    /// Create an evolver over an already-evaluated population.
    ///
    /// Panics (via [`Population::new`]) if the population is empty.
    pub fn new(population: Population<G, Vec<f64>>, objective: F, rng: R) -> Self {
        Self {
            core: EngineCore {
                population: Arc::new(population),
                objective,
                rng,
                selector: Box::new(ParetoTournament::new(2)),
                crossover: None,
                mutation: None,
                survival: Box::new(ParetoSurvival::new(true)),
                crossover_rate: 1.0,
                mutation_rate: 1.0,
                solution_when: None,
                repair: None,
                repair_pending: false,
                evaluations: 0,
                index: 0,
                finished: false,
                started: Instant::now(),
            },
            conditions: Vec::new(),
        }
    }

    /// Add a termination condition. The run stops as soon as any condition
    /// fires.
    ///
    /// Any [`ParetoStopCondition`] works, including a [`StopWhen`] closure
    /// over Pareto generations:
    ///
    /// ```
    /// use talgene::multiobjective::MultiObjectiveEvolver;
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
    /// .stop_when(StopWhen::new(|generation: &ParetoGeneration<Bits>| {
    ///     generation.front_size() >= 1
    /// }));
    /// assert!(evolver.next().is_some());
    /// ```
    #[must_use]
    pub fn stop_when<C>(mut self, condition: C) -> Self
    where
        C: ParetoStopCondition<G> + Send + Sync + 'static,
    {
        self.conditions.push(Box::new(condition));
        self
    }
}

engine_api!(MultiObjectiveEvolver, Vec<f64>);

impl<G: Genome, F, R: Rng> MultiObjectiveEvolver<G, F, R>
where
    F: Fn(&G) -> Vec<f64>,
{
    /// Create an evolver over a fresh random population of `size`
    /// individuals drawn by `init` and evaluated with `objective`.
    pub fn random<I>(size: usize, init: I, objective: F, mut rng: R) -> Self
    where
        I: Fn(&mut R) -> G,
    {
        let population = Population::random(size, init, &objective, &mut rng);
        Self::new(population, objective, rng)
    }

    /// Consume a finished population into a [`ParetoGeneration`], computing
    /// the Pareto front and checking termination conditions. Vector
    /// objectives have no best-ever tracking: there is no total order to
    /// track.
    fn finish_generation(
        &mut self,
        population: Arc<Population<G, Vec<f64>>>,
    ) -> ParetoGeneration<G> {
        let has_solution = self.core.has_solution(&population);
        let front = pareto_front_of(&population);
        let generation = ParetoGeneration::new(
            self.core.index,
            population,
            front,
            self.core.evaluations,
            has_solution,
        );
        self.core.index += 1;
        self.check_finished(&generation);
        generation
    }

    /// Mark the run finished as soon as any termination condition fires on
    /// `generation`.
    fn check_finished(&mut self, generation: &ParetoGeneration<G>) {
        if self.conditions.iter().any(|c| c.stop(generation)) {
            self.core.finished = true;
        }
    }
}

#[cfg(not(feature = "rayon"))]
impl<G: Genome, F, R: Rng> MultiObjectiveEvolver<G, F, R>
where
    F: Fn(&G) -> Vec<f64>,
{
    /// Produce the next generation, evaluating offspring serially.
    pub(crate) fn make_generation(&mut self) -> ParetoGeneration<G> {
        self.core.repair_seeds_if_pending();
        if self.core.index == 0 {
            // Share the starting population with the generation: the
            // engine keeps its handle, no deep clone needed.
            let population = Arc::clone(&self.core.population);
            return self.finish_generation(population);
        }
        let population = self.core.next_population();
        self.finish_generation(population)
    }

    /// Run the multi-objective evolution to completion and return the
    /// result.
    ///
    /// Iterates until a condition fires. The result carries the last
    /// generation, the final Pareto front, the generation count, the
    /// objective evaluations spent and the wall-clock duration.
    ///
    /// # Panics
    ///
    /// Never panics on its own, but loops forever if no termination
    /// condition was configured.
    pub fn run(mut self) -> ParetoRunResult<G> {
        let started = self.core.started;
        let mut last: Option<ParetoGeneration<G>> = None;
        while !self.core.finished {
            last = Some(self.make_generation());
        }
        let generation = last.expect("an evolver always yields its initial generation");
        let front: Vec<Individual<G, Vec<f64>>> = generation
            .front_individuals()
            .into_iter()
            .cloned()
            .collect();
        ParetoRunResult::new(
            generation,
            front,
            self.core.index,
            self.core.evaluations,
            started.elapsed(),
        )
    }
}

#[cfg(not(feature = "rayon"))]
impl<G: Genome, F, R: Rng> Iterator for MultiObjectiveEvolver<G, F, R>
where
    F: Fn(&G) -> Vec<f64>,
{
    type Item = ParetoGeneration<G>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.core.finished {
            return None;
        }
        Some(self.make_generation())
    }
}

#[cfg(feature = "rayon")]
impl<G: Genome, F, R: Rng> MultiObjectiveEvolver<G, F, R>
where
    F: Fn(&G) -> Vec<f64> + Sync,
{
    /// Produce the next generation, evaluating offspring genomes in
    /// parallel with rayon.
    pub(crate) fn make_generation(&mut self) -> ParetoGeneration<G> {
        self.core.repair_seeds_if_pending();
        if self.core.index == 0 {
            // Share the starting population with the generation: the
            // engine keeps its handle, no deep clone needed.
            let population = Arc::clone(&self.core.population);
            return self.finish_generation(population);
        }
        let population = self.core.next_population();
        self.finish_generation(population)
    }

    /// Run the multi-objective evolution to completion and return the
    /// result.
    ///
    /// Iterates until a condition fires, evaluating each generation's
    /// offspring in parallel (requires the `rayon` feature and a `Sync`
    /// objective function).
    ///
    /// # Panics
    ///
    /// Never panics on its own, but loops forever if no termination
    /// condition was configured.
    pub fn run(mut self) -> ParetoRunResult<G> {
        let started = self.core.started;
        let mut last: Option<ParetoGeneration<G>> = None;
        while !self.core.finished {
            last = Some(self.make_generation());
        }
        let generation = last.expect("an evolver always yields its initial generation");
        let front: Vec<Individual<G, Vec<f64>>> = generation
            .front_individuals()
            .into_iter()
            .cloned()
            .collect();
        ParetoRunResult::new(
            generation,
            front,
            self.core.index,
            self.core.evaluations,
            started.elapsed(),
        )
    }
}

#[cfg(feature = "rayon")]
impl<G: Genome, F, R: Rng> Iterator for MultiObjectiveEvolver<G, F, R>
where
    F: Fn(&G) -> Vec<f64> + Sync,
{
    type Item = ParetoGeneration<G>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.core.finished {
            return None;
        }
        Some(self.make_generation())
    }
}

#[cfg(test)]
mod tests {
    // Tests use exactly representable values, so small index casts are
    // intentional and strict float comparisons are safe (the objective
    // values under test are bit counts).
    #![allow(clippy::cast_precision_loss, clippy::float_cmp)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::Bits;
    use crate::genome::Seq;
    use crate::operators::{BitFlip, SinglePoint, Tournament};

    fn onemax(g: &Bits) -> f64 {
        g.count_ones() as f64
    }

    fn evolver(max: usize) -> Evolver<Bits, fn(&Bits) -> f64, StdRng> {
        let rng = StdRng::seed_from_u64(123);
        Evolver::random(
            32,
            |rng| Bits::random(20, rng),
            onemax as fn(&Bits) -> f64,
            rng,
        )
        .cross(SinglePoint)
        .mutate(BitFlip)
        .survive(FitnessSurvival::new(1))
        .max_generations(max)
    }

    #[test]
    fn first_generation_is_the_initial_population() {
        let mut ev = evolver(5);
        let gen0 = ev.next().expect("first generation");
        assert_eq!(gen0.index(), 0);
        assert_eq!(gen0.population().len(), 32);
        assert_eq!(gen0.stagnation(), 0);
        assert!(!gen0.has_solution());
    }

    #[test]
    fn max_generations_yields_exactly_n() {
        let mut ev = evolver(7);
        let count = ev.by_ref().count();
        assert_eq!(count, 7, "generations 0..=6 inclusive");
        assert!(ev.is_finished());
        assert!(ev.next().is_none());
    }

    #[test]
    fn population_size_is_preserved() {
        let mut ev = evolver(4);
        for generation in &mut ev {
            assert_eq!(generation.population().len(), 32);
        }
    }

    #[test]
    fn elitism_preserves_the_best_individual() {
        let mut ev = evolver(6);
        let first_best = ev.next().expect("gen 0").best_ever().clone();
        for generation in &mut ev {
            let carried = generation
                .population()
                .individuals()
                .iter()
                .any(|i| i.genome() == first_best.genome());
            assert!(
                carried,
                "elite must survive into generation {}",
                generation.index()
            );
        }
    }

    #[test]
    fn default_selection_is_fitness_aware() {
        // The scalar default must apply selection pressure: a tournament
        // of 2 over a two-individual population sees both individuals on
        // every draw, so the fitter one always wins.
        let pop = Population::new(vec![
            Individual::new(Bits::from_bools(&[false; 4]), 1.0),
            Individual::new(Bits::from_bools(&[true; 4]), 9.0),
        ]);
        // Mirrors the default selection a fresh scalar `Evolver` starts with.
        let selector: Box<dyn Selector<Bits, StdRng>> = Box::new(Tournament::new(2));
        let mut rng = StdRng::seed_from_u64(21);
        for _ in 0..20 {
            assert_eq!(*selector.select(&pop, &mut rng).objective(), 9.0);
        }
    }

    #[test]
    fn defaults_search_without_explicit_configuration() {
        // Regression: the bare builder (no explicit selection or elitism)
        // must still apply fitness pressure. The old defaults (uniform
        // selection, no elitism, every offspring surviving) culled nobody
        // by fitness, so runs never improved over the seed population.
        for seed in 0..3 {
            let result = Evolver::random(
                32,
                |rng| Bits::random(20, rng),
                onemax as fn(&Bits) -> f64,
                StdRng::seed_from_u64(seed),
            )
            .cross(SinglePoint)
            .mutate(BitFlip)
            .max_generations(150)
            .run();
            assert!(
                *result.best().objective() >= 16.0,
                "seed {seed}: a default-configured GA must improve 20-bit OneMax, got {}",
                *result.best().objective()
            );
        }
    }

    #[test]
    fn repair_hook_repairs_and_reevaluates_seeds() {
        // Seeds are evaluated at construction, before any hook exists,
        // so a malformed seed with a fabricated objective must be
        // repaired and re-evaluated before generation 0 is yielded: the
        // hook forces bit 0 on, and the fabricated 42.0 may never reach
        // the best-ever tracking.
        let malformed = Bits::from_bools(&[false, true, false, false, false, false, false, false]);
        let population = Population::new(vec![
            Individual::new(malformed, 42.0),
            Individual::new(Bits::from_bools(&[true; 8]), 8.0),
        ]);
        let mut ev = Evolver::new(
            population,
            onemax as fn(&Bits) -> f64,
            StdRng::seed_from_u64(31),
        )
        .repair(|g: &mut Bits| g.set(0, true))
        .max_generations(2);

        let gen0 = ev.next().expect("gen 0");
        assert!(
            gen0.population().iter().all(|i| i.genome().get(0)),
            "seeds must be repaired before generation 0"
        );
        // Re-evaluation: repaired bit 0 plus the pre-existing bit 1
        // give 2 ones, replacing the fabricated 42.0.
        assert_eq!(*gen0.population().individuals()[0].objective(), 2.0);
        assert_eq!(
            *gen0.best_ever().objective(),
            8.0,
            "the fabricated objective must never enter best_ever"
        );

        // The rest of the run breeds normally; the seed pass itself is
        // not counted in the evaluation budget (population 2 with the
        // default elitism 1: one offspring in generation 1).
        ev.by_ref().count();
        assert_eq!(ev.evaluations(), 1);
    }

    #[test]
    fn seeds_are_trusted_without_a_repair_hook() {
        // Contract: without a configured hook the engine never touches
        // the seed population; its validity is the caller's.
        let population = Population::new(vec![
            Individual::new(Bits::from_bools(&[false; 8]), 42.0),
            Individual::new(Bits::from_bools(&[true; 8]), 8.0),
        ]);
        let mut ev = Evolver::new(
            population,
            onemax as fn(&Bits) -> f64,
            StdRng::seed_from_u64(31),
        )
        .max_generations(1);
        let gen0 = ev.next().expect("gen 0");
        assert_eq!(*gen0.population().individuals()[0].objective(), 42.0);
    }

    #[test]
    fn population_mut_leaves_yielded_generations_unchanged() {
        // Generations share the engine's population until they are the
        // only handle to it, so `population_mut` must copy on write:
        // an immigrant injected here may not reach a generation already
        // handed out.
        let mut ev = evolver(5);
        let gen0 = ev.next().expect("first generation");
        let before: Vec<f64> = gen0.population().iter().map(|i| *i.objective()).collect();

        let genome = ev.population().individuals()[0].genome().clone();
        ev.population_mut()
            .replace(0, Individual::new(genome, -1.0));

        let after: Vec<f64> = gen0.population().iter().map(|i| *i.objective()).collect();
        assert_eq!(
            before, after,
            "yielded generation must not see the mutation"
        );
        assert_eq!(
            *ev.population().individuals()[0].objective(),
            -1.0,
            "the engine must see the mutation"
        );
    }

    #[test]
    fn onemax_converges_to_optimum() {
        let result = evolver(300).run();
        assert!(
            *result.best().objective() >= 19.0,
            "OneMax over 20 bits must nearly converge within 300 generations, got {}",
            *result.best().objective()
        );
        assert!(result.generations_run() >= 2);
    }

    #[test]
    fn fitness_target_stops_early() {
        let mut ev = evolver(10_000).stop_on_fitness(20.0);
        let last = ev.by_ref().last().expect("some generations");
        assert!(last.best_fitness() >= 20.0);
        assert!(ev.is_finished());
        assert!(last.index() < 10_000);
    }

    #[test]
    fn stagnation_counter_increments_without_improvement() {
        // Fitness always 0: no improvement ever, stagnation grows each gen.
        let rng = StdRng::seed_from_u64(9);
        let flat = |_g: &Bits| 0.0;
        let mut ev = Evolver::random(8, |rng| Bits::random(6, rng), flat, rng)
            .mutate(BitFlip)
            .stop_on_stagnation(3);
        let gens: Vec<_> = ev.by_ref().take(10).collect();
        assert_eq!(gens.len(), 4, "stops after 3 stagnant generations + gen 0");
        assert_eq!(gens[3].stagnation(), 3);
    }

    #[test]
    fn solution_found_predicate_and_stop() {
        let mut ev = evolver(500)
            .solution_when(|g: &Bits| g.count_ones() >= 18)
            .stop_on_solution();
        let mut found_at = None;
        for generation in &mut ev {
            if generation.has_solution() {
                found_at = Some(generation.index());
                break;
            }
        }
        let idx = found_at.expect("OneMax must find an 18-ones genome");
        assert!(ev.is_finished(), "stop_on_solution must end the run");
        assert!(idx < 500);
    }

    #[test]
    fn stop_when_closure_condition() {
        let mut ev = evolver(1_000).stop_when(StopWhen::new(|generation: &Generation<Bits>| {
            generation.best_fitness() >= 19.0
        }));
        let last = ev.by_ref().last().expect("generations");
        assert!(last.best_fitness() >= 19.0);
        assert!(ev.is_finished());
    }

    #[test]
    fn run_result_reports_best_and_timing() {
        let result = evolver(50).run();
        assert!(*result.best().objective() >= 15.0);
        assert!(result.elapsed() < Duration::from_secs(10));
        assert_eq!(result.generations_run(), 50);
        assert!(result.generation().best_fitness() <= *result.best().objective());
    }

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
    #[should_panic(expected = "within [0, 1]")]
    fn crossover_rate_out_of_bounds_panics() {
        let ev = evolver(2);
        let _ = ev.crossover_rate(1.5);
    }

    #[test]
    #[should_panic(expected = "within [0, 1]")]
    fn mutation_rate_nan_panics() {
        let ev = evolver(2);
        let _ = ev.mutation_rate(f64::NAN);
    }

    #[test]
    fn selection_operator_is_applied() {
        // Tournament(16) on a population of 16 always picks the fittest as
        // parent; with elitism the best fitness can only improve.
        let rng = StdRng::seed_from_u64(55);
        let mut ev = Evolver::random(16, |rng| Bits::random(10, rng), onemax, rng)
            .select(Tournament::new(16))
            .mutate(BitFlip)
            .survive(FitnessSurvival::new(1))
            .max_generations(20);
        let mut prev = f64::NEG_INFINITY;
        for generation in &mut ev {
            let best = generation.best_fitness();
            assert!(best >= prev, "tournament + elitism must be monotone");
            prev = best;
        }
    }

    #[test]
    fn evaluations_count_bred_offspring() {
        // Population 32 with elitism 1 breeds exactly 31 genomes per
        // generation (crossover and mutation do not change the count).
        let mut ev = evolver(5);
        let mut last = None;
        for generation in &mut ev {
            last = Some(generation);
        }
        let last = last.expect("generations");
        assert_eq!(last.index(), 4);
        assert_eq!(last.evaluations(), 4 * 31);
        assert_eq!(ev.evaluations(), 4 * 31);
    }

    #[test]
    fn first_generation_has_spent_nothing() {
        let mut ev = evolver(3);
        let gen0 = ev.next().expect("first generation");
        assert_eq!(gen0.evaluations(), 0);
        assert_eq!(ev.evaluations(), 0);
    }

    #[test]
    fn max_evaluations_stops_the_run() {
        // Population 8 with the default elitism and no crossover: the
        // elite survives untouched and exactly 7 offspring are evaluated
        // per generation, so a budget of 20 fires during generation 3
        // (21 >= 20).
        let rng = StdRng::seed_from_u64(21);
        let result = Evolver::random(8, |rng| Bits::random(6, rng), onemax, rng)
            .mutate(BitFlip)
            .stop_on_evaluations(20)
            .run();
        assert_eq!(result.generations_run(), 4, "generations 0..=3");
        assert_eq!(result.evaluations(), 21);
        assert_eq!(result.generation().evaluations(), 21);
    }

    #[test]
    #[should_panic(expected = "at least 1")]
    fn max_evaluations_zero_panics() {
        let _ = MaxEvaluations::new(0);
    }

    #[test]
    fn repair_hook_constrains_bred_offspring() {
        // Bit 0 is "forbidden": fitness penalises it heavily, and the
        // repair hook clears it on every bred genome, so no generation
        // may ever see a penalised best.
        let fitness = |g: &Bits| g.count_ones() as f64 - if g.genes()[0] { 1000.0 } else { 0.0 };
        let clear_bit0 = |g: &mut Bits| {
            if g.genes()[0] {
                let mut genes = g.genes().to_vec();
                genes[0] = false;
                *g = Bits::from_bools(&genes);
            }
        };
        let rng = StdRng::seed_from_u64(31);
        let result = Evolver::random(16, |rng| Bits::random(8, rng), fitness, rng)
            .cross(SinglePoint)
            .mutate(BitFlip)
            .repair(clear_bit0)
            .max_generations(100)
            .run();
        assert!(
            !result.best().genome().genes()[0],
            "repaired best must have bit 0 cleared"
        );
        assert!(
            *result.best().objective() <= 7.0,
            "no penalised genome may win, got {}",
            *result.best().objective()
        );
    }

    #[test]
    fn repair_hook_applies_without_crossover() {
        // Mutated clones go through the same repair path.
        let fitness = |g: &Bits| g.count_ones() as f64 - if g.genes()[0] { 1000.0 } else { 0.0 };
        let clear_bit0 = |g: &mut Bits| {
            let mut genes = g.genes().to_vec();
            genes[0] = false;
            *g = Bits::from_bools(&genes);
        };
        let rng = StdRng::seed_from_u64(32);
        let result = Evolver::random(16, |rng| Bits::random(8, rng), fitness, rng)
            .mutate(BitFlip)
            .repair(clear_bit0)
            .max_generations(50)
            .run();
        assert!(*result.best().objective() <= 7.0);
        for generation in result.generation().population() {
            assert!(!generation.genome().genes()[0]);
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn rayon_iterator_produces_generations() {
        let rng = StdRng::seed_from_u64(77);
        let fitness = |g: &Bits| g.count_ones() as f64;
        let mut ev = Evolver::random(32, |rng| Bits::random(20, rng), fitness, rng)
            .cross(SinglePoint)
            .mutate(BitFlip)
            .survive(FitnessSurvival::new(1))
            .max_generations(10);
        // Exercises the rayon-gated Iterator impl (F: Sync).
        let count = ev.by_ref().count();
        assert_eq!(count, 10);
    }
}
