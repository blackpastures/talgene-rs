//! The island model: several [`Evolver`]s ("islands") evolving independent
//! populations in lockstep, optionally exchanging their best individuals
//! through a [`Migrator`] every [`migration_period`](Islands::migration_period)
//! generations.
//!
//! Independent islands explore different regions of the search space;
//! periodic migration re-injects found improvements, which typically speeds
//! convergence compared to a single population of the same total size — at
//! the cost of some duplicated work.
//!
//! # Example
//!
//! ```
//! use talgene::prelude::*;
//!
//! let fitness = |g: &Bits| g.count_ones() as f64;
//! let result = Islands::new(3, 24, |rng| Bits::random(16, rng), fitness, StdRng::seed_from_u64(5))
//!     .configure(|ev| {
//!         ev.select(Tournament::new(3))
//!             .cross(SinglePoint)
//!             .mutate(BitFlip)
//!             .elitism(1)
//!     })
//!     .migration(ClockwiseMigration::new(0.9))
//!     .max_generations(150)
//!     .run();
//!
//! assert!(result.best().fitness() >= 12.0);
//! ```
//!
//! # Migration semantics
//!
//! A migration round replaces one *random* member of each receiving island
//! with a clone of a donor's best individual (clones carry their cached
//! fitness, which stays valid because fitness is a pure function of the
//! genome). Implement [`Migrator`] for your own policy, or use the built-ins
//! [`ClockwiseMigration`] (ring topology) and [`RandomMigration`] (shuffled
//! donors), mixed with [`MetaMigration`].
//!
//! With the `rayon` feature enabled, islands are stepped in parallel (the
//! fitness function must then be `Send + Sync` and the RNG `Send`).

use std::fmt;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand::seq::SliceRandom;

use crate::evolve::{
    Criterion, Evolver, FitnessTarget, Generation, MaxGenerations, NoImprovement, RunResult,
    SolutionFound,
};
use crate::genome::Genome;
use crate::individual::{Individual, Population};

/// Default number of generations between migration rounds.
const DEFAULT_MIGRATION_PERIOD: usize = 10;

/// A mutable view of one island during a migration round.
///
/// Handed to [`Migrator::migrate`]; one view per island, in island order.
pub struct Island<'a, G: Genome> {
    population: &'a mut Population<G>,
}

impl<'a, G: Genome> Island<'a, G> {
    pub(crate) fn new(population: &'a mut Population<G>) -> Self {
        Self { population }
    }

    /// The island's current population.
    #[must_use]
    pub fn population(&self) -> &Population<G> {
        self.population
    }

    /// Mutable access to the island's population (use [`Population::replace`]
    /// to inject immigrants).
    pub fn population_mut(&mut self) -> &mut Population<G> {
        self.population
    }
}

/// A migration policy: distributes donors among the islands after each
/// migration round.
///
/// `bests` holds, in island order, a clone of each island's fittest
/// individual *before* the round; `islands` are the populations to modify,
/// in the same order. Replacements are gated per island by the RNG draw —
/// implementations decide the policy (who receives what, and where the
/// immigrant lands).
pub trait Migrator<G: Genome, R: Rng>: fmt::Debug + Send + Sync {
    /// Perform one migration round.
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [Island<'_, G>], rng: &mut R);
}

/// Clockwise migration: every island receives the best individual of its
/// **left** neighbour (ring topology), replacing a random member of the
/// receiving island with probability `probability`.
///
/// With `probability = 1.0` each island's best is propagated around the
/// ring every round.
#[derive(Clone, Copy, Debug)]
pub struct ClockwiseMigration {
    probability: f64,
}

impl ClockwiseMigration {
    /// Create a clockwise migration policy.
    ///
    /// # Panics
    ///
    /// Panics if `probability` is not in `[0, 1]`.
    #[must_use]
    pub const fn new(probability: f64) -> Self {
        assert!(
            probability >= 0.0 && probability <= 1.0,
            "migration probability must be in [0, 1]"
        );
        Self { probability }
    }

    /// The per-island replacement probability.
    #[must_use]
    pub const fn probability(&self) -> f64 {
        self.probability
    }
}

impl<G: Genome, R: Rng> Migrator<G, R> for ClockwiseMigration {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [Island<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 {
            return;
        }
        for (i, island) in islands.iter_mut().enumerate() {
            if rng.random::<f64>() < self.probability {
                // Left neighbour: island `i - 1`, wrapping around.
                let donor = &bests[(i + n - 1) % n];
                let idx = rng.random_range(0..island.population().len());
                island.population_mut().replace(idx, donor.clone());
            }
        }
    }
}

/// Random migration: the donors (each island's best individual) are shuffled
/// and dealt out — island `i` receives `shuffled[i]`, replacing a random
/// member with probability `probability`.
///
/// Unlike [`ClockwiseMigration`], the donor graph changes every round.
#[derive(Clone, Copy, Debug)]
pub struct RandomMigration {
    probability: f64,
}

impl RandomMigration {
    /// Create a random migration policy.
    ///
    /// # Panics
    ///
    /// Panics if `probability` is not in `[0, 1]`.
    #[must_use]
    pub const fn new(probability: f64) -> Self {
        assert!(
            probability >= 0.0 && probability <= 1.0,
            "migration probability must be in [0, 1]"
        );
        Self { probability }
    }

    /// The per-island replacement probability.
    #[must_use]
    pub const fn probability(&self) -> f64 {
        self.probability
    }
}

impl<G: Genome, R: Rng> Migrator<G, R> for RandomMigration {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [Island<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 {
            return;
        }
        let mut donors: Vec<Individual<G>> = bests.to_vec();
        donors.shuffle(rng);
        for (island, donor) in islands.iter_mut().zip(donors) {
            if rng.random::<f64>() < self.probability {
                let idx = rng.random_range(0..island.population().len());
                island.population_mut().replace(idx, donor);
            }
        }
    }
}

/// Meta migration: picks one of several [`Migrator`]s uniformly at random
/// per migration round.
pub struct MetaMigration<G: Genome, R: Rng> {
    operators: Vec<Box<dyn Migrator<G, R> + Send + Sync>>,
}

// Manual impl: the derive would add an `R: Debug` bound that the `Migrator`
// supertrait then demands at every use site.
impl<G: Genome, R: Rng> fmt::Debug for MetaMigration<G, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetaMigration")
            .field("operators", &self.operators)
            .finish()
    }
}

impl<G: Genome, R: Rng> MetaMigration<G, R> {
    /// Create a meta-migration from a non-empty list of operators.
    ///
    /// # Panics
    ///
    /// Panics if `operators` is empty.
    #[must_use]
    pub fn new(operators: Vec<Box<dyn Migrator<G, R> + Send + Sync>>) -> Self {
        assert!(
            !operators.is_empty(),
            "meta migration needs at least one operator"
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

impl<G: Genome, R: Rng> Migrator<G, R> for MetaMigration<G, R> {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [Island<'_, G>], rng: &mut R) {
        let idx = rng.random_range(0..self.operators.len());
        self.operators[idx].migrate(bests, islands, rng);
    }
}

/// The island model: `num_islands` independent [`Evolver`]s of `size`
/// individuals each, bred in lockstep and optionally connected by a
/// [`Migrator`].
///
/// Each island gets its own RNG stream (derived from `rng` via
/// [`SeedableRng`]), its own copy of the fitness function (which must be
/// [`Clone`] — every closure capturing cloneable data is), and its own
/// operator configuration via [`configure`](Self::configure).
///
/// The island model is an [`Iterator`] of merged [`Generation`]s: generation
/// 0 is the initial split, every later generation shows *all* islands after
/// one synchronized step (post-migration when a round was due). Termination
/// criteria see the merged view, so [`max_generations`](Self::max_generations)
/// counts synchronized generations across all islands.
pub struct Islands<G: Genome, F, R: Rng + SeedableRng> {
    evolvers: Vec<Evolver<G, F, R>>,
    migrator: Option<Box<dyn Migrator<G, R> + Send + Sync>>,
    migration_period: usize,
    /// Master RNG, kept for migration draws (the islands have their own).
    rng: R,
    criteria: Vec<Box<dyn Criterion<G> + Send + Sync>>,
    #[allow(clippy::type_complexity)] // boxed solution predicate; see `solution_when`
    solution_when: Option<Box<dyn Fn(&G) -> bool + Send + Sync>>,
    best_ever: Option<Individual<G>>,
    stagnation: usize,
    index: usize,
    finished: bool,
    started: Instant,
}

impl<G: Genome, F, R: Rng + SeedableRng> Islands<G, F, R> {
    /// Create `num_islands` islands of `size` individuals each, drawn by
    /// `init` and evaluated with `fitness`.
    ///
    /// The master `rng` is split into one independent stream per island;
    /// whatever is left of it drives the migration draws.
    ///
    /// # Panics
    ///
    /// Panics if `num_islands < 1` or `size < 1` (an island needs at least
    /// one individual).
    pub fn new<I>(num_islands: usize, size: usize, init: I, fitness: F, rng: R) -> Self
    where
        I: Fn(&mut R) -> G,
        F: Fn(&G) -> f64 + Clone,
    {
        assert!(num_islands >= 1, "island model needs at least one island");
        let mut rng = rng;
        let evolvers = (0..num_islands)
            .map(|_| {
                let sub_rng = R::seed_from_u64(rng.random::<u64>());
                Evolver::random(size, &init, fitness.clone(), sub_rng)
            })
            .collect();

        Self {
            evolvers,
            migrator: None,
            migration_period: DEFAULT_MIGRATION_PERIOD,
            rng,
            criteria: Vec::new(),
            solution_when: None,
            best_ever: None,
            stagnation: 0,
            index: 0,
            finished: false,
            started: Instant::now(),
        }
    }

    /// Configure **every** island's evolver with `f`.
    ///
    /// The closure runs once per island, so operators constructed inside it
    /// (e.g. `Tournament::new(3)`) are per-island instances:
    ///
    /// ```
    /// use talgene::prelude::*;
    ///
    /// let fitness = |g: &Bits| g.count_ones() as f64;
    /// let islands = Islands::new(2, 16, |rng| Bits::random(8, rng), fitness, StdRng::seed_from_u64(1))
    ///     .configure(|ev| {
    ///         ev.select(Tournament::new(3))
    ///             .cross(SinglePoint)
    ///             .mutate(BitFlip)
    ///             .elitism(1)
    ///     });
    /// assert_eq!(islands.evolvers()[0].population().len(), 16);
    /// ```
    #[must_use]
    pub fn configure(mut self, f: impl FnMut(Evolver<G, F, R>) -> Evolver<G, F, R>) -> Self {
        self.evolvers = self.evolvers.into_iter().map(f).collect();
        self
    }

    /// Enable migration between the islands with policy `migrator`.
    ///
    /// Without a migrator the islands evolve fully independently.
    #[must_use]
    pub fn migration<M>(mut self, migrator: M) -> Self
    where
        M: Migrator<G, R> + Send + Sync + 'static,
    {
        self.migrator = Some(Box::new(migrator));
        self
    }

    /// Run a migration round every `period` synchronized generations
    /// (default: 10).
    ///
    /// # Panics
    ///
    /// Panics if `period < 1`.
    #[must_use]
    pub fn migration_period(mut self, period: usize) -> Self {
        assert!(period >= 1, "migration period must be at least 1");
        self.migration_period = period;
        self
    }

    /// Add a termination criterion, checked against the **merged**
    /// generation after every synchronized step. The run stops as soon as
    /// any criterion fires.
    #[must_use]
    pub fn stop_when<C>(mut self, criterion: C) -> Self
    where
        C: Criterion<G> + Send + Sync + 'static,
    {
        self.criteria.push(Box::new(criterion));
        self
    }

    /// Shorthand for `.stop_when(MaxGenerations::new(max))`.
    #[must_use]
    pub fn max_generations(self, max: usize) -> Self {
        self.stop_when(MaxGenerations::new(max))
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

    /// Mark individuals satisfying `pred` as solutions: merged generations
    /// containing at least one report [`Generation::has_solution`] `true`,
    /// and [`stop_on_solution`](Self::stop_on_solution) then stops the run.
    #[must_use]
    pub fn solution_when<P>(mut self, pred: P) -> Self
    where
        P: Fn(&G) -> bool + Send + Sync + 'static,
    {
        self.solution_when = Some(Box::new(pred));
        self
    }

    /// Shorthand for `.stop_when(SolutionFound)`.
    #[must_use]
    pub fn stop_on_solution(self) -> Self {
        self.stop_when(SolutionFound)
    }

    /// The islands' evolvers, in island order.
    #[must_use]
    pub fn evolvers(&self) -> &[Evolver<G, F, R>] {
        &self.evolvers
    }

    /// Whether the termination criteria have been exhausted.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    /// Merge the islands' current populations into one [`Generation`],
    /// updating best-ever / stagnation bookkeeping and checking the
    /// termination criteria.
    fn merged_generation(&mut self) -> Generation<G> {
        let mut individuals =
            Vec::with_capacity(self.evolvers.iter().map(|ev| ev.population().len()).sum());
        for ev in &self.evolvers {
            individuals.extend(ev.population().iter().cloned());
        }
        let population = Population::new(individuals);

        let best = population.fittest().clone();
        let (best_ever, stagnation) = match &self.best_ever {
            Some(prev) if best.fitness() <= prev.fitness() => (prev.clone(), self.stagnation + 1),
            _ => (best.clone(), 0),
        };
        self.best_ever = Some(best_ever.clone());
        self.stagnation = stagnation;

        let has_solution = self
            .solution_when
            .as_ref()
            .is_some_and(|pred| population.iter().any(|ind| pred(ind.genome())));

        let generation =
            Generation::new(self.index, population, best_ever, stagnation, has_solution);
        self.index += 1;

        if self.criteria.iter().any(|c| c.stop(&generation)) {
            self.finished = true;
        }
        generation
    }

    /// One migration round: clone each island's best, then let the policy
    /// redistribute. No-op without a migrator or with a single island.
    fn migrate(&mut self) {
        let Some(migrator) = &self.migrator else {
            return;
        };
        if self.evolvers.len() < 2 {
            return;
        }
        let bests: Vec<Individual<G>> = self
            .evolvers
            .iter()
            .map(|ev| ev.population().fittest().clone())
            .collect();
        let mut views: Vec<Island<'_, G>> = self
            .evolvers
            .iter_mut()
            .map(|ev| Island::new(ev.population_mut()))
            .collect();
        migrator.migrate(&bests, &mut views, &mut self.rng);
    }
}

#[cfg(not(feature = "rayon"))]
impl<G: Genome, F, R: Rng + SeedableRng> Islands<G, F, R>
where
    F: Fn(&G) -> f64,
{
    /// Advance every island by one generation, migrating when due, and
    /// return the merged generation.
    fn step(&mut self) -> Generation<G> {
        if self.index > 0 {
            for ev in &mut self.evolvers {
                ev.make_generation();
            }
            if self.index % self.migration_period == 0 {
                self.migrate();
            }
        }
        self.merged_generation()
    }

    /// Run the island model to completion and return the result.
    ///
    /// Iterates until a criterion fires. The result carries the last merged
    /// generation, the best individual ever seen across all islands, the
    /// generation count and the wall-clock duration.
    ///
    /// # Panics
    ///
    /// Never panics on its own, but loops forever if no termination
    /// criterion was configured.
    pub fn run(mut self) -> RunResult<G> {
        let started = self.started;
        let mut last: Option<Generation<G>> = None;
        while !self.finished {
            last = Some(self.step());
        }
        let generation = last.expect("islands always yield their initial generation");
        let best = self
            .best_ever
            .expect("best_ever set with the first generation");
        RunResult::new(generation, best, self.index, started.elapsed())
    }
}

#[cfg(not(feature = "rayon"))]
impl<G: Genome, F, R: Rng + SeedableRng> Iterator for Islands<G, F, R>
where
    F: Fn(&G) -> f64,
{
    type Item = Generation<G>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        Some(self.step())
    }
}

#[cfg(feature = "rayon")]
impl<G: Genome, F, R: Rng + SeedableRng> Islands<G, F, R>
where
    F: Fn(&G) -> f64 + Send + Sync,
    R: Send,
{
    /// Advance every island by one generation **in parallel** (rayon),
    /// migrating when due, and return the merged generation.
    fn step(&mut self) -> Generation<G> {
        if self.index > 0 {
            use rayon::prelude::*;
            self.evolvers.par_iter_mut().for_each(|ev| {
                ev.make_generation();
            });
            if self.index % self.migration_period == 0 {
                self.migrate();
            }
        }
        self.merged_generation()
    }

    /// Run the island model to completion and return the result, stepping
    /// the islands in parallel (requires the `rayon` feature).
    ///
    /// # Panics
    ///
    /// Never panics on its own, but loops forever if no termination
    /// criterion was configured.
    pub fn run(mut self) -> RunResult<G> {
        let started = self.started;
        let mut last: Option<Generation<G>> = None;
        while !self.finished {
            last = Some(self.step());
        }
        let generation = last.expect("islands always yield their initial generation");
        let best = self
            .best_ever
            .expect("best_ever set with the first generation");
        RunResult::new(generation, best, self.index, started.elapsed())
    }
}

#[cfg(feature = "rayon")]
impl<G: Genome, F, R: Rng + SeedableRng> Iterator for Islands<G, F, R>
where
    F: Fn(&G) -> f64 + Send + Sync,
    R: Send,
{
    type Item = Generation<G>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        Some(self.step())
    }
}

#[cfg(test)]
mod tests {
    // Tests use exactly representable values, so strict float comparison is
    // intentional; bit counts are far below 2^53.
    #![allow(clippy::float_cmp, clippy::cast_precision_loss)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::Bits;
    use crate::operators::{BitFlip, SinglePoint, Tournament};

    fn onemax(g: &Bits) -> f64 {
        g.count_ones() as f64
    }

    fn pop(fitnesses: &[f64]) -> Population<Bits> {
        Population::new(
            fitnesses
                .iter()
                .enumerate()
                .map(|(i, &f)| Individual::new(Bits::new(i + 1), f))
                .collect(),
        )
    }

    fn views(pops: &mut [Population<Bits>]) -> Vec<Island<'_, Bits>> {
        pops.iter_mut().map(Island::new).collect()
    }

    fn bests(pops: &[Population<Bits>]) -> Vec<Individual<Bits>> {
        pops.iter().map(|p| p.fittest().clone()).collect()
    }

    #[test]
    #[should_panic(expected = "must be in [0, 1]")]
    fn clockwise_probability_validated() {
        let _ = ClockwiseMigration::new(1.5);
    }

    #[test]
    #[should_panic(expected = "must be in [0, 1]")]
    fn random_probability_validated() {
        let _ = RandomMigration::new(-0.1);
    }

    #[test]
    #[should_panic(expected = "at least one operator")]
    fn empty_meta_migration_panics() {
        let _ = MetaMigration::<Bits, StdRng>::new(vec![]);
    }

    #[test]
    fn clockwise_donor_comes_from_left_neighbour() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut pops = vec![pop(&[1.0, 0.5]), pop(&[2.0]), pop(&[3.0, 0.1])];
        let donors = bests(&pops); // 1.0, 2.0, 3.0
        let mut islands = views(&mut pops);

        ClockwiseMigration::new(1.0).migrate(&donors, &mut islands, &mut rng);

        // Island 0 receives island 2's best, island 1 island 0's, island 2
        // island 1's (ring).
        assert!(pops[0].individuals().iter().any(|i| i.fitness() == 3.0));
        assert!(pops[1].individuals().iter().any(|i| i.fitness() == 1.0));
        assert!(pops[2].individuals().iter().any(|i| i.fitness() == 2.0));
        // Nothing was lost: every island kept its size.
        assert_eq!(pops.iter().map(Population::len).sum::<usize>(), 5);
    }

    #[test]
    fn random_migration_permutes_the_donors() {
        let mut rng = StdRng::seed_from_u64(2);
        // Singleton populations: with probability 1.0 each island ends up
        // holding exactly one donor, so the fitness multiset is preserved.
        let mut pops = vec![pop(&[10.0]), pop(&[20.0]), pop(&[30.0])];
        let donors = bests(&pops);
        let mut islands = views(&mut pops);

        RandomMigration::new(1.0).migrate(&donors, &mut islands, &mut rng);

        let mut after: Vec<f64> = pops
            .iter()
            .flat_map(|p| p.individuals().iter().map(Individual::fitness))
            .collect();
        after.sort_by(f64::total_cmp);
        assert_eq!(after, vec![10.0, 20.0, 30.0]);
    }

    #[test]
    fn zero_probability_migrates_nothing() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut pops = vec![pop(&[1.0, 0.5]), pop(&[2.0])];
        let donors = bests(&pops);
        let before: Vec<(f64, Bits)> = pops
            .iter()
            .flat_map(|p| {
                p.individuals()
                    .iter()
                    .map(|i| (i.fitness(), i.genome().clone()))
                    .collect::<Vec<_>>()
            })
            .collect();

        let mut islands = views(&mut pops);
        ClockwiseMigration::new(0.0).migrate(&donors, &mut islands, &mut rng);
        RandomMigration::new(0.0).migrate(&donors, &mut views(&mut pops), &mut rng);

        let after: Vec<(f64, Bits)> = pops
            .iter()
            .flat_map(|p| {
                p.individuals()
                    .iter()
                    .map(|i| (i.fitness(), i.genome().clone()))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(before, after);
    }

    #[test]
    fn single_island_migration_is_a_noop() {
        let mut rng = StdRng::seed_from_u64(4);
        let mut pops = vec![pop(&[1.0, 2.0])];
        let donors = bests(&pops);
        let mut islands = views(&mut pops);

        ClockwiseMigration::new(1.0).migrate(&donors, &mut islands, &mut rng);
        // Only one individual could have been replaced — by its own island's
        // best — so the population is unchanged either way; the guard must
        // at least not panic and keep the size.
        assert_eq!(pops[0].len(), 2);
    }

    #[test]
    fn meta_migration_delegates_to_a_bundled_policy() {
        let mut rng = StdRng::seed_from_u64(5);
        let mut pops = vec![pop(&[1.0]), pop(&[2.0]), pop(&[3.0])];
        let donors = bests(&pops);
        let mut islands = views(&mut pops);

        let meta = MetaMigration::<Bits, _>::new(vec![Box::new(ClockwiseMigration::new(1.0))]);
        assert_eq!(meta.len(), 1);
        assert!(!meta.is_empty());
        meta.migrate(&donors, &mut islands, &mut rng);

        // Same effect as the bundled clockwise policy alone.
        assert!(pops[0].individuals().iter().any(|i| i.fitness() == 3.0));
        assert!(pops[1].individuals().iter().any(|i| i.fitness() == 1.0));
        assert!(pops[2].individuals().iter().any(|i| i.fitness() == 2.0));
    }

    #[test]
    #[should_panic(expected = "at least one island")]
    fn zero_islands_panics() {
        let _ = Islands::<Bits, _, _>::new(
            0,
            4,
            |rng| Bits::random(4, rng),
            onemax,
            StdRng::seed_from_u64(0),
        );
    }

    #[test]
    #[should_panic(expected = "migration period")]
    fn zero_migration_period_panics() {
        let islands = Islands::new(
            2,
            4,
            |rng| Bits::random(4, rng),
            onemax,
            StdRng::seed_from_u64(0),
        )
        .migration_period(0);
        let _ = islands;
    }

    #[test]
    fn generator_yields_merged_generations() {
        let islands = Islands::new(
            3,
            8,
            |rng| Bits::random(6, rng),
            onemax,
            StdRng::seed_from_u64(7),
        )
        .configure(|ev| {
            ev.select(Tournament::new(3))
                .cross(SinglePoint)
                .mutate(BitFlip)
                .elitism(1)
        })
        .max_generations(5);

        let generations: Vec<_> = islands.collect();
        assert_eq!(generations.len(), 5);
        for (i, generation) in generations.iter().enumerate() {
            assert_eq!(generation.index(), i);
            // 3 islands × 8 individuals.
            assert_eq!(generation.population().len(), 24);
        }
    }

    #[test]
    fn islands_onemax_converges_with_migration() {
        let result = Islands::new(
            3,
            24,
            |rng| Bits::random(16, rng),
            onemax,
            StdRng::seed_from_u64(11),
        )
        .configure(|ev| {
            ev.select(Tournament::new(3))
                .cross(SinglePoint)
                .mutate(BitFlip)
                .elitism(1)
        })
        .migration(ClockwiseMigration::new(0.9))
        .migration_period(5)
        .max_generations(200)
        .run();

        assert_eq!(result.generations_run(), 200);
        assert!(
            result.best().fitness() >= 14.0,
            "expected near-optimal OneMax, got {}",
            result.best().fitness()
        );
    }

    #[test]
    fn islands_are_deterministic_from_a_seed() {
        let run = || {
            Islands::new(
                2,
                16,
                |rng| Bits::random(10, rng),
                onemax,
                StdRng::seed_from_u64(3),
            )
            .configure(|ev| {
                ev.select(Tournament::new(2))
                    .cross(SinglePoint)
                    .mutate(BitFlip)
            })
            .migration(RandomMigration::new(0.5))
            .max_generations(50)
            .run()
            .into_best()
            .fitness()
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn stop_on_fitness_ends_the_run_early() {
        let islands = Islands::new(
            2,
            32,
            |rng| Bits::random(8, rng),
            onemax,
            StdRng::seed_from_u64(13),
        )
        .configure(|ev| {
            ev.select(Tournament::new(3))
                .cross(SinglePoint)
                .mutate(BitFlip)
                .elitism(2)
        })
        .stop_on_fitness(8.0)
        .max_generations(1000);

        let result = islands.run();
        assert!(result.best().fitness() >= 8.0);
        assert!(result.generations_run() < 1000);
    }

    #[test]
    fn solution_when_marks_and_stops() {
        let islands = Islands::new(
            2,
            32,
            |rng| Bits::random(8, rng),
            onemax,
            StdRng::seed_from_u64(17),
        )
        .configure(|ev| {
            ev.select(Tournament::new(3))
                .cross(SinglePoint)
                .mutate(BitFlip)
                .elitism(2)
        })
        .solution_when(|g: &Bits| g.count_ones() == 8)
        .stop_on_solution()
        .max_generations(1000);

        let result = islands.run();
        assert!(result.best().fitness() >= 8.0);
        assert!(result.generations_run() < 1000);
        assert!(result.generation().has_solution());
    }

    #[test]
    fn evolvers_accessor_exposes_the_islands() {
        let islands = Islands::new(
            3,
            5,
            |rng| Bits::random(4, rng),
            onemax,
            StdRng::seed_from_u64(19),
        );
        assert_eq!(islands.evolvers().len(), 3);
        assert!(
            islands
                .evolvers()
                .iter()
                .all(|ev| ev.population().len() == 5)
        );
        assert!(!islands.is_finished());
    }
}
