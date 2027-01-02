//! The island model: several [`Evolver`](crate::engine::Evolver)s ("islands") evolving independent
//! populations in lockstep, optionally exchanging their best individuals
//! through a [`Migrate`] every [`migration_period`](Islands::migration_period)
//! generations.
//!
//! Independent islands explore different regions of the search space;
//! periodic migration re-injects found improvements, which typically speeds
//! convergence compared to a single population of the same total size, at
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
//!             .survive(FitnessSurvival::new(1))
//!     })
//!     .migration(Clockwise::new(0.9))
//!     .max_generations(150)
//!     .run();
//!
//! assert!(*result.best().objective() >= 12.0);
//! ```
//!
//! # Migration semantics
//!
//! A migration round replaces one random member of each receiving island
//! with a clone of a donor's best individual (clones carry their cached
//! fitness, which stays valid because fitness is a pure function of the
//! genome). Implement [`Migrate`] for your own policy, or use the
//! built-ins:
//!
//! - [`Clockwise`](crate::engine::Clockwise) (ring) and
//!   [`RandomAssignment`](crate::engine::RandomAssignment) (shuffled
//!   donors): gate per island, replace a random member.
//! - [`FullyConnected`](crate::engine::FullyConnected),
//!   [`Hypercube`](crate::engine::Hypercube),
//!   [`RandomGraph`](crate::engine::RandomGraph),
//!   [`Star`](crate::engine::Star): gate the whole round with one draw,
//!   replace the receiver's worst member.
//!
//! All of them can be mixed with [`MetaMigration`](crate::engine::MetaMigration).
//!
//! With the `rayon` feature enabled, islands are stepped in parallel (the
//! fitness function must then be `Send + Sync` and the RNG `Send`).
//!
//! # Vector objectives
//!
//! The scalar island model moves one donor per island: the donor's
//! fittest one in, a random or worst member out. Ranking by one
//! objective value is what makes "best" and "worst" meaningful, and
//! vector objectives have no total order to rank by. The
//! multi-objective counterpart [`MultiObjectiveIslands`](crate::MultiObjectiveIslands)
//! runs the same lockstep model with a different donor rule: a
//! uniformly random member of the island's Pareto front moves in, and
//! only the objective-agnostic topologies ([`Clockwise`],
//! [`RandomAssignment`], [`MetaMigration`]) place it. Single-population
//! vector search is also available through
//! [`MultiObjectiveEvolver`](crate::MultiObjectiveEvolver), or fold
//! vector objectives into one scalar with
//! [`scalarize`](crate::scalarize).

use std::sync::Arc;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;

use crate::engine::{
    Evolver, FitnessTarget, Generation, MaxGenerations, NoImprovement, RunResult, SolutionFound,
    StopCondition,
};
use crate::genome::Genome;
use crate::individual::{Individual, Population};

use super::migration::{IslandView, Migrate};

/// Default number of generations between migration rounds. Shared with
/// the multi-objective island model.
pub(crate) const DEFAULT_MIGRATION_PERIOD: usize = 10;

/// The island model: `num_islands` independent [`Evolver`]s of `size`
/// individuals each, bred in lockstep and optionally connected by a
/// [`Migrate`].
///
/// This is the scalar island model; for vector objectives use
/// [`MultiObjectiveIslands`](crate::MultiObjectiveIslands), the
/// multi-objective counterpart with front-member donors.
///
/// Each island gets its own RNG stream (derived from `rng` via
/// [`SeedableRng`]), its own copy of the fitness function (which must be
/// [`Clone`], as every closure capturing cloneable data is), and its own
/// operator configuration via [`configure`](Self::configure).
///
/// The island model is an [`Iterator`] of merged [`Generation`]s: generation
/// 0 is the initial split, every later generation shows all islands after
/// one synchronized step (post-migration when a round was due). Termination
/// conditions see the merged view, so [`max_generations`](Self::max_generations)
/// counts synchronized generations across all islands.
pub struct Islands<G: Genome, F, R: Rng + SeedableRng> {
    evolvers: Vec<Evolver<G, F, R>>,
    migrator: Option<Box<dyn Migrate<G, R> + Send + Sync>>,
    migration_period: usize,
    /// Master RNG, kept for migration draws (the islands have their own).
    rng: R,
    conditions: Vec<Box<dyn StopCondition<G> + Send + Sync>>,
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
        let evolvers: Vec<_> = (0..num_islands)
            .map(|_| {
                let sub_rng = R::seed_from_u64(rng.random::<u64>());
                let mut ev = Evolver::random(size, &init, fitness.clone(), sub_rng);
                // The islands yield the initial population themselves, so
                // each evolver's generation-0 snapshot must not eat the
                // first breeding call.
                ev.skip_initial_generation();
                ev
            })
            .collect();

        Self {
            evolvers,
            migrator: None,
            migration_period: DEFAULT_MIGRATION_PERIOD,
            rng,
            conditions: Vec::new(),
            solution_when: None,
            best_ever: None,
            stagnation: 0,
            index: 0,
            finished: false,
            started: Instant::now(),
        }
    }

    /// Configure every island's evolver with `f`.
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
    ///             .survive(FitnessSurvival::new(1))
    ///     });
    /// assert_eq!(islands.evolvers()[0].population().len(), 16);
    /// ```
    ///
    /// State shared across islands (a counter, say) must live behind an
    /// [`Arc`] that is cloned into each call: a plain
    /// captured value can only be moved into one island's evolver,
    /// because the closure runs once per island.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use std::sync::atomic::{AtomicUsize, Ordering};
    ///
    /// use talgene::prelude::*;
    ///
    /// let fitness = |g: &Bits| g.count_ones() as f64;
    /// // One counter shared by both islands' repair strategies.
    /// let repairs = Arc::new(AtomicUsize::new(0));
    /// let _result = Islands::new(
    ///     2,
    ///     8,
    ///     |rng| Bits::random(6, rng),
    ///     fitness,
    ///     StdRng::seed_from_u64(3),
    /// )
    /// .configure(|ev| {
    ///     let repairs = Arc::clone(&repairs);
    ///     ev.repair(RepairFn::new(move |mut g: Bits, _: &mut StdRng| {
    ///         repairs.fetch_add(1, Ordering::Relaxed);
    ///         g.set(0, true);
    ///         g
    ///     }))
    /// })
    /// .max_generations(1)
    /// .run();
    /// // Generation 0 is not bred, so the strategy ran exactly on the
    /// // seed population: 2 islands times 8 seeds.
    /// assert_eq!(repairs.load(Ordering::Relaxed), 16);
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
        M: Migrate<G, R> + Send + Sync + 'static,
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

    /// Add a termination condition, checked against the merged
    /// generation after every synchronized step. The run stops as soon as
    /// any condition fires.
    #[must_use]
    pub fn stop_when<C>(mut self, condition: C) -> Self
    where
        C: StopCondition<G> + Send + Sync + 'static,
    {
        self.conditions.push(Box::new(condition));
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

    /// Whether the termination conditions have been exhausted.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    /// Merge the islands' current populations into one [`Generation`],
    /// updating best-ever / stagnation bookkeeping and checking the
    /// termination conditions.
    fn merged_generation(&mut self) -> Generation<G> {
        let mut individuals =
            Vec::with_capacity(self.evolvers.iter().map(|ev| ev.population().len()).sum());
        for ev in &self.evolvers {
            individuals.extend(ev.population().iter().cloned());
        }
        let population = Population::new(individuals);

        let best = population.fittest().clone();
        let (best_ever, stagnation) = match &self.best_ever {
            Some(prev) if *best.objective() <= *prev.objective() => {
                (prev.clone(), self.stagnation + 1)
            }
            _ => (best.clone(), 0),
        };
        self.best_ever = Some(best_ever.clone());
        self.stagnation = stagnation;

        let has_solution = self
            .solution_when
            .as_ref()
            .is_some_and(|pred| population.iter().any(|ind| pred(ind.genome())));

        // Total spend across all islands (offspring evaluations only).
        let evaluations: usize = self.evolvers.iter().map(Evolver::evaluations).sum();
        let generation = Generation::new(
            self.index,
            // The merged population is newly built and owned solely by
            // this generation; the islands keep their own populations.
            Arc::new(population),
            Some(best_ever),
            stagnation,
            evaluations,
            has_solution,
        );
        self.index += 1;

        if self.conditions.iter().any(|c| c.should_stop(&generation)) {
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
        let donors: Vec<Individual<G>> = self
            .evolvers
            .iter()
            .map(|ev| ev.population().fittest().clone())
            .collect();
        let mut views: Vec<IslandView<'_, G>> = self
            .evolvers
            .iter_mut()
            .map(|ev| IslandView::new(ev.population_mut()))
            .collect();
        migrator.migrate(&donors, &mut views, &mut self.rng);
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
        // The seed repair pass (if a strategy is configured) must run before
        // generation 0 is merged and before the first breeding step, so
        // malformed seeds never reach the merged population or the
        // best-ever tracking.
        for ev in &mut self.evolvers {
            ev.repair_seeds_if_pending();
        }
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
    /// Iterates until a condition fires. The result carries the last merged
    /// generation, the best individual ever seen across all islands, the
    /// generation count, the fitness evaluations spent across all islands
    /// and the wall-clock duration.
    ///
    /// # Panics
    ///
    /// Never panics on its own, but loops forever if no termination
    /// condition was configured.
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
        let evaluations: usize = self.evolvers.iter().map(Evolver::evaluations).sum();
        RunResult::new(generation, best, self.index, evaluations, started.elapsed())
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
    /// Advance every island by one generation in parallel (rayon),
    /// migrating when due, and return the merged generation.
    fn step(&mut self) -> Generation<G> {
        // The seed repair pass (if a strategy is configured) must run before
        // generation 0 is merged and before the first breeding step, so
        // malformed seeds never reach the merged population or the
        // best-ever tracking.
        for ev in &mut self.evolvers {
            ev.repair_seeds_if_pending();
        }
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
    /// condition was configured.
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
        let evaluations: usize = self.evolvers.iter().map(Evolver::evaluations).sum();
        RunResult::new(generation, best, self.index, evaluations, started.elapsed())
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
    use crate::engine::{Clockwise, RandomAssignment};
    use crate::operator::{BitFlip, FitnessSurvival, RepairFn, SinglePoint, Tournament};

    fn onemax(g: &Bits) -> f64 {
        g.count_ones() as f64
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
                .survive(FitnessSurvival::new(1))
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
                .survive(FitnessSurvival::new(1))
        })
        .migration(Clockwise::new(0.9))
        .migration_period(5)
        .max_generations(200)
        .run();

        assert_eq!(result.generations_run(), 200);
        assert!(
            *result.best().objective() >= 14.0,
            "expected near-optimal OneMax, got {}",
            *result.best().objective()
        );
    }

    #[test]
    fn islands_sum_evaluations_across_islands() {
        // 2 islands × population 4 with elitism off and no operators
        // breeds 4 offspring per island per generation.
        // max_generations(3) yields generations 0..=2, of which only
        // 1 and 2 breed: 2 islands × 2 generations × 4 = 16.
        let result = Islands::new(
            2,
            4,
            |rng| Bits::random(6, rng),
            onemax,
            StdRng::seed_from_u64(12),
        )
        .configure(|ev| ev.survive(FitnessSurvival::new(0)))
        .max_generations(3)
        .run();
        assert_eq!(result.generations_run(), 3);
        assert_eq!(result.evaluations(), 16);
        assert_eq!(result.generation().evaluations(), 16);
    }

    #[test]
    fn repair_inside_configure_applies_to_island_seeds() {
        // Islands skip generation 0 and merge it without breeding, so
        // the seed pass must run ahead of the merge as well as ahead of
        // the first breeding step: every merged generation must show
        // repaired genomes.
        let mut islands = Islands::new(
            2,
            8,
            |rng| Bits::random(6, rng),
            onemax,
            StdRng::seed_from_u64(26),
        )
        .configure(|ev| {
            ev.repair(RepairFn::new(|mut g: Bits, _: &mut StdRng| {
                g.set(0, true);
                g
            }))
        })
        .max_generations(2);
        for generation in &mut islands {
            assert!(
                generation.population().iter().all(|i| i.genome().get(0)),
                "island seeds must be repaired by generation {}",
                generation.index()
            );
        }
    }

    #[test]
    fn islands_are_deterministic_from_a_seed() {
        let run = || {
            let best = Islands::new(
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
            .migration(RandomAssignment::new(0.5))
            .max_generations(50)
            .run()
            .into_best();
            *best.objective()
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
                .survive(FitnessSurvival::new(2))
        })
        .stop_on_fitness(8.0)
        .max_generations(1000);

        let result = islands.run();
        assert!(*result.best().objective() >= 8.0);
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
                .survive(FitnessSurvival::new(2))
        })
        .solution_when(|g: &Bits| g.count_ones() == 8)
        .stop_on_solution()
        .max_generations(1000);

        let result = islands.run();
        assert!(*result.best().objective() >= 8.0);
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
