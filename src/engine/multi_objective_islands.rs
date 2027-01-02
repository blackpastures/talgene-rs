//! The multi-objective island model: several
//! [`MultiObjectiveEvolver`](crate::engine::MultiObjectiveEvolver)s
//! ("islands") evolving independent populations in lockstep, optionally
//! exchanging front individuals through a [`Migrate`] every
//! [`migration_period`](Self::migration_period) generations.
//!
//! Independent islands explore different regions of the search space;
//! periodic migration re-injects found non-dominated solutions, which
//! typically speeds convergence compared to a single population of the
//! same total size, at the cost of some duplicated work.
//!
//! # Example
//!
//! ```
//! use talgene::prelude::*;
//!
//! // Two conflicting objectives: reward set bits, penalize adjacent
//! // pairs (maximize both: the pair count enters negated).
//! let objectives = |g: &Bits| {
//!     let ones = g.count_ones() as f64;
//!     let pairs = g.genes().windows(2).filter(|w| w[0] && w[1]).count() as f64;
//!     vec![ones, -pairs]
//! };
//! let result = MultiObjectiveIslands::new(
//!     3,
//!     24,
//!     |rng| Bits::random(16, rng),
//!     objectives,
//!     StdRng::seed_from_u64(5),
//! )
//! .configure(|ev| {
//!     ev.select(ParetoTournament::new(3))
//!         .cross(SinglePoint)
//!         .mutate(BitFlip)
//! })
//! .migration(Clockwise::new(0.9))
//! .max_generations(150)
//! .run();
//!
//! // The run ends with a Pareto front of non-dominated solutions.
//! assert!(!result.front().is_empty());
//! ```
//!
//! # Migration semantics
//!
//! A migration round hands the policy one donor per island: for vector
//! objectives the donor is a uniformly random member of the island's
//! current Pareto front, drawn before the round from the master RNG in
//! island order (so seeded runs reproduce). The policy then modifies
//! the receiving islands: [`Clockwise`] and [`RandomAssignment`]
//! replace a random member, and [`MetaMigration`] bundles them. The
//! worst-replacement topologies ([`FullyConnected`](crate::engine::FullyConnected)
//! and friends) are scalar-only: "worst" needs a total order on the
//! objective, which vector objectives do not provide.
//!
//! With the `rayon` feature enabled, islands are stepped in parallel
//! (the objective function must then be `Send + Sync` and the RNG `Send`).
//!
//! # Design notes
//!
//! The island model splits the same way the engines do: iterations
//! yield [`MultiObjectiveGeneration`](crate::engine::MultiObjectiveGeneration)s carrying
//! the front of the merged population, `run` returns a
//! [`MultiObjectiveRunResult`](crate::engine::MultiObjectiveRunResult) owning the final
//! front, and termination takes [`MultiObjectiveStopCondition`](crate::engine::MultiObjectiveStopCondition)s.
//! Vector search tracks no best-ever individual (there is no total
//! order), so there are no stagnation shorthands either.
//!
//! Migration keeps the scalar trait's shape: one donor per island. The
//! donor is the island's contribution to the exchange, and for vector
//! objectives a uniformly random front member is the minimal-assumption
//! pick: no ranking within the front, no arbitrary member favored, and
//! different rounds propagate different front regions. Whole-front
//! exchange (several immigrants per round, chosen for spread) would
//! need a richer donor channel and is future work.

use std::sync::Arc;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;

use crate::engine::{
    MaxGenerations, MultiObjectiveEvolver, MultiObjectiveGeneration, MultiObjectiveRunResult,
    MultiObjectiveStopCondition, SolutionFound,
};
use crate::genome::Genome;
use crate::individual::{Individual, Population};
use crate::pareto::pareto_front_of;

use super::islands::DEFAULT_MIGRATION_PERIOD;
use super::migration::{IslandView, Migrate};

/// The multi-objective island model: `num_islands` independent
/// [`MultiObjectiveEvolver`](crate::engine::MultiObjectiveEvolver)s of
/// `size` individuals each, bred in lockstep and optionally connected
/// by a [`Migrate`].
///
/// The multi-objective counterpart of [`Islands`](crate::engine::Islands):
/// iterations yield merged [`MultiObjectiveGeneration`]s carrying the front of
/// the pooled population, and [`run`](Self::run) returns a
/// [`MultiObjectiveRunResult`] owning the final front. Each island's migration
/// donor is a uniformly random member of its Pareto front; see the
/// module docs for the migration semantics.
///
/// Each island gets its own RNG stream (derived from `rng` via
/// [`SeedableRng`]), its own copy of the objective function (which must
/// be [`Clone`], as every closure capturing cloneable data is), and its
/// own operator configuration via [`configure`](Self::configure).
///
/// The island model is an [`Iterator`] of merged [`MultiObjectiveGeneration`]s:
/// generation 0 is the initial split, every later generation shows all
/// islands after one synchronized step (post-migration when a round was
/// due). Termination conditions see the merged view, so
/// [`max_generations`](Self::max_generations) counts synchronized
/// generations across all islands.
pub struct MultiObjectiveIslands<G: Genome, F, R: Rng + SeedableRng> {
    evolvers: Vec<MultiObjectiveEvolver<G, F, R>>,
    migrator: Option<Box<dyn Migrate<G, R, Vec<f64>> + Send + Sync>>,
    migration_period: usize,
    /// Master RNG, kept for migration draws (the islands have their own).
    rng: R,
    conditions: Vec<Box<dyn MultiObjectiveStopCondition<G> + Send + Sync>>,
    #[allow(clippy::type_complexity)] // boxed solution predicate; see `solution_when`
    solution_when: Option<Box<dyn Fn(&G) -> bool + Send + Sync>>,
    index: usize,
    finished: bool,
    started: Instant,
}

impl<G: Genome, F, R: Rng + SeedableRng> MultiObjectiveIslands<G, F, R> {
    /// Create `num_islands` islands of `size` individuals each, drawn by
    /// `init` and evaluated with `objective`.
    ///
    /// The master `rng` is split into one independent stream per island;
    /// whatever is left of it drives the migration draws (the donor
    /// picks and the policy's own gating).
    ///
    /// # Panics
    ///
    /// Panics if `num_islands < 1` or `size < 1` (an island needs at least
    /// one individual).
    pub fn new<I>(num_islands: usize, size: usize, init: I, objective: F, rng: R) -> Self
    where
        I: Fn(&mut R) -> G,
        F: Fn(&G) -> Vec<f64> + Clone,
    {
        assert!(num_islands >= 1, "island model needs at least one island");
        let mut rng = rng;
        let evolvers: Vec<_> = (0..num_islands)
            .map(|_| {
                let sub_rng = R::seed_from_u64(rng.random::<u64>());
                let mut ev = MultiObjectiveEvolver::random(size, &init, objective.clone(), sub_rng);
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
            index: 0,
            finished: false,
            started: Instant::now(),
        }
    }

    /// Configure every island's evolver with `f`.
    ///
    /// The closure runs once per island, so operators constructed inside
    /// it (e.g. `ParetoTournament::new(3)`) are per-island instances:
    ///
    /// ```
    /// use talgene::prelude::*;
    ///
    /// let objectives = |g: &Bits| vec![g.count_ones() as f64, 0.0];
    /// let islands = MultiObjectiveIslands::new(
    ///     2,
    ///     16,
    ///     |rng| Bits::random(8, rng),
    ///     objectives,
    ///     StdRng::seed_from_u64(1),
    /// )
    /// .configure(|ev| ev.select(ParetoTournament::new(2)).mutate(BitFlip));
    /// assert_eq!(islands.evolvers()[0].population().len(), 16);
    /// ```
    ///
    /// State shared across islands (a counter, say) must live behind an
    /// [`Arc`] that is cloned into each call: a plain captured value can
    /// only be moved into one island's evolver, because the closure runs
    /// once per island.
    #[must_use]
    pub fn configure(
        mut self,
        f: impl FnMut(MultiObjectiveEvolver<G, F, R>) -> MultiObjectiveEvolver<G, F, R>,
    ) -> Self {
        self.evolvers = self.evolvers.into_iter().map(f).collect();
        self
    }

    /// Enable migration between the islands with policy `migrator`.
    ///
    /// Without a migrator the islands evolve fully independently. The
    /// objective-agnostic topologies ([`Clockwise`](crate::engine::Clockwise),
    /// [`RandomAssignment`](crate::engine::RandomAssignment) and
    /// [`MetaMigration`](crate::engine::MetaMigration) bundles of them)
    /// serve vector objectives; the worst-replacement topologies are
    /// scalar-only.
    #[must_use]
    pub fn migration<M>(mut self, migrator: M) -> Self
    where
        M: Migrate<G, R, Vec<f64>> + Send + Sync + 'static,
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
    ///
    /// Any [`MultiObjectiveStopCondition`](crate::engine::MultiObjectiveStopCondition)
    /// works, including a [`StopWhen`](crate::engine::StopWhen)
    /// closure over the merged generations.
    #[must_use]
    pub fn stop_when<C>(mut self, condition: C) -> Self
    where
        C: MultiObjectiveStopCondition<G> + Send + Sync + 'static,
    {
        self.conditions.push(Box::new(condition));
        self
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

    /// Mark individuals satisfying `pred` as solutions: merged generations
    /// containing at least one report [`MultiObjectiveGeneration::has_solution`]
    /// `true`, and [`stop_on_solution`](Self::stop_on_solution) then stops
    /// the run.
    #[must_use]
    pub fn solution_when<P>(mut self, pred: P) -> Self
    where
        P: Fn(&G) -> bool + Send + Sync + 'static,
    {
        self.solution_when = Some(Box::new(pred));
        self
    }

    /// The islands' evolvers, in island order.
    #[must_use]
    pub fn evolvers(&self) -> &[MultiObjectiveEvolver<G, F, R>] {
        &self.evolvers
    }

    /// Whether the termination conditions have been exhausted.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    /// Merge the islands' current populations into one
    /// [`MultiObjectiveGeneration`], computing the front of the pooled population
    /// and checking the termination conditions. Vector search has no
    /// best-ever tracking: there is no total order to track.
    fn merged_generation(&mut self) -> MultiObjectiveGeneration<G> {
        let mut individuals =
            Vec::with_capacity(self.evolvers.iter().map(|ev| ev.population().len()).sum());
        for ev in &self.evolvers {
            individuals.extend(ev.population().iter().cloned());
        }
        let population = Population::new(individuals);

        let front = pareto_front_of(&population);
        let has_solution = self
            .solution_when
            .as_ref()
            .is_some_and(|pred| population.iter().any(|ind| pred(ind.genome())));

        // Total spend across all islands (offspring evaluations only).
        let evaluations: usize = self
            .evolvers
            .iter()
            .map(MultiObjectiveEvolver::evaluations)
            .sum();
        let generation = MultiObjectiveGeneration::new(
            self.index,
            // The merged population is newly built and owned solely by
            // this generation; the islands keep their own populations.
            Arc::new(population),
            front,
            evaluations,
            has_solution,
        );
        self.index += 1;

        if self.conditions.iter().any(|c| c.should_stop(&generation)) {
            self.finished = true;
        }
        generation
    }

    /// One migration round: pick each island's donor, then let the policy
    /// redistribute. No-op without a migrator or with a single island.
    ///
    /// The donor is a uniformly random member of the island's Pareto
    /// front; the draws happen in island order before any island is
    /// modified, so seeded runs reproduce.
    fn migrate(&mut self) {
        let Some(migrator) = &self.migrator else {
            return;
        };
        if self.evolvers.len() < 2 {
            return;
        }
        let mut donors: Vec<Individual<G, Vec<f64>>> = Vec::with_capacity(self.evolvers.len());
        for ev in &self.evolvers {
            let population = ev.population();
            let front = pareto_front_of(population);
            let idx = self.rng.random_range(0..front.len());
            donors.push(population.individuals()[front[idx]].clone());
        }
        let mut views: Vec<IslandView<'_, G, Vec<f64>>> = self
            .evolvers
            .iter_mut()
            .map(|ev| IslandView::new(ev.population_mut()))
            .collect();
        migrator.migrate(&donors, &mut views, &mut self.rng);
    }
}

#[cfg(not(feature = "rayon"))]
impl<G: Genome, F, R: Rng + SeedableRng> MultiObjectiveIslands<G, F, R>
where
    F: Fn(&G) -> Vec<f64>,
{
    /// Advance every island by one generation, migrating when due, and
    /// return the merged generation.
    fn step(&mut self) -> MultiObjectiveGeneration<G> {
        // The seed repair pass (if a strategy is configured) must run before
        // generation 0 is merged and before the first breeding step, so
        // malformed seeds never reach the merged population.
        for ev in &mut self.evolvers {
            ev.repair_seeds_if_pending();
        }
        if self.index > 0 {
            for ev in &mut self.evolvers {
                // The evolver-level generation is discarded: the islands
                // merge their own view below. The evolver recomputes an
                // island-local front on the way out, an accepted cost of
                // the shared breeding path.
                ev.make_generation();
            }
            if self.index % self.migration_period == 0 {
                self.migrate();
            }
        }
        self.merged_generation()
    }

    /// Run the multi-objective island model to completion and return the
    /// result.
    ///
    /// Iterates until a condition fires. The result carries the last merged
    /// generation, the final Pareto front of the merged population, the
    /// generation count, the objective evaluations spent across all islands
    /// and the wall-clock duration.
    ///
    /// # Panics
    ///
    /// Never panics on its own, but loops forever if no termination
    /// condition was configured.
    pub fn run(mut self) -> MultiObjectiveRunResult<G> {
        let started = self.started;
        let mut last: Option<MultiObjectiveGeneration<G>> = None;
        while !self.finished {
            last = Some(self.step());
        }
        let generation = last.expect("islands always yield their initial generation");
        let front: Vec<Individual<G, Vec<f64>>> = generation
            .front_individuals()
            .into_iter()
            .cloned()
            .collect();
        let evaluations: usize = self
            .evolvers
            .iter()
            .map(MultiObjectiveEvolver::evaluations)
            .sum();
        MultiObjectiveRunResult::new(
            generation,
            front,
            self.index,
            evaluations,
            started.elapsed(),
        )
    }
}

#[cfg(not(feature = "rayon"))]
impl<G: Genome, F, R: Rng + SeedableRng> Iterator for MultiObjectiveIslands<G, F, R>
where
    F: Fn(&G) -> Vec<f64>,
{
    type Item = MultiObjectiveGeneration<G>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        Some(self.step())
    }
}

#[cfg(feature = "rayon")]
impl<G: Genome, F, R: Rng + SeedableRng> MultiObjectiveIslands<G, F, R>
where
    F: Fn(&G) -> Vec<f64> + Send + Sync,
    R: Send,
{
    /// Advance every island by one generation in parallel (rayon),
    /// migrating when due, and return the merged generation.
    fn step(&mut self) -> MultiObjectiveGeneration<G> {
        // The seed repair pass (if a strategy is configured) must run before
        // generation 0 is merged and before the first breeding step, so
        // malformed seeds never reach the merged population.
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

    /// Run the multi-objective island model to completion and return the
    /// result, stepping the islands in parallel (requires the `rayon`
    /// feature).
    ///
    /// # Panics
    ///
    /// Never panics on its own, but loops forever if no termination
    /// condition was configured.
    pub fn run(mut self) -> MultiObjectiveRunResult<G> {
        let started = self.started;
        let mut last: Option<MultiObjectiveGeneration<G>> = None;
        while !self.finished {
            last = Some(self.step());
        }
        let generation = last.expect("islands always yield their initial generation");
        let front: Vec<Individual<G, Vec<f64>>> = generation
            .front_individuals()
            .into_iter()
            .cloned()
            .collect();
        let evaluations: usize = self
            .evolvers
            .iter()
            .map(MultiObjectiveEvolver::evaluations)
            .sum();
        MultiObjectiveRunResult::new(
            generation,
            front,
            self.index,
            evaluations,
            started.elapsed(),
        )
    }
}

#[cfg(feature = "rayon")]
impl<G: Genome, F, R: Rng + SeedableRng> Iterator for MultiObjectiveIslands<G, F, R>
where
    F: Fn(&G) -> Vec<f64> + Send + Sync,
    R: Send,
{
    type Item = MultiObjectiveGeneration<G>;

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
    use crate::engine::{Clockwise, MaxEvaluations, RandomAssignment};
    use crate::operator::{BitFlip, ParetoTournament, RepairFn, SinglePoint};
    use crate::pareto::pareto_front_of;

    /// Two conflicting objectives: reward set bits and reward zero bits.
    /// (Maximize convention: both objectives are "more is better".)
    fn two_objectives(g: &Bits) -> Vec<f64> {
        vec![g.count_ones() as f64, (g.len() - g.count_ones()) as f64]
    }

    /// `OneMax` padded with a constant second objective: dominance reduces
    /// to a strict order on the first, so the front is the argmax set.
    fn onemax_padded(g: &Bits) -> Vec<f64> {
        vec![g.count_ones() as f64, 0.0]
    }

    #[test]
    #[should_panic(expected = "at least one island")]
    fn zero_islands_panics() {
        let _ = MultiObjectiveIslands::<Bits, _, _>::new(
            0,
            4,
            |rng| Bits::random(4, rng),
            onemax_padded,
            StdRng::seed_from_u64(0),
        );
    }

    #[test]
    #[should_panic(expected = "migration period")]
    fn zero_migration_period_panics() {
        let islands = MultiObjectiveIslands::new(
            2,
            4,
            |rng| Bits::random(4, rng),
            onemax_padded,
            StdRng::seed_from_u64(0),
        )
        .migration_period(0);
        let _ = islands;
    }

    #[test]
    fn generator_yields_merged_generations() {
        let islands = MultiObjectiveIslands::new(
            3,
            8,
            |rng| Bits::random(6, rng),
            two_objectives,
            StdRng::seed_from_u64(7),
        )
        .configure(|ev| {
            ev.select(ParetoTournament::new(3))
                .cross(SinglePoint)
                .mutate(BitFlip)
        })
        .max_generations(5);

        let generations: Vec<_> = islands.collect();
        assert_eq!(generations.len(), 5);
        for (i, generation) in generations.iter().enumerate() {
            assert_eq!(generation.index(), i);
            // 3 islands × 8 individuals.
            assert_eq!(generation.population().len(), 24);
            assert!(generation.front_size() >= 1);
        }
    }

    #[test]
    fn merged_front_matches_recomputation() {
        // With migration running: the merged generation's front must be
        // exactly the Pareto front of the pooled population, every
        // generation.
        let mut islands = MultiObjectiveIslands::new(
            2,
            12,
            |rng| Bits::random(8, rng),
            two_objectives,
            StdRng::seed_from_u64(31),
        )
        .configure(|ev| ev.cross(SinglePoint).mutate(BitFlip))
        .migration(RandomAssignment::new(0.5))
        .migration_period(3)
        .max_generations(8);

        for generation in &mut islands {
            assert_eq!(
                generation.front(),
                pareto_front_of(generation.population()).as_slice(),
                "merged front must match the recomputed front at generation {}",
                generation.index()
            );
        }
    }

    #[test]
    fn islands_onemax_padded_converges_with_migration() {
        let result = MultiObjectiveIslands::new(
            3,
            24,
            |rng| Bits::random(16, rng),
            onemax_padded,
            StdRng::seed_from_u64(11),
        )
        .configure(|ev| {
            ev.select(ParetoTournament::new(3))
                .cross(SinglePoint)
                .mutate(BitFlip)
        })
        .migration(Clockwise::new(0.9))
        .migration_period(5)
        .max_generations(500)
        .run();

        assert_eq!(result.generations_run(), 500);
        let best = result
            .front()
            .iter()
            .map(|ind| ind.objective()[0])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(best >= 14.0, "expected near-optimal OneMax, got {best}");
    }

    #[test]
    fn islands_sum_evaluations_across_islands() {
        // 2 islands × population 4: the default ParetoSurvival breeds a
        // full generation (quota = size). max_generations(3) yields
        // generations 0..=2, of which only 1 and 2 breed:
        // 2 islands × 2 generations × 4 = 16.
        let result = MultiObjectiveIslands::new(
            2,
            4,
            |rng| Bits::random(6, rng),
            onemax_padded,
            StdRng::seed_from_u64(12),
        )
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
        let mut islands = MultiObjectiveIslands::new(
            2,
            8,
            |rng| Bits::random(6, rng),
            onemax_padded,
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
            let result = MultiObjectiveIslands::new(
                2,
                16,
                |rng| Bits::random(10, rng),
                two_objectives,
                StdRng::seed_from_u64(3),
            )
            .configure(|ev| {
                ev.select(ParetoTournament::new(2))
                    .cross(SinglePoint)
                    .mutate(BitFlip)
            })
            .migration(RandomAssignment::new(0.5))
            .max_generations(50)
            .run();
            let generations = result.generations_run();
            let evaluations = result.evaluations();
            let front: Vec<Vec<f64>> = result
                .into_front()
                .iter()
                .map(|ind| ind.objective().clone())
                .collect();
            (generations, evaluations, front)
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn stop_on_evaluations_ends_the_run_early() {
        // 2 islands × population 4 breed 8 offspring per generation; a
        // budget of 20 fires during generation 3 (24 >= 20).
        let result = MultiObjectiveIslands::new(
            2,
            4,
            |rng| Bits::random(6, rng),
            two_objectives,
            StdRng::seed_from_u64(9),
        )
        .stop_when(MaxEvaluations::new(20))
        .run();
        assert_eq!(result.generations_run(), 4, "generations 0..=3");
        assert_eq!(result.evaluations(), 24);
    }

    #[test]
    fn solution_when_marks_and_stops() {
        let result = MultiObjectiveIslands::new(
            2,
            16,
            |rng| Bits::random(10, rng),
            onemax_padded,
            StdRng::seed_from_u64(17),
        )
        .configure(|ev| {
            ev.select(ParetoTournament::new(3))
                .cross(SinglePoint)
                .mutate(BitFlip)
        })
        .solution_when(|g: &Bits| g.count_ones() >= 9)
        .stop_on_solution()
        .max_generations(1000);

        let result = result.run();
        assert!(result.generation().has_solution());
        assert!(result.generations_run() < 1000);
    }

    #[test]
    fn evolvers_accessor_exposes_the_islands() {
        let islands = MultiObjectiveIslands::new(
            3,
            5,
            |rng| Bits::random(4, rng),
            two_objectives,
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
