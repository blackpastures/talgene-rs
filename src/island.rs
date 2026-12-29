//! The island model: several [`Evolver`]s ("islands") evolving independent
//! populations in lockstep, optionally exchanging their best individuals
//! through a [`Migrator`] every [`migration_period`](Islands::migration_period)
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
//! genome). Implement [`Migrator`] for your own policy, or use the
//! built-ins:
//!
//! - [`Clockwise`] (ring) and [`RandomAssignment`] (shuffled donors):
//!   gate per island, replace a random member.
//! - [`FullyConnected`], [`Hypercube`], [`RandomGraph`], [`Star`]: gate
//!   the whole round with one draw, replace the receiver's worst
//!   member.
//!
//! All of them can be mixed with [`MetaMigration`].
//!
//! With the `rayon` feature enabled, islands are stepped in parallel (the
//! fitness function must then be `Send + Sync` and the RNG `Send`).
//!
//! # Scalar objectives only
//!
//! Migration moves single individuals: the donor's fittest one in, a
//! random or worst member out. Ranking by one objective value is what
//! makes "best" and "worst" meaningful, and vector objectives have no
//! total order to rank by. A sound multi-objective migration (which
//! donor front members to move, where they land in the receiver) has no
//! settled design yet, so the island model does not pretend to have
//! one: run vector objectives through
//! [`MultiObjectiveEvolver`](crate::MultiObjectiveEvolver) on a single
//! population, or fold them into one scalar with
//! [`scalarize`](crate::scalarize).

use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand::seq::SliceRandom;

use crate::evolve::{
    Evolver, FitnessTarget, Generation, MaxGenerations, NoImprovement, RunResult, SolutionFound,
    StopCondition,
};
use crate::genome::Genome;
use crate::individual::{Individual, Population};

/// Default number of generations between migration rounds.
const DEFAULT_MIGRATION_PERIOD: usize = 10;

/// A mutable view of one island during a migration round.
///
/// Handed to [`Migrator::migrate`]; one view per island, in island order.
pub struct IslandView<'a, G: Genome> {
    population: &'a mut Population<G>,
}

impl<'a, G: Genome> IslandView<'a, G> {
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
/// individual before the round; `islands` are the populations to modify,
/// in the same order. Replacements are gated per island by the RNG draw;
/// implementations decide the policy (who receives what, and where the
/// immigrant lands).
pub trait Migrator<G: Genome, R: Rng>: fmt::Debug + Send + Sync {
    /// Perform one migration round.
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R);
}

/// Clockwise migration: every island receives the best individual of its
/// left neighbour (ring topology), replacing a random member of the
/// receiving island with probability `probability`.
///
/// With `probability = 1.0` each island's best is propagated around the
/// ring every round.
#[derive(Clone, Copy, Debug)]
pub struct Clockwise {
    probability: f64,
}

impl Clockwise {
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

impl<G: Genome, R: Rng> Migrator<G, R> for Clockwise {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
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
/// and dealt out: island `i` receives `shuffled[i]`, replacing a random
/// member with probability `probability`.
///
/// Unlike [`Clockwise`], the donor graph changes every round.
#[derive(Clone, Copy, Debug)]
pub struct RandomAssignment {
    probability: f64,
}

impl RandomAssignment {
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

impl<G: Genome, R: Rng> Migrator<G, R> for RandomAssignment {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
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

/// Fully connected migration: every island's best is sent to every
/// other island, each receiver dropping its worst member.
///
/// The whole round is gated by a single probability draw (unlike
/// [`Clockwise`] / [`RandomAssignment`], which gate per island).
#[derive(Clone, Copy, Debug)]
pub struct FullyConnected {
    probability: f64,
}

impl FullyConnected {
    /// Create a fully connected migration policy.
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

    /// The per-round migration probability.
    #[must_use]
    pub const fn probability(&self) -> f64 {
        self.probability
    }
}

impl<G: Genome, R: Rng> Migrator<G, R> for FullyConnected {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        for (src, donor) in bests.iter().enumerate() {
            for (dst, island) in islands.iter_mut().enumerate() {
                if src == dst {
                    continue;
                }
                let idx = island.population().worst_index();
                island.population_mut().replace(idx, donor.clone());
            }
        }
    }
}

/// Hypercube migration: for `2^d` islands, every island sends its best to
/// the `d` islands whose IDs differ from its own in exactly one binary
/// bit; each receiver drops its worst member.
///
/// When the island count is not a power of two, the round falls back
/// to [`Clockwise`] (ring) so gene flow is preserved. The whole round is
/// gated by a single probability draw.
#[derive(Clone, Copy, Debug)]
pub struct Hypercube {
    probability: f64,
}

impl Hypercube {
    /// Create a hypercube migration policy.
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

    /// The per-round migration probability.
    #[must_use]
    pub const fn probability(&self) -> f64 {
        self.probability
    }
}

impl<G: Genome, R: Rng> Migrator<G, R> for Hypercube {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        if n & (n - 1) != 0 {
            // Not a power of two: preserve gene flow via the ring fallback.
            Clockwise::new(1.0).migrate(bests, islands, rng);
            return;
        }
        let dimension = usize::BITS - n.leading_zeros() - 1;
        for (src, donor) in bests.iter().enumerate() {
            for bit in 0..dimension {
                let dst = src ^ (1 << bit);
                let idx = islands[dst].population().worst_index();
                islands[dst].population_mut().replace(idx, donor.clone());
            }
        }
    }
}

/// Random graph migration: each round, every ordered island pair is
/// connected independently with probability ½ (no self-links), and every
/// connected pair exchanges its best; receivers drop their worst
/// member. The graph is redrawn every round.
///
/// The whole round is gated by a single probability draw.
#[derive(Clone, Copy, Debug)]
pub struct RandomGraph {
    probability: f64,
}

impl RandomGraph {
    /// Create a random graph migration policy.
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

    /// The per-round migration probability.
    #[must_use]
    pub const fn probability(&self) -> f64 {
        self.probability
    }
}

impl<G: Genome, R: Rng> Migrator<G, R> for RandomGraph {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        for (src, donor) in bests.iter().enumerate() {
            for (dst, island) in islands.iter_mut().enumerate() {
                if src == dst {
                    continue;
                }
                if rng.random::<bool>() {
                    let idx = island.population().worst_index();
                    island.population_mut().replace(idx, donor.clone());
                }
            }
        }
    }
}

/// Star connected migration: each round, one island is chosen uniformly
/// at random as hub; the hub's best is sent to every other island,
/// each receiver dropping its worst member.
///
/// The whole round is gated by a single probability draw.
#[derive(Clone, Copy, Debug)]
pub struct Star {
    probability: f64,
}

impl Star {
    /// Create a star connected migration policy.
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

    /// The per-round migration probability.
    #[must_use]
    pub const fn probability(&self) -> f64 {
        self.probability
    }
}

impl<G: Genome, R: Rng> Migrator<G, R> for Star {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        let hub = rng.random_range(0..n);
        let donor = &bests[hub];
        for (dst, island) in islands.iter_mut().enumerate() {
            if dst == hub {
                continue;
            }
            let idx = island.population().worst_index();
            island.population_mut().replace(idx, donor.clone());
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
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let idx = rng.random_range(0..self.operators.len());
        self.operators[idx].migrate(bests, islands, rng);
    }
}

/// The island model: `num_islands` independent [`Evolver`]s of `size`
/// individuals each, bred in lockstep and optionally connected by a
/// [`Migrator`].
///
/// The island model supports scalar (`f64`) objectives only: migration
/// moves single individuals ranked by one objective value, which vector
/// objectives do not provide. For vector objectives use
/// [`MultiObjectiveEvolver`](crate::MultiObjectiveEvolver) on a single
/// population.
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
    migrator: Option<Box<dyn Migrator<G, R> + Send + Sync>>,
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
    /// // One counter shared by both islands' repair hooks.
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
    ///     ev.repair(move |g: &mut Bits| {
    ///         repairs.fetch_add(1, Ordering::Relaxed);
    ///         g.set(0, true);
    ///     })
    /// })
    /// .max_generations(1)
    /// .run();
    /// // Generation 0 is not bred, so the hook ran exactly on the seed
    /// // population: 2 islands times 8 seeds.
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

        if self.conditions.iter().any(|c| c.stop(&generation)) {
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
        let mut views: Vec<IslandView<'_, G>> = self
            .evolvers
            .iter_mut()
            .map(|ev| IslandView::new(ev.population_mut()))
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
        // The seed repair pass (if a hook is configured) must run before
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
        // The seed repair pass (if a hook is configured) must run before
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
    use crate::operators::{BitFlip, FitnessSurvival, SinglePoint, Tournament};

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

    fn views(pops: &mut [Population<Bits>]) -> Vec<IslandView<'_, Bits>> {
        pops.iter_mut().map(IslandView::new).collect()
    }

    fn bests(pops: &[Population<Bits>]) -> Vec<Individual<Bits>> {
        pops.iter().map(|p| p.fittest().clone()).collect()
    }

    #[test]
    #[should_panic(expected = "must be in [0, 1]")]
    fn clockwise_probability_validated() {
        let _ = Clockwise::new(1.5);
    }

    #[test]
    #[should_panic(expected = "must be in [0, 1]")]
    fn random_probability_validated() {
        let _ = RandomAssignment::new(-0.1);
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

        Clockwise::new(1.0).migrate(&donors, &mut islands, &mut rng);

        // Island 0 receives island 2's best, island 1 island 0's, island 2
        // island 1's (ring).
        assert!(pops[0].individuals().iter().any(|i| *i.objective() == 3.0));
        assert!(pops[1].individuals().iter().any(|i| *i.objective() == 1.0));
        assert!(pops[2].individuals().iter().any(|i| *i.objective() == 2.0));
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

        RandomAssignment::new(1.0).migrate(&donors, &mut islands, &mut rng);

        let mut after: Vec<f64> = pops
            .iter()
            .flat_map(|p| p.individuals().iter().map(|i| *i.objective()))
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
                    .map(|i| (*i.objective(), i.genome().clone()))
                    .collect::<Vec<_>>()
            })
            .collect();

        let mut islands = views(&mut pops);
        Clockwise::new(0.0).migrate(&donors, &mut islands, &mut rng);
        RandomAssignment::new(0.0).migrate(&donors, &mut views(&mut pops), &mut rng);
        FullyConnected::new(0.0).migrate(&donors, &mut views(&mut pops), &mut rng);
        Hypercube::new(0.0).migrate(&donors, &mut views(&mut pops), &mut rng);
        RandomGraph::new(0.0).migrate(&donors, &mut views(&mut pops), &mut rng);
        Star::new(0.0).migrate(&donors, &mut views(&mut pops), &mut rng);

        let after: Vec<(f64, Bits)> = pops
            .iter()
            .flat_map(|p| {
                p.individuals()
                    .iter()
                    .map(|i| (*i.objective(), i.genome().clone()))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(before, after);
    }

    #[test]
    #[should_panic(expected = "must be in [0, 1]")]
    fn topology_probability_validated() {
        let _ = FullyConnected::new(1.5);
        let _ = Hypercube::new(-0.1);
        let _ = RandomGraph::new(2.0);
        let _ = Star::new(f64::NAN);
    }

    #[test]
    fn worst_index_points_at_the_first_least_fit() {
        let p = pop(&[3.0, 1.0, 2.0, 1.0]);
        // Ties resolve to the first occurrence, matching `worst()`.
        assert_eq!(p.worst_index(), 1);
        assert_eq!(
            *p.individuals()[p.worst_index()].objective(),
            *p.worst().objective()
        );
    }

    #[test]
    fn fully_connected_replaces_worst_sequentially() {
        let mut rng = StdRng::seed_from_u64(20);
        let mut pops = vec![pop(&[1.0, 0.5]), pop(&[2.0, 0.1]), pop(&[3.0, 0.2])];
        let donors = bests(&pops); // 1.0, 2.0, 3.0
        FullyConnected::new(1.0).migrate(&donors, &mut views(&mut pops), &mut rng);

        // Donors arrive in source order and each replaces the receiver's
        // current worst, so the final multisets are exactly:
        //   island 0: [3.0, 2.0], island 1: [2.0, 3.0], island 2: [3.0, 2.0].
        for island in &pops {
            let mut fitnesses: Vec<f64> = island
                .individuals()
                .iter()
                .map(|i| *i.objective())
                .collect();
            fitnesses.sort_by(f64::total_cmp);
            assert_eq!(fitnesses, vec![2.0, 3.0]);
        }
    }

    #[test]
    fn hypercube_exchanges_across_bit_flips() {
        let mut rng = StdRng::seed_from_u64(21);
        // Four singleton islands (IDs 0..=3): island i sends its best to
        // i^1 and i^2, in (source, bit) order. The last donor to target an
        // island wins: island 0 ← donor 2 (30.0), island 1 ← donor 3
        // (40.0), island 2 ← donor 3 (40.0), island 3 ← donor 2 (30.0).
        let mut pops = vec![pop(&[10.0]), pop(&[20.0]), pop(&[30.0]), pop(&[40.0])];
        let donors = bests(&pops);
        Hypercube::new(1.0).migrate(&donors, &mut views(&mut pops), &mut rng);

        let got: Vec<f64> = pops
            .iter()
            .map(|p| *p.individuals()[0].objective())
            .collect();
        assert_eq!(got, vec![30.0, 40.0, 40.0, 30.0]);
    }

    #[test]
    fn hypercube_falls_back_to_ring_for_non_power_of_two() {
        let mut rng = StdRng::seed_from_u64(22);
        let mut pops = vec![pop(&[1.0]), pop(&[2.0, 0.5]), pop(&[3.0, 0.1])];
        let donors = bests(&pops); // 1.0, 2.0, 3.0
        Hypercube::new(1.0).migrate(&donors, &mut views(&mut pops), &mut rng);

        // 3 islands: ring fallback; island i receives island i-1's best
        // (positions are random, membership is not).
        assert!(pops[0].individuals().iter().any(|i| *i.objective() == 3.0));
        assert!(pops[1].individuals().iter().any(|i| *i.objective() == 1.0));
        assert!(pops[2].individuals().iter().any(|i| *i.objective() == 2.0));
    }

    #[test]
    fn random_graph_only_exchanges_linked_islands() {
        let mut rng = StdRng::seed_from_u64(23);
        let mut pops = vec![pop(&[10.0]), pop(&[20.0])];
        let donors = bests(&pops);
        RandomGraph::new(1.0).migrate(&donors, &mut views(&mut pops), &mut rng);

        // Each ordered pair is linked independently; whatever happened, an
        // island can only hold its own best or the other's.
        for p in &pops {
            let f = *p.individuals()[0].objective();
            assert!(f == 10.0 || f == 20.0, "unexpected fitness {f}");
        }
        assert_eq!(pops.iter().map(Population::len).sum::<usize>(), 2);
    }

    #[test]
    fn star_hub_donates_to_everyone_else() {
        let mut rng = StdRng::seed_from_u64(24);
        let mut pops = vec![pop(&[1.0, 0.5]), pop(&[2.0, 0.1]), pop(&[3.0, 0.2])];
        let fitness = |p: &Population<Bits>| -> Vec<f64> {
            let mut v: Vec<f64> = p.individuals().iter().map(|i| *i.objective()).collect();
            v.sort_by(f64::total_cmp);
            v
        };
        let before: Vec<Vec<f64>> = pops.iter().map(fitness).collect();
        let donors = bests(&pops);
        Star::new(1.0).migrate(&donors, &mut views(&mut pops), &mut rng);

        // Exactly one island, the hub, is untouched; every other island
        // gained a clone of the hub's best.
        let untouched: Vec<usize> = (0..3).filter(|&i| fitness(&pops[i]) == before[i]).collect();
        assert_eq!(untouched.len(), 1, "exactly one hub: {untouched:?}");
        let hub = untouched[0];
        let donor_fitness = *donors[hub].objective();
        for (i, p) in pops.iter().enumerate() {
            if i != hub {
                assert!(
                    p.individuals()
                        .iter()
                        .any(|x| *x.objective() == donor_fitness),
                    "island {i} missed the hub's best"
                );
            }
        }
    }

    #[test]
    fn topology_migrations_are_seeded() {
        let mk = || vec![pop(&[1.0, 0.5]), pop(&[2.0, 0.1]), pop(&[3.0, 0.2])];
        let mut pops_a = mk();
        let mut pops_b = mk();
        let donors_a = bests(&pops_a);
        let donors_b = bests(&pops_b);
        let mut rng_a = StdRng::seed_from_u64(25);
        let mut rng_b = StdRng::seed_from_u64(25);
        RandomGraph::new(1.0).migrate(&donors_a, &mut views(&mut pops_a), &mut rng_a);
        RandomGraph::new(1.0).migrate(&donors_b, &mut views(&mut pops_b), &mut rng_b);
        for (a, b) in pops_a.iter().zip(&pops_b) {
            assert_eq!(
                a.individuals()
                    .iter()
                    .map(|i| *i.objective())
                    .collect::<Vec<_>>(),
                b.individuals()
                    .iter()
                    .map(|i| *i.objective())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn single_island_migration_is_a_noop() {
        let mut rng = StdRng::seed_from_u64(4);
        let mut pops = vec![pop(&[1.0, 2.0])];
        let donors = bests(&pops);
        let mut islands = views(&mut pops);

        Clockwise::new(1.0).migrate(&donors, &mut islands, &mut rng);
        // Only one individual could have been replaced, by its own island's
        // best, so the population is unchanged either way; the guard must
        // at least not panic and keep the size.
        assert_eq!(pops[0].len(), 2);
    }

    #[test]
    fn meta_migration_delegates_to_a_bundled_policy() {
        let mut rng = StdRng::seed_from_u64(5);
        let mut pops = vec![pop(&[1.0]), pop(&[2.0]), pop(&[3.0])];
        let donors = bests(&pops);
        let mut islands = views(&mut pops);

        let meta = MetaMigration::<Bits, _>::new(vec![Box::new(Clockwise::new(1.0))]);
        assert_eq!(meta.len(), 1);
        assert!(!meta.is_empty());
        meta.migrate(&donors, &mut islands, &mut rng);

        // Same effect as the bundled clockwise policy alone.
        assert!(pops[0].individuals().iter().any(|i| *i.objective() == 3.0));
        assert!(pops[1].individuals().iter().any(|i| *i.objective() == 1.0));
        assert!(pops[2].individuals().iter().any(|i| *i.objective() == 2.0));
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
        .configure(|ev| ev.repair(|g: &mut Bits| g.set(0, true)))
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
