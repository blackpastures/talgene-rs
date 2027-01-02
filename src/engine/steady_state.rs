//! Steady-state evolution: replace a few individuals per step instead of
//! whole generations.
//!
//! The [`Evolver`](crate::Evolver) is generational: each generation
//! breeds a full replacement population, evaluates it, and swaps it in.
//! The [`SteadyStateEvolver`] in this module is steady-state: every
//! step selects a small pair of parents, breeds one or two children,
//! evaluates them, and replaces only the `replace_size` least-fit members
//! of the population.
//!
//! Steady-state runs converge faster in wall-clock terms because the
//! initial investment in a full generation is never made: each child is
//! evaluated against a population that already contains the best progress
//! so far. The trade-off is less parallelism per step (only one or two
//! fitness evaluations happen between replacements).
//!
//! ```
//! use talgene::prelude::*;
//! use rand::SeedableRng;
//!
//! let rng = StdRng::seed_from_u64(0);
//! let result = SteadyStateEvolver::random(
//!         64,
//!         |rng| Bits::random(20, rng),
//!         |g: &Bits| g.count_ones() as f64,
//!         rng,
//!     )
//!     .select(Tournament::new(3))
//!     .cross(SinglePoint)
//!     .mutate(BitFlip)
//!     .max_generations(300)
//!     .run();
//!
//! assert!(*result.best().objective() > 15.0);
//! ```

use rand::Rng;

use crate::engine::{
    FitnessTarget, Generation, MaxEvaluations, MaxGenerations, NoImprovement, RunResult,
    SolutionFound, StopCondition,
};
use crate::genome::Genome;
use crate::individual::{Individual, Population};
use crate::operator::{Cross, Mutate, Repair, Select, Tournament};
use crate::sampling::sample_indices;

/// Which members of the population a steady-state step replaces with its
/// children.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Replacement {
    /// The least-fit individuals, the default and the classic
    /// steady-state behaviour.
    Worst,
    /// The fittest individuals.
    Best,
    /// Randomly chosen individuals (sampled without replacement).
    Random,
}

/// A steady-state genetic algorithm: breed one small family per step and
/// replace only the worst members of the population.
///
/// The API mirrors [`Evolver`](crate::Evolver): same selectors,
/// crossovers, mutators, conditions and builders, so switching between the
/// two is usually a one-word change. The behavioural differences:
///
/// - one step breeds exactly one family (a selected pair; without a
///   crossover operator, a single selected parent), instead of a whole
///   generation;
/// - each step evaluates only its own children (1 or 2 fitness
///   evaluations, never `population.len()`);
/// - children enter the population by replacing the `replace_size`
///   least-fit individuals (default 2, configurable via
///   [`replace_worst`](Self::replace_worst) (default),
///   [`replace_best`](Self::replace_best) or
///   [`replace_random`](Self::replace_random));
/// - both parents come from the selection operator, drawn independently;
///   the two may coincide, exactly as in the generational
///   [`Evolver`](crate::Evolver);
/// - there is no elitism knob: steady-state replacement is already
///   elitist, the fittest individuals are never the replacement
///   candidates unless the population is smaller than `replace_size`.
///
/// Like [`Evolver`](crate::Evolver), this type carries no termination
/// condition of its own: add one with [`max_generations`](Self::max_generations),
/// [`stop_on_fitness`](Self::stop_on_fitness),
/// [`stop_on_stagnation`](Self::stop_on_stagnation),
/// [`stop_on_evaluations`](Self::stop_on_evaluations),
/// [`stop_on_solution`](Self::stop_on_solution) or
/// [`stop_when`](Self::stop_when). Without a condition the run loops
/// forever.
///
/// # Design notes
///
/// - Deterministic replacement policies. Children replace the
///   [`replace_worst`](Self::replace_worst) individuals by default;
///   [`replace_best`](Self::replace_best) and
///   [`replace_random`](Self::replace_random) are the alternatives. The
///   policy is always explicit and deterministic, easier to reason about
///   and to test than a stochastic one.
/// - Fixed family size. Every step breeds one family from exactly two
///   parents drawn through independent selection draws.
/// - Composable configuration. Termination is the [`StopCondition`]
///   list shared with [`Evolver`](crate::Evolver), genome repair is the
///   [`repair`](Self::repair) strategy, and worst-slot replacement uses a
///   deterministic `total_cmp` sort with index tie-breaks.
pub struct SteadyStateEvolver<G: Genome, F, R: Rng> {
    // Shared with each handed-out `Generation`: the post-replacement
    // population costs a refcount bump instead of a deep clone, and
    // `Arc::make_mut` clones only when a generation still holds its
    // handle.
    population: std::sync::Arc<Population<G>>,
    fitness: F,
    rng: R,
    selector: Box<dyn Select<G, R> + Send + Sync>,
    crossover: Option<Box<dyn Cross<G, R> + Send + Sync>>,
    mutation: Option<Box<dyn Mutate<G, R> + Send + Sync>>,
    crossover_rate: f64,
    mutation_rate: f64,
    replace_size: usize,
    replacement: Replacement,
    conditions: Vec<Box<dyn StopCondition<G> + Send + Sync>>,
    #[allow(clippy::type_complexity)] // boxed solution predicate; see `solution_when`
    solution_when: Option<Box<dyn Fn(&G) -> bool + Send + Sync>>,
    repair: Option<Box<dyn Repair<G, R> + Send + Sync>>,
    // One-shot flag: set by `repair`, consumed by the first step, which
    // repairs and re-evaluates the seed population.
    repair_pending: bool,
    best_ever: Option<Individual<G>>,
    stagnation: usize,
    evaluations: usize,
    index: usize,
    finished: bool,
    started: std::time::Instant,
}

impl<G: Genome, F, R: Rng> SteadyStateEvolver<G, F, R> {
    /// Create a steady-state evolver over an already-evaluated population.
    ///
    /// Panics (via [`Population::new`]) if the population is empty.
    pub fn new(population: Population<G>, fitness: F, rng: R) -> Self {
        Self {
            population: std::sync::Arc::new(population),
            fitness,
            rng,
            selector: Box::new(Tournament::new(2)),
            crossover: None,
            mutation: None,
            crossover_rate: 1.0,
            mutation_rate: 1.0,
            replace_size: 2,
            replacement: Replacement::Worst,
            conditions: Vec::new(),
            solution_when: None,
            repair: None,
            repair_pending: false,
            best_ever: None,
            stagnation: 0,
            evaluations: 0,
            index: 0,
            finished: false,
            started: std::time::Instant::now(),
        }
    }

    /// Set the parent-selection operator (default: [`Tournament`] of size
    /// 2, mirroring [`Evolver`](crate::Evolver)).
    ///
    /// Each step draws both parents through this operator with
    /// independent draws, exactly as the generational
    /// [`Evolver`](crate::Evolver) does; the two parents of a family may
    /// therefore coincide.
    #[must_use]
    pub fn select<S>(mut self, selector: S) -> Self
    where
        S: Select<G, R> + Send + Sync + 'static,
    {
        self.selector = Box::new(selector);
        self
    }

    /// Set the crossover operator. Without it, each step breeds a mutated
    /// clone of a single selected parent and replaces one individual.
    #[must_use]
    pub fn cross<C>(mut self, crossover: C) -> Self
    where
        C: Cross<G, R> + Send + Sync + 'static,
    {
        self.crossover = Some(Box::new(crossover));
        self
    }

    /// Set the mutation operator. Without it, children are exact clones
    /// of their parents' genomes.
    #[must_use]
    pub fn mutate<M>(mut self, mutation: M) -> Self
    where
        M: Mutate<G, R> + Send + Sync + 'static,
    {
        self.mutation = Some(Box::new(mutation));
        self
    }

    /// Probability that crossover fires per breeding step (default
    /// `1.0`). Must be within `[0.0, 1.0]`.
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

    /// Probability that mutation fires per child (default `1.0`). Must be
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

    /// Update the crossover probability in place.
    ///
    /// Unlike the [`crossover_rate`](Self::crossover_rate) builder, this
    /// takes `&mut self` so the rate can be changed between steps, the
    /// adaptive schemes such as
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
        self.crossover_rate = rate;
    }

    /// Update the mutation probability in place.
    ///
    /// Unlike the [`mutation_rate`](Self::mutation_rate) builder, this
    /// takes `&mut self` so the rate can be changed between steps, the
    /// adaptive schemes such as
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
        self.mutation_rate = rate;
    }

    /// Replace the `size` least-fit individuals per step (the default),
    /// or choose another target with [`replace_best`](Self::replace_best)
    /// / [`replace_random`](Self::replace_random).
    ///
    /// `size` is clamped to the population length; with crossover the
    /// default `2` matches the two children of a family one-for-one, and
    /// without crossover a single child enters the least-fit slot.
    ///
    /// # Panics
    ///
    /// Panics if `size < 1`.
    #[must_use]
    pub const fn replace_worst(mut self, size: usize) -> Self {
        assert!(size >= 1, "replacement size must be at least 1");
        self.replace_size = size;
        self.replacement = Replacement::Worst;
        self
    }

    /// Replace the `size` fittest individuals per step.
    ///
    /// The steady-state mirror of a survival-of-the-weakest scheme:
    /// useful as a stress test of selection pressure, or to keep the
    /// population churning around the incumbent.
    ///
    /// # Panics
    ///
    /// Panics if `size < 1`.
    #[must_use]
    pub const fn replace_best(mut self, size: usize) -> Self {
        assert!(size >= 1, "replacement size must be at least 1");
        self.replace_size = size;
        self.replacement = Replacement::Best;
        self
    }

    /// Replace `size` randomly chosen individuals per step, sampled
    /// without replacement.
    ///
    /// The least-biased steady-state policy: replacement position carries
    /// no fitness information, so it preserves diversity longest at the
    /// cost of slower convergence than [`replace_worst`](Self::replace_worst).
    ///
    /// # Panics
    ///
    /// Panics if `size < 1`.
    #[must_use]
    pub const fn replace_random(mut self, size: usize) -> Self {
        assert!(size >= 1, "replacement size must be at least 1");
        self.replace_size = size;
        self.replacement = Replacement::Random;
        self
    }

    /// Stop after `max` steps ("generations" in the snapshot's vocabulary,
    /// one breeding event each).
    ///
    /// # Panics
    ///
    /// Panics if `max < 1`.
    #[must_use]
    pub fn max_generations(self, max: usize) -> Self {
        self.stop_when(MaxGenerations::new(max))
    }

    /// Stop once the best fitness ever seen reaches `target` (a
    /// maximization target; wrap with [`minimize`](crate::minimize::minimize) for
    /// minimization problems).
    ///
    /// # Panics
    ///
    /// Panics if `target` is not finite.
    #[must_use]
    pub fn stop_on_fitness(self, target: f64) -> Self {
        self.stop_when(FitnessTarget::new(target))
    }

    /// Stop after `limit` steps without improving the best-ever fitness.
    #[must_use]
    pub fn stop_on_stagnation(self, limit: usize) -> Self {
        self.stop_when(NoImprovement::new(limit))
    }

    /// Stop as soon as any individual satisfied the
    /// [`solution_when`](Self::solution_when) predicate.
    #[must_use]
    pub fn stop_on_solution(self) -> Self {
        self.stop_when(SolutionFound)
    }

    /// Stop once the run has spent `max` fitness evaluations.
    ///
    /// # Panics
    ///
    /// Panics if `max < 1`.
    #[must_use]
    pub fn stop_on_evaluations(self, max: usize) -> Self {
        self.stop_when(MaxEvaluations::new(max))
    }

    /// Add a termination condition. The run stops as soon as any condition
    /// returns `true`.
    #[must_use]
    pub fn stop_when<C>(mut self, condition: C) -> Self
    where
        C: StopCondition<G> + Send + Sync + 'static,
    {
        self.conditions.push(Box::new(condition));
        self
    }

    /// Predicate marking a genome as a solution. [`stop_on_solution`](Self::stop_on_solution)
    /// turns it into a termination condition, and every
    /// [`Generation::has_solution`] reflects it.
    #[must_use]
    pub fn solution_when<P>(mut self, pred: P) -> Self
    where
        P: Fn(&G) -> bool + Send + Sync + 'static,
    {
        self.solution_when = Some(Box::new(pred));
        self
    }

    /// Repair strategy: applied to every bred child after breeding and
    /// before evaluation. Use it to enforce genome invariants the
    /// operators may violate (e.g. clamping float genes back into
    /// bounds); see [`Repair`](crate::operator::Repair).
    ///
    /// When a strategy is configured, the initial population is repaired
    /// and re-evaluated before the first step, so seeds are held to the
    /// same invariant; the re-evaluation is not counted in
    /// [`evaluations`](Self::evaluations) (seed evaluation never was).
    #[must_use]
    pub fn repair<P>(mut self, repair: P) -> Self
    where
        P: Repair<G, R> + Send + Sync + 'static,
    {
        self.repair = Some(Box::new(repair));
        self.repair_pending = true;
        self
    }

    /// The current population.
    #[must_use]
    pub fn population(&self) -> &Population<G> {
        &self.population
    }

    /// The best individual ever seen across all steps.
    #[must_use]
    pub fn best_ever(&self) -> Option<&Individual<G>> {
        self.best_ever.as_ref()
    }

    /// Fitness evaluations spent so far (children only; the initial
    /// population is evaluated by the caller or by
    /// [`Self::random`] and is not counted).
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Number of breeding steps completed so far.
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Whether the evolver has exhausted its conditions (or been exhausted
    /// by iteration).
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }
}

impl<G: Genome, F, R: Rng> SteadyStateEvolver<G, F, R>
where
    F: Fn(&G) -> f64,
{
    /// Repair and re-evaluate the seed population, once, when a repair
    /// strategy is configured (the steady-state mirror of the generational
    /// [`Evolver`](crate::Evolver) seed pass). The re-evaluation is not
    /// counted in [`evaluations`](Self::evaluations).
    fn repair_seeds(&mut self) {
        self.repair_pending = false;
        let Some(repair) = self.repair.as_ref() else {
            return;
        };
        let genomes: Vec<G> = self
            .population
            .individuals()
            .iter()
            .map(|ind| ind.genome().clone())
            .map(|genome| repair.repair(genome, &mut self.rng))
            .collect();
        let fitness = &self.fitness;
        let individuals: Vec<Individual<G>> = genomes
            .into_iter()
            .map(|genome| Individual::evaluate(genome, fitness))
            .collect();
        *std::sync::Arc::make_mut(&mut self.population) = Population::new(individuals);
    }

    /// Select a pair of parents, breed one or two gated, repaired
    /// children, evaluate them, and replace the configured slots.
    /// Returns the post-replacement snapshot.
    fn step(&mut self) -> Generation<G> {
        // The seed pass runs ahead of the first breeding step, so a
        // malformed seed is never evaluated or replaced-as-best.
        if self.repair_pending {
            self.repair_seeds();
        }
        let size = self.population.len();
        let replace = self.replace_size.min(size);

        // Parents come from the selection operator, drawn independently;
        // the two may coincide, exactly as in the generational Evolver.
        let i1 = self.selector.select(&self.population, &mut self.rng);
        let i2 = self.selector.select(&self.population, &mut self.rng);
        let parents: [Individual<G>; 2] = [
            self.population.individuals()[i1].clone(),
            self.population.individuals()[i2].clone(),
        ];

        // Cross gate: without an operator (or when the draw fails),
        // the family is a single mutated clone of the first parent.
        let crosses = self.crossover.is_some() && self.rng.random::<f64>() < self.crossover_rate;
        let mut children: Vec<G> = if crosses {
            let (c1, c2) = {
                let cx = self.crossover.as_ref().expect("crossover presence checked");
                cx.cross(parents[0].genome(), parents[1].genome(), &mut self.rng)
            };
            vec![self.mutate_child(c1), self.mutate_child(c2)]
        } else {
            vec![self.mutate_child(parents[0].genome().clone())]
        };

        // Repair strategy: enforce genome invariants after breeding,
        // before evaluation.
        if let Some(repair) = &self.repair {
            children = children
                .into_iter()
                .map(|child| repair.repair(child, &mut self.rng))
                .collect();
        }

        self.evaluations += children.len();
        let evaluated: Vec<Individual<G>> = children
            .into_iter()
            .map(|g| Individual::evaluate(g, &self.fitness))
            .collect();

        // Replacement slots: the `replace` least-fit, fittest, or randomly
        // chosen individuals, in ascending index order for determinism.
        let slots: Vec<usize> = match self.replacement {
            Replacement::Worst | Replacement::Best => {
                let mut ranked: Vec<usize> = (0..size).collect();
                // `f64` is only `PartialOrd`, so compare with `total_cmp`
                // (NaN-safe, deterministic) rather than `sort_by_key`.
                // Sort ascending (least-fit first); `Best` reverses to
                // greatest-fit first.
                let fitness_of = |i: &usize| *self.population.individuals()[*i].objective();
                ranked.sort_unstable_by(|a, b| fitness_of(a).total_cmp(&fitness_of(b)));
                if self.replacement == Replacement::Best {
                    ranked.reverse();
                }
                let mut s: Vec<usize> = ranked.into_iter().take(replace).collect();
                s.sort_unstable();
                s
            }
            Replacement::Random => {
                // Distinct random slots, sampled without replacement.
                let mut s: Vec<usize> = sample_indices(&mut self.rng, size, replace).into_vec();
                s.sort_unstable();
                s
            }
        };

        // Replace the configured slots in the shared population.
        // `make_mut` clones only when a previously handed-out generation
        // still holds its handle; otherwise the step replaces in place,
        // with the same ascending-slot assignment order as before.
        let population = std::sync::Arc::make_mut(&mut self.population);
        for (slot, child) in slots.iter().zip(evaluated) {
            population.replace(*slot, child);
        }

        // Bookkeeping: best-ever, stagnation, solution flag, termination.
        let best = self.population.fittest().clone();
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
            .is_some_and(|pred| self.population.iter().any(|ind| pred(ind.genome())));

        let generation = Generation::new(
            self.index,
            std::sync::Arc::clone(&self.population),
            Some(best_ever),
            stagnation,
            self.evaluations,
            has_solution,
        );
        self.index += 1;

        if self.conditions.iter().any(|c| c.should_stop(&generation)) {
            self.finished = true;
        }

        generation
    }

    /// Apply mutation to one child genome, gated by `mutation_rate`.
    fn mutate_child(&mut self, genome: G) -> G {
        if let Some(mu) = &self.mutation {
            if self.rng.random::<f64>() < self.mutation_rate {
                return mu.mutate(&genome, &mut self.rng);
            }
        }
        genome
    }

    /// Run the steady-state algorithm to completion and return the result.
    ///
    /// Iterates until a condition fires. The result carries the last
    /// snapshot, the best individual ever seen, the step count, the
    /// fitness evaluations spent and the wall-clock duration.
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
        let generation = last.expect("a steady-state run yields its initial state");
        let best = self.best_ever.expect("best_ever set with the first step");
        RunResult::new(
            generation,
            best,
            self.index,
            self.evaluations,
            started.elapsed(),
        )
    }
}

impl<G: Genome, F, R: Rng> SteadyStateEvolver<G, F, R>
where
    F: Fn(&G) -> f64,
{
    /// Create a steady-state evolver over a fresh random population of
    /// `size` individuals drawn by `init` and evaluated with `fitness`.
    pub fn random<I>(size: usize, init: I, fitness: F, mut rng: R) -> Self
    where
        I: Fn(&mut R) -> G,
    {
        let population = Population::random(size, init, &fitness, &mut rng);
        Self::new(population, fitness, rng)
    }
}

impl<G: Genome, F, R: Rng> Iterator for SteadyStateEvolver<G, F, R>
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

#[cfg(test)]
mod tests {
    // Tests use exactly representable values, so small index casts are
    // intentional, and seeded runs are bit-exact, so strict float
    // comparison is the point of the determinism tests.
    #![allow(clippy::cast_precision_loss, clippy::float_cmp)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::Bits;
    use crate::genome::Seq;
    use crate::operator::{BitFlip, Random, RepairFn, SinglePoint, Tournament};

    fn onemax(g: &Bits) -> f64 {
        g.count_ones() as f64
    }

    fn evolver(max: usize) -> SteadyStateEvolver<Bits, fn(&Bits) -> f64, StdRng> {
        let rng = StdRng::seed_from_u64(123);
        SteadyStateEvolver::random(
            32,
            |rng| Bits::random(20, rng),
            onemax as fn(&Bits) -> f64,
            rng,
        )
        .select(Tournament::new(3))
        .cross(SinglePoint)
        .mutate(BitFlip)
        .max_generations(max)
    }

    /// A minimal evolver over a hand-built population of `size` distinct
    /// 8-bit genomes.
    ///
    /// The genomes are weight-2 bit patterns, so any two differ in at
    /// least two bits; a single-bit mutation can therefore never
    /// recreate one of them, which the replacement tests rely on. Fitness
    /// is set arbitrarily (distinct, `0..size`) so the worst and best
    /// are unambiguous; only bred children are re-evaluated with
    /// [`onemax`].
    fn toy(size: usize) -> SteadyStateEvolver<Bits, fn(&Bits) -> f64, StdRng> {
        let individuals = (0..size)
            .map(|i| {
                let mut bools = [false; 8];
                bools[i % 8] = true;
                bools[(i + 1) % 8] = true;
                Individual::new(Bits::from_bools(&bools), i as f64)
            })
            .collect();
        SteadyStateEvolver::new(
            Population::new(individuals),
            onemax as fn(&Bits) -> f64,
            StdRng::seed_from_u64(5),
        )
    }

    /// A selector that counts its invocations, then defers to [`Random`].
    /// Used to prove the evolver actually routes parent selection through
    /// the configured operator.
    #[derive(Debug)]
    struct CountingSelector {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl<G: Genome, R: Rng> Select<G, R> for CountingSelector {
        fn select(&self, population: &Population<G>, rng: &mut R) -> usize {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Random.select(population, rng)
        }
    }

    #[test]
    fn selector_routes_both_parents() {
        // Regression: the evolver must draw both parents through the
        // selection operator, not pick uniform indices itself.
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut e = toy(8).select(CountingSelector {
            calls: std::sync::Arc::clone(&calls),
        });
        e.step();
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "both parents must come from the selection operator"
        );
    }

    #[test]
    fn converges_on_one_max() {
        let result = evolver(400).run();
        assert!(
            *result.best().objective() >= 18.0,
            "steady-state GA should solve 20-bit OneMax, best = {}",
            *result.best().objective()
        );
    }

    #[test]
    fn evaluations_count_matches_children() {
        // No crossover: exactly one child per step.
        let mut e = toy(8);
        for _ in 0..5 {
            e.step();
        }
        assert_eq!(e.evaluations(), 5);

        // Cross on: exactly two children per step.
        let mut e = toy(8).cross(SinglePoint).crossover_rate(1.0);
        for _ in 0..5 {
            e.step();
        }
        assert_eq!(e.evaluations(), 10);
    }

    #[test]
    fn population_size_is_stable() {
        let mut e = SteadyStateEvolver::random(
            32,
            |rng| Bits::random(20, rng),
            onemax as fn(&Bits) -> f64,
            StdRng::seed_from_u64(123),
        )
        .select(Tournament::new(3))
        .cross(SinglePoint)
        .mutate(BitFlip);
        let size = e.population().len();
        for _ in 0..20 {
            let g = e.step();
            assert_eq!(g.population().len(), size);
        }
        assert_eq!(e.population().len(), size);
    }

    #[test]
    fn replace_worst_evicts_the_least_fit() {
        // toy(8) gives distinct weight-2 genomes (pairwise Hamming
        // distance >= 2) with distinct arbitrary fitness 0..7, so the
        // worst is the unique individual with fitness 0. Mutation is
        // forced on, so the replacement child differs from every parent
        // by one bit and can never recreate the evicted genome.
        let mut e = toy(8).replace_worst(1).mutate(BitFlip).mutation_rate(1.0);
        let evicted = e.population().worst().genome().clone();
        e.step();
        let after = e.population();
        assert!(
            !after.individuals().iter().any(|i| i.genome() == &evicted),
            "the evicted worst must be replaced by a child"
        );
        assert_eq!(after.len(), 8);
    }

    #[test]
    fn replace_best_evicts_the_fittest() {
        // The fittest is the unique individual with fitness 7.
        let mut e = toy(8).replace_best(1).mutate(BitFlip).mutation_rate(1.0);
        let evicted = e.population().fittest().genome().clone();
        e.step();
        let after = e.population();
        assert!(
            !after.individuals().iter().any(|i| i.genome() == &evicted),
            "the evicted fittest must be replaced by a child"
        );
        assert_eq!(after.len(), 8);
    }

    #[test]
    fn replace_random_evicts_a_random_slot() {
        // No crossover => one child per step; forced mutation makes the
        // child weight-1 or weight-3, so it can never coincide with a
        // weight-2 toy genome. `replace_random(1)` must therefore leave
        // exactly 7 of the original 8 genomes untouched and introduce
        // exactly one child in a randomly chosen slot.
        let original: Vec<Bits> = toy(8)
            .population()
            .iter()
            .map(|i| i.genome().clone())
            .collect();
        let mut e = toy(8).replace_random(1).mutate(BitFlip).mutation_rate(1.0);
        e.step();
        let after = e.population();
        let unchanged = after
            .individuals()
            .iter()
            .filter(|i| original.contains(i.genome()))
            .count();
        assert_eq!(
            unchanged, 7,
            "exactly one of eight slots must be replaced by the child"
        );
        assert_eq!(after.len(), 8);
    }

    #[test]
    fn is_seeded() {
        let a = evolver(30).run();
        let b = evolver(30).run();
        assert_eq!(*a.best().objective(), *b.best().objective());
        assert_eq!(
            a.best().genome().genes(),
            b.best().genome().genes(),
            "same seed must produce the same run"
        );
    }

    #[test]
    fn repair_strategy_applies_to_seeds_and_children() {
        // The strategy runs once per seed genome (the one-shot seed
        // pass) plus once per bred child: toy(2) with crossover breeds
        // two children in a single step, and replace_worst(2) puts both
        // in the population. The strategy also forces bit 0 on, and
        // individual 1 of toy(2) starts without it, so the final
        // assertion is meaningful for both seeds and children.
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = std::sync::Arc::clone(&calls);
        let mut e = toy(2)
            .cross(SinglePoint)
            .replace_worst(2)
            .repair(RepairFn::new(move |mut g: Bits, _: &mut StdRng| {
                counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                g.set(0, true);
                g
            }));
        e.step();
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            4,
            "the strategy must run on both seeds and both bred children"
        );
        assert!(
            e.population().iter().all(|i| i.genome().get(0)),
            "every individual must satisfy the repair invariant"
        );
    }

    #[test]
    fn repair_strategy_repairs_and_reevaluates_seeds() {
        // A seed with a fabricated objective must be repaired and
        // re-evaluated before the first step: the strategy forces bit 0
        // on, and the fabricated 42.0 may never reach the best-ever
        // tracking.
        // Without the re-evaluation the stale 42.0 would rank as the
        // fittest and survive replacement; with it, seed 0 re-evaluates
        // to 2.0 (bits 0 and 1), lands in the worst slot, and the
        // replacement child (a clone of the fittest parent) takes over.
        let population = Population::new(vec![
            Individual::new(
                Bits::from_bools(&[false, true, false, false, false, false, false, false]),
                42.0,
            ),
            Individual::new(Bits::from_bools(&[true; 8]), 8.0),
        ]);
        let mut e = SteadyStateEvolver::new(
            population,
            onemax as fn(&Bits) -> f64,
            StdRng::seed_from_u64(31),
        )
        .repair(RepairFn::new(|mut g: Bits, _: &mut StdRng| {
            g.set(0, true);
            g
        }))
        .replace_worst(1);
        e.step();
        assert!(
            e.population().iter().all(|i| i.genome().get(0)),
            "seeds must be repaired before the first step"
        );
        assert!(
            e.population().iter().all(|i| *i.objective() != 42.0),
            "the fabricated objective must be replaced by a re-evaluation"
        );
        assert_eq!(
            *e.best_ever()
                .expect("best_ever set with the first step")
                .objective(),
            8.0,
            "the fabricated objective must never enter best_ever"
        );
        // The seed pass itself is not counted: one bred child, one
        // evaluation.
        assert_eq!(e.evaluations(), 1);
    }

    #[test]
    fn stop_on_evaluations_fires() {
        // Two children per step: budgets 5 stop after the 6th evaluation
        // (steps at 2, 4, 6 >= 5).
        let result = toy(8).cross(SinglePoint).stop_on_evaluations(5).run();
        assert_eq!(result.evaluations(), 6);
        assert_eq!(result.generations_run(), 3);
    }

    #[test]
    fn max_generations_counts_steps() {
        let result = evolver(11).run();
        assert_eq!(result.generations_run(), 11);
    }

    #[test]
    fn best_ever_never_regresses() {
        let mut e = SteadyStateEvolver::random(
            32,
            |rng| Bits::random(20, rng),
            onemax as fn(&Bits) -> f64,
            StdRng::seed_from_u64(123),
        )
        .select(Tournament::new(3))
        .cross(SinglePoint)
        .mutate(BitFlip);
        let mut prev = 0.0;
        for _ in 0..50 {
            let g = e.step();
            let best = *g.best_ever().objective();
            assert!(best >= prev, "best_ever must be monotone");
            prev = best;
        }
    }

    #[test]
    fn adaptive_rate_setters_work() {
        let mut e = SteadyStateEvolver::random(
            32,
            |rng| Bits::random(20, rng),
            onemax as fn(&Bits) -> f64,
            StdRng::seed_from_u64(123),
        )
        .select(Tournament::new(3))
        .cross(SinglePoint)
        .mutate(BitFlip);
        e.set_crossover_rate(0.5);
        e.set_mutation_rate(0.25);
        let g = e.step();
        assert_eq!(g.population().len(), e.population().len());
    }

    #[test]
    fn iterator_terminates_on_condition() {
        let mut e = evolver(4);
        let mut count = 0;
        while e.next().is_some() {
            count += 1;
        }
        assert_eq!(count, 4);
        assert!(e.is_finished());
    }

    #[test]
    #[should_panic(expected = "replacement size must be at least 1")]
    fn replace_worst_zero_panics() {
        let _ = toy(8).replace_worst(0);
    }

    #[test]
    #[should_panic(expected = "replacement size must be at least 1")]
    fn replace_best_zero_panics() {
        let _ = toy(8).replace_best(0);
    }

    #[test]
    #[should_panic(expected = "replacement size must be at least 1")]
    fn replace_random_zero_panics() {
        let _ = toy(8).replace_random(0);
    }

    #[test]
    #[should_panic(expected = "crossover rate must be within [0, 1]")]
    fn bad_crossover_rate_panics() {
        let _ = evolver(1).max_generations(1).crossover_rate(1.5);
    }

    #[test]
    #[should_panic(expected = "mutation rate must be within [0, 1]")]
    fn bad_mutation_rate_panics() {
        let _ = evolver(1).max_generations(1).mutation_rate(-0.1);
    }
}
