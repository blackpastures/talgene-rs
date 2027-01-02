//! The shared engine core: [`EngineCore`], the objective-kind-agnostic
//! population, operator, rate, repair and run-counter state together with
//! the breeding, evaluation and survival mechanics, and the `engine_api!`
//! macro that expands the same fluent builder surface onto each engine.

use std::sync::Arc;
use std::time::Instant;

use rand::Rng;

use crate::genome::Genome;
use crate::individual::{Individual, Population};
use crate::operator::{Cross, Mutate, Repair, Select, Survive};

/// The engine mechanics shared by [`Evolver`] and
/// [`MultiObjectiveEvolver`](crate::engine::MultiObjectiveEvolver).
///
/// Holds everything that does not depend on the objective kind: the
/// population, the operators and their rates, the repair strategy, the
/// solution predicate, and the run counters. Each engine adds its
/// kind-specific state (the termination conditions, plus best-ever and
/// stagnation tracking for scalar search), breeds and evaluates
/// through the core, and hands the finished population to its own
/// generation constructor.
pub(crate) struct EngineCore<G: Genome, F, R: Rng, O> {
    // Shared with each handed-out `Generation`: producing a generation
    // costs a refcount bump instead of a deep clone of the population.
    pub(crate) population: Arc<Population<G, O>>,
    pub(crate) objective: F,
    pub(crate) rng: R,
    pub(crate) selector: Box<dyn Select<G, R, O> + Send + Sync>,
    pub(crate) crossover: Option<Box<dyn Cross<G, R> + Send + Sync>>,
    pub(crate) mutation: Option<Box<dyn Mutate<G, R> + Send + Sync>>,
    pub(crate) survival: Box<dyn Survive<G, R, O> + Send + Sync>,
    pub(crate) crossover_rate: f64,
    pub(crate) mutation_rate: f64,
    #[allow(clippy::type_complexity)] // boxed solution predicate; see `solution_when`
    pub(crate) solution_when: Option<Box<dyn Fn(&G) -> bool + Send + Sync>>,
    pub(crate) repair: Option<Box<dyn Repair<G, R> + Send + Sync>>,
    // One-shot flag: set by `repair`, consumed by the first generation
    // call, which repairs and re-evaluates the seed population.
    pub(crate) repair_pending: bool,
    pub(crate) evaluations: usize,
    pub(crate) index: usize,
    pub(crate) finished: bool,
    pub(crate) started: Instant,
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
    /// operator decides how many are bred via [`Survive::offspring_quota`],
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
            // Selection returns the picked index; the parents are then
            // borrowed as references: crossover reads their genes inside
            // a scoped block, so neither parent needs cloning. Only the
            // no-crossover branch, which breeds a copy of `p1`, clones
            // the genome it consumes. The selection and rate-draw order
            // is unchanged, so seeded runs are bit-identical to the
            // cloning version.
            let i1 = self.selector.select(&self.population, &mut self.rng);
            let i2 = self.selector.select(&self.population, &mut self.rng);
            let p1 = &self.population.individuals()[i1];
            let p2 = &self.population.individuals()[i2];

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

        // Repair strategy: enforce genome invariants after breeding,
        // before evaluation (carried-over individuals are already valid
        // and skip this).
        if let Some(repair) = &self.repair {
            genomes = genomes
                .into_iter()
                .map(|genome| repair.repair(genome, &mut self.rng))
                .collect();
        }

        genomes
    }

    /// Whether any individual of `population` satisfies the
    /// `solution_when` predicate.
    pub(crate) fn has_solution(&self, population: &Population<G, O>) -> bool {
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
    /// strategy is configured.
    ///
    /// Seeds are evaluated at construction, before any strategy can be set,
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
        let genomes: Vec<G> = self
            .population
            .individuals()
            .iter()
            .map(|ind| ind.genome().clone())
            .map(|genome| repair.repair(genome, &mut self.rng))
            .collect();
        let objective = &self.objective;
        let individuals: Vec<Individual<G, O>> = genomes
            .into_iter()
            .map(|genome| Individual::evaluate(genome, objective))
            .collect();
        *Arc::make_mut(&mut self.population) = Population::new(individuals);
    }

    /// Crate-internal entry point: run [`repair_seeds`](Self::repair_seeds)
    /// when a repair strategy is configured and the seeds have not been
    /// repaired yet. Idempotent: the one-shot flag makes later calls
    /// no-ops.
    pub(crate) fn repair_seeds_if_pending(&mut self) {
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
    pub(crate) fn next_population(&mut self) -> Arc<Population<G, O>> {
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
    pub(crate) fn next_population(&mut self) -> Arc<Population<G, O>> {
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
/// [`Evolver`] (scalar objectives) and
/// [`MultiObjectiveEvolver`](crate::engine::MultiObjectiveEvolver)
/// (vector objectives) expose the same builder: every method below
/// configures the
/// shared [`EngineCore`] and is objective-kind agnostic, so it is written
/// once here and expanded into both engines instead of being duplicated.
/// The engine-specific parts (the constructors' defaults, the objective
/// type of [`stop_when`](Self::stop_when) and the run summaries) are
/// implemented per engine.
macro_rules! engine_api {
    ($engine:ident, $objective:ty) => {
        impl<G: Genome, F, R: Rng> $engine<G, F, R> {
            /// Set the selection operator
            /// (default: [`Tournament`](crate::operator::Tournament) of
            /// size 2 for scalar objectives;
            /// [`ParetoTournament`](crate::operator::ParetoTournament)
            /// of size 2 for vector objectives).
            #[must_use]
            pub fn select<S>(mut self, selector: S) -> Self
            where
                S: Select<G, R, $objective> + Send + Sync + 'static,
            {
                self.core.selector = Box::new(selector);
                self
            }

            /// Set the crossover operator. Without it, offspring are mutated
            /// clones of a single selected parent.
            #[must_use]
            pub fn cross<C>(mut self, crossover: C) -> Self
            where
                C: Cross<G, R> + Send + Sync + 'static,
            {
                self.core.crossover = Some(Box::new(crossover));
                self
            }

            /// Set the mutation operator. Without it, offspring are exact
            /// clones.
            #[must_use]
            pub fn mutate<M>(mut self, mutation: M) -> Self
            where
                M: Mutate<G, R> + Send + Sync + 'static,
            {
                self.core.mutation = Some(Box::new(mutation));
                self
            }

            /// Set the survival operator, which decides how the next
            /// generation is formed from the parents and the offspring
            /// (default: [`FitnessSurvival`](crate::operator::FitnessSurvival)
            /// carrying one elite for scalar objectives,
            /// [`ParetoSurvival`](crate::operator::ParetoSurvival)
            /// preserving the front for vector objectives).
            #[must_use]
            pub fn survive<S>(mut self, survival: S) -> Self
            where
                S: Survive<G, R, $objective> + 'static,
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
            /// generations, the adaptive schemes such as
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
            /// generations, the adaptive schemes such as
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
            /// containing at least one report
            /// [`Generation::has_solution`](crate::engine::Generation::has_solution)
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

            /// Set the repair strategy applied to every bred offspring
            /// genome, after crossover and mutation but before fitness
            /// evaluation.
            ///
            /// Use this to enforce genome invariants the operators can
            /// break (a segment-swap crossover on a permutation, say).
            /// The strategy is separate from the
            /// [`Repairable`](crate::Repairable) capability: that trait
            /// restores a built-in genome's invariants inside
            /// [`Redraw`](crate::operator::Redraw), while a strategy
            /// enforces whatever invariant you define; see
            /// [`Repair`](crate::operator::Repair) and
            /// [`RepairFn`](crate::operator::RepairFn).
            ///
            /// The initial population is held to the same invariant: when
            /// a strategy is configured, the seeds are repaired and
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
            /// .repair(RepairFn::new(|g: Permutation, _: &mut StdRng| {
            ///     if g.is_valid() {
            ///         g
            ///     } else {
            ///         Permutation::identity(g.len())
            ///     }
            /// }));
            /// ```
            #[must_use]
            pub fn repair<P>(mut self, repair: P) -> Self
            where
                P: Repair<G, R> + Send + Sync + 'static,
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
            /// ([`crate::engine::Migrate`]) to inject immigrants;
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

// The multi-objective engine expands the same builder surface onto
// its engine.
pub(crate) use engine_api;
