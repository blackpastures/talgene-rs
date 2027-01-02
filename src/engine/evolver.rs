//! The scalar evolution engine: [`Evolver`], a fluent builder and an
//! iterator of [`Generation`]s over `f64` objectives, built on the
//! shared [`EngineCore`].

use std::sync::Arc;
use std::time::Instant;

use rand::Rng;

use crate::genome::Genome;
use crate::individual::{Individual, Population};
use crate::operator::{Cross, FitnessSurvival, Mutate, Repair, Select, Survive, Tournament};

use super::core::{EngineCore, engine_api};
use super::generation::Generation;
use super::result::RunResult;
use super::stop::{
    FitnessTarget, MaxEvaluations, MaxGenerations, NoImprovement, SolutionFound, StopCondition,
};

/// The genetic algorithm engine: a fluent builder and an iterator of
/// [`Generation`]s.
///
/// `G` is the genome, `F` the fitness function (`Fn(&G) -> f64`, higher is
/// better) and `R` the random number generator. For genuinely conflicting
/// objectives use
/// [`MultiObjectiveEvolver`](crate::engine::MultiObjectiveEvolver),
/// which selects by dominance and preserves the Pareto front instead of
/// ranking by one number.
///
/// Build with [`Evolver::new`] or [`Evolver::random`], configure with the
/// consuming builder methods ([`Evolver::cross`], [`Evolver::mutate`],
/// [`Evolver::survive`], …), then either iterate generations or call
/// [`Evolver::run`].
///
/// # Defaults
///
/// - Selection: [`Tournament`] of size 2.
/// - Survive: [`FitnessSurvival`] carrying one elite.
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
    /// [`StopWhen`](crate::engine::StopWhen) closure:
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
    /// strategy is configured and the seeds have not been repaired yet.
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
        if self.conditions.iter().any(|c| c.should_stop(generation)) {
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

#[cfg(test)]
mod tests {
    // Tests use exactly representable values, so small index casts are
    // intentional and strict float comparisons are safe (the objective
    // values under test are bit counts).
    #![allow(clippy::cast_precision_loss, clippy::float_cmp)]

    use std::time::Duration;

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::Bits;
    use crate::engine::StopWhen;
    use crate::genome::Seq;
    use crate::operator::RepairFn;
    use crate::operator::{BitFlip, SinglePoint, Tournament};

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
        let selector: Box<dyn Select<Bits, StdRng>> = Box::new(Tournament::new(2));
        let mut rng = StdRng::seed_from_u64(21);
        for _ in 0..20 {
            assert_eq!(
                *pop.individuals()[selector.select(&pop, &mut rng)].objective(),
                9.0
            );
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
    fn repair_strategy_repairs_and_reevaluates_seeds() {
        // Seeds are evaluated at construction, before any strategy
        // exists, so a malformed seed with a fabricated objective must
        // be repaired and re-evaluated before generation 0 is yielded:
        // the strategy forces bit 0 on, and the fabricated 42.0 may
        // never reach the best-ever tracking.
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
        .repair(RepairFn::new(|mut g: Bits, _: &mut StdRng| {
            g.set(0, true);
            g
        }))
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
    fn seeds_are_trusted_without_a_repair_strategy() {
        // Contract: without a configured strategy the engine never
        // touches the seed population; its validity is the caller's.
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
    fn repair_strategy_constrains_bred_offspring() {
        // Bit 0 is "forbidden": fitness penalises it heavily, and the
        // repair strategy clears it on every bred genome, so no
        // generation may ever see a penalised best.
        let fitness = |g: &Bits| g.count_ones() as f64 - if g.genes()[0] { 1000.0 } else { 0.0 };
        let clear_bit0 = RepairFn::new(|mut g: Bits, _: &mut StdRng| {
            g.set(0, false);
            g
        });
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
    fn repair_strategy_applies_without_crossover() {
        // Mutated clones go through the same repair path.
        let fitness = |g: &Bits| g.count_ones() as f64 - if g.genes()[0] { 1000.0 } else { 0.0 };
        let clear_bit0 = RepairFn::new(|mut g: Bits, _: &mut StdRng| {
            g.set(0, false);
            g
        });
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
