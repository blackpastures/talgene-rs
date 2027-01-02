//! The multi-objective engine: [`MultiObjectiveEvolver`], the
//! counterpart of the scalar
//! [`Evolver`](crate::engine::Evolver), built on the same shared engine
//! core.
//!
//! Talgene represents several objectives with the generalized
//! [`Individual`](crate::Individual)/[`Population`](crate::Population)
//! types: pass a vector objective type (here `Vec<f64>`) instead of the
//! scalar default `f64`, and the same genomes, crossover and mutation
//! operators keep working; they are fitness-agnostic. Ranking is
//! inherently different: instead of one scalar fitness there is Pareto
//! dominance, implemented by the [`pareto`](crate::pareto) utilities and
//! the Pareto operators ([`ParetoTournament`](crate::operator::ParetoTournament),
//! [`ParetoFrontSelection`](crate::operator::ParetoFrontSelection) and
//! [`ParetoSurvival`](crate::operator::ParetoSurvival)).
//!
//! # Quick start
//!
//! Two conflicting objectives over a bitset: reward the set bits and the
//! zero bits. Higher is better for both, so no single genome wins
//! outright: the run converges to a front of trade-off solutions.
//!
//! ```
//! use talgene::engine::MultiObjectiveEvolver;
//! use talgene::operator::ParetoTournament;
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

use std::sync::Arc;
use std::time::Instant;

use rand::Rng;

use crate::engine::{
    EngineCore, MaxEvaluations, MaxGenerations, MultiObjectiveGeneration, MultiObjectiveRunResult,
    MultiObjectiveStopCondition, SolutionFound, engine_api,
};
use crate::genome::Genome;
use crate::individual::{Individual, Population};
use crate::operator::{Cross, Mutate, ParetoSurvival, ParetoTournament, Repair, Select, Survive};
use crate::pareto::pareto_front_of;

/// Multi-objective evolution: a fluent builder and an iterator of
/// [`MultiObjectiveGeneration`]s over vector objectives.
///
/// `G` is the genome, `F` the vector objective (`Fn(&G) -> Vec<f64>`,
/// every component maximized) and `R` the random number generator. This is
/// the multi-objective counterpart of
/// [`Evolver`](crate::engine::Evolver): the same builders, the
/// same iteration, the same `run`, but selection and survivor selection
/// work by Pareto dominance instead of a single fitness number. For the
/// island-model counterpart (several of these evolvers exchanging front
/// individuals), see
/// [`MultiObjectiveIslands`](crate::engine::MultiObjectiveIslands).
///
/// Build with [`MultiObjectiveEvolver::new`] or
/// [`MultiObjectiveEvolver::random`], configure with the consuming builder
/// methods [`Evolver`](crate::engine::Evolver) offers, then either
/// iterate generations or call
/// [`MultiObjectiveEvolver::run`].
///
/// # Defaults
///
/// - Selection: [`ParetoTournament`] of size 2.
/// - Survive: [`ParetoSurvival`] preserving the Pareto front of parents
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
    conditions: Vec<Box<dyn MultiObjectiveStopCondition<G> + Send + Sync>>,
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
    /// Any [`MultiObjectiveStopCondition`] works, including a
    /// [`StopWhen`](crate::engine::StopWhen) closure over the
    /// generations:
    ///
    /// ```
    /// use talgene::engine::MultiObjectiveEvolver;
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
    /// .stop_when(StopWhen::new(|generation: &MultiObjectiveGeneration<Bits>| {
    ///     generation.front_size() >= 1
    /// }));
    /// assert!(evolver.next().is_some());
    /// ```
    #[must_use]
    pub fn stop_when<C>(mut self, condition: C) -> Self
    where
        C: MultiObjectiveStopCondition<G> + Send + Sync + 'static,
    {
        self.conditions.push(Box::new(condition));
        self
    }

    /// Consume a finished evolver's generation-0 snapshot without yielding it.
    ///
    /// The island model starts every island from its evaluated initial
    /// population and never surfaces an evolver-level generation 0, so
    /// the first [`make_generation`](Self::make_generation) call must
    /// breed immediately instead of re-yielding the starting population.
    pub(crate) fn skip_initial_generation(&mut self) {
        self.core.index = 1;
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

    /// Crate-internal entry point: run the seed repair pass when a repair
    /// strategy is configured and the seeds have not been repaired yet.
    /// Idempotent: the one-shot flag makes later calls no-ops.
    pub(crate) fn repair_seeds_if_pending(&mut self) {
        self.core.repair_seeds_if_pending();
    }

    /// Consume a finished population into a [`MultiObjectiveGeneration`], computing
    /// the Pareto front and checking termination conditions. Vector
    /// objectives have no best-ever tracking: there is no total order to
    /// track.
    fn finish_generation(
        &mut self,
        population: Arc<Population<G, Vec<f64>>>,
    ) -> MultiObjectiveGeneration<G> {
        let has_solution = self.core.has_solution(&population);
        let front = pareto_front_of(&population);
        let generation = MultiObjectiveGeneration::new(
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
    fn check_finished(&mut self, generation: &MultiObjectiveGeneration<G>) {
        if self.conditions.iter().any(|c| c.should_stop(generation)) {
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
    pub(crate) fn make_generation(&mut self) -> MultiObjectiveGeneration<G> {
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
    pub fn run(mut self) -> MultiObjectiveRunResult<G> {
        let started = self.core.started;
        let mut last: Option<MultiObjectiveGeneration<G>> = None;
        while !self.core.finished {
            last = Some(self.make_generation());
        }
        let generation = last.expect("an evolver always yields its initial generation");
        let front: Vec<Individual<G, Vec<f64>>> = generation
            .front_individuals()
            .into_iter()
            .cloned()
            .collect();
        MultiObjectiveRunResult::new(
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
    type Item = MultiObjectiveGeneration<G>;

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
    pub(crate) fn make_generation(&mut self) -> MultiObjectiveGeneration<G> {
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
    pub fn run(mut self) -> MultiObjectiveRunResult<G> {
        let started = self.core.started;
        let mut last: Option<MultiObjectiveGeneration<G>> = None;
        while !self.core.finished {
            last = Some(self.make_generation());
        }
        let generation = last.expect("an evolver always yields its initial generation");
        let front: Vec<Individual<G, Vec<f64>>> = generation
            .front_individuals()
            .into_iter()
            .cloned()
            .collect();
        MultiObjectiveRunResult::new(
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
    type Item = MultiObjectiveGeneration<G>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.core.finished {
            return None;
        }
        Some(self.make_generation())
    }
}

#[cfg(test)]
mod tests {
    // Tests use fixed seeds and exactly representable values, so strict float
    // comparisons and small index casts are intentional.
    #![allow(clippy::float_cmp, clippy::cast_precision_loss)]

    use std::time::Duration;

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::Bits;
    use crate::operator::{BitFlip, RepairFn, SinglePoint};

    /// Two conflicting objectives: reward set bits and reward zero bits.
    fn two_objectives(g: &Bits) -> Vec<f64> {
        vec![g.count_ones() as f64, (g.len() - g.count_ones()) as f64]
    }

    /// `OneMax` padded with a constant second objective: dominance reduces to a
    /// strict order on the first, so the front is the argmax set.
    fn onemax_padded(g: &Bits) -> Vec<f64> {
        vec![g.count_ones() as f64, 0.0]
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
        .survive(ParetoSurvival::new(false))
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
    fn repair_strategy_constrains_bred_offspring() {
        // Bit 0 is "forbidden"; the repair strategy clears it on every
        // bred genome, so no front member may carry it.
        let objectives = |g: &Bits| {
            vec![
                g.count_ones() as f64 - if g.get(0) { 1000.0 } else { 0.0 },
                0.0,
            ]
        };
        let clear_bit0 = RepairFn::new(|mut g: Bits, _: &mut StdRng| {
            g.set(0, false);
            g
        });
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

    #[test]
    fn population_advances_between_generations() {
        // Regression: the breeding stock must be the previous generation.
        // If the engine failed to store each next population, every
        // generation would breed from the frozen starting population.
        let mut evolver = MultiObjectiveEvolver::random(
            16,
            |rng| Bits::random(8, rng),
            two_objectives,
            StdRng::seed_from_u64(21),
        )
        .cross(SinglePoint)
        .mutate(BitFlip)
        .max_generations(4);
        let initial: Vec<Vec<f64>> = evolver
            .population()
            .iter()
            .map(|ind| ind.objective().clone())
            .collect();
        for _ in 0..3 {
            evolver.next().expect("generation");
        }
        let advanced: Vec<Vec<f64>> = evolver
            .population()
            .iter()
            .map(|ind| ind.objective().clone())
            .collect();
        assert_ne!(
            initial, advanced,
            "the population must advance between generations"
        );
    }
}
