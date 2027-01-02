//! The evolution engine: [`Generation`] and [`MultiObjectiveGeneration`]
//! snapshots, composable termination conditions ([`StopCondition`],
//! [`MultiObjectiveStopCondition`]), and the drivers: [`Evolver`] and
//! [`MultiObjectiveEvolver`] for scalar and vector objectives,
//! [`SteadyStateEvolver`] for steady-state breeding, [`Islands`] and
//! [`MultiObjectiveIslands`] for the scalar and vector island models.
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
//! The two engines that share a core are [`Evolver`] and
//! [`MultiObjectiveEvolver`]: scalar and multi-objective search summarize
//! a run differently, scalar search tracking a best-ever individual and a
//! stagnation counter, vector search tracking a Pareto front with no
//! total order to rank by. The engines share the breeding mechanics in a
//! private core (selection, crossover, mutation, survival, evaluation
//! counting and the repair strategy) and a shared builder surface, so both
//! accept the same operators and the same rates.
//!
//! The split extends to the types a run produces. Scalar iterations yield
//! [`Generation`]s and [`Evolver::run`] a [`RunResult`] owning the best
//! individual; multi-objective iterations yield [`MultiObjectiveGeneration`]s
//! carrying the front, and [`MultiObjectiveEvolver::run`] a
//! [`MultiObjectiveRunResult`] owning the final front. Termination follows the
//! same pattern: [`StopCondition`] and [`MultiObjectiveStopCondition`] are
//! separate traits, and the kind-agnostic conditions ([`MaxGenerations`],
//! [`MaxEvaluations`], [`SolutionFound`], [`StopWhen`]) implement both,
//! so a budget or a `solution_when` predicate works on either engine
//! unchanged. The island models split the same way: [`Islands`] merges
//! scalar generations, [`MultiObjectiveIslands`] merges vector ones,
//! both underneath the shared [`Migrate`] trait (its objective parameter
//! defaults to the scalar case).

mod core;
mod evolver;
mod generation;
mod islands;
mod migration;
mod multi_objective;
mod multi_objective_islands;
mod result;
mod steady_state;
mod stop;

pub use evolver::Evolver;
pub use generation::{Generation, MultiObjectiveGeneration};
pub use islands::Islands;
pub use migration::{
    Clockwise, FullyConnected, Hypercube, IslandView, MetaMigration, Migrate, MigrateFn,
    RandomAssignment, RandomGraph, Star,
};
pub use multi_objective::MultiObjectiveEvolver;
pub use multi_objective_islands::MultiObjectiveIslands;
pub use result::{MultiObjectiveRunResult, RunResult};
pub use steady_state::SteadyStateEvolver;
pub use stop::{
    FitnessTarget, MaxEvaluations, MaxGenerations, MultiObjectiveStopCondition, NoImprovement,
    SolutionFound, StopCondition, StopWhen,
};

// Crate-internal: both engines build on the shared core and expand the
// same builder macro.
pub(crate) use core::{EngineCore, engine_api};
