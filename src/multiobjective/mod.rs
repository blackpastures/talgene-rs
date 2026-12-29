//! Native multi-objective evolution: Pareto dominance, front utilities,
//! Pareto selectors, and the [`MultiObjectiveEvolver`] engine.
//!
//! Talgene represents several objectives with the generalized
//! [`Individual`](crate::Individual)/[`Population`](crate::Population)
//! types: pass a vector objective type (here
//! `Vec<f64>`) instead of the scalar default `f64`, and the same genomes,
//! crossover and mutation operators keep working; they are fitness-agnostic.
//! Ranking, on the other hand, is inherently different: instead of one scalar
//! fitness there is Pareto dominance. This module provides the Pareto
//! machinery and [`MultiObjectiveEvolver`], the multi-objective engine: the
//! same builders and iteration as the scalar [`Evolver`](crate::Evolver),
//! with selection by dominance and Pareto front survival.
//!
//! # Quick start
//!
//! Two conflicting objectives over a bitset: reward the set bits and the
//! zero bits. Higher is better for both, so no single genome wins outright:
//! the run converges to a front of trade-off solutions.
//!
//! ```
//! use talgene::multiobjective::{MultiObjectiveEvolver, ParetoTournament};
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
//!
//! # Pareto utilities
//!
//! [`dominates`], [`pareto_front_indices`], [`pareto_front`] and
//! [`pareto_front_of`] implement the standard maximization convention (an
//! objective value is better when larger, the same convention as the scalar
//! [`Evolver`](crate::Evolver), so negate minimization objectives with
//! [`minimize`](crate::minimize::minimize) per component).
//!
//! # Selectors
//!
//! Selection uses the unified [`Selector`](crate::Selector) trait
//! at `O = Vec<f64>`: it returns one parent ranked by dominance.
//! [`ParetoTournament`] and [`FrontSelector`] are the built-ins.
//!
//! # Design notes
//!
//! - Selectors return one parent. Every selector here yields a
//!   single parent ranked by dominance: [`FrontSelector`] picks uniformly
//!   among the individuals on the current front, and [`ParetoTournament`]
//!   runs dominance tournaments.
//! - Pareto-front elitism by default. The Pareto front of parents and
//!   offspring is preserved every generation ([`ParetoSurvival`] with
//!   `front_elitism` on, the default);
//!   `.survive(ParetoSurvival::new(false))` lets the bred offspring
//!   simply replace the population.
//! - Exact dominance. Dominance is compared exactly, with no
//!   tolerance: duplicate objective vectors never dominate each other, so
//!   all copies stay on the front.
//! - Uniform front truncation. When the front exceeds the population
//!   size it is subsampled uniformly; there is no NSGA-II crowding
//!   distance.
//! - Any selector. [`MultiObjectiveEvolver`] accepts any vector
//!   [`Selector`](crate::Selector) and defaults to
//!   [`ParetoTournament`] of size 2.

mod engine;
mod operators;
mod pareto;

pub use engine::MultiObjectiveEvolver;
pub use operators::{FrontSelector, ParetoSurvival, ParetoTournament};
pub use pareto::{dominates, pareto_front, pareto_front_indices, pareto_front_of};
