//! Evolution operators: selection, crossover, mutation, survival,
//! repair, and meta-operators.
//!
//! All operators are plain values implementing small traits
//! ([`Select`], [`Cross`], [`Mutate`], [`Survive`], [`Repair`]), so
//! they are interchangeable and freely composable. The [`Evolver`](crate::Evolver)
//! accepts any combination; the meta-operators below bundle several
//! operators of one kind behind a single random choice.
//!
//! # Built-in operators
//!
//! ## Selection
//!
//! - [`Random`]: uniform random pick.
//! - [`Tournament`]: `size` random contenders, the fittest wins, sampled
//!   without replacement; the evolver's default (size 2).
//! - [`Roulette`]: fitness-proportionate wheel; weights are shifted
//!   positive automatically.
//! - [`Truncation`]: uniform pick among the `k` fittest individuals.
//! - [`LinearRank`]: probability linear in fitness rank, robust to
//!   fitness scaling.
//! - [`ExponentialRank`]: rank probability decaying as `c_base^rank`,
//!   scale-free, tunable selective pressure.
//! - [`StochasticUniversal`]: one-pointer stochastic universal sampling.
//! - [`Boltzmann`]: temperature-controlled weighting; a low temperature
//!   concentrates on the fittest.
//! - [`Neighborhood`]: fittest among the geometric nearest neighbours in
//!   scaled gene space, for local exploitation and cluster diversity.
//!
//! Three built-ins rank vector objectives (`Vec<f64>`) by dominance
//! instead of a scalar fitness:
//!
//! - [`ParetoTournament`]: `size` random contenders, a random one of
//!   those on the contestants' Pareto front.
//! - [`DominanceTournament`]: two contenders, the dominated one loses;
//!   mutually non-dominated contenders draw a random winner (NSGA-II).
//! - [`ParetoFrontSelection`]: uniform pick among the population's Pareto front.
//!
//! [`Random`] ignores objectives entirely and implements both
//! instantiations, so the uniform baseline works in multi-objective
//! runs as well.
//!
//! ## Cross
//!
//! The segment operators work on any [`Seq`](crate::genome::Seq) genome:
//!
//! - [`SinglePoint`]: swap the parents' tails after a random pivot.
//! - [`MultiPoint`]: alternate segments at several cut points.
//! - [`Uniform`]: each gene drawn from either parent, 50/50.
//! - [`HalfUniform`]: swap exactly half of the differing positions.
//!
//! Order-preserving operators, for [`Permutation`](crate::Permutation)
//! genomes:
//!
//! - [`OrderCross`]: order crossover (OX1).
//! - [`PartialMatched`]: partially mapped crossover (PMX).
//! - [`Cycle`]: cycle crossover (CX); preserves positional information.
//! - [`PositionBased`]: keep `count` positions, refill in parent order.
//! - [`PrefixOrder`]: prefix-order crossover (POX/DPX).
//!
//! Real-coded operators, for genomes whose genes are `f64`:
//!
//! - [`Arithmetic`]: convex combination of the parents' genes.
//! - [`Blend`]: BLX-α, uniform draws from the interval extended beyond
//!   the parents.
//! - [`SimulatedBinary`]: SBX, a shared spread distribution per gene pair.
//!
//! The segment-swapping operators (`SinglePoint`, `MultiPoint`, `Uniform`,
//! `HalfUniform`) are not valid for [`Permutation`](crate::Permutation)
//! genomes; use the order-preserving operators for ordering problems.
//!
//! ## Mutation
//!
//! Each built-in attaches to whatever the genome can do:
//!
//! - [`BitFlip`]: flips exactly one random bit (any
//!   [`BitGenome`](crate::BitGenome)).
//! - [`Swap`]: exchanges two distinct positions (any [`Seq`](crate::genome::Seq)).
//! - [`Shuffle`]: shuffles a segment covering `fraction` of the genome
//!   (any [`Seq`](crate::genome::Seq)).
//! - [`Inversion`]: reverses a random segment (any [`Seq`](crate::genome::Seq)).
//! - [`Gaussian`]: adds `N(0, sigma)` noise to every gene (genes are
//!   `f64`).
//! - [`Polynomial`]: polynomial perturbation of one gene, clamped into
//!   scalar bounds (genes are `f64`).
//! - [`Redraw`]: replaces one random gene with a fresh random value (any
//!   [`Repairable`](crate::Repairable) genome).
//!
//! ## Repair
//!
//! A [`Repair`] strategy restores genome invariants after breeding: the
//! engines apply the configured strategy to every bred offspring (and
//! once to the seed population) before evaluation. [`RepairFn`] adapts
//! a plain closure; set a strategy with the engines' `repair` builder.
//!
//! ## Survive
//!
//! Survive decides how the next generation is formed from the parents and
//! the offspring:
//!
//! - [`FitnessSurvival`]: keep the `elite_count` fittest parents unchanged,
//!   then add the offspring (scalar objectives).
//! - [`ParetoSurvival`]: preserve the
//!   Pareto front of parents and offspring (vector objectives).
//! - [`CrowdingSurvival`]: keep the pool's best members by front rank and
//!   crowding distance, the NSGA-II environmental selection (vector
//!   objectives).
//!
//! ## Closure adapters
//!
//! Every operator trait has a `*Fn` adapter turning a plain closure into
//! an operator: [`SelectFn`], [`CrossFn`], [`MutateFn`], [`SurviveFn`]
//! and [`RepairFn`], plus [`MigrateFn`](crate::MigrateFn) for migration.
//! Each wraps an `Fn` closure that is `Send + Sync` and takes the method's
//! arguments minus the receiver, so a policy that does not warrant a named
//! type stays a one-liner. [`SurviveFn::with_quota`] additionally
//! overrides [`Survive::offspring_quota`]; the others use the trait's
//! defaults.
//!
//! ## Meta-operators
//!
//! [`MetaSelection`], [`MetaCrossover`] and [`MetaMutation`] hold several
//! operators of one kind and pick one at random per application, useful
//! for mixing exploration and exploitation:
//!
//! [`MetaSelection`] follows the objective type of [`Select`]: the
//! default bundle is scalar, and `MetaSelection::<_, _, Vec<f64>>` holds
//! the dominance selectors and objective-agnostic ones like [`Random`].
//! Bundles are homogeneous by type. Cross and mutation never see
//! objectives, so their meta-operators take no objective type.
//!
//! ```
//! use talgene::prelude::*;
//! use rand::rngs::StdRng;
//! use rand::SeedableRng;
//!
//! let mut rng = StdRng::seed_from_u64(0);
//! let a = Bits::from_bools(&[true, false, true, false]);
//! let b = Bits::from_bools(&[false, true, true, false]);
//!
//! // Pick between two crossovers uniformly at random, per call.
//! let cx = MetaCrossover::new(vec![
//!     Box::new(SinglePoint) as Box<dyn Cross<Bits, StdRng> + Send + Sync>,
//!     Box::new(Uniform),
//! ]);
//! let (c1, c2) = cx.cross(&a, &b, &mut rng);
//! assert_eq!(c1.len(), 4);
//! assert_eq!(c2.len(), 4);
//! ```
//!
//! # Mutation is encoding-dependent
//!
//! "Change a gene" means something different for bits, orderings, and
//! floats, so each built-in mutator attaches to whatever the genome can
//! do: [`BitFlip`] to bits, [`Swap`], [`Shuffle`], and [`Inversion`] to
//! any [`Seq`](crate::genome::Seq), [`Gaussian`] and [`Polynomial`] to `f64` genes, and
//! [`Redraw`] to genomes implementing the opt-in
//! [`Repairable`](crate::genome::Repairable) capability, since drawing a
//! fresh random gene is the encoding's job.
//! [`Floats`](crate::Floats) deliberately does not implement that
//! capability: it stores no bounds, so any default draw range would be
//! arbitrary; implement [`Repairable`](crate::genome::Repairable) for a
//! float genome that knows its own domain instead. For a custom
//! mutation, implement [`Mutate`] for your genome and pass it to
//! [`Evolver::mutate`](crate::Evolver::mutate) or bundle it with the
//! built-ins via [`MetaMutation`].
//!
//! # Design notes
//!
//! Operators are stateless: probabilities live on the evolver, not on
//! the operators. Every crossover, mutator and selector is a pure value
//! that never gates itself; the engine's `crossover_rate` and
//! `mutation_rate` gate every draw instead. To gate an operator inside a
//! composition (a meta-operator or a custom parent loop), wrap it in a
//! stateful operator that draws its own coin.
//!
//! Repair is correctness, not exploration: a [`Repair`] strategy is
//! never gated by a probability. Where `crossover_rate` and
//! `mutation_rate` gate their operators, the engine applies the
//! configured strategy unconditionally to every bred genome (and once
//! to the seed population). A strategy may draw from the run's RNG;
//! those draws are part of the seeded stream.
//!
//! There is no hidden run state. Generations carry the population plus
//! best-ever and evaluation counts; any further statistic (population
//! mean or std fitness, operator fire rates) is computed on demand from
//! `generation.population()` rather than threaded through the run.
//!
//! The mutator capabilities keep genomes valid by construction:
//! [`Swap`], [`Shuffle`], and [`Inversion`] permute existing genes,
//! which preserves a permutation in a way that redrawing genes at random
//! would not, and for uniform bits a [`Redraw`] is exactly a [`BitFlip`].

mod crossover;
mod meta;
mod mutation;
mod real;
mod repair;
mod selection;
mod survival;

pub use crossover::{
    Arithmetic, Blend, Cross, CrossFn, Cycle, HalfUniform, MultiPoint, OrderCross, PartialMatched,
    PositionBased, PrefixOrder, SimulatedBinary, SinglePoint, Uniform,
};
pub use meta::{MetaCrossover, MetaMutation, MetaSelection};
pub use mutation::{
    BitFlip, Gaussian, Inversion, Mutate, MutateFn, Polynomial, Redraw, Shuffle, Swap,
};
pub use repair::{Repair, RepairFn};
pub use selection::{
    Boltzmann, DominanceTournament, ExponentialRank, LinearRank, Neighborhood,
    ParetoFrontSelection, ParetoTournament, Random, Roulette, Select, SelectFn,
    StochasticUniversal, Tournament, Truncation,
};
pub use survival::{CrowdingSurvival, FitnessSurvival, ParetoSurvival, Survive, SurviveFn};
