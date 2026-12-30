//! The island model: several [`Evolver`](crate::engine::Evolver)s ("islands") evolving independent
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

mod engine;
mod migration;

pub use engine::Islands;
pub use migration::{
    Clockwise, FullyConnected, Hypercube, IslandView, MetaMigration, Migrator, RandomAssignment,
    RandomGraph, Star,
};
