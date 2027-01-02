//! Repair strategies: post-breeding invariant enforcement as a nominal
//! operator.
//!
//! A [`Repair`] strategy receives a genome and returns it with the
//! strategy's invariants restored; [`RepairFn`] adapts a plain closure
//! for strategies that need no randomness.

use rand::Rng;

use crate::genome::Genome;

/// Restore a genome's invariants.
///
/// A `Repair` strategy is the operator-shaped counterpart of the genome
/// capability [`Repairable`](crate::Repairable): where
/// `Repairable::repair` restores a built-in genome's own invariants
/// inside [`Redraw`](crate::operator::Redraw), a `Repair` strategy
/// enforces run-configured invariants on freshly bred genomes. It is
/// the right tool for invariants the operators can break — a
/// segment-swap crossover on a [`Permutation`](crate::Permutation),
/// say — and for encodings that cannot guarantee their invariants
/// themselves.
///
/// The genome is passed and returned by value, so a strategy may
/// rebuild it through the lenient
/// [`Seq::from_genes`](crate::genome::Seq::from_genes) path, replace
/// it outright, or draw a replacement from the RNG. The RNG is the
/// run's, and any draws are part of the seeded stream.
///
/// Repair is correctness, not exploration: unlike crossover and
/// mutation, a strategy carries no probability of its own and is
/// applied unconditionally.
pub trait Repair<G: Genome, R: Rng>: std::fmt::Debug {
    /// Return `genome` with this strategy's invariants restored.
    fn repair(&self, genome: G, rng: &mut R) -> G;
}

/// A [`Repair`] strategy backed by a closure.
///
/// [`RepairFn::new`] adapts any `Fn(G) -> G` closure that is `Send +
/// Sync` into a strategy; a strategy that needs randomness implements
/// [`Repair`] directly. The closure carries no `Debug` bound —
/// closures implement neither `Debug` nor most other traits — so
/// [`Debug`](std::fmt::Debug) prints a fixed label instead.
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// // Reset an invalid permutation to the identity.
/// let reset = RepairFn::new(|g: Permutation| {
///     if g.is_valid() {
///         g
///     } else {
///         Permutation::identity(g.len())
///     }
/// });
/// let mut rng = StdRng::seed_from_u64(0);
/// let fixed = reset.repair(Permutation::from_genes(vec![1, 0, 1]), &mut rng);
/// assert!(fixed.is_valid());
/// ```
pub struct RepairFn<F> {
    f: F,
}

impl<F> RepairFn<F> {
    /// Wrap `f` as a repair strategy.
    #[must_use]
    pub fn new(f: F) -> Self {
        Self { f }
    }
}

impl<F, G, R> Repair<G, R> for RepairFn<F>
where
    G: Genome,
    R: Rng,
    F: Fn(G) -> G + Send + Sync,
{
    fn repair(&self, genome: G, _rng: &mut R) -> G {
        (self.f)(genome)
    }
}

// Manual impl: the derive would add an `F: Debug` bound that closures
// never satisfy, and that the `Repair` supertrait would then demand at
// every use site (the `MetaCrossover` lesson).
impl<F> std::fmt::Debug for RepairFn<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RepairFn(<closure>)")
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::{Permutation, Seq};

    #[test]
    fn repair_fn_restores_an_invalid_genome() {
        let reset = RepairFn::new(|g: Permutation| Permutation::identity(g.len()));
        let mut rng = StdRng::seed_from_u64(0);
        let fixed = reset.repair(Permutation::from_genes(vec![1, 0, 1]), &mut rng);
        assert!(fixed.is_valid());
        assert_eq!(fixed.genes(), &[0, 1, 2]);
    }

    #[test]
    fn debug_is_printable_without_a_closure_bound() {
        // Closures are not `Debug`: the manual impl keeps `RepairFn`
        // printable, and `Repair` usable where a `Debug` supertrait is
        // required.
        let reset = RepairFn::new(|g: Permutation| g);
        assert!(format!("{reset:?}").contains("RepairFn"));
    }
}
