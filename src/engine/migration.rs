//! Migration machinery for the island model: the [`Migrate`] trait, the
//! built-in topologies, [`MetaMigration`] and [`MigrateFn`], a closure
//! adapter.
//!
//! # Design notes
//!
//! The trait carries the objective type as a defaulted parameter, the
//! same shape as [`Survive`](crate::operator::Survive): old-style
//! `impl Migrate<G, R> for X` blocks bind the scalar default and keep
//! compiling, while policies that never read the objective can be
//! written once for any `O`. The random-replacement topologies
//! ([`Clockwise`], [`RandomAssignment`]) are objective-agnostic and
//! serve both objective kinds; the worst-replacement topologies
//! ([`FullyConnected`] and friends) drop the receiver's least-fit
//! member, which needs a total order on `O`, so they remain
//! scalar-only.

use std::fmt;

use rand::Rng;
use rand::seq::SliceRandom;

use crate::genome::Genome;
use crate::individual::{Individual, Population};

/// A mutable view of one island during a migration round.
///
/// Handed to [`Migrate::migrate`]; one view per island, in island
/// order. The objective type `O` defaults to `f64` (the scalar case).
pub struct IslandView<'a, G: Genome, O = f64> {
    population: &'a mut Population<G, O>,
}

impl<'a, G: Genome, O> IslandView<'a, G, O> {
    pub(crate) fn new(population: &'a mut Population<G, O>) -> Self {
        Self { population }
    }

    /// The island's current population.
    #[must_use]
    pub fn population(&self) -> &Population<G, O> {
        self.population
    }

    /// Mutable access to the island's population (use [`Population::replace`]
    /// to inject immigrants).
    pub fn population_mut(&mut self) -> &mut Population<G, O> {
        self.population
    }
}

/// A migration policy: distributes donors among the islands after each
/// migration round.
///
/// `donors` holds, in island order, one contribution per island taken
/// before the round: for scalar objectives a clone of the island's
/// fittest individual, for vector objectives a uniformly random member
/// of the island's Pareto front (drawn by the engine before the round,
/// in island order, so seeded runs reproduce). `islands` are the
/// populations to modify, in the same order. Replacements are gated by
/// the policy's draws; implementations decide who receives what, and
/// where the immigrant lands.
///
/// The objective type `O` defaults to `f64` (the scalar case). Policies
/// that never read the objective can implement the trait for any `O`;
/// policies that rank the population (by fitness, or by a "worst"
/// member) need a total order on `O` and stay scalar.
pub trait Migrate<G: Genome, R: Rng, O = f64>: fmt::Debug + Send + Sync {
    /// Perform one migration round.
    fn migrate(
        &self,
        donors: &[Individual<G, O>],
        islands: &mut [IslandView<'_, G, O>],
        rng: &mut R,
    );
}

/// A [`Migrate`] policy backed by a closure.
///
/// [`MigrateFn::new`] adapts any closure that is `Send + Sync` into a
/// policy; the closure takes the donors, the mutable island views and
/// the run's RNG, and decides who receives what and where the immigrant
/// lands (via [`IslandView::population_mut`] and
/// [`Population::replace`]). The objective type follows [`Migrate`]'s
/// and defaults to `f64`. The closure carries no `Debug` bound
/// (closures implement neither `Debug` nor most other traits), so
/// [`Debug`](std::fmt::Debug) prints a fixed label instead.
///
/// ```
/// use std::sync::Arc;
/// use std::sync::atomic::{AtomicUsize, Ordering};
///
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let fitness = |g: &Bits| g.count_ones() as f64;
/// // Ring-style policy: every island receives its right neighbour's
/// // donor, replacing its own worst member.
/// let rounds = Arc::new(AtomicUsize::new(0));
/// let counter = Arc::clone(&rounds);
/// let share = MigrateFn::new(
///     move |donors: &[Individual<Bits>], islands: &mut [IslandView<'_, Bits>], _: &mut StdRng| {
///         let n = islands.len();
///         if n >= 2 {
///             for (i, island) in islands.iter_mut().enumerate() {
///                 let donor = &donors[(i + 1) % n];
///                 let idx = island.population().worst_index();
///                 island.population_mut().replace(idx, donor.clone());
///             }
///         }
///         counter.fetch_add(1, Ordering::Relaxed);
///     },
/// );
/// let result = Islands::new(2, 8, |rng| Bits::random(6, rng), fitness, StdRng::seed_from_u64(1))
///     .migration(share)
///     .migration_period(1)
///     .max_generations(3)
///     .run();
/// // One migration round per breeding step: generations 2 and 3.
/// assert_eq!(rounds.load(Ordering::Relaxed), 2);
/// assert!(*result.best().objective() >= 0.0);
/// ```
pub struct MigrateFn<F> {
    f: F,
}

impl<F> MigrateFn<F> {
    /// Wrap `f` as a migration policy.
    #[must_use]
    pub fn new(f: F) -> Self {
        Self { f }
    }
}

impl<F, G, O, R> Migrate<G, R, O> for MigrateFn<F>
where
    G: Genome,
    R: Rng,
    F: for<'a> Fn(&[Individual<G, O>], &mut [IslandView<'a, G, O>], &mut R) + Send + Sync,
{
    fn migrate(
        &self,
        donors: &[Individual<G, O>],
        islands: &mut [IslandView<'_, G, O>],
        rng: &mut R,
    ) {
        (self.f)(donors, islands, rng);
    }
}

// Manual impl: the derive would add an `F: Debug` bound that closures
// never satisfy (the `RepairFn` lesson).
impl<F> fmt::Debug for MigrateFn<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MigrateFn(<closure>)")
    }
}

/// Clockwise migration: every island receives the donor of its
/// left neighbour (ring topology), replacing a random member of the
/// receiving island with probability `probability`.
///
/// With `probability = 1.0` each island's donor is propagated around the
/// ring every round. The policy never reads the objective, so it serves
/// both objective kinds.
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

impl<G: Genome, R: Rng, O: Clone> Migrate<G, R, O> for Clockwise {
    fn migrate(
        &self,
        donors: &[Individual<G, O>],
        islands: &mut [IslandView<'_, G, O>],
        rng: &mut R,
    ) {
        let n = islands.len();
        if n < 2 {
            return;
        }
        for (i, island) in islands.iter_mut().enumerate() {
            if rng.random::<f64>() < self.probability {
                // Left neighbour: island `i - 1`, wrapping around.
                let donor = &donors[(i + n - 1) % n];
                let idx = rng.random_range(0..island.population().len());
                island.population_mut().replace(idx, donor.clone());
            }
        }
    }
}

/// Random migration: the donors (each island's contribution) are
/// shuffled and dealt out: island `i` receives `shuffled[i]`, replacing
/// a random member with probability `probability`.
///
/// Unlike [`Clockwise`], the donor graph changes every round. The policy
/// never reads the objective, so it serves both objective kinds.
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

impl<G: Genome, R: Rng, O: Clone> Migrate<G, R, O> for RandomAssignment {
    fn migrate(
        &self,
        donors: &[Individual<G, O>],
        islands: &mut [IslandView<'_, G, O>],
        rng: &mut R,
    ) {
        let n = islands.len();
        if n < 2 {
            return;
        }
        let mut shuffled: Vec<Individual<G, O>> = donors.to_vec();
        shuffled.shuffle(rng);
        for (island, donor) in islands.iter_mut().zip(shuffled) {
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
/// Scalar only: dropping the "worst" member needs a total order on
/// the objective, which vector objectives do not provide.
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

impl<G: Genome, R: Rng> Migrate<G, R, f64> for FullyConnected {
    fn migrate(&self, donors: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        for (src, donor) in donors.iter().enumerate() {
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
/// gated by a single probability draw. Scalar only: dropping the
/// "worst" member needs a total order on the objective, which vector
/// objectives do not provide.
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

impl<G: Genome, R: Rng> Migrate<G, R, f64> for Hypercube {
    fn migrate(&self, donors: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        if n & (n - 1) != 0 {
            // Not a power of two: preserve gene flow via the ring fallback.
            Clockwise::new(1.0).migrate(donors, islands, rng);
            return;
        }
        let dimension = usize::BITS - n.leading_zeros() - 1;
        for (src, donor) in donors.iter().enumerate() {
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
/// The whole round is gated by a single probability draw. Scalar only:
/// dropping the "worst" member needs a total order on the objective,
/// which vector objectives do not provide.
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

impl<G: Genome, R: Rng> Migrate<G, R, f64> for RandomGraph {
    fn migrate(&self, donors: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        for (src, donor) in donors.iter().enumerate() {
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
/// The whole round is gated by a single probability draw. Scalar only:
/// dropping the "worst" member needs a total order on the objective,
/// which vector objectives do not provide.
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

impl<G: Genome, R: Rng> Migrate<G, R, f64> for Star {
    fn migrate(&self, donors: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        let hub = rng.random_range(0..n);
        let donor = &donors[hub];
        for (dst, island) in islands.iter_mut().enumerate() {
            if dst == hub {
                continue;
            }
            let idx = island.population().worst_index();
            island.population_mut().replace(idx, donor.clone());
        }
    }
}

/// Meta migration: picks one of several [`Migrate`]s uniformly at random
/// per migration round.
///
/// The objective type `O` follows [`Migrate`]'s and defaults to `f64`
/// (the scalar case). Bundles are homogeneous by type: a scalar
/// migrator and a vector migrator are different trait objects and
/// cannot mix.
pub struct MetaMigration<G: Genome, R: Rng, O = f64> {
    operators: Vec<Box<dyn Migrate<G, R, O> + Send + Sync>>,
}

// Manual impl: the derive would add an `R: Debug` bound that the `Migrate`
// supertrait then demands at every use site.
impl<G: Genome, R: Rng, O> fmt::Debug for MetaMigration<G, R, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetaMigration")
            .field("operators", &self.operators)
            .finish()
    }
}

impl<G: Genome, R: Rng, O> MetaMigration<G, R, O> {
    /// Create a meta-migration from a non-empty list of operators.
    ///
    /// # Panics
    ///
    /// Panics if `operators` is empty.
    #[must_use]
    pub fn new(operators: Vec<Box<dyn Migrate<G, R, O> + Send + Sync>>) -> Self {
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

impl<G: Genome, R: Rng, O> Migrate<G, R, O> for MetaMigration<G, R, O> {
    fn migrate(
        &self,
        donors: &[Individual<G, O>],
        islands: &mut [IslandView<'_, G, O>],
        rng: &mut R,
    ) {
        let idx = rng.random_range(0..self.operators.len());
        self.operators[idx].migrate(donors, islands, rng);
    }
}

#[cfg(test)]
mod tests {
    // Tests use exactly representable values, so strict float comparison is
    // intentional.
    #![allow(clippy::float_cmp)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::Bits;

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

    fn donors(pops: &[Population<Bits>]) -> Vec<Individual<Bits>> {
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
        let donors = donors(&pops); // 1.0, 2.0, 3.0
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
        let donors = donors(&pops);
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
        let donors = donors(&pops);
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
        let donors = donors(&pops); // 1.0, 2.0, 3.0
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
        let donors = donors(&pops);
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
        let donors = donors(&pops); // 1.0, 2.0, 3.0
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
        let donors = donors(&pops);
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
        let donors = donors(&pops);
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
        let donors_a = donors(&pops_a);
        let donors_b = donors(&pops_b);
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
        let donors = donors(&pops);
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
        let donors = donors(&pops);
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

    // Vector-objective migrations. The objective values only tag
    // individuals here: the generalized policies never read them, and
    // donor identity is the engine's choice (a Pareto front member),
    // not the policy's.

    fn vec_pop(objectives: &[Vec<f64>]) -> Population<Bits, Vec<f64>> {
        Population::new(
            objectives
                .iter()
                .enumerate()
                .map(|(i, o)| Individual::new(Bits::new(i + 1), o.clone()))
                .collect(),
        )
    }

    fn vec_views(pops: &mut [Population<Bits, Vec<f64>>]) -> Vec<IslandView<'_, Bits, Vec<f64>>> {
        pops.iter_mut().map(IslandView::new).collect()
    }

    fn vec_donors(pops: &[Population<Bits, Vec<f64>>]) -> Vec<Individual<Bits, Vec<f64>>> {
        // One donor per island, in island order: the trait's contract.
        // Which individual the engine picks is its choice (a front
        // member); the first individual models that without assuming it.
        pops.iter().map(|p| p.individuals()[0].clone()).collect()
    }

    fn vec_objectives(pops: &[Population<Bits, Vec<f64>>]) -> Vec<Vec<f64>> {
        pops.iter()
            .flat_map(|p| p.individuals().iter().map(|i| i.objective().clone()))
            .collect()
    }

    #[test]
    fn clockwise_vector_donor_comes_from_left_neighbour() {
        let mut rng = StdRng::seed_from_u64(101);
        let mut pops = vec![
            vec_pop(&[vec![1.0, 0.5], vec![0.2, 0.9]]),
            vec_pop(&[vec![2.0, 2.0]]),
            vec_pop(&[vec![3.0, 0.1], vec![0.1, 3.0]]),
        ];
        let donors = vec_donors(&pops);
        let mut islands = vec_views(&mut pops);

        Clockwise::new(1.0).migrate(&donors, &mut islands, &mut rng);

        // Ring: island 0 receives the first donor of island 2, island 1
        // island 0's, island 2 island 1's (donors are dealt in island
        // order; only membership is asserted, positions are random).
        assert!(
            pops[0]
                .individuals()
                .iter()
                .any(|i| i.objective() == &vec![3.0, 0.1])
        );
        assert!(
            pops[1]
                .individuals()
                .iter()
                .any(|i| i.objective() == &vec![1.0, 0.5])
        );
        assert!(
            pops[2]
                .individuals()
                .iter()
                .any(|i| i.objective() == &vec![2.0, 2.0])
        );
        // Nothing was lost: every island kept its size.
        assert_eq!(pops.iter().map(Population::len).sum::<usize>(), 5);
    }

    #[test]
    fn random_assignment_vector_permutes_the_donors() {
        let mut rng = StdRng::seed_from_u64(102);
        // Singleton populations: with probability 1.0 each island ends up
        // holding exactly one donor, so the objective multiset is
        // preserved (sorted lexicographically only to tag values).
        let mut pops = vec![
            vec_pop(&[vec![10.0, 0.0]]),
            vec_pop(&[vec![20.0, 1.0]]),
            vec_pop(&[vec![30.0, 2.0]]),
        ];
        let donors = vec_donors(&pops);
        let mut islands = vec_views(&mut pops);

        RandomAssignment::new(1.0).migrate(&donors, &mut islands, &mut rng);

        let mut after = vec_objectives(&pops);
        // f64 has no total order, so sort lexicographically via the
        // partial order; the test data is finite and exactly ordered.
        after.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(
            after,
            vec![vec![10.0, 0.0], vec![20.0, 1.0], vec![30.0, 2.0]]
        );
    }

    #[test]
    fn vector_zero_probability_migrates_nothing() {
        let mut rng = StdRng::seed_from_u64(103);
        let mut pops = vec![
            vec_pop(&[vec![1.0, 0.5], vec![0.5, 1.0]]),
            vec_pop(&[vec![2.0, 0.1]]),
        ];
        let donors = vec_donors(&pops);
        let before = vec_objectives(&pops);

        Clockwise::new(0.0).migrate(&donors, &mut vec_views(&mut pops), &mut rng);
        RandomAssignment::new(0.0).migrate(&donors, &mut vec_views(&mut pops), &mut rng);

        assert_eq!(before, vec_objectives(&pops));
    }

    #[test]
    fn vector_migrations_are_seeded() {
        let mk = || {
            vec![
                vec_pop(&[vec![1.0, 0.5], vec![0.5, 1.0]]),
                vec_pop(&[vec![2.0, 0.1]]),
            ]
        };
        let mut pops_a = mk();
        let mut pops_b = mk();
        let donors_a = vec_donors(&pops_a);
        let donors_b = vec_donors(&pops_b);
        let mut rng_a = StdRng::seed_from_u64(104);
        let mut rng_b = StdRng::seed_from_u64(104);

        Clockwise::new(0.7).migrate(&donors_a, &mut vec_views(&mut pops_a), &mut rng_a);
        Clockwise::new(0.7).migrate(&donors_b, &mut vec_views(&mut pops_b), &mut rng_b);

        assert_eq!(vec_objectives(&pops_a), vec_objectives(&pops_b));
    }

    #[test]
    fn meta_migration_vector_delegates_to_a_bundled_policy() {
        let mut rng = StdRng::seed_from_u64(105);
        let mut pops = vec![
            vec_pop(&[vec![1.0, 1.0]]),
            vec_pop(&[vec![2.0, 2.0]]),
            vec_pop(&[vec![3.0, 3.0]]),
        ];
        let donors = vec_donors(&pops);
        let mut islands = vec_views(&mut pops);

        let meta =
            MetaMigration::<Bits, StdRng, Vec<f64>>::new(vec![Box::new(Clockwise::new(1.0))]);
        assert_eq!(meta.len(), 1);
        assert!(!meta.is_empty());
        meta.migrate(&donors, &mut islands, &mut rng);

        // Same ring effect as the bundled clockwise policy alone.
        assert!(
            pops[0]
                .individuals()
                .iter()
                .any(|i| i.objective() == &vec![3.0, 3.0])
        );
        assert!(
            pops[1]
                .individuals()
                .iter()
                .any(|i| i.objective() == &vec![1.0, 1.0])
        );
        assert!(
            pops[2]
                .individuals()
                .iter()
                .any(|i| i.objective() == &vec![2.0, 2.0])
        );
    }

    #[test]
    fn migrate_fn_runs_the_closure() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut pops = vec![pop(&[1.0, 0.5]), pop(&[2.0])];
        let ds = donors(&pops); // 1.0 (island 0), 2.0 (island 1)
        // Ring policy: every island receives its right neighbour's donor.
        let share = MigrateFn::new(
            |donors: &[Individual<Bits>], islands: &mut [IslandView<'_, Bits>], _: &mut StdRng| {
                let n = islands.len();
                if n >= 2 {
                    for (i, island) in islands.iter_mut().enumerate() {
                        let donor = &donors[(i + 1) % n];
                        let idx = island.population().worst_index();
                        island.population_mut().replace(idx, donor.clone());
                    }
                }
            },
        );
        share.migrate(&ds, &mut views(&mut pops), &mut rng);
        // Island 0 receives donor 1 (2.0), island 1 receives donor 0 (1.0).
        assert!(pops[0].individuals().iter().any(|i| *i.objective() == 2.0));
        assert!(pops[1].individuals().iter().any(|i| *i.objective() == 1.0));
    }

    #[test]
    fn migrate_fn_debug_is_printable_without_a_closure_bound() {
        let m = MigrateFn::new(
            |_: &[Individual<Bits>], _: &mut [IslandView<'_, Bits>], _: &mut StdRng| {},
        );
        assert!(format!("{m:?}").contains("MigrateFn"));
    }
}
