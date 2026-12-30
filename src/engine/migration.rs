//! Migration machinery for the island model: the [`Migrator`] trait, the
//! built-in topologies and [`MetaMigration`].

use std::fmt;

use rand::Rng;
use rand::seq::SliceRandom;

use crate::genome::Genome;
use crate::individual::{Individual, Population};

/// A mutable view of one island during a migration round.
///
/// Handed to [`Migrator::migrate`]; one view per island, in island order.
pub struct IslandView<'a, G: Genome> {
    population: &'a mut Population<G>,
}

impl<'a, G: Genome> IslandView<'a, G> {
    pub(crate) fn new(population: &'a mut Population<G>) -> Self {
        Self { population }
    }

    /// The island's current population.
    #[must_use]
    pub fn population(&self) -> &Population<G> {
        self.population
    }

    /// Mutable access to the island's population (use [`Population::replace`]
    /// to inject immigrants).
    pub fn population_mut(&mut self) -> &mut Population<G> {
        self.population
    }
}

/// A migration policy: distributes donors among the islands after each
/// migration round.
///
/// `bests` holds, in island order, a clone of each island's fittest
/// individual before the round; `islands` are the populations to modify,
/// in the same order. Replacements are gated per island by the RNG draw;
/// implementations decide the policy (who receives what, and where the
/// immigrant lands).
pub trait Migrator<G: Genome, R: Rng>: fmt::Debug + Send + Sync {
    /// Perform one migration round.
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R);
}

/// Clockwise migration: every island receives the best individual of its
/// left neighbour (ring topology), replacing a random member of the
/// receiving island with probability `probability`.
///
/// With `probability = 1.0` each island's best is propagated around the
/// ring every round.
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

impl<G: Genome, R: Rng> Migrator<G, R> for Clockwise {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 {
            return;
        }
        for (i, island) in islands.iter_mut().enumerate() {
            if rng.random::<f64>() < self.probability {
                // Left neighbour: island `i - 1`, wrapping around.
                let donor = &bests[(i + n - 1) % n];
                let idx = rng.random_range(0..island.population().len());
                island.population_mut().replace(idx, donor.clone());
            }
        }
    }
}

/// Random migration: the donors (each island's best individual) are shuffled
/// and dealt out: island `i` receives `shuffled[i]`, replacing a random
/// member with probability `probability`.
///
/// Unlike [`Clockwise`], the donor graph changes every round.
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

impl<G: Genome, R: Rng> Migrator<G, R> for RandomAssignment {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 {
            return;
        }
        let mut donors: Vec<Individual<G>> = bests.to_vec();
        donors.shuffle(rng);
        for (island, donor) in islands.iter_mut().zip(donors) {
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

impl<G: Genome, R: Rng> Migrator<G, R> for FullyConnected {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        for (src, donor) in bests.iter().enumerate() {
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
/// gated by a single probability draw.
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

impl<G: Genome, R: Rng> Migrator<G, R> for Hypercube {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        if n & (n - 1) != 0 {
            // Not a power of two: preserve gene flow via the ring fallback.
            Clockwise::new(1.0).migrate(bests, islands, rng);
            return;
        }
        let dimension = usize::BITS - n.leading_zeros() - 1;
        for (src, donor) in bests.iter().enumerate() {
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
/// The whole round is gated by a single probability draw.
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

impl<G: Genome, R: Rng> Migrator<G, R> for RandomGraph {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        for (src, donor) in bests.iter().enumerate() {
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
/// The whole round is gated by a single probability draw.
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

impl<G: Genome, R: Rng> Migrator<G, R> for Star {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let n = islands.len();
        if n < 2 || rng.random::<f64>() >= self.probability {
            return;
        }
        let hub = rng.random_range(0..n);
        let donor = &bests[hub];
        for (dst, island) in islands.iter_mut().enumerate() {
            if dst == hub {
                continue;
            }
            let idx = island.population().worst_index();
            island.population_mut().replace(idx, donor.clone());
        }
    }
}

/// Meta migration: picks one of several [`Migrator`]s uniformly at random
/// per migration round.
pub struct MetaMigration<G: Genome, R: Rng> {
    operators: Vec<Box<dyn Migrator<G, R> + Send + Sync>>,
}

// Manual impl: the derive would add an `R: Debug` bound that the `Migrator`
// supertrait then demands at every use site.
impl<G: Genome, R: Rng> fmt::Debug for MetaMigration<G, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetaMigration")
            .field("operators", &self.operators)
            .finish()
    }
}

impl<G: Genome, R: Rng> MetaMigration<G, R> {
    /// Create a meta-migration from a non-empty list of operators.
    ///
    /// # Panics
    ///
    /// Panics if `operators` is empty.
    #[must_use]
    pub fn new(operators: Vec<Box<dyn Migrator<G, R> + Send + Sync>>) -> Self {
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

impl<G: Genome, R: Rng> Migrator<G, R> for MetaMigration<G, R> {
    fn migrate(&self, bests: &[Individual<G>], islands: &mut [IslandView<'_, G>], rng: &mut R) {
        let idx = rng.random_range(0..self.operators.len());
        self.operators[idx].migrate(bests, islands, rng);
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

    fn bests(pops: &[Population<Bits>]) -> Vec<Individual<Bits>> {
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
        let donors = bests(&pops); // 1.0, 2.0, 3.0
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
        let donors = bests(&pops);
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
        let donors = bests(&pops);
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
        let donors = bests(&pops); // 1.0, 2.0, 3.0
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
        let donors = bests(&pops);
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
        let donors = bests(&pops); // 1.0, 2.0, 3.0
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
        let donors = bests(&pops);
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
        let donors = bests(&pops);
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
        let donors_a = bests(&pops_a);
        let donors_b = bests(&pops_b);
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
        let donors = bests(&pops);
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
        let donors = bests(&pops);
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
}
