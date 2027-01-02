//! Survive operators: decide how the next generation is formed.
//!
//! Every survival implements [`Survive`], so the replacement policy is a
//! plain value the engine can swap, like selection, crossover and mutation:
//!
//! ```
//! use talgene::prelude::*;
//! use rand::rngs::StdRng;
//! use rand::SeedableRng;
//!
//! let mut rng = StdRng::seed_from_u64(0);
//! let parents = Population::new(vec![
//!     Individual::new(Bits::from_bools(&[true, false]), 1.0),
//!     Individual::new(Bits::from_bools(&[false, true]), 3.0),
//!     Individual::new(Bits::from_bools(&[true, true]), 2.0),
//! ]);
//! // The engine breeds `offspring_quota(size)` = 3 - 1 = 2 offspring.
//! let offspring = vec![
//!     Individual::new(Bits::from_bools(&[false, false]), 4.0),
//!     Individual::new(Bits::from_bools(&[true, false]), 0.5),
//! ];
//!
//! // Carry the single fittest parent over, then add the offspring.
//! let next = FitnessSurvival::new(1).survive(&parents, offspring, 3, &mut rng);
//! assert_eq!(next.len(), 3);
//! assert!(next.iter().any(|i| *i.objective() == 3.0));
//! ```
//!
//! # Built-ins
//!
//! - [`FitnessSurvival`]: scalar replacement that keeps the `elite_count`
//!   fittest parents unchanged and fills the remaining slots with the
//!   generation's offspring.
//! - [`ParetoSurvival`]: vector replacement that preserves the Pareto
//!   front of parents and offspring.
//! - [`CrowdingSurvival`]: vector replacement that keeps the pool's best
//!   members by front rank and crowding distance (NSGA-II).
//!
//! # Design notes
//!
//! Survive is the only operator that sees a whole generation at once:
//! selection picks parents, crossover and mutation make children, and
//! survival decides which individuals reach the next population. Like the
//! other operators it is a stateless value; the engine asks
//! [`Survive::offspring_quota`] how many children to breed and then calls
//! [`Survive::survive`] to assemble the next population. Custom policies
//! are implementations of [`Survive`] for the objective type they target,
//! or [`SurviveFn`] for a closure-based policy.

use rand::Rng;

use crate::genome::Genome;
use crate::individual::{Individual, Population};
use crate::pareto::{crowding_distance_refs, front_ranks_refs, pareto_front_of_pool};
use crate::sampling::sample_indices;

/// Decides how the next generation is formed from the current population
/// and this generation's offspring.
///
/// The RNG type `R` is a trait parameter (not a generic method), which
/// keeps the trait object-safe. Like [`Migrate`](crate::Migrate), the
/// trait requires `Send + Sync`, so the engine stores survival as
/// `Box<dyn Survive<G, R, O> + Send + Sync>` and it can back island and
/// parallel engines.
///
/// The objective type `O` defaults to `f64` (the scalar case). The scalar
/// built-in [`FitnessSurvival`] implements `Survive<G, R, f64>`; the
/// vector built-ins [`ParetoSurvival`] and [`CrowdingSurvival`] implement
/// `Survive<G, R, Vec<f64>>`.
pub trait Survive<G: Genome, R: Rng, O = f64>: std::fmt::Debug + Send + Sync {
    /// Number of offspring slots to breed this generation. The remaining
    /// `size - offspring_quota(size)` individuals are carried over from the
    /// parents unchanged.
    ///
    /// The default breeds a full generation, which suits survival that
    /// pools parents and offspring (as [`ParetoSurvival`] and
    /// [`CrowdingSurvival`] do).
    /// Override it to reserve carry-over slots, as [`FitnessSurvival`] does
    /// for elitism.
    fn offspring_quota(&self, size: usize) -> usize {
        size
    }

    /// Build the next population of `size` individuals from `parents` and
    /// this generation's freshly evaluated `offspring`. `rng` draws any
    /// stochastic samples the policy needs.
    fn survive(
        &self,
        parents: &Population<G, O>,
        offspring: Vec<Individual<G, O>>,
        size: usize,
        rng: &mut R,
    ) -> Population<G, O>;
}

/// A [`Survive`] operator backed by a closure.
///
/// [`SurviveFn::new`] adapts any closure that is `Send + Sync` into a
/// survival: the closure receives the parents, the freshly evaluated
/// offspring, the target population size and the run's RNG, and returns
/// the next population. [`SurviveFn::with_quota`] additionally overrides
/// [`Survive::offspring_quota`], reserving carry-over slots like
/// [`FitnessSurvival`] does; a quota at or above the population size
/// carries the whole population over, as there. The objective type
/// follows [`Survive`]'s and defaults to `f64`. The closure carries no
/// `Debug` bound (closures implement neither `Debug` nor most other
/// traits), so [`Debug`](std::fmt::Debug) prints a fixed label instead.
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let mut rng = StdRng::seed_from_u64(0);
/// let parents = Population::new(vec![
///     Individual::new(Bits::from_bools(&[true, false]), 3.0),
///     Individual::new(Bits::from_bools(&[false, true]), 2.0),
/// ]);
/// let offspring = vec![
///     Individual::new(Bits::from_bools(&[false, false]), 4.0),
///     Individual::new(Bits::from_bools(&[true, true]), 0.5),
/// ];
///
/// // Generational replacement: keep the fittest of parents and
/// // offspring pooled together.
/// let best_of_pool = SurviveFn::new(
///     |parents: &Population<Bits>,
///      mut offspring: Vec<Individual<Bits>>,
///      size: usize,
///      _: &mut StdRng| {
///         let mut pool: Vec<Individual<Bits>> = parents.individuals().to_vec();
///         pool.append(&mut offspring);
///         pool.sort_by(|a, b| b.objective().total_cmp(a.objective()));
///         pool.truncate(size);
///         Population::new(pool)
///     },
/// );
/// let next = best_of_pool.survive(&parents, offspring, 3, &mut rng);
/// assert_eq!(next.len(), 3);
/// assert_eq!(*next.fittest().objective(), 4.0);
/// ```
pub struct SurviveFn<F> {
    f: F,
    quota: Option<usize>,
}

impl<F> SurviveFn<F> {
    /// Wrap `f` as a survival that breeds a full generation
    /// (the default [`Survive::offspring_quota`]).
    #[must_use]
    pub fn new(f: F) -> Self {
        Self { f, quota: None }
    }

    /// Wrap `f` as a survival that reserves `quota` carry-over slots,
    /// as [`Survive::offspring_quota`]; the rest are bred. A quota at or
    /// above the population size carries the whole population over,
    /// as [`FitnessSurvival::new`] does.
    #[must_use]
    pub fn with_quota(f: F, quota: usize) -> Self {
        Self {
            f,
            quota: Some(quota),
        }
    }
}

impl<F, G, O, R> Survive<G, R, O> for SurviveFn<F>
where
    G: Genome,
    R: Rng,
    F: Fn(&Population<G, O>, Vec<Individual<G, O>>, usize, &mut R) -> Population<G, O>
        + Send
        + Sync,
{
    fn offspring_quota(&self, size: usize) -> usize {
        self.quota.unwrap_or(size).min(size)
    }

    fn survive(
        &self,
        parents: &Population<G, O>,
        offspring: Vec<Individual<G, O>>,
        size: usize,
        rng: &mut R,
    ) -> Population<G, O> {
        (self.f)(parents, offspring, size, rng)
    }
}

// Manual impl: the derive would add an `F: Debug` bound that closures
// never satisfy (the `RepairFn` lesson).
impl<F> std::fmt::Debug for SurviveFn<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SurviveFn(<closure>)")
    }
}

/// Scalar survival: carry over the `elite_count` fittest parents unchanged,
/// then fill the remaining slots with the generation's offspring.
///
/// This is the default survival of the scalar
/// [`Evolver`](crate::Evolver), which carries one elite. `elite_count` is
/// clamped to the population size at use, so a value at or above the
/// population size carries the whole population over; `0` disables elitism
/// and lets the offspring simply replace it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitnessSurvival {
    elite_count: usize,
}

impl FitnessSurvival {
    /// Create a survival that carries over the `elite_count` fittest parents
    /// each generation.
    #[must_use]
    pub const fn new(elite_count: usize) -> Self {
        Self { elite_count }
    }

    /// Number of parents carried over unchanged each generation (clamped to
    /// the population size at use).
    #[must_use]
    pub const fn elite_count(&self) -> usize {
        self.elite_count
    }
}

impl<G: Genome, R: Rng> Survive<G, R, f64> for FitnessSurvival {
    fn offspring_quota(&self, size: usize) -> usize {
        size.saturating_sub(self.elite_count)
    }

    fn survive(
        &self,
        parents: &Population<G, f64>,
        offspring: Vec<Individual<G, f64>>,
        size: usize,
        _rng: &mut R,
    ) -> Population<G, f64> {
        // Elites first (the fittest parents, unchanged), then the bred
        // offspring, truncated to the population size. The truncation is a
        // safety net: the engine breeds exactly `offspring_quota` offspring,
        // so elites plus offspring already fill `size` slots.
        let mut pool: Vec<Individual<G, f64>> = Vec::with_capacity(size);
        pool.extend(
            parents
                .sorted_fittest_first()
                .into_iter()
                .take(self.elite_count)
                .cloned(),
        );
        pool.extend(offspring);
        pool.truncate(size);
        Population::new(pool)
    }
}

/// Survive that keeps the Pareto front of parents and offspring.
///
/// With `front_elitism` enabled (the
/// [`MultiObjectiveEvolver`](crate::engine::MultiObjectiveEvolver)
/// default), the
/// next generation is drawn from the pool of parents and this generation's
/// offspring: the non-dominated front of that pool is kept, and when the
/// front is smaller than the population the remaining slots are filled from
/// non-front pool members. A parent dominated by its own offspring drops
/// out, so the front never regresses. When the front exceeds the population
/// it is subsampled uniformly; there is no crowding distance.
///
/// With `front_elitism` disabled the next generation is simply the offspring
/// (truncated to `size`): pure generational replacement with no elitism.
///
/// Ranking is by dominance over the pooled objectives, never a scalar order,
/// and any sampling is uniform without replacement, so a seeded run is
/// deterministic.
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let mut rng = StdRng::seed_from_u64(3);
/// let parents = Population::new(vec![
///     Individual::new(Bits::from_bools(&[true, false]), vec![3.0, 1.0]),
///     Individual::new(Bits::from_bools(&[false, true]), vec![2.0, 2.0]),
///     Individual::new(Bits::from_bools(&[true, true]), vec![1.0, 3.0]),
/// ]);
/// // Both offspring are dominated by the whole parent front.
/// let offspring = vec![
///     Individual::new(Bits::from_bools(&[false, false]), vec![0.5, 0.5]),
///     Individual::new(Bits::new(0), vec![1.0, 1.0]),
/// ];
/// let next = ParetoSurvival::new(true).survive(&parents, offspring, 3, &mut rng);
/// assert_eq!(next.len(), 3);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParetoSurvival {
    front_elitism: bool,
}

impl ParetoSurvival {
    /// Create a survival controlled by `front_elitism`. When `true` (the
    /// [`MultiObjectiveEvolver`](crate::engine::MultiObjectiveEvolver)
    /// default) the next generation keeps the
    /// Pareto front of the pooled parents and offspring, filling the
    /// remaining slots from non-front pool members. When `false` the next
    /// generation is the offspring alone (pure replacement, no elitism).
    #[must_use]
    pub const fn new(front_elitism: bool) -> Self {
        Self { front_elitism }
    }

    /// Whether the survival preserves the Pareto front of the pooled parents
    /// and offspring.
    #[must_use]
    pub const fn front_elitism(&self) -> bool {
        self.front_elitism
    }
}

impl<G: Genome, R: Rng> Survive<G, R, Vec<f64>> for ParetoSurvival {
    fn survive(
        &self,
        parents: &Population<G, Vec<f64>>,
        offspring: Vec<Individual<G, Vec<f64>>>,
        size: usize,
        rng: &mut R,
    ) -> Population<G, Vec<f64>> {
        if !self.front_elitism {
            // Pure replacement: the next generation is the offspring.
            return Population::new(offspring.into_iter().take(size).collect());
        }

        // Pool parents and offspring by reference for the dominance pass:
        // the index space is `parents` then `offspring`. Each survivor is
        // copied at most once (cloned out of the parents or moved out of the
        // offspring store), so the pool is never materialized in full.
        let n_parents = parents.len();
        let front = pareto_front_of_pool(parents.iter().chain(offspring.iter()));
        let mut store: Vec<Option<Individual<G, Vec<f64>>>> =
            offspring.into_iter().map(Some).collect();
        let pool_len = n_parents + store.len();
        let take = |idx: usize, store: &mut Vec<Option<Individual<G, Vec<f64>>>>| {
            if idx < n_parents {
                parents.individuals()[idx].clone()
            } else {
                store[idx - n_parents]
                    .take()
                    .expect("survivor index visited once")
            }
        };
        let mut next: Vec<Individual<G, Vec<f64>>> = Vec::with_capacity(size);

        if front.len() >= size {
            // The front covers (or overflows) the population: keep `size` of
            // it. An exact fit keeps the front order; an overflow samples
            // `size` front members uniformly (sorted, so the survivor order
            // is deterministic for a given seed).
            let chosen: Vec<usize> = if front.len() == size {
                front
            } else {
                let mut sub = sample_indices(rng, front.len(), size).into_vec();
                sub.sort_unstable();
                sub.into_iter().map(|j| front[j]).collect()
            };
            for idx in chosen {
                next.push(take(idx, &mut store));
            }
        } else {
            // Keep the whole front, then fill the remainder from non-front
            // pool members. `need <= candidates` always holds here (the
            // engine breeds `size` offspring), so the fill samples without
            // replacement.
            let mut in_front = vec![false; pool_len];
            for &idx in &front {
                in_front[idx] = true;
                next.push(take(idx, &mut store));
            }
            let need = size - next.len();
            let candidates: Vec<usize> = (0..pool_len).filter(|&i| !in_front[i]).collect();
            let mut fill = sample_indices(rng, candidates.len(), need).into_vec();
            fill.sort_unstable();
            for j in fill {
                next.push(take(candidates[j], &mut store));
            }
        }

        debug_assert_eq!(next.len(), size);
        Population::new(next)
    }
}

/// Crowding order for the survival sort: descending distance with NaN
/// last, so the pool-index tiebreak decides among equal distances and
/// among NaN distances alike. `total_cmp` keeps the finite comparison
/// total (-0.0/+0.0 included).
fn crowding_order(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => b.total_cmp(&a),
    }
}

/// NSGA-II environmental selection: pool parents and offspring, keep the
/// best `size` of the pool by front rank, and within a front prefer the
/// larger crowding distance.
///
/// The next generation is drawn from the pool of parents and this
/// generation's offspring, exactly as [`ParetoSurvival`] pools, but the
/// ordering inside the pool is the NSGA-II one: front rank ascending
/// (rank 0 is the Pareto front), then crowding distance descending, so
/// a front that overflows the population keeps its most spread-out
/// members and drops its most crowded ones. Crowding is computed within
/// each front, never across fronts: the spacing between points of
/// different fronts carries no meaning.
///
/// The whole policy draws no randomness: the survivors leave in pool
/// order (parents then offspring), so seeded runs are deterministic and
/// the engine RNG is untouched. Ranking is by dominance over the pooled
/// objectives, never a scalar order. Vectors carrying NaN dominate
/// nothing and land on front 0, but their crowding distance is NaN,
/// which sorts last: they drop out first when a front overflows.
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let mut rng = StdRng::seed_from_u64(3);
/// // Parents: a two-point trade-off front.
/// let parents = Population::new(vec![
///     Individual::new(Bits::from_bools(&[true, false]), vec![3.0, 1.0]),
///     Individual::new(Bits::from_bools(&[false, true]), vec![1.0, 3.0]),
/// ]);
/// // An offspring joins the front but sits exactly in the middle of
/// // the trade-off: the most crowded member of the pool.
/// let offspring = vec![
///     Individual::new(Bits::new(0), vec![2.0, 2.0]),
/// ];
/// // Size 2 keeps the two extremes of the front and drops the middle.
/// let next = CrowdingSurvival.survive(&parents, offspring, 2, &mut rng);
/// let objectives: Vec<Vec<f64>> = next.iter().map(|i| i.objective().clone()).collect();
/// assert_eq!(objectives, vec![vec![3.0, 1.0], vec![1.0, 3.0]]);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrowdingSurvival;

impl<G: Genome, R: Rng> Survive<G, R, Vec<f64>> for CrowdingSurvival {
    fn survive(
        &self,
        parents: &Population<G, Vec<f64>>,
        offspring: Vec<Individual<G, Vec<f64>>>,
        size: usize,
        _rng: &mut R,
    ) -> Population<G, Vec<f64>> {
        // Pool parents and offspring by reference for the rank and
        // crowding passes: the index space is `parents` then
        // `offspring`. Each survivor is copied at most once (cloned out
        // of the parents or moved out of the offspring store), so the
        // pool is never materialized in full.
        let n_parents = parents.len();
        let objectives: Vec<&[f64]> = parents
            .iter()
            .chain(offspring.iter())
            .map(|individual| individual.objective().as_slice())
            .collect();
        let ranks = front_ranks_refs(&objectives);

        // Crowding within each front: the spacing between points of
        // different fronts is meaningless, so every rank group gets its
        // own computation. Groups form in ascending rank and member
        // order, so the whole pass is deterministic.
        let pool_len = objectives.len();
        let max_rank = ranks.iter().copied().max().unwrap_or(0);
        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); max_rank + 1];
        for (i, &rank) in ranks.iter().enumerate() {
            groups[rank].push(i);
        }
        let mut crowding = vec![0.0; pool_len];
        for group in &groups {
            if group.len() < 2 {
                // A lone group member has no neighbours to space it
                // from, and its value never orders anything.
                continue;
            }
            let group_objectives: Vec<&[f64]> = group.iter().map(|&i| objectives[i]).collect();
            let distances = crowding_distance_refs(&group_objectives);
            for (&i, &distance) in group.iter().zip(&distances) {
                crowding[i] = distance;
            }
        }

        // NSGA-II environmental selection: rank ascending, then
        // crowding descending (NaN last), then pool index. The
        // comparator is total, so the survivor set is deterministic.
        let mut order: Vec<usize> = (0..pool_len).collect();
        order.sort_by(|&a, &b| {
            ranks[a]
                .cmp(&ranks[b])
                .then_with(|| crowding_order(crowding[a], crowding[b]))
                .then(a.cmp(&b))
        });

        // The engine breeds a full generation (`offspring_quota`
        // defaults to `size`), so the pool always covers the
        // population; the survivors leave in pool order, as
        // ParetoSurvival's do.
        let mut chosen: Vec<usize> = order.into_iter().take(size).collect();
        chosen.sort_unstable();
        let mut store: Vec<Option<Individual<G, Vec<f64>>>> =
            offspring.into_iter().map(Some).collect();
        let mut next: Vec<Individual<G, Vec<f64>>> = Vec::with_capacity(size);
        for idx in chosen {
            if idx < n_parents {
                next.push(parents.individuals()[idx].clone());
            } else {
                next.push(
                    store[idx - n_parents]
                        .take()
                        .expect("survivor index visited once"),
                );
            }
        }

        debug_assert_eq!(next.len(), size);
        Population::new(next)
    }
}

#[cfg(test)]
mod tests {
    // Tests use fixed seeds and exactly representable fitness values, so
    // strict float comparisons are intentional.
    #![allow(clippy::float_cmp)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::Bits;

    /// A population with the given fitness values, one bitset gene each.
    fn pop(fitnesses: &[f64]) -> Population<Bits, f64> {
        Population::new(
            fitnesses
                .iter()
                .map(|&f| Individual::new(Bits::from_bools(&[true, false, true, false]), f))
                .collect(),
        )
    }

    #[test]
    fn offspring_quota_reserves_elite_slots() {
        // `offspring_quota` is a `Survive` trait method and its arguments do
        // not pin the genome/RNG types, so the call is fully qualified. The
        // quota only depends on the elite count and the population size.
        let quota = |elite: usize, size: usize| -> usize {
            <FitnessSurvival as Survive<Bits, StdRng>>::offspring_quota(
                &FitnessSurvival::new(elite),
                size,
            )
        };
        assert_eq!(quota(1, 5), 4);
        assert_eq!(quota(0, 5), 5);
        // Clamped: an elite count at or above the size leaves no slots.
        assert_eq!(quota(5, 5), 0);
        assert_eq!(quota(10, 5), 0);
    }

    #[test]
    fn survive_carries_the_fittest_parents() {
        let parents = pop(&[1.0, 3.0, 2.0]);
        let rng = &mut StdRng::seed_from_u64(0);
        let offspring = vec![
            Individual::new(Bits::from_bools(&[false, false, false, false]), 4.0),
            Individual::new(Bits::from_bools(&[true, true, true, true]), 0.5),
        ];
        let next = FitnessSurvival::new(1).survive(&parents, offspring, 3, rng);
        assert_eq!(next.len(), 3);
        // The fittest parent (3.0) survives unchanged, plus both offspring.
        let objectives: Vec<f64> = next.iter().map(|i| *i.objective()).collect();
        assert!(objectives.contains(&3.0));
        assert!(objectives.contains(&4.0));
        assert!(objectives.contains(&0.5));
    }

    #[test]
    fn survive_truncates_to_size() {
        let parents = pop(&[1.0, 2.0, 3.0]);
        let rng = &mut StdRng::seed_from_u64(1);
        let offspring: Vec<Individual<Bits, f64>> = (0..5)
            .map(|i| Individual::new(Bits::from_bools(&[true, false, true, false]), f64::from(i)))
            .collect();
        let next = FitnessSurvival::new(1).survive(&parents, offspring, 3, rng);
        assert_eq!(next.len(), 3);
    }

    #[test]
    fn elite_count_getter_round_trips() {
        assert_eq!(FitnessSurvival::new(2).elite_count(), 2);
        assert_eq!(FitnessSurvival::new(0).elite_count(), 0);
    }

    /// Objective vectors of [`mixed_pop`]'s three front members.
    const FRONT_OBJECTIVES: [[f64; 2]; 3] = [[3.0, 1.0], [2.0, 2.0], [1.0, 3.0]];

    /// A population whose Pareto front is indices 0, 1, 2 (mutually
    /// non-dominated); indices 3 and 4 are dominated by all three.
    fn mixed_pop() -> Population<Bits, Vec<f64>> {
        Population::new(vec![
            Individual::new(
                Bits::from_bools(&[true, false, false, false]),
                vec![3.0, 1.0],
            ),
            Individual::new(
                Bits::from_bools(&[true, true, false, false]),
                vec![2.0, 2.0],
            ),
            Individual::new(Bits::from_bools(&[true, true, true, false]), vec![1.0, 3.0]),
            Individual::new(
                Bits::from_bools(&[false, false, false, false]),
                vec![1.0, 1.0],
            ),
            Individual::new(Bits::new(0), vec![0.5, 0.5]),
        ])
    }

    #[test]
    fn pareto_survival_front_elitism_keeps_front_members() {
        // The parents are a three-point front plus two dominated members and
        // the offspring are dominated, so the pool front is exactly the three
        // parents. With size 5 the front (3) is kept and the two remaining
        // slots are filled from the non-front pool.
        let parents = mixed_pop();
        let rng = &mut StdRng::seed_from_u64(10);
        let offspring = vec![
            Individual::new(
                Bits::from_bools(&[false, true, false, false]),
                vec![1.0, 1.0],
            ),
            Individual::new(Bits::new(0), vec![0.5, 0.5]),
        ];
        let next = ParetoSurvival::new(true).survive(&parents, offspring, 5, rng);
        assert_eq!(next.len(), 5);
        let objectives: Vec<Vec<f64>> = next.iter().map(|i| i.objective().clone()).collect();
        for front in FRONT_OBJECTIVES {
            assert!(
                objectives.contains(&front.to_vec()),
                "front member {front:?} must survive"
            );
        }
    }

    #[test]
    fn pareto_survival_drops_a_parent_dominated_by_its_offspring() {
        // The parent [1,1] is dominated by the offspring [2,2], so it must not
        // survive: the pool front is {[3,1], [2,2]} and the front never
        // regresses.
        let parents = Population::new(vec![
            Individual::new(Bits::from_bools(&[true, false]), vec![3.0, 1.0]),
            Individual::new(Bits::from_bools(&[false, false]), vec![1.0, 1.0]),
        ]);
        let rng = &mut StdRng::seed_from_u64(11);
        let offspring = vec![Individual::new(Bits::new(0), vec![2.0, 2.0])];
        let next = ParetoSurvival::new(true).survive(&parents, offspring, 2, rng);
        let objectives: Vec<Vec<f64>> = next.iter().map(|i| i.objective().clone()).collect();
        assert!(objectives.contains(&vec![3.0, 1.0]));
        assert!(objectives.contains(&vec![2.0, 2.0]));
        assert!(!objectives.contains(&vec![1.0, 1.0]));
    }

    #[test]
    fn pareto_survival_without_elitism_is_offspring_only() {
        // With front elitism off the parents are discarded entirely and the
        // next generation is the offspring, even though the parents hold the
        // front.
        let parents = mixed_pop();
        let rng = &mut StdRng::seed_from_u64(12);
        let offspring = vec![
            Individual::new(Bits::new(0), vec![9.0, 9.0]),
            Individual::new(Bits::new(0), vec![8.0, 8.0]),
            Individual::new(Bits::new(0), vec![7.0, 7.0]),
        ];
        let next = ParetoSurvival::new(false).survive(&parents, offspring, 3, rng);
        let objectives: Vec<Vec<f64>> = next.iter().map(|i| i.objective().clone()).collect();
        assert_eq!(
            objectives,
            vec![vec![9.0, 9.0], vec![8.0, 8.0], vec![7.0, 7.0]]
        );
    }

    #[test]
    fn pareto_survival_overflow_front_trims_to_size() {
        // Five mutually non-dominated points (empty offspring isolates the
        // overflow branch): the front exceeds the population, so exactly
        // `size` front members are kept.
        let parents = Population::new(vec![
            Individual::new(Bits::new(0), vec![5.0, 1.0]),
            Individual::new(Bits::new(0), vec![4.0, 2.0]),
            Individual::new(Bits::new(0), vec![3.0, 3.0]),
            Individual::new(Bits::new(0), vec![2.0, 4.0]),
            Individual::new(Bits::new(0), vec![1.0, 5.0]),
        ]);
        let rng = &mut StdRng::seed_from_u64(13);
        let offspring: Vec<Individual<Bits, Vec<f64>>> = Vec::new();
        let next = ParetoSurvival::new(true).survive(&parents, offspring, 3, rng);
        assert_eq!(next.len(), 3);
        for ind in &next {
            // Every survivor lies on the (sum-6) trade-off front.
            assert_eq!(ind.objective()[0] + ind.objective()[1], 6.0);
        }
    }

    #[test]
    fn pareto_survival_is_deterministic_for_a_seed() {
        // The fill path samples non-front members; the same seed must produce
        // the identical survivor set.
        let parents = mixed_pop();
        let make_offspring = || {
            vec![
                Individual::new(Bits::new(0), vec![1.5, 1.5]),
                Individual::new(Bits::new(0), vec![1.0, 2.0]),
            ]
        };
        let run = |seed: u64| -> Vec<Vec<f64>> {
            let rng = &mut StdRng::seed_from_u64(seed);
            ParetoSurvival::new(true)
                .survive(&parents, make_offspring(), 5, rng)
                .iter()
                .map(|i| i.objective().clone())
                .collect()
        };
        assert_eq!(run(14), run(14));
    }

    #[test]
    fn crowding_survival_quota_is_a_full_generation() {
        // CrowdingSurvival pools parents and offspring, so it inherits the
        // default quota: the engine breeds a full generation.
        let quota = <CrowdingSurvival as Survive<Bits, StdRng, Vec<f64>>>::offspring_quota(
            &CrowdingSurvival,
            5,
        );
        assert_eq!(quota, 5);
    }

    /// A population over the given two-objective points, one bitset gene
    /// per individual.
    fn front_pop(points: &[[f64; 2]]) -> Population<Bits, Vec<f64>> {
        Population::new(
            points
                .iter()
                .enumerate()
                .map(|(i, o)| Individual::new(Bits::from_bools(&[i % 2 == 0]), o.to_vec()))
                .collect(),
        )
    }

    #[test]
    fn crowding_survival_keeps_the_spread_of_an_overflowing_front() {
        // One front of five members (sum 5, maximization, so mutually
        // non-dominated) overflowing a population of three: the two
        // extremes (infinite crowding) survive, and the inner tie (all
        // at 1.0) breaks by pool index. Uniform subsampling, as
        // ParetoSurvival does, would instead drop the extremes at
        // random.
        let parents = front_pop(&[[5.0, 0.0], [4.0, 1.0], [3.0, 2.0], [2.0, 3.0], [1.0, 4.0]]);
        let offspring: Vec<Individual<Bits, Vec<f64>>> = Vec::new();
        let rng = &mut StdRng::seed_from_u64(20);
        let next = CrowdingSurvival.survive(&parents, offspring, 3, rng);
        let objectives: Vec<Vec<f64>> = next.iter().map(|i| i.objective().clone()).collect();
        assert_eq!(
            objectives,
            vec![vec![5.0, 0.0], vec![4.0, 1.0], vec![1.0, 4.0]]
        );
    }

    #[test]
    fn crowding_survival_drops_a_parent_dominated_by_its_offspring() {
        // The parent [1,1] is dominated by the offspring [2,2]: the pool
        // front is {[3,1], [2,2]}, and both of its members survive while
        // the dominated parent drops out.
        let parents = Population::new(vec![
            Individual::new(Bits::from_bools(&[true, false]), vec![3.0, 1.0]),
            Individual::new(Bits::from_bools(&[false, false]), vec![1.0, 1.0]),
        ]);
        let offspring = vec![Individual::new(Bits::new(0), vec![2.0, 2.0])];
        let rng = &mut StdRng::seed_from_u64(21);
        let next = CrowdingSurvival.survive(&parents, offspring, 2, rng);
        let objectives: Vec<Vec<f64>> = next.iter().map(|i| i.objective().clone()).collect();
        // Survivors leave in pool order: parent [3,1] then offspring [2,2].
        assert_eq!(objectives, vec![vec![3.0, 1.0], vec![2.0, 2.0]]);
    }

    #[test]
    fn crowding_survival_drops_nan_crowding_first() {
        // The NaN vector dominates nothing, so it shares front 0 with
        // the finite parent, but its crowding distance is NaN and sorts
        // last: under overflow it is the one that drops.
        let parents = Population::new(vec![
            Individual::new(Bits::new(0), vec![1.0, 1.0]),
            Individual::new(Bits::new(1), vec![f64::NAN, 5.0]),
        ]);
        let offspring: Vec<Individual<Bits, Vec<f64>>> = Vec::new();
        let rng = &mut StdRng::seed_from_u64(22);
        let next = CrowdingSurvival.survive(&parents, offspring, 1, rng);
        let objectives: Vec<Vec<f64>> = next.iter().map(|i| i.objective().clone()).collect();
        assert_eq!(objectives, vec![vec![1.0, 1.0]]);
    }

    #[test]
    fn crowding_survival_is_rng_free() {
        // The policy draws no randomness: different seeds must produce
        // the identical survivor set.
        let parents = mixed_pop();
        let make_offspring = || {
            vec![
                Individual::new(Bits::new(0), vec![1.5, 1.5]),
                Individual::new(Bits::new(0), vec![2.5, 2.5]),
            ]
        };
        let run = |seed: u64| -> Vec<Vec<f64>> {
            let rng = &mut StdRng::seed_from_u64(seed);
            CrowdingSurvival
                .survive(&parents, make_offspring(), 5, rng)
                .iter()
                .map(|i| i.objective().clone())
                .collect()
        };
        assert_eq!(run(23), run(24));
    }

    /// Over random pools, `CrowdingSurvival` must keep exactly `size`
    /// members and respect the front order: if any survivor carries rank
    /// r, every pool member of a rank below r survives (the sort takes
    /// whole fronts before it splits one). The fixed seeds and exactly
    /// representable values keep the runs deterministic and comparable.
    #[test]
    fn crowding_survival_respects_front_order() {
        let mut rng = StdRng::seed_from_u64(25);
        let pool_values = [0.0, 1.0, 2.0, 3.0, 4.0];
        for _ in 0..100 {
            let n = rng.random_range(2..=6);
            let objectives: Vec<Vec<f64>> = (0..2 * n)
                .map(|_| {
                    (0..2)
                        .map(|_| pool_values[rng.random_range(0..pool_values.len())])
                        .collect()
                })
                .collect();
            let parents = Population::new(
                objectives[..n]
                    .iter()
                    .enumerate()
                    .map(|(i, o)| Individual::new(Bits::from_bools(&[i % 2 == 0]), o.clone()))
                    .collect(),
            );
            let offspring: Vec<Individual<Bits, Vec<f64>>> = objectives[n..]
                .iter()
                .enumerate()
                .map(|(i, o)| Individual::new(Bits::new(i), o.clone()))
                .collect();
            // The pool ranks, computed independently of the operator.
            let pool_objectives: Vec<Vec<f64>> = parents
                .iter()
                .chain(offspring.iter())
                .map(|i| i.objective().clone())
                .collect();
            let ranks = crate::pareto::front_ranks(&pool_objectives);
            let max_rank = *ranks.iter().max().unwrap();
            let mut pool_counts = vec![0usize; max_rank + 1];
            for &r in &ranks {
                pool_counts[r] += 1;
            }
            let next = CrowdingSurvival.survive(&parents, offspring, n, &mut rng);
            assert_eq!(next.len(), n);
            // Survivor ranks: identical vectors carry identical ranks, so
            // any pool index with the same objectives gives the answer.
            let mut survivor_counts = vec![0usize; max_rank + 1];
            let mut max_survivor_rank = 0;
            for individual in &next {
                let obj = individual.objective();
                let rank = ranks[(0..pool_objectives.len())
                    .find(|&i| &pool_objectives[i] == obj)
                    .expect("survivor came from the pool")];
                survivor_counts[rank] += 1;
                max_survivor_rank = max_survivor_rank.max(rank);
            }
            // Every rank below the deepest survivor must be kept whole.
            for r in 0..max_survivor_rank {
                assert_eq!(
                    survivor_counts[r], pool_counts[r],
                    "rank {r} was split while a deeper rank survived"
                );
            }
        }
    }

    #[test]
    fn survive_fn_delegates_to_the_closure() {
        let mut rng = StdRng::seed_from_u64(1);
        let parents = pop(&[1.0, 2.0]);
        let offspring = vec![Individual::new(Bits::from_bools(&[true, true]), 3.0)];
        // Keep the parents, drop the offspring.
        let keep_parents = SurviveFn::new(
            |parents: &Population<Bits>, _: Vec<Individual<Bits>>, size: usize, _: &mut StdRng| {
                Population::new(parents.individuals().iter().take(size).cloned().collect())
            },
        );
        let next = keep_parents.survive(&parents, offspring, 2, &mut rng);
        assert_eq!(next.len(), 2);
        let got: Vec<f64> = next.individuals().iter().map(|i| *i.objective()).collect();
        assert_eq!(got, vec![1.0, 2.0]);
    }

    #[test]
    fn survive_fn_quota_defaults_and_overrides() {
        // The closure captures nothing, so it is `Copy` and reusable.
        let passthrough = |_: &Population<Bits>,
                           o: Vec<Individual<Bits>>,
                           _: usize,
                           _: &mut StdRng| { Population::new(o) };
        // Default quota: breed a full generation.
        let full = SurviveFn::new(passthrough);
        assert_eq!(Survive::offspring_quota(&full, 4), 4);
        // `with_quota` overrides it; a quota above the population size
        // carries the whole population over, as `FitnessSurvival` does.
        let elite = SurviveFn::with_quota(passthrough, 1);
        assert_eq!(Survive::offspring_quota(&elite, 4), 1);
        assert_eq!(
            Survive::offspring_quota(&SurviveFn::with_quota(passthrough, 9), 4),
            4
        );
    }

    #[test]
    fn survive_fn_debug_is_printable_without_a_closure_bound() {
        let s = SurviveFn::new(
            |_: &Population<Bits>, o: Vec<Individual<Bits>>, _: usize, _: &mut StdRng| {
                Population::new(o)
            },
        );
        assert!(format!("{s:?}").contains("SurviveFn"));
    }
}
