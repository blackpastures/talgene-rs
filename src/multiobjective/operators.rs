//! Multi-objective operators: Pareto-tournament and front selection,
//! and Pareto-front survival.

use rand::Rng;

use crate::genome::Genome;
use crate::individual::{Individual, Population};
use crate::operators::{Selector, Survival};
use crate::sampling::sample_indices;

use super::pareto::{pareto_front_indices_refs, pareto_front_of, pareto_front_of_pool};

/// Pareto tournament selection: pick `size` random contenders, then a random
/// one of those on the contestants' Pareto front.
///
/// This is the multi-objective analogue of [`Tournament`](crate::operators::Tournament): larger `size`
/// increases selection pressure. A tournament of one contestant degenerates to
/// a uniform pick (a single point is always on its own front).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParetoTournament {
    size: usize,
}

impl ParetoTournament {
    /// Create a Pareto tournament selector drawing `size` contenders per pick.
    ///
    /// # Panics
    ///
    /// Panics if `size < 1`.
    #[must_use]
    pub const fn new(size: usize) -> Self {
        assert!(size >= 1, "tournament size must be at least 1");
        Self { size }
    }

    /// Number of contenders per draw.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }
}

impl<G: Genome, R: Rng> Selector<G, R, Vec<f64>> for ParetoTournament {
    fn select<'a>(
        &self,
        population: &'a Population<G, Vec<f64>>,
        rng: &mut R,
    ) -> &'a Individual<G, Vec<f64>> {
        let individuals = population.individuals();
        let len = individuals.len();
        // `size` distinct contenders, clamped to the population size.
        let k = self.size.min(len);
        let contestants = sample_indices(rng, len, k);
        // Borrowed objective slices: no per-contestant clone, the front
        // computation only reads.
        let objectives: Vec<&[f64]> = contestants
            .iter()
            .map(|&idx| individuals[idx].objective().as_slice())
            .collect();
        // Pareto front within the contenders (local indices `0..k`); a single
        // non-dominated point always remains, so the front is never empty.
        let front = pareto_front_indices_refs(&objectives);
        let pick = front[rng.random_range(0..front.len())];
        &individuals[contestants[pick]]
    }
}

/// Uniform selection from the population's Pareto front.
///
/// Picks uniformly among the individuals on the current front. When every
/// individual is non-dominated this is exactly uniform
/// [`Random`](crate::operators::Random) selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrontSelector;

impl<G: Genome, R: Rng> Selector<G, R, Vec<f64>> for FrontSelector {
    fn select<'a>(
        &self,
        population: &'a Population<G, Vec<f64>>,
        rng: &mut R,
    ) -> &'a Individual<G, Vec<f64>> {
        let individuals = population.individuals();
        let front = pareto_front_of(population);
        let pick = front[rng.random_range(0..front.len())];
        &individuals[pick]
    }
}

/// Survival that keeps the Pareto front of parents and offspring.
///
/// With `front_elitism` enabled (the
/// [`MultiObjectiveEvolver`](crate::multiobjective::MultiObjectiveEvolver)
/// default), the
/// next generation is drawn from the pool of parents and this generation's
/// offspring: the non-dominated front of that pool is kept, and when the
/// front is smaller than the population the remaining slots are filled from
/// non-front pool members. A parent dominated by its own offspring drops
/// out, so the front never regresses.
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
///     Individual::new(Bits::from_bools(&[true, false]), vec![1.0, 1.0]),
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
    /// [`MultiObjectiveEvolver`](crate::multiobjective::MultiObjectiveEvolver)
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

impl<G: Genome, R: Rng> Survival<G, R, Vec<f64>> for ParetoSurvival {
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

#[cfg(test)]
mod tests {
    // Tests use fixed seeds and exactly representable values, so strict
    // float comparisons and small index casts are intentional.
    #![allow(clippy::float_cmp, clippy::cast_precision_loss)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::Bits;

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

    /// Whether `obj` is one of [`FRONT_OBJECTIVES`].
    fn is_front_member(obj: &[f64]) -> bool {
        FRONT_OBJECTIVES.iter().any(|front| *front == obj)
    }

    #[test]
    fn pareto_tournament_full_population_picks_a_front_member() {
        // With every individual a contestant, the contenders' front is the
        // whole-population front, so the winner is always a front member.
        let pop = mixed_pop();
        let mut rng = StdRng::seed_from_u64(1);
        let sel = ParetoTournament::new(pop.len());
        for _ in 0..64 {
            let picked = sel.select(&pop, &mut rng);
            assert!(
                is_front_member(picked.objective()),
                "picked {:?} must be a front member",
                picked.objective()
            );
        }
    }

    #[test]
    fn front_selector_picks_a_front_member() {
        let pop = mixed_pop();
        let mut rng = StdRng::seed_from_u64(2);
        let sel = FrontSelector;
        for _ in 0..64 {
            let picked = sel.select(&pop, &mut rng);
            assert!(is_front_member(picked.objective()));
        }
    }

    #[test]
    fn pareto_tournament_size_is_recorded() {
        assert_eq!(ParetoTournament::new(5).size(), 5);
    }

    #[test]
    #[should_panic(expected = "at least 1")]
    fn pareto_tournament_zero_panics() {
        let _ = ParetoTournament::new(0);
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
}
