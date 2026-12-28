//! Native multi-objective evolution: Pareto dominance, front utilities,
//! Pareto selectors, and the [`MultiObjectiveEvolver`] alias.
//!
//! Talgene represents several objectives with the generalized
//! [`Individual`]/[`Population`] types: pass a vector objective type (here
//! `Vec<f64>`) instead of the scalar default `f64`, and the same genomes,
//! crossover and mutation operators keep working; they are fitness-agnostic.
//! Ranking, on the other hand, is inherently different: instead of one scalar
//! fitness there is Pareto dominance. This module provides the Pareto
//! machinery and the [`MultiObjectiveEvolver`] alias, which specializes the
//! [`Evolver`] engine to `O = Vec<f64>`: the engine
//! internals dispatch on the objective type (selection by dominance, Pareto
//! front survival); there is no separate multi-objective engine.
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
//! [`Evolver`], so negate minimization objectives with
//! [`minimize`](crate::minimize) per component).
//!
//! # Selectors
//!
//! Selection uses the unified [`Selector`] trait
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
//!   offspring is preserved every generation (`pareto_elitism(true)`, the
//!   default); `pareto_elitism(false)` lets the bred offspring simply
//!   replace the population.
//! - Exact dominance. Dominance is compared exactly, with no
//!   tolerance: duplicate objective vectors never dominate each other, so
//!   all copies stay on the front.
//! - Uniform front truncation. When the front exceeds the population
//!   size it is subsampled uniformly; there is no NSGA-II crowding
//!   distance.
//! - Any selector. [`MultiObjectiveEvolver`] accepts any vector
//!   [`Selector`] and defaults to [`ParetoTournament`] of size 2.

use rand::Rng;

use crate::evolve::Evolver;
use crate::genome::Genome;
use crate::individual::{Individual, Population};
use crate::operators::{Selector, Survival};
use crate::sampling::sample_indices;

/// Whether `a` dominates `b` under the maximization convention: `a` is at
/// least as good as `b` on every objective and strictly better on at
/// least one.
///
/// Vectors of different lengths never dominate (the comparison is undefined).
///
/// ```
/// use talgene::multiobjective::dominates;
///
/// assert!(dominates(&[3.0, 2.0], &[2.0, 1.0])); // better on both
/// assert!(dominates(&[2.0, 2.0], &[2.0, 1.0])); // equal + better
/// assert!(!dominates(&[1.0, 1.0], &[1.0, 1.0])); // identical never dominates
/// assert!(!dominates(&[3.0, 1.0], &[1.0, 3.0])); // conflicting objectives
/// ```
#[must_use]
pub fn dominates(a: &[f64], b: &[f64]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    // Single pass with early exit: one comparison per objective instead
    // of two. The negated `>=` is deliberate: it folds the `all(x >= y)`
    // test in NaN-inclusive, because NaN fails `>=` just as it fails
    // the original two-pass form. Rewriting it as `x < y` plus explicit
    // NaN checks would cost extra comparisons for no clarity.
    let mut strictly = false;
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    for (&x, &y) in a.iter().zip(b) {
        if !(x >= y) {
            return false;
        }
        strictly |= x > y;
    }
    strictly
}

/// Indices of the non-dominated points (the Pareto front), in ascending
/// order, under the maximization convention of [`dominates`].
///
/// A finite, non-empty set always has at least one non-dominated point, so the
/// result is never empty. Points with identical objectives do not dominate each
/// other, so duplicates all appear on the front.
///
/// NaN caveat: NaN never compares `>=`/`>`, so an objective vector carrying NaN
/// is dominated by nothing and always lands on the front. Avoid NaN
/// objectives (e.g. repair or penalize them in the fitness function).
///
/// ```
/// use talgene::multiobjective::pareto_front_indices;
///
/// let objectives = vec![vec![3.0, 1.0], vec![2.0, 2.0], vec![1.0, 1.0]];
/// assert_eq!(pareto_front_indices(&objectives), vec![0, 1]);
/// ```
#[must_use]
pub fn pareto_front_indices(objectives: &[Vec<f64>]) -> Vec<usize> {
    let n = objectives.len();
    let mut front = Vec::with_capacity(n);
    for i in 0..n {
        // `i` is on the front unless some other point dominates it.
        let dominated = (0..n).any(|j| j != i && dominates(&objectives[j], &objectives[i]));
        if !dominated {
            front.push(i);
        }
    }
    front
}

/// Same as [`pareto_front_indices`], over borrowed slices: callers whose
/// objectives already exist somewhere (population members, contestants)
/// borrow them instead of cloning every objective vector into a
/// temporary. The public function keeps its own direct loop so it does
/// not pay for the reference collection this core needs.
fn pareto_front_indices_refs(objectives: &[&[f64]]) -> Vec<usize> {
    let n = objectives.len();
    let mut front = Vec::with_capacity(n);
    for i in 0..n {
        let dominated = (0..n).any(|j| j != i && dominates(objectives[j], objectives[i]));
        if !dominated {
            front.push(i);
        }
    }
    front
}

/// The non-dominated points themselves (maximization convention), in the order
/// of [`pareto_front_indices`].
///
/// ```
/// use talgene::multiobjective::pareto_front;
///
/// let objectives = vec![vec![3.0, 1.0], vec![1.0, 1.0], vec![2.0, 2.0]];
/// assert_eq!(pareto_front(&objectives), vec![vec![3.0, 1.0], vec![2.0, 2.0]]);
/// ```
#[must_use]
pub fn pareto_front(objectives: &[Vec<f64>]) -> Vec<Vec<f64>> {
    pareto_front_indices(objectives)
        .into_iter()
        .map(|i| objectives[i].clone())
        .collect()
}

/// Indices of the individuals on the Pareto front of a vector-objective
/// population (maximization convention), in ascending order.
///
/// ```
/// use talgene::multiobjective::pareto_front_of;
/// use talgene::prelude::*;
///
/// let pop: Population<Bits, Vec<f64>> = Population::new(vec![
///     Individual::new(Bits::new(1), vec![3.0, 1.0]),
///     Individual::new(Bits::new(2), vec![2.0, 2.0]),
///     Individual::new(Bits::new(3), vec![1.0, 1.0]),
/// ]);
/// assert_eq!(pareto_front_of(&pop), vec![0, 1]);
/// ```
#[must_use]
pub fn pareto_front_of<G: Genome>(population: &Population<G, Vec<f64>>) -> Vec<usize> {
    pareto_front_of_pool(population.iter())
}

/// Pareto front of an iterable of individuals (maximization convention). The
/// single extraction path shared by [`pareto_front_of`] and the vector
/// `Objective` dispatch (survival and generation finalization in
/// [`Evolver`]).
pub(crate) fn pareto_front_of_pool<'a, G: Genome>(
    pool: impl Iterator<Item = &'a Individual<G, Vec<f64>>>,
) -> Vec<usize> {
    // Borrow the objective slices instead of cloning them: the front
    // computation only reads, and this turns n objective-vector
    // allocations into one slice-reference vector.
    let objectives: Vec<&[f64]> = pool
        .map(|individual| individual.objective().as_slice())
        .collect();
    pareto_front_indices_refs(&objectives)
}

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
/// With `front_elitism` enabled (the [`MultiObjectiveEvolver`] default), the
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
    /// [`MultiObjectiveEvolver`] default) the next generation keeps the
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

/// Multi-objective evolution: the [`Evolver`] engine
/// specialized to vector objectives.
///
/// `G` is the genome, `F` the vector objective (`Fn(&G) -> Vec<f64>`, every
/// component maximized), `R` the random number generator. The engine is the
/// very same [`Evolver`]: same builders, same
/// iteration, same `run`, with the objective-kind behavior selected for
/// `Vec<f64>`. Selection defaults to [`ParetoTournament`] of size 2, and
/// survivor selection defaults to [`ParetoSurvival`], which preserves the
/// Pareto front of parents and offspring instead of the top-`n` by fitness.
pub type MultiObjectiveEvolver<G, F, R> = Evolver<G, F, R, Vec<f64>>;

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
    use crate::operators::{BitFlip, SinglePoint};

    /// Two conflicting objectives: reward set bits and reward zero bits.
    fn two_objectives(g: &Bits) -> Vec<f64> {
        vec![g.count_ones() as f64, (g.len() - g.count_ones()) as f64]
    }

    /// `OneMax` padded with a constant second objective: dominance reduces to a
    /// strict order on the first, so the front is the argmax set.
    fn onemax_padded(g: &Bits) -> Vec<f64> {
        vec![g.count_ones() as f64, 0.0]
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

    /// Whether `obj` is one of [`FRONT_OBJECTIVES`].
    fn is_front_member(obj: &[f64]) -> bool {
        FRONT_OBJECTIVES.iter().any(|front| *front == obj)
    }

    #[test]
    fn dominance_basics() {
        // Strictly better on every objective.
        assert!(dominates(&[3.0, 2.0], &[2.0, 1.0]));
        // The reverse is false.
        assert!(!dominates(&[2.0, 1.0], &[3.0, 2.0]));
        // Equal on one, better on the other: still dominates.
        assert!(dominates(&[2.0, 2.0], &[2.0, 1.0]));
        // Identical points never dominate (irreflexive).
        assert!(!dominates(&[1.0, 1.0], &[1.0, 1.0]));
        // Conflicting objectives: neither dominates.
        assert!(!dominates(&[3.0, 1.0], &[1.0, 3.0]));
        assert!(!dominates(&[1.0, 3.0], &[3.0, 1.0]));
        // Mismatched lengths never dominate.
        assert!(!dominates(&[1.0], &[1.0, 1.0]));
    }

    #[test]
    fn pareto_front_indices_finds_non_dominated() {
        let objectives = vec![
            vec![3.0, 1.0], // 0: front
            vec![2.0, 2.0], // 1: front
            vec![1.0, 3.0], // 2: front
            vec![1.0, 1.0], // 3: dominated
            vec![0.0, 0.0], // 4: dominated
        ];
        assert_eq!(pareto_front_indices(&objectives), vec![0, 1, 2]);
    }

    #[test]
    fn pareto_front_returns_points() {
        let objectives = vec![vec![3.0, 1.0], vec![1.0, 1.0], vec![2.0, 2.0]];
        assert_eq!(
            pareto_front(&objectives),
            vec![vec![3.0, 1.0], vec![2.0, 2.0]]
        );
    }

    #[test]
    fn all_duplicates_stay_on_front() {
        let objectives = vec![vec![1.0, 1.0], vec![1.0, 1.0], vec![1.0, 1.0]];
        assert_eq!(pareto_front_indices(&objectives), vec![0, 1, 2]);
    }

    #[test]
    fn single_point_is_on_front() {
        assert_eq!(pareto_front_indices(&[vec![5.0]]), vec![0]);
    }

    #[test]
    fn pareto_front_of_population() {
        let pop = mixed_pop();
        // Front is {0,1,2}; indices 3 ([1,1]) and 4 ([0.5,0.5]) are dominated.
        assert_eq!(pareto_front_of(&pop), vec![0, 1, 2]);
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
        .pareto_elitism(false)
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
    fn repair_hook_constrains_bred_offspring() {
        // Bit 0 is "forbidden"; the repair hook clears it on every bred genome,
        // so no front member may carry it.
        let objectives = |g: &Bits| {
            vec![
                g.count_ones() as f64 - if g.get(0) { 1000.0 } else { 0.0 },
                0.0,
            ]
        };
        let clear_bit0 = |g: &mut Bits| g.set(0, false);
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
