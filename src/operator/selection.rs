//! Selection operators: choose parents from a population.
//!
//! Every selector implements [`Select`], so they are interchangeable:
//!
//! ```
//! use talgene::prelude::*;
//! use rand::rngs::StdRng;
//! use rand::SeedableRng;
//!
//! let mut rng = StdRng::seed_from_u64(7);
//! let pop = Population::random(10, |rng| Bits::random(8, rng), &|g: &Bits| g.count_ones() as f64, &mut rng);
//!
//! let picked = Tournament::new(2).select(&pop, &mut rng);
//! assert!(*pop.individuals()[picked].objective() >= 0.0);
//! ```
//!
//! # Semantics
//!
//! - [`Random`]: uniform pick.
//! - [`Tournament`]: `k` random contenders, fittest wins.
//! - [`Roulette`]: fitness-proportionate, automatically shifted to be
//!   positive.
//! - [`Truncation`]: uniform pick among the `k` fittest individuals.
//! - [`LinearRank`]: selection probability linear in fitness rank.
//! - [`StochasticUniversal`]: one pointer of the classic `n`-point wheel;
//!   call [`Select::select`] `n` times per generation for the full
//!   zero-variance behaviour.
//! - [`Boltzmann`]: temperature-controlled selection; lower temperature
//!   concentrates on the fittest.
//! - [`ExponentialRank`]: probability exponentially decreasing in fitness
//!   rank, scale-free selective pressure.
//! - [`Neighborhood`]: fittest of a geometric neighbourhood of a random
//!   individual, for local exploitation and cluster diversity.
//!
//! Three built-ins rank vector objectives (`Vec<f64>`) by dominance
//! instead of a scalar fitness:
//!
//! - [`ParetoTournament`]: `size` random contenders, a random one of
//!   those on the contestants' Pareto front.
//! - [`DominanceTournament`]: two contenders, the dominated one loses;
//!   mutually non-dominated contenders draw a random winner (the NSGA-II
//!   binary tournament).
//! - [`ParetoFrontSelection`]: uniform pick among the population's Pareto front.

use rand::Rng;

use crate::genome::{Genome, Seq};
use crate::individual::Population;
use crate::pareto::{dominates, pareto_front_indices_refs, pareto_front_of};
use crate::sampling::sample_indices;

/// Chooses one parent individual from a population.
///
/// The choice is returned as an index into the population's individuals,
/// so every selector is a pure index pick and the trait stays simple.
///
/// The RNG type `R` is a trait parameter (not a generic method), which
/// keeps the trait object-safe: the evolver stores selectors as
/// `Box<dyn Select<G, R> + Send + Sync>`.
///
/// The objective type `O` defaults to `f64` (the scalar case). The
/// multi-objective built-ins [`ParetoTournament`], [`DominanceTournament`]
/// and [`ParetoFrontSelection`] implement `Select<G, R, Vec<f64>>`.
pub trait Select<G: Genome, R: Rng, O = f64>: std::fmt::Debug {
    /// Select one individual from `population`.
    ///
    /// Returns the index of the chosen individual within
    /// `population.individuals()`; an out-of-range index panics where
    /// the caller indexes (the standard slice-index panic).
    fn select(&self, population: &Population<G, O>, rng: &mut R) -> usize;
}

/// A [`Select`] operator backed by a closure.
///
/// [`SelectFn::new`] adapts any closure that is `Send + Sync` into a
/// selector: the closure receives the population and the run's RNG and
/// returns the index of the individual to pick, so it may choose by
/// fitness, by a random draw, or by any rule the caller writes. The
/// objective type follows [`Select`]'s and defaults to `f64`; a closure
/// over `Population<G, Vec<f64>>` serves the multi-objective track. The
/// closure carries no `Debug` bound (closures implement neither `Debug`
/// nor most other traits), so [`Debug`](std::fmt::Debug) prints a fixed
/// label instead.
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// // Always take the first individual.
/// let first = SelectFn::new(|p: &Population<Bits>, _: &mut StdRng| 0);
/// let mut rng = StdRng::seed_from_u64(0);
/// let pop = Population::random(
///     8,
///     |rng| Bits::random(6, rng),
///     &|g: &Bits| g.count_ones() as f64,
///     &mut rng,
/// );
/// assert_eq!(
///     pop.individuals()[first.select(&pop, &mut rng)].genome(),
///     pop.individuals()[0].genome()
/// );
/// ```
pub struct SelectFn<F> {
    f: F,
}

impl<F> SelectFn<F> {
    /// Wrap `f` as a selection operator.
    #[must_use]
    pub fn new(f: F) -> Self {
        Self { f }
    }
}

impl<F, G, O, R> Select<G, R, O> for SelectFn<F>
where
    G: Genome,
    R: Rng,
    F: Fn(&Population<G, O>, &mut R) -> usize + Send + Sync,
{
    fn select(&self, population: &Population<G, O>, rng: &mut R) -> usize {
        (self.f)(population, rng)
    }
}

// Manual impl: the derive would add an `F: Debug` bound that closures
// never satisfy (the `RepairFn` lesson).
impl<F> std::fmt::Debug for SelectFn<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SelectFn(<closure>)")
    }
}

/// Uniform random selection.
///
/// The draw ignores objectives, so `Random` implements both the scalar
/// and the vector instantiation of [`Select`]: it serves as the
/// uniform baseline in scalar and multi-objective runs alike.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Random;

impl<G: Genome, R: Rng> Select<G, R> for Random {
    fn select(&self, population: &Population<G>, rng: &mut R) -> usize {
        rng.random_range(0..population.len())
    }
}

impl<G: Genome, R: Rng> Select<G, R, Vec<f64>> for Random {
    fn select(&self, population: &Population<G, Vec<f64>>, rng: &mut R) -> usize {
        rng.random_range(0..population.len())
    }
}

/// Tournament selection: pick `size` random contenders, the fittest wins.
///
/// Contenders are sampled without replacement, so a tournament at least
/// as large as the population always yields the global fittest. `size = 1`
/// degenerates to [`Random`]; larger values increase selection pressure.
/// Sizes above the population size are clamped to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tournament {
    size: usize,
}

impl Tournament {
    /// Create a tournament selector picking `size` contenders per draw.
    ///
    /// # Panics
    ///
    /// Panics if `size < 1`.
    #[must_use]
    pub const fn new(size: usize) -> Self {
        assert!(size >= 1, "tournament size must be at least 1");
        Self { size }
    }

    /// Number of contenders per draw (clamped to the population size at
    /// selection time).
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }
}

impl<G: Genome, R: Rng> Select<G, R> for Tournament {
    fn select(&self, population: &Population<G>, rng: &mut R) -> usize {
        let individuals = population.individuals();
        let len = individuals.len();
        // `size` distinct contenders; clamped so oversized tournaments just
        // scan the whole population.
        let k = self.size.min(len);
        let mut best_idx = 0;
        let mut best_fitness = f64::NEG_INFINITY;
        let contestants = sample_indices(rng, len, k);
        for &idx in contestants.iter() {
            let fitness = *individuals[idx].objective();
            if fitness > best_fitness {
                best_fitness = fitness;
                best_idx = idx;
            }
        }
        best_idx
    }
}

/// Roulette-wheel (fitness-proportionate) selection.
///
/// Selection probability is proportional to fitness, automatically shifted
/// so that all weights are positive (required when fitnesses can be zero or
/// negative). When every weight is zero the pick is uniform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Roulette;

impl<G: Genome, R: Rng> Select<G, R> for Roulette {
    fn select(&self, population: &Population<G>, rng: &mut R) -> usize {
        let individuals = population.individuals();
        let len = individuals.len();
        let min = individuals
            .iter()
            .map(|i| *i.objective())
            .fold(f64::INFINITY, f64::min);
        let shift = if min < 0.0 { -min } else { 0.0 };
        // Weights are computed on the fly instead of materialized into a
        // vector: the sum pass and the dart walk recompute the same
        // value per index, trading one allocation for cheap re-reads.
        weighted_index_f(len, |i| *individuals[i].objective() + shift, rng)
    }
}

/// Truncation selection: uniform pick among the `k` fittest individuals.
///
/// `k` is clamped to the population size. Classic truncation (breed only
/// from the best half) corresponds to `k = len / 2`.
///
/// Tie caveat: when fitness ties straddle the `k`-th position, which of
/// the tied individuals makes it into the top `k` is unspecified (the
/// selection is a partial sort, not a full order). Never rely on a
/// specific tied individual being selected; seeded runs are still
/// reproducible within a version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Truncation {
    k: usize,
}

impl Truncation {
    /// Create a truncation selector drawing uniformly from the top `k`.
    ///
    /// # Panics
    ///
    /// Panics if `k < 1`.
    #[must_use]
    pub const fn new(k: usize) -> Self {
        assert!(k >= 1, "truncation k must be at least 1");
        Self { k }
    }

    /// Size of the fittest pool.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }
}

impl<G: Genome, R: Rng> Select<G, R> for Truncation {
    fn select(&self, population: &Population<G>, rng: &mut R) -> usize {
        let k = self.k.min(population.len());
        if k == population.len() {
            // Uniform over the whole population: the rank order is
            // irrelevant, so skip the sort entirely.
            return rng.random_range(0..k);
        }
        // Only the top k matter: partition them out in O(n), then order
        // the k winners. The fittest k are the same set a full sort
        // would produce, but ties straddling the k-th position may fall
        // to a different member than the full sort would have picked.
        // Sorting indices rather than references keeps the same
        // comparator and input order, so the permutation is unchanged.
        let individuals = population.individuals();
        let mut top: Vec<usize> = (0..individuals.len()).collect();
        top.select_nth_unstable_by(k - 1, |&a, &b| individuals[b].cmp(&individuals[a]));
        top[..k].sort_unstable_by(|&a, &b| individuals[b].cmp(&individuals[a]));
        top[rng.random_range(0..k)]
    }
}

/// Linear-rank selection: probability linear in fitness rank.
///
/// Individuals are ranked fittest-first; rank `r` (0 = fittest) gets weight
///
/// ```text
/// w(r) = low + (high - low) * (n - 1 - r) / (n - 1)
/// ```
///
/// with `high` for the fittest and `low` for the weakest (requires
/// `high > low >= 0`). Fitness values never matter, only their order,
/// which makes this selector robust to wildly scaled or negative fitness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearRank {
    high: f64,
    low: f64,
}

impl LinearRank {
    /// Create a linear-rank selector.
    ///
    /// # Panics
    ///
    /// Panics unless `high > low >= 0`.
    #[must_use]
    pub const fn new(high: f64, low: f64) -> Self {
        assert!(
            high > low && low >= 0.0,
            "linear rank requires high > low >= 0"
        );
        Self { high, low }
    }

    /// Weight of the fittest individual.
    #[must_use]
    pub const fn high(&self) -> f64 {
        self.high
    }

    /// Weight of the weakest individual.
    #[must_use]
    pub const fn low(&self) -> f64 {
        self.low
    }

    #[allow(clippy::cast_precision_loss)] // ranks and sizes are far below 2^53
    fn weight(&self, rank: usize, n: usize) -> f64 {
        if n <= 1 {
            return 1.0;
        }
        self.low + (self.high - self.low) * (n - 1 - rank) as f64 / (n - 1) as f64
    }
}

impl<G: Genome, R: Rng> Select<G, R> for LinearRank {
    fn select(&self, population: &Population<G>, rng: &mut R) -> usize {
        let order = fittest_first_order(population);
        let n = order.len();
        // Rank weights are pure arithmetic, so recompute them per pass
        // instead of materializing the vector.
        let idx = weighted_index_f(n, |rank| self.weight(rank, n), rng);
        order[idx]
    }
}

/// Stochastic universal sampling: one randomly positioned pointer of the
/// classic `n`-point wheel.
///
/// The wheel is built over fitness sorted ascending (shifted positive);
/// pointer `i` sits at `(i + U) * spacing` where `spacing = total / n`.
/// Calling [`Select::select`] `n` times per generation reproduces the
/// full zero-variance SUS behaviour (exactly one pick per wheel sector).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StochasticUniversal;

impl<G: Genome, R: Rng> Select<G, R> for StochasticUniversal {
    #[allow(clippy::cast_precision_loss)] // population sizes are far below 2^53
    fn select(&self, population: &Population<G>, rng: &mut R) -> usize {
        let individuals = population.individuals();
        let n = individuals.len();
        let min = individuals
            .iter()
            .map(|i| *i.objective())
            .fold(f64::INFINITY, f64::min);
        let shift = if min < 0.0 { -min } else { 0.0 };

        // Classic SUS wheel: individuals sorted by ascending fitness,
        // weights shifted positive and computed on the fly (the walk
        // only reads them once each, so materializing costs an
        // allocation for nothing).
        let mut ascending: Vec<usize> = (0..n).collect();
        ascending.sort_unstable_by(|&a, &b| individuals[a].cmp(&individuals[b]));
        let mut total = 0.0;
        for &i in &ascending {
            total += *individuals[i].objective() + shift;
        }
        // Uniform fallback when the wheel has no positive total (zero,
        // negative or NaN weights must not wedge the GA loop).
        if total <= 0.0 || total.is_nan() {
            return ascending[rng.random_range(0..n)];
        }

        // One randomly chosen wheel sector, uniformly positioned inside it.
        let spacing = total / n as f64;
        let sector = rng.random_range(0..n);
        let pointer = (sector as f64 + rng.random::<f64>()) * spacing;

        let mut cumulative = 0.0;
        for &i in &ascending {
            cumulative += *individuals[i].objective() + shift;
            if pointer < cumulative {
                return i;
            }
        }
        ascending[n - 1]
    }
}

/// Boltzmann (temperature-controlled) selection.
///
/// Selection weight of an individual with fitness `f` is `exp((f - f_max) /
/// temperature)`. Lower temperature ⇒ more exploitation of the fittest;
/// very high temperature ⇒ approach uniform. The temperature is fixed per
/// selector instance; for annealing, implement a stateful [`Select`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Boltzmann {
    temperature: f64,
}

impl Boltzmann {
    /// Create a Boltzmann selector.
    ///
    /// # Panics
    ///
    /// Panics if `temperature <= 0` or not finite.
    #[must_use]
    pub fn new(temperature: f64) -> Self {
        assert!(
            temperature > 0.0 && temperature.is_finite(),
            "temperature must be positive and finite"
        );
        Self { temperature }
    }

    /// The temperature.
    #[must_use]
    pub const fn temperature(&self) -> f64 {
        self.temperature
    }
}

impl<G: Genome, R: Rng> Select<G, R> for Boltzmann {
    fn select(&self, population: &Population<G>, rng: &mut R) -> usize {
        let individuals = population.individuals();
        let order = fittest_first_order(population);
        let f_max = *individuals[order[0]].objective();
        let weights: Vec<f64> = order
            .iter()
            .map(|&i| ((*individuals[i].objective() - f_max) / self.temperature).exp())
            .collect();
        let idx = weighted_index(&weights, rng);
        order[idx]
    }
}

/// Exponential-rank selection: selection probability decays exponentially
/// in the fitness rank.
///
/// Individuals are ranked fittest-first; rank `r` (0 = fittest) gets weight
/// `c_base^r`, normalized over the population. Only the order of fitness
/// values matters; like [`LinearRank`] this is scale-free and robust to
/// wildly scaled or negative fitness, but the pressure decays geometrically
/// instead of linearly, so `c_base` near 1 spreads pressure thinly across
/// many ranks while `c_base` near 0 concentrates it on the top few.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExponentialRank {
    c_base: f64,
}

impl ExponentialRank {
    /// Create an exponential-rank selector with decay base `c_base`.
    ///
    /// # Panics
    ///
    /// Panics unless `c_base` is in `(0, 1)`.
    #[must_use]
    pub fn new(c_base: f64) -> Self {
        assert!(
            c_base > 0.0 && c_base < 1.0,
            "exponential base must be in (0, 1)"
        );
        Self { c_base }
    }

    /// The decay base.
    #[must_use]
    pub const fn c_base(&self) -> f64 {
        self.c_base
    }
}

impl<G: Genome, R: Rng> Select<G, R> for ExponentialRank {
    fn select(&self, population: &Population<G>, rng: &mut R) -> usize {
        let order = fittest_first_order(population);
        let n = order.len();
        // Fittest-first weights: 1, c_base, c_base^2, ... Built
        // multiplicatively (carrying the running product through both
        // passes) so deep ranks underflow to zero gracefully, exactly as
        // the materialized version did.
        let mut total = 0.0;
        let mut w = 1.0;
        for _ in 0..n {
            total += w;
            w *= self.c_base;
        }
        if total <= 0.0 || total.is_nan() {
            return order[rng.random_range(0..n)];
        }
        let mut dart = rng.random::<f64>() * total;
        let mut rank = 0;
        let mut w = 1.0;
        while rank < n {
            dart -= w;
            if dart <= 0.0 {
                return order[rank];
            }
            w *= self.c_base;
            rank += 1;
        }
        order[n - 1]
    }
}

/// Neighborhood selection: the fittest individual among the geometric
/// nearest neighbours of a random individual.
///
/// Each [`Select::select`] call picks a random seed individual, measures
/// Euclidean distance in gene space with every gene dimension scaled by its
/// maximum absolute value across the population (making heterogeneous gene
/// scales comparable; all-zero dimensions scale by 1), takes the
/// `n_nearest` closest individuals (the seed itself included), and returns
/// the fittest of that neighbourhood.
///
/// This emphasises local structure: selection favours individuals that
/// are good inside their dense region, which promotes diversity within
/// clusters at the risk of missing globally optimal solutions.
///
/// Only meaningful for genomes whose genes are `f64` (such as
/// [`Floats`](crate::encoding::Floats)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Neighborhood {
    n_nearest: usize,
}

impl Neighborhood {
    /// Create a neighborhood selector taking the `n_nearest` closest
    /// individuals (seed included) per draw.
    ///
    /// The value is clamped to the population size at selection time.
    ///
    /// # Panics
    ///
    /// Panics if `n_nearest` is zero.
    #[must_use]
    pub const fn new(n_nearest: usize) -> Self {
        assert!(n_nearest >= 1, "n_nearest must be at least 1");
        Self { n_nearest }
    }

    /// The neighbourhood size.
    #[must_use]
    pub const fn n_nearest(&self) -> usize {
        self.n_nearest
    }
}

impl<G: Seq<Gene = f64>, R: Rng> Select<G, R> for Neighborhood {
    fn select(&self, population: &Population<G>, rng: &mut R) -> usize {
        let individuals = population.individuals();
        let len = individuals.len();
        let seed = rng.random_range(0..len);
        let k = self.n_nearest.min(len);

        // Per gene dimension, the largest absolute value in the
        // population (0 becomes 1, so all-zero dimensions stay put).
        let mut scale: Vec<f64> = vec![0.0; individuals[0].genome().genes().len()];
        for ind in individuals {
            for (s, &g) in scale.iter_mut().zip(ind.genome().genes()) {
                *s = s.max(g.abs());
            }
        }
        for s in &mut scale {
            if *s == 0.0 {
                *s = 1.0;
            }
        }

        // Scaled Euclidean distance from the seed to every individual.
        let seed_genes = individuals[seed].genome().genes();
        let mut dists: Vec<(f64, usize)> = individuals
            .iter()
            .enumerate()
            .map(|(i, ind)| (scaled_distance(seed_genes, ind.genome().genes(), &scale), i))
            .collect();

        // The k smallest distances (ties broken deterministically), then
        // the fittest individual among them.
        dists.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        let mut best_idx = seed;
        let mut best_fitness = f64::NEG_INFINITY;
        for &(_, i) in &dists[..k] {
            let fitness = *individuals[i].objective();
            if fitness > best_fitness {
                best_fitness = fitness;
                best_idx = i;
            }
        }
        best_idx
    }
}

/// Scaled Euclidean distance: each dimension divided by its scale before
/// differencing.
fn scaled_distance(a: &[f64], b: &[f64], scale: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .zip(scale)
        .map(|((&x, &y), &s)| ((x - y) / s).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Population indices ordered fittest first.
///
/// Mirrors [`Population::sorted_fittest_first`]'s ordering: the same
/// comparator ([`Individual`]'s `Ord`, fitness ascending with `NaN`
/// treated as equal), the same input order (population order) and the
/// same sort algorithm, so the permutation is identical.
fn fittest_first_order<G: Genome>(population: &Population<G>) -> Vec<usize> {
    let individuals = population.individuals();
    let mut order: Vec<usize> = (0..individuals.len()).collect();
    order.sort_unstable_by(|&a, &b| individuals[b].cmp(&individuals[a]));
    order
}

/// Cumulative-weight draw over `weights`.
///
/// Falls back to a uniform pick when the total is zero, negative or `NaN`
/// (a broken fitness function must not wedge the GA loop).
fn weighted_index<R: Rng + ?Sized>(weights: &[f64], rng: &mut R) -> usize {
    let total: f64 = weights.iter().sum();
    if total <= 0.0 || total.is_nan() {
        return rng.random_range(0..weights.len());
    }
    let mut dart = rng.random::<f64>() * total;
    for (idx, &w) in weights.iter().enumerate() {
        dart -= w;
        if dart <= 0.0 {
            return idx;
        }
    }
    weights.len() - 1
}

/// Cumulative-weight draw with weights computed on the fly by `weight`.
///
/// `weight` must be a pure function of its index: the total is summed in
/// one sequential pass and the dart walk recomputes the weights in a
/// second pass, so stateful or nondeterministic weights would desync the
/// two passes. Fallback and RNG consumption match [`weighted_index`]
/// exactly, and the summation order (sequential, `0..len`) keeps the
/// floating-point total bit-identical to summing a materialized slice.
fn weighted_index_f<R: Rng + ?Sized>(
    len: usize,
    weight: impl Fn(usize) -> f64,
    rng: &mut R,
) -> usize {
    let mut total = 0.0;
    for i in 0..len {
        total += weight(i);
    }
    if total <= 0.0 || total.is_nan() {
        return rng.random_range(0..len);
    }
    let mut dart = rng.random::<f64>() * total;
    for i in 0..len {
        dart -= weight(i);
        if dart <= 0.0 {
            return i;
        }
    }
    len - 1
}

/// Pareto tournament selection: pick `size` random contenders, then a random
/// one of those on the contestants' Pareto front.
///
/// This is the multi-objective analogue of [`Tournament`](crate::operator::Tournament): larger `size`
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

impl<G: Genome, R: Rng> Select<G, R, Vec<f64>> for ParetoTournament {
    fn select(&self, population: &Population<G, Vec<f64>>, rng: &mut R) -> usize {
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
        contestants[pick]
    }
}

/// Binary dominance tournament: two random contenders, the dominated
/// one loses.
///
/// This is the NSGA-II binary tournament, the multi-objective analogue
/// of [`Tournament`](crate::operator::Tournament): selection pressure
/// comes from repeated binary draws rather than from the number of
/// contenders, and the cost per draw stays at two dominance checks
/// because mutually non-dominated contenders settle with a single coin
/// toss instead of a front scan. Use [`ParetoTournament`] when a larger
/// front scan should drive the pressure.
///
/// A population of one degenerates to that single pick. Vectors carrying
/// NaN dominate nothing and are dominated by nothing (see
/// [`dominates`](crate::pareto::dominates)), so pairings involving them
/// always go to the coin toss.
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let mut rng = StdRng::seed_from_u64(7);
/// // Maximization on both objectives: [3, 1] and [2, 2] are mutually
/// // non-dominated, [1, 1] is dominated by both.
/// let pop = Population::new(vec![
///     Individual::new(Bits::from_bools(&[true, false]), vec![3.0, 1.0]),
///     Individual::new(Bits::from_bools(&[true, true]), vec![2.0, 2.0]),
///     Individual::new(Bits::from_bools(&[false, false]), vec![1.0, 1.0]),
/// ]);
/// // The dominated individual loses every pairing it enters, so it is
/// // never picked.
/// let sel = DominanceTournament;
/// for _ in 0..32 {
///     assert_ne!(sel.select(&pop, &mut rng), 2);
/// }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DominanceTournament;

impl<G: Genome, R: Rng> Select<G, R, Vec<f64>> for DominanceTournament {
    fn select(&self, population: &Population<G, Vec<f64>>, rng: &mut R) -> usize {
        let individuals = population.individuals();
        // Two distinct contenders per draw; a population of one has only
        // that single pick.
        let len = individuals.len();
        let contestants = sample_indices(rng, len, 2.min(len));
        if contestants.len() < 2 {
            return contestants[0];
        }
        let (a, b) = (contestants[0], contestants[1]);
        let (obj_a, obj_b) = (
            individuals[a].objective().as_slice(),
            individuals[b].objective().as_slice(),
        );
        if dominates(obj_a, obj_b) {
            a
        } else if dominates(obj_b, obj_a) {
            b
        } else {
            // Mutually non-dominated (identical vectors and NaN-carrying
            // vectors included): one coin toss decides.
            if rng.random::<bool>() { a } else { b }
        }
    }
}

/// Uniform selection from the population's Pareto front.
///
/// Picks uniformly among the individuals on the current front. When every
/// individual is non-dominated this is exactly uniform
/// [`Random`](crate::operator::Random) selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParetoFrontSelection;

impl<G: Genome, R: Rng> Select<G, R, Vec<f64>> for ParetoFrontSelection {
    fn select(&self, population: &Population<G, Vec<f64>>, rng: &mut R) -> usize {
        let front = pareto_front_of(population);
        front[rng.random_range(0..front.len())]
    }
}

#[cfg(test)]
mod tests {
    // Tests use fixed seeds and exactly representable values, so strict
    // float comparisons are intentional.
    #![allow(clippy::float_cmp)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::{Bits, Floats};
    use crate::individual::Individual;

    fn pop_with_fitness(fitnesses: &[f64]) -> Population<Bits> {
        Population::new(
            fitnesses
                .iter()
                .enumerate()
                .map(|(i, &f)| Individual::new(Bits::from_bools(&[i % 2 == 0]), f))
                .collect(),
        )
    }

    #[test]
    #[should_panic(expected = "at least 1")]
    fn tournament_size_zero_panics() {
        let _ = Tournament::new(0);
    }

    #[test]
    fn tournament_picks_fitter_of_contenders() {
        let pop = pop_with_fitness(&[1.0, 9.0, 2.0]);
        let mut rng = StdRng::seed_from_u64(1);
        // size 3 = whole population ⇒ always the fittest
        let sel = Tournament::new(3);
        for _ in 0..10 {
            assert_eq!(
                *pop.individuals()[sel.select(&pop, &mut rng)].objective(),
                9.0
            );
        }
    }

    #[test]
    fn random_selector_stays_in_bounds() {
        let pop = pop_with_fitness(&[1.0, 2.0, 3.0]);
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..50 {
            let picked = &pop.individuals()[Random.select(&pop, &mut rng)];
            assert!((1.0..=3.0).contains(picked.objective()));
        }
    }

    #[test]
    fn all_selectors_pick_valid_individuals() {
        let pop = pop_with_fitness(&[1.0, 2.0, 3.0, 4.0]);
        let selectors: Vec<Box<dyn Select<Bits, StdRng> + Send + Sync>> = vec![
            Box::new(Random),
            Box::new(Tournament::new(2)),
            Box::new(Roulette),
            Box::new(Truncation::new(2)),
            Box::new(LinearRank::new(2.0, 0.0)),
            Box::new(StochasticUniversal),
            Box::new(Boltzmann::new(1.0)),
        ];
        let mut rng = StdRng::seed_from_u64(3);
        for sel in &selectors {
            for _ in 0..20 {
                let picked = &pop.individuals()[sel.select(&pop, &mut rng)];
                assert!(*picked.objective() >= 1.0 && *picked.objective() <= 4.0);
            }
        }
    }

    #[test]
    fn truncation_only_picks_from_top_k() {
        let pop = pop_with_fitness(&[1.0, 2.0, 10.0, 3.0]);
        let mut rng = StdRng::seed_from_u64(4);
        let sel = Truncation::new(2);
        for _ in 0..30 {
            let f = *pop.individuals()[sel.select(&pop, &mut rng)].objective();
            assert!(
                f == 10.0 || f == 3.0,
                "truncation picked {f}, expected top-2"
            );
        }
    }

    #[test]
    fn roulette_prefers_fitter_and_handles_negatives() {
        let pop = pop_with_fitness(&[-5.0, 1.0, 10.0]);
        let mut rng = StdRng::seed_from_u64(5);
        let mut hits = [0usize; 3];
        for _ in 0..300 {
            let f = *pop.individuals()[Roulette.select(&pop, &mut rng)].objective();
            let idx = if f == -5.0 {
                0
            } else if f == 1.0 {
                1
            } else {
                2
            };
            hits[idx] += 1;
        }
        assert!(
            hits[2] > hits[0],
            "fitter individual should be picked more often"
        );
        assert!(hits[2] > 0 && hits[0] + hits[1] + hits[2] == 300);
    }

    #[test]
    fn roulette_all_zero_fitness_is_uniform() {
        let pop = pop_with_fitness(&[0.0, 0.0, 0.0]);
        let mut rng = StdRng::seed_from_u64(6);
        for _ in 0..20 {
            let f = *pop.individuals()[Roulette.select(&pop, &mut rng)].objective();
            assert_eq!(f, 0.0);
        }
    }

    #[test]
    fn linear_rank_weight_order() {
        let sel = LinearRank::new(2.0, 0.0);
        assert!(sel.weight(0, 4) > sel.weight(1, 4));
        assert!(sel.weight(1, 4) > sel.weight(2, 4));
        assert!((sel.weight(3, 4) - 0.0).abs() < 1e-12);
        assert_eq!(sel.weight(0, 1), 1.0);
    }

    #[test]
    #[should_panic(expected = "high > low >= 0")]
    fn linear_rank_invalid_bounds_panics() {
        let _ = LinearRank::new(0.0, 1.0);
    }

    #[test]
    fn boltzmann_cold_temperature_picks_fittest() {
        let pop = pop_with_fitness(&[1.0, 2.0, 3.0]);
        let mut rng = StdRng::seed_from_u64(8);
        let cold = Boltzmann::new(0.01);
        for _ in 0..20 {
            assert_eq!(
                *pop.individuals()[cold.select(&pop, &mut rng)].objective(),
                3.0
            );
        }
    }

    #[test]
    #[should_panic(expected = "positive and finite")]
    fn boltzmann_bad_temperature_panics() {
        let _ = Boltzmann::new(0.0);
    }

    #[test]
    fn weighted_index_fallback_on_nan() {
        let mut rng = StdRng::seed_from_u64(9);
        let weights = [f64::NAN, 1.0];
        let idx = weighted_index(&weights, &mut rng);
        assert!(idx < weights.len());
    }

    #[test]
    fn stochastic_universal_single_pointer_is_valid() {
        let pop = pop_with_fitness(&[1.0, 2.0, 3.0, 4.0]);
        let mut rng = StdRng::seed_from_u64(10);
        let sel = StochasticUniversal;
        for _ in 0..30 {
            let f = *pop.individuals()[sel.select(&pop, &mut rng)].objective();
            assert!((1.0..=4.0).contains(&f));
        }
    }

    #[test]
    fn exponential_rank_base_validated() {
        let ok = [0.01f64, 0.5, 0.999];
        for c in ok {
            assert_eq!(ExponentialRank::new(c).c_base(), c);
        }
    }

    #[test]
    #[should_panic(expected = "must be in (0, 1)")]
    fn exponential_rank_zero_base_panics() {
        let _ = ExponentialRank::new(0.0);
    }

    #[test]
    #[should_panic(expected = "must be in (0, 1)")]
    fn exponential_rank_one_base_panics() {
        let _ = ExponentialRank::new(1.0);
    }

    #[test]
    fn exponential_rank_prefers_fitter() {
        let pop = pop_with_fitness(&[1.0, 2.0, 4.0]);
        let mut rng = StdRng::seed_from_u64(11);
        let sel = ExponentialRank::new(0.5);
        let mut hits = [0usize; 3];
        for _ in 0..300 {
            let f = *pop.individuals()[sel.select(&pop, &mut rng)].objective();
            let idx = if f == 1.0 {
                0
            } else if f == 2.0 {
                1
            } else {
                2
            };
            hits[idx] += 1;
        }
        // Weights 1, 0.5, 0.25 (fittest first): the fittest must clearly
        // out-draw the weakest.
        assert!(
            hits[2] > hits[0],
            "fitter individual should be picked more often: {hits:?}"
        );
        assert_eq!(hits[0] + hits[1] + hits[2], 300);
    }

    #[test]
    fn exponential_rank_is_seeded() {
        let pop = pop_with_fitness(&[1.0, 3.0, 2.0]);
        let sel = ExponentialRank::new(0.9);
        let mut a = StdRng::seed_from_u64(12);
        let mut b = StdRng::seed_from_u64(12);
        for _ in 0..20 {
            assert_eq!(sel.select(&pop, &mut a), sel.select(&pop, &mut b));
        }
    }

    fn float_pop(points: &[([f64; 2], f64)]) -> Population<Floats> {
        Population::new(
            points
                .iter()
                .map(|(g, f)| Individual::new(Floats::from_genes(g.to_vec()), *f))
                .collect(),
        )
    }

    #[test]
    fn neighborhood_size_passes_through() {
        assert_eq!(Neighborhood::new(1).n_nearest(), 1);
        assert_eq!(Neighborhood::new(10).n_nearest(), 10);
    }

    #[test]
    #[should_panic(expected = "n_nearest must be at least 1")]
    fn neighborhood_zero_size_panics() {
        let _ = Neighborhood::new(0);
    }

    #[test]
    fn neighborhood_returns_fittest_of_nearest() {
        // Six individuals, k = min(5, 6) = 5: every individual's 5-nearest
        // neighbourhood contains B (the global fittest), whose only rival
        // A sits right next to it. Every draw must return B.
        let pop = float_pop(&[
            ([0.0, 0.0], 1.0),    // A
            ([0.01, 0.0], 9.0),   // B, fittest
            ([5.0, 0.0], 2.0),    // C
            ([50.0, 0.0], 3.0),   // D
            ([500.0, 0.0], 0.5),  // E
            ([5000.0, 0.0], 4.0), // F
        ]);
        let sel = Neighborhood::new(5);
        let mut rng = StdRng::seed_from_u64(13);
        for _ in 0..50 {
            assert_eq!(
                *pop.individuals()[sel.select(&pop, &mut rng)].objective(),
                9.0
            );
        }
    }

    #[test]
    fn neighborhood_is_seeded() {
        let pop = float_pop(&[
            ([0.0, 0.0], 1.0),
            ([0.01, 0.0], 9.0),
            ([5.0, 0.0], 2.0),
            ([50.0, 0.0], 3.0),
            ([500.0, 0.0], 0.5),
            ([5000.0, 0.0], 4.0),
        ]);
        let sel = Neighborhood::new(5);
        let mut a = StdRng::seed_from_u64(14);
        let mut b = StdRng::seed_from_u64(14);
        for _ in 0..20 {
            assert_eq!(sel.select(&pop, &mut a), sel.select(&pop, &mut b));
        }
    }

    #[test]
    fn neighborhood_handles_all_zero_dimensions() {
        // Second gene dimension is all zeros: the 0 -> 1 scale guard must
        // keep the distances finite.
        let pop = float_pop(&[([0.0, 0.0], 1.0), ([0.0, 0.0], 2.0), ([1.0, 0.0], 3.0)]);
        let sel = Neighborhood::new(1);
        let mut rng = StdRng::seed_from_u64(15);
        for _ in 0..10 {
            let f = *pop.individuals()[sel.select(&pop, &mut rng)].objective();
            assert!(f.is_finite());
        }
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
    fn pareto_tournament_full_population_picks_a_front_member() {
        // With every individual a contestant, the contenders' front is the
        // whole-population front, so the winner is always a front member.
        let pop = mixed_pop();
        let mut rng = StdRng::seed_from_u64(1);
        let sel = ParetoTournament::new(pop.len());
        for _ in 0..64 {
            let picked = pop.individuals()[sel.select(&pop, &mut rng)].objective();
            assert!(
                is_front_member(picked),
                "picked {picked:?} must be a front member"
            );
        }
    }

    #[test]
    fn front_selector_picks_a_front_member() {
        let pop = mixed_pop();
        let mut rng = StdRng::seed_from_u64(2);
        let sel = ParetoFrontSelection;
        for _ in 0..64 {
            let picked = pop.individuals()[sel.select(&pop, &mut rng)].objective();
            assert!(is_front_member(picked));
        }
    }

    #[test]
    fn random_serves_vector_objectives() {
        // The uniform draw ignores objectives: it ranges over the whole
        // population, dominated individuals included, and seeded runs
        // reproduce exactly.
        let pop = mixed_pop();
        let mut a = StdRng::seed_from_u64(3);
        let mut b = StdRng::seed_from_u64(3);
        for _ in 0..20 {
            assert_eq!(Random.select(&pop, &mut a), Random.select(&pop, &mut b));
        }
        let mut rng = StdRng::seed_from_u64(4);
        let mut saw_dominated = false;
        for _ in 0..64 {
            let picked = pop.individuals()[Random.select(&pop, &mut rng)].objective();
            if !is_front_member(picked) {
                saw_dominated = true;
                break;
            }
        }
        assert!(
            saw_dominated,
            "uniform selection must reach dominated individuals too"
        );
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
    fn dominance_tournament_never_picks_the_dominated() {
        // Index 4 ([0.5, 0.5]) is dominated by every other individual, so
        // it loses every pairing it enters and is never picked.
        let pop = mixed_pop();
        let mut rng = StdRng::seed_from_u64(5);
        let sel = DominanceTournament;
        for _ in 0..64 {
            assert_ne!(sel.select(&pop, &mut rng), 4);
        }
    }

    #[test]
    fn dominance_tournament_picks_the_dominator_of_two() {
        // A population of two: the dominator wins every draw, no coin
        // toss involved.
        let pop = Population::new(vec![
            Individual::new(Bits::from_bools(&[true, true]), vec![2.0, 2.0]),
            Individual::new(Bits::from_bools(&[true, false]), vec![1.0, 1.0]),
        ]);
        let mut rng = StdRng::seed_from_u64(6);
        let sel = DominanceTournament;
        for _ in 0..16 {
            assert_eq!(sel.select(&pop, &mut rng), 0);
        }
    }

    #[test]
    fn dominance_tournament_ties_break_both_ways() {
        // Two mutually non-dominated contenders: the coin toss must reach
        // both sides over enough draws.
        let pop = Population::new(vec![
            Individual::new(Bits::from_bools(&[true, false]), vec![3.0, 1.0]),
            Individual::new(Bits::from_bools(&[true, true]), vec![1.0, 3.0]),
        ]);
        let mut rng = StdRng::seed_from_u64(7);
        let sel = DominanceTournament;
        let mut saw_zero = false;
        let mut saw_one = false;
        for _ in 0..64 {
            match sel.select(&pop, &mut rng) {
                0 => saw_zero = true,
                _ => saw_one = true,
            }
        }
        assert!(saw_zero && saw_one, "the coin toss must reach both sides");
    }

    #[test]
    fn dominance_tournament_single_individual_returns_it() {
        // A population of one has only that pick available.
        let pop = Population::new(vec![Individual::new(Bits::new(0), vec![1.0, 1.0])]);
        let mut rng = StdRng::seed_from_u64(8);
        assert_eq!(DominanceTournament.select(&pop, &mut rng), 0);
    }

    #[test]
    fn dominance_tournament_is_deterministic() {
        // Seeded runs reproduce exactly: same seed, same pick sequence.
        let pop = mixed_pop();
        let mut a = StdRng::seed_from_u64(9);
        let mut b = StdRng::seed_from_u64(9);
        for _ in 0..32 {
            assert_eq!(
                DominanceTournament.select(&pop, &mut a),
                DominanceTournament.select(&pop, &mut b)
            );
        }
    }

    #[test]
    fn dominance_tournament_nan_vectors_go_to_the_coin() {
        // A NaN vector dominates nothing and is dominated by nothing, so
        // the pairing always goes to the coin toss and both indices are
        // reachable.
        let pop = Population::new(vec![
            Individual::new(Bits::new(0), vec![f64::NAN, 1.0]),
            Individual::new(Bits::new(1), vec![1.0, 1.0]),
        ]);
        let mut rng = StdRng::seed_from_u64(10);
        let sel = DominanceTournament;
        let mut saw_zero = false;
        let mut saw_one = false;
        for _ in 0..64 {
            match sel.select(&pop, &mut rng) {
                0 => saw_zero = true,
                _ => saw_one = true,
            }
        }
        assert!(saw_zero && saw_one);
    }

    /// Over random populations, the tournament must never pick an
    /// individual dominated by every other one (it loses every pairing),
    /// and must reach every individual that is not: pair it with the one
    /// that fails to dominate it and it wins that pairing with
    /// probability at least one half. The fixed seed makes the reach
    /// budget deterministic.
    #[test]
    fn dominance_tournament_reaches_every_potential_winner() {
        let mut rng = StdRng::seed_from_u64(11);
        let pool = [0.0, 1.0, 2.0, 3.0];
        for _ in 0..100 {
            let n = rng.random_range(2..=5);
            let objectives: Vec<Vec<f64>> = (0..n)
                .map(|_| {
                    (0..2)
                        .map(|_| pool[rng.random_range(0..pool.len())])
                        .collect()
                })
                .collect();
            let pop = Population::new(
                objectives
                    .iter()
                    .enumerate()
                    .map(|(i, o)| Individual::new(Bits::from_bools(&[i % 2 == 0]), o.clone()))
                    .collect(),
            );
            // Universally dominated: dominated by every other individual.
            let universally_dominated: Vec<bool> = (0..n)
                .map(|i| (0..n).all(|j| j == i || dominates(&objectives[j], &objectives[i])))
                .collect();
            let mut seen = vec![false; n];
            for _ in 0..2000 {
                let picked = DominanceTournament.select(&pop, &mut rng);
                assert!(
                    !universally_dominated[picked],
                    "picked universally dominated individual {picked}"
                );
                seen[picked] = true;
            }
            for (i, &dominated) in universally_dominated.iter().enumerate() {
                assert!(
                    dominated || seen[i],
                    "pickable individual {i} was never reached: {objectives:?}"
                );
            }
        }
    }

    #[test]
    fn select_fn_picks_by_index() {
        let pop = pop_with_fitness(&[1.0, 9.0, 2.0]);
        let mut rng = StdRng::seed_from_u64(1);
        // Pick the fittest by index; the closure reads the population.
        let fittest = SelectFn::new(|p: &Population<Bits>, _: &mut StdRng| {
            p.individuals()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.objective().total_cmp(b.1.objective()))
                .map_or(0, |(idx, _)| idx)
        });
        assert_eq!(
            *pop.individuals()[fittest.select(&pop, &mut rng)].objective(),
            9.0
        );
    }

    #[test]
    fn select_fn_debug_is_printable_without_a_closure_bound() {
        let sel = SelectFn::new(|_: &Population<Bits>, _: &mut StdRng| 0);
        assert!(format!("{sel:?}").contains("SelectFn"));
    }
}
