//! Adaptive operator probabilities driven by population diversity.
//!
//! A genetic algorithm that mixes too little mutation stagnates in a local
//! optimum; one that mixes too much never converges. Measuring how *diverse*
//! the population is — the mean [Hamming distance](https://en.wikipedia.org/wiki/Hamming_distance)
//! between its genomes — gives a cheap signal for steering the crossover and
//! mutation rates while the run is in flight.
//!
//! [`average_hamming_distance`] measures that diversity (a fraction in
//! `[0, 1]`); [`AdaptiveRates`] applies the adaptation rule: when diversity
//! collapses it trades crossover for mutation (to re-inject variety), and when
//! diversity is high it does the opposite (to converge).
//!
//! # Example
//!
//! ```
//! use talgene::converge::{AdaptiveRates, average_hamming_distance};
//! use talgene::prelude::*;
//!
//! // Two maximally different bitsets -> diversity 1.0.
//! let pop = Population::new(vec![
//!     Individual::new(Bits::from_bools(&[true, true, true, true]), 1.0),
//!     Individual::new(Bits::from_bools(&[false, false, false, false]), 0.0),
//! ]);
//! let diversity = average_hamming_distance(&pop).unwrap();
//! assert!((diversity - 1.0).abs() < 1e-12);
//!
//! // High diversity pushes crossover up and mutation down.
//! let mut rates = AdaptiveRates::new(0.9, 0.2);
//! rates.adapt(diversity);
//! assert!(rates.crossover_rate() > 0.9);
//! assert!(rates.mutation_rate() < 0.2);
//! ```
//!
//! # Driving a run
//!
//! Adapt between generations with the [`Evolver`](crate::Evolver) iterator and
//! the rate setters [`set_crossover_rate`](crate::Evolver::set_crossover_rate)
//! / [`set_mutation_rate`](crate::Evolver::set_mutation_rate):
//!
//! ```
//! use talgene::converge::{AdaptiveRates, average_hamming_distance};
//! use talgene::prelude::*;
//! use rand::rngs::StdRng;
//! use rand::SeedableRng;
//!
//! let fitness = |g: &Bits| g.count_ones() as f64;
//! let mut ev = Evolver::random(32, |rng| Bits::random(12, rng), fitness, StdRng::seed_from_u64(2))
//!     .select(Tournament::new(3))
//!     .cross(SinglePoint)
//!     .mutate(BitFlip)
//!     .crossover_rate(0.9)
//!     .mutation_rate(0.2)
//!     .max_generations(60);
//!
//! let mut rates = AdaptiveRates::new(0.9, 0.2);
//! // `ev.next()` borrows the evolver only for the duration of each call, so
//! // the rates can be updated between generations (a `for .. in &mut ev`
//! // loop would hold the borrow for the whole iteration).
//! while let Some(generation) = ev.next() {
//!     if let Some(diversity) = average_hamming_distance(generation.population()) {
//!         rates.adapt(diversity);
//!         ev.set_crossover_rate(rates.crossover_rate());
//!         ev.set_mutation_rate(rates.mutation_rate());
//!     }
//! }
//! assert!(ev.population().best_fitness() >= 6.0);
//! ```

use crate::genome::{Genome, Seq};
use crate::individual::{Individual, Population};

/// Mean normalised Hamming distance across a population's genomes.
///
/// The result is the fraction of differing gene positions summed over all
/// unordered pairs of individuals, divided by the number of positions each
/// pair shares — a diversity score in `[0, 1]`. `0.0` means every genome is
/// identical; `1.0` means every pair differs at every position.
///
/// Requires every genome to be a [`Seq`] of the **same length** (genes only
/// need [`PartialEq`] to be compared). Returns `None` when the population
/// holds fewer than two individuals, has empty genomes, or mixes genome
/// lengths.
///
/// Cost is `O(n² · len)` in the number of individuals; fine for the
/// population sizes GAs normally run.
///
/// ```
/// use talgene::converge::average_hamming_distance;
/// use talgene::prelude::*;
///
/// let pop = Population::new(vec![
///     Individual::new(Bits::from_bools(&[true, false, true, false]), 1.0),
///     Individual::new(Bits::from_bools(&[true, false, false, false]), 1.0),
///     Individual::new(Bits::from_bools(&[true, false, true, false]), 1.0),
/// ]);
/// // Pairs: (0,1) differ at 1 position, (0,2) and (1,2) ... (0,2) identical,
/// // (1,2) differ at 1. Total differences = 2 over 3 pairs * 4 positions.
/// let d = average_hamming_distance(&pop).unwrap();
/// assert!((d - 2.0 / 12.0).abs() < 1e-12);
/// ```
// Population sizes and gene counts are far below 2^53, so the usize -> f64
// casts are exact for every realistic input.
#[allow(clippy::cast_precision_loss)]
pub fn average_hamming_distance<G>(population: &Population<G>) -> Option<f64>
where
    G: Genome + Seq,
    <G as Seq>::Gene: PartialEq,
{
    let genomes: Vec<&G> = population.iter().map(Individual::genome).collect();
    let n = genomes.len();
    if n < 2 {
        return None;
    }
    let len = genomes[0].genes().len();
    // Hamming distance is only defined between equal-length sequences.
    if len == 0 || !genomes.iter().all(|g| g.genes().len() == len) {
        return None;
    }

    let mut differences = 0usize;
    for (i, a) in genomes.iter().enumerate() {
        let a = a.genes();
        for b in &genomes[i + 1..] {
            differences += a.iter().zip(b.genes()).filter(|&(x, y)| x != y).count();
        }
    }

    let pairs = n * (n - 1) / 2;
    Some(differences as f64 / (pairs * len) as f64)
}

/// Crossover and mutation probabilities that adapt to population diversity.
///
/// The adaptation rule (following the classic island-model GA literature):
///
/// - diversity below `low` (the population is converging) → crossover `×0.9`,
///   mutation `×1.1` (re-inject variety);
/// - diversity above `high` (the population is too scattered) → crossover
///   `×1.1`, mutation `×0.9` (settle down);
/// - in between, the rates are left untouched.
///
/// Rates are clamped back into `[0, 1]` after every update.
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveRates {
    crossover_rate: f64,
    mutation_rate: f64,
    low: f64,
    high: f64,
}

impl AdaptiveRates {
    /// Diversity below which mutation is boosted and crossover reduced.
    pub const DEFAULT_LOW_DIVERSITY: f64 = 0.1;
    /// Diversity above which crossover is boosted and mutation reduced.
    pub const DEFAULT_HIGH_DIVERSITY: f64 = 0.8;

    /// Rates with the default diversity thresholds
    /// ([`DEFAULT_LOW_DIVERSITY`](Self::DEFAULT_LOW_DIVERSITY) /
    /// [`DEFAULT_HIGH_DIVERSITY`](Self::DEFAULT_HIGH_DIVERSITY)).
    ///
    /// # Panics
    ///
    /// Panics unless both rates are finite and within `[0, 1]`.
    #[must_use]
    pub fn new(crossover_rate: f64, mutation_rate: f64) -> Self {
        Self::with_thresholds(
            crossover_rate,
            mutation_rate,
            Self::DEFAULT_LOW_DIVERSITY,
            Self::DEFAULT_HIGH_DIVERSITY,
        )
    }

    /// Rates with custom diversity thresholds.
    ///
    /// # Panics
    ///
    /// Panics unless both rates are finite and within `[0, 1]`, both
    /// thresholds are within `[0, 1]`, and `low < high`.
    #[must_use]
    pub fn with_thresholds(crossover_rate: f64, mutation_rate: f64, low: f64, high: f64) -> Self {
        assert!(
            crossover_rate.is_finite()
                && mutation_rate.is_finite()
                && (0.0..=1.0).contains(&crossover_rate)
                && (0.0..=1.0).contains(&mutation_rate),
            "rates must be within [0, 1]"
        );
        assert!(
            low.is_finite()
                && high.is_finite()
                && (0.0..=1.0).contains(&low)
                && (0.0..=1.0).contains(&high)
                && low < high,
            "diversity thresholds must satisfy 0 <= low < high <= 1"
        );
        Self {
            crossover_rate,
            mutation_rate,
            low,
            high,
        }
    }

    /// The current crossover probability.
    #[must_use]
    pub const fn crossover_rate(&self) -> f64 {
        self.crossover_rate
    }

    /// The current mutation probability.
    #[must_use]
    pub const fn mutation_rate(&self) -> f64 {
        self.mutation_rate
    }

    /// The current rates as `(crossover, mutation)`.
    #[must_use]
    pub const fn rates(&self) -> (f64, f64) {
        (self.crossover_rate, self.mutation_rate)
    }

    /// Adapt the rates to an observed diversity score (see the
    /// [module docs](self) for the rule). Diversity is typically the output of
    /// [`average_hamming_distance`].
    pub fn adapt(&mut self, diversity: f64) {
        if diversity < self.low {
            self.crossover_rate *= 0.9;
            self.mutation_rate *= 1.1;
        } else if diversity > self.high {
            self.crossover_rate *= 1.1;
            self.mutation_rate *= 0.9;
        }
        self.crossover_rate = self.crossover_rate.clamp(0.0, 1.0);
        self.mutation_rate = self.mutation_rate.clamp(0.0, 1.0);
    }
}

#[cfg(test)]
mod tests {
    // Diversity scores and rate arithmetic use exactly representable values in
    // these tests, so strict float comparison is intentional.
    #![allow(clippy::float_cmp, clippy::cast_precision_loss)]

    use super::*;
    use crate::encoding::{Bits, Floats};
    use crate::individual::Individual;

    fn bits_pop(rows: &[&[bool]]) -> Population<Bits> {
        Population::new(
            rows.iter()
                .enumerate()
                .map(|(i, row)| Individual::new(Bits::from_bools(row), i as f64))
                .collect(),
        )
    }

    #[test]
    fn identical_genomes_have_zero_diversity() {
        let pop = bits_pop(&[&[true, false, true], &[true, false, true]]);
        assert_eq!(average_hamming_distance(&pop), Some(0.0));
    }

    #[test]
    fn opposite_genomes_have_unit_diversity() {
        let pop = bits_pop(&[&[true, true, true, true], &[false, false, false, false]]);
        assert_eq!(average_hamming_distance(&pop), Some(1.0));
    }

    #[test]
    fn mixed_population_averages_over_pairs() {
        // Pair (0,1): differ at index 2 -> 1 diff.
        // Pair (0,2): differ at index 3 -> 1 diff.
        // Pair (1,2): differ at indices 2,3 -> 2 diffs.
        // Total 4 diffs over 3 pairs * 4 positions = 12 comparisons.
        let pop = bits_pop(&[
            &[true, true, true, true],
            &[true, true, false, true],
            &[true, true, true, false],
        ]);
        let d = average_hamming_distance(&pop).unwrap();
        assert!((d - 4.0 / 12.0).abs() < 1e-12);
    }

    #[test]
    fn single_individual_has_no_diversity() {
        let pop = bits_pop(&[&[true, false]]);
        assert_eq!(average_hamming_distance(&pop), None);
    }

    #[test]
    fn mismatched_lengths_are_rejected() {
        let pop = Population::new(vec![
            Individual::new(Bits::from_bools(&[true, false]), 0.0),
            Individual::new(Bits::from_bools(&[true, false, true]), 1.0),
        ]);
        assert_eq!(average_hamming_distance(&pop), None);
    }

    #[test]
    fn empty_genomes_are_rejected() {
        let pop = bits_pop(&[&[], &[]]);
        assert_eq!(average_hamming_distance(&pop), None);
    }

    #[test]
    fn works_over_non_boolean_genes() {
        let pop = Population::new(vec![
            Individual::new(Floats::new(vec![1.0, 2.0, 3.0]), 0.0),
            Individual::new(Floats::new(vec![1.0, 0.0, 3.0]), 1.0),
        ]);
        // Differ at exactly one of three positions.
        let d = average_hamming_distance(&pop).unwrap();
        assert!((d - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "rates must be within [0, 1]")]
    fn out_of_range_rate_panics() {
        let _ = AdaptiveRates::new(1.5, 0.2);
    }

    #[test]
    #[should_panic(expected = "low < high")]
    fn inverted_thresholds_panic() {
        let _ = AdaptiveRates::with_thresholds(0.9, 0.2, 0.8, 0.1);
    }

    #[test]
    fn low_diversity_boosts_mutation() {
        let mut rates = AdaptiveRates::new(0.9, 0.2);
        rates.adapt(0.05); // below the low threshold
        assert!(rates.crossover_rate() < 0.9);
        assert!(rates.mutation_rate() > 0.2);
    }

    #[test]
    fn high_diversity_boosts_crossover() {
        let mut rates = AdaptiveRates::new(0.9, 0.2);
        rates.adapt(0.95); // above the high threshold
        assert!(rates.crossover_rate() > 0.9);
        assert!(rates.mutation_rate() < 0.2);
    }

    #[test]
    fn mid_diversity_leaves_rates_alone() {
        let mut rates = AdaptiveRates::new(0.9, 0.2);
        rates.adapt(0.5); // between the thresholds
        assert_eq!(rates.crossover_rate(), 0.9);
        assert_eq!(rates.mutation_rate(), 0.2);
    }

    #[test]
    fn adapt_clamps_to_the_unit_interval() {
        // Boosting an already-maximal crossover must clamp at 1.0, not exceed
        // it. (The multiplicative rule uses factors > 0, so a rate can only
        // ever overshoot the upper bound.)
        let mut rates = AdaptiveRates::new(1.0, 0.5);
        rates.adapt(0.95); // high diversity: crossover up, mutation down
        assert_eq!(rates.crossover_rate(), 1.0);
        assert!(rates.mutation_rate() < 0.5);
    }

    #[test]
    fn rates_returns_both() {
        let rates = AdaptiveRates::new(0.7, 0.3);
        assert_eq!(rates.rates(), (0.7, 0.3));
    }
}
