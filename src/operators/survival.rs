//! Survival operators: decide how the next generation is formed.
//!
//! Every survival implements [`Survival`], so the replacement policy is a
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
//! - [`ParetoSurvival`](crate::multiobjective::ParetoSurvival): vector
//!   replacement that preserves the Pareto front of parents and offspring.
//!
//! # Design notes
//!
//! Survival is the only operator that sees a whole generation at once:
//! selection picks parents, crossover and mutation make children, and
//! survival decides which individuals reach the next population. Like the
//! other operators it is a stateless value; the engine asks
//! [`Survival::offspring_quota`] how many children to breed and then calls
//! [`Survival::survive`] to assemble the next population. Custom policies
//! are just implementations of [`Survival`] for the objective type they
//! target.

use rand::Rng;

use crate::genome::Genome;
use crate::individual::{Individual, Population};

/// Decides how the next generation is formed from the current population
/// and this generation's offspring.
///
/// The RNG type `R` is a trait parameter (not a generic method), which
/// keeps the trait object-safe. Like [`Migrator`](crate::Migrator), the
/// trait requires `Send + Sync`, so the engine stores survival as
/// `Box<dyn Survival<G, R, O> + Send + Sync>` and it can back island and
/// parallel engines.
///
/// The objective type `O` defaults to `f64` (the scalar case). The scalar
/// built-in [`FitnessSurvival`] implements `Survival<G, R, f64>`; the
/// vector built-in
/// [`ParetoSurvival`](crate::multiobjective::ParetoSurvival) implements
/// `Survival<G, R, Vec<f64>>`.
pub trait Survival<G: Genome, R: Rng, O = f64>: std::fmt::Debug + Send + Sync {
    /// Number of offspring slots to breed this generation. The remaining
    /// `size - offspring_quota(size)` individuals are carried over from the
    /// parents unchanged.
    ///
    /// The default breeds a full generation, which suits survival that pools
    /// parents and offspring (as
    /// [`ParetoSurvival`](crate::multiobjective::ParetoSurvival) does).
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

impl<G: Genome, R: Rng> Survival<G, R, f64> for FitnessSurvival {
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
        // `offspring_quota` is a `Survival` trait method and its arguments do
        // not pin the genome/RNG types, so the call is fully qualified. The
        // quota only depends on the elite count and the population size.
        let quota = |elite: usize, size: usize| -> usize {
            <FitnessSurvival as Survival<Bits, StdRng>>::offspring_quota(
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
}
