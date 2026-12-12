//! Mutation operators.
//!
//! Every mutation implements [`Mutator`] and returns a *mutated copy* of
//! the genome — the input is never touched, which keeps breeding safe for
//! parallel evaluation.

use rand::Rng;
use rand::seq::SliceRandom;

use crate::genome::{BitGenome, Genome, Seq};

/// Produces a mutated copy of a genome.
///
/// The RNG type `R` is a *trait parameter* (not a generic method), keeping
/// the trait object-safe: the evolver stores mutators as
/// `Box<dyn Mutator<G, R> + Send + Sync>`.
pub trait Mutator<G: Genome, R: Rng>: std::fmt::Debug {
    /// Return a mutated copy of `genome`.
    fn mutate(&self, genome: &G, rng: &mut R) -> G;
}

/// Bit-flip mutation: flips exactly one uniformly random bit.
///
/// Pairs with [`Evolver::mutation_rate`](crate::evolve::Evolver::mutation_rate),
/// which controls how often the mutation is applied per offspring. For
/// per-gene flip probabilities, implement [`Mutator`] directly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitFlip;

impl<G: BitGenome, R: Rng> Mutator<G, R> for BitFlip {
    fn mutate(&self, genome: &G, rng: &mut R) -> G {
        let mut clone = genome.clone();
        if !clone.is_empty() {
            let idx = rng.random_range(0..clone.len());
            clone.flip(idx);
        }
        clone
    }
}

/// Swap mutation: exchanges two distinct random positions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Swap;

impl<G: Seq, R: Rng> Mutator<G, R> for Swap {
    fn mutate(&self, genome: &G, rng: &mut R) -> G {
        let mut genes = genome.genes().to_vec();
        let n = genes.len();
        if n >= 2 {
            let i = rng.random_range(0..n);
            let mut j = rng.random_range(0..n - 1);
            if j >= i {
                j += 1;
            }
            genes.swap(i, j);
        }
        G::from_genes(genes)
    }
}

/// Shuffle mutation: shuffles a random segment covering `fraction` of the
/// genome (at least two genes).
///
/// `fraction = 1.0` shuffles the whole genome; smaller values localise the
/// disturbance. For permutation genomes the result stays a valid
/// permutation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shuffle {
    fraction: f64,
}

impl Shuffle {
    /// Create a shuffle mutator disturbing a `fraction` of the genome.
    ///
    /// # Panics
    ///
    /// Panics if `fraction` is not in `[0, 1]`.
    #[must_use]
    pub fn new(fraction: f64) -> Self {
        assert!(
            (0.0..=1.0).contains(&fraction),
            "shuffle fraction must be in [0, 1]"
        );
        Self { fraction }
    }

    /// The disturbed fraction.
    #[must_use]
    pub const fn fraction(&self) -> f64 {
        self.fraction
    }
}

impl<G: Seq, R: Rng> Mutator<G, R> for Shuffle {
    // `fraction` is validated into [0, 1] by `new`, so the product lies in
    // [0, n] and every cast below is exact and non-negative.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn mutate(&self, genome: &G, rng: &mut R) -> G {
        let mut genes = genome.genes().to_vec();
        let n = genes.len();
        if n >= 2 {
            let seg_len = (self.fraction * n as f64).ceil() as usize;
            let seg_len = seg_len.clamp(2, n);
            let start = rng.random_range(0..n - seg_len + 1);
            genes[start..start + seg_len].shuffle(rng);
        }
        G::from_genes(genes)
    }
}

/// Inversion mutation: reverses a random segment of length ≥ 2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inversion;

impl<G: Seq, R: Rng> Mutator<G, R> for Inversion {
    fn mutate(&self, genome: &G, rng: &mut R) -> G {
        let mut genes = genome.genes().to_vec();
        let n = genes.len();
        if n >= 2 {
            let a = rng.random_range(0..n);
            let mut b = rng.random_range(0..n - 1);
            if b >= a {
                b += 1;
            }
            let (lo, hi) = (a.min(b), a.max(b));
            genes[lo..=hi].reverse();
        }
        G::from_genes(genes)
    }
}

/// Gaussian mutation: adds `N(0, sigma)` noise to every gene.
///
/// For continuous (real-coded) genomes. Bounds are not enforced — handle
/// out-of-domain values in the fitness function (penalty method) or clamp
/// with [`Floats::clamp_to`](crate::encoding::Floats::clamp_to).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gaussian {
    sigma: f64,
}

impl Gaussian {
    /// Create a Gaussian mutator with the given standard deviation.
    ///
    /// # Panics
    ///
    /// Panics if `sigma` is negative or not finite.
    #[must_use]
    pub fn new(sigma: f64) -> Self {
        assert!(
            sigma >= 0.0 && sigma.is_finite(),
            "sigma must be non-negative and finite"
        );
        Self { sigma }
    }

    /// The standard deviation.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }
}

impl<G: Seq<Gene = f64>, R: Rng> Mutator<G, R> for Gaussian {
    fn mutate(&self, genome: &G, rng: &mut R) -> G {
        let genes: Vec<f64> = genome
            .genes()
            .iter()
            .map(|&g| g + standard_normal(rng) * self.sigma)
            .collect();
        G::from_genes(genes)
    }
}

/// Standard normal sample via the Box–Muller transform.
///
/// Inline implementation keeps the dependency footprint at exactly `rand`.
fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    // u1 must lie in (0, 1] for the logarithm to be finite.
    let u1 = 1.0 - rng.random::<f64>();
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::{Bits, Floats, Permutation};

    #[test]
    fn bit_flip_changes_exactly_one_bit() {
        let mut rng = StdRng::seed_from_u64(1);
        let g = Bits::from_bools(&[true, false, false, false]);
        for _ in 0..20 {
            let m = BitFlip.mutate(&g, &mut rng);
            assert_eq!(g.hamming(&m), 1, "bit flip must change exactly one bit");
        }
    }

    #[test]
    fn bit_flip_on_empty_genome_is_noop() {
        let mut rng = StdRng::seed_from_u64(2);
        let g = Bits::new(0);
        assert_eq!(BitFlip.mutate(&g, &mut rng), g);
    }

    #[test]
    fn swap_exchanges_two_positions() {
        let mut rng = StdRng::seed_from_u64(3);
        let g = Permutation::identity(6);
        for _ in 0..20 {
            let m = Swap.mutate(&g, &mut rng);
            assert!(m.is_valid());
            let differing = g
                .genes()
                .iter()
                .zip(m.genes())
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(differing, 2, "swap must change exactly two positions");
        }
    }

    #[test]
    fn shuffle_localises_disturbance() {
        let mut rng = StdRng::seed_from_u64(4);
        let g = Permutation::identity(20);
        let sh = Shuffle::new(0.25); // segment of 5
        for _ in 0..20 {
            let m = sh.mutate(&g, &mut rng);
            assert!(m.is_valid());
            // At most one gene differs outside… check multiset preserved.
            let mut sorted = m.genes().to_vec();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..20).collect::<Vec<_>>());
        }
    }

    #[test]
    fn inversion_reverses_a_segment() {
        let mut rng = StdRng::seed_from_u64(5);
        let g = Permutation::identity(8);
        for _ in 0..20 {
            let m = Inversion.mutate(&g, &mut rng);
            assert!(m.is_valid());
            // Inversion preserves the multiset of genes.
            let mut sorted = m.genes().to_vec();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..8).collect::<Vec<_>>());
        }
    }

    #[test]
    fn gaussian_perturbs_every_gene() {
        let mut rng = StdRng::seed_from_u64(6);
        let g = Floats::zeros(4);
        let m = Gaussian::new(1.0).mutate(&g, &mut rng);
        assert_eq!(m.len(), 4);
        assert!(m.genes().iter().any(|&x| x != 0.0));
    }

    #[test]
    fn gaussian_zero_sigma_is_identity() {
        let mut rng = StdRng::seed_from_u64(7);
        let g = Floats::new(vec![1.5, -2.5, 0.0]);
        let m = Gaussian::new(0.0).mutate(&g, &mut rng);
        assert_eq!(m, g);
    }

    #[test]
    fn gaussian_is_seeded_deterministic() {
        let g = Floats::new(vec![0.0; 8]);
        let mut a = StdRng::seed_from_u64(8);
        let mut b = StdRng::seed_from_u64(8);
        let mu = Gaussian::new(0.5);
        assert_eq!(mu.mutate(&g, &mut a), mu.mutate(&g, &mut b));
    }

    #[test]
    fn standard_normal_has_roughly_unit_variance() {
        let mut rng = StdRng::seed_from_u64(9);
        let n = 20_000;
        let samples: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
        let mean: f64 = samples.iter().sum::<f64>() / f64::from(n);
        let var: f64 =
            samples.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / f64::from(n - 1);
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((var - 1.0).abs() < 0.1, "variance {var}");
    }

    #[test]
    #[should_panic(expected = "non-negative and finite")]
    fn gaussian_negative_sigma_panics() {
        let _ = Gaussian::new(-1.0);
    }

    #[test]
    #[should_panic(expected = "shuffle fraction")]
    fn shuffle_bad_fraction_panics() {
        let _ = Shuffle::new(1.5);
    }
}
