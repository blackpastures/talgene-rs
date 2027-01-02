//! Mutation operators.
//!
//! Every mutation implements [`Mutate`] and returns a mutated copy of
//! the genome; the input is never touched, which keeps breeding safe for
//! parallel evaluation.
//!
//! # Example
//!
//! ```
//! use talgene::prelude::*;
//!
//! let mut rng = StdRng::seed_from_u64(0);
//! let genome = Bits::from_bools(&[false, false, false, false]);
//! let mutant = BitFlip.mutate(&genome, &mut rng);
//!
//! // BitFlip flips exactly one bit.
//! assert_eq!(mutant.count_ones(), 1);
//! ```

use rand::Rng;
use rand::seq::SliceRandom;

use super::real::validate_bounds;
use crate::genome::{BitGenome, Genome, Repairable, Seq};

/// Produces a mutated copy of a genome.
///
/// The RNG type `R` is a trait parameter (not a generic method), keeping
/// the trait object-safe: the evolver stores mutators as
/// `Box<dyn Mutate<G, R> + Send + Sync>`.
pub trait Mutate<G: Genome, R: Rng>: std::fmt::Debug {
    /// Return a mutated copy of `genome`.
    fn mutate(&self, genome: &G, rng: &mut R) -> G;
}

/// A [`Mutate`] operator backed by a closure.
///
/// [`MutateFn::new`] adapts any closure that is `Send + Sync` into a
/// mutator: the closure receives the genome and the run's RNG and
/// returns the mutated copy, so it may implement any perturbation the
/// caller can write as a function. The closure carries no `Debug` bound
/// (closures implement neither `Debug` nor most other traits), so
/// [`Debug`](std::fmt::Debug) prints a fixed label instead.
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// // Flip the first bit, always.
/// let flip_first = MutateFn::new(|g: &Bits, _: &mut StdRng| {
///     let mut clone = g.clone();
///     if !clone.is_empty() {
///         clone.flip(0);
///     }
///     clone
/// });
/// let mut rng = StdRng::seed_from_u64(0);
/// let g = Bits::from_bools(&[false, false, true]);
/// let mutated = flip_first.mutate(&g, &mut rng);
/// assert_eq!(mutated, Bits::from_bools(&[true, false, true]));
/// ```
pub struct MutateFn<F> {
    f: F,
}

impl<F> MutateFn<F> {
    /// Wrap `f` as a mutation operator.
    #[must_use]
    pub fn new(f: F) -> Self {
        Self { f }
    }
}

impl<F, G, R> Mutate<G, R> for MutateFn<F>
where
    G: Genome,
    R: Rng,
    F: Fn(&G, &mut R) -> G + Send + Sync,
{
    fn mutate(&self, genome: &G, rng: &mut R) -> G {
        (self.f)(genome, rng)
    }
}

// Manual impl: the derive would add an `F: Debug` bound that closures
// never satisfy (the `RepairFn` lesson).
impl<F> std::fmt::Debug for MutateFn<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MutateFn(<closure>)")
    }
}

/// Bit-flip mutation: flips exactly one uniformly random bit.
///
/// Pairs with [`Evolver::mutation_rate`](crate::engine::Evolver::mutation_rate),
/// which controls how often the mutation is applied per offspring. For
/// per-gene flip probabilities, implement [`Mutate`] directly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitFlip;

impl<G: BitGenome, R: Rng> Mutate<G, R> for BitFlip {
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

impl<G: Seq, R: Rng> Mutate<G, R> for Swap {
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

impl<G: Seq, R: Rng> Mutate<G, R> for Shuffle {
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

impl<G: Seq, R: Rng> Mutate<G, R> for Inversion {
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
/// For continuous (real-coded) genomes. Bounds are not enforced; handle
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

impl<G: Seq<Gene = f64>, R: Rng> Mutate<G, R> for Gaussian {
    fn mutate(&self, genome: &G, rng: &mut R) -> G {
        let genes: Vec<f64> = genome
            .genes()
            .iter()
            .map(|&g| g + standard_normal(rng) * self.sigma)
            .collect();
        G::from_genes(genes)
    }
}

/// Polynomial mutation for real-coded genomes.
///
/// Perturbs one uniformly chosen gene per call: the new value is
/// drawn from the polynomial probability distribution of index `eta`
/// around the current value (larger `eta` means smaller, more local
/// perturbations) and clamped into the scalar bounds. The perturbation
/// depends only on the draw, not on where the gene sits inside the
/// bounds. All genes are clamped into the bounds up front, so
/// out-of-domain input still yields a valid perturbation, and a result
/// that is entirely within the bounds, rather than leaving
/// out-of-range genes silently unchanged.
///
/// Following Deb's polynomial mutation (K. Deb, *Multi-Objective
/// Optimization using Evolutionary Algorithms*, Wiley, 2001), the
/// perturbation for a draw `u ∈ [0, 1]` and distribution index
/// `η = eta` is
///
/// ```text
/// δ = (2u)^(1/(η+1)) − 1            if u ≤ 0.5
/// δ = 1 − (2(1 − u))^(1/(η+1))      otherwise
/// ```
///
/// applied as `x + δ·(upper − lower)` and then clamped.
///
/// Bounds are scalar in this version; for per-gene bounds, wrap the
/// operator or clamp with
/// [`Floats::clamp_to`](crate::encoding::Floats::clamp_to).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Polynomial {
    eta: f64,
    lower: f64,
    upper: f64,
}

impl Polynomial {
    /// Create a polynomial mutator with distribution index `eta`.
    ///
    /// # Panics
    ///
    /// Panics if the bounds are not finite with `lower < upper`, or if
    /// `eta` is not positive and finite.
    #[must_use]
    pub const fn new(lower: f64, upper: f64, eta: f64) -> Self {
        validate_bounds(lower, upper);
        assert!(
            eta > 0.0 && eta.is_finite(),
            "eta must be positive and finite"
        );
        Self { eta, lower, upper }
    }

    /// The distribution index.
    #[must_use]
    pub const fn eta(&self) -> f64 {
        self.eta
    }

    /// The scalar bounds `(lower, upper)`.
    #[must_use]
    pub const fn bounds(&self) -> (f64, f64) {
        (self.lower, self.upper)
    }
}

impl<G: Seq<Gene = f64>, R: Rng> Mutate<G, R> for Polynomial {
    fn mutate(&self, genome: &G, rng: &mut R) -> G {
        let mut genes = genome.genes().to_vec();
        if genes.is_empty() {
            return G::from_genes(genes);
        }
        let idx = rng.random_range(0..genes.len());
        // Clamp every gene into the bounds so the result is entirely
        // within the bounds even when the input is out of domain.
        for g in &mut genes {
            *g = g.clamp(self.lower, self.upper);
        }
        // Deb's polynomial perturbation: position-independent, fixed
        // solely by the draw `u` and the distribution index `eta`.
        let span = self.upper - self.lower;
        let m_power = 1.0 / (self.eta + 1.0);
        let u = rng.random::<f64>();
        let delta = if u <= 0.5 {
            (2.0 * u).powf(m_power) - 1.0
        } else {
            1.0 - (2.0 * (1.0 - u)).powf(m_power)
        };
        let new = genes[idx] + delta * span;
        genes[idx] = new.clamp(self.lower, self.upper);
        G::from_genes(genes)
    }
}

/// Random-gene redraw: replaces one uniformly chosen gene with a freshly
/// drawn random value.
///
/// Requires the [`Repairable`] capability so the encoding knows what a
/// "random gene" is and can restore its invariants: [`Bits`](crate::Bits)
/// and [`Permutation`](crate::Permutation) implement it out of the box.
/// For genomes with structural invariants, the offspring is rebuilt
/// and [`Repairable::repair`] restores its invariants, so the result
/// is always valid. On a permutation the redrawn value
/// necessarily duplicates an existing gene, so repair relocates that gene
/// too: the child differs from the parent at most at the two affected
/// positions (and not at all when repair restores the original).
///
/// Like every mutator here, [`Redraw`] carries no probability of its own;
/// pair it with [`Evolver::mutation_rate`](crate::engine::Evolver::mutation_rate).
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let mut rng = StdRng::seed_from_u64(7);
/// let genome = Bits::random(16, &mut rng);
/// let child = Redraw.mutate(&genome, &mut rng);
/// let changed = child
///     .genes()
///     .iter()
///     .zip(genome.genes())
///     .filter(|(a, b)| a != b)
///     .count();
/// assert!(changed <= 1);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Redraw;

impl<G: Repairable, R: Rng> Mutate<G, R> for Redraw {
    fn mutate(&self, genome: &G, rng: &mut R) -> G {
        let mut genes = genome.genes().to_vec();
        if !genes.is_empty() {
            let idx = rng.random_range(0..genes.len());
            genes[idx] = genome.random_gene(rng);
        }
        // Rebuild through the lenient path, then restore invariants:
        // the redrawn gene may have broken them.
        G::repair(G::from_genes(genes))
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
    // Tests use fixed seeds and exactly representable values, so strict
    // float comparisons are intentional.
    #![allow(clippy::float_cmp)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::{Bits, Floats, Permutation};
    use crate::engine::Evolver;
    use crate::individual::{Individual, Population};
    use crate::operator::{FitnessSurvival, Tournament, Uniform};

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

    #[test]
    fn polynomial_changes_at_most_one_gene() {
        let mut rng = StdRng::seed_from_u64(1);
        let mu = Polynomial::new(-1.0, 1.0, 20.0);
        let g = Floats::random_range(-1.0, 1.0, 10, &mut rng);
        let before = g.genes().to_vec();
        for _ in 0..100 {
            let m = mu.mutate(&g, &mut rng);
            assert_eq!(m.len(), 10);
            let changed = m
                .genes()
                .iter()
                .zip(&before)
                .filter(|&(&a, &b)| a != b)
                .count();
            assert!(changed <= 1, "{changed} genes changed in one call");
        }
    }

    #[test]
    fn polynomial_stays_within_bounds() {
        let mut rng = StdRng::seed_from_u64(2);
        let mu = Polynomial::new(-2.0, 2.0, 20.0);
        for _ in 0..200 {
            let g = Floats::random_range(-2.0, 2.0, 6, &mut rng);
            let m = mu.mutate(&g, &mut rng);
            assert!(m.genes().iter().all(|&x| (-2.0..=2.0).contains(&x)));
        }
    }

    #[test]
    fn polynomial_large_eta_is_local() {
        let mut rng = StdRng::seed_from_u64(3);
        let mu = Polynomial::new(0.0, 1.0, 1000.0);
        let g = Floats::random_range(0.0, 1.0, 8, &mut rng);
        let mut max_delta = 0.0_f64;
        for _ in 0..500 {
            let m = mu.mutate(&g, &mut rng);
            for (&a, &b) in m.genes().iter().zip(g.genes()) {
                max_delta = max_delta.max((a - b).abs());
            }
        }
        assert!(
            max_delta < 0.1,
            "eta=1000 should stay local, moved {max_delta}"
        );
    }

    #[test]
    fn polynomial_handles_empty_genome() {
        let mut rng = StdRng::seed_from_u64(4);
        let m = Polynomial::new(0.0, 1.0, 20.0).mutate(&Floats::new(vec![]), &mut rng);
        assert!(m.is_empty());
    }

    #[test]
    fn polynomial_clamps_out_of_bounds_genes() {
        // Clamping the whole genome up front (not just the picked
        // gene) means out-of-domain input is fully pulled into the
        // bounds rather than partially repaired.
        let mut rng = StdRng::seed_from_u64(21);
        let mu = Polynomial::new(0.0, 1.0, 20.0);
        let g = Floats::new(vec![-5.0, 0.5, 7.0]);
        for _ in 0..200 {
            let m = mu.mutate(&g, &mut rng);
            for (&x, &orig) in m.genes().iter().zip(g.genes()) {
                assert!(x.is_finite(), "mutation of {orig} produced {x}");
                assert!((0.0..=1.0).contains(&x));
            }
        }
    }

    #[test]
    fn polynomial_evolver_pulls_out_of_domain_population_into_bounds() {
        // End-to-end: a user-built population entirely outside the bounds
        // gets pulled into them. Generation 0 is the pre-breed initial
        // population (the evolver never repairs it), so the contract is
        // checked from generation 1 onward: every bred individual, and
        // therefore every evaluated genome, is finite and in bounds.
        // Survive carries no elite, so generations 1 onward consist
        // entirely of bred genomes: the default elite would otherwise
        // carry one untouched seed individual into every later
        // generation.
        let pop = Population::new(
            (0..12)
                .map(|_| Individual::new(Floats::new(vec![-9.0, -3.0, 12.0]), 0.0))
                .collect(),
        );
        let evolver = Evolver::new(
            pop,
            |g: &Floats| g.genes().iter().map(|x| -x * x).sum::<f64>(),
            StdRng::seed_from_u64(22),
        )
        .select(Tournament::new(2))
        .cross(Uniform)
        .mutate(Polynomial::new(0.0, 1.0, 20.0))
        .survive(FitnessSurvival::new(0))
        .max_generations(60);

        for generation in evolver.skip(1) {
            for ind in generation.population() {
                for &x in ind.genome().genes() {
                    assert!(
                        x.is_finite(),
                        "NaN escaped into generation {}",
                        generation.index()
                    );
                    assert!(
                        (0.0..=1.0).contains(&x),
                        "out-of-bounds gene {x} escaped into generation {}",
                        generation.index()
                    );
                }
            }
        }
    }

    #[test]
    fn polynomial_is_seeded() {
        let g = Floats::random_range(-1.0, 1.0, 8, &mut StdRng::seed_from_u64(5));
        let mut a = StdRng::seed_from_u64(6);
        let mut b = StdRng::seed_from_u64(6);
        let mu = Polynomial::new(-1.0, 1.0, 20.0);
        for _ in 0..20 {
            assert_eq!(mu.mutate(&g, &mut a), mu.mutate(&g, &mut b));
        }
    }

    #[test]
    #[should_panic(expected = "eta must be positive")]
    fn polynomial_zero_eta_panics() {
        let _ = Polynomial::new(0.0, 1.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "eta must be positive")]
    fn polynomial_negative_eta_panics() {
        let _ = Polynomial::new(0.0, 1.0, -5.0);
    }

    #[test]
    #[should_panic(expected = "bounds must be finite")]
    fn polynomial_bad_bounds_panics() {
        let _ = Polynomial::new(1.0, 1.0, 20.0);
    }

    #[test]
    fn redraw_changes_at_most_one_gene() {
        let mut rng = StdRng::seed_from_u64(11);
        let g = Bits::random(24, &mut rng);
        for _ in 0..50 {
            let m = Redraw.mutate(&g, &mut rng);
            let differing = g
                .genes()
                .iter()
                .zip(m.genes())
                .filter(|(a, b)| a != b)
                .count();
            // The redrawn gene may happen to match the old one, so the
            // bound is "at most one".
            assert!(differing <= 1, "redraw changed {differing} genes");
        }
    }

    #[test]
    fn redraw_keeps_permutations_valid() {
        // Regression: the offspring must be repaired before rebuilding,
        // or the redraw's duplicate would remain and the lenient
        // `from_genes` would silently build an invalid permutation.
        //
        // A redrawn value always collides with the gene it duplicates,
        // and repair relocates that gene to the only missing slot, so a
        // collision costs two differing positions (the redrawn one and
        // the displaced one); a redraw equal to the old gene costs none.
        let mut rng = StdRng::seed_from_u64(12);
        for _ in 0..500 {
            let g = Permutation::random(12, &mut rng);
            let m = Redraw.mutate(&g, &mut rng);
            assert!(m.is_valid(), "redraw left an invalid permutation");
            let differing = g
                .genes()
                .iter()
                .zip(m.genes())
                .filter(|(a, b)| a != b)
                .count();
            assert!(differing <= 2, "redraw changed {differing} positions");
        }
    }

    #[test]
    fn redraw_is_seeded() {
        let g = Permutation::random(16, &mut StdRng::seed_from_u64(13));
        let mut a = StdRng::seed_from_u64(14);
        let mut b = StdRng::seed_from_u64(14);
        for _ in 0..20 {
            assert_eq!(Redraw.mutate(&g, &mut a), Redraw.mutate(&g, &mut b));
        }
    }

    #[test]
    fn redraw_on_empty_genome_is_noop() {
        let mut rng = StdRng::seed_from_u64(15);
        let g = Bits::new(0);
        assert_eq!(Redraw.mutate(&g, &mut rng), g);
        let p = Permutation::identity(0);
        assert_eq!(Redraw.mutate(&p, &mut rng), p);
    }

    #[test]
    fn mutate_fn_runs_the_closure() {
        // The doctest's always-flip-the-first-bit policy.
        let flip_first = MutateFn::new(|g: &Bits, _: &mut StdRng| {
            let mut clone = g.clone();
            if !clone.is_empty() {
                clone.flip(0);
            }
            clone
        });
        let mut rng = StdRng::seed_from_u64(1);
        let g = Bits::from_bools(&[false, false, true]);
        assert_eq!(
            flip_first.mutate(&g, &mut rng),
            Bits::from_bools(&[true, false, true])
        );
        // Empty genomes pass through untouched.
        assert_eq!(flip_first.mutate(&Bits::new(0), &mut rng), Bits::new(0));
    }

    #[test]
    fn mutate_fn_debug_is_printable_without_a_closure_bound() {
        let m = MutateFn::new(|g: &Bits, _: &mut StdRng| g.clone());
        assert!(format!("{m:?}").contains("MutateFn"));
    }
}
