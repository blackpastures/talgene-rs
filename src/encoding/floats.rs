//! Floating-point encoding for continuous domains.

use rand::Rng;

use crate::genome::{Genome, Seq};

/// A sequence of `f64` genes for continuous (real-coded) optimization.
///
/// Bounds are *not* stored: [`Self::random_range`] seeds genes inside
/// `[lo, hi)`, but operators such as
/// [`Gaussian`](crate::operators::Gaussian) mutation may push genes outside
/// any domain. Handle out-of-domain values in the fitness function (penalty
/// method) or clamp them explicitly — see the `scalarize` module.
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let mut rng = StdRng::seed_from_u64(1);
/// let x = Floats::random_range(-1.0, 1.0, 3, &mut rng);
/// assert_eq!(x.len(), 3);
/// assert!(x.genes().iter().all(|&g| (-1.0..1.0).contains(&g)));
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Floats(Vec<f64>);

impl Floats {
    /// A float genome from an explicit gene sequence.
    #[must_use]
    pub fn new(genes: Vec<f64>) -> Self {
        Self(genes)
    }

    /// `n` genes drawn uniformly from `[lo, hi)`.
    ///
    /// # Panics
    ///
    /// Panics if `lo >= hi` (the empty range has no draw).
    pub fn random_range(lo: f64, hi: f64, n: usize, rng: &mut impl Rng) -> Self {
        assert!(lo < hi, "empty range: lo must be less than hi");
        let genes = (0..n).map(|_| rng.random_range(lo..hi)).collect();
        Self(genes)
    }

    /// `n` genes set to `0.0`.
    #[must_use]
    pub fn zeros(n: usize) -> Self {
        Self(vec![0.0; n])
    }

    /// Number of genes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the genome is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Value of gene `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    #[must_use]
    pub fn get(&self, idx: usize) -> f64 {
        self.0[idx]
    }

    /// Set gene `idx` to `value`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    pub fn set(&mut self, idx: usize, value: f64) {
        self.0[idx] = value;
    }

    /// Clamp every gene into `[lo, hi]`, in place.
    ///
    /// # Panics
    ///
    /// Panics if `lo > hi` (no value can lie in the inverted range).
    pub fn clamp_to(&mut self, lo: f64, hi: f64) {
        assert!(lo <= hi, "invalid range: lo must be <= hi");
        for g in &mut self.0 {
            *g = g.clamp(lo, hi);
        }
    }
}

impl Genome for Floats {}

impl Seq for Floats {
    type Gene = f64;

    fn genes(&self) -> &[Self::Gene] {
        &self.0
    }

    fn from_genes(genes: Vec<Self::Gene>) -> Self {
        Self(genes)
    }
}

#[cfg(test)]
mod tests {
    // Tests use exactly representable values, so strict float comparison
    // is intentional.
    #![allow(clippy::float_cmp)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;

    #[test]
    fn zeros_and_len() {
        let f = Floats::zeros(4);
        assert_eq!(f.len(), 4);
        assert!(!f.is_empty());
        assert_eq!(f.genes(), &[0.0; 4]);
    }

    #[test]
    fn random_range_stays_in_bounds() {
        let mut rng = StdRng::seed_from_u64(3);
        let f = Floats::random_range(-2.5, 7.5, 200, &mut rng);
        assert_eq!(f.len(), 200);
        assert!(f.genes().iter().all(|&g| (-2.5..7.5).contains(&g)));
    }

    #[test]
    fn random_range_is_seeded() {
        let mut a = StdRng::seed_from_u64(9);
        let mut b = StdRng::seed_from_u64(9);
        assert_eq!(
            Floats::random_range(0.0, 1.0, 32, &mut a),
            Floats::random_range(0.0, 1.0, 32, &mut b)
        );
    }

    #[test]
    fn get_set_and_clamp() {
        let mut f = Floats::new(vec![-1.0, 0.5, 100.0]);
        assert_eq!(f.get(1), 0.5);
        f.set(0, 0.25);
        assert_eq!(f.get(0), 0.25);
        f.clamp_to(0.0, 1.0);
        assert_eq!(f.genes(), &[0.25, 0.5, 1.0]);
    }

    #[test]
    #[should_panic(expected = "lo must be less than hi")]
    fn random_range_inverted_panics() {
        let mut rng = StdRng::seed_from_u64(1);
        let _ = Floats::random_range(1.0, 1.0, 4, &mut rng);
    }

    #[test]
    #[should_panic(expected = "lo must be <= hi")]
    fn clamp_to_inverted_panics() {
        let mut f = Floats::zeros(2);
        f.clamp_to(1.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn get_out_of_bounds_panics() {
        let f = Floats::zeros(2);
        let _ = f.get(2);
    }

    #[test]
    fn seq_roundtrip() {
        let f = Floats::new(vec![1.5, -2.5]);
        assert_eq!(Floats::from_genes(Seq::genes(&f).to_vec()), f);
    }
}
