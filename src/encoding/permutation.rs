//! Permutation encoding for ordering problems.

use rand::Rng;
use rand::seq::SliceRandom;

use crate::genome::{Genome, Seq};

/// A permutation of `0..n`, encoded as the sequence of positions.
///
/// The canonical encoding for ordering problems: travelling salesman,
/// assignment, quadratic assignment… Order-preserving crossovers
/// ([`OrderCross`](crate::operators::OrderCross),
/// [`PartialMatched`](crate::operators::PartialMatched),
/// [`PositionBased`](crate::operators::PositionBased)) and
/// permutation-safe mutations keep offspring valid.
///
/// Validity (a permutation of `0..n` with no duplicates) is enforced with
/// [`debug_assert`]s at construction and in debug builds of tests;
/// [`Self::is_valid`] can be checked explicitly in release builds.
///
/// Note: with the `serde` feature, deserialization does *not* re-check
/// validity — run [`Self::is_valid`] on data from an untrusted source.
///
/// ```
/// use talgene::prelude::*;
///
/// let p = Permutation::identity(5);
/// assert!(p.is_valid());
/// assert_eq!(p.genes(), &[0, 1, 2, 3, 4]);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Permutation(Vec<usize>);

impl Permutation {
    /// A permutation from an explicit gene sequence.
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `genes` is not a permutation of `0..n`.
    #[must_use]
    pub fn new(genes: Vec<usize>) -> Self {
        debug_assert!(
            is_permutation(&genes),
            "genes must be a permutation of 0..n"
        );
        Self(genes)
    }

    /// The identity permutation `0, 1, …, n-1`.
    #[must_use]
    pub fn identity(n: usize) -> Self {
        Self((0..n).collect())
    }

    /// A uniformly random permutation of `0..n` (Fisher–Yates shuffle).
    pub fn random(n: usize, rng: &mut impl Rng) -> Self {
        let mut perm = Self::identity(n);
        perm.0.shuffle(rng);
        perm
    }

    /// Number of genes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the permutation is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether the genes are a valid permutation of `0..n`.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        is_permutation(&self.0)
    }
}

impl Genome for Permutation {}

impl Seq for Permutation {
    type Gene = usize;

    fn genes(&self) -> &[Self::Gene] {
        &self.0
    }

    fn from_genes(genes: Vec<Self::Gene>) -> Self {
        debug_assert!(
            is_permutation(&genes),
            "genes must be a permutation of 0..n"
        );
        Self(genes)
    }
}

fn is_permutation(genes: &[usize]) -> bool {
    let mut sorted = genes.to_vec();
    sorted.sort_unstable();
    sorted.iter().enumerate().all(|(i, &g)| g == i)
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;

    #[test]
    fn identity_and_validity() {
        let p = Permutation::identity(4);
        assert_eq!(p.len(), 4);
        assert!(!p.is_empty());
        assert!(p.is_valid());
        assert_eq!(p.genes(), &[0, 1, 2, 3]);
    }

    #[test]
    #[should_panic(expected = "permutation of 0..n")]
    fn new_rejects_duplicates_in_debug() {
        let _ = Permutation::new(vec![0, 1, 1]);
    }

    #[test]
    fn is_valid_detects_corruption() {
        let mut p = Permutation(vec![0, 1, 2, 3]);
        p.0.swap(0, 3);
        assert!(p.is_valid()); // swap keeps it a permutation
        p.0[0] = 9;
        assert!(!p.is_valid());
    }

    #[test]
    fn random_is_valid_and_seeded() {
        let mut a = StdRng::seed_from_u64(7);
        let mut b = StdRng::seed_from_u64(7);
        let pa = Permutation::random(50, &mut a);
        let pb = Permutation::random(50, &mut b);
        assert!(pa.is_valid());
        assert_eq!(pa, pb, "same seed must produce the same permutation");
    }

    #[test]
    fn seq_roundtrip() {
        let p = Permutation(vec![2, 0, 1]);
        let genes = Seq::genes(&p);
        assert_eq!(genes, &[2, 0, 1]);
        assert_eq!(Permutation::from_genes(genes.to_vec()), p);
    }
}
