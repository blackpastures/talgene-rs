//! Permutation encoding for ordering problems.

use rand::Rng;
use rand::seq::SliceRandom;

use crate::genome::{Genome, Repairable, Seq};

/// A permutation of `0..n`, encoded as the sequence of positions.
///
/// The canonical encoding for ordering problems: travelling salesman,
/// assignment, quadratic assignment… Order-preserving crossovers
/// ([`OrderCross`](crate::operator::OrderCross),
/// [`PartialMatched`](crate::operator::PartialMatched),
/// [`PositionBased`](crate::operator::PositionBased)) and
/// permutation-safe mutations keep offspring valid.
///
/// Validity (a permutation of `0..n` with no duplicates) is enforced with
/// [`debug_assert`]s in [`Self::new`] in debug builds. [`Seq::from_genes`]
/// rebuilds leniently; [`Repairable::repair`] restores the invariant, and
/// [`Self::is_valid`] can be checked explicitly in any build.
///
/// Note: with the `serde` feature, deserialization does not re-check
/// validity; run [`Self::is_valid`] on data from an untrusted source.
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
        // Lenient reconstruction path (see `Seq::from_genes`): the
        // sequence may be temporarily invalid; `repair` restores the
        // invariant, and `new` stays strict.
        Self(genes)
    }
}

impl Repairable for Permutation {
    fn random_gene<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Gene {
        assert!(!self.is_empty(), "random gene needs a non-empty genome");
        rng.random_range(0..self.len())
    }

    fn repair(self) -> Self {
        let mut genes = self.0;
        repair_to_permutation(&mut genes);
        Self(genes)
    }
}

/// Restore the permutation-of-`0..n` invariant: keep the first occurrence
/// of every in-range value, then replace duplicates and out-of-range genes
/// with the missing values in ascending order.
fn repair_to_permutation(genes: &mut [usize]) {
    let n = genes.len();
    let mut present = vec![false; n];
    for g in genes.iter_mut() {
        if *g < n && !present[*g] {
            present[*g] = true;
        } else {
            // Sentinel: replaced with a missing value below. `usize::MAX`
            // can never be a legitimate gene of a `0..n` permutation.
            *g = usize::MAX;
        }
    }
    let mut next = 0;
    for g in genes.iter_mut() {
        if *g == usize::MAX {
            while next < n && present[next] {
                next += 1;
            }
            debug_assert!(next < n, "sentinel count exceeds missing values");
            if next < n {
                present[next] = true;
                *g = next;
            }
        }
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
    fn repair_restores_lenient_rebuild() {
        // The lenient reconstruction path may build an invalid
        // permutation; repair restores the invariant.
        let p = Permutation::from_genes(vec![0, 1, 1]);
        assert!(!p.is_valid());
        let r = p.repair();
        assert!(r.is_valid());
        assert_eq!(r.genes(), &[0, 1, 2]);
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

    #[test]
    fn repair_keeps_first_occurrences_and_fills_gaps() {
        // One duplicate: the first `1` stays, the second becomes the
        // missing `2`.
        let mut genes = vec![0, 1, 1, 3];
        repair_to_permutation(&mut genes);
        assert_eq!(genes, [0, 1, 2, 3]);

        // Out-of-range gene: replaced by the missing value.
        let mut genes = vec![0, 1, 5, 3];
        repair_to_permutation(&mut genes);
        assert_eq!(genes, [0, 1, 2, 3]);

        // Several duplicates: missing values fill in ascending order.
        let mut genes = vec![1, 1, 1, 1];
        repair_to_permutation(&mut genes);
        assert_eq!(genes, [1, 0, 2, 3]);

        // Already valid: untouched.
        let mut genes = vec![2, 0, 1];
        repair_to_permutation(&mut genes);
        assert_eq!(genes, [2, 0, 1]);

        // Empty: a no-op.
        let mut genes: Vec<usize> = vec![];
        repair_to_permutation(&mut genes);
        assert_eq!(genes, []);
    }

    #[test]
    fn repair_always_yields_a_valid_permutation() {
        let mut rng = StdRng::seed_from_u64(21);
        for _ in 0..200 {
            let n = rng.random_range(1..16);
            let mut genes = (0..n)
                .map(|_| rng.random_range(0..n * 2))
                .collect::<Vec<_>>();
            repair_to_permutation(&mut genes);
            assert!(is_permutation(&genes), "repair failed on {genes:?}");
        }
    }

    #[test]
    fn random_gene_draws_in_range() {
        let mut rng = StdRng::seed_from_u64(22);
        let p = Permutation::random(9, &mut rng);
        for _ in 0..100 {
            let g = Repairable::random_gene(&p, &mut rng);
            assert!((0..9).contains(&g));
        }
    }
}
