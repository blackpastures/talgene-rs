//! Bitset encoding.

use rand::Rng;

use crate::genome::{BitGenome, Genome, Repairable, Seq};

/// A fixed-length sequence of bits.
///
/// The canonical binary encoding: it implements both [`Seq`] (so every
/// sequence operator works with it) and [`BitGenome`] (for bit-oriented
/// mutation). Convenience methods for the operations binary GAs care about
/// most ([`Self::count_ones`], [`Self::hamming`]) are provided.
///
/// ```
/// use talgene::prelude::*;
///
/// let mut bits = Bits::from_bools(&[true, false, true, true]);
/// assert_eq!(bits.len(), 4);
/// assert_eq!(bits.count_ones(), 3);
///
/// bits.flip(1);
/// assert!(bits.get(1));
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Bits {
    genes: Vec<bool>,
}

impl Bits {
    /// An all-zero bitset of `len` bits.
    #[must_use]
    pub fn new(len: usize) -> Self {
        Self {
            genes: vec![false; len],
        }
    }

    /// A bitset of `len` uniformly random bits.
    pub fn random(len: usize, rng: &mut impl Rng) -> Self {
        let mut genes = vec![false; len];
        rng.fill(genes.as_mut_slice());
        Self { genes }
    }

    /// A bitset from a slice of booleans (`true` = bit set).
    #[must_use]
    pub fn from_bools(bools: &[bool]) -> Self {
        Self {
            genes: bools.to_vec(),
        }
    }

    /// The bits as a `Vec<bool>`, index `0` first.
    #[must_use]
    pub fn to_bools(&self) -> Vec<bool> {
        self.genes.clone()
    }

    /// Number of bits.
    #[must_use]
    pub fn len(&self) -> usize {
        self.genes.len()
    }

    /// Whether the bitset is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.genes.is_empty()
    }

    /// Value of bit `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    #[must_use]
    pub fn get(&self, idx: usize) -> bool {
        self.genes[idx]
    }

    /// Set bit `idx` to `value`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    pub fn set(&mut self, idx: usize, value: bool) {
        self.genes[idx] = value;
    }

    /// Flip bit `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    pub fn flip(&mut self, idx: usize) {
        self.genes[idx] = !self.genes[idx];
    }

    /// Number of set bits (population count).
    #[must_use]
    pub fn count_ones(&self) -> usize {
        self.genes.iter().filter(|&&b| b).count()
    }

    /// Number of bits on which this bitset and `other` differ (Hamming
    /// distance).
    ///
    /// # Panics
    ///
    /// Panics if the two bitsets have different lengths.
    #[must_use]
    pub fn hamming(&self, other: &Self) -> usize {
        assert_eq!(
            self.len(),
            other.len(),
            "hamming distance requires equal lengths"
        );
        self.genes
            .iter()
            .zip(&other.genes)
            .filter(|&(a, b)| a != b)
            .count()
    }

    /// Iterate over the indices of set bits, in ascending order.
    pub fn ones(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.len()).filter(move |&i| self.genes[i])
    }
}

impl Genome for Bits {}

impl BitGenome for Bits {
    fn len(&self) -> usize {
        self.len()
    }

    fn get(&self, idx: usize) -> bool {
        Bits::get(self, idx)
    }

    fn set(&mut self, idx: usize, value: bool) {
        Bits::set(self, idx, value);
    }

    fn flip(&mut self, idx: usize) {
        Bits::flip(self, idx);
    }
}

impl Seq for Bits {
    type Gene = bool;

    fn genes(&self) -> &[Self::Gene] {
        &self.genes
    }

    fn from_genes(genes: Vec<Self::Gene>) -> Self {
        Self { genes }
    }
}

impl Repairable for Bits {
    fn random_gene<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Gene {
        rng.random()
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;

    #[test]
    fn new_is_all_zero() {
        let bits = Bits::new(130);
        assert_eq!(bits.len(), 130);
        assert!(!bits.is_empty());
        assert_eq!(bits.count_ones(), 0);
        assert!(bits.to_bools().iter().all(|&b| !b));
    }

    #[test]
    fn repair_is_identity() {
        // Bits have no structural invariants: repair is the identity.
        let bits = Bits::from_bools(&[true, false, true]);
        assert_eq!(bits.clone().repair(), bits);
    }

    #[test]
    fn set_get_flip() {
        let mut bits = Bits::new(2);
        assert!(!bits.get(1));
        bits.set(1, true);
        assert!(bits.get(1));
        bits.flip(1);
        assert!(!bits.get(1));
        bits.flip(0);
        bits.flip(1);
        assert_eq!(bits.count_ones(), 2);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn get_out_of_bounds_panics() {
        let bits = Bits::new(8);
        let _ = bits.get(8);
    }

    #[test]
    fn from_and_to_bools_roundtrip() {
        let bools = vec![true, false, false, true, true, false, true];
        let bits = Bits::from_bools(&bools);
        assert_eq!(bits.len(), 7);
        assert_eq!(bits.to_bools(), bools);
        assert_eq!(bits.count_ones(), 4);
    }

    #[test]
    fn random_respects_length_and_seeding() {
        let mut a = StdRng::seed_from_u64(42);
        let mut b = StdRng::seed_from_u64(42);
        let bits_a = Bits::random(100, &mut a);
        let bits_b = Bits::random(100, &mut b);
        assert_eq!(bits_a.len(), 100);
        assert_eq!(bits_a, bits_b, "same seed must produce the same bitset");
        assert!(bits_a.count_ones() > 0);
    }

    #[test]
    fn hamming_counts_differences() {
        let a = Bits::from_bools(&[true, true, false, false]);
        let b = Bits::from_bools(&[true, false, true, false]);
        assert_eq!(a.hamming(&b), 2);
        assert_eq!(a.hamming(&a), 0);
    }

    #[test]
    #[should_panic(expected = "equal lengths")]
    fn hamming_rejects_length_mismatch() {
        let a = Bits::new(4);
        let b = Bits::new(8);
        let _ = a.hamming(&b);
    }

    #[test]
    fn ones_iterates_set_indices() {
        let bits = Bits::from_bools(&[false, true, false, true, true]);
        assert_eq!(bits.ones().collect::<Vec<_>>(), vec![1, 3, 4]);
    }

    #[test]
    fn seq_roundtrip() {
        let bits = Bits::from_bools(&[true, false, true]);
        let genes = Seq::genes(&bits);
        assert_eq!(genes, &[true, false, true]);
        let rebuilt = Bits::from_genes(genes.to_vec());
        assert_eq!(rebuilt, bits);
    }

    #[test]
    fn random_gene_draws_both_bools() {
        let mut rng = StdRng::seed_from_u64(9);
        let bits = Bits::new(4);
        let mut seen_true = false;
        let mut seen_false = false;
        for _ in 0..50 {
            if Repairable::random_gene(&bits, &mut rng) {
                seen_true = true;
            } else {
                seen_false = true;
            }
        }
        assert!(
            seen_true && seen_false,
            "random_gene should draw both values"
        );
    }
}
