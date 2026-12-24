//! Allocation-free index sampling for the hot selection paths.
//!
//! [`rand::seq::index::sample`] heap-allocates on every call (its Floyd
//! variant builds a `Vec`, and converting the result to `Vec<usize>`
//! allocates again). Selectors sample a handful of contenders millions of
//! times per run, so [`sample_indices`] reproduces rand's Floyd algorithm
//! on a stack buffer for small samples and delegates to rand otherwise.
//! The replica is bit-identical: same RNG draws, same index order, same
//! output.
//!
//! # Design notes
//!
//! - The stack path covers `amount <= STACK_CAP` whenever rand would
//!   itself pick Floyd (see [`uses_floyd`]), which includes rand's
//!   unconditional Floyd regime (`amount <= 11`). Larger amounts delegate
//!   to rand, whose own Floyd path allocates anyway.
//! - The cap stays small on purpose: each call zero-initializes the
//!   buffer and returns the enum by value, so per-call cost scales with
//!   the cap. A cap matching rand's full Floyd range (162 entries)
//!   measured ~2x *slower* than rand's allocating path on tournament-
//!   sized samples; 16 entries keep initialization and the by-value
//!   return at a few nanoseconds.
//! - rand's Floyd draws `random_range(..=j)` over `u32` values; the
//!   replica draws over `u32` as well (not `usize`) so RNG consumption
//!   matches by construction rather than by observation.

use rand::Rng;

/// Largest `amount` the stack Floyd path handles.
const STACK_CAP: usize = 16;

/// Sampled indices: a stack buffer on the Floyd path, a heap vector on
/// rand's delegated path. Derefs to the sampled slice.
pub(crate) enum SampledIndices {
    /// Floyd-path sample: the first `len` entries of the buffer.
    Stack([usize; STACK_CAP], usize),
    /// Delegated sample, owned by rand.
    Heap(Vec<usize>),
}

impl SampledIndices {
    /// The sampled indices, in sample order.
    pub(crate) fn as_slice(&self) -> &[usize] {
        match self {
            Self::Stack(buf, len) => &buf[..*len],
            Self::Heap(vec) => vec,
        }
    }

    /// Consume into an owned `Vec` (the pre-`SampledIndices` shape).
    #[must_use]
    pub(crate) fn into_vec(self) -> Vec<usize> {
        match self {
            Self::Heap(vec) => vec,
            Self::Stack(buf, len) => buf[..len].to_vec(),
        }
    }
}

impl std::ops::Deref for SampledIndices {
    type Target = [usize];

    fn deref(&self) -> &[usize] {
        self.as_slice()
    }
}

/// Sample `amount` distinct indices from `0..length` without replacement.
///
/// Bit-identical to `rand::seq::index::sample(rng, length, amount)` for
/// the same RNG state: the Floyd path runs rand's algorithm on a stack
/// buffer (same draws, same order, no allocation); every other rand path
/// delegates to rand itself.
///
/// # Panics
///
/// Panics when `amount > length`, matching rand's contract.
pub(crate) fn sample_indices<R: Rng + ?Sized>(
    rng: &mut R,
    length: usize,
    amount: usize,
) -> SampledIndices {
    assert!(
        amount <= length,
        "`amount` of samples must be less than or equal to `length`"
    );
    if amount <= STACK_CAP && uses_floyd(length, amount) {
        // Mirrors rand 0.9.5's `sample_floyd` operation for operation:
        // one `random_range(..=j)` draw per step over `u32` values, the
        // same duplicate replacement, the same output order.
        // `uses_floyd` has just established both values fit in `u32`.
        #[allow(clippy::cast_possible_truncation)]
        let (length, amount) = (length as u32, amount as u32);
        let mut buf = [0usize; STACK_CAP];
        let mut len = 0;
        for j in (length - amount)..length {
            let t = rng.random_range(..=j) as usize;
            if let Some(pos) = buf[..len].iter().position(|&x| x == t) {
                buf[pos] = j as usize;
            }
            buf[len] = t;
            len += 1;
        }
        SampledIndices::Stack(buf, len)
    } else {
        SampledIndices::Heap(rand::seq::index::sample(rng, length, amount).into_vec())
    }
}

/// Whether rand 0.9.5's `seq::index::sample` picks Floyd's algorithm for
/// `(length, amount)`. Transcribes rand's exact condition, including its
/// `f32` arithmetic, so the stack path only ever replaces the code path
/// rand would itself take.
fn uses_floyd(length: usize, amount: usize) -> bool {
    if length > u32::MAX as usize {
        // rand switches to its rejection sampler beyond u32 indices.
        return false;
    }
    if amount >= 163 {
        // rand switches to inplace/rejection sampling from 163 up.
        return false;
    }
    // rand's heuristic, transcribed verbatim; the `f32` precision loss is
    // inherent to the heuristic and only its branch outcome matters.
    #[allow(clippy::cast_precision_loss)]
    {
        const C: [[f32; 2]; 2] = [[1.6, 8.0 / 45.0], [10.0, 70.0 / 9.0]];
        let j = usize::from(length >= 500_000);
        let amount_fp = amount as f32;
        let m4 = C[0][j] * amount_fp;
        // rand samples inplace only when `amount > 11` and the population
        // is small relative to `amount`; Floyd covers everything else.
        !(amount > 11 && (length as f32) < (C[1][j] + m4) * amount_fp)
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;

    /// Boundary-heavy sweep: every regime rand's sampler switches between
    /// (Floyd, inplace, rejection; the 500k and 163 thresholds) must
    /// produce bit-identical samples, whether the replica answers from
    /// its stack buffer or delegates to rand.
    #[test]
    fn replica_matches_rand_bit_identically() {
        let lengths = [
            1, 2, 3, 7, 8, 11, 12, 13, 16, 17, 63, 64, 255, 256, 1_000, 4_999, 5_001, 100_000,
            499_999, 500_000, 500_001, 1_000_000,
        ];
        let amounts = [
            0, 1, 2, 3, 5, 8, 11, 12, 13, 15, 16, 17, 50, 161, 162, 163, 164, 200,
        ];
        for &length in &lengths {
            for &amount in &amounts {
                if amount > length {
                    continue;
                }
                let seed = length as u64 * 1_000 + amount as u64;
                let mut expected_rng = StdRng::seed_from_u64(seed);
                let mut replica_rng = StdRng::seed_from_u64(seed);
                let expected: Vec<usize> =
                    rand::seq::index::sample(&mut expected_rng, length, amount).into_vec();
                let replica = sample_indices(&mut replica_rng, length, amount);
                assert_eq!(
                    expected.as_slice(),
                    replica.as_slice(),
                    "length={length} amount={amount}"
                );
            }
        }
    }

    #[test]
    fn into_vec_preserves_samples() {
        let mut expected_rng = StdRng::seed_from_u64(1);
        let mut replica_rng = StdRng::seed_from_u64(1);
        // amount <= 8 keeps the replica on its stack (Floyd) path.
        let expected: Vec<usize> = rand::seq::index::sample(&mut expected_rng, 64, 3).into_vec();
        let replica = sample_indices(&mut replica_rng, 64, 3).into_vec();
        assert_eq!(expected, replica);
    }

    #[test]
    #[should_panic(expected = "must be less than or equal")]
    fn amount_above_length_panics_like_rand() {
        let mut rng = StdRng::seed_from_u64(0);
        let _ = sample_indices(&mut rng, 3, 4);
    }
}
