//! Cross (recombination) operators.
//!
//! Every crossover implements [`Cross`] and works on any [`Seq`]
//! genome; the permutation-aware operators additionally require
//! `Gene = usize` (the [`Permutation`](crate::encoding::Permutation)
//! encoding).
//!
//! # Example
//!
//! ```
//! use talgene::prelude::*;
//!
//! let mut rng = StdRng::seed_from_u64(0);
//! let a = Bits::from_bools(&[true, false, true, false, true]);
//! let b = Bits::from_bools(&[false, true, false, true, false]);
//! let (c1, c2) = SinglePoint.cross(&a, &b, &mut rng);
//!
//! // Single-point crossover swaps tails, so together the children carry
//! // exactly the parents' genes.
//! assert_eq!(c1.count_ones() + c2.count_ones(), a.count_ones() + b.count_ones());
//! ```
//!
//! # Which crossover for which encoding?
//!
//! The segment-swapping operators ([`SinglePoint`], [`MultiPoint`],
//! [`Uniform`]) are meant for natural-value encodings such as
//! [`Bits`](crate::encoding::Bits) and [`Floats`](crate::encoding::Floats).
//! Applied to [`Permutation`](crate::encoding::Permutation) genomes they
//! generally produce invalid permutations. [`Seq::from_genes`] rebuilds
//! leniently, so an invalid child is built rather than rejected, and the
//! engine's repair strategy is where validity is restored; the repaired child
//! still loses ordering information. For ordering problems use the
//! permutation-aware operators:
//! [`OrderCross`], [`PartialMatched`], [`PositionBased`], [`Cycle`] or
//! [`PrefixOrder`]. [`HalfUniform`] works on any sequence genome with
//! comparable genes, but, like the segment-swapping operators, may
//! invalidate [`Permutation`](crate::encoding::Permutation) genomes.
//!
//! For real-coded problems, [`Arithmetic`], [`Blend`] and
//! [`SimulatedBinary`] (paired with [`Polynomial`](crate::Polynomial)
//! mutation) keep offspring inside scalar bounds.

use rand::Rng;
use rand::seq::SliceRandom;

use super::real::{mirror_into_bounds, nearly_equal, validate_bounds};
use crate::genome::{Genome, Seq};
use crate::sampling::sample_indices;

/// Recombines two parents into two offspring.
///
/// The RNG type `R` is a trait parameter (not a generic method), keeping
/// the trait object-safe: the evolver stores operators as
/// `Box<dyn Cross<G, R> + Send + Sync>`.
pub trait Cross<G: Genome, R: Rng>: std::fmt::Debug {
    /// Produce two offspring from parents `a` and `b`.
    ///
    /// Both parents must have compatible (equal-length) gene sequences.
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G);
}

/// A [`Cross`] operator backed by a closure.
///
/// [`CrossFn::new`] adapts any closure that is `Send + Sync` into a
/// crossover: the closure receives the two parents and the run's RNG and
/// returns the offspring pair, so it may implement any recombination the
/// caller can write as a function. The closure carries no `Debug` bound
/// (closures implement neither `Debug` nor most other traits), so
/// [`Debug`](std::fmt::Debug) prints a fixed label instead.
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// // Single-point crossover with a fixed pivot: swap the tails.
/// let tail_swap = CrossFn::new(|a: &Bits, b: &Bits, _: &mut StdRng| {
///     let mid = a.len() / 2;
///     let mut c1 = a.clone();
///     let mut c2 = b.clone();
///     for i in mid..a.len() {
///         c1.set(i, b.get(i));
///         c2.set(i, a.get(i));
///     }
///     (c1, c2)
/// });
/// let mut rng = StdRng::seed_from_u64(0);
/// let a = Bits::from_bools(&[true, true, false, false]);
/// let b = Bits::from_bools(&[false, false, true, true]);
/// let (c1, c2) = tail_swap.cross(&a, &b, &mut rng);
/// assert_eq!(c1, Bits::from_bools(&[true, true, true, true]));
/// assert_eq!(c2, Bits::from_bools(&[false, false, false, false]));
/// ```
pub struct CrossFn<F> {
    f: F,
}

impl<F> CrossFn<F> {
    /// Wrap `f` as a crossover operator.
    #[must_use]
    pub fn new(f: F) -> Self {
        Self { f }
    }
}

impl<F, G, R> Cross<G, R> for CrossFn<F>
where
    G: Genome,
    R: Rng,
    F: Fn(&G, &G, &mut R) -> (G, G) + Send + Sync,
{
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        (self.f)(a, b, rng)
    }
}

// Manual impl: the derive would add an `F: Debug` bound that closures
// never satisfy (the `RepairFn` lesson).
impl<F> std::fmt::Debug for CrossFn<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CrossFn(<closure>)")
    }
}

/// Single-point crossover: swap the tails of the parents after a random
/// pivot.
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let mut rng = StdRng::seed_from_u64(1);
/// let a = Bits::from_bools(&[true, true, false, false]);
/// let b = Bits::from_bools(&[false, false, true, true]);
/// let (c1, c2) = SinglePoint.cross(&a, &b, &mut rng);
/// assert_eq!(c1.len(), 4);
/// assert_eq!(c2.len(), 4);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SinglePoint;

impl<G: Seq, R: Rng> Cross<G, R> for SinglePoint {
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let len = ga.len();
        if len < 2 {
            return (a.clone(), b.clone());
        }
        let pivot = rng.random_range(0..len);
        let child1 = splice(&ga[..pivot], &gb[pivot..]);
        let child2 = splice(&gb[..pivot], &ga[pivot..]);
        (G::from_genes(child1), G::from_genes(child2))
    }
}

/// Multi-point crossover: cut at several internal positions and alternate
/// segments between the parents.
///
/// `points = 1` behaves like [`SinglePoint`] (with pivots restricted to
/// internal positions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiPoint {
    points: usize,
}

impl MultiPoint {
    /// Create a multi-point crossover with `points` internal cut positions.
    ///
    /// # Panics
    ///
    /// Panics if `points < 1`.
    #[must_use]
    pub const fn new(points: usize) -> Self {
        assert!(
            points >= 1,
            "multi-point crossover needs at least 1 cut point"
        );
        Self { points }
    }

    /// Number of cut points.
    #[must_use]
    pub const fn points(&self) -> usize {
        self.points
    }
}

impl<G: Seq, R: Rng> Cross<G, R> for MultiPoint {
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let len = ga.len();
        if len < 2 {
            return (a.clone(), b.clone());
        }

        // Distinct internal cut points, in ascending order.
        let mut pool: Vec<usize> = (1..len).collect();
        pool.shuffle(rng);
        let k = self.points.min(pool.len());
        let mut cuts: Vec<usize> = pool.into_iter().take(k).collect();
        cuts.sort_unstable();

        let mut child1 = Vec::with_capacity(len);
        let mut child2 = Vec::with_capacity(len);
        let mut take_from_a = true;
        let mut prev = 0;
        for &cut in cuts.iter().chain(std::iter::once(&len)) {
            if take_from_a {
                child1.extend_from_slice(&ga[prev..cut]);
                child2.extend_from_slice(&gb[prev..cut]);
            } else {
                child1.extend_from_slice(&gb[prev..cut]);
                child2.extend_from_slice(&ga[prev..cut]);
            }
            take_from_a = !take_from_a;
            prev = cut;
        }
        (G::from_genes(child1), G::from_genes(child2))
    }
}

/// Uniform crossover: every gene is taken from either parent with 50 %
/// probability, independently.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Uniform;

impl<G: Seq, R: Rng> Cross<G, R> for Uniform {
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let child1: Vec<_> = ga
            .iter()
            .zip(gb)
            .map(|(x, y)| {
                if rng.random::<f64>() < 0.5 {
                    x.clone()
                } else {
                    y.clone()
                }
            })
            .collect();
        let child2: Vec<_> = ga
            .iter()
            .zip(gb)
            .map(|(x, y)| {
                if rng.random::<f64>() < 0.5 {
                    x.clone()
                } else {
                    y.clone()
                }
            })
            .collect();
        (G::from_genes(child1), G::from_genes(child2))
    }
}

/// Order crossover (OX1), for permutation genomes.
///
/// The child keeps the segment `genes[start..=end]` of one parent in
/// place; the remaining positions are filled with the other parent's gene
/// order (skipping segment genes), starting just after `end` and wrapping
/// around. Both children use the same cut points.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrderCross;

impl<G: Seq<Gene = usize>, R: Rng> Cross<G, R> for OrderCross {
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let len = ga.len();
        if len < 2 {
            return (a.clone(), b.clone());
        }
        let start = rng.random_range(0..len);
        let end = rng.random_range(start..len);
        let child1 = order_cross(ga, gb, start, end);
        let child2 = order_cross(gb, ga, start, end);
        (G::from_genes(child1), G::from_genes(child2))
    }
}

/// Partially mapped crossover (PMX), for permutation genomes.
///
/// The child keeps one parent's segment in place; the remaining positions
/// inherit the other parent's genes, resolved through the segment's
/// positional mapping so that no gene is duplicated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PartialMatched;

impl<G: Seq<Gene = usize>, R: Rng> Cross<G, R> for PartialMatched {
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let len = ga.len();
        if len < 2 {
            return (a.clone(), b.clone());
        }
        let start = rng.random_range(0..len);
        let end = rng.random_range(start..len);
        let child1 = partial_match(ga, gb, start, end);
        let child2 = partial_match(gb, ga, start, end);
        (G::from_genes(child1), G::from_genes(child2))
    }
}

/// Position-based crossover, for permutation genomes.
///
/// Keeps `count` randomly chosen positions from one parent; the remaining
/// positions are filled with the other parent's gene order (skipping the
/// kept genes). Both children share the same kept positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PositionBased {
    count: usize,
}

impl PositionBased {
    /// Create a position-based crossover keeping `count` positions.
    ///
    /// `count` is clamped to `len - 1` at recombination time.
    ///
    /// # Panics
    ///
    /// Panics if `count < 1`.
    #[must_use]
    pub const fn new(count: usize) -> Self {
        assert!(
            count >= 1,
            "position-based crossover needs at least 1 kept position"
        );
        Self { count }
    }

    /// Number of positions kept from one parent.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }
}

impl<G: Seq<Gene = usize>, R: Rng> Cross<G, R> for PositionBased {
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let len = ga.len();
        if len < 2 {
            return (a.clone(), b.clone());
        }
        let k = self.count.min(len - 1);
        let mut pool: Vec<usize> = (0..len).collect();
        pool.shuffle(rng);
        let mut kept: Vec<usize> = pool.into_iter().take(k).collect();
        kept.sort_unstable();
        let child1 = position_based(ga, gb, &kept);
        let child2 = position_based(gb, ga, &kept);
        (G::from_genes(child1), G::from_genes(child2))
    }
}

/// Cycle crossover (CX), for permutation genomes.
///
/// The positions where the parents' gene orders disagree form cycles
/// (following parent `b`'s gene at each position back to its place in
/// parent `a`). Each cycle alternates its gene source between the parents
/// (the first cycle takes from `a`), so both children are permutations that
/// inherit whole cycles from either parent. CX preserves positional
/// information that order-based operators destroy.
///
/// Like the other permutation crossovers, gene values are expected to be
/// `0..len` (a [`Permutation`](crate::encoding::Permutation) of that range).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cycle;

impl<G: Seq<Gene = usize>, R: Rng> Cross<G, R> for Cycle {
    fn cross(&self, a: &G, b: &G, _rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let len = ga.len();
        if len < 2 {
            return (a.clone(), b.clone());
        }

        // Position of each gene in parent `a`; for malformed input with
        // duplicate genes, the last occurrence wins.
        let mut pos = vec![0usize; len];
        for (i, &g) in ga.iter().enumerate() {
            pos[g] = i;
        }

        let mut child1 = vec![0usize; len];
        let mut child2 = vec![0usize; len];
        let mut visited = vec![false; len];
        let mut cycle = 0;
        for start in 0..len {
            if visited[start] {
                continue;
            }
            // Alternate the gene source per cycle.
            let from_a = cycle % 2 == 0;
            let mut cur = start;
            while !visited[cur] {
                visited[cur] = true;
                if from_a {
                    child1[cur] = ga[cur];
                    child2[cur] = gb[cur];
                } else {
                    child1[cur] = gb[cur];
                    child2[cur] = ga[cur];
                }
                // Follow b's gene at this position to its place in a.
                cur = pos[gb[cur]];
            }
            cycle += 1;
        }
        (G::from_genes(child1), G::from_genes(child2))
    }
}

/// Half-uniform crossover: of the positions where the parents differ,
/// exactly half are swapped between the children (the swapped positions are
/// drawn uniformly without replacement).
///
/// Works on any sequence genome with comparable genes: the children differ
/// at exactly the parents' differing positions, and each gene value is
/// conserved across the pair. Like the segment-swapping operators, it may
/// invalidate [`Permutation`](crate::encoding::Permutation) genomes; use
/// the permutation-aware crossovers for orderings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HalfUniform;

impl<G: Seq, R: Rng> Cross<G, R> for HalfUniform
where
    G::Gene: PartialEq,
{
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let diffs: Vec<usize> = ga
            .iter()
            .zip(gb)
            .enumerate()
            .filter(|&(_, (x, y))| x != y)
            .map(|(i, _)| i)
            .collect();
        // Fewer than two differing positions: nothing meaningful to swap.
        if diffs.len() < 2 {
            return (a.clone(), b.clone());
        }
        let mut child1 = ga.to_vec();
        let mut child2 = gb.to_vec();
        let n_swap = diffs.len() / 2;
        let picks = sample_indices(rng, diffs.len(), n_swap);
        for &picked in picks.iter() {
            let j = diffs[picked];
            std::mem::swap(&mut child1[j], &mut child2[j]);
        }
        (G::from_genes(child1), G::from_genes(child2))
    }
}

/// Prefix-order crossover (POX / DPX), for permutation genomes.
///
/// Two distinct random cut points split each parent into a prefix and a
/// tail. Child 1 keeps parent `a`'s prefix and fills the remaining
/// positions with parent `b`'s genes in order (skipping genes already in
/// the prefix); child 2 mirrors the operation with parent `b`'s prefix.
/// Both children are permutations.
///
/// Like the other permutation crossovers, gene values are expected to be
/// `0..len` (a [`Permutation`](crate::encoding::Permutation) of that range).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixOrder;

impl<G: Seq<Gene = usize>, R: Rng> Cross<G, R> for PrefixOrder {
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let len = ga.len();
        if len < 2 {
            return (a.clone(), b.clone());
        }
        // Two distinct cut points, drawn uniformly without replacement.
        let cuts = sample_indices(rng, len, 2);
        let (loc1, loc2) = (cuts[0], cuts[1]);

        let child1 = prefix_order(ga, gb, loc1);
        let child2 = prefix_order(gb, ga, loc2);
        (G::from_genes(child1), G::from_genes(child2))
    }
}

/// Arithmetic crossover for real-coded genomes.
///
/// Each child is a convex combination of the parents' genes:
/// `child1 = α·a + (1−α)·b` and `child2 = (1−α)·a + α·b`. The default
/// constructor draws a fresh `α` uniformly from `[0, 1)` per call;
/// [`Arithmetic::with_alpha`] fixes it. Gene pairs that are (nearly)
/// equal are kept as-is; results are mirrored back inside the scalar
/// bounds when they fall outside.
///
/// Bounds are scalar in this version; for per-gene bounds, wrap the
/// operator or clamp with
/// [`Floats::clamp_to`](crate::encoding::Floats::clamp_to).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arithmetic {
    alpha: Option<f64>,
    lower: f64,
    upper: f64,
}

impl Arithmetic {
    /// Create an arithmetic crossover with a fresh random blend factor
    /// per call.
    ///
    /// # Panics
    ///
    /// Panics if the bounds are not finite with `lower < upper`.
    #[must_use]
    pub const fn new(lower: f64, upper: f64) -> Self {
        validate_bounds(lower, upper);
        Self {
            alpha: None,
            lower,
            upper,
        }
    }

    /// Create an arithmetic crossover with a fixed blend factor.
    ///
    /// # Panics
    ///
    /// Panics if the bounds are not finite with `lower < upper`, or if
    /// `alpha` is not in `[0, 1]`.
    #[must_use]
    pub const fn with_alpha(lower: f64, upper: f64, alpha: f64) -> Self {
        validate_bounds(lower, upper);
        assert!(alpha >= 0.0 && alpha <= 1.0, "alpha must be in [0, 1]");
        Self {
            alpha: Some(alpha),
            lower,
            upper,
        }
    }

    /// The fixed blend factor, if any.
    #[must_use]
    pub const fn alpha(&self) -> Option<f64> {
        self.alpha
    }

    /// The scalar bounds `(lower, upper)`.
    #[must_use]
    pub const fn bounds(&self) -> (f64, f64) {
        (self.lower, self.upper)
    }
}

impl<G: Seq<Gene = f64>, R: Rng> Cross<G, R> for Arithmetic {
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let alpha = self.alpha.unwrap_or_else(|| rng.random::<f64>());
        let mut c1 = Vec::with_capacity(ga.len());
        let mut c2 = Vec::with_capacity(ga.len());
        for (&v1, &v2) in ga.iter().zip(gb) {
            if nearly_equal(v1, v2) {
                c1.push(v1);
                c2.push(v2);
                continue;
            }
            c1.push(mirror_into_bounds(
                alpha * v1 + (1.0 - alpha) * v2,
                self.lower,
                self.upper,
            ));
            c2.push(mirror_into_bounds(
                (1.0 - alpha) * v1 + alpha * v2,
                self.lower,
                self.upper,
            ));
        }
        (G::from_genes(c1), G::from_genes(c2))
    }
}

/// Blend (BLX-α) crossover for real-coded genomes.
///
/// For every gene pair, the interval spanned by the parents is extended
/// by `p_alpha` of its width on both sides, and each child takes an
/// independent uniform draw from the extended interval. Draws outside
/// the scalar bounds are mirrored back inside; gene pairs that are
/// (nearly) equal are kept as-is.
///
/// `p_alpha = 0` reduces to plain interpolation between the parents;
/// larger values spread the children further out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blend {
    p_alpha: f64,
    lower: f64,
    upper: f64,
}

impl Blend {
    /// Create a BLX-α crossover.
    ///
    /// # Panics
    ///
    /// Panics if the bounds are not finite with `lower < upper`, or if
    /// `p_alpha` is not in `[0, 1]`.
    #[must_use]
    pub const fn new(lower: f64, upper: f64, p_alpha: f64) -> Self {
        validate_bounds(lower, upper);
        assert!(
            p_alpha >= 0.0 && p_alpha <= 1.0,
            "p_alpha must be in [0, 1]"
        );
        Self {
            p_alpha,
            lower,
            upper,
        }
    }

    /// The extension fraction.
    #[must_use]
    pub const fn p_alpha(&self) -> f64 {
        self.p_alpha
    }

    /// The scalar bounds `(lower, upper)`.
    #[must_use]
    pub const fn bounds(&self) -> (f64, f64) {
        (self.lower, self.upper)
    }
}

impl<G: Seq<Gene = f64>, R: Rng> Cross<G, R> for Blend {
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let mut c1 = ga.to_vec();
        let mut c2 = gb.to_vec();
        for (i, (&v1, &v2)) in ga.iter().zip(gb).enumerate() {
            if nearly_equal(v1, v2) {
                continue;
            }
            let (lo, hi) = if v1 <= v2 { (v1, v2) } else { (v2, v1) };
            let offset = self.p_alpha * (hi - lo);
            let lo = lo - offset;
            let diff = hi + offset - lo;
            let r1 = rng.random::<f64>();
            let r2 = rng.random::<f64>();
            c1[i] = mirror_into_bounds(lo + diff * r1, self.lower, self.upper);
            c2[i] = mirror_into_bounds(lo + diff * r2, self.lower, self.upper);
        }
        (G::from_genes(c1), G::from_genes(c2))
    }
}

/// Simulated binary crossover (SBX) for real-coded genomes.
///
/// Simulates the spread of single-point crossover in real-coded space,
/// following the simulated binary crossover operator of Deb and Beyer:
/// one uniform draw per gene pair drives both children's spread
/// factors, so the children spread symmetrically around the parents the
/// way binary-crossover offspring do. Larger `eta` concentrates the
/// children near the parents; smaller `eta` spreads them apart.
///
/// The spread factors account for the scalar bounds, keeping children
/// inside the search space; results are clamped into the bounds as a
/// final guarantee. Gene pairs that are (nearly) equal are kept as-is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimulatedBinary {
    eta: f64,
    lower: f64,
    upper: f64,
}

impl SimulatedBinary {
    /// Create an SBX crossover.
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

impl<G: Seq<Gene = f64>, R: Rng> Cross<G, R> for SimulatedBinary {
    fn cross(&self, a: &G, b: &G, rng: &mut R) -> (G, G) {
        let ga = a.genes();
        let gb = b.genes();
        debug_assert_eq!(
            ga.len(),
            gb.len(),
            "crossover parents must have equal gene counts"
        );
        let eta_1 = self.eta + 1.0;
        let inv_eta_1 = 1.0 / eta_1;
        let mut c1 = ga.to_vec();
        let mut c2 = gb.to_vec();
        for i in 0..c1.len() {
            let (mut x1, mut x2) = (c1[i], c2[i]);
            if nearly_equal(x1, x2) {
                continue;
            }
            // The math assumes x1 <= x2; remember the swap to undo it.
            let swapped = x1 > x2;
            if swapped {
                std::mem::swap(&mut x1, &mut x2);
            }
            let denominator = x2 - x1;
            let scale = 1.0_f64.max(x1.abs()).max(x2.abs());
            if denominator.abs() <= 1e-15 * scale {
                continue;
            }
            let beta1 = 1.0 + 2.0 * (x1 - self.lower) / denominator;
            let beta2 = 1.0 + 2.0 * (self.upper - x2) / denominator;
            let alpha1 = 2.0 - beta1.powf(-eta_1);
            let alpha2 = 2.0 - beta2.powf(-eta_1);
            // One draw per gene pair drives both children's spread
            // factors: the correlated spread is what lets SBX simulate
            // binary crossover in real-coded space.
            let r = rng.random::<f64>();
            let beta_q1 = if r <= 1.0 / alpha1 {
                (r * alpha1).powf(inv_eta_1)
            } else {
                (1.0 / (2.0 - r * alpha1)).powf(inv_eta_1)
            };
            let beta_q2 = if r <= 1.0 / alpha2 {
                (r * alpha2).powf(inv_eta_1)
            } else {
                (1.0 / (2.0 - r * alpha2)).powf(inv_eta_1)
            };
            let sum = x1 + x2;
            let v1 = (0.5 * (sum - beta_q1 * denominator)).clamp(self.lower, self.upper);
            let v2 = sum
                .midpoint(beta_q2 * denominator)
                .clamp(self.lower, self.upper);
            c1[i] = if swapped { v2 } else { v1 };
            c2[i] = if swapped { v1 } else { v2 };
        }
        (G::from_genes(c1), G::from_genes(c2))
    }
}

/// Concatenate two slices into one vector.
fn splice<T: Clone>(left: &[T], right: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(left.len() + right.len());
    out.extend_from_slice(left);
    out.extend_from_slice(right);
    out
}

/// OX1 core: keep `genes[start..=end]`, fill the rest with `filler`'s order.
fn order_cross(genes: &[usize], filler: &[usize], start: usize, end: usize) -> Vec<usize> {
    let n = genes.len();
    let mut child: Vec<Option<usize>> = (0..n).map(|_| None).collect();
    let mut taken = vec![false; n]; // indexed by gene value
    for i in start..=end {
        child[i] = Some(genes[i]);
        taken[genes[i]] = true;
    }
    let mut pos = (end + 1) % n;
    for &g in filler {
        if taken[g] {
            continue;
        }
        while child[pos].is_some() {
            pos = (pos + 1) % n;
        }
        child[pos] = Some(g);
        pos = (pos + 1) % n;
    }
    child
        .into_iter()
        .map(|g| g.expect("every position filled exactly once"))
        .collect()
}

/// PMX core: keep `p1[start..=end]`, resolve the rest through the mapping.
///
/// Termination of the mapping chain is guaranteed for valid permutations:
/// the positional mapping is injective, so a path can never enter a cycle.
fn partial_match(p1: &[usize], p2: &[usize], start: usize, end: usize) -> Vec<usize> {
    let n = p1.len();
    let mut pos1 = vec![0usize; n];
    for (i, &g) in p1.iter().enumerate() {
        pos1[g] = i;
    }
    let mut child: Vec<Option<usize>> = (0..n).map(|_| None).collect();
    for i in start..=end {
        child[i] = Some(p1[i]);
    }
    for j in 0..n {
        if (start..=end).contains(&j) {
            continue;
        }
        let mut g = p2[j];
        while (start..=end).contains(&pos1[g]) {
            g = p2[pos1[g]];
        }
        child[j] = Some(g);
    }
    child
        .into_iter()
        .map(|g| g.expect("every position filled exactly once"))
        .collect()
}

/// POS core: keep `genes` at `kept` positions, fill the rest with `filler`'s order.
fn position_based(genes: &[usize], filler: &[usize], kept: &[usize]) -> Vec<usize> {
    let n = genes.len();
    let mut child: Vec<Option<usize>> = (0..n).map(|_| None).collect();
    let mut kept_gene = vec![false; n];
    for &i in kept {
        child[i] = Some(genes[i]);
        kept_gene[genes[i]] = true;
    }
    let mut fill = 0usize;
    for slot in &mut child {
        if slot.is_some() {
            continue;
        }
        // Next gene in `filler`'s order that is not kept. Terminates
        // because at least one gene is not kept (k <= n - 1).
        while kept_gene[filler[fill % n]] {
            fill += 1;
        }
        *slot = Some(filler[fill % n]);
        fill += 1;
    }
    child
        .into_iter()
        .map(|g| g.expect("every position filled exactly once"))
        .collect()
}

/// POX core: keep `head[..cut]`, fill the rest with `tail`'s order,
/// skipping genes already in the prefix (set-membership semantics).
fn prefix_order(head: &[usize], tail: &[usize], cut: usize) -> Vec<usize> {
    let n = head.len();
    let mut out: Vec<usize> = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    for &g in &head[..cut] {
        out.push(g);
        seen[g] = true;
    }
    for &g in tail {
        if !seen[g] {
            out.push(g);
            seen[g] = true;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    // Tests use fixed seeds and exactly representable values, so strict
    // float comparisons and small index casts are intentional.
    #![allow(clippy::float_cmp, clippy::cast_precision_loss)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::{Bits, Floats, Permutation};

    #[test]
    fn single_point_swaps_tails() {
        use crate::genome::Seq;
        let mut rng = StdRng::seed_from_u64(1);
        let a = Bits::from_bools(&[true, true, true, true]);
        let b = Bits::from_bools(&[false, false, false, false]);
        let (c1, c2) = SinglePoint.cross(&a, &b, &mut rng);
        // The children partition the parents' genes: together they carry
        // exactly the parents' combined multiset, here 4 ones, 4 zeros.
        assert_eq!(
            c1.count_ones() + c2.count_ones(),
            a.count_ones() + b.count_ones()
        );
        assert_eq!(c1.len(), 4);
        assert_eq!(c2.len(), 4);
        // With complementary parents the splice is visible as two runs each:
        // c1 = [true; k] ++ [false; 4-k] ("no true after a false"),
        // c2 the mirror image.
        let g1 = c1.genes();
        let g2 = c2.genes();
        assert!(g1.windows(2).all(|w| w[0] || !w[1]), "c1: {g1:?}");
        assert!(g2.windows(2).all(|w| !w[0] || w[1]), "c2: {g2:?}");
    }

    #[test]
    fn single_point_degenerate_lengths() {
        let mut rng = StdRng::seed_from_u64(2);
        let a = Bits::from_bools(&[true]);
        let b = Bits::from_bools(&[false]);
        let (c1, c2) = SinglePoint.cross(&a, &b, &mut rng);
        assert_eq!(c1, a);
        assert_eq!(c2, b);
    }

    #[test]
    fn multi_point_preserves_gene_multiset() {
        let mut rng = StdRng::seed_from_u64(3);
        // Segment swapping is only valid for natural-value encodings
        // (see the module docs); on permutations it breaks the
        // permutation property. Test the conservation law on `Bits`.
        let a = Bits::random(20, &mut rng);
        let b = Bits::random(20, &mut rng);
        let cx = MultiPoint::new(3);
        for _ in 0..20 {
            let (c1, c2) = cx.cross(&a, &b, &mut rng);
            assert_eq!(c1.len(), 20);
            assert_eq!(c2.len(), 20);
            // Every gene of both parents lands in exactly one child, so
            // the children together carry exactly the parents' genes.
            assert_eq!(
                c1.count_ones() + c2.count_ones(),
                a.count_ones() + b.count_ones()
            );
        }
    }

    #[test]
    fn uniform_children_mix_parents() {
        // Position-identifiable parents: gene `i` of `a` is `i`, gene `i`
        // of `b` is `1000 + i`, so every child gene reveals its parent.
        let mut rng = StdRng::seed_from_u64(4);
        let n = 64;
        let a = Floats::new((0..n).map(|i| i as f64).collect());
        let b = Floats::new((0..n).map(|i| 1000.0 + i as f64).collect());
        for _ in 0..20 {
            let (c1, c2) = Uniform.cross(&a, &b, &mut rng);
            assert_eq!(c1.len(), n);
            assert_eq!(c2.len(), n);
            let mut from_a1 = 0;
            let mut from_a2 = 0;
            for i in 0..n {
                // Each gene comes from exactly one parent, chosen 50/50.
                assert!(
                    c1.get(i) == a.get(i) || c1.get(i) == b.get(i),
                    "c1 gene {i}"
                );
                assert!(
                    c2.get(i) == a.get(i) || c2.get(i) == b.get(i),
                    "c2 gene {i}"
                );
                from_a1 += usize::from(c1.get(i) == a.get(i));
                from_a2 += usize::from(c2.get(i) == a.get(i));
            }
            // Each child takes ~half its genes from each parent
            // (Binomial(64, 1/2); ±6 sigma is a robust band).
            assert!(
                (8..=56).contains(&from_a1),
                "child1 took {from_a1} genes from a"
            );
            assert!(
                (8..=56).contains(&from_a2),
                "child2 took {from_a2} genes from a"
            );
        }
    }

    #[test]
    fn order_cross_keeps_valid_permutations() {
        let mut rng = StdRng::seed_from_u64(5);
        let a = Permutation::identity(12);
        let b = Permutation::random(12, &mut rng);
        for _ in 0..50 {
            let (c1, c2) = OrderCross.cross(&a, &b, &mut rng);
            assert!(c1.is_valid(), "child1: {:?}", c1.genes());
            assert!(c2.is_valid(), "child2: {:?}", c2.genes());
        }
    }

    #[test]
    fn order_cross_preserves_segment() {
        let mut rng = StdRng::seed_from_u64(6);
        let a = Permutation::identity(10);
        let b = Permutation::random(10, &mut rng);
        // Deterministic segment via fixed inputs: check multiset instead.
        for _ in 0..20 {
            let (c1, _c2) = OrderCross.cross(&a, &b, &mut rng);
            let mut sorted = c1.genes().to_vec();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..10).collect::<Vec<_>>());
        }
    }

    #[test]
    fn partial_matched_keeps_valid_permutations() {
        let mut rng = StdRng::seed_from_u64(7);
        let a = Permutation::identity(12);
        let b = Permutation::random(12, &mut rng);
        for _ in 0..100 {
            let (c1, c2) = PartialMatched.cross(&a, &b, &mut rng);
            assert!(c1.is_valid(), "child1: {:?}", c1.genes());
            assert!(c2.is_valid(), "child2: {:?}", c2.genes());
        }
    }

    #[test]
    fn position_based_keeps_valid_permutations() {
        let mut rng = StdRng::seed_from_u64(8);
        let a = Permutation::identity(10);
        let b = Permutation::random(10, &mut rng);
        let cx = PositionBased::new(4);
        for _ in 0..50 {
            let (c1, c2) = cx.cross(&a, &b, &mut rng);
            assert!(c1.is_valid(), "child1: {:?}", c1.genes());
            assert!(c2.is_valid(), "child2: {:?}", c2.genes());
        }
    }

    #[test]
    fn permutation_crossovers_agree_on_self_cross() {
        let mut rng = StdRng::seed_from_u64(9);
        let p = Permutation::random(8, &mut rng);
        for cx in [
            Box::new(OrderCross) as Box<dyn Cross<Permutation, StdRng>>,
            Box::new(PartialMatched) as Box<dyn Cross<Permutation, StdRng>>,
            Box::new(PositionBased::new(3)) as Box<dyn Cross<Permutation, StdRng>>,
            Box::new(Cycle) as Box<dyn Cross<Permutation, StdRng>>,
            Box::new(HalfUniform) as Box<dyn Cross<Permutation, StdRng>>,
            Box::new(PrefixOrder) as Box<dyn Cross<Permutation, StdRng>>,
        ] {
            let (c1, c2) = cx.cross(&p, &p, &mut rng);
            assert_eq!(
                c1, p,
                "{cx:?} of identical parents must return identical children"
            );
            assert_eq!(c2, p);
        }
    }

    #[test]
    fn cycle_keeps_valid_permutations() {
        let mut rng = StdRng::seed_from_u64(16);
        let a = Permutation::identity(12);
        let b = Permutation::random(12, &mut rng);
        for _ in 0..100 {
            let (c1, c2) = Cycle.cross(&a, &b, &mut rng);
            assert!(c1.is_valid(), "child1: {:?}", c1.genes());
            assert!(c2.is_valid(), "child2: {:?}", c2.genes());
        }
    }

    #[test]
    fn cycle_inherits_whole_cycles() {
        // Deterministic case: a = identity, b = reverse over 0..8. The
        // cycles are the position pairs {0,7}, {1,6}, {2,5}, {3,4}; cycle
        // sources alternate a, b, a, b, so both children are fully
        // determined.
        use crate::genome::Seq;
        let mut rng = StdRng::seed_from_u64(17);
        let a = Permutation::identity(8);
        let b = Permutation::from_genes((0..8).rev().collect());
        let (c1, c2) = Cycle.cross(&a, &b, &mut rng);
        assert_eq!(c1.genes(), &[0, 6, 2, 4, 3, 5, 1, 7]);
        assert_eq!(c2.genes(), &[7, 1, 5, 3, 4, 2, 6, 0]);
    }

    #[test]
    fn half_uniform_preserves_difference_positions() {
        let mut rng = StdRng::seed_from_u64(18);
        let a = Bits::random(24, &mut rng);
        let b = Bits::random(24, &mut rng);
        let diffs = |x: &Bits, y: &Bits| -> Vec<usize> {
            x.genes()
                .iter()
                .zip(y.genes())
                .enumerate()
                .filter(|&(_, (p, q))| p != q)
                .map(|(i, _)| i)
                .collect()
        };
        let parent_diffs = diffs(&a, &b);
        for _ in 0..50 {
            let (c1, c2) = HalfUniform.cross(&a, &b, &mut rng);
            // Swapping positions between the children keeps exactly the
            // same set of positions differing ...
            assert_eq!(diffs(&c1, &c2), parent_diffs);
            // ... and conserves each gene value between the pair.
            assert_eq!(
                c1.count_ones() + c2.count_ones(),
                a.count_ones() + b.count_ones()
            );
        }
    }

    #[test]
    fn new_crossovers_are_seeded() {
        let mut a = StdRng::seed_from_u64(21);
        let mut b = StdRng::seed_from_u64(21);
        let p1 = Permutation::random(8, &mut StdRng::seed_from_u64(22));
        let p2 = Permutation::random(8, &mut StdRng::seed_from_u64(23));
        assert_eq!(Cycle.cross(&p1, &p2, &mut a), Cycle.cross(&p1, &p2, &mut b));
        assert_eq!(
            PrefixOrder.cross(&p1, &p2, &mut a),
            PrefixOrder.cross(&p1, &p2, &mut b)
        );
        // HalfUniform on bits (it may invalidate permutations; see docs).
        let g1 = Bits::random(8, &mut StdRng::seed_from_u64(22));
        let g2 = Bits::random(8, &mut StdRng::seed_from_u64(23));
        assert_eq!(
            HalfUniform.cross(&g1, &g2, &mut a),
            HalfUniform.cross(&g1, &g2, &mut b)
        );
    }
    #[test]
    fn prefix_order_keeps_valid_permutations() {
        let mut rng = StdRng::seed_from_u64(20);
        let a = Permutation::identity(12);
        let b = Permutation::random(12, &mut rng);
        for _ in 0..100 {
            let (c1, c2) = PrefixOrder.cross(&a, &b, &mut rng);
            assert!(c1.is_valid(), "child1: {:?}", c1.genes());
            assert!(c2.is_valid(), "child2: {:?}", c2.genes());
        }
    }

    #[test]
    #[should_panic(expected = "at least 1")]
    fn multi_point_zero_panics() {
        let _ = MultiPoint::new(0);
    }

    #[test]
    fn arithmetic_fixed_alpha_is_convex() {
        let a = Floats::new(vec![0.0, 2.0, -1.0]);
        let b = Floats::new(vec![1.0, 4.0, 3.0]);
        let (c1, c2) =
            Arithmetic::with_alpha(-2.0, 5.0, 0.25).cross(&a, &b, &mut StdRng::seed_from_u64(1));
        // child1 = 0.25a + 0.75b, child2 = 0.75a + 0.25b.
        for (i, (&g, want)) in c1.genes().iter().zip([0.75, 3.5, 2.0]).enumerate() {
            assert!((g - want).abs() < 1e-12, "gene {i}: {g} != {want}");
        }
        for (i, (&g, want)) in c2.genes().iter().zip([0.25, 2.5, 0.0]).enumerate() {
            assert!((g - want).abs() < 1e-12, "gene {i}: {g} != {want}");
        }
    }

    #[test]
    fn arithmetic_reflects_out_of_bounds_children() {
        // Parents outside the operator bounds can blend outside them;
        // the reflection must bring them back into [0, 1].
        let a = Floats::new(vec![2.0]);
        let b = Floats::new(vec![0.0]);
        let (c1, c2) =
            Arithmetic::with_alpha(0.0, 1.0, 0.9).cross(&a, &b, &mut StdRng::seed_from_u64(1));
        // c1 = 1.8 → mirrors to 0.2; c2 = 0.2 stays.
        assert!((c1.get(0) - 0.2).abs() < 1e-12);
        assert!((c2.get(0) - 0.2).abs() < 1e-12);
    }

    #[test]
    fn arithmetic_random_alpha_stays_within_bounds() {
        let mut rng = StdRng::seed_from_u64(2);
        let cx = Arithmetic::new(0.0, 1.0);
        for _ in 0..200 {
            let a = Floats::random_range(0.0, 1.0, 6, &mut rng);
            let b = Floats::random_range(0.0, 1.0, 6, &mut rng);
            let (c1, c2) = cx.cross(&a, &b, &mut rng);
            for c in [&c1, &c2] {
                assert!(c.genes().iter().all(|&g| (0.0..=1.0).contains(&g)));
            }
        }
    }

    #[test]
    fn bounded_crossovers_clone_equal_parents() {
        // Identical parents are (nearly) equal at every gene, so each
        // operator must hand the parents back untouched.
        let a = Floats::random_range(-1.0, 1.0, 8, &mut StdRng::seed_from_u64(3));
        let mut rng = StdRng::seed_from_u64(4);
        let (c1, c2) = Arithmetic::new(-1.0, 1.0).cross(&a, &a, &mut rng);
        assert_eq!(c1, a);
        assert_eq!(c2, a);
        let (c1, c2) = Blend::new(-1.0, 1.0, 0.5).cross(&a, &a, &mut rng);
        assert_eq!(c1, a);
        assert_eq!(c2, a);
        let (c1, c2) = SimulatedBinary::new(-1.0, 1.0, 20.0).cross(&a, &a, &mut rng);
        assert_eq!(c1, a);
        assert_eq!(c2, a);
    }

    #[test]
    fn blend_children_stay_within_bounds() {
        let mut rng = StdRng::seed_from_u64(5);
        let cx = Blend::new(-1.0, 1.0, 0.5);
        for _ in 0..200 {
            let a = Floats::random_range(-1.0, 1.0, 6, &mut rng);
            let b = Floats::random_range(-1.0, 1.0, 6, &mut rng);
            let (c1, c2) = cx.cross(&a, &b, &mut rng);
            for c in [&c1, &c2] {
                assert!(c.genes().iter().all(|&g| (-1.0..=1.0).contains(&g)));
            }
        }
    }

    #[test]
    fn blend_zero_alpha_interpolates_within_parent_span() {
        let mut rng = StdRng::seed_from_u64(6);
        let cx = Blend::new(-10.0, 10.0, 0.0);
        for _ in 0..100 {
            let a = Floats::random_range(-1.0, 1.0, 4, &mut rng);
            let b = Floats::random_range(-1.0, 1.0, 4, &mut rng);
            let (c1, c2) = cx.cross(&a, &b, &mut rng);
            for (i, (&x, &y)) in a.genes().iter().zip(b.genes()).enumerate() {
                let (lo, hi) = if x <= y { (x, y) } else { (y, x) };
                assert!(
                    (lo..=hi).contains(&c1.get(i)) && (lo..=hi).contains(&c2.get(i)),
                    "gene {i} left the parent span"
                );
            }
        }
    }

    #[test]
    fn sbx_children_stay_within_bounds_and_vary() {
        let mut rng = StdRng::seed_from_u64(7);
        let cx = SimulatedBinary::new(-2.0, 2.0, 10.0);
        let mut saw_difference = false;
        for _ in 0..200 {
            let a = Floats::random_range(-2.0, 2.0, 6, &mut rng);
            let b = Floats::random_range(-2.0, 2.0, 6, &mut rng);
            let (c1, c2) = cx.cross(&a, &b, &mut rng);
            for c in [&c1, &c2] {
                assert!(c.genes().iter().all(|&g| (-2.0..=2.0).contains(&g)));
            }
            if c1 != a || c2 != a {
                saw_difference = true;
            }
        }
        assert!(saw_difference, "SBX never moved off the parents");
    }

    #[test]
    fn bounded_crossovers_are_seeded() {
        let a = Floats::random_range(-1.0, 1.0, 8, &mut StdRng::seed_from_u64(8));
        let b = Floats::random_range(-1.0, 1.0, 8, &mut StdRng::seed_from_u64(9));
        let mut x = StdRng::seed_from_u64(10);
        let mut y = StdRng::seed_from_u64(10);
        assert_eq!(
            Arithmetic::new(-1.0, 1.0).cross(&a, &b, &mut x),
            Arithmetic::new(-1.0, 1.0).cross(&a, &b, &mut y)
        );
        assert_eq!(
            Blend::new(-1.0, 1.0, 0.5).cross(&a, &b, &mut x),
            Blend::new(-1.0, 1.0, 0.5).cross(&a, &b, &mut y)
        );
        assert_eq!(
            SimulatedBinary::new(-1.0, 1.0, 20.0).cross(&a, &b, &mut x),
            SimulatedBinary::new(-1.0, 1.0, 20.0).cross(&a, &b, &mut y)
        );
    }

    #[test]
    #[should_panic(expected = "alpha must be in [0, 1]")]
    fn arithmetic_alpha_validated() {
        let _ = Arithmetic::with_alpha(0.0, 1.0, 1.5);
    }

    #[test]
    #[should_panic(expected = "p_alpha must be in [0, 1]")]
    fn blend_alpha_validated() {
        let _ = Blend::new(0.0, 1.0, -0.1);
    }

    #[test]
    #[should_panic(expected = "bounds must be finite")]
    fn bounded_bounds_validated() {
        let _ = Arithmetic::new(f64::NAN, 1.0);
        let _ = SimulatedBinary::new(1.0, 1.0, 10.0);
    }

    #[test]
    #[should_panic(expected = "eta must be positive")]
    fn sbx_zero_eta_panics() {
        let _ = SimulatedBinary::new(0.0, 1.0, 0.0);
    }

    #[test]
    fn cross_fn_runs_the_closure() {
        // The doctest's fixed-pivot tail swap.
        let tail_swap = CrossFn::new(|a: &Bits, b: &Bits, _: &mut StdRng| {
            let mid = a.len() / 2;
            let mut c1 = a.clone();
            let mut c2 = b.clone();
            for i in mid..a.len() {
                c1.set(i, b.get(i));
                c2.set(i, a.get(i));
            }
            (c1, c2)
        });
        let mut rng = StdRng::seed_from_u64(1);
        let a = Bits::from_bools(&[true, true, false, false]);
        let b = Bits::from_bools(&[false, false, true, true]);
        let (c1, c2) = tail_swap.cross(&a, &b, &mut rng);
        assert_eq!(c1, Bits::from_bools(&[true, true, true, true]));
        assert_eq!(c2, Bits::from_bools(&[false, false, false, false]));
    }

    #[test]
    fn cross_fn_debug_is_printable_without_a_closure_bound() {
        let cx = CrossFn::new(|a: &Bits, _: &Bits, _: &mut StdRng| (a.clone(), a.clone()));
        assert!(format!("{cx:?}").contains("CrossFn"));
    }
}
