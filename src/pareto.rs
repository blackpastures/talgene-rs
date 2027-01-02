//! Pareto dominance and front utilities over objective vectors.
//!
//! Every function follows the maximization convention: a larger objective
//! value is better, the same convention as the scalar
//! [`Evolver`](crate::engine::Evolver). Negate minimization objectives per
//! component with [`minimize`](crate::minimize::minimize).
//!
//! The utilities rank the multi-objective search of
//! [`MultiObjectiveEvolver`](crate::engine::MultiObjectiveEvolver) and the
//! Pareto operators: [`ParetoTournament`](crate::operator::ParetoTournament),
//! [`DominanceTournament`](crate::operator::DominanceTournament),
//! [`ParetoFrontSelection`](crate::operator::ParetoFrontSelection),
//! [`ParetoSurvival`](crate::operator::ParetoSurvival) and
//! [`CrowdingSurvival`](crate::operator::CrowdingSurvival).
//! [`front_ranks`] extends [`pareto_front_indices`] to the full dominance
//! hierarchy: every point carries its front rank, rank 0 being the Pareto
//! front. [`crowding_distance`] measures how isolated each point is from
//! its neighbours, the diversity mechanism of NSGA-II. The [`hypervolume`]
//! indicator measures the objective volume a front dominates above a
//! reference point, the standard quality metric of multi-objective search.

use crate::genome::Genome;
use crate::individual::{Individual, Population};

/// Whether `a` dominates `b` under the maximization convention: `a` is at
/// least as good as `b` on every objective and strictly better on at
/// least one.
///
/// Vectors of different lengths never dominate (the comparison is undefined).
///
/// ```
/// use talgene::pareto::dominates;
///
/// assert!(dominates(&[3.0, 2.0], &[2.0, 1.0])); // better on both
/// assert!(dominates(&[2.0, 2.0], &[2.0, 1.0])); // equal + better
/// assert!(!dominates(&[1.0, 1.0], &[1.0, 1.0])); // identical never dominates
/// assert!(!dominates(&[3.0, 1.0], &[1.0, 3.0])); // conflicting objectives
/// ```
#[must_use]
pub fn dominates(a: &[f64], b: &[f64]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    // Single pass with early exit: one comparison per objective instead
    // of two. The negated `>=` is deliberate: it folds the `all(x >= y)`
    // test in NaN-inclusive, because NaN fails `>=` just as it fails
    // the original two-pass form. Rewriting it as `x < y` plus explicit
    // NaN checks would cost extra comparisons for no clarity.
    let mut strictly = false;
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    for (&x, &y) in a.iter().zip(b) {
        if !(x >= y) {
            return false;
        }
        strictly |= x > y;
    }
    strictly
}

/// Indices of the non-dominated points (the Pareto front), in ascending
/// order, under the maximization convention of [`dominates`].
///
/// A finite, non-empty set always has at least one non-dominated point, so the
/// result is never empty. Points with identical objectives do not dominate each
/// other, so duplicates all appear on the front.
///
/// NaN caveat: NaN never compares `>=`/`>`, so an objective vector carrying NaN
/// is dominated by nothing and always lands on the front. Avoid NaN
/// objectives (e.g. repair or penalize them in the fitness function).
///
/// ```
/// use talgene::pareto::pareto_front_indices;
///
/// let objectives = vec![vec![3.0, 1.0], vec![2.0, 2.0], vec![1.0, 1.0]];
/// assert_eq!(pareto_front_indices(&objectives), vec![0, 1]);
/// ```
#[must_use]
pub fn pareto_front_indices(objectives: &[Vec<f64>]) -> Vec<usize> {
    // Borrowed slices: one small vector of pointers against the front
    // scan itself.
    let refs: Vec<&[f64]> = objectives.iter().map(Vec::as_slice).collect();
    pareto_front_indices_refs(&refs)
}

/// Same as [`pareto_front_indices`], over borrowed slices: callers whose
/// objectives already exist somewhere (population members, contestants)
/// borrow them instead of cloning every objective vector into a
/// temporary.
///
/// Forced inline into every call site on purpose: the small-front path
/// (a tournament's k contenders) is dominated by call overhead, and the
/// threshold check below cost that path 14% on the tournament benchmark
/// once the scan moved behind this dispatcher. Inlining recovers all
/// but a couple of percent; the body is one branch and two small
/// calls, so inlining it is free.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn pareto_front_indices_refs(objectives: &[&[f64]]) -> Vec<usize> {
    // The two-objective sweep pays off from mid-size fronts up: below
    // the threshold the double scan's few comparisons beat the sort's
    // setup, which keeps small contender fronts (a tournament's, say)
    // allocation-free.
    if objectives.len() >= SWEEP_MIN_POINTS {
        if let Some(front) = front_indices_two_objectives(objectives) {
            return front;
        }
    }
    front_indices_general(objectives)
}

/// Below this many points the two-objective sweep's sort setup costs
/// more than the general scan saves: small fronts (a tournament's
/// contenders, say) stay on the allocation-free double scan.
const SWEEP_MIN_POINTS: usize = 16;

/// The general O(n^2) scan: index `i` is on the front unless some other
/// point dominates it. The semantics anchor the sweep is tested against,
/// and the fallback for every input the sweep declines (other component
/// counts, NaN components).
///
/// Inlined on purpose: the small-contender path (a tournament of a
/// handful) is dominated by call overhead, and the extraction out of
/// the dispatcher cost it a few percent on the tournament benchmark.
#[inline]
fn front_indices_general(objectives: &[&[f64]]) -> Vec<usize> {
    let n = objectives.len();
    let mut front = Vec::with_capacity(n);
    for i in 0..n {
        // `i` is on the front unless some other point dominates it.
        let dominated = (0..n).any(|j| j != i && dominates(objectives[j], objectives[i]));
        if !dominated {
            front.push(i);
        }
    }
    front
}

/// O(n log n) Pareto front for two-objective, NaN-free inputs: sort by
/// the first objective descending, then sweep in that order, tracking
/// the best second objective of the strictly-greater-x runs and of the
/// current equal-x run. Returns `None` for any other shape (a component
/// count other than two, or a NaN anywhere), leaving the caller to the
/// general scan.
///
/// A point survives unless a strictly-greater-x point carries a second
/// objective at least as large, or another point of the same run is
/// strictly higher. Equal points never dominate each other, so
/// duplicates (including the -0.0/+0.0 pair) all survive, matching
/// [`dominates`].
fn front_indices_two_objectives(objectives: &[&[f64]]) -> Option<Vec<usize>> {
    for point in objectives {
        if point.len() != 2 || point[0].is_nan() || point[1].is_nan() {
            return None;
        }
    }
    let n = objectives.len();
    let mut order: Vec<usize> = (0..n).collect();
    // `total_cmp` orders finite and infinite values alike; the NaN gate
    // above already excluded the values it cannot order.
    order.sort_by(|&a, &b| objectives[b][0].total_cmp(&objectives[a][0]));

    let mut front: Vec<usize> = Vec::with_capacity(n);
    // Best second objective among points with a strictly greater first
    // objective. `None` means "no strictly-greater point yet": the
    // opening run is never dominated from the left, even at -inf.
    let mut best_prev_y: Option<f64> = None;
    let mut pos = 0;
    while pos < n {
        // The run of points whose first objective is numerically equal
        // to this run's x (the -0.0/+0.0 pair included). Within a run
        // the x is uniform, so a point is dominated from inside the run
        // exactly when some other member is strictly higher — the run's
        // maximum decides that, whichever position the point holds.
        let x = objectives[order[pos]][0];
        let mut end = pos;
        let mut run_max_y = f64::NEG_INFINITY;
        // Descending order plus `>=` (NaN already gated out) keeps the
        // run open exactly while the next x is numerically equal.
        while end < n && objectives[order[end]][0] >= x {
            run_max_y = run_max_y.max(objectives[order[end]][1]);
            end += 1;
        }
        for &idx in &order[pos..end] {
            let y = objectives[idx][1];
            let dominated = best_prev_y.is_some_and(|prev| prev >= y) || run_max_y > y;
            if !dominated {
                front.push(idx);
            }
        }
        best_prev_y = Some(best_prev_y.map_or(run_max_y, |prev| prev.max(run_max_y)));
        pos = end;
    }
    // The sweep yields descending-first-objective order; the general
    // scan yields ascending indices, so normalize before returning.
    front.sort_unstable();
    Some(front)
}

/// The non-dominated points themselves (maximization convention), in the order
/// of [`pareto_front_indices`].
///
/// ```
/// use talgene::pareto::pareto_front;
///
/// let objectives = vec![vec![3.0, 1.0], vec![1.0, 1.0], vec![2.0, 2.0]];
/// assert_eq!(pareto_front(&objectives), vec![vec![3.0, 1.0], vec![2.0, 2.0]]);
/// ```
#[must_use]
pub fn pareto_front(objectives: &[Vec<f64>]) -> Vec<Vec<f64>> {
    pareto_front_indices(objectives)
        .into_iter()
        .map(|i| objectives[i].clone())
        .collect()
}

/// Per-point Pareto front rank under the maximization convention of
/// [`dominates`]: rank `0` is the Pareto front, rank `1` the second front
/// (dominated only by rank-0 points), and so on down the dominance
/// hierarchy.
///
/// This is the NSGA-II fast non-dominated sort: front `0` holds the
/// non-dominated points, then each later front is peeled by decrementing
/// the domination count of the points the peeled front dominates. The
/// result is one rank per input point; filtering the rank-`0` points
/// reproduces [`pareto_front_indices`] exactly, NaN inputs included.
///
/// The rank decomposition needs the whole hierarchy, so the two-objective
/// sort sweep (front `0` only) does not apply and the cost is the general
/// O(n^2) pair scan: n(n-1)/2 dominance checks for n points.
///
/// NaN caveat, as in [`pareto_front_indices`]: NaN never compares, so a
/// vector carrying NaN dominates nothing and is dominated by nothing, and
/// always lands on front `0`. Vectors of different lengths never dominate
/// either, so they too stay on front `0`. Avoid NaN objectives.
///
/// ```
/// use talgene::pareto::front_ranks;
///
/// // Two non-dominated points and one they both dominate.
/// let objectives = vec![vec![3.0, 1.0], vec![2.0, 2.0], vec![1.0, 1.0]];
/// assert_eq!(front_ranks(&objectives), vec![0, 0, 1]);
///
/// // A dominance chain ranks strictly deeper.
/// let chain = vec![vec![3.0, 3.0], vec![2.0, 2.0], vec![1.0, 1.0]];
/// assert_eq!(front_ranks(&chain), vec![0, 1, 2]);
/// ```
#[must_use]
pub fn front_ranks(objectives: &[Vec<f64>]) -> Vec<usize> {
    // Borrowed slices: the scan only reads the objectives.
    let refs: Vec<&[f64]> = objectives.iter().map(Vec::as_slice).collect();
    front_ranks_refs(&refs)
}

/// Same as [`front_ranks`], over borrowed slices: callers whose objectives
/// already exist somewhere (a survival pool of parents and offspring)
/// borrow them instead of cloning every objective vector.
pub(crate) fn front_ranks_refs(objectives: &[&[f64]]) -> Vec<usize> {
    let n = objectives.len();
    // `dom_count[i]`: how many points dominate `i`. `dominates_sets[i]`:
    // the points `i` dominates, in ascending index order.
    let mut dom_count = vec![0usize; n];
    let mut dominates_sets: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            if dominates(objectives[i], objectives[j]) {
                dom_count[j] += 1;
                dominates_sets[i].push(j);
            } else if dominates(objectives[j], objectives[i]) {
                dom_count[i] += 1;
                dominates_sets[j].push(i);
            }
        }
    }

    // Peel the fronts: rank 0 is the non-dominated set; a point enters the
    // next front once every point dominating it has been peeled. The
    // dominance relation is acyclic (identical points never dominate), so
    // every point's count reaches zero exactly once and the loop assigns
    // all of them.
    let mut ranks = vec![0usize; n];
    let mut current: Vec<usize> = (0..n).filter(|&i| dom_count[i] == 0).collect();
    let mut rank = 0usize;
    while !current.is_empty() {
        let mut next: Vec<usize> = Vec::new();
        for &i in &current {
            for &j in &dominates_sets[i] {
                dom_count[j] -= 1;
                if dom_count[j] == 0 {
                    next.push(j);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        rank += 1;
        for &j in &next {
            ranks[j] = rank;
        }
        current = next;
    }
    ranks
}

/// NSGA-II crowding distance: how isolated each point is from its
/// neighbours in objective space.
///
/// Per objective, the points are sorted ascending by it and each inner
/// point's distance grows by the normalized gap between its two
/// neighbours, `(next - prev) / range`. The two extreme points of every
/// non-degenerate objective receive `f64::INFINITY`, so the boundary of
/// the trade-off surface is always preserved. Crowding distance is the
/// diversity mechanism of NSGA-II: when a front overflows the
/// population, the points with the smallest distance (the most crowded
/// ones) drop out first.
///
/// Degenerate-objective convention: an objective whose values are all
/// equal (range zero) contributes `0.0` and assigns no infinity,
/// avoiding a division by zero; identical vectors therefore end up at
/// distance `0.0` rather than at the extremes. Vectors carrying NaN
/// never compare (see [`dominates`]), so they receive `NaN` distance and
/// stay out of the other vectors' spacing computation. Vectors of
/// different lengths never compare either, so crowding is computed
/// within each length class.
///
/// Non-finite (but non-NaN) coordinates sort deterministically
/// (`total_cmp` order), but gaps spanning an infinity can overflow to
/// `NaN` or infinity like any f64 arithmetic.
///
/// ```
/// use talgene::pareto::crowding_distance;
///
/// // Both ends of a trade-off front are extremes and carry infinite
/// // crowding; the middle point's distance is the sum of its
/// // normalized neighbour gaps, 1.0 per objective here.
/// let front = vec![vec![3.0, 1.0], vec![2.0, 2.0], vec![1.0, 3.0]];
/// let d = crowding_distance(&front);
/// assert_eq!(d[0], f64::INFINITY);
/// assert_eq!(d[1], 2.0);
/// assert_eq!(d[2], f64::INFINITY);
/// ```
#[must_use]
pub fn crowding_distance(objectives: &[Vec<f64>]) -> Vec<f64> {
    // Borrowed slices: the scan only reads the objectives.
    let refs: Vec<&[f64]> = objectives.iter().map(Vec::as_slice).collect();
    crowding_distance_refs(&refs)
}

/// Same as [`crowding_distance`], over borrowed slices: callers whose
/// objectives already exist somewhere (a survival pool of parents and
/// offspring) borrow them instead of cloning every objective vector.
pub(crate) fn crowding_distance_refs(objectives: &[&[f64]]) -> Vec<f64> {
    let n = objectives.len();
    // NaN-initialized: vectors that never compare keep their NaN.
    let mut distances = vec![f64::NAN; n];
    // Group the input indices by vector length: vectors of different
    // lengths never compare, so each length class gets its own spacing
    // computation. Classes form in first-seen order, members within a
    // class in ascending input index.
    let mut classes: Vec<(usize, Vec<usize>)> = Vec::new();
    for (i, obj) in objectives.iter().enumerate() {
        match classes.iter_mut().find(|(len, _)| *len == obj.len()) {
            Some(class) => class.1.push(i),
            None => classes.push((obj.len(), vec![i])),
        }
    }
    for (_, members) in classes {
        // NaN-carrying vectors never compare: they keep their NaN and
        // stay out of the spacing computation of the rest.
        let comparable: Vec<usize> = members
            .iter()
            .copied()
            .filter(|&i| !objectives[i].iter().any(|v| v.is_nan()))
            .collect();
        if comparable.is_empty() {
            continue;
        }
        let dim = objectives[comparable[0]].len();
        let mut dist = vec![0.0; comparable.len()];
        for m in 0..dim {
            // Ascending by value, ties by input position: a total
            // order, so the sort is deterministic.
            let mut order: Vec<usize> = (0..comparable.len()).collect();
            order.sort_by(|&a, &b| {
                objectives[comparable[a]][m]
                    .total_cmp(&objectives[comparable[b]][m])
                    .then(a.cmp(&b))
            });
            // Values in sorted order: the extremes and the neighbour
            // gaps below read from it.
            let vals: Vec<f64> = order
                .iter()
                .map(|&q| objectives[comparable[q]][m])
                .collect();
            let range = vals[comparable.len() - 1] - vals[0];
            if range == 0.0 {
                // Degenerate objective: contributes 0.0, assigns no
                // infinity (the single-point case falls out: its only
                // value is both its minimum and maximum).
                continue;
            }
            // The extremes of the objective carry infinite crowding.
            dist[order[0]] = f64::INFINITY;
            dist[order[comparable.len() - 1]] = f64::INFINITY;
            // Inner points gain the normalized gap between their
            // neighbours.
            for p in 1..comparable.len() - 1 {
                dist[order[p]] += (vals[p + 1] - vals[p - 1]) / range;
            }
        }
        for (p, &i) in comparable.iter().enumerate() {
            distances[i] = dist[p];
        }
    }
    distances
}

/// Indices of the individuals on the Pareto front of a vector-objective
/// population (maximization convention), in ascending order.
///
/// ```
/// use talgene::pareto::pareto_front_of;
/// use talgene::prelude::*;
///
/// let pop: Population<Bits, Vec<f64>> = Population::new(vec![
///     Individual::new(Bits::new(1), vec![3.0, 1.0]),
///     Individual::new(Bits::new(2), vec![2.0, 2.0]),
///     Individual::new(Bits::new(3), vec![1.0, 1.0]),
/// ]);
/// assert_eq!(pareto_front_of(&pop), vec![0, 1]);
/// ```
#[must_use]
pub fn pareto_front_of<G: Genome>(population: &Population<G, Vec<f64>>) -> Vec<usize> {
    pareto_front_of_pool(population.iter())
}

/// Pareto front of an iterable of individuals (maximization convention).
/// The single extraction path shared by [`pareto_front_of`] and
/// [`ParetoSurvival`](crate::operator::ParetoSurvival).
pub(crate) fn pareto_front_of_pool<'a, G: Genome>(
    pool: impl Iterator<Item = &'a Individual<G, Vec<f64>>>,
) -> Vec<usize> {
    // Borrow the objective slices instead of cloning them: the front
    // computation only reads, and this turns n objective-vector
    // allocations into one slice-reference vector.
    let objectives: Vec<&[f64]> = pool
        .map(|individual| individual.objective().as_slice())
        .collect();
    pareto_front_indices_refs(&objectives)
}

/// The hypervolume indicator: the volume of the objective region that
/// `front` dominates and that dominates `reference`.
///
/// Under the maximization convention the region is the union of the boxes
/// `[reference, p]` over the front points `p` (component-wise, `p >=
/// reference` per dimension; dimensions where a point falls short of the
/// reference contribute nothing). `reference` is the nadir point: pick it
/// component-wise worse than every point of interest, e.g. the worst
/// objectives seen so far. The indicator rewards fronts that are both
/// close to the optimum and spread along the trade-off surface, which is
/// what makes it the standard quality metric of multi-objective
/// optimization.
///
/// Vectors that dominate nothing under the [`dominates`] convention
/// contribute nothing: vectors carrying NaN (NaN never compares) and
/// vectors whose length differs from the reference (the comparison is
/// undefined) are skipped. An empty front yields `0.0`.
///
/// The reference must be non-empty and have only finite coordinates (a
/// NaN or empty reference is invalid input, and the function panics);
/// front points may carry infinities. The sum of products can overflow
/// to infinity like any f64 computation on extreme inputs.
///
/// The cost is a recursive slicing of the last objective, Θ(n^d) for n
/// points in d dimensions: fine for indicator-sized fronts (hundreds of
/// points), but this is a metric, not a search hot path. A dedicated
/// two-objective sweep-style fast path is possible if it ever becomes
/// hot; flagged, not built.
///
/// ```
/// use talgene::pareto::hypervolume;
///
/// // Two conflicting points around a [0, 0] nadir: the union of two
/// // 3 x 1 rectangles minus their overlap.
/// let front = vec![vec![3.0, 1.0], vec![1.0, 3.0]];
/// assert_eq!(hypervolume(&front, &[0.0, 0.0]), 5.0);
///
/// // A single point is the box between it and the reference.
/// let single = vec![vec![2.0, 2.0]];
/// assert_eq!(hypervolume(&single, &[0.0, 0.0]), 4.0);
/// ```
///
/// # Panics
///
/// Panics if `reference` is empty or carries a non-finite coordinate.
#[must_use]
pub fn hypervolume(front: &[Vec<f64>], reference: &[f64]) -> f64 {
    assert!(
        !reference.is_empty(),
        "the reference point needs at least one objective"
    );
    assert!(
        reference.iter().all(|v| v.is_finite()),
        "reference coordinates must be finite"
    );
    // Keep only the vectors that can contribute a region: matching
    // length, no NaN. Everything else dominates nothing (see above).
    let points: Vec<&[f64]> = front
        .iter()
        .map(Vec::as_slice)
        .filter(|p| p.len() == reference.len() && !p.iter().any(|v| v.is_nan()))
        .collect();
    hv_recursive(&points, reference)
}

/// Recursive slicing of the last objective: sort the points by it
/// descending, clip the slice boundaries at the reference, and multiply
/// each slice's width by the (d - 1)-dimensional hypervolume of the
/// prefixes' projections (every point sorted at or above a slice reaches
/// it in the last objective). The base case is one dimension: the best
/// point's excess over the reference.
fn hv_recursive(points: &[&[f64]], reference: &[f64]) -> f64 {
    let n = points.len();
    if n == 0 {
        return 0.0;
    }
    let d = reference.len();
    if d == 1 {
        let best = points
            .iter()
            .map(|p| p[0])
            .fold(f64::NEG_INFINITY, f64::max);
        return (best - reference[0]).max(0.0);
    }
    // Sort by the last objective descending. Ties are irrelevant: the
    // slices between equal values have zero width, and `total_cmp` keeps
    // the order total (-0.0/+0.0 included).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| points[b][d - 1].total_cmp(&points[a][d - 1]));
    // Boundaries in sorted order, clipped at the reference: each is the
    // top of the slice below it. Descending by construction, so every
    // slice width is non-negative.
    let r_last = reference[d - 1];
    let bounds: Vec<f64> = order
        .iter()
        .map(|&i| points[i][d - 1].max(r_last))
        .collect();
    let mut result = 0.0;
    for k in 0..n {
        let upper = bounds[k];
        let lower = if k + 1 < n { bounds[k + 1] } else { r_last };
        let width = upper - lower;
        if width <= 0.0 {
            // A zero-width slice (ties, or points at the reference) adds
            // nothing.
            continue;
        }
        // The slice's coverage is the (d - 1)-dimensional hypervolume of
        // the projections of the points sorted at or above this slice.
        let sub: Vec<&[f64]> = order[..=k]
            .iter()
            .map(|&i| points[i])
            .map(|p| &p[..d - 1])
            .collect();
        result += width * hv_recursive(&sub, &reference[..d - 1]);
    }
    result
}

#[cfg(test)]
mod tests {
    // Tests use exactly representable values, so strict float comparisons
    // are intentional.
    #![allow(clippy::float_cmp, clippy::cast_precision_loss)]

    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::Bits;

    /// A population whose Pareto front is indices 0, 1, 2 (mutually
    /// non-dominated); indices 3 and 4 are dominated by all three.
    fn mixed_pop() -> Population<Bits, Vec<f64>> {
        Population::new(vec![
            Individual::new(
                Bits::from_bools(&[true, false, false, false]),
                vec![3.0, 1.0],
            ),
            Individual::new(
                Bits::from_bools(&[true, true, false, false]),
                vec![2.0, 2.0],
            ),
            Individual::new(Bits::from_bools(&[true, true, true, false]), vec![1.0, 3.0]),
            Individual::new(
                Bits::from_bools(&[false, false, false, false]),
                vec![1.0, 1.0],
            ),
            Individual::new(Bits::new(0), vec![0.5, 0.5]),
        ])
    }

    #[test]
    fn dominance_basics() {
        // Strictly better on every objective.
        assert!(dominates(&[3.0, 2.0], &[2.0, 1.0]));
        // The reverse is false.
        assert!(!dominates(&[2.0, 1.0], &[3.0, 2.0]));
        // Equal on one, better on the other: still dominates.
        assert!(dominates(&[2.0, 2.0], &[2.0, 1.0]));
        // Identical points never dominate (irreflexive).
        assert!(!dominates(&[1.0, 1.0], &[1.0, 1.0]));
        // Conflicting objectives: neither dominates.
        assert!(!dominates(&[3.0, 1.0], &[1.0, 3.0]));
        assert!(!dominates(&[1.0, 3.0], &[3.0, 1.0]));
        // Mismatched lengths never dominate.
        assert!(!dominates(&[1.0], &[1.0, 1.0]));
    }

    #[test]
    fn pareto_front_indices_finds_non_dominated() {
        let objectives = vec![
            vec![3.0, 1.0], // 0: front
            vec![2.0, 2.0], // 1: front
            vec![1.0, 3.0], // 2: front
            vec![1.0, 1.0], // 3: dominated
            vec![0.0, 0.0], // 4: dominated
        ];
        assert_eq!(pareto_front_indices(&objectives), vec![0, 1, 2]);
    }

    #[test]
    fn pareto_front_returns_points() {
        let objectives = vec![vec![3.0, 1.0], vec![1.0, 1.0], vec![2.0, 2.0]];
        assert_eq!(
            pareto_front(&objectives),
            vec![vec![3.0, 1.0], vec![2.0, 2.0]]
        );
    }

    #[test]
    fn all_duplicates_stay_on_front() {
        let objectives = vec![vec![1.0, 1.0], vec![1.0, 1.0], vec![1.0, 1.0]];
        assert_eq!(pareto_front_indices(&objectives), vec![0, 1, 2]);
    }

    #[test]
    fn single_point_is_on_front() {
        assert_eq!(pareto_front_indices(&[vec![5.0]]), vec![0]);
    }

    #[test]
    fn pareto_front_of_population() {
        let pop = mixed_pop();
        // Front is {0,1,2}; indices 3 ([1,1]) and 4 ([0.5,0.5]) are dominated.
        assert_eq!(pareto_front_of(&pop), vec![0, 1, 2]);
    }

    /// The sweep must agree with the general scan on every two-objective
    /// input, ties, duplicates and -0.0 included, at every size: the
    /// direct algorithm call bypasses the dispatch threshold, the routed
    /// calls cover both sides of it.
    #[test]
    fn two_objective_sweep_matches_the_general_scan() {
        let mut rng = StdRng::seed_from_u64(100);
        // A small pool with deliberate duplicates and ties.
        let pool = [-2.0, -1.0, -0.5, 0.0, -0.0, 0.5, 1.0, 1.0];
        for _ in 0..2000 {
            let n = rng.random_range(0..=40);
            let objectives: Vec<Vec<f64>> = (0..n)
                .map(|_| {
                    vec![
                        pool[rng.random_range(0..pool.len())],
                        pool[rng.random_range(0..pool.len())],
                    ]
                })
                .collect();
            let refs: Vec<&[f64]> = objectives.iter().map(Vec::as_slice).collect();
            let general = front_indices_general(&refs);
            assert_eq!(
                front_indices_two_objectives(&refs),
                Some(general.clone()),
                "sweep diverged on {objectives:?}"
            );
            assert_eq!(pareto_front_indices_refs(&refs), general);
            assert_eq!(pareto_front_indices(&objectives), general);
        }
    }

    /// Mixed component counts and NaN components stay consistent with
    /// the general scan, which carries the documented NaN semantics.
    #[test]
    fn mixed_shape_inputs_stay_consistent_with_the_general_scan() {
        let mut rng = StdRng::seed_from_u64(101);
        let pool = [-1.0, 0.0, 1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for _ in 0..500 {
            let n = rng.random_range(0..=20);
            let objectives: Vec<Vec<f64>> = (0..n)
                .map(|_| {
                    let len = rng.random_range(1..=3);
                    (0..len)
                        .map(|_| pool[rng.random_range(0..pool.len())])
                        .collect()
                })
                .collect();
            let refs: Vec<&[f64]> = objectives.iter().map(Vec::as_slice).collect();
            let general = front_indices_general(&refs);
            assert_eq!(pareto_front_indices_refs(&refs), general);
            assert_eq!(pareto_front_indices(&objectives), general);
        }

        // The NaN caveat, pinned: [3, 1] dominates [1, 1], but neither
        // NaN vector dominates or is dominated, so indices 0, 1 and 3
        // stay on the front.
        let objectives = vec![
            vec![3.0, 1.0],
            vec![f64::NAN, 2.0],
            vec![1.0, 1.0],
            vec![2.0, f64::NAN],
        ];
        assert_eq!(pareto_front_indices(&objectives), vec![0, 1, 3]);
    }

    /// ±inf components are sweep-eligible (only NaN falls back), and the
    /// sweep agrees with the general scan on them.
    #[test]
    fn infinite_objectives_sweep_agrees_with_the_general_scan() {
        // 16 points to clear the dispatch threshold: the first objective
        // carries infinities, the second a trade-off, plus dominated
        // padding.
        let mut objectives: Vec<Vec<f64>> = vec![
            vec![f64::INFINITY, 0.0],
            vec![5.0, 10.0],
            vec![5.0, -10.0],
            vec![3.0, 3.0],
        ];
        objectives.extend((0..12).map(|_| vec![0.0, 0.0]));
        let refs: Vec<&[f64]> = objectives.iter().map(Vec::as_slice).collect();
        let general = front_indices_general(&refs);
        assert_eq!(general, vec![0, 1]);
        assert_eq!(pareto_front_indices_refs(&refs), general);
    }

    #[test]
    fn front_ranks_decomposes_the_hierarchy() {
        // Two non-dominated points and one they both dominate.
        let objectives = vec![vec![3.0, 1.0], vec![2.0, 2.0], vec![1.0, 1.0]];
        assert_eq!(front_ranks(&objectives), vec![0, 0, 1]);

        // A dominance chain ranks strictly deeper.
        let chain = vec![vec![3.0, 3.0], vec![2.0, 2.0], vec![1.0, 1.0]];
        assert_eq!(front_ranks(&chain), vec![0, 1, 2]);

        // Three objectives: two conflicting ends dominate the origin
        // point, which peels to rank 1.
        let three = vec![
            vec![4.0, 0.0, 0.0],
            vec![0.0, 4.0, 0.0],
            vec![0.0, 0.0, 0.0],
        ];
        assert_eq!(front_ranks(&three), vec![0, 0, 1]);
    }

    #[test]
    fn front_ranks_edge_shapes() {
        // Empty input and a single point.
        assert_eq!(front_ranks(&[]), Vec::<usize>::new());
        assert_eq!(front_ranks(&[vec![1.0]]), vec![0]);

        // Duplicates never dominate each other: all rank 0.
        let dups = vec![vec![1.0, 2.0], vec![1.0, 2.0], vec![1.0, 2.0]];
        assert_eq!(front_ranks(&dups), vec![0, 0, 0]);

        // NaN never compares: it dominates nothing and is dominated by
        // nothing, so every NaN-carrying vector stays on front 0.
        let nan = vec![vec![f64::NAN, 1.0], vec![1.0, 1.0], vec![2.0, f64::NAN]];
        assert_eq!(front_ranks(&nan), vec![0, 0, 0]);

        // Different lengths never dominate: all rank 0.
        let mixed_len = vec![vec![1.0], vec![1.0, 1.0], vec![0.5, 0.5, 0.5]];
        assert_eq!(front_ranks(&mixed_len), vec![0, 0, 0]);
    }

    /// Rank-0 points must reproduce `pareto_front_indices` exactly, and
    /// every point of rank r > 0 must be dominated by a point of rank
    /// exactly r - 1 (the peel that emptied its count), on random inputs
    /// with duplicates, NaN, infinities and mixed lengths, at sizes on
    /// both sides of the sweep threshold.
    #[test]
    fn front_ranks_agree_with_pareto_front_indices() {
        let mut rng = StdRng::seed_from_u64(102);
        let pool = [-1.0, 0.0, 1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for _ in 0..500 {
            let n = rng.random_range(0..=20);
            let objectives: Vec<Vec<f64>> = (0..n)
                .map(|_| {
                    let len = rng.random_range(1..=3);
                    (0..len)
                        .map(|_| pool[rng.random_range(0..pool.len())])
                        .collect()
                })
                .collect();
            let refs: Vec<&[f64]> = objectives.iter().map(Vec::as_slice).collect();
            let ranks = front_ranks_refs(&refs);

            let front_from_ranks: Vec<usize> = (0..n).filter(|&i| ranks[i] == 0).collect();
            assert_eq!(front_from_ranks, pareto_front_indices(&objectives));

            for (i, &rank) in ranks.iter().enumerate() {
                if rank > 0 {
                    assert!(
                        (0..n)
                            .any(|j| ranks[j] == rank - 1
                                && dominates(&objectives[j], &objectives[i])),
                        "rank-{rank} point {i} lacks a dominator of rank {}",
                        rank - 1
                    );
                }
            }
        }
    }

    /// Brute-force reference for the property test: inclusion-exclusion
    /// over point subsets. Each subset's box intersection is `[reference,
    /// component-wise minimum]`, and the alternating sum of the boxes'
    /// volumes is the union's. Exact for small inputs; exponential in the
    /// point count, which the test keeps at six or fewer.
    fn hypervolume_inclusion_exclusion(points: &[Vec<f64>], reference: &[f64]) -> f64 {
        let d = reference.len();
        let n = points.len();
        let mut total = 0.0;
        for mask in 1..(1usize << n) {
            let mut vol = 1.0;
            for k in 0..d {
                let mut m = f64::INFINITY;
                for (i, p) in points.iter().enumerate() {
                    if mask >> i & 1 == 1 {
                        m = m.min(p[k]);
                    }
                }
                vol *= (m - reference[k]).max(0.0);
            }
            // Odd-sized subsets add, even-sized subtract.
            let sign = if mask.count_ones() % 2 == 1 {
                1.0
            } else {
                -1.0
            };
            total += sign * vol;
        }
        total
    }

    #[test]
    fn hypervolume_known_values() {
        // A single point: the box between it and the reference.
        assert_eq!(hypervolume(&[vec![2.0, 2.0]], &[0.0, 0.0]), 4.0);
        // Two conflicting points: 3 + 3 - 1.
        assert_eq!(
            hypervolume(&[vec![3.0, 1.0], vec![1.0, 3.0]], &[0.0, 0.0]),
            5.0
        );
        // A dominated point adds nothing.
        assert_eq!(
            hypervolume(&[vec![2.0, 2.0], vec![1.0, 1.0]], &[0.0, 0.0]),
            4.0
        );
        // A negative reference grows the box in both directions.
        assert_eq!(hypervolume(&[vec![2.0, 2.0]], &[-1.0, -1.0]), 9.0);
        // Points below the reference contribute nothing.
        assert_eq!(hypervolume(&[vec![5.0, -1.0]], &[0.0, 0.0]), 0.0);
        // An empty front.
        assert_eq!(hypervolume(&[], &[0.0, 0.0]), 0.0);
        // Three objectives: the box decomposes along the third.
        assert_eq!(hypervolume(&[vec![2.0, 2.0, 2.0]], &[0.0, 0.0, 0.0]), 8.0);
    }

    #[test]
    fn hypervolume_skips_undefined_vectors() {
        // NaN vectors dominate nothing, so they contribute nothing.
        let front = vec![vec![2.0, 2.0], vec![f64::NAN, 1.0]];
        assert_eq!(hypervolume(&front, &[0.0, 0.0]), 4.0);
        // Length mismatch: the comparison is undefined, skip.
        let front = vec![vec![2.0, 2.0], vec![1.0, 1.0, 1.0]];
        assert_eq!(hypervolume(&front, &[0.0, 0.0]), 4.0);
    }

    /// The slicing recursion must match the inclusion-exclusion reference
    /// on random inputs across one to three objectives, negatives,
    /// duplicates and zeros included. Exactly representable values keep
    /// the comparison strict.
    #[test]
    fn hypervolume_matches_inclusion_exclusion() {
        let mut rng = StdRng::seed_from_u64(103);
        let pool = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
        for _ in 0..2000 {
            let d = rng.random_range(1..=3);
            let n = rng.random_range(0..=6);
            let reference: Vec<f64> = (0..d)
                .map(|_| pool[rng.random_range(0..pool.len())])
                .collect();
            let front: Vec<Vec<f64>> = (0..n)
                .map(|_| {
                    (0..d)
                        .map(|_| pool[rng.random_range(0..pool.len())])
                        .collect()
                })
                .collect();
            assert_eq!(
                hypervolume(&front, &reference),
                hypervolume_inclusion_exclusion(&front, &reference),
                "d={d} n={n} front={front:?} reference={reference:?}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "at least one objective")]
    fn hypervolume_rejects_an_empty_reference() {
        let _ = hypervolume(&[], &[]);
    }

    #[test]
    #[should_panic(expected = "must be finite")]
    fn hypervolume_rejects_a_nan_reference() {
        let _ = hypervolume(&[vec![1.0, 1.0]], &[f64::NAN, 0.0]);
    }

    #[test]
    fn crowding_distance_known_values() {
        // A three-point trade-off front: both ends are extremes, the
        // middle point gains one normalized gap per objective.
        let front = vec![vec![3.0, 1.0], vec![2.0, 2.0], vec![1.0, 3.0]];
        let d = crowding_distance(&front);
        assert_eq!(d[0], f64::INFINITY);
        assert_eq!(d[1], 2.0);
        assert_eq!(d[2], f64::INFINITY);

        // A five-point line (sum 6, maximization): the ends are the
        // extremes, every inner point gains 0.5 per objective.
        let line: Vec<Vec<f64>> = (0..5)
            .map(|i| vec![f64::from(i + 1), f64::from(5 - i)])
            .collect();
        let d = crowding_distance(&line);
        assert_eq!(d[0], f64::INFINITY);
        assert_eq!(d[1], 1.0);
        assert_eq!(d[2], 1.0);
        assert_eq!(d[3], 1.0);
        assert_eq!(d[4], f64::INFINITY);

        // An extreme in any objective wins over an inner gap: index 1
        // is inner on objective 0 (gap 0.5) but the maximum of
        // objective 1, so it carries infinity, while index 2 is inner
        // on both objectives and keeps the sum of its two normalized
        // gaps (0.75 + 0.875).
        let spread = vec![
            vec![0.0, 2.0],
            vec![1.0, 9.0],
            vec![2.0, 4.0],
            vec![4.0, 1.0],
        ];
        let d = crowding_distance(&spread);
        assert_eq!(d[0], f64::INFINITY);
        assert_eq!(d[1], f64::INFINITY);
        assert_eq!(d[2], 1.625);
        assert_eq!(d[3], f64::INFINITY);
    }

    #[test]
    fn crowding_distance_degenerate_objectives_stay_finite() {
        // Identical vectors: every objective is degenerate (range
        // zero), so everything stays at 0.0 with no infinity.
        let dups = vec![vec![1.0, 2.0], vec![1.0, 2.0], vec![1.0, 2.0]];
        assert_eq!(crowding_distance(&dups), vec![0.0, 0.0, 0.0]);

        // One degenerate objective contributes nothing; the other still
        // spaces the points.
        let flat = vec![vec![1.0, 7.0], vec![2.0, 7.0], vec![3.0, 7.0]];
        let d = crowding_distance(&flat);
        assert_eq!(d[0], f64::INFINITY);
        assert_eq!(d[1], 1.0);
        assert_eq!(d[2], f64::INFINITY);
    }

    #[test]
    fn crowding_distance_nan_vectors_are_quarantined() {
        // The NaN vector gets NaN distance and stays out of the other
        // vectors' spacing computation: the three clean vectors get the
        // same distances they would without it.
        let front = vec![
            vec![1.0, 0.0],
            vec![2.0, 0.0],
            vec![3.0, 0.0],
            vec![f64::NAN, 5.0],
        ];
        let d = crowding_distance(&front);
        assert_eq!(d[0], f64::INFINITY);
        assert_eq!(d[1], 1.0);
        assert_eq!(d[2], f64::INFINITY);
        assert!(d[3].is_nan());
    }

    #[test]
    fn crowding_distance_groups_length_classes() {
        // Vectors of different lengths never compare: the two-objective
        // pair spaces itself, and the single one-objective vector is a
        // degenerate class of one.
        let mixed = vec![vec![1.0, 1.0], vec![2.0, 2.0], vec![3.0]];
        let d = crowding_distance(&mixed);
        assert_eq!(d[0], f64::INFINITY);
        assert_eq!(d[1], f64::INFINITY);
        assert_eq!(d[2], 0.0);
    }

    #[test]
    fn crowding_distance_edge_shapes() {
        // Empty input, and a single vector (its only value is both its
        // minimum and maximum: every objective is degenerate).
        assert_eq!(crowding_distance(&[]), Vec::<f64>::new());
        assert_eq!(crowding_distance(&[vec![1.0]]), vec![0.0]);
    }
}
