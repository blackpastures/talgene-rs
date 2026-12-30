//! Shared numeric helpers for the bounded real-coded operators.
//!
//! The bounded real-coded crossovers and the
//! [`Polynomial`](crate::operator::Polynomial) mutator draw or recombine
//! genes inside a `[lower, upper]` box; the helpers here hold the
//! numeric policies they share: constructor bounds validation, the
//! reflection fold-back for out-of-bounds draws, and the tolerance
//! equality that skips equal gene pairs. Each helper documents its own
//! semantics.

/// Validates the scalar bound pair shared by the bounded real-coded
/// operators ([`Arithmetic`](crate::operator::Arithmetic),
/// [`Blend`](crate::operator::Blend),
/// [`SimulatedBinary`](crate::operator::SimulatedBinary),
/// [`Polynomial`](crate::operator::Polynomial)).
pub(super) const fn validate_bounds(lower: f64, upper: f64) {
    assert!(
        lower.is_finite() && upper.is_finite() && lower < upper,
        "bounds must be finite with lower < upper"
    );
}

/// Mirrors an out-of-bounds value back into `[lower, upper]`.
///
/// Boundary handling for the bounded real-coded operators: draws that
/// fall outside the bounds are folded back in by reflection instead of
/// being clamped or rejected, so the operator's distribution extends
/// smoothly past the edges and no probability mass piles up at the
/// bounds.
///
/// The value is shifted relative to `lower` and wrapped within
/// `2 * (upper - lower)`, one full "bounce" (forth and back) cycle, so
/// values far outside the box land where repeated mirroring would
/// put them.
pub(super) fn mirror_into_bounds(value: f64, lower: f64, upper: f64) -> f64 {
    let span = upper - lower;
    // `rem_euclid` keeps the remainder non-negative on both sides of
    // `lower`, so the bounce cycle works for values below the box too.
    let relative = (value - lower).rem_euclid(2.0 * span);
    if relative > span {
        // Second half of the cycle: reflecting back from `upper`.
        upper - (relative - span)
    } else {
        lower + relative
    }
}

/// Whether `a` and `b` are numerically equal: a relative slack of
/// `1e-9` of the larger magnitude, with an absolute floor of `1e-15`
/// for values near zero.
///
/// The bounded crossover operators skip gene pairs within these
/// tolerances, keeping the parents' values as-is.
pub(super) fn nearly_equal(a: f64, b: f64) -> bool {
    (a - b).abs() <= (1e-9 * a.abs().max(b.abs())).max(1e-15)
}

#[cfg(test)]
mod tests {
    // Tests use exactly representable values, so strict float
    // comparisons are intentional.
    #![allow(clippy::float_cmp)]

    use super::*;

    #[test]
    fn mirror_into_bounds_folds_out_of_bounds_values() {
        // In-bounds values pass through untouched.
        assert_eq!(mirror_into_bounds(0.5, 0.0, 1.0), 0.5);
        assert_eq!(mirror_into_bounds(0.0, 0.0, 1.0), 0.0);
        assert_eq!(mirror_into_bounds(1.0, 0.0, 1.0), 1.0);
        // One bounce: 1.5 mirrors to 0.5, -0.5 wraps through the cycle
        // (relative 1.5 > span) to 0.5.
        assert_eq!(mirror_into_bounds(1.5, 0.0, 1.0), 0.5);
        assert_eq!(mirror_into_bounds(-0.5, 0.0, 1.0), 0.5);
        // Two bounces: 2.5 lands back at 0.5, -1.5 at 0.5.
        assert_eq!(mirror_into_bounds(2.5, 0.0, 1.0), 0.5);
        assert_eq!(mirror_into_bounds(-1.5, 0.0, 1.0), 0.5);
        // Offset box.
        assert_eq!(mirror_into_bounds(7.0, 2.0, 5.0), 3.0);
        assert_eq!(mirror_into_bounds(1.0, 2.0, 5.0), 3.0);
    }

    #[test]
    fn nearly_equal_respects_comparison_tolerances() {
        assert!(nearly_equal(1.0, 1.0));
        assert!(nearly_equal(0.0, 0.0));
        // Within the relative slack.
        assert!(nearly_equal(1.0, 1.0 + 1e-12));
        assert!(nearly_equal(1e6, 1e6 + 1e-4)); // 1e6 * 1e-9 = 1e-3 slack
        // Outside both tolerances.
        assert!(!nearly_equal(1.0, 1.0 + 1e-6));
        assert!(!nearly_equal(0.0, 1e-12)); // below the absolute floor
        assert!(!nearly_equal(1.0, -1.0));
    }

    #[test]
    #[should_panic(expected = "lower < upper")]
    fn validate_bounds_rejects_degenerate() {
        validate_bounds(1.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "lower < upper")]
    fn validate_bounds_rejects_inverted() {
        validate_bounds(2.0, -2.0);
    }
}
