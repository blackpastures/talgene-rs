//! Evolution operators: selection, crossover, mutation, and meta-operators.
//!
//! All operators are plain values implementing small traits, so they are
//! interchangeable and freely composable. The bounded real-coded operators
//! share the bounds-validation and reflection helpers below.

mod crossover;
mod mutation;
mod selection;

pub use crossover::{
    Arithmetic, Blend, Crossover, Cycle, HalfUniform, MultiPoint, OrderCross, PartialMatched,
    PositionBased, PrefixOrder, SimulatedBinary, SinglePoint, Uniform,
};
pub use mutation::{BitFlip, Gaussian, Inversion, Mutator, Polynomial, Redraw, Shuffle, Swap};
pub use selection::{
    Boltzmann, ExponentialRank, LinearRank, Neighborhood, Random, Roulette, Selector,
    StochasticUniversal, Tournament, Truncation,
};

/// Validates the scalar bound pair shared by the bounded real-coded
/// operators ([`Arithmetic`], [`Blend`], [`SimulatedBinary`],
/// [`Polynomial`]).
const fn validate_bounds(lower: f64, upper: f64) {
    assert!(
        lower.is_finite() && upper.is_finite() && lower < upper,
        "bounds must be finite with lower < upper"
    );
}

/// Mirrors an out-of-bounds value back into `[lower, upper]` (the
/// reference implementation's `reflect_boundary`).
///
/// The value is shifted relative to `lower` and wrapped within
/// `2 * (upper - lower)` — one full "bounce" (forth and back) cycle — so
/// values far outside the box land where repeated mirroring would put
/// them.
fn reflect_boundary(value: f64, lower: f64, upper: f64) -> f64 {
    let span = upper - lower;
    // `rem_euclid` matches Python's `%` (non-negative for a positive
    // modulus), which the reference's wrap-around relies on.
    let relative = (value - lower).rem_euclid(2.0 * span);
    if relative > span {
        // Second half of the cycle: reflecting back from `upper`.
        upper - (relative - span)
    } else {
        lower + relative
    }
}

/// Whether `a` and `b` are equal within the reference implementation's
/// tolerances (`math.isclose(rel_tol = 1e-9, abs_tol = 1e-15)`).
///
/// The bounded crossover operators skip gene pairs within these
/// tolerances, keeping the parents' values as-is.
fn nearly_equal(a: f64, b: f64) -> bool {
    (a - b).abs() <= (1e-9 * a.abs().max(b.abs())).max(1e-15)
}
