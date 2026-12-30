//! The [`minimize`] adapter: wrap a cost function (lower is better) so
//! talgene's maximize convention applies.

use crate::genome::Genome;

/// Adapt a minimization objective into talgene's maximize convention.
///
/// Talgene always treats higher fitness as better. Wrap a cost function
/// (lower is better) with [`minimize`] to negate it:
///
/// ```
/// use talgene::prelude::*;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// // Minimize the distance from the origin.
/// let cost = |g: &Floats| g.genes().iter().map(|x| x * x).sum::<f64>();
/// let fitness = minimize(cost); // maximizes -cost
///
/// let rng = StdRng::seed_from_u64(7);
/// let result = Evolver::random(32, |rng| Floats::random_range(-1.0, 1.0, 4, rng), fitness, rng)
///     .cross(Uniform)
///     .mutate(Gaussian::new(0.1))
///     .survive(FitnessSurvival::new(1))
///     .max_generations(100)
///     .run();
///
/// // Cost is non-negative, so the negated fitness is <= 0.
/// assert!(*result.best().objective() <= 0.0);
/// ```
// The returned closure type already carries `#[must_use]`.
pub fn minimize<G, F>(f: F) -> impl Fn(&G) -> f64
where
    G: Genome,
    F: Fn(&G) -> f64,
{
    move |g: &G| -f(g)
}

#[cfg(test)]
mod tests {
    // Tests use exactly representable values, so strict float comparison
    // is intentional.
    #![allow(clippy::float_cmp)]

    use super::*;
    use crate::encoding::Floats;
    use crate::genome::Seq;

    #[test]
    fn minimize_negates_the_objective() {
        let cost = |g: &Floats| g.genes().iter().map(|x| x * x).sum::<f64>();
        let fitness = minimize(cost);
        let g = Floats::new(vec![3.0, 4.0]); // cost 25
        assert_eq!(fitness(&g), -25.0);
    }
}
