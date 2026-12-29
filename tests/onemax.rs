//! End-to-end tests exercising only the public API, like a real user.

// Tests use exactly representable fitness values and small bit counts, so
// strict float comparison and index casts are intentional.
#![allow(clippy::float_cmp, clippy::cast_precision_loss)]

use talgene::prelude::*;

#[test]
fn onemax_converges_to_the_optimum() {
    let fitness = |g: &Bits| g.count_ones() as f64;

    let result = Evolver::random(
        64,
        |rng| Bits::random(24, rng),
        fitness,
        StdRng::seed_from_u64(42),
    )
    .select(Tournament::new(3))
    .cross(SinglePoint)
    .mutate(BitFlip)
    .survive(FitnessSurvival::new(2))
    .max_generations(300)
    .run();

    assert_eq!(*result.best().objective(), 24.0);
    assert_eq!(result.generations_run(), 300);
    // The best individual really is the all-ones genome.
    assert!(result.best().genome().genes().iter().all(|&b| b));
}

#[test]
fn generator_iterator_yields_ordered_generations() {
    let fitness = |g: &Bits| g.count_ones() as f64;
    let evolver = Evolver::random(
        16,
        |rng| Bits::random(8, rng),
        fitness,
        StdRng::seed_from_u64(7),
    )
    .max_generations(12);

    let generations: Vec<_> = evolver.collect();
    assert_eq!(generations.len(), 12);
    for (i, generation) in generations.iter().enumerate() {
        assert_eq!(generation.index(), i);
        assert_eq!(generation.population().len(), 16);
    }
}

#[test]
fn elitism_keeps_the_best_ever_visible() {
    let fitness = |g: &Bits| g.count_ones() as f64;
    let evolver = Evolver::random(
        32,
        |rng| Bits::random(12, rng),
        fitness,
        StdRng::seed_from_u64(5),
    )
    .select(Tournament::new(4))
    .cross(SinglePoint)
    .mutate(BitFlip)
    .survive(FitnessSurvival::new(2))
    .max_generations(60);

    let mut best_ever = f64::NEG_INFINITY;
    for generation in evolver {
        // With elitism, the running best can only improve.
        assert!(*generation.best_ever().objective() >= best_ever);
        best_ever = *generation.best_ever().objective();
        assert!(generation.best_fitness() <= best_ever);
    }
    assert!(best_ever >= 10.0, "12-bit OneMax should get near-optimal");
}

#[test]
fn minimize_adapter_solves_the_sphere_function() {
    // Minimize the sphere cost; talgene maximizes -cost.
    let cost = |g: &Floats| g.genes().iter().map(|x| x * x).sum::<f64>();
    let fitness = minimize(cost);

    let result = Evolver::random(
        48,
        |rng| Floats::random_range(-5.0, 5.0, 6, rng),
        fitness,
        StdRng::seed_from_u64(3),
    )
    .cross(Uniform)
    .mutate(Gaussian::new(0.25))
    .survive(FitnessSurvival::new(2))
    .max_generations(500)
    .run();

    let final_cost = -*result.best().objective();
    assert!(
        final_cost < 1.0,
        "sphere cost should approach 0, got {final_cost}"
    );
}
