//! Serialization tests for the `serde` feature: every encoding, an
//! [`Individual`], a whole [`Population`], and a mid-run save/resume cycle.

#![cfg(feature = "serde")]
// Fitness values here are integer counts and JSON round-trips f64 exactly,
// so strict float comparison is intentional; bit counts are far below 2^53.
#![allow(clippy::float_cmp, clippy::cast_precision_loss)]

use talgene::prelude::*;

#[test]
fn bits_round_trip() {
    let bits = Bits::from_bools(&[true, false, false, true, true]);
    let json = serde_json::to_string(&bits).unwrap();
    let restored: Bits = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, bits);
}

#[test]
fn floats_round_trip() {
    let floats = Floats::new(vec![-1.5, 0.0, 2.25, std::f64::consts::PI]);
    let json = serde_json::to_string(&floats).unwrap();
    let restored: Floats = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, floats);
}

#[test]
fn permutation_round_trip() {
    let perm = Permutation::new(vec![3, 0, 4, 1, 2]);
    let json = serde_json::to_string(&perm).unwrap();
    let restored: Permutation = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, perm);
}

#[test]
fn individual_round_trip() {
    let individual = Individual::new(Bits::from_bools(&[true, false, true]), 2.0);
    let json = serde_json::to_string(&individual).unwrap();
    let restored: Individual<Bits> = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.genome(), individual.genome());
    assert_eq!(*restored.objective(), *individual.objective());
}

#[test]
fn population_round_trip() {
    let population = Population::new(vec![
        Individual::new(Permutation::new(vec![1, 0]), 1.0),
        Individual::new(Permutation::new(vec![0, 1]), 2.0),
    ]);
    let json = serde_json::to_string(&population).unwrap();
    let restored: Population<Permutation> = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.len(), population.len());
    for (a, b) in restored.iter().zip(population.iter()) {
        assert_eq!(a.genome(), b.genome());
        assert_eq!(*a.objective(), *b.objective());
    }
    assert_eq!(
        *restored.fittest().objective(),
        *population.fittest().objective()
    );
}

#[test]
fn mid_run_save_and_resume() {
    let fitness = |g: &Bits| g.count_ones() as f64;

    let mut evolver = Evolver::random(
        32,
        |rng| Bits::random(16, rng),
        fitness,
        StdRng::seed_from_u64(11),
    )
    .select(Tournament::new(3))
    .cross(SinglePoint)
    .mutate(BitFlip)
    .max_generations(40);

    for _ in 0..5 {
        evolver.next();
    }
    let saved = serde_json::to_string(evolver.population()).unwrap();
    let best_before = evolver.population().best_fitness();

    // A fresh process would deserialize the population and rebuild the
    // evolver around it; the restored run must be equivalent.
    let restored: Population<Bits> = serde_json::from_str(&saved).unwrap();
    assert_eq!(restored.len(), evolver.population().len());
    for (a, b) in restored.iter().zip(evolver.population().iter()) {
        assert_eq!(a.genome(), b.genome());
        assert_eq!(*a.objective(), *b.objective());
    }

    // Elitism guarantees the restored best individual survives every
    // generation, so the resumed run can only improve on it.
    let resumed = Evolver::new(restored, fitness, StdRng::seed_from_u64(99))
        .survive(FitnessSurvival::new(2))
        .max_generations(200);
    let result = resumed.run();
    assert!(*result.best().objective() >= best_before);
}
