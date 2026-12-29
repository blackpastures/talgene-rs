//! 0/1 knapsack end-to-end: a penalty-based fitness (value minus a heavy
//! penalty per unit of excess weight) drives the GA toward feasible,
//! high-value packings. Verified against brute force.

// Small index/value casts are exact here.
#![allow(clippy::cast_precision_loss)]

use talgene::prelude::*;

/// Fitness of a packing: total value minus `PENALTY` per unit of weight
/// over capacity. Infeasible packings stay ranked among themselves, so the
/// gradient points back toward feasibility.
fn penalty_fitness(items: &[(usize, usize)], capacity: usize) -> impl Fn(&Bits) -> f64 {
    const PENALTY: f64 = 10.0;
    move |g: &Bits| {
        let mut weight = 0;
        let mut value = 0;
        for (i, &(w, v)) in items.iter().enumerate() {
            if g.get(i) {
                weight += w;
                value += v;
            }
        }
        let over = weight.saturating_sub(capacity);
        value as f64 - PENALTY * over as f64
    }
}

/// Value of the items packed by `g` (ignoring the capacity).
fn packed_value(items: &[(usize, usize)], g: &Bits) -> usize {
    items
        .iter()
        .enumerate()
        .filter(|(i, _)| g.get(*i))
        .map(|(_, &(_, v))| v)
        .sum()
}

/// Optimal value by exhaustive search (fine for small item counts).
fn brute_force(items: &[(usize, usize)], capacity: usize) -> usize {
    (0..(1usize << items.len()))
        .map(|mask| {
            let mut weight = 0;
            let mut value = 0;
            for (i, &(w, v)) in items.iter().enumerate() {
                if mask & (1 << i) != 0 {
                    weight += w;
                    value += v;
                }
            }
            if weight <= capacity { value } else { 0 }
        })
        .max()
        .unwrap_or(0)
}

#[test]
fn small_instance_reaches_the_optimum() {
    let items = [(2, 3), (3, 4), (4, 5), (5, 8), (9, 10)];
    let capacity = 15;
    let optimum = brute_force(&items, capacity);
    assert_eq!(
        optimum, 20,
        "brute force sanity: items 2+3+4+5 weigh 14 ≤ 15"
    );

    let result = Evolver::random(
        32,
        |rng| Bits::random(items.len(), rng),
        penalty_fitness(&items, capacity),
        StdRng::seed_from_u64(11),
    )
    .select(Tournament::new(3))
    .cross(SinglePoint)
    .mutate(BitFlip)
    .survive(FitnessSurvival::new(2))
    .max_generations(200)
    .run();

    let packed = packed_value(&items, result.best().genome());
    assert_eq!(packed, optimum, "GA must find the optimal packing");
}

#[test]
fn medium_instance_gets_near_optimal() {
    let items = [
        (12, 4),
        (2, 2),
        (1, 1),
        (1, 1),
        (4, 10),
        (8, 9),
        (7, 5),
        (3, 3),
        (6, 6),
        (5, 1),
    ];
    let capacity = 27;
    let optimum = brute_force(&items, capacity);

    let result = Evolver::random(
        60,
        |rng| Bits::random(items.len(), rng),
        penalty_fitness(&items, capacity),
        StdRng::seed_from_u64(23),
    )
    .select(Tournament::new(4))
    .cross(MultiPoint::new(2))
    .mutate(BitFlip)
    .survive(FitnessSurvival::new(3))
    .max_generations(400)
    .run();

    let packed = packed_value(&items, result.best().genome());
    let weight: usize = items
        .iter()
        .enumerate()
        .filter(|(i, _)| result.best().genome().get(*i))
        .map(|(_, &(w, _))| w)
        .sum();
    assert!(weight <= capacity, "the packing must be feasible");
    assert!(
        packed as f64 >= 0.9 * optimum as f64,
        "GA should get within 10% of the optimum ({optimum}), got {packed}"
    );
}

#[test]
fn permutation_encoding_runs_through_the_same_api() {
    // A different encoding through the same evolver: maximize the number
    // of fixed points of a permutation (a trivial but encoding-crossing
    // sanity check).
    let n = 8;
    let fitness = |g: &Permutation| {
        g.genes()
            .iter()
            .enumerate()
            .filter(|&(i, &gene)| gene == i)
            .count() as f64
    };

    let result = Evolver::random(
        32,
        |rng| Permutation::random(n, rng),
        fitness,
        StdRng::seed_from_u64(31),
    )
    .select(Tournament::new(3))
    .cross(OrderCross)
    .mutate(Swap)
    .survive(FitnessSurvival::new(2))
    .max_generations(200)
    .run();

    assert!(
        *result.best().objective() >= 3.0,
        "should find several fixed points, got {}",
        *result.best().objective()
    );
    // The best genome is still a valid permutation.
    assert!(result.best().genome().is_valid());
}
