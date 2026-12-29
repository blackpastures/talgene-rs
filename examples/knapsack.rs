//! 0/1 knapsack: pack items to maximize value under a weight capacity.
//!
//! Infeasible packings are penalized proportionally to their excess
//! weight, so the GA is steered back toward feasibility.
//!
//! ```text
//! cargo run --example knapsack
//! ```

use talgene::prelude::*;

// Penalty per unit of weight over capacity, heavy enough that any
// infeasible packing loses to every feasible one with positive value.
const PENALTY: f64 = 10.0;

#[allow(clippy::cast_precision_loss)] // item counts and weights are tiny
fn main() {
    // (name, weight, value)
    let items: [(&str, usize, usize); 10] = [
        ("compass", 2, 3),
        ("water", 3, 4),
        ("sandwich", 4, 5),
        ("glucose", 5, 8),
        ("banana", 7, 6),
        ("map", 6, 7),
        ("camera", 8, 9),
        ("journal", 3, 3),
        ("tent", 9, 10),
        ("stove", 4, 4),
    ];
    let capacity = 20usize;

    let result = Evolver::random(
        80,
        |rng| Bits::random(items.len(), rng),
        |g: &Bits| {
            let mut weight = 0;
            let mut value = 0;
            for (i, &(_, w, v)) in items.iter().enumerate() {
                if g.get(i) {
                    weight += w;
                    value += v;
                }
            }
            let over = weight.saturating_sub(capacity);
            value as f64 - PENALTY * over as f64
        },
        StdRng::seed_from_u64(2024),
    )
    .select(Tournament::new(4))
    .cross(SinglePoint)
    .mutate(BitFlip)
    .survive(FitnessSurvival::new(2))
    .max_generations(500)
    .run();

    let best = result.best().genome();
    let mut total_weight = 0;
    let mut total_value = 0;
    println!("packed items:");
    for (i, &(name, w, v)) in items.iter().enumerate() {
        if best.get(i) {
            println!("  {name:<9} weight {w:>3}  value {v:>3}");
            total_weight += w;
            total_value += v;
        }
    }
    println!("total       weight {total_weight:>2}/{capacity}  value {total_value:>2}");
    println!(
        "generations: {}   elapsed: {:.3}s",
        result.generations_run(),
        result.elapsed().as_secs_f64()
    );
}
