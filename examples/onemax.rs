//! `OneMax`: maximize the number of set bits in a 24-bit genome.
//!
//! ```text
//! cargo run --example onemax
//! ```

use talgene::prelude::*;

// Bit counts are far below 2^53, so the cast is exact.
#[allow(clippy::cast_precision_loss)]
fn main() {
    // Fitness: higher is better; count the set bits.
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

    let genome = result.best().genome();
    let bits: String = genome
        .genes()
        .iter()
        .map(|&b| if b { '1' } else { '0' })
        .collect();

    println!("best genome : {bits}");
    println!("fitness     : {:>2}/24", genome.count_ones());
    println!("generations : {}", result.generations_run());
    println!("elapsed     : {:.3}s", result.elapsed().as_secs_f64());
}
