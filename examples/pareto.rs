//! Two conflicting objectives over a bitset: reward set bits, penalize
//! adjacent pairs.
//!
//! More set bits raise the first objective, but they also raise the
//! number of adjacent `11` pairs, which lowers the second. No genome
//! wins on both, so the run converges to a Pareto front of trade-off
//! solutions: dense genomes with spread-out bits, or sparser genomes
//! with no pairs at all.
//!
//! ```text
//! cargo run --example pareto
//! ```

use talgene::engine::MultiObjectiveEvolver;
use talgene::operators::ParetoTournament;
use talgene::prelude::*;

/// The two objectives as (set bits, adjacent `11` pairs), counted
/// directly from the genes so the display needs no float casts.
fn profile(g: &Bits) -> (usize, usize) {
    let ones = g.genes().iter().filter(|&&b| b).count();
    let pairs = g.genes().windows(2).filter(|w| w[0] && w[1]).count();
    (ones, pairs)
}

// Bit and pair counts are far below 2^53, so the cast is exact.
#[allow(clippy::cast_precision_loss)]
fn main() {
    // How many front profiles the table shows before folding the rest
    // into a count.
    const SHOWN: usize = 8;

    let objectives = |g: &Bits| {
        let (ones, pairs) = profile(g);
        vec![ones as f64, -(pairs as f64)]
    };

    let result = MultiObjectiveEvolver::random(
        64,
        |rng| Bits::random(16, rng),
        objectives,
        StdRng::seed_from_u64(2024),
    )
    .select(ParetoTournament::new(3))
    .cross(SinglePoint)
    .mutate(BitFlip)
    .max_generations(200)
    .run();

    assert!(
        !result.front().is_empty(),
        "the run must end with a non-empty front"
    );

    // One row per distinct (set bits, pairs) profile, densest first.
    let mut rows: Vec<(usize, usize)> = result
        .front()
        .iter()
        .map(|ind| profile(ind.genome()))
        .collect();
    rows.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    rows.dedup();

    println!(
        "pareto front: {} individuals ({} distinct profiles)",
        result.front().len(),
        rows.len()
    );
    println!("  ones  pairs");
    for (ones, pairs) in rows.iter().take(SHOWN) {
        println!("  {ones:>4}  {pairs:>5}");
    }
    if rows.len() > SHOWN {
        println!("  ... {} more profiles", rows.len() - SHOWN);
    }
    println!(
        "generations: {}   elapsed: {:.3}s",
        result.generations_run(),
        result.elapsed().as_secs_f64()
    );
}
