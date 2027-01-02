//! NSGA-II end to end: the algorithm in display, mapped to the talgene
//! mechanisms that implement each step.
//!
//! NSGA-II (Deb, Pratap, Agarwal and Meyarivan, "A fast and elitist
//! multiobjective genetic algorithm: NSGA-II", IEEE Transactions on
//! Evolutionary Computation, 2002) runs the classic generational loop
//! with two dominance-based mechanisms replacing the scalar fitness
//! ordering. Every step of the algorithm is a talgene value:
//!
//! ```text
//! NSGA-II step                      talgene mechanism
//! ------------------------------------------------------------------------
//! breed a generation of offspring   MultiObjectiveEvolver loop, gated by
//!                                   crossover_rate / mutation_rate
//! pick parents by dominance         DominanceTournament: two random
//!                                   contenders, the dominated one loses
//! rank the parents+offspring pool   pareto::front_ranks, inside
//!                                   CrowdingSurvival
//! spread within each front          pareto::crowding_distance, inside
//!                                   CrowdingSurvival
//! form the next generation          CrowdingSurvival: rank ascending,
//!                                   crowding descending, pool order
//! ```
//!
//! The problem is the ones-vs-pairs conflict of `examples/pareto.rs` at
//! the same population size and seed, so the two front tables are
//! directly comparable: same objectives, same budget, different
//! mechanisms. The default multi-objective run keeps the Pareto front
//! and fills the remaining slots uniformly; this run orders the pool by
//! front rank and crowding distance instead, so a front that overflows
//! the population keeps its most spread-out members.
//!
//! ```text
//! cargo run --example nsga2
//! ```

use talgene::engine::MultiObjectiveEvolver;
use talgene::operator::{CrowdingSurvival, DominanceTournament};
use talgene::pareto::{crowding_distance, front_ranks};
use talgene::prelude::*;

/// How many front profiles the table shows before folding the rest
/// into a count.
const SHOWN: usize = 8;

/// The two objectives as (set bits, adjacent `11` pairs), counted
/// directly from the genes so the display needs no float casts.
fn profile(g: &Bits) -> (usize, usize) {
    let ones = g.genes().iter().filter(|&&b| b).count();
    let pairs = g.genes().windows(2).filter(|w| w[0] && w[1]).count();
    (ones, pairs)
}

/// Print one run's front as a profile table, densest first.
fn print_front(front: &[Individual<Bits, Vec<f64>>]) {
    // One row per distinct (set bits, pairs) profile, densest first.
    let mut rows: Vec<(usize, usize)> = front.iter().map(|ind| profile(ind.genome())).collect();
    rows.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    rows.dedup();

    println!(
        "pareto front: {} individuals ({} distinct profiles)",
        front.len(),
        rows.len()
    );
    println!("  ones  pairs");
    for (ones, pairs) in rows.iter().take(SHOWN) {
        println!("  {ones:>4}  {pairs:>5}");
    }
    if rows.len() > SHOWN {
        println!("  ... {} more profiles", rows.len() - SHOWN);
    }
}

// Bit and pair counts are far below 2^53, so the cast is exact.
#[allow(clippy::cast_precision_loss)]
fn main() {
    let objectives = |g: &Bits| {
        let (ones, pairs) = profile(g);
        vec![ones as f64, -(pairs as f64)]
    };

    // NSGA-II: dominance tournament selection, crowding survival.
    let result = MultiObjectiveEvolver::random(
        64,
        |rng| Bits::random(16, rng),
        objectives,
        StdRng::seed_from_u64(2024),
    )
    .select(DominanceTournament)
    .cross(SinglePoint)
    .mutate(BitFlip)
    .survive(CrowdingSurvival)
    .max_generations(200)
    .run();

    assert!(
        !result.front().is_empty(),
        "the run must end with a non-empty front"
    );

    print_front(result.front());
    println!(
        "  generations: {}   elapsed: {:.3}s",
        result.generations_run(),
        result.elapsed().as_secs_f64()
    );

    // The same utilities CrowdingSurvival uses internally, applied to
    // the final population: front ranks decide who survives, crowding
    // distances order the members within a front.
    let population = result.generation().population();
    let final_objectives: Vec<Vec<f64>> =
        population.iter().map(|i| i.objective().clone()).collect();
    let ranks = front_ranks(&final_objectives);
    let max_rank = ranks.iter().max().copied().unwrap_or(0);
    println!();
    println!("the final population, ranked as CrowdingSurvival sees it:");
    for rank in 0..=max_rank {
        let count = ranks.iter().filter(|&&r| r == rank).count();
        println!("  rank {rank}: {count} of {} individuals", ranks.len());
    }
    // The rank-0 members are the front the survival operator keeps:
    // their crowding distances mark the trade-off boundary with
    // infinite values and order the rest by spread.
    let front: Vec<Vec<f64>> = (0..final_objectives.len())
        .filter(|&i| ranks[i] == 0)
        .map(|i| final_objectives[i].clone())
        .collect();
    let crowding = crowding_distance(&front);
    let extremes = crowding.iter().filter(|&&d| d.is_infinite()).count();
    println!("  rank 0 crowding: {extremes} extremes at infinity hold the trade-off boundary");
}
