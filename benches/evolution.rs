//! End-to-end throughput benchmarks: how long a complete GA run takes at
//! different problem scales and operator configurations, on a realistic
//! workload. For per-operator costs see `operators.rs`.
//!
//! ```text
//! cargo bench                    # serial fitness evaluation
//! cargo bench --features rayon   # parallel fitness evaluation
//! ```

// Bit counts are far below 2^53, so the usize -> f64 casts are exact.
#![allow(clippy::cast_precision_loss)]
// The `criterion_group!`/`criterion_main!` macros expand to undocumented items.
#![allow(missing_docs)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use talgene::prelude::*;

/// `OneMax` with the standard configuration (tournament, single-point,
/// bit-flip, elitism) at the given problem scale.
fn bench_onemax(c: &mut Criterion, name: &str, bits: usize, population: usize, generations: usize) {
    let fitness = |g: &Bits| g.count_ones() as f64;
    c.bench_function(name, |b| {
        b.iter(|| {
            let result = Evolver::random(
                population,
                |rng| Bits::random(bits, rng),
                black_box(&fitness),
                StdRng::seed_from_u64(42),
            )
            .select(Tournament::new(3))
            .cross(SinglePoint)
            .mutate(BitFlip)
            .survive(FitnessSurvival::new(2))
            .max_generations(generations)
            .run();
            black_box(*result.best().objective())
        });
    });
}

/// Same `OneMax` workload, but with a different selection operator, to
/// compare selector costs inside a real run.
fn bench_onemax_with_selector<S>(c: &mut Criterion, name: &str, selector: S)
where
    S: Select<Bits, StdRng> + Copy + Send + Sync + 'static,
{
    let fitness = |g: &Bits| g.count_ones() as f64;
    c.bench_function(name, |b| {
        b.iter(|| {
            let result = Evolver::random(
                64,
                |rng| Bits::random(24, rng),
                black_box(&fitness),
                StdRng::seed_from_u64(42),
            )
            .select(selector)
            .cross(SinglePoint)
            .mutate(BitFlip)
            .survive(FitnessSurvival::new(2))
            .max_generations(100)
            .run();
            black_box(*result.best().objective())
        });
    });
}

/// Four islands of 16 individuals evolving 24-bit `OneMax` with periodic
/// clockwise migration, versus a single population of the same total size.
fn bench_islands(c: &mut Criterion) {
    let fitness = |g: &Bits| g.count_ones() as f64;
    c.bench_function("islands_4x16_onemax_24bit", |b| {
        b.iter(|| {
            let result = Islands::new(
                4,
                16,
                |rng| Bits::random(24, rng),
                black_box(&fitness),
                StdRng::seed_from_u64(7),
            )
            .configure(|ev| {
                ev.select(Tournament::new(3))
                    .cross(SinglePoint)
                    .mutate(BitFlip)
                    .survive(FitnessSurvival::new(1))
            })
            .migration(Clockwise::new(0.95))
            .migration_period(5)
            .max_generations(60)
            .run();
            black_box(*result.best().objective())
        });
    });
}

/// Native multi-objective run: two conflicting objectives over a bitset.
/// Every generation recomputes the Pareto front of parents + offspring
/// (quadratic in the pool size), which dominates the cost here. Compared
/// across the two built-in vector selectors.
fn bench_multiobjective(c: &mut Criterion) {
    let objectives = |g: &Bits| vec![g.count_ones() as f64, (g.len() - g.count_ones()) as f64];
    c.bench_function("multiobjective_16bit_pop64_pareto_tournament", |b| {
        b.iter(|| {
            let result = MultiObjectiveEvolver::random(
                64,
                |rng| Bits::random(16, rng),
                black_box(&objectives),
                StdRng::seed_from_u64(7),
            )
            .select(ParetoTournament::new(3))
            .cross(SinglePoint)
            .mutate(BitFlip)
            .max_generations(60)
            .run();
            black_box(result.front().len())
        });
    });
    c.bench_function("multiobjective_16bit_pop32_pareto_front", |b| {
        b.iter(|| {
            let result = MultiObjectiveEvolver::random(
                32,
                |rng| Bits::random(16, rng),
                black_box(&objectives),
                StdRng::seed_from_u64(7),
            )
            .select(ParetoFrontSelection)
            .cross(SinglePoint)
            .mutate(BitFlip)
            .max_generations(60)
            .run();
            black_box(result.front().len())
        });
    });
    // The NSGA-II configuration: binary dominance tournament for
    // selection, crowding survival for the environmental step. The
    // survival cost (front ranks plus within-front crowding over the
    // doubled pool) rides along here.
    c.bench_function("multiobjective_16bit_pop64_nsga2", |b| {
        b.iter(|| {
            let result = MultiObjectiveEvolver::random(
                64,
                |rng| Bits::random(16, rng),
                black_box(&objectives),
                StdRng::seed_from_u64(7),
            )
            .select(DominanceTournament)
            .cross(SinglePoint)
            .mutate(BitFlip)
            .survive(CrowdingSurvival)
            .max_generations(60)
            .run();
            black_box(result.front().len())
        });
    });
}

/// Steady-state engine on the same `OneMax` shape: one breeding event per
/// step with worst-1 replacement. The step count is chosen for the same
/// total breeding count as the 100-generation runs above (32 offspring
/// each), so the two engines are directly comparable.
fn bench_steady_state(c: &mut Criterion) {
    let fitness = |g: &Bits| g.count_ones() as f64;
    c.bench_function("steady_state_onemax_24bit_pop64", |b| {
        b.iter(|| {
            let result = SteadyStateEvolver::random(
                64,
                |rng| Bits::random(24, rng),
                black_box(&fitness),
                StdRng::seed_from_u64(42),
            )
            .select(Tournament::new(3))
            .cross(SinglePoint)
            .mutate(BitFlip)
            .replace_worst(1)
            .max_generations(3200)
            .run();
            black_box(*result.best().objective())
        });
    });
}

fn criterion_bench(c: &mut Criterion) {
    bench_onemax(c, "onemax_24bit_pop64", 24, 64, 100);
    bench_onemax(c, "onemax_64bit_pop128", 64, 128, 60);
    bench_onemax(c, "onemax_128bit_pop256", 128, 256, 30);
    bench_onemax_with_selector(c, "onemax_24bit_roulette", Roulette);
    bench_onemax_with_selector(c, "onemax_24bit_stochastic_universal", StochasticUniversal);
    bench_islands(c);
    bench_multiobjective(c);
    bench_steady_state(c);
}

criterion_group!(benches, criterion_bench);
criterion_main!(benches);
