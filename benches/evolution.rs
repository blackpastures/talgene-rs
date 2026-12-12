//! End-to-end throughput benchmarks: how long a *complete* GA run takes at
//! different problem scales and operator configurations, on a realistic
//! workload. For per-operator costs see `operators.rs`.
//!
//! ```text
//! cargo bench                    # serial fitness evaluation
//! cargo bench --features rayon   # parallel fitness evaluation
//! ```

// Bit counts are far below 2^53, so the usize -> f64 casts are exact.
#![allow(clippy::cast_precision_loss)]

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
            .elitism(2)
            .max_generations(generations)
            .run();
            black_box(result.best().fitness())
        });
    });
}

/// Same `OneMax` workload, but with a different selection operator, to
/// compare selector costs inside a real run.
fn bench_onemax_with_selector<S>(c: &mut Criterion, name: &str, selector: S)
where
    S: Selector<Bits, StdRng> + Copy + Send + Sync + 'static,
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
            .elitism(2)
            .max_generations(100)
            .run();
            black_box(result.best().fitness())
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
                    .elitism(1)
            })
            .migration(ClockwiseMigration::new(0.95))
            .migration_period(5)
            .max_generations(60)
            .run();
            black_box(result.best().fitness())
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
}

criterion_group!(benches, criterion_bench);
criterion_main!(benches);
