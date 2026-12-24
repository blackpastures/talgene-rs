//! Serial vs parallel fitness evaluation (requires the `rayon` feature).
//!
//! ```text
//! cargo bench --features rayon --bench parallel
//! ```
//!
//! Without the feature this target compiles to a stub that explains how to
//! enable it, so `cargo bench` and `cargo clippy --all-targets` stay clean
//! in every feature configuration.

// The `criterion_group!`/`criterion_main!` macros expand to undocumented items.
#![allow(missing_docs)]

#[cfg(feature = "rayon")]
use criterion::{Criterion, criterion_group, criterion_main};
#[cfg(feature = "rayon")]
use std::hint::black_box;
#[cfg(feature = "rayon")]
use talgene::prelude::*;

/// A deliberately expensive fitness function, so evaluation dominates and
/// the serial/parallel difference is clearly visible.
#[cfg(feature = "rayon")]
// The accumulator is a wrapped usize far below 2^53, so the cast to f64 is
// exact for every realistic input.
#[allow(clippy::cast_precision_loss)]
fn expensive_fitness(g: &Bits) -> f64 {
    let mut acc = 0usize;
    for i in 0..2_000 {
        acc = acc
            .wrapping_mul(31)
            .wrapping_add(usize::from(g.get(i % g.len())) ^ i);
    }
    acc as f64 / 1e9
}

#[cfg(feature = "rayon")]
fn criterion_bench(c: &mut Criterion) {
    let genomes: Vec<Bits> = {
        let mut rng = StdRng::seed_from_u64(1);
        (0..20_000).map(|_| Bits::random(64, &mut rng)).collect()
    };

    let mut group = c.benchmark_group("evaluate/pop20k_len64");
    // The clone is part of both measured paths below (evaluate takes
    // ownership of the vector), so it dilutes the serial/parallel ratio.
    // Bench it separately to quantify that dilution.
    group.bench_function("clone_only", |b| {
        b.iter(|| {
            black_box(Population::evaluate(
                black_box(genomes.clone()),
                &|_: &Bits| 0.0,
            ))
        });
    });
    group.bench_function("serial", |b| {
        b.iter(|| {
            let pop = Population::evaluate(black_box(genomes.clone()), &expensive_fitness);
            black_box(pop.best_fitness())
        });
    });
    group.bench_function("rayon", |b| {
        b.iter(|| {
            let pop = Population::evaluate_par(black_box(genomes.clone()), &expensive_fitness);
            black_box(pop.best_fitness())
        });
    });
    group.finish();
}

#[cfg(feature = "rayon")]
criterion_group!(benches, criterion_bench);
#[cfg(feature = "rayon")]
criterion_main!(benches);

#[cfg(not(feature = "rayon"))]
fn main() {
    eprintln!("the parallel bench requires the rayon feature:");
    eprintln!("  cargo bench --features rayon --bench parallel");
}
