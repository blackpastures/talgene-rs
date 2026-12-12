//! Per-operator micro-benchmarks: the cost of a single selection, crossover,
//! mutation, or diversity measurement on fixed data. Use `evolution.rs` for
//! end-to-end run times.

// Fitness values and bit/gene counts here are far below 2^53, so the usize
// -> f64 casts are exact for every realistic input.
#![allow(clippy::cast_precision_loss)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use talgene::prelude::*;

/// Operations per measured iteration — keeps per-call overhead small
/// relative to the operator itself.
const OPS: usize = 256;

type SelectorCase = (&'static str, Box<dyn Selector<Bits, StdRng>>);
type BitsCrossoverCase = (&'static str, Box<dyn Crossover<Bits, StdRng>>);
type PermutationCrossoverCase = (&'static str, Box<dyn Crossover<Permutation, StdRng>>);
type BitsMutatorCase = (&'static str, Box<dyn Mutator<Bits, StdRng>>);

fn bits_population(size: usize, len: usize) -> Population<Bits> {
    let mut rng = StdRng::seed_from_u64(1);
    Population::random(
        size,
        |rng| Bits::random(len, rng),
        &|g: &Bits| g.count_ones() as f64,
        &mut rng,
    )
}

fn permutation_population(size: usize, len: usize) -> Population<Permutation> {
    let mut rng = StdRng::seed_from_u64(2);
    Population::random(
        size,
        |rng| Permutation::random(len, rng),
        &|p: &Permutation| p.len() as f64,
        &mut rng,
    )
}

fn bench_selection(c: &mut Criterion) {
    let population = bits_population(64, 32);
    let selectors: Vec<SelectorCase> = vec![
        ("random", Box::new(Random)),
        ("tournament3", Box::new(Tournament::new(3))),
        ("roulette", Box::new(Roulette)),
        ("linear_rank", Box::new(LinearRank::new(2.0, 0.5))),
        ("boltzmann", Box::new(Boltzmann::new(0.5))),
        ("truncation_top32", Box::new(Truncation::new(32))),
        ("stochastic_universal", Box::new(StochasticUniversal)),
    ];
    let mut group = c.benchmark_group("selection/pop64_len32");
    for (name, selector) in selectors {
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut rng = StdRng::seed_from_u64(3);
                let mut sum = 0.0f64;
                for _ in 0..OPS {
                    let chosen = selector.select(black_box(&population), &mut rng);
                    sum += chosen.fitness();
                }
                black_box(sum)
            });
        });
    }
    group.finish();
}

fn bench_crossover_bits(c: &mut Criterion) {
    let population = bits_population(64, 64);
    let parents: Vec<(&Bits, &Bits)> = population
        .individuals()
        .iter()
        .zip(population.individuals().iter().skip(1))
        .map(|(a, b)| (a.genome(), b.genome()))
        .collect();
    let crossovers: Vec<BitsCrossoverCase> = vec![
        ("single_point", Box::new(SinglePoint)),
        ("uniform", Box::new(Uniform)),
        ("multi_point_2", Box::new(MultiPoint::new(2))),
    ];
    let mut group = c.benchmark_group("crossover/bits_len64");
    for (name, crossover) in crossovers {
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut rng = StdRng::seed_from_u64(4);
                let mut sum = 0.0f64;
                for &(a, b) in black_box(&parents) {
                    let (x, y) = crossover.cross(a, b, &mut rng);
                    sum += x.count_ones() as f64 + y.count_ones() as f64;
                }
                black_box(sum)
            });
        });
    }
    group.finish();
}

fn bench_crossover_permutation(c: &mut Criterion) {
    let population = permutation_population(64, 32);
    let parents: Vec<(&Permutation, &Permutation)> = population
        .individuals()
        .iter()
        .zip(population.individuals().iter().skip(1))
        .map(|(a, b)| (a.genome(), b.genome()))
        .collect();
    let crossovers: Vec<PermutationCrossoverCase> = vec![
        ("order_cross", Box::new(OrderCross)),
        ("partial_matched", Box::new(PartialMatched)),
        ("position_based_2", Box::new(PositionBased::new(2))),
    ];
    let mut group = c.benchmark_group("crossover/permutation_len32");
    for (name, crossover) in crossovers {
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut rng = StdRng::seed_from_u64(5);
                let mut sum = 0usize;
                for &(a, b) in black_box(&parents) {
                    let (x, y) = crossover.cross(a, b, &mut rng);
                    sum += x.genes()[0] + y.genes()[0];
                }
                black_box(sum)
            });
        });
    }
    group.finish();
}

fn bench_mutation(c: &mut Criterion) {
    let population = bits_population(64, 64);
    let genomes: Vec<&Bits> = population.iter().map(Individual::genome).collect();
    let mutators: Vec<BitsMutatorCase> = vec![
        ("bit_flip", Box::new(BitFlip)),
        ("swap", Box::new(Swap)),
        ("shuffle_25pct", Box::new(Shuffle::new(0.25))),
        ("inversion", Box::new(Inversion)),
    ];
    let mut group = c.benchmark_group("mutation/bits_len64");
    for (name, mutator) in mutators {
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut rng = StdRng::seed_from_u64(6);
                let mut sum = 0.0f64;
                for genome in black_box(&genomes) {
                    sum += mutator.mutate(genome, &mut rng).count_ones() as f64;
                }
                black_box(sum)
            });
        });
    }
    group.finish();

    let mut rng = StdRng::seed_from_u64(8);
    let floats: Vec<Floats> = (0..64)
        .map(|_| Floats::random_range(-1.0, 1.0, 32, &mut rng))
        .collect();
    let gaussian = Gaussian::new(0.1);
    c.bench_function("mutation/floats_len32_gaussian", |b| {
        b.iter(|| {
            let mut rng = StdRng::seed_from_u64(9);
            let mut sum = 0.0f64;
            for genome in black_box(&floats) {
                sum += gaussian.mutate(genome, &mut rng).genes()[0];
            }
            black_box(sum)
        });
    });
}

fn bench_diversity(c: &mut Criterion) {
    let mut group = c.benchmark_group("average_hamming_distance");
    for size in [16, 64, 256] {
        let population = bits_population(size, 32);
        group.bench_function(format!("pop{size}_len32"), |b| {
            b.iter(|| black_box(average_hamming_distance(black_box(&population))));
        });
    }
    group.finish();
}

fn criterion_bench(c: &mut Criterion) {
    bench_selection(c);
    bench_crossover_bits(c);
    bench_crossover_permutation(c);
    bench_mutation(c);
    bench_diversity(c);
}

criterion_group!(benches, criterion_bench);
criterion_main!(benches);
