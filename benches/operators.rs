//! Per-operator micro-benchmarks: the cost of a single selection, crossover,
//! mutation, or diversity measurement on fixed data. Use `evolution.rs` for
//! end-to-end run times.

// Fitness values and bit/gene counts here are far below 2^53, so the usize
// -> f64 casts are exact for every realistic input.
#![allow(clippy::cast_precision_loss)]
// The `criterion_group!`/`criterion_main!` macros expand to undocumented items.
#![allow(missing_docs)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use talgene::prelude::*;

/// Operations per measured iteration, keeping per-call overhead small
/// relative to the operator itself.
const OPS: usize = 256;

type SelectorCase = (&'static str, Box<dyn Select<Bits, StdRng>>);
type BitsCrossoverCase = (&'static str, Box<dyn Cross<Bits, StdRng>>);
type PermutationCrossoverCase = (&'static str, Box<dyn Cross<Permutation, StdRng>>);
type BitsMutatorCase = (&'static str, Box<dyn Mutate<Bits, StdRng>>);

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
        ("exponential_rank", Box::new(ExponentialRank::new(0.5))),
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
                    sum += *population.individuals()[chosen].objective();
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
    for size in [16, 64, 256, 1024] {
        let population = bits_population(size, 32);
        group.bench_function(format!("pop{size}_len32"), |b| {
            b.iter(|| black_box(average_hamming_distance(black_box(&population))));
        });
    }
    group.finish();
}

/// Neighborhood selection needs `f64` genes, so it gets its own
/// `Floats`-genome population outside the `Bits` selector group.
fn bench_neighborhood(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(12);
    let population: Population<Floats> = Population::random(
        64,
        |rng| Floats::random_range(-1.0, 1.0, 32, rng),
        &|g: &Floats| g.genes().iter().sum(),
        &mut rng,
    );
    let neighborhood = Neighborhood::new(8);
    c.bench_function("selection/floats_pop64_len32_neighborhood", |b| {
        b.iter(|| {
            let mut rng = StdRng::seed_from_u64(13);
            let mut sum = 0.0f64;
            for _ in 0..OPS {
                let chosen = neighborhood.select(black_box(&population), &mut rng);
                sum += *population.individuals()[chosen].objective();
            }
            black_box(sum)
        });
    });
}

/// A vector-objective population: two conflicting objectives over random
/// bitsets, the shape `MultiObjectiveEvolver` works with.
fn vector_population(size: usize, len: usize) -> Population<Bits, Vec<f64>> {
    let mut rng = StdRng::seed_from_u64(10);
    Population::random(
        size,
        |rng| Bits::random(len, rng),
        &|g: &Bits| vec![g.count_ones() as f64, (g.len() - g.count_ones()) as f64],
        &mut rng,
    )
}

fn bench_pareto(c: &mut Criterion) {
    // Worst case for the O(n^2) front scan: strictly conflicting objectives,
    // so *every* point stays on the front and no dominance check short-circuits.
    let all_on_front: Vec<Vec<f64>> = (0..128)
        .map(|i| vec![f64::from(i), f64::from(127 - i)])
        .collect();
    let mut group = c.benchmark_group("pareto");
    for n in [32, 128] {
        let objectives: Vec<Vec<f64>> = all_on_front[..n].to_vec();
        group.bench_function(format!("front_indices_2obj_n{n}"), |b| {
            b.iter(|| {
                black_box(talgene::pareto::pareto_front_indices(black_box(
                    &objectives,
                )))
            });
        });
    }
    // front_ranks always pays the full O(n^2) pair scan (the sweep covers
    // front 0 only), so benchmark the two extremes of the hierarchy: one
    // flat front, where most pairs conflict and the dominance check exits
    // after two comparisons, and one chain, where every check walks both
    // objectives.
    let chain: Vec<Vec<f64>> = (0..128)
        .map(|i| vec![f64::from(127 - i), f64::from(127 - i)])
        .collect();
    for n in [32, 128] {
        let objectives: Vec<Vec<f64>> = all_on_front[..n].to_vec();
        group.bench_function(format!("front_ranks_2obj_n{n}"), |b| {
            b.iter(|| black_box(talgene::pareto::front_ranks(black_box(&objectives))));
        });
        let chain_points: Vec<Vec<f64>> = chain[..n].to_vec();
        group.bench_function(format!("front_ranks_chain_n{n}"), |b| {
            b.iter(|| black_box(talgene::pareto::front_ranks(black_box(&chain_points))));
        });
    }
    // The hypervolume indicator slices the last objective recursively,
    // Theta(n^d): two objectives reuse the flat front above, three use a
    // conflicting family over the third coordinate.
    let reference2 = [0.0, 0.0];
    for n in [32, 128] {
        let objectives: Vec<Vec<f64>> = all_on_front[..n].to_vec();
        group.bench_function(format!("hypervolume_2obj_n{n}"), |b| {
            b.iter(|| {
                black_box(talgene::pareto::hypervolume(
                    black_box(&objectives),
                    &reference2,
                ))
            });
        });
    }
    let three_d: Vec<Vec<f64>> = (0..32)
        .map(|i| vec![f64::from(i), f64::from(31 - i), f64::from(i)])
        .collect();
    let reference3 = [0.0, 0.0, 0.0];
    group.bench_function("hypervolume_3obj_n32", |b| {
        b.iter(|| {
            black_box(talgene::pareto::hypervolume(
                black_box(&three_d),
                &reference3,
            ))
        });
    });
    // Crowding distance sorts each objective (Theta(n log n) per
    // objective): the flat front is the worst case for the spacing
    // passes, every point stays in play.
    for n in [32, 128] {
        let objectives: Vec<Vec<f64>> = all_on_front[..n].to_vec();
        group.bench_function(format!("crowding_2obj_n{n}"), |b| {
            b.iter(|| black_box(talgene::pareto::crowding_distance(black_box(&objectives))));
        });
    }
    group.finish();

    let population = vector_population(64, 32);
    let tournament = ParetoTournament::new(3);
    c.bench_function("selection/pareto_tournament3_pop64", |b| {
        b.iter(|| {
            let mut rng = StdRng::seed_from_u64(11);
            let mut sum = 0.0f64;
            for _ in 0..OPS {
                let chosen = tournament.select(black_box(&population), &mut rng);
                sum += population.individuals()[chosen].objective()[0];
            }
            black_box(sum)
        });
    });
    // The NSGA-II binary tournament: two dominance checks per draw, the
    // cheapest multi-objective selection path. The random vector
    // population carries plenty of ties, so the coin-toss path is
    // exercised alongside the dominance checks.
    c.bench_function("selection/dominance_tournament_pop64", |b| {
        b.iter(|| {
            let mut rng = StdRng::seed_from_u64(11);
            let mut sum = 0.0f64;
            for _ in 0..OPS {
                let chosen = DominanceTournament.select(black_box(&population), &mut rng);
                sum += population.individuals()[chosen].objective()[0];
            }
            black_box(sum)
        });
    });
    c.bench_function("selection/pareto_front_pop64", |b| {
        b.iter(|| {
            let mut rng = StdRng::seed_from_u64(11);
            let mut sum = 0.0f64;
            for _ in 0..OPS {
                let chosen = ParetoFrontSelection.select(black_box(&population), &mut rng);
                sum += population.individuals()[chosen].objective()[0];
            }
            black_box(sum)
        });
    });
}

fn criterion_bench(c: &mut Criterion) {
    bench_selection(c);
    bench_crossover_bits(c);
    bench_crossover_permutation(c);
    bench_mutation(c);
    bench_diversity(c);
    bench_neighborhood(c);
    bench_pareto(c);
}

criterion_group!(benches, criterion_bench);
criterion_main!(benches);
