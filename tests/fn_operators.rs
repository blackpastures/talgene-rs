//! End-to-end tests for the closure operator adapters, exercising only
//! the public API, like a real user.

// Tests use exactly representable fitness values and small bit counts, so
// strict float comparison and index casts are intentional.
#![allow(clippy::float_cmp, clippy::cast_precision_loss)]

use talgene::prelude::*;

/// Configure `ev` with the closure adapters: fittest selection by index,
/// fixed-pivot tail-swap crossover, single random-bit mutation, and
/// generational replacement keeping the fittest of parents and offspring.
fn with_fn_operators<F: Fn(&Bits) -> f64>(
    ev: Evolver<Bits, F, StdRng>,
) -> Evolver<Bits, F, StdRng> {
    let select = SelectFn::new(|p: &Population<Bits>, _: &mut StdRng| {
        p.individuals()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.objective().total_cmp(b.1.objective()))
            .map_or(0, |(idx, _)| idx)
    });
    let cross = CrossFn::new(|a: &Bits, b: &Bits, _: &mut StdRng| {
        let mid = a.len() / 2;
        let mut c1 = a.clone();
        let mut c2 = b.clone();
        for i in mid..a.len() {
            c1.set(i, b.get(i));
            c2.set(i, a.get(i));
        }
        (c1, c2)
    });
    let mutate = MutateFn::new(|g: &Bits, rng: &mut StdRng| {
        let mut clone = g.clone();
        if !clone.is_empty() {
            let idx = rng.random_range(0..clone.len());
            clone.flip(idx);
        }
        clone
    });
    let survive = SurviveFn::new(
        |parents: &Population<Bits>,
         mut offspring: Vec<Individual<Bits>>,
         size: usize,
         _: &mut StdRng| {
            let mut pool: Vec<Individual<Bits>> = parents.individuals().to_vec();
            pool.append(&mut offspring);
            pool.sort_by(|a, b| b.objective().total_cmp(a.objective()));
            pool.truncate(size);
            Population::new(pool)
        },
    );

    ev.select(select)
        .cross(cross)
        .mutate(mutate)
        .survive(survive)
}

/// One full seeded run: identically seeded for every call, so two calls
/// with the same `max_generations` reproduce exactly.
fn run_seeded(max_generations: usize) -> RunResult<Bits> {
    let ev = with_fn_operators(Evolver::random(
        32,
        |rng| Bits::random(16, rng),
        |g: &Bits| g.count_ones() as f64,
        StdRng::seed_from_u64(7),
    ));
    ev.max_generations(max_generations).run()
}

#[test]
fn fn_operators_run_a_seeded_evolution() {
    let result = run_seeded(100);
    // Fittest selection plus single-bit mutation hill-climbs to the
    // optimum on a 16-bit OneMax within the budget.
    assert_eq!(*result.best().objective(), 16.0);
    assert_eq!(result.generations_run(), 100);
}

#[test]
fn fn_operators_are_seeded() {
    let a = run_seeded(40);
    let b = run_seeded(40);
    assert_eq!(a.best().genome().genes(), b.best().genome().genes());
    assert_eq!(a.best().objective(), b.best().objective());
}

#[test]
fn migrate_fn_drives_island_migration() {
    // Ring policy: every island receives its right neighbour's donor.
    let share = MigrateFn::new(
        |donors: &[Individual<Bits>], islands: &mut [IslandView<'_, Bits>], _: &mut StdRng| {
            let n = islands.len();
            if n >= 2 {
                for (i, island) in islands.iter_mut().enumerate() {
                    let donor = &donors[(i + 1) % n];
                    let idx = island.population().worst_index();
                    island.population_mut().replace(idx, donor.clone());
                }
            }
        },
    );
    let result = Islands::new(
        3,
        16,
        |rng| Bits::random(8, rng),
        |g: &Bits| g.count_ones() as f64,
        StdRng::seed_from_u64(9),
    )
    .migration(share)
    .migration_period(2)
    .max_generations(30)
    .run();
    assert_eq!(result.generations_run(), 30);
    // The run makes progress on the 8-bit OneMax.
    assert!(*result.best().objective() >= 4.0);
}
