//! Individuals and populations: genomes paired with cached fitness.

use std::cmp::Ordering;

use rand::Rng;

use crate::genome::Genome;

/// A genome paired with its evaluated objective.
///
/// The objective type `O` defaults to `f64` — the scalar, single-objective
/// case talgene has always had. Pass a vector type (e.g. `Vec<f64>`) to carry
/// several objectives for native multi-objective search (see
/// [`crate::multiobjective`]).
///
/// The objective is computed **once** (at construction or evaluation) and
/// cached: selection, elitism and comparisons never re-evaluate the objective
/// function.
///
/// For the scalar case (`O = f64`) higher is always better — for minimization
/// problems, negate the objective (see [`crate::minimize`]) — and [`Ord`] is
/// derived from it (descending: the fittest sorts last in ascending order,
/// i.e. `sort()` puts the best individual at the end). `NaN` objectives
/// compare as equal. Vector objectives have no total order; use the Pareto
/// utilities instead.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Individual<G: Genome, O = f64> {
    genome: G,
    objective: O,
}

impl<G: Genome, O> Individual<G, O> {
    /// Pair a genome with a pre-computed objective value.
    #[must_use]
    pub fn new(genome: G, objective: O) -> Self {
        Self { genome, objective }
    }

    /// Evaluate `genome` with the objective function `f` and pair the two.
    ///
    /// Generic over the objective type: `f` returns `f64` for the scalar
    /// case and, e.g., `Vec<f64>` for multi-objective search.
    pub fn evaluate<F>(genome: G, f: &F) -> Self
    where
        F: Fn(&G) -> O,
    {
        let objective = f(&genome);
        Self::new(genome, objective)
    }

    /// The genome.
    #[must_use]
    pub fn genome(&self) -> &G {
        &self.genome
    }

    /// Consume the individual, returning its genome.
    #[must_use]
    pub fn into_genome(self) -> G {
        self.genome
    }

    /// The cached objective value(s).
    #[must_use]
    pub fn objective(&self) -> &O {
        &self.objective
    }
}

impl<G: Genome> Individual<G, f64> {
    /// The cached scalar fitness (higher is better).
    ///
    /// Scalar-only sugar over [`objective`](Self::objective) for the default
    /// `O = f64` case.
    #[must_use]
    pub fn fitness(&self) -> f64 {
        self.objective
    }
}

impl<G: Genome> PartialEq for Individual<G, f64> {
    fn eq(&self, other: &Self) -> bool {
        self.objective == other.objective
    }
}

impl<G: Genome> Eq for Individual<G, f64> {}

impl<G: Genome> PartialOrd for Individual<G, f64> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<G: Genome> Ord for Individual<G, f64> {
    fn cmp(&self, other: &Self) -> Ordering {
        // `NaN` is treated as equal to everything: a broken fitness
        // function must not panic the GA loop. Note this makes the
        // ordering non-transitive when NaN is present, so the exact
        // result of sorting/ranking (truncation, elitism, …) with NaN
        // fitness values is unspecified — but never a panic.
        self.objective
            .partial_cmp(&other.objective)
            .unwrap_or(Ordering::Equal)
    }
}

/// An evaluated population: a non-empty collection of [`Individual`]s.
///
/// The objective type `O` defaults to `f64` (the scalar case). Populations
/// are created either from pre-evaluated individuals ([`Self::new`]),
/// randomly with an initializer and an objective function ([`Self::random`]),
/// or by batch-evaluating genomes ([`Self::evaluate`], or `Self::evaluate_par`
/// in parallel with the `rayon` feature).
///
/// Ranking helpers ([`Self::fittest`], [`Self::worst`], [`Self::best_fitness`],
/// …) exist only for the scalar `O = f64` case, where a total order is
/// meaningful. Vector objectives are ranked with the Pareto utilities in
/// [`crate::multiobjective`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Population<G: Genome, O = f64> {
    individuals: Vec<Individual<G, O>>,
}

impl<G: Genome, O> Population<G, O> {
    /// A population from pre-evaluated individuals.
    ///
    /// # Panics
    ///
    /// Panics if `individuals` is empty: a GA needs at least one candidate.
    #[must_use]
    pub fn new(individuals: Vec<Individual<G, O>>) -> Self {
        assert!(!individuals.is_empty(), "population must not be empty");
        Self { individuals }
    }

    /// Build a population of `size` random genomes and evaluate them.
    ///
    /// `init` draws a genome from the RNG; `f` evaluates it into the
    /// population's objective type `O`.
    pub fn random<I, F, R>(size: usize, init: I, f: &F, rng: &mut R) -> Self
    where
        I: Fn(&mut R) -> G,
        F: Fn(&G) -> O,
        R: Rng + ?Sized,
    {
        let individuals = (0..size)
            .map(|_| Individual::evaluate(init(rng), f))
            .collect();
        Self::new(individuals)
    }

    /// Batch-evaluate genomes (serially) into a population.
    ///
    /// # Panics
    ///
    /// Panics if `genomes` is empty.
    pub fn evaluate<F>(genomes: Vec<G>, f: &F) -> Self
    where
        F: Fn(&G) -> O,
    {
        let individuals = genomes
            .into_iter()
            .map(|g| Individual::evaluate(g, f))
            .collect();
        Self::new(individuals)
    }

    /// Batch-evaluate genomes in parallel (requires the `rayon` feature).
    ///
    /// Use this for expensive objective functions on the *starting*
    /// population. The `rayon` feature additionally makes the evolver's
    /// per-generation offspring evaluation parallel.
    ///
    /// # Panics
    ///
    /// Panics if `genomes` is empty.
    #[cfg(feature = "rayon")]
    pub fn evaluate_par<F>(genomes: Vec<G>, f: &F) -> Self
    where
        F: Fn(&G) -> O + Sync,
        O: Send,
    {
        use rayon::prelude::*;

        let individuals = genomes
            .into_par_iter()
            .map(|g| Individual::evaluate(g, f))
            .collect();
        Self::new(individuals)
    }

    /// The individuals, in insertion order.
    #[must_use]
    pub fn individuals(&self) -> &[Individual<G, O>] {
        &self.individuals
    }

    /// Consume the population, returning its individuals.
    #[must_use]
    pub fn into_individuals(self) -> Vec<Individual<G, O>> {
        self.individuals
    }

    /// Replace the individual at `index` with `individual`.
    ///
    /// Used by migration ([`crate::island`]) to inject immigrants into a
    /// population. The replacement carries its own cached objective, which
    /// stays valid because the objective is a pure function of the genome.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    pub fn replace(&mut self, index: usize, individual: Individual<G, O>) {
        assert!(
            index < self.individuals.len(),
            "index {index} out of bounds (population size {})",
            self.individuals.len()
        );
        self.individuals[index] = individual;
    }

    /// Iterate over the individuals, in insertion order.
    pub fn iter(&self) -> std::slice::Iter<'_, Individual<G, O>> {
        self.individuals.iter()
    }

    /// Number of individuals.
    #[must_use]
    pub fn len(&self) -> usize {
        self.individuals.len()
    }

    /// Whether the population is empty. Never true for populations built
    /// through this API (empty populations are rejected), kept for
    /// completeness.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.individuals.is_empty()
    }
}

impl<G: Genome> Population<G, f64> {
    /// The fittest individual.
    ///
    /// # Panics
    ///
    /// Panics if the population is empty.
    #[must_use]
    pub fn fittest(&self) -> &Individual<G, f64> {
        self.individuals
            .iter()
            .max_by(std::cmp::Ord::cmp)
            .expect("population is not empty")
    }

    /// The least fit individual.
    ///
    /// # Panics
    ///
    /// Panics if the population is empty.
    #[must_use]
    pub fn worst(&self) -> &Individual<G, f64> {
        self.individuals
            .iter()
            .min_by(std::cmp::Ord::cmp)
            .expect("population is not empty")
    }

    /// The index of the least fit individual (the first one on ties).
    ///
    /// # Panics
    ///
    /// Panics if the population is empty.
    #[must_use]
    pub fn worst_index(&self) -> usize {
        self.individuals
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.cmp(b.1))
            .map(|(idx, _)| idx)
            .expect("population is not empty")
    }

    /// The best fitness in the population (higher is better).
    ///
    /// # Panics
    ///
    /// Panics if the population is empty.
    #[must_use]
    pub fn best_fitness(&self) -> f64 {
        self.fittest().fitness()
    }

    /// The mean fitness of the population.
    ///
    /// # Panics
    ///
    /// Panics if the population is empty.
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // population sizes are far below 2^53
    pub fn mean_fitness(&self) -> f64 {
        let sum: f64 = self.individuals.iter().map(Individual::fitness).sum();
        sum / self.individuals.len() as f64
    }

    /// The individuals sorted by fitness, fittest first.
    #[must_use]
    pub fn sorted_fittest_first(&self) -> Vec<&Individual<G, f64>> {
        let mut sorted: Vec<&Individual<G, f64>> = self.individuals.iter().collect();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        sorted
    }
}

impl<G: Genome, O> From<Vec<Individual<G, O>>> for Population<G, O> {
    fn from(individuals: Vec<Individual<G, O>>) -> Self {
        Self::new(individuals)
    }
}

impl<G: Genome, O> IntoIterator for Population<G, O> {
    type Item = Individual<G, O>;
    type IntoIter = std::vec::IntoIter<Individual<G, O>>;

    fn into_iter(self) -> Self::IntoIter {
        self.individuals.into_iter()
    }
}

impl<'a, G: Genome, O> IntoIterator for &'a Population<G, O> {
    type Item = &'a Individual<G, O>;
    type IntoIter = std::slice::Iter<'a, Individual<G, O>>;

    fn into_iter(self) -> Self::IntoIter {
        self.individuals.iter()
    }
}

#[cfg(test)]
mod tests {
    // Tests use fixed seeds and exactly representable values, so strict
    // float comparisons and small index casts are intentional.
    #![allow(clippy::float_cmp, clippy::cast_precision_loss)]

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::encoding::Bits;

    fn onemax(g: &Bits) -> f64 {
        g.count_ones() as f64
    }

    fn sample_pop() -> Population<Bits> {
        Population::new(vec![
            Individual::new(Bits::from_bools(&[true, false, true]), 2.0),
            Individual::new(Bits::from_bools(&[true, true, true]), 3.0),
            Individual::new(Bits::from_bools(&[false, false, false]), 0.0),
        ])
    }

    #[test]
    #[should_panic(expected = "must not be empty")]
    fn empty_population_rejected() {
        let _ = Population::<Bits>::new(Vec::new());
    }

    #[test]
    fn fittest_worst_and_means() {
        let pop = sample_pop();
        assert_eq!(pop.len(), 3);
        assert!(!pop.is_empty());
        assert_eq!(pop.fittest().fitness(), 3.0);
        assert_eq!(pop.worst().fitness(), 0.0);
        assert_eq!(pop.best_fitness(), 3.0);
        assert!((pop.mean_fitness() - 5.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn ordering_is_by_fitness() {
        let a = Individual::new(Bits::new(1), 1.0);
        let b = Individual::new(Bits::new(1), 2.0);
        assert!(b > a);
        let mut v = [a, b];
        v.sort();
        assert_eq!(v[1].fitness(), 2.0);
    }

    #[test]
    fn nan_fitness_compares_equal_without_panicking() {
        let a = Individual::new(Bits::new(1), f64::NAN);
        let b = Individual::new(Bits::new(1), 1.0);
        assert_eq!(a.cmp(&b), Ordering::Equal);
    }

    #[test]
    fn sorted_fittest_first() {
        let pop = sample_pop();
        let sorted = pop.sorted_fittest_first();
        assert_eq!(
            sorted.iter().map(|i| i.fitness()).collect::<Vec<_>>(),
            vec![3.0, 2.0, 0.0]
        );
    }

    #[test]
    fn random_population_is_seeded_and_evaluated() {
        let mut a = StdRng::seed_from_u64(11);
        let mut b = StdRng::seed_from_u64(11);
        let init = |rng: &mut StdRng| Bits::random(16, rng);
        let pa = Population::random(20, init, &onemax, &mut a);
        let pb = Population::random(20, init, &onemax, &mut b);
        assert_eq!(pa.len(), 20);
        assert_eq!(pa.individuals(), pb.individuals());
        assert!(pa.individuals().iter().all(|i| i.fitness() >= 0.0));
    }

    #[test]
    fn evaluate_batches() {
        let genomes = vec![
            Bits::from_bools(&[true, true]),
            Bits::from_bools(&[false, true]),
        ];
        let pop = Population::evaluate(genomes, &onemax);
        assert_eq!(pop.best_fitness(), 2.0);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn evaluate_par_matches_serial() {
        let genomes: Vec<Bits> = (0..64)
            .map(|i| Bits::random(32, &mut StdRng::seed_from_u64(i)))
            .collect();
        let par = Population::evaluate_par(genomes.clone(), &onemax);
        let serial = Population::evaluate(genomes, &onemax);
        assert_eq!(par.individuals(), serial.individuals());
    }

    #[test]
    fn into_individuals_and_iter() {
        let pop = sample_pop();
        assert_eq!(pop.iter().count(), 3);
        let v = pop.into_individuals();
        assert_eq!(v.len(), 3);
    }

    #[test]
    fn vector_objective_round_trips_through_evaluate() {
        // The generalized `Individual` carries a vector objective just as
        // well as a scalar one: `O = Vec<f64>` here.
        let objectives = |g: &Bits| vec![g.count_ones() as f64, g.len() as f64];
        let ind: Individual<Bits, Vec<f64>> =
            Individual::evaluate(Bits::from_bools(&[true, true, false]), &objectives);
        assert_eq!(ind.objective(), &vec![2.0, 3.0]);

        let pop: Population<Bits, Vec<f64>> =
            Population::evaluate(vec![Bits::from_bools(&[true]), Bits::new(0)], &objectives);
        assert_eq!(pop.len(), 2);
        assert_eq!(pop.individuals()[0].objective(), &vec![1.0, 1.0]);
    }
}
