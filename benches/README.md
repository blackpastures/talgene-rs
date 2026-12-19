# Benchmarks

Criterion benchmarks for the engine and its operators. They answer two
questions: how long does a complete evolution run take at different problem
scales, and what does each operator cost per application?

## Running them

```text
cargo bench                                    # every suite
cargo bench --features rayon --bench parallel  # serial vs parallel evaluation
cargo bench -- <filter>                        # substring-match benchmark names
```

Criterion writes HTML reports to `target/criterion/report/index.html`.

## The suites

- evolution (`benches/evolution.rs`): end-to-end throughput, complete GA
  runs at different problem scales and operator configurations, on a
  realistic workload.
- operators (`benches/operators.rs`): per-operator micro-benchmarks, the
  cost of a single selection, crossover, mutation or diversity measurement
  on fixed data.
- parallel (`benches/parallel.rs`): serial vs parallel fitness evaluation
  behind the `rayon` feature. Without the feature the target compiles to a
  stub that explains how to enable it, so `cargo bench` stays clean in every
  feature configuration.