# Ordinary Python fits and checked products

These local diagnostics use the [threading study](README.md) host,
candidate `ccaad2db` and main `4f94fb5e`. They predate concurrent
changes to the ordinary binder. No database workloads were involved.

## One factor and 200,000 rows

With one XtX and one BLAS thread, instrumenting the ordinary Newton
loop put most of the extra time between the products. For example,
in a seven-fit batch the NumPy expressions took 15.95 ms on main
and 31.07 ms on the candidate. Prediction, score and Gram together
went from 9.63 to 14.09 ms. That instrumentation changes temporary
lifetimes, so the following comparison uses the original worker.

| glibc settings | Build | Minor faults per solve | Solve ms |
|---|---|---:|---:|
| Default thresholds | Main | 11,757 | 32.68 |
| Default thresholds | Candidate | 34,774 | 55.87 |
| Fixed thresholds | Main | 0 | 24.26 |
| Fixed thresholds | Candidate | 0 | 28.86 |

Run the [factor worker](../../../metadata/fit_worker.py) in ordinary
mode with one thread for both pools, one factor and seven repetitions.
Read `resource.getrusage(resource.RUSAGE_SELF).ru_minflt` just before
the ready timestamp and after the end timestamp. Use two rounds in
opposite build order, excluding warmup. The fixed runs set both
`MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` to 33554432
before launch. Both conditions use `MALLOC_ARENA_MAX=2`.

The gap fell from 23.19 to 4.60 ms. Minor faults can reflect first
writes to newly mapped pages. The experiment implicates allocator
behavior but does not isolate a specific allocation or separate the two
thresholds. Raising these limits process-wide can retain memory. Keep
them as a diagnostic. For repeated fits, preparing the calculation
avoids creating many NumPy intermediates in the first place.

## Which checks cost time?

Median milliseconds for 100,000 rows, Python with one thread. Two
rounds in reverse order, 13 warm calls per round, using the exact
dyadic fixtures in [products.py](../../products.py). Each worker
checked results against that script's dense references.

| Layout | Operation | Main | Candidate | Diagnostic |
|---|---|---:|---:|---:|
| Dense | Score | 0.466 | 2.426 | 0.719 |
| Dense | Column sums | 0.729 | 1.640 | 0.607 |
| Dense | Quadratic | 4.856 | 5.540 | 5.535 |
| Mixed | Score | 0.086 | 0.156 | 0.113 |
| Mixed | Column sums | 0.048 | 0.150 | 0.122 |
| Mixed | Quadratic | 0.500 | 2.363 | 2.190 |
| Interaction | Score | 0.126 | 0.293 | 0.193 |
| Interaction | Column sums | 0.087 | 0.269 | 0.202 |
| Interaction | Quadratic | 0.730 | 3.423 | 3.518 |

The disposable diagnostic build replaced the bodies of `xtx_dot_term`,
`xtx_dot_pair` and `xtx_dot_add` with plain additions of the term or
product to the high sum, and made `quad_accepted` always succeed.
It retained the reduction layout and merge code. This measures the
combined effect of changing the hot arithmetic and compiler optimization.
It cannot establish the cost of any single check. The diagnostic loses
accuracy guarantees and is unsuitable for production.

Compensation and risk tracking explain much of the dense score and
sum gap. For factor sums, a substantial gap survives. For factor
quadratics, the row reader is a better target than the acceptance test.

## Reusing the existing sparse quadratic block

Local commit `3559a188` on `perf/checked-factor-quadratics` sends
unscaled, unselected single designs with factors through
`xtx_rows_quad_block`. It skips the general Jacobian row copy while
retaining the same checked quadratic and exact replay. A separate
paired run of the same one-thread fixtures measured 2.461 → 1.419 ms
for the mixed design and 3.528 → 2.341 ms for the interaction.
Both remain slower than main. The dense path is unchanged.
The patch also passed 51 Python tests in `test_quad_dispatch.py`,
`test_quad_selection_accuracy.py` and `test_repeated_quad.py` when
applied to a copy of the concurrent implementation.
