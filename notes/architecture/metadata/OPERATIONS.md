# Ordinary products and complete logistic fits

**Across these 128-column designs, the branch had a lower median in
9 of 12 four-thread fits and 4 of 12 one-thread fits.** Every standalone
score (Xᵀu) took longer. Dense weighted products improved in both
languages. These comparisons include setup for fits and exclude design
construction for individual products.

## Revision `b70041bd` against main

The [table of times and memory](results/current-operations.tsv) pairs
main (`4f94fb5e`) with `designP` (`b70041bd`). Each ratio divides the
branch median by the main median. **Below 1 means faster.** Each
median uses eight timed calls, four in each of two rounds with reversed
build order. Both rounds agreed on the faster fit in each comparison.
The size of the advantage varied. In four-thread Python on interactions,
the zero-start fit ratios were 0.90 and 0.22 across rounds. The standalone
score ratios were 2.15 and 0.67. Use the pooled medians with care.

| Language | Layout | Threads | Xb | XᵀWX | Xᵀu | Fit from zero | Backtrack |
|---|---|---:|---:|---:|---:|---:|---:|
| R | mixed | 1 | 1.05 | 2.40 | 2.73 | 0.88 | 0.47 |
| R | mixed | 4 | 0.87 | 1.77 | 2.31 | 0.52 | 0.22 |
| R | interaction | 1 | 1.65 | 2.00 | 2.72 | 0.78 | 0.62 |
| R | interaction | 4 | 1.36 | 0.93 | 1.20 | 0.48 | 0.24 |
| R | continuous | 1 | 1.37 | 0.43 | 4.69 | 1.42 | 1.38 |
| R | continuous | 4 | 0.76 | 0.18 | 1.64 | 0.92 | 0.94 |
| Python | mixed | 1 | 1.89 | 2.18 | 3.10 | 1.48 | 1.61 |
| Python | mixed | 4 | 1.87 | 0.98 | 2.28 | 1.47 | 0.73 |
| Python | interaction | 1 | 1.80 | 2.11 | 3.18 | 1.40 | 1.42 |
| Python | interaction | 4 | 1.26 | 1.43 | 1.31 | 0.50 | 0.68 |
| Python | continuous | 1 | 2.93 | 0.009 | 8.73 | 1.52 | 1.62 |
| Python | continuous | 4 | 2.01 | 0.009 | 5.70 | 1.16 | 1.13 |

- **Scores.** At four threads, the dense Python score rose from 0.167
  to 0.952 ms. At one thread it rose from 0.413 to 3.605 ms. Across
  the languages and thread counts, mixed and interaction scores took
  1.20–3.18 times as long. This comparison measures the whole call.
  It cannot isolate the cost of accuracy checks.
- **Weighted products.** At four threads, the dense Gram fell from
  16.78 to 3.08 ms in R and from 304.10 to 2.83 ms in Python. Main's
  block already took a different path. The standalone Python gain
  does not predict the change in a fit.
- **Fits.** For the mixed design at four threads, R went from 18.02
  to 9.34 ms from zero and 178.46 to 39.00 ms with backtracking. Python
  went from 8.00 to 11.78 ms from zero and 46.99 to 34.48 ms with
  backtracking. Trial points request only the objective. See the
  [larger factor study](FITS.md) for trials requiring gradients as well.
- **Accuracy.** All paired step and rejection counts agreed. The largest
  scaled differences from the independent dense references were below
  1.27 × 10⁻¹³ for products, 2.06 × 10⁻¹⁵ for fits from zero and
  2.58 × 10⁻¹³ for backtracking. The references and limits are
  described [below](#accuracy-and-memory).
- **Memory.** At four threads, the mixed R backtracking fit used 35.84 →
  8.28 MiB peak extra heap on the calling thread and allocated 457.70 →
  23.43 MiB cumulatively. The continuous Python fit from zero used 2.77 →
  21.30 MiB peak and allocated 15.61 → 25.89 MiB. Its process peak rose
  from 172 to 190 MiB. A separate warm call measures the heap. The
  process measurement includes the runtime, data and earlier work.

For this comparison use [the archived installations](PROFILING.md#repeat-the-current-comparison)
and set `XTX_JEMALLOC` to the absolute path of the shared library exporting
`mallctl`. Only the heap worker preloads it. The launcher pins workers to
CPUs 0, 2, 4 and 6 and matches BLAS and XtX threads.

```sh
ulimit -c 0
set -eu
for n in 4 1
do
    XTX_PROFILE_THREADS=$n python/.venv/bin/python notes/architecture/study/compare.py designP --rounds 2 --reps 4
done
```

## Earlier comparison at `6119ca2d`

**The earlier candidate beat main in 9 of 12 four-thread fits and 4 of 12
one-thread fits.** The metadata starting point beat its own main baseline
in 2 of 12 fits at each thread count. For example, the Python continuous
fit from zero took 5.46 times main's time at the start and 1.53 times on
the candidate with one thread. With four threads the ratios were 7.17 and 1.14.

The [measurements](results/operations.tsv) keep two separate comparisons
against main (`4f94fb5e`). Each pairs main with either the starting point
(`meta0`, `3d540ce7`) or the candidate (`designH`, `6119ca2d`). Match rows
within a pair, language, thread count, layout and operation. The table
shows **candidate median time divided by its paired main median**.
Below 1 means faster.

| Language | Layout | Threads | Xb | XᵀWX | Xᵀu | Fit from zero | Backtrack |
|---|---|---:|---:|---:|---:|---:|---:|
| R | mixed | 1 | 0.92 | 2.19 | 2.52 | 0.87 | 0.45 |
| R | mixed | 4 | 0.86 | 1.56 | 1.76 | 0.48 | 0.19 |
| R | interaction | 1 | 1.70 | 1.87 | 3.03 | 0.76 | 0.60 |
| R | interaction | 4 | 1.33 | 1.40 | 3.82 | 0.40 | 0.24 |
| R | continuous | 1 | 1.43 | 0.41 | 4.77 | 1.44 | 1.41 |
| R | continuous | 4 | 0.85 | 0.18 | 1.77 | 0.92 | 0.87 |
| Python | mixed | 1 | 2.05 | 2.42 | 3.79 | 1.52 | 1.66 |
| Python | mixed | 4 | 1.65 | 2.47 | 2.58 | 1.36 | 0.66 |
| Python | interaction | 1 | 1.88 | 2.07 | 3.29 | 1.45 | 1.47 |
| Python | interaction | 4 | 1.53 | 1.09 | 1.94 | 0.87 | 0.63 |
| Python | continuous | 1 | 2.74 | 0.009 | 7.66 | 1.53 | 1.61 |
| Python | continuous | 4 | 2.19 | 0.009 | 4.06 | 1.14 | 1.07 |

### What changed in the earlier comparison

- Ordinary products reuse a built design. Only 3 of 18 improved over
  main at one thread and 4 of 18 at four. Every score (`Xᵀu`) was slower.
  The continuous weighted Gram improved most in Python, from 1,101 to
  9.94 ms at one thread and 304 to 2.79 ms at four. Main's block already
  used a different path for fits.
- Each fit builds the design, creates a block evaluator on main or prepares
  the function on the branch, then solves to convergence. No separate
  setup timing was recorded. The gradient and Hessian are evaluated at
  full Newton steps. Backtracking trials request only the objective.
  The [larger factor study](FITS.md) also requests trial gradients.
- All paired step and rejection counts matched. Starting at zero took
  three steps without rejection. Starting the first coefficient at 3
  took 11 steps with 37 rejections for mixed, 14 with 25 for interaction
  and 4 with 2 for continuous. Matching counts alone cannot establish
  that every intermediate iterate agreed.

## Accuracy and memory

Both comparisons use the same dense references and memory protocol.
The following figures are from the earlier comparison.

The largest candidate error, scaled by `1 + abs(reference)`, was below
1.27 × 10⁻¹³ for products, 2.06 × 10⁻¹⁵ for fits from zero and
2.58 × 10⁻¹³ for backtracking. Fits check final coefficients and loss.
Backtracking also checks the initial gradient and Hessian. The dense
references use independent expansion and NumPy/SciPy arithmetic. They
measure agreement on these fixtures, without certifying worst-case error.

Separate workers measured peak and cumulative heap bytes for one warm
call on the calling thread. Other threads' allocations are excluded.
At four threads the R mixed backtracking fit went from 35.8 to 8.3 MiB
peak and 458 to 23.4 MiB allocated. Python's continuous fit from zero
went from 2.8 to 21.3 MiB peak and 15.6 to 25.9 MiB allocated. In that
Python case process peak RSS went from 172 to 190 MiB. RSS includes the
runtime, inputs, warmup and earlier operations in the same timing worker.

## Scope

[compare.py](../study/compare.py) alternates build order and matches XtX
and BLAS thread limits with `OPENBLAS_THREAD_TIMEOUT=1`. The 128-column
designs are mixed (`~ x + b + f`) and interaction (`~ x * f`) with 100,000
rows, and a continuous matrix with 20,000 rows. These are medians for one
simulated fixture per layout. Small differences may reflect timing noise.
