# Ordinary products and complete logistic fits

**The candidate beat main in 9 of 12 four-thread fits and 4 of 12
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

## What changed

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
