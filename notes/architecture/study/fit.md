# Matched Python logistic fits

Run one worker at a time on Linux, from the architecture worktree. Use the same Python and dependency versions with two XtX builds. The block worker should import main at `4f94fb5e`, the prepared worker the candidate. Confirm the module paths printed on stderr. Run the block worker first for each combination. Set `MAIN_PY` and `CANDIDATE_PY` to interpreters with the respective builds installed.

```sh
ulimit -c 0
set -eu
mkdir -p .arch/study-fit
for threads in 1 4; do
  for n in 200000 5000000; do
    for factors in 1 2; do
      set -- --n "$n" --factors "$factors" --threads "$threads" --seed 2027 --reps 8
      stem=".arch/study-fit/n$n-f$factors-t$threads"
      "$MAIN_PY" notes/architecture/study/fit.py --method block "$@" > "$stem-block.tsv"
      "$CANDIDATE_PY" notes/architecture/study/fit.py --method prepared "$@" > "$stem-prepared.tsv"
    done
  done
done
```

For a smoke run, use `--n 10000 --reps 1`. The CLI sets XtX, OpenMP and BLAS thread counts before fitting. Change `--seed` on both commands to vary the data. Repeat both arms after changing the script or dependencies. The worker checks the API it needs, not the Git revision of an installed binary.

## What is timed

Both workers generate the same seeded pandas frame before timing. The model has an intercept, a continuous covariate and 100 treatment-coded levels, optionally another 30 levels, giving 101 or 130 coefficients. Observations have weights drawn from 0, 0.5, 1, 2 and 3. Only zero-weight rows receive the extreme offset 1000. Both methods use the same stable objective function. It computes the smaller logistic tail from `exp(-abs(eta))`, masks inactive rows and shares the exponential across loss, score and curvature.

Each fit constructs a fresh Formulaic design. Setup includes masking, weight total and evaluator creation. Preparation also includes compilation and snapshots of the masked response and activity indicator. Weight and offset vectors are passed on each call. Main creates a block per evaluation. Only the value and gradient are requested during Armijo backtracking. Newton starts with intercept 3 and stops at maximum absolute gradient at most `1e-8 * sum(a)`. The solver records the full trace during timing. Validation and trace I/O run outside the timer.

Each stdout TSV has one header and one row per complete fit. Exclude iteration zero, a warmup, from timing summaries. Retain all other iterations, including any slow fits.

| Field | Meaning |
| --- | --- |
| design_ms | Formulaic design creation and width |
| setup_ms | Additional preparation before Newton |
| fit_ms | Setup and solver, starting from an existing design |
| total_ms | End-to-end elapsed time from the input frame, including design |
| cpu_ms | Process CPU time across threads over the same end-to-end interval |
| peak_rss_kib | Linux process high-water RSS through this fit, cumulative across iterations and prior checks |
| steps, rejected, calls | Accepted steps, rejected trials and total objective evaluations |
| objective | Final weighted negative log likelihood |
| max_*_diff | Largest absolute difference across all calls from the canonical block trace |

The largest case uses 5 million rows. There is no dense expansion of the factor design. Independent checks construct at most 65,536 sparse rows at a time. Each process holds a single canonical trace plus the current fit, regardless of repetition count. A high-water mark of 3 GB or more fails the run. Check reported RSS for each case.

## Correctness

Before saving any baseline, check the first full evaluation, first rejected trial and converged evaluation against an independently constructed SciPy sparse matrix, signed logistic probabilities and `logaddexp`. Repeat those checks on the candidate warmup. The block warmup saves one pickle-free numeric and string NPZ file per row count, factor count, thread count and seed in ignored `.arch/study-fit/`. Rerunning the block worker replaces it.

Every repetition in both arms must reproduce the ordered sequence of full, accepted and rejected calls. Compare every trial coefficient, objective and gradient, and every requested Hessian entry. Require finite values and exact shapes. Relative tolerance is `1e-9`, with absolute tolerance `1e-10` for coefficients and `max(1e-10, 16 * n * double_epsilon)` for reductions to allow for cancellation. Any mismatch, failed convergence or absence of backtracking aborts the worker.
