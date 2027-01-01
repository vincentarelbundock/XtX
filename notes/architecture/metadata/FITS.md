# Complete logistic fits with one and two factors

Start at the repository root. Use the archived installations under
`.arch/study/` from [the study build script](../study/build.sh). Replace
`candidate` with a build directory name. The first command runs one
small case. The loop runs the comparison with both archived `meta0`
and the candidate. Omit `meta0` for a shorter comparison.

```sh
ulimit -c 0
set -eu
driver=notes/architecture/metadata/fits.py
python/.venv/bin/python "$driver" candidate --threads 4 --rows 200000 --factors 1 --reps 1
for t in 1 4; do
    python/.venv/bin/python "$driver" meta0 candidate --threads "$t" --reps 3 --rounds 2
done
```

Use an otherwise idle Linux machine. Each worker runs alone through
[the study launcher](../study/launch.py) on CPUs 0, 2, 4 and 6. XtX,
OpenMP and BLAS receive the same thread count. The first round measures
main's block followed by ordinary calls and preparation on each listed
build. Even rounds reverse that order. Each worker verifies its installation
and discards one warmup fit. The defaults are one round and three timed fits.

[The Python study](../study/fit.md) supplies the weighted observations,
offsets, initial intercept of 3 and Newton solver. Its first worker writes
the same input columns for [the R solver](../fit.R). The formulas are
`~ x + f` and `~ x + f + g`, with 101 and 130 coefficients respectively.
Both solvers recompute the value and gradient on every trial. Only full
iterations request the Hessian. The driver checks the ordered sequence
of full, accepted and rejected evaluations against the first timed Python
block fit, including at least one rejection. The largest absolute coefficient
gap and the loss gap divided by one plus the absolute reference loss must
each be below 1e-9. After timing, the first worker checks its initial, first
rejected and final evaluations against an independent SciPy sparse design.

Raw TSV and `.medians.tsv` files appear under `.arch/study/factor-fits-*`.
Repeating the same build names, threads and size filters replaces that run.
The summary reports medians of wall times and maxima of gaps and peak RSS.

- `build_ms` starts from the input frame and includes formula construction
  of the design on every fit.
- `setup_ms` includes masking, summing weights and creating the evaluator.
  For prepared fits it includes compilation and binding.
- `solve_ms` includes Newton steps, backtracking and recording the trajectory.
  `total_ms` measures all three stages directly.
- `peak_rss_kib` is the Linux process high-water mark through that fit.
  It includes the runtime, input creation, warmup and previous repetitions.
  Compare modes within a language. R loads the fixture, Python generates it.
  The independent sparse check runs after the last memory reading.
