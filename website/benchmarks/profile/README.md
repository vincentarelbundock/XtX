# Reproducing the operation explorer

Run from the repository root on Linux. The runner expects the study's archived
`.arch/study/final` build, the repository Python virtual environment with NumPy,
SciPy, pandas and Formulaic, and R with Matrix and microbenchmark. To recreate
a missing archive, use `bash notes/architecture/study/build.sh <revision> final`
with the revision in the published metadata. For the initial publication the archived package
revision was `d01018a9`. The build script requires a fresh destination. To
keep multiple builds, change `final` to a new name when building and pass
`--archive NAME` to the runner. It checks the archived source manifest before
measuring.

The memory workers also need a C compiler and a stats-enabled jemalloc
with the thread peak counters (tested with 5.4.0). Set `XTX_JEMALLOC`
to its absolute shared library path if `libjemalloc.so.2` is outside
the library search path. The driver loads it only for heap profiling.

```sh
ulimit -c 0
python/.venv/bin/python website/benchmarks/profile/run.py --smoke
python/.venv/bin/python website/benchmarks/profile/run.py --full
```

Smoke runs all three layouts at 2,048 rows and 16 columns. Its results stay
in `.arch/profile/smoke`. Full crosses 2,048, 20,000 and 100,000 rows with 16
and 128 columns. It writes `website/explorer/results.csv` and `results.js`
only after validating all 8,832 cases. Each thread budget has 4,416 cases.
The first 4,176 cover 18 designs, 29 operations, four methods and two
timing modes. The remaining 240 extend
the five primary operations in the [study](../../../notes/architecture/study/)
to one million rows on all three layouts and both widths. They use the
same seed and group count as the other explorer points. Allow several GB
for scratch space and dense matrix conversions.

Run alone. The driver locks against another profile run and shares the study
launcher's stdout and stderr files. Each panel runs in a fresh process
pinned to CPU 0 for one thread or CPUs 0,2,4,6 for four threads. Choose
the CPU IDs in `CPUS` to match the physical cores of the machine. The runner
sets the same budget for OpenMP, BLAS and, where applicable, XtX in R and
Python. This includes base R and NumPy. Operations can use fewer threads.
The CSV column `threads` identifies the budget. To keep idle worker pools
from competing for the same cores, every process uses `OMP_WAIT_POLICY=PASSIVE`
and `OPENBLAS_THREAD_TIMEOUT=1`. The launcher waits or retries when it
detects competing jobs. Follow `.arch/profile/full/progress.log` and inspect
`.arch/study/stderr` on failure. Before restarting after an interruption,
wait for any detached panel to exit. Repeat the command to reuse validated
method checkpoints. The cache key covers runner and panel code, fixture and
launcher code, archived sources and native binaries, and machine metadata.
For a fresh measurement or after changing dependencies, move the corresponding
profile cache directory aside before running.

## What runs

The shared study generator starts each case with seed 4601. Mixed uses a
normal column, a binary column and a balanced factor with p − 2 levels.
Interaction crosses the normal column with a factor of p / 2 levels. Both
include an intercept and use treatment coding. Continuous uses p normal
columns without an intercept. Each host uses the formula `~ 0 + Z` with
one matrix-valued predictor. This measures a formula design throughout.
The study wraps an existing numeric matrix directly, which can select
different kernels even at identical dimensions.

All methods read identical column-major input
files, including weights uniform on [0.1, 1.1], eight normal responses and
64 balanced groups. Seed 4602 supplies the prediction coefficients, positive
definite quadratic matrix, binary outcomes and Poisson counts.

**Run** (`ready`) builds the design and any grouping or prepared call once outside the
timer. **Build + Run** (`build`) repeats that setup on every call from data already in memory.
R uses model.matrix or design_matrix. Python uses Formulaic with its ordinary
or XtX materializer. Even group counts include design construction in build
mode. Subsetting and Gram operator construction are timed in both modes.
One operator serves eight successive vectors in the repeated action.
The diagonal compares the weighted operator diagonal with weighted column
sums of squares. Dense conversion can reuse an existing matrix. Centering
subtracts column means. Sparse conversion requests compressed sparse columns.

QR solves for the first four responses. The logistic step returns the score
and information at the first prediction vector with no penalty. Both
XtX bindings fix the outcome during preparation and pass the coefficients
at evaluation. The first publication used a separate rerun of
all four methods after aligning that choice.

Full logistic and Poisson fits start at zero, penalize every coefficient including any
intercept with unit ridge, and require the maximum absolute Newton update to
fall below 1e-8 within 40 iterations. See the operation descriptions in
`run.py` and the implementations in `panel.R` and `panel.py`.

## Memory

The Memory view shows the extra peak heap on the thread that calls R
or Python. Hover for that peak, cumulative allocations and median time.
Each measurement comes from one extra call in a separate process with
the same inputs and thread budget. The worker warms the operation, drops
the result and collects garbage. It then resets jemalloc's thread peak
and runs once with the result still live when it reads the counters.
Run excludes the prebuilt design. Build + Run includes construction.

- `peak_bytes` uses `thread.peak.read` after `thread.peak.reset`. It measures
  the largest increase in live allocated bytes over that interval.
- `allocated_bytes` is the increase in `thread.allocated`. Repeatedly
  allocating and freeing a buffer can raise this total far above the peak.

Both use allocator size classes. Small calls can report zero when the
runtime reuses its own storage. Releases of earlier allocations can reduce
the measured peak. The counters exclude worker threads, stack space,
direct memory mappings and memory already held by the language runtime.
R and Python use different garbage collection and pooling strategies.
Compare methods within a language. For whole-process high-water marks,
see the [main comparison](../../../notes/architecture/study/compare.py).

## Reading the numbers

A warmup per operation and mode sets a batch size targeting 3 ms, capped
at 512 calls. The first three batches determine whether to repeat a pair.
If either mode has a median below 15 ms or its maximum exceeds three times
its minimum, measure six more batches of **both** modes for that method
in a fresh process. The warmup and numerical check run again. This rule
applies to every method regardless of which one was faster.

The first publication used a separate confirmation sweep after the initial
grid. Short R calls sometimes took several milliseconds longer than in a
second process. The runner now schedules that check immediately after the
initial process. All readings count equally, including the original three.
The CSV gives the number of batches in `reps`, average milliseconds per call
in `ms1` through `ms9`, and calls per batch in `batch1` through `batch9`.
Blank fields indicate that three batches were enough. The median, minimum
and maximum of the readings are `ms`, `low` and `high`. Ranges describe
variation on this machine.

Each warmup output is flattened in column-major order, with multiple results
concatenated in declaration order. Sparse outputs are expanded after timing.
The driver checks lengths and compares every element against pre-built base R
under the same thread budget in chunks of 65,536 doubles. The CSV field `error` is the maximum of
`abs(result - reference) / (1 + abs(reference))`. A nonfinite value, an
error at or above 2e-8, a missing reading or a failed fit stops publication.
