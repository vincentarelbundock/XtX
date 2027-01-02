# Python compiler and binding trace

Run from the repository root after building a current revision with `build.sh`.
Replace `baseline` with its build name. Run one process at a time.

```sh
ulimit -c 0
export BUILD=baseline
export XTX_EXPECT="$PWD/.arch/study/$BUILD"
export PYTHONPATH="$XTX_EXPECT/src/python/src"
OMP_NUM_THREADS=1 python/.venv/bin/python notes/architecture/study/trace.py \
    --threads 1 --rows 256 16385 --p 16 --reps 2 --layout borrowed owned factor
```

For four workers change both thread counts to 4. The runner sets common BLAS
thread variables to 1 before importing NumPy. The extension path goes to stderr.
The TSV records the requested and resolved XtX limits. Actual worker utilization
and BLAS team sizes require a separate profiler.

## What to compare

- Compare `plan` with `compile`. The former calls the extension on the exact
  saved integer lists, including Python/C conversion and tuple return. The
  latter also retrieves and verifies source, parses expressions, interns
  records and constructs the reusable Python object. These two timings overlap.
- Compare `bind_loop` and `prepare_loop` with `warm` at 1, 5 and 25 calls.
  Each loop starts from an existing design and changes the coefficient vector
  every call. Warm reuses a bound evaluator. Bind starts from a compiled
  function, prepare starts from its Python source function. Both include one
  binding and its release per loop. Construction of the original design,
  generation of the inputs and validation of results are outside timings.
- The borrowed design shares Fortran-order input. Binding takes a fresh 8np-byte
  snapshot. The owned design holds the same values copied by XtX from C order.
  A prior bind primes its reusable snapshot. Both copy the fixed response on
  binding. The factor design has one continuous column and p−1 implicit
  indicators. Its dense reference is constructed separately.
- `ordinary` and `numpy` run the same source on a design and a dense matrix.
  `split` invokes the same ready evaluator once per selected name. Compare
  with `warm` to price repeated projections, reductions and host calls together.
  The diamond shares one exponential among loss, score and weighted Gram.
  Its score-only control computes just that score on all paths.
  Repeated and distinct requests each return four p-vectors. Repeated outputs
  share one reduction but must have independent writable storage.
- `chain_plan` and `prefix_plan` isolate compilation of synthetic descriptors.
  Both reuse a row input in successive additions. Prefix reduces every prefix.
  The 128-instruction chain fits, while 129 instructions and a 1,000-record
  graph must fail before timing. These are capacity probes only.

## Reading the TSV

`digest` identifies the matrix, response and coefficient sequence. Pair by
seed, dimensions, layout, digest, case, outputs, calls and rep. Method order
reverses on alternate repetitions. Wall and process CPU seconds cover each
whole loop. Setup rows have zero calls and report mean seconds per invocation
over 100 packet compilations or three public compile or bind calls. These
are warmed measurements. Keep process blocks separate when estimating noise.

`nodes` counts descriptor records after Python interning, `ops` counts compiled
row instructions before selection and `roots` counts distinct selected
reductions. An untimed call records actual `_core.tile_expr` arguments. P is a
row output, S a sum, T a transpose product and G a weighted product. A slash
separates calls and ! means the extension declined one. A dash means this
entry point was not observed. Other kernels can still run. This trace does
not measure physical scans or peak allocation.

Every timed coefficient result must match the dense reference in key order,
shape and maximum absolute error divided elementwise by one plus the absolute
reference, below 1e-9. Failures stop the process. No timings are recorded for
expected rejections.
