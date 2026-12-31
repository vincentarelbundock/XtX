# Rebinding a numerical program during estimation

**Keep investigating reusable row instructions. Skip persistent scratch and native program caching for now.** In a dense logistic Newton fit, the useful saving came from capturing and lowering the expression once per fit, then executing its numerical instructions with current operands. Skipping the small C instruction decoder showed little additional value. Reusing all scratch allocations held up to 2,122,752 bytes per program and yielded no consistent additional benefit.

This is an isolated experiment using Python and the shared C row kernel at `59d5eb00`. No new public API, production patch or heuristic is proposed.

## What was measured

Each iteration evaluates the score, information and loss together. It solves the same system with `numpy.linalg.solve`, adds the Newton step to the coefficient vector and stops at a maximum absolute step of 1e-9. All fits start at zero, including warm fits. Every measured fit matched the reference iteration count, final coefficients and last evaluated loss exactly. The loss is evaluated before the last update.

* **fresh** captures the ordinary expressions in `design_fuse()` at each iteration.
* **words** asks the usual planner for a single rows instruction plus output collection. It retains the opcode array, input slots, literals and output registers. Each iteration binds the current design, response and coefficients and invokes the existing numerical executor directly, including its usual validation and instruction decoding.
* **compiled** also saves the decoded `xtx_expr_program` with input pointers cleared. On reuse, native code checks the words, dimensions of the row program, roots and input lengths, copies the program and rebinds the inputs. Kernel safety checks still run.
* **pool** also recycles the C arena blocks in allocation order. The capsule releases the spare blocks on destruction. Outputs always get fresh storage.

All four paths use the same experimental extension. The Python wrapper knows the fixed expression and result schema. This measures the opportunity when the program is already identified. A transparent cache that must recapture and compare arbitrary user graphs would pay more. No computation, fitted coefficient, numerical factorization or convergence decision is cached.

## Results

Ratio of fresh time to words time. Each cell shows the two independent runs. A value above 1 favors reuse. Cold fits include construction, capture and lowering on the first iteration. Warm fits start with an existing program. Each number uses medians from nine randomized mode orders per case. Data creation and imports are outside timing.

| Rows × columns | Steps | Cold fit, 1 worker CPU | Warm fit, 1 worker CPU | Warm fit, 4 requested workers wall |
|---|---:|---:|---:|---:|
| 128 × 4 | 4 | 2.83 / 2.79 | 5.69 / 5.51 | 5.37 / 6.98 |
| 4096 × 16 | 5 | 1.51 / 1.61 | 1.42 / 1.54 | 1.46 / 1.43 |
| 32768 × 32 | 6 | 1.07 / 1.04 | 1.07 / 1.08 | 1.09 / 1.07 |
| 1024 × 64 | 6 | 1.49 / 1.43 | 1.56 / 1.44 | 1.45 / 1.41 |

The most impressive ratio saves under half a millisecond of single-worker CPU per warm fit. The larger cases matter more. At 4096 × 16 the cold fit saved 1.04 and 1.48 ms of CPU, at 32768 × 32 it saved 2.66 and 1.63 ms. The two single-worker CPU series put the warm compiled path within about 2% of words. Pooling used 0.999–1.041 times the CPU of words. In the largest four-worker case it replaced 112 scratch allocations with 14 allocations and 98 reuses. Payload counts exclude allocator metadata, capsule storage and returned arrays. These are retained bytes, not peak RSS.

Several benchmarks shared the host. Wall times were noisy, including a reversal on the large one-worker warm fit (0.88× then 1.09×) and a four-worker tiny cold fit outlier (13.65×). The CPU runs use the calling thread's clock with a single worker and one BLAS thread to reduce scheduling noise. These results support investigating a simple binding mechanism. They do not establish a universal speedup or justify a size cutoff.

The CSV files contain separate first and second evaluation timings and complete fits in microseconds. Allocation counts cover the two evaluations and subsequent warm fit on the same capsule. The separate cold fit uses a new program.

## Validity and limits

The wrapper checks dtype, layout, alignment, dimensions, worker count, requested outputs and NumPy underflow policy. A changed key rebuilds. Unsupported bindings and numerical declines use the original expression. Checks cover mutation and replacement of inputs, changed dimensions, removing the loss, changing workers, a C-order source normalized by `from_array`, float32 and reversed responses, NaNs, an underflow warning policy and rejection of changed numerical words. Weak references confirm that design, matrix, response and coefficients can die while the program remains alive. An earlier returned information matrix survives subsequent calls unchanged.

The test only exercises a fixed dense, single-instruction program on finite simulated fits plus the listed fallback probes. It does not support arbitrary user code, simultaneous use of a context, reentrant callbacks, concurrent array mutation, mixed designs or persistent intermediates across multiple numerical instructions. The experimental pool has no separate byte budget and scratch can contain old values until overwritten. Its lifetime, error handling and thread-local interception would require additional hardening. A production approach should bind from explicit graph inputs, preserve error policy and supported output conventions, and quantify identification cost before exposing anything new.

## Replay

From the repository root with the project's Python environment already installed. Use a disposable copy because the experiment changes the extension. The zero-context diff is pinned to the named revision. The original run used Python 3.14.6, NumPy 2.5.5 and SciPy 1.18.1. Adjust CPU affinity for the host.

```sh
set -eu
d="$PWD/notes/query-planner/program-reuse"
work=$(mktemp -d)
export PATH="$PWD/python/.venv/bin:$PATH"
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
git archive 59d5eb00 python/src python/meson.build python/meson.options | tar -x -C "$work"
cd "$work"
(cd python && git apply --unidiff-zero "$d/program.patch")
meson setup obj python --buildtype=release
meson compile -C obj
cp obj/_core*.so python/src/XtX/
export PYTHONPATH="$work/python/src:$site" OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4
for name in first repeat; do
    taskset -c 12-15 python -S "$d/experiment.py" >"$name.csv"
done
for name in cpu1 cpu2; do
    taskset -c 12-15 python -S "$d/experiment.py" --cpu >"$name.csv"
done
```
