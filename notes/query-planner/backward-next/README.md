# How far can diagonal demand travel?

**Keep these three patches experimental.** The current C planner can remove the full product of two distinct plain inputs with two lines of Python lowering. It can save almost the entire allocation, but all three implementations changed at least one finite answer substantially. Reusing matmul for the dots does not ensure NumPy uses the same summation order. The next tractable improvement is to propagate default NumPy trace into the existing Gram diagonal path, which already works for designs and for explicit sums of plain diagonals.

## Demand coverage

[Plans](coverage.csv) come from [coverage.py](coverage.py) using a 40 × 8 float64 array and its dense XtX design, on top of 59d5eb00 with the concurrent 18xk changes. A producer stage of -1 means projection removed that producer before execution. A runtime guard can still decline. These are Python plans. R observations come from inspection of graph_dense.R, graph_plan.R and fuse_block.R.

| Requested output | Current behavior |
|---|---|
| Column, entry, paired entries of an unweighted self Gram | Both input types emit selection. R and Python resolve indexing according to the host, then share eligible coordinates. Weighted Gram selections and opaque indexers can still require a full result. |
| Main diagonal | Both emit diagonal. Requesting the full Gram too preserves the full producer. The C planner follows transparent transposes. |
| Trace | Both project an explicit sum of the diagonal. NumPy trace on a design Gram or design prediction covariance projects, but plain NumPy trace still materializes both kinds of matrix. R already expresses trace as a sum over diag. |
| Prediction diagonal | Both stream a private left product. A live left product can instead feed the existing contraction. An independent plain left matrix and plain transposed right matrix still form a full result. |
| Gram action, coefficient quadratic, sum of the full Gram | The full producer survives. These expressions consume rounded entries. For X = [1e8, 1e8+1] and b = [1,-1], the rounded Gram quadratic can be 0 while the squared prediction is 1. See [algebra](../algebra.md). |

## Isolated experiment

Each patch applies independently to the candidate. They are alternatives. All reuse the C planner's right_transpose record for two explicit input nodes, A and B. For A of shape n × k and B of shape m × k, only min(n,m) row dots survive instead of n × m. Range validation still reads both inputs. The host retains its operands and handles full requests. No new thresholds decide which dimensions qualify.

* [trial](trial.patch) uses the existing einsum contraction and translates the default trace to a sum over the diagonal.
* [stack](stack.patch) uses stacked (1 × k) by (k × 1) matmul calls and the same trace translation.
* [guard](guard.patch) tries only the diagonal. It estimates the difference between two accumulation orders as twice gamma_k times the product of the row norms, with gamma_k = ku/(1-ku) and binary64 unit roundoff u. It retries the original product if a nontrivial dot could change sign. A single orthogonal row can cause a large allocation on retry. This estimate does not ensure relative accuracy or protect cancellation across sums of dots.

[Measured medians](bench.csv) in milliseconds, C-order, one BLAS thread, seven complete graph runs after warmup, independent processes on a shared machine. Peaks are separately traced Python and NumPy bytes per call, excluding inputs and untracked native scratch. Full and F-order controls are in the CSV. Small timing differences are inconclusive.

| n × m, k | Candidate | einsum | Stacked | Guarded | Candidate → einsum peak bytes |
|---|---:|---:|---:|---:|---:|
| 8 × 8, 8 | 0.054 | 0.039 | 0.061 | 0.055 | 9,304 → 9,657 |
| 32 × 40, 4096 | 0.370 | 0.195 | 0.186 | 0.319 | 18,832 → 9,585 |
| 768 × 1024, 256 | 7.349 | 0.432 | 0.275 | 0.521 | 6,300,048 → 15,537 |
| 3000 × 3500, 16 | 13.903 | 0.100 | 0.103 | 0.174 | 84,008,592 → 33,361 |

[Checks](cases.py) passed 720 routine shape, dtype, order and demand combinations per variant plus late edits, a resize, a later full request, invalid dimensions and warning modes. The block returns independent full and diagonal outputs, retaining the branch's read-only diagonal convention. [Cancellation probes](cases.csv) reveal the problem. Repeat the row of ones eight times in A. In B repeat [1e16, 1, -1e16, 1, …, 1] eight times.

| Width | Extra added to last element | Full GEMM diagonal | einsum | Stacked | Guarded |
|---|---:|---:|---:|---:|---:|
| 3 | 0 | 0 | 1 | 0 | 0 |
| 16 | 0 | 13 | 14 | 8 | 13 |
| 16 | 1024 | 1037 | 1038 | 1032 | 1038 |
| 512 | 0 | 384 | 510 | 480 | 384 |

These results depend on the BLAS. The three-way disagreement is enough to reject a guarantee of host-equivalent arithmetic. The same risk merits a regression probe for existing contractions.

## Next decisions

1. Reuse a single proven matrix-result description for default trace and diagonal across the frontends. Begin with ordinary self Grams. Keep the host reduction over the resulting diagonal and recheck the input rank at execution. In particular a NumPy input resized to a vector can turn a Gram into a scalar. A default trace must still raise. Keep explicit offsets, axes, dtype, output buffers and unsupported producers with their host. A trace should share any already requested diagonal.
2. Keep selection demands symbolic through compatible views. Full and opaque consumers still dominate. For an ordinary product, the general coordinate rule is to pair rows of the left operand and columns of the right. An R implementation also has to match both label prefixes over the shorter axis and honor names = FALSE. The current plain contraction inherits only the right labels, valid for the same-design prediction case.
3. Before enabling more signed contractions, define the accepted numerical contract for the existing reductions and test cancellation under that contract. If host rounding must be preserved, leave independent products on the host. Avoid adding a hardware or shape threshold. Keep action, scalar sum and coefficient quadratic rewrites separate because reassociation also changes which intermediate values are rounded.

## Replay

Run from the repository root with the candidate Python extension built. The shell script copies the package into a temporary directory, applies the patches there, and prints the path containing fresh CSV results.

```sh
python/.venv/bin/python notes/query-planner/backward-next/coverage.py
sh notes/query-planner/backward-next/replay.sh
```
