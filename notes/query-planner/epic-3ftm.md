# In-memory algebraic planner · Kata 3ftm

The unit of optimization is one execution request. First combine what the live readers require. Then share computation where the producer, arithmetic and host contracts agree. Keep a valid host route when these checks fail. These results concern in-memory designs only.

## Execution changes

| Issues | Decision and verification |
|---|---|
| rh9a, g6bt | [The C scheduler](../../c/src/plan.c) projects an unweighted design Gram or self-cross when every live reader can use a diagonal or supported selection. A requested, completed or otherwise consumed Gram stays available. Each axis is gathered once and cells can read the gathered block. Independent cells stay separate. Paired advanced indexing and arbitrary rectangle overlap remain open. |
| 5cy2, jvyy | [Default trace and diagonal forms](syntax-followup.md) use the diagonal route. The host handles summation. [Cancellation examples](algebra.md) rule out blanket reassociation of actions and quadratic forms. |
| ywb3, zbjp | The [row register proposal](forward.md) now works for supported weighted Gram and response programs with optional scalar reduction. The same traversal can return live expression values. One 100,000-row R logistic example allocated 2 full-length vectors instead of 7. Median time moved from 5.625 to 5.375 ms, too small to infer a reliable improvement. R can still copy to assign dimensions. See [resource sharing](factor-scopes.md) for why mutable inputs and different partitions restrict broader reuse. |
| 1vaa, 719t | [Batched solves](solver-followup.md) pack independent adjacent right-hand sides for a shared deferred matrix. Packing costs extra memory and a failed attempt can require a retry. This does not expose a reusable factor to determinants or covariance consumers. |
| 4fdv, r75v, 4xve | [Paired experiments](triangular-followup.md) found no systematic R fallback penalty. Rotation reuse and partial solves regressed some layouts. Keep exact structural elimination. See the [R audit](audit-r.md) and [Python audit](audit-python.md) for the broad controls and focused reruns. |
| y3ds | [Integer boundary search](threshold-followup.md) removes a fixed iteration count. Keep the sampled cost model pending a replacement that also handles mixed designs. |

## Selection contracts

R supports ordinary positive position vectors on either or both axes with optional logical drop. NumPy supports built-in integer positions, including negatives, and a complete axis. The hosts retain unsupported indexing, weighted selections and index errors. Python preserves independent collected outputs and checks product bounds before skipping potentially overflowing entries. A cold bound check can scan a dense input. See [R tests](../../r/inst/tinytest/test_graph_selection.R) and [Python tests](../../python/tests/test_graph_selection.py).

Run [selection-memory.py](selection-memory.py) with one BLAS worker and the installed Python build. One smoke run measured these Python-traced peaks in MiB, excluding input and native scratch. The full graph control includes an output copy. A single 3072-square double matrix alone is 72 MiB.

| Rows | Predictors | Column | Full graph |
|---:|---:|---:|---:|
| 50 | 3072 | 0.03 | 144.00 |
| 50000 | 32 | <0.01 | 0.02 |
| 5000 | 512 | 0.01 | 4.00 |

## Public API and prediction diagonals · w00s, wt0v

Retain gram_diagonal. Inside a block ordinary main diagonals of eligible Grams already request the direct kernel, including weighted cases. Outside a block eager evaluation constructs the full matrix before diagonal extraction. The dedicated operation still provides a linear-storage route.

Retain quadratic_diagonal. The new contraction step handles ordinary diag(M %*% t(D)) and np.diag(M @ D.T) for supported matrix operands. It evaluates M once in the original order, even if it includes a solve, and takes matching row products in bounded blocks. This works for rectangular M and asymmetric V in M = D V. A full covariance reader prevents projection. Large, nonfinite or unsupported operands can force ordinary evaluation, including its square allocation. A full n by p left product still costs memory. The explicit quadratic kernel can avoid that product too.

The [R probe](prediction-r.R) at 100,000 rows with ten mixed columns had an 8 MB largest allocation. The [Python probe](prediction-python.py) at 3,072 rows and 16 predictors recorded 0.755 MiB of traced allocations for the projected expression, 144.379 MiB for the full graph and 0.027 MiB for the dedicated operation. These measures differ from sampled process RSS. Accumulation order can still vary by BLAS. R uses a double matrix product for the final reduction after extended-precision rowSums changed a cancellation case.

## Demand and performance follow-up

The shared reverse pass unions requirements across live consumers and propagates through transposes. Diagonal and selection readers can coexist for symmetric unweighted Grams. Equivalent selections share the design even across separately written products. If an equivalent full matrix is already planned, its indices can supply the result. Scalar reductions consume the preceding projected values. Matrix actions and sums over the full matrix retain all entries to preserve rounding. See the [R](../../r/inst/tinytest/test_graph_selection.R) and [Python](../../python/tests/test_graph_selection.py) regression cases.

The projected path originally displaced a faster mixed full Gram. R now uses selected columns as responses within the existing scratch budget. Python uses a native vector product for a single structured axis and a direct dense column otherwise. A temporary response costs O(n) for one column. Multiple Python axes retain the selected-row kernel. A dense unweighted Python diagonal uses a column contraction. The performance audit also led to [early validation of indirect panel inputs](audit-python.md#follow-up-on-derived-responses).

## Factor interfaces

Retain explicit factor interfaces. Choosing a triangular factor specifies orientation, pivoting and solve semantics that a generic inverse request need not imply. [Solver probes](solver-followup.md) include a system accepted by Cholesky but rejected by the R solve condition check.

## Literature implications

[Review and local QR check](litreview-followup.md) motivate exact unions of consumer requests, measuring actual live scratch per worker, and counting distinct traversals saved by a whole group. For nonconsecutive selected columns, refactor the rectangular subset of R before testing reuse. A truncated triangle gave coefficient error 30.15. Benchmark pivot and rank handling before adopting a second QR.
