# In-memory algebraic planner · Kata 3ftm

The unit of optimization is one execution request. First combine what the live readers require. Then share computation where the producer, arithmetic and host contracts agree. Keep a valid host route when these checks fail. These results concern in-memory designs only.

## Execution changes

| Issues | Decision and verification |
|---|---|
| rh9a, g6bt | [The C scheduler](../../c/src/plan.c) projects an unweighted design Gram or self-cross when every live reader can use a diagonal or supported selection. A requested, completed or otherwise consumed Gram stays available. Each axis is gathered once and cells can read the gathered block. Independent cells stay separate. Paired indices and overlapping rectangles share the distinct requested cells. |
| 5cy2, jvyy | [Default trace and diagonal forms](syntax-followup.md) use the diagonal route. The host handles summation. [Cancellation examples](algebra.md) rule out blanket reassociation of actions and quadratic forms. |
| ywb3, zbjp | The [row register proposal](forward.md) now works for supported weighted Gram and response programs with optional scalar reduction. The same traversal can return live expression values. One 100,000-row R logistic example allocated 2 full-length vectors instead of 7. Median time moved from 5.625 to 5.375 ms, too small to infer a reliable improvement. R can still copy to assign dimensions. See [resource sharing](factor-scopes.md) for why mutable inputs and different partitions restrict broader reuse. |
| 1vaa, 719t | [Batched solves](solver-followup.md) pack independent adjacent right-hand sides for a shared deferred matrix. Packing costs extra memory and a failed attempt can require a retry. This does not expose a reusable factor to determinants or covariance consumers. |
| 4fdv, r75v, 4xve | [Paired experiments](triangular-followup.md) found no systematic R fallback penalty. Rotation reuse and partial solves regressed some layouts. Keep exact structural elimination. See the [R audit](audit-r.md) and [Python audit](audit-python.md) for the broad controls and focused reruns. |
| y3ds | [Integer boundary search](threshold-followup.md) removes a fixed iteration count. Keep the sampled cost model pending a replacement that also handles mixed designs. |

## Selection contracts

R supports positive linear indices, two-column index matrices, character positions and Cartesian selections with optional drop. NumPy supports integer arrays and lists, slices, one-dimensional masks and broadcasting. Both hosts preserve order and repeated positions, including selections through transposes. They retain ordinary evaluation for weighted selections, unsupported indexing and errors. See [R tests](../../r/inst/tinytest/test_graph_pairs.R) and [Python tests](../../python/tests/test_graph_indexing.py).

Equivalent symmetric positions are gathered once. Dense columns are read with their original strides. Eligible mixed designs scatter existing factor moments to sorted requested coordinates. When joint tables exceed the existing memory budget, sparse row traversal can still compute pairs. Temporary coordinates scale with the requested output and can be substantial for large rectangles. In the [R replay](selection-pairs-r.R), 3,072 dense positions from 1,024 predictors took 0.67 ms versus 5.33 ms for a full Gram with one worker. See [R measurements](selection-pairs-r.csv) and [NumPy measurements](paired-python.md) for cases where the full product is faster.

Run [selection-memory.py](selection-memory.py) with one BLAS worker and the installed Python build. One smoke run measured these Python-traced peaks in MiB, excluding input and native scratch. The full graph control includes an output copy. A single 3072-square double matrix alone is 72 MiB.

| Rows | Predictors | Column | Full graph |
|---:|---:|---:|---:|
| 50 | 3072 | 0.03 | 144.00 |
| 50000 | 32 | <0.01 | 0.02 |
| 5000 | 512 | 0.01 | 4.00 |

## Public API and prediction diagonals · w00s, wt0v

Retain gram_diagonal. Inside a block ordinary main diagonals of eligible Grams already request the direct kernel, including weighted cases. Outside a block eager evaluation constructs the full matrix before diagonal extraction. The dedicated operation still provides a linear-storage route.

Retain quadratic_diagonal. The new contraction step handles ordinary diag(M %*% t(D)) and np.diag(M @ D.T) for supported matrix operands. It evaluates M once in the original order, even if it includes a solve, and takes matching row products in bounded blocks. This works for rectangular M and asymmetric V in M = D V. A full covariance reader prevents projection. Large, nonfinite or unsupported operands can force ordinary evaluation, including its square allocation. The planner streams eligible private left products as described below. An explicitly requested or shared product still requires storage.

Before private streaming, the [R probe](prediction-r.R) at 100,000 rows with ten mixed columns had an 8 MB largest allocation. The [Python probe](prediction-python.py) at 3,072 rows and 16 predictors recorded 0.755 MiB of traced allocations for the projected expression, 144.379 MiB for the full graph and 0.027 MiB for the dedicated operation. These measures differ from sampled process RSS. Accumulation order can still vary by BLAS. R uses a double matrix product for the final reduction after extended-precision rowSums changed a cancellation case.

## Private products and validation · d5gf, wwvb

After projection the scheduler counts live readers again. A single-use, uncomputed D V can stream when the requested result is the diagonal of (D V) Dᵀ. The original coefficient expression, including a deferred inverse or solve, remains an input. A separate refusal flag lets an unsupported stream try an ordinary contraction before materializing a square. A shared, returned or previously computed D V stays available. This currently applies to that contraction, not arbitrary chains of row operations.

The [R measurements](stream-r.md) and [Python replay](stream-python.py) compare a private product to a block that also returns the product. For 70,003 × 96 mixed inputs, [Python medians](stream-python.csv) changed from 20.26 to 12.08 ms with one worker and from 19.16 to 6.64 ms with four. Traced peak allocation fell from 67.81 to 0.61 MiB. Native scratch and term tables are excluded. The 4,000 × 512 dense case slowed from 38.14 to 41.51 ms at one worker and improved from 38.01 to 21.80 ms at four. These comparisons include collection of the extra output. They do not isolate kernel runtime.

The [simplification audit](simplification.md) moved validation to producing registers, including the stronger bounds needed by product consumers. It records why separate accumulation kernels and public operations remain useful. No timing crossover was added.

## Demand and performance follow-up

The shared reverse pass unions requirements across live consumers and propagates through transposes. Diagonal and selection readers can coexist for symmetric unweighted Grams. Equivalent selections share the design even across separately written products. If an equivalent full matrix is already planned, its indices can supply the result. Scalar reductions consume the preceding projected values. Matrix actions and sums over the full matrix retain all entries to preserve rounding. See the [R](../../r/inst/tinytest/test_graph_selection.R) and [Python](../../python/tests/test_graph_selection.py) regression cases.

The projected path originally displaced a faster mixed full Gram. R now uses selected columns as responses within the existing scratch budget. Python uses a native vector product for a single structured axis and a direct dense column otherwise. A temporary response costs O(n) for one column. Multiple Python axes can share structured moment assembly within the existing scratch budget. A dense unweighted Python diagonal uses a column contraction. The performance audit also led to [early validation of indirect panel inputs](audit-python.md#follow-up-on-derived-responses).

## Factor interfaces

Retain explicit factor interfaces. Choosing a triangular factor specifies orientation, pivoting and solve semantics that a generic inverse request need not imply. [Solver probes](solver-followup.md) include a system accepted by Cholesky but rejected by the R solve condition check.

## Literature implications

[Review and local QR check](litreview-followup.md) motivate exact unions of consumer requests, measuring actual live scratch per worker, and counting distinct traversals saved by a whole group. For nonconsecutive selected columns, refactor the rectangular subset of R before testing reuse. A truncated triangle gave coefficient error 30.15. Benchmark pivot and rank handling before adopting a second QR.
