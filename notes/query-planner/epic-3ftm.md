# In-memory algebraic planner · Kata 3ftm

See [the completion report](epic-completion.md) for the final decisions and verification. Earlier entries below describe successive experiments.
The unit of optimization is one execution request. First combine what the live readers require. Then share computation where the producer, arithmetic and host contracts agree. Keep a valid host route when these checks fail. These results concern in-memory designs only.

## Public interface and implementation decisions

Use ordinary R and NumPy algebra inside design_fuse() for optimizations that require seeing multiple operations. Both packages have removed gram_diagonal() and quadratic_diagonal() from the public API. The internal implementations remain available to kernels and tests. The [numerical example](convenience.md) shows why a written matrix product must retain its arithmetic order.

The production changes consolidate coefficient preparation, deduplicate symmetric pairs in C and reuse projected prediction diagonals. See [selection timings](coordinates.md) and [diagonal timings](lifetimes.md).

## Integrated kernels and follow-up trials

**Response products.** The [planner](../../c/src/plan.c) marks the responses of a compatible Gram and discovers their square consumers in one scan. When the responses are pending, it postpones the dependent weighted products together. Previously the graph could discard a weight before the Gram step and replan without fusion. The hosts pass disjoint ranges to [the moment kernel](../../c/src/structured.c). It packs the responses once and updates the requested squares alongside the design Gram and the response rectangle. A missing square costs no accumulator, and unrelated responses never multiply each other. Workers still need scratch for requested results. Existing memory limits, operand checks, interrupt tiling and ordinary execution on decline remain.

The augmented square route and both of its shape checks (p² ≤ n and response width ≤ p) are gone from in-memory execution. The [full graph comparisons](trials/response/README.md) cover partial, complete, deferred and declined requests. They include caller costs omitted from the original prototype.

**Quadratic forms.** The [mapped table builder](../../c/src/contract.c) stores only reachable combinations when terms share factor codes, levels and coding conventions. The admission cap is unchanged. In [312 dispatch comparisons](trials/dispatch/README.md), favoring tables for mixed designs improved many cases but slowed repeated numeric slopes and wide explicit contrasts. Keep the existing sparse dispatch for now. These comparisons exercise the internal quadratic kernel. Written matrix products still preserve the order of multiplication, so the compact-table timings do not estimate a speedup for prediction diagonals expressed that way.

**One execution algorithm (wvrr, 9e1g).** The [isolated trial](trials/universal/README.md) is now integrated in both hosts. The [scheduler and full Gram experiments](full/README.md) cover projected term pairs, shared diagonals, full-output controls and six families of alternative algorithms. Full Gram requests retain their specialized arithmetic. Partial requests skip unrelated term pairs, and worker layouts are shared.

**Packing and scratch (d24b).** The [follow-up](full/packing/README.md) removes redundant input panels, output copies and moment buffers where the layouts permit. It also identifies the remaining costs of separate numeric columns and mixed designs.

**Ordinary matrices (GitHub #38).** The [initial investigation](ordinary-arrays.md) led to [role-specific capture and dense execution](speed/README.md). Eligible real double matrices now share the planner in both languages. Full Grams run through the host. The diagonal and response can share a panel, and a private prediction product can stream. Full Gram overhead remains visible in R.

**Planner speed (Kata s8qy).** [R](speed/r.md) registers operands by identity and defers axes. [Python](speed/python.md) records a flat graph and reads current array headers. The [C planner](speed/c.md) indexes consumers, stages and product candidates. The [combined report](speed/README.md) covers execution, retries, allocation and the three prototypes left out of production.

## Isolated prototypes

| Investigation | Result and next decision |
|---|---|
| [Independent response squares](prototypes/response/README.md) | Direct destinations cut median single-worker execution time by about 15% in Python and 13% in R against estimated dispatch. See the subsequent graph trials above. |
| [Compact shared-factor tables](prototypes/compact/README.md) | For mapped contrasts, omit impossible combinations of levels. A 512-level slope table fell from 2 MiB to 4 KiB. Row execution still wins some cases. |
| [Common Gram requests](prototypes/requests/README.md) | The symbolic C prototype preserved whole axes, rectangles and diagonals and matched exhaustive coverage on 10,000 random request sets. Use this representation to explore sharing between kernels. Keep specialized numerical algorithms. This prototype measures coverage only. |

## Simplification investigations at c882c760

Kata milestone cv7t groups completed investigations under 3ftm. The original recommendations below precede the implementation and prototype results above.

| Issue | Recommendation |
|---|---|
| bads | [Consolidate four coefficient table builders](consumers.md). The isolated patch also removes a forwarding function. |
| nc7g | [Share symmetric pair deduplication in C](coordinates.md). Measure end-to-end performance and retain native selector semantics. |
| jqa3 | [Share equivalent projected diagonals](lifetimes.md) before counting readers. Keep separate projection and execution accounting. |
| f5ak | [Describe Gram destinations together](regions.md) and prune unused term pairs early. Keep specialized diagonal accumulation. |
| rtby | [Write individual response squares](augmentation.md) before removing the two augmentation guards. |
| 2ywm | [Compact shared-factor tables](sparse-gate.md) before reconsidering the sparse quadratic gate. |
| jx64 | [Share eligibility checks](convenience.md). Keep useful helper implementations internal and preserve the arithmetic order of written products. |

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

Inside a block ordinary main diagonals of eligible Grams already request the direct kernel, including weighted cases. Outside a block eager evaluation constructs the full matrix before diagonal extraction. Use design_fuse() to enable the linear-storage route.

The new contraction step handles ordinary diag(M %*% t(D)) and np.diag(M @ D.T) for supported matrix operands. It evaluates M once in the original order, even if it includes a solve, and takes matching row products in bounded blocks. This works for rectangular M and asymmetric V in M = D V. A full covariance reader prevents projection. Large, nonfinite or unsupported operands can force ordinary evaluation, including its square allocation. The planner streams eligible private left products as described below. An explicitly requested or shared product still requires storage.

Before private streaming, the [R probe](prediction-r.R) at 100,000 rows with ten mixed columns had an 8 MB largest allocation. The [Python probe](prediction-python.py) at 3,072 rows and 16 predictors recorded 0.755 MiB of traced allocations for the projected expression, 144.379 MiB for the full graph and 0.027 MiB for the dedicated operation. These measures differ from sampled process RSS. Accumulation order can still vary by BLAS. R uses a double matrix product for the final reduction after extended-precision rowSums changed a cancellation case.

## Private products and validation · d5gf, wwvb

After projection the scheduler counts live readers again. A single-use, uncomputed D V can stream when the requested result is the diagonal of (D V) Dᵀ. The original coefficient expression, including a deferred inverse or solve, remains an input. A separate refusal flag lets an unsupported stream try an ordinary contraction before materializing a square. A shared, returned or previously computed D V stays available. This currently applies to that contraction, not arbitrary chains of row operations.

The [R measurements](stream-r.md) and [Python replay](stream-python.py) compare a private product to a block that also returns the product. For 70,003 × 96 mixed inputs, [Python medians](stream-python.csv) changed from 20.26 to 12.08 ms with one worker and from 19.16 to 6.64 ms with four. Traced peak allocation fell from 67.81 to 0.61 MiB. Native scratch and term tables are excluded. The 4,000 × 512 dense case slowed from 38.14 to 41.51 ms at one worker and improved from 38.01 to 21.80 ms at four. These comparisons include collection of the extra output. They do not isolate kernel runtime.

The [simplification audit](simplification.md) moved validation to producing registers, including the stronger bounds needed by product consumers. It records the original rationale for separate accumulation kernels and public operations. No timing crossover was added.

## Demand and performance follow-up

The shared reverse pass unions requirements across live consumers and propagates through transposes. Diagonal and selection readers can coexist for symmetric unweighted Grams. Equivalent selections share the design even across separately written products. If an equivalent full matrix is already planned, its indices can supply the result. Scalar reductions consume the preceding projected values. Matrix actions and sums over the full matrix retain all entries to preserve rounding. See the [R](../../r/inst/tinytest/test_graph_selection.R) and [Python](../../python/tests/test_graph_selection.py) regression cases.

The projected path originally displaced a faster mixed full Gram. R now uses selected columns as responses within the existing scratch budget. Python uses a native vector product for a single structured axis and a direct dense column otherwise. A temporary response costs O(n) for one column. Multiple Python axes can share structured moment assembly within the existing scratch budget. A dense unweighted Python diagonal uses a column contraction. The performance audit also led to [early validation of indirect panel inputs](audit-python.md#follow-up-on-derived-responses).

## Factor interfaces

The public replacement for a factor-based diagonal uses an explicit triangular solve against transposed, permuted design columns, then squared column norms. See the [R example](../../r/R/fuse.R) and [Python example](../../python/src/XtX/_fuse.py). These dense expressions need more memory than the internal blocked solve. Choosing a triangular factor specifies orientation, pivoting and solve semantics that a generic inverse request need not imply. [Solver probes](solver-followup.md) include a system accepted by Cholesky but rejected by the R solve condition check.

## Literature implications

[Review and local QR check](litreview-followup.md) motivate exact unions of consumer requests, measuring actual live scratch per worker, and counting distinct traversals saved by a whole group. For nonconsecutive selected columns, refactor the rectangular subset of R before testing reuse. A truncated triangle gave coefficient error 30.15. Benchmark pivot and rank handling before adopting a second QR.
