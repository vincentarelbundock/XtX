# Keep the planner. G1 failed in one of 20 cells.

The latest attempt passed 19 cells at the unchanged 1.25 limit. The [first row-tiled build](results/g1-tiles.txt) passed 12 and the [panel build](results/g1-panels.txt) passed 7. Each run timed both archived references again. All 20 current direct results agreed with the two archived blocks at the tested tolerances. Every weighted Gram was exactly symmetric. **Phase 6 did not start.** The crossprod weights argument is gone as Vincent requested independently.

## Losses first

Four threads. Each cell gives median milliseconds / process peak MiB. The first two rows include the entire logistic step with host arithmetic. Parentheses give DuckDB statements / physical table scans. Main is bcdb4323, PR is ccb4a2b5. Direct uses ordinary algebra. The references use their diagonal helpers, including in the robust report.

|Case|Direct|Main|Main block|PR|PR block|
|---|---:|---:|---:|---:|---:|
|R logit|7.50/206|24.43/263|10.26/202|21.94/264|8.44/203|
|Python logit|6.78/183|399.81/178|8.21/178|432.99/178|6.92/178|
|R leverage|93.20/403|0.85/238|0.84/238|1.18/239|0.67/239|
|Python leverage|24.38/324|0.75/161|1.07/161|0.72/161|0.72/161|
|R f|92.60/422|8.77/255|12.87/257|9.07/255|16.61/256|
|Python f|48.46/325|3.46/165|7.31/166|3.92/165|6.83/166|
|R fg|129.80/479|11.73/259|15.22/261|11.22/257|16.36/261|
|Python fg|70.59/373|5.49/166|8.48/169|4.61/167|8.52/169|
|R 128|52.44/252|78.41/284|61.94/285|71.66/266|71.49/285|
|Python 128|57.38/227|66.86/181|67.81/181|51.66/181|58.20/182|
|R 512|109.45/275|157.75/287|97.25/306|98.06/288|159.85/308|
|Python 512|93.38/220|124.79/191|112.13/194|89.42/191|115.84/194|
|R db|178.80/301 (5/5)|142.33/292 (5/5)|135.54/303 (3/3)|153.79/293 (5/5)|132.52/308 (3/3)|
|Python db|68.70/248 (5/5)|65.96/242 (5/5)|67.39/243 (4/4)|68.37/239 (5/5)|57.71/238 (4/4)|
|R gramdiag|0.97/246|0.33/234|0.65/233|0.32/234|0.49/234|
|Python gramdiag|0.31/160|0.19/156|0.19/156|0.16/156|0.19/156|
|R small|0.09/182|0.10/186|0.69/209|0.10/186|0.56/209|

The factor reports use 200,000 rows, a numeric and 100 levels (f), plus 30 more levels (fg). Dense reports use 20,000 × 128 and 4,000 × 512. Small is R least squares on 100 × 4. Peak includes startup and inputs. Seven warm repetitions per process, with 50 solves per small timing. Reference runs were earlier on this machine. [Raw results](results/reports.txt) include pre-call RSS and checksums.

Leverage dominates the factor losses. Ordinary algebra materializes the 200,000 × 101 intermediate. Its 154 MiB alone explains most of the extra peak. Keep using the diagonal helper. The Python plain reference logistic step also exposes the cost of the old row-scaling path.

## G1 with b, w and u prepared before timing

One failure below, in milliseconds. Joint is the current three-operation block. Kernel times the dense C binding, including output allocation. Gram includes dispatch. Factor paths use a different kernel. Other is prediction plus score, measured separately. Best is the faster archived three-operation block. [All 20 profiles](results/g1.txt) include both references, full steps and host arithmetic.

|Case, threads|Direct|Best|Ratio|Joint|Kernel|Gram|Other|Host|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|R fg, 4|2.20|1.66|1.324|2.87|—|1.24|0.96|1.96|

All 12 dense cases passed. The changes target individual operations. They use whole dense matrix-vector products, check two entries at once while packing on SSE2, and avoid a temporary combination for unscaled structured products. At 128 columns on one R thread, prediction plus score fell from 4.91 to 2.61 ms and the public Gram from 11.90 to 10.70. Direct time fell from 17.42 to 13.39. Some gains in the ratios also reflect slower reference runs. Python at 10 columns on one thread took 6.13 versus 6.12 previously, while the best block rose from 4.68 to 5.15.

R with two factors at four threads missed by 0.123 ms after 61 alternating repetitions. The Gram used 1.238 ms of a 2.074 ms budget. Prediction and score needed 0.960 ms, leaving a 0.124 ms overrun after rounding. The full step took 4.97 versus 1.41 on the faster reference. Host arithmetic alone measured 1.96 ms, outside G1. Another 0.54 ms separates the isolated direct calls from the reference block. The remaining 1.07 ms includes allocation and timing variation. Component medians cannot uniquely assign savings inside a block. The current block was slower than direct calls here. The gate compares with the archived blocks.

## Database and checks

G2 prototype logistic statements fell from two to one. Eager to queued at 300k and 5M rows took 50.45 to 40.54 and 115.36 to 94.59 ms in R, 19.32 to 14.70 and 76.28 to 60.81 in Python. Timing passed. First-read deployment remains unproven. R blocked collection during Dataptr reads, with 36.1 MiB excess versus 3.8 via Elt. G3 passed 65 of 67 Python consumer probes. ndarray identity, Polars construction and a separate remote centering test failed. Both packages remain eager outside blocks. SQL sums with different grouping keys stay separate. Both suites check that the cancellation example returns 1.

Production diff against bcdb4323, added/removed by source language including bindings, excluding core copies, tests, separate documentation and R roxygen lines, with inline comments and Python docstrings counted as source: C +310/−191, R +401/−325, Python +393/−145.

Sync and website builds passed. R passed 27,874 checks, Python 3,327 with 349 skips. Cross-language parity matched 1,120 results. Model checks include ridge, Gaussian location and scale, signed mixed Hessians, finite differences and spline effective degrees of freedom. The G1 stop leaves the full tier, server containers and CRAN check outstanding.

## Migration and limits

|Use|Change|
|---|---|
|Weighted Gram|Use `crossprod(X, X * w)` or `X.T @ (w[:, None] * X)`. Removed the crossprod argument. Old named calls error on local and remote designs. Other functions keep their weights.|
|XtX.fit, required now|R/reduce.R:139 and R/optim_smooth.R:115 can drop their matrix branches and use `crossprod(D, D * h)` and `crossprod(P$X, P$X * h)`. inst/tinytest/test_reduce.R:25 needs `crossprod(D, D * (p * (1-p)))`.|
|R remote column|Default `as.vector(e)` and `c(e)` preserve the column. Read with `as.vector(as.matrix(e))`. Use `with(X, ...)` for plogis, pnorm and dnorm.|
|Blocks, named calls, with form, compression and diagonal helpers|Retained. Keep using the leverage helper for speed.|

If G1 eventually passes, XtX.fit will also need these changes. No downstream checkout was edited.

- Drop block wrappers in R/gaussian_reduce.R:20,35 and R/objective.R:100. Update R/optim.R:159,182 and R/xtx.fit-package.R:16.
- In R/methods.R:268,355 use `rowSums((x %*% V) * x)` and `rowSums(x^2)`. In R/optim_prox.R:71 use `colSums(P$X^2)`.
- README.md has blocks at 211,240,254 and diagonals at 243,256. Use `colSums(D^2 * mu)` or the curvature vector. In notes/benchmark-plans.R remove wrappers at 43,59 and use weighted column sums of squares at 45,50,52,57,60,63. Remove the wrapper in notes/benchmark-row-kernel.R:23.

Remote rows have no positional order. The Python SQL translator lacks sum and Helmert contrast constructors. The two-predictor tests use two projections of one source. Stored spline bases work. Compact bases and general gram_operator penalties remain separate open tasks rrtv and dme9.
