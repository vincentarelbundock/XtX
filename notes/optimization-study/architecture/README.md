# Product planning and preparation

The graph now handles the product optimizations. The public `design_products()`, `design_prepare()` and `row_kernel()` interfaces have been retired. The generic native evaluator remains available to compiled callers.

## Current interface

```r
design_fuse({
    WX <- w * X
    list(A = crossprod(X, WX), b = crossprod(WX, y), yy = sum(w * y^2))
})
```

Writing `crossprod(w * X, y)` keeps the weights visible to the optimizer when `w` and `y` are ordinary R vectors. In `crossprod(X, w * y)`, R multiplies the two vectors before XtX sees them. They can have different rounding and overflow behavior. XtX preserves the expression's multiplication order when regrouping would be unsafe.

```python
with XtX.design_fuse() as out:
    weights = out.input(w)
    out.output(A=X.crossprod(weights=weights), b=X.T @ (weights * y))
```

Use `quadratic_diagonal(X, V)` alongside prediction for paired evaluation, and `gram_diagonal(X, weights = w)` for column sums of squares. Reuse the same design across calls to `gram_operator(X, w)`. Local designs cache unweighted layout and cell mappings. Each operator owns its weighted state. `cells = FALSE` disables cross-factor summaries. Bare R matrices lack an owned cache. Wrap one with `design_matrix()` for repeated use.

The graph can combine compatible weighted products and multiple response columns. It avoids creating an unrequested large response Gram for wide matrices. A plain R `crossprod(Y)` still runs eagerly for numeric Y. The graph does not translate arbitrary loss callbacks. Express derivatives as ordinary algebra, or use `design_reduce()` for custom batch code. Batch boundaries and callback counts can change.

## Migration checks

[after.R](after.R) compares the legacy and current R libraries in separate processes. Both weighted expressions, unweighted products and changing-weight diagonals must agree at tolerance 1e-9. See also the focused coverage in `r/inst/tinytest/test_graph_moments.R`, `test_graph_reuse.R`, `test_gram_cells.R` and `python/tests/test_products.py`.

The table shows the median of three runs pinned to one CPU, in milliseconds. Each large product case uses 300,000 rows and 11 repetitions. The operator case uses 20,000 rows, nine repetitions and six different weight vectors.

| Operation | Old direct | Old prepared | Graph or automatic cache |
|---|---:|---:|---:|
| Unweighted numeric | 3.630 | 3.467 | 3.702 |
| Unweighted factor slopes | 1.687 | 1.588 | 1.740 |
| Weighted numeric, scaling X | 4.871 | 4.763 | 5.383 |
| Weighted factor slopes, scaling X | 2.269 | 2.126 | 2.742 |
| Three-factor operator diagonal | 1.579 | 0.297 | 0.299 |

Scaling the response instead took 6.504 ms and 3.787 ms respectively. Automatic caching matched manual preparation in this operator test. The graph still costs about half a millisecond more for the weighted pair than the former direct function. These are kernel and scheduling measurements, not regression fit timings.

XtX.fit now passes designs to `gram_operator()` with the cell preference. The local fastglm checkout passes the plain design through its existing `xtx_eval_v4` interface and uses graph operations for predictions and fallback moments. The former R callback bridge, named product buffers and unused native table wrappers were removed. R's structure cache now stores just two size estimates.

## Historical audit

The remaining scripts in this directory use the **previous** product API. Their figures explain why the implementation changed. [fastglm.R](fastglm.R) is the preliminary adapter experiment on the earlier checkout.

In R (`r/R/design_eval.R`) and Python (`python/src/XtX/_graph.py`), a product call in a graph was one operation followed by list or dictionary lookups. The planner could not see the requested algebra alongside ordinary matrix operations. For example, [reuse.R](reuse.R) counts two calls to `xtx_gram_xty` for this block.

```r
design_fuse({
    p <- design_products(X, y = y, outputs = c("xtx", "xty", "yty"))
    list(p = p, xx = crossprod(X), xy = crossprod(X, y))
})
```

One joint calculation suffices. [reuse.py](reuse.py) also counts two dense Gram calls in Python for a product requesting just `xtx` alongside `D.crossprod()`.

### Local cost

[products.R](products.R) measures medians in milliseconds on one thread. Each call returns the Gram and the product with one response. The prepared column excludes preparation. Wrapped runs the existing product function inside a graph. Algebra uses two ordinary cross-products inside a graph, including `w * y` for weighted fits. All comparisons passed at tolerance 1e-9.

| Rows | Columns | Weighted | Direct | Prepared | Wrapped | Algebra |
|---:|---:|:---:|---:|---:|---:|---:|
| 1,000 | 11 numeric incl. intercept | No | 0.240 | 0.170 | 0.505 | 0.270 |
| 1,000 | 11 numeric incl. intercept | Yes | 0.247 | 0.166 | 0.528 | 0.435 |
| 300,000 | 11 numeric incl. intercept | No | 3.514 | 3.413 | 3.965 | 3.628 |
| 300,000 | 11 numeric incl. intercept | Yes | 4.884 | 4.750 | 5.373 | 6.507 |
| 300,000 | 81 with factor slopes | No | 1.704 | 1.616 | 2.054 | 1.740 |
| 300,000 | 81 with factor slopes | Yes | 2.252 | 2.142 | 2.704 | 3.711 |

Wrapping the current function adds overhead. A standalone request should go straight to the shared executor. The previous graph recognized a narrower set of joint products than the direct routines, particularly for weights and multiple responses. Compare `r/R/graph.R` and `graph_tiles.R` with `xtx_gram_xty` in `algebra.R`, and Python's `_graph.py` with `_products.py`.

### Remote cost

[remote.R](remote.R) and [remote.py](remote.py) count DuckDB statements on 1,000 rows after initial metadata discovery. The six outputs are the unweighted and weighted versions of X'X, X'y and y'y. All six agreed numerically across paths.

| Design | R products | Python products | Ordinary graph in either language |
|---|---:|---:|---:|
| X | 1 | 1 | 1 |
| Row-scaled X | 3 | 5 | 1 |

The previous SQL scheduler can merge the first queries of independent functions. A scaled product issues follow-up queries inside each function. Expose the independent reductions together. Scaling enters the Gram twice, X'y once and y'y zero times. Both bindings also used two statements for a diagonal and X'y. Streaming issued one SELECT but transferred the input rows. Statement counts alone say little about transferred bytes or physical scans.

## What preparation buys

[prepare.R](prepare.R) uses 20,000 rows and nine randomized batches of six changing weight vectors. Median milliseconds per operation exclude initial design construction and plan preparation. All results agreed.

| Operation | Fresh each time | Reused plan |
|---|---:|---:|
| Matrix weighted Gram, 8 columns | 0.374 | 0.256 |
| Formula weighted Gram, 8 columns | 0.396 | 0.275 |
| Three-factor operator with diagonal, 100 columns | 1.557 | 0.287 |

## Reproduction

Run `Rscript notes/optimization-study/architecture/after.R OLD_LIBRARY NEW_LIBRARY` from the repository root. Each library directory must contain the corresponding XtX installation. For the historical scripts, use the legacy R and Python packages. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. Local timings use the R package microbenchmark, with 51 repetitions for small designs and 11 for large ones in products.R. These tests measure individual operations. They do not establish end-to-end estimator speedups.
