# Canonical forms for Gram diagonals and traces

## Accepted changes

The R recorder now recognizes the explicit `x` and logical `names` arguments on a recorded Gram or design cross-product. It expresses `names = FALSE` as a main-diagonal demand followed by `unname`. Thus a named and unnamed result can use the same diagonal. Constructor arguments and unusual calls keep ordinary dispatch. With a 30 by 3 design, `diag(x = g, names = FALSE)` and `t(D) %*% y` used one panel, with the expected names and dimensions.

In NumPy, uncomputed Grams made with an in-memory Design, including weighted Grams, can now receive `G.diagonal()`, `G.trace()`, `np.trace(G)`, and the corresponding explicit positional and keyword defaults. The recorder normalizes the demand to the existing main diagonal and, for a trace, a subsequent host sum. It tests function identity and concrete argument types. A nonzero offset, changed axis, requested accumulator dtype, or output array does not take this shortcut. A computed array retains its methods and mutations. A vector supplied to `np.diag` still constructs a matrix. The shared planner retains a full Gram if another consumer requires it.

The trace still allocates a length-p vector. This removes the quadratic allocation without changing the reduction to a direct sum over all cells. Fused arithmetic can differ in its last bits from a materialized BLAS Gram.

## Experiment

With 50 rows, 3,072 predictors and one worker, the projected trace used 0.50 MiB of peak Python-traced allocations against 144.00 MiB for the explicit materialization control. Both returned 153161.11694896134. The control includes the graph's output copy. One Gram alone would occupy 72 MiB. This is a local allocation probe, not a universal peak resident-memory estimate.

Run each mode in a fresh process using the installed Python build, with OPENBLAS_NUM_THREADS and OMP_NUM_THREADS set to 1.

~~~python
import sys, tracemalloc
import numpy as np
import XtX

x = np.asfortranarray(np.random.default_rng(14).standard_normal((50, 3072)))
d = XtX.from_array(x)
XtX.options(threads=1)
with XtX.design_fuse() as f:
    f.output(smoke=d.sum(axis=0))
tracemalloc.start()
with XtX.design_fuse() as f:
    g = d.T @ d
    z = g.trace() if sys.argv[1] == "projection" else f.compute(g).trace()
    f.output(value=z)
print(tracemalloc.get_traced_memory()[1] / 1024**2, f["value"])
~~~

## Remaining boundaries

* `t(D) %*% y`, `D.T @ y`, and supported `np.dot(D.T, y)` already record a design cross-product. Transposing a design twice via R's t or Python's .T already returns the design.
* `np.matmul` on deferred nodes uses the graph product operation. Direct design operands have `__array_ufunc__ = None` so that ndarray and pandas operators defer to reflected design methods. Enabling the entire protocol solely to support a single ufunc risks altering multiplication, division and broadcasting. Likewise, `np.transpose(D)` currently returns a dense ndarray. Substituting a design view would change its public type and indexing. Keep these separate from recorder-only changes.
* `diag(D %*% V %*% t(D))` and `np.diag(D @ V @ D.T)` need a product-diagonal planner operation. Replacing them unconditionally with the quadratic API loses independently requested products, can reject nonfinite inputs and can change cancellation behavior. R's early shape probe also needs attention. Use the explicit quadratic operation until both frontends handle these demands.
* [Python checks](../../python/tests/test_graph_canonical.py) assert dead Gram stages, default signatures, mutable completed results, and host fallbacks. [R checks](../../r/inst/tinytest/test_graph_canonical.R) cover names, a shared panel, full reuse and errors.
