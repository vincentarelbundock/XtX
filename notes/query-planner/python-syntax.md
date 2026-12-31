# How much ordinary NumPy syntax reaches the planner?

The most productive place to start is **inside `design_fuse()`, with an XtX design as an operand**. Standard operations already produce a useful graph. The shared C planner can use that graph to skip a Gram and combine its diagonal with another reduction. Some very similar spellings bypass the graph, force evaluation or produce an opaque Python operation.

## Measured coverage

I used the isolated candidate build, NumPy 2.5.5, one worker, an ordinary Fortran-contiguous float64 array `A` of shape (12, 3), `D = XtX.from_array(A)`, length-three `b`, length-twelve `y` and `w`, a 3 × 3 identity `V`, and a 3 × 4 matrix `B`. Each expression got a fresh block. I inspected the recorded operations, stages, steps, already-computed values and execution. In the table, `G` means the uncomputed node `D.T @ D`, with only the displayed result requested. A deferred host operation runs on a concrete value unless another rule has optimized its producer.

| Expression inside the block | Observed behavior |
|---|---|
| `np.diag(A.T @ A)` | NumPy computes it before the block sees an operation. Zero nodes. |
| `X = f.input(A)` then `np.diag(X.T @ X)` | The graph contains input, transpose, product and diagonal. It materializes the product. The raw array remains an ordinary array. |
| `np.diag(f.input(A.T @ A))` | The product has already happened when Python calls `input`. |
| `np.diag(G)`, `np.diagonal(G)`, `np.diag(np.dot(D.T,D))` | The Gram stage is −1. A direct diagonal kernel runs. |
| `np.diag(G), D.T @ y` or `np.diag(G), np.sum(D,axis=0)` | One numeric panel followed by collection. |
| `np.diag(D.crossprod(weights=w))` | Direct weighted diagonal. |
| `np.diag(D.T @ (w[:,None] * D))` | Multiplication and full product survive. Equivalent row scaling has yet to reach this projection rule. |
| `np.diag(G,k=0)`, `np.diagonal(G,offset=0)` | Explicit defaults lead to a deferred host operation and full Gram. |
| `G.diagonal()`, `G.trace()`, `np.asarray(G)` | Access forces computation of the Gram. |
| `np.trace(G)` | Deferred host operation on full Gram. |
| `np.sum(np.diag(G))`, `np.diag(G).sum()` | Skip the Gram. Store the diagonal, then sum it. |
| `G[:,1]`, `G[1,2]`, `np.sum(D @ B,axis=1)` | Selection and axis reduction are deferred host operations. Their producers run in full. |
| `G @ b`, `b.T @ G @ b`, `np.sum(G)` | Products and total are recorded. The Gram survives. |
| `np.linalg.inv(G) @ b`, `np.linalg.solve(G,b)` | The first computes an inverse then multiplies. The second uses a host solve. |
| `np.diag(D @ V @ D.T)` | Both product nodes execute before the diagonal. This can allocate an n × n matrix. |
| `XtX.quadratic_diagonal(D,V), D @ b` | A paired prediction step. |
| `np.transpose(D)` versus `D.T` | The NumPy function uses the dense fallback on a design. The property retains its design reference. |
| `np.matmul(D.T,D)` versus `D.T @ D` | The former raises TypeError because design operands disable ufuncs. `np.matmul(G,b)` is recorded since the node implements ufunc dispatch. |

For the five-output logistic regression, I tested both `H = D.crossprod(weights=w)` and `H = D.T @ (w[:,None] * D)` where `w = mu * (1 - mu)`. With fitted probabilities, score, H, `np.diag(H)` and loss requested, both outputs matched direct NumPy for all five quantities. Both plans computed H once and extracted the diagonal. Neither used a tiled row program. The `together` step listed H, score and loss after several row operations had already run. A shared scheduling step alone does not establish a shared traversal.

## Suggested implementation order

1. **Canonicalize exact default signatures at the frontend.** Route `G.diagonal()` and `G.trace()` through deferred methods. Distinguish ndarray extraction from the vector-to-matrix constructor in `np.diag`. Carry a trace demand only when the source is a known two-dimensional matrix with default axes, offset, accumulator dtype and output. Keep a host fallback for unfamiliar types and arguments.
2. **Share the existing product representation.** Normalize valid row scaling once and let both the Gram and projected Gram use it. Ordinary NumPy `w * A` scales columns when w has length p. XtX also defines design-specific multiplication. Never infer the scaling axis solely from equal dimensions on a square input. Preserve the result of any previously computed node.
3. **Translate index semantics to validated positions.** Begin with scalar integers and simple slices on a known shape. Preserve negative indices, rank, selection order, bounds errors and empty selections. Leave Boolean masks and advanced indexing to NumPy until paired and Cartesian selection can be distinguished. Propagate selections in C.
4. **Keep captures explicit for plain arrays.** A context manager cannot intercept arbitrary ndarray-only operators. The existing `f.input(A)` is an opt-in capture point. It could give the planner a borrowed, validated two-dimensional data source with NumPy semantics. Limit the first version to native float64 arrays without subclasses or mutation barriers. Avoid copying C-contiguous or strided arrays just to make them eligible. Keep `XtX.from_array(A)` as the explicit route to design semantics.
5. **Test both plan and result.** Contrast diagonal-only with shared full output, a prior `f.compute(G)` followed by mutation, k=0 versus k=1, axis defaults, incompatible shapes, integer overflow, NaN, noncontiguous inputs, and independent outputs. `np.diagonal` view writability and block output independence both matter. Keep reassociation, inverse-to-solve conversion and fast trace accumulation separate from syntax normalization because they can change floating-point results or exceptions.

## Reproducing a plan probe

```python
import numpy as np
import XtX

A = np.asfortranarray(np.random.default_rng(423).normal(size=(12, 3)))
D = XtX.from_array(A)
y = np.arange(12, dtype=float)
with XtX.design_fuse() as f:
    G = D.T @ D
    requested = (np.diag(G), D.T @ y)
    stages, steps = f._plan(f._state(requested))
    print(stages, [s for s, _ in steps])
    f.output(values=requested)
```

The private plan methods are for tests. See [NumPy dispatch](../../python/src/XtX/_numpy.py), [node capture and eager barriers](../../python/src/XtX/_graph.py), [frontend lowering](../../python/src/XtX/_plan.py), and [C scheduling](../../c/src/plan.c).
