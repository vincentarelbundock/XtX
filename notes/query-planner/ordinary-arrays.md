# Ordinary in-memory matrices in design_fuse()

**Implementation update.** See [production support, costs and limits](speed/README.md) for the current behavior. The rest of this note records the original feasibility study.

[GitHub issue #38](https://github.com/vincentarelbundock/XtX/issues/38) is feasible with the existing shared planner. **Use the design role at an operation's input, retain the original matrix as the value.** There is no need for a second planner or another public function. The trial below exercises the example only. It is unsuitable for release as a general matrix conversion.

## Prior behavior

I traced the three outputs in the issue with one double matrix X, vector y and square double V.

* R's [block rewriting](../../r/R/fuse_block.R) treats crossprod and %*% as self-recording. Base matrix methods run immediately. The t and diag wrappers also call the original function on ordinary arguments. Consequently design_explain shows zero nodes. With design_matrix(X), the graph has six nodes and both the Gram and covariance products have stage −1. The constructor delegates to as_design for a matrix, which can share the original payload.
* In Python, a context around ordinary arrays alone records nothing. With out.input(A), [Scope](../../python/src/XtX/_graph.py) records input, transpose, matmul, diag, matmul, matmul, matmul and diag. [The lowering code](../../python/src/XtX/_plan.py) describes the array as a double operand behind a SAME node. Its transpose is a node, unlike a wrapped design's Transposed object. Neither the self cross-product nor the right transpose reaches the C planner in its projectable form. Both large products are computed. With XtX.from_array(A), the six nodes reach panel, stream and collect. The panel shares the sum of squares and response product. The second pass streams the prediction diagonal, so even the improved path still reads X twice.
* In [plan.c](../../c/src/plan.c), projectable accepts an external design for the Gram or right transpose. stream_products requires a private product of the same design with a conformable matrix. The scheduler already handles a full intermediate being requested. The existing planner could consume the same records for plain matrices if the hosts supply operation-specific references.
* Wrapping every array eagerly would break role selection and layout. I confirmed that from_array shares an F-contiguous float64 array but copies a nondegenerate C-order array (np.asfortranarray in [the constructor](../../python/src/XtX/_design.py)). It can also convert integer, logical or lower-precision data and generate column labels. A plain input changed after recording and before compute was read at its updated value in both C and F order. Eager conversion would freeze some inputs and alias others.

## Isolated trials

[Python](plain-probe/probe.py) uses a Scope subclass to adapt the predictor at matrix-product dispatch. The [R probe](plain-probe/probe.R) substitutes process-local block handlers in a fresh Rscript and shares one dense wrapper per predictor. Both leave V and y as ordinary right operands in the example. They are narrow probes of routing, not general implementations. In particular they do not guarantee host behavior on other operations, mutations or escaped transposes. Python falls back to normal input recording on C-order arrays. Production code was unchanged.

The [R measurements](plain-probe/r.csv) and [Python measurements](plain-probe/python.csv) include 72 configurations with one and four requested XtX workers. For the three outputs together, values and dimensions matched eager evaluation at tolerance across all runs. The table shows one-worker medians of seven warm calls in milliseconds and sampled peak process RSS rise, in MiB, from one separate warm call. Wrapped construction occurred outside the timer. The adapter cost is included in the trial. For Python the table uses F-order X and V.

| Host | Shape | Eager | Current plain block | Prewrapped | Trial | RSS rise, plain → trial |
|---|---:|---:|---:|---:|---:|---:|
| R | 16 × 4 | 0.009 | 0.171 | 1.662 | 1.222 | 0.20 → 0.20 |
| R | 3,000 × 32 | 54.95 | 155.44 | 23.95 | 32.08 | 70.22 → 1.10 |
| R | 32 × 1,536 | 65.95 | 57.39 | 10.12 | 7.99 | 18.88 → 0.97 |
| R | 384 × 384 | 52.08 | 28.89 | 6.93 | 4.14 | 4.59 → 1.09 |
| Python | 16 × 4 | 0.005 | 0.080 | 0.117 | 0.102 | 0.02 → 0.01 |
| Python | 3,000 × 32 | 15.32 | 22.45 | 0.56 | 0.51 | 69.42 → 0.53 |
| Python | 32 × 1,536 | 23.20 | 21.71 | 9.13 | 9.13 | 18.39 → 0.56 |
| Python | 384 × 384 | 7.28 | 7.50 | 3.52 | 3.69 | 2.26 → 0.52 |

The trial selected panel + stream + collect on all eligible shapes. For the tall matrix, a single dense covariance would occupy 68.66 MiB. For the wide matrix a single Gram would occupy 18 MiB. The RSS reductions are consistent with eliminating both. The [sampler](guard/rss.c) may miss short-lived allocations. The measurements exclude the original arrays and any prewrapped copies. Peak allocation tracing is still needed. The C-order Python control stayed near 69.42 MiB with an unoptimized plan. Python trial plan construction for F-order, excluding graph capture, took about 5–9 µs. R took about 57–169 µs. The trial adds about 1 ms on tiny R inputs. Four-worker Python wide timing was slower than eager (16.29 vs 13.30 ms). Concurrent work and separate runtimes introduced substantial timing noise, particularly for R. These timings justify testing the design, not accepting the implementation.

## Proposed implementation order

1. **Keep an ordinary operand and its role separate.** Intern a graph-local reference to an exact, positive-size, real double 2D operand. A predictor edge may refer to a lightweight dense design descriptor pointing at the same storage. The same buffer may also be a response, coefficient matrix, solve input or requested value. Keep those edges and host calls ordinary. Preserve identity across repeated uses. Keep array ownership and lifetime pinned through execution and recheck mutable metadata and numeric safety at compute time. Avoid a global dense type change, which would misclassify V and y.
2. **Capture using the existing frontend machinery.** For R, route only resolved base crossprod, %*% and t through the existing block handlers. Keep named and positional argument handling, masking, promise forcing, S3/S4 dispatch, helper functions and unsupported calls intact. Record transpose lazily, retaining its ordinary result when it escapes. Allow a projected plain Gram in the diag recognition guard in fuse_block.R. In Python, recognize out.input and its default matrix transpose during graph normalization. Preserve the graph's original argument nodes and fallback semantics. Restrict to exact ndarray and native float64, including the appropriate main-diagonal checks. Use actual operation identity. Do not infer a self Gram from equal-valued arrays.
3. **Normalize at planning time.** Emit the same cross, product, right_transpose and diagonal records as for a dense design. Retain input and transpose nodes if independently used. The current record encoders append dependency IDs not in the lowered operand list. Merely substituting a negative design ID would leave extra operands that invalidate the planner's arity checks. Remove only proven transparent identity and default transpose dependencies from these edges. Recompute or decline if a node was already evaluated or is mutable through an alias. On refusal restore the original host operands and do not loop on the same plan.
4. **Make layout a property of the reader.** Start with column-major aligned storage and base R matrices. For Python's usual C order, extend [pack_numeric](../../c/src/tiles.c) with row and column strides in elements. Both the panel and streamed product already pack bounded blocks here. Keep the contiguous-column memcpy when applicable. Wire the same layout through _tiled.py, _plan.stream, py_dense_quad and the tile expression adapter. Currently these paths require or force F order. Handle V separately as a read-only BLAS operand, using a transpose flag for C order where possible. Check integer overflow and alignment before reading. Test reversed views, non-unit strides and broadcast views before accepting them. A full n × p conversion at capture would erase part of the benefit.
5. **Protect observable behavior.** In R I observed prediction names lost with a named wrapped X, and an extra dimnames=list(NULL,NULL) for an unnamed p × 1 response product. Restore exactly base diag's matching name rules, including names=FALSE, and test unnamed, duplicate and empty names. In NumPy 2.5.5, requesting both G and np.diag(G) yielded a writable independent diagonal from the current block, versus a read-only sharing view under eager NumPy. Decide explicitly how the existing independent-output convention in _graph.collect applies. Test live intermediates, changes before and after compute, dtype propagation, warning modes, NaN/Inf, tiny and extreme operands, catastrophic cancellation, zero dimensions, nonconformability, custom classes and R matprod options. Preserve (X V) Xᵀ order even for nonsymmetric V.
6. **Expand only after profiling.** Check diagonal alone for O(np) work and O(p) output, score alone and alongside it, and prediction diagonal alone with and without a live X V. Run interleaved controls for unsupported graphs and existing dense and structured designs. Track host capture, planning, execution and allocations separately. Then evaluate selected entries, column and row reductions, compatible products and multiple solves. Solve operands must retain ordinary matrix semantics. Weighted expressions need specific shape and recycling guards because R's vector recycling and NumPy's trailing-axis broadcasting differ. No shape threshold is justified by the current evidence.

## Replay

Run in the repository root with a current Python installation and a synchronized installed R package on the library path. The R adapter modifications end with each child process. The probes write the CSV to standard output.

```sh
p=notes/query-planner/plain-probe
work=$(mktemp -d)
cc -shared -fPIC -pthread -O2 notes/query-planner/guard/rss.c -o "$work/rss.so"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
taskset -c 8-11 python/.venv/bin/python "$p/probe.py" "$work/rss.so" >"$work/python.csv"
echo n,p,threads,mode,time_ms,plan_us,rise_MiB,steps >"$work/r.csv"
for mode in trial wrapped plain eager; do
    taskset -c 8-11 Rscript "$p/probe.R" "$mode" "$work/rss.so" >>"$work/r.csv"
done
```

## Full Gram parity and direct dense execution

For the full Gram of an ordinary unweighted dense matrix the winning plan is already the host operation. Keep the original array or matrix in the captured node. When backward analysis says FULL, execute base::crossprod(A) or A.T @ A on that original buffer. Use the host's allocation, BLAS, thread policy, dispatch and exceptional-value semantics. Do the same if a selector also reads the full matrix. A required matrix can be reused as is. A dummy dense design wrapper would move existing wrapper overhead into an ordinary call. In particular:

* The existing Python [Design.crossprod](../../python/src/XtX/_design.py) iterates over dense_chunks and adds each temporary Gram into a separately zeroed square. A single raw A.T @ A avoids that extra square and repeated sums. NumPy can use either contiguous order directly. A T view is sufficient. Calling np.asfortranarray up front needlessly copies a common C-order input. Retain weighted and scaled rules separately.
* In R [xtx_gram](../../r/R/algebra.R) does general design setup and routes through structural, Jacobian and fallback logic. Full matrix inputs can call the original primitive without passing through this path. Preserve user matprod options and exceptional data. A direct dsyrk alone can differ from base R on nonfinite inputs or when internal products are requested. R does its own checks.
* If the same C core needs a full product for a contiguous input, use the existing BLAS wrappers with physical leading dimension and orientation (transpose on column-major n × p, no transpose on row-major represented as column-major p × n). A symmetric result needs one triangle and a mirror. Write into the final output buffer. No whole-array staging, additional range prepass, generic row reconstruction, or worker-local square is necessary. Validate dimensions against BLAS integer width and dispatch unsupported layouts to the host. Reserve XtX packing for derived operands or blocks consumed by multiple compatible projections. BLAS may still pack internally.
* Target negligible **absolute** overhead for tiny blocks. For expensive full outputs require no systematic slowdown in both hosts, including when explicit diagonal/selection readers share the result. For one supported R base call with no other consumers a syntactic fast return is an option only if the callee resolves to the original primitive. For Python the existing context and input capture cost cannot disappear merely by changing numerical kernels.

### Baseline components

The [Python baseline](plain-probe/full-python.csv) and [R baseline](plain-probe/full-r.csv) cover direct, wrapped and block calls. Each entry is a separately measured median in microseconds with one worker. Times in a row are independent experiments and cannot be added. Python here uses F-order data. Both C and F results are in the CSV. The current R plain block runs eagerly. The current Python block uses out.input.

| Host, shape | Capture | Plan | Range check | Allocate | Preallocated product | Eager | Plain block | Wrapped block |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R 16 × 4 | 104 | 14.8 | 1.2 | 1.5 | 0.1 | 0.8 | 38 | 264 |
| R 32,768 × 32 | 186 | 13.8 | 757 | 17 | 1,714 | 2,670 | 2,812 | 7,428 |
| R 128 × 768 | 124 | 24.0 | 69 | 178 | 3,439 | 3,844 | 3,945 | 5,495 |
| R 384 × 384 | 205 | 14.8 | 168 | 67 | 2,611 | 2,702 | 3,004 | 3,841 |
| Python 16 × 4 | 21 | 2.5 | 0.2 | 0.3 | 1.6 | 1.6 | 34 | 26 |
| Python 32,768 × 32 | 22 | 2.5 | 641 | 0.4 | 2,626 | 2,627 | 2,728 | 2,733 |
| Python 128 × 768 | 23 | 2.4 | 64 | 0.7 | 4,630 | 4,556 | 4,669 | 4,906 |
| Python 384 × 384 | 21 | 2.4 | 91 | 0.3 | 2,281 | 2,279 | 2,332 | 2,382 |

[Capture in R](plain-probe/full.R) uses a wrapped crossprod and returns NULL to avoid evaluating it. [Capture in Python](plain-probe/full.py) records the input and self product with no requested output. Both include entering and leaving the empty-output scope. Plan times use prepared records and request flags. Range checks measure the cost of an extra XtX safe_product scan as a counterfactual, not a claim that eager multiplication performs it. Allocation is a zeroed R numeric matrix or uninitialized np.empty, excluding subsequent first writes in NumPy. Preallocated products use [R-linked BLAS dsyrk and triangle mirroring](plain-probe/full.c) on ordinary finite examples or np.matmul with out. The R probe checks the result against base::crossprod. Full calls include their own result allocation. Prewrapping and test input creation are outside the timings. R uses the installed BLAS and NumPy its own BLAS. Tests ran in a shared environment. Repeat across BLAS backends and thread configurations before making parity claims.

```sh
p=notes/query-planner/plain-probe
work=$(mktemp -d)
cp "$p/full.c" "$work/"
(cd "$work" && PKG_LIBS="$(R CMD config BLAS_LIBS)" R CMD SHLIB full.c)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 11 Rscript "$p/full.R" "$work/full.so" >"$work/full-r.csv"
taskset -c 11 python/.venv/bin/python "$p/full.py" >"$work/full-python.csv"
```
