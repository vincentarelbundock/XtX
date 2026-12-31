# Dispatch log

## 0. Review at bcdb4323

Kata epic bn6h, phases 0–9 khcr rev9 sfpv hyfr 5ecp x326 6ep7 kf0b qe98 qqdc.
All commands use ulimit -c 0. Private R_LIBS=$PWD/.dispatch/lib, make py-install and python/.venv/bin/python.
Built ccb4a2b5 with git archive inside .dispatch/pr, R CMD INSTALL to prlib and uv pip install --target .dispatch/prpy. Python -S with prpy and site-packages on PYTHONPATH avoids editable shadowing. No other checkout used.

make test 27173 results, 155 files, no failures. make py-test 3250 passed, 349 skipped.
Results in results/. Audits ran with hardcoded library paths removed and 1 worker. A 12 GiB virtual limit failed OpenBLAS initialization, 64 GiB and MALLOC_ARENA_MAX=2 worked. Audit compares flattened values so add shape checks. Base crossprod(matrix, weights=w) on R 4.5.3 treats w as y, returning p by 1. Dispatch must survive binding.
G1 baseline via g1.R and g1.py, both builds at 1 then 4 OMP_NUM_THREADS, matching OPENBLAS_NUM_THREADS, BLIS_NUM_THREADS and MKL_NUM_THREADS. Columns are case, direct and block median milliseconds over nine alternating warm runs. Dense cases use matrix constructors. Recipe baseline via python notes/dispatch/recipes.py measures whole chunks including startup, not isolated kernels. Bootstrap plot refers to XtX but defines xtx.

Review changes preserve D1–D8. Bare stats::plogis is a .Call with no dispatch. Apply section 4's explicit exception with the existing with method, and keep a negative test for bare calls. Compare rowwise remote results by key because backend order is unspecified. Require rowwise multiplication of actual entries before reducing, since pushing powers inside products can overflow. Clarify G1 summary and independent gate consequences.

## 1. Main defects

Reproduction with focused Python tests extracted into .dispatch (pytest -k 'uncentered_slope or center_changed or remote_shift or cpu_mask_change') gave 6 failures of 33. Five remote QR failures at 1.7e9 and 2 default workers for one available CPU. The R one-level contrast probe passed all six cases so no port. The R no-intercept slope variance probe failed for ~0 + f + year. Apply current CPU count only when no explicit override is set.

QR port uses only the reviewed QR hunks of ae577925, e520a60d and f54abf52, including host registration. Sampled values choose shifts, terms prove the transform. Removed internal prototype checks with their retired C entry points. Preserved the actual transform, rank and variance assertions and added weighted and unweighted large-offset predictions against LAPACK. No planner changes.

R install flagged a stale QR caller. Updated primitives_lookup.R in the QR commit. Renamed arguments pass through the primitive's original call in grouped crossprod and both tcrossprod methods. Bound numeric columns retain design dispatch. A dense subset with another design uses ordinary column arithmetic to avoid extra model attributes. Initial overlapping library reinstalls interfered with subprocess checks. Isolated make test 27500 results without failures and make py-test 3281 passed, 349 skipped. Focused remote QR 509, centering 169, weights 214 passed.

## 2. Contracts before dispatch changes

New tinytest file 256 checks and pytest file 21 tests green with explicit known failures. Exclude QR's extra moments attribute only. Python row scaling already works on the database when followed by a reduction. Its audit attempted np.asarray of an uncollected relation. Retain existing route tests while G1 is unresolved. More contrast, two-way and new-data cases to add.

Vincent changed G1 during phase 3. Precompute b, w, u on both sides and compare the same three XtX results. Serial host arithmetic stays in the full report only, first with a gap breakdown. Earlier g1-base.txt is full step evidence, not a verdict on revised G1. Keep the 1.25 limit, all sizes, thread budgets, accuracy and removal condition.

Vincent changed the weighted spelling and publishing policy during phase 3. G1 uses the row-scaled product on both sides. Deprecate only the crossprod argument, preserve exact symmetry and list both additional XtX.fit sites. Origin refactor/dispatch already points at 34d18945. Push only that branch after green commits. Evidence and build trees remain unstaged.

Vincent superseded deprecation with removal before phase 5. Transfer kernels, SQL and guarantees first. Reject the old spelling even through forwarded calls, preserve unrelated weights arguments. No compatibility layers for any removals. Include package documentation, recipes, benchmark sources, results, built site and downstream inventory.

## 3. Entrywise dispatch

R and Python transform term components for positive integral powers and absolute value. Numeric binding appends a term to the factor layout in memory. Remote matrix operations use the existing column projection and SQL generator. Preserve pairing of remote columns by doing products on the server. Existing tests expecting rejection of now supported operations became value checks. NumPy masked-array multiplication broke with a general ufunc override, so in memory use reflected operators and priority. make test 27756 clean, make py-test 3301 passed and 349 skipped. Still to check extreme ranges, compact matrix multiplication, remote binding cost, memory measurements and public docs.

## 4. Column operations

Single-column as.vector and c preserve the SQL relation. Tests that require a read now use as.vector(as.matrix(x)) and still verify query counts. Grouped sums take a remote key. Python design_groups validates ownership and column identity. Base sweep is not generic and expands constants before dispatch. The remote operator accepts the resulting matrix only after checking its columns are constant across rows. Use design_sweep for large tables to avoid that host allocation. R QR extra moments excluded from value comparison, names retained. Revised logit and both reports pass. make test 27758 results with zero failures, make py-test 3302 passed, 349 skipped.

## 5. Weighted products

Vincent added three same-source model tests to section 4 and requested parallel work on separate files. The lead owns the core, synchronization and publishing. Open follow-ups rrtv for compact spline storage and dme9 for general penalties in gram_operator(). A baseline run already overlapped builds and tests when the isolation instruction arrived. Leave it running, repeat reference blocks in isolation and keep heavy work out of all further timing runs.

Before removing the argument, transfer the scaled Gram route. The original Python 512-column direct Gram took 9.1 seconds at one thread in the preliminary run. The scaled copy took the unrelated-design path. Share the symmetric kernel for the same design, preserve the outer scale of combinations and SQL operands, and pack weighted panels for dense BLAS. R test_crossprod_weights passed 214 checks. Python DuckDB compared the two spellings on ordinary and already scaled designs, exactly equal and symmetric. make sync-check passed, make test 27758 results clean, make py-test 3302 passed and 349 skipped.
