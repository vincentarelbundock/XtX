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

Removed the public argument, including the graph and compression routes. Grouping weights and statistical weights remain. Migrated tests in both packages, benchmark and recipe sources. The two developer benchmark inputs and the taxi examples use the spelling but no published benchmark grid depends on the removed argument. The independent review identified unsafe powers, mutation of the response, loss of dtype, selection through a full identity matrix and a remote grouping gap. Added regression cases and adjusted dispatch. A requested square product in memory now follows ordinary algebra, with diagonal advice on allocation failure. Distinct database designs for the two predictors come from two column selections of a common source. This guarantees row correspondence. Numerical and build verification pending.

The new ridge, location and log-scale, and spline fits passed 64 focused R checks and four Python tests, including derivatives. Expanded same-source coverage passed 271 R and 34 Python checks. Range and indicator matrix multiplication passed 59 R and five Python checks. Mapped factor terms gather one finite slope per row. Nonfinite matrices require ordinary multiplication, including at structural zeros.

The first migration run exposed NULL multipliers, an extra dimension on matrix weights, and plan tests that still used the removed argument. Regenerated r/inst/golden/plans.txt with Rscript r/inst/golden/plans.R. Scaling is now a multiply followed by a cross product, with both languages matching the same steps. Pending SQL previews record the additional scaling node. Reuse a known vector's column view in the planner. Requesting the probabilities too can materialize an intermediate column view, costing a tiled pass.

G1 failed. Kept the planner and diagonal helpers as required. The isolated smaller-panel attempt passed 10/20 cells but split the narrow input into single columns. Partitioning packing by rows instead let workers cooperate on tall matrices. In the repeat 7/20 cells passed, worst 2.43 times the faster reference on Python 200000 by 10, four threads. The direct weighted product alone exceeded the whole reference in that case. See results/g1.txt. Kept right-hand scaling to avoid introducing two square-root roundings into cancellation. See g1.sh, g1.R, g1.py and gate.py. Isolated repeats timed only the two archived blocks since the old Python direct call took nine seconds for each 512-column product. No host arithmetic in the gate.

make sync-check and make test passed, 27877 R results. Python workers hit virtual memory and thread limits under a 64 GiB cap. With three workers and a 128 GiB cap make py-test passed 3324 and skipped 349. Phase 6 is gated off. The website will be rebuilt after the database decision.

## 7. Database experiments and revised stop rule

Vincent requested a further phase 5 attempt after the database work has a clean commit. His kernel note compares a single weighted Gram to all three products jointly. The single Gram was slower even at one thread. Use the row-tiled kernel directly, retain numerical safeguards and rerun every cell. Keep the planner and stop for Vincent on any miss.

The prototypes in the private build area used the same SQL driver as blocks. R passed its weak-reference, lifecycle, reentry, warning, failed merge and retry, fork, serialization, interrupt and connection tests. In R 4.5.3 solve, BLAS, arithmetic and serialization entered through Dataptr first. In a bounded allocation probe GC could not clear a weak key there even after 12 requests. Peak excess vector memory was 36.1 MiB versus 3.8 for Elt and 3.4 for Get_region. A first read via solve cannot be redirected to Elt using the public ALTREP interface.

Python’s consumer prototype passed 65 of 67 checks after repairing pickle and deepcopy aliasing. Type checks and the Polars constructor failed. Centering a remote column by its waiting mean also failed. More seriously, merging sum(y) with X'y grouped by f changed the answer from 1 to 0 on y = (1e17, -1e17, 1), f = (a, b, a). Vincent requires separation. This affects existing explicit blocks too. Keep sums on their original keys in the shared C driver.

Kept the database eager outside explicit blocks. The timing part of G2 succeeded in the prototypes, but the R first-read memory risk and incomplete Python column behaviour make automatic queuing unsafe to promise. With pending.c built by R CMD SHLIB in .dispatch, Rscript notes/dispatch/g2.R and python/.venv/bin/python notes/dispatch/g2.py timed nine alternating iterations. At 300k and 5M rows, R took 50.45 to 40.54 and 115.36 to 94.59 ms, Python 19.32 to 14.70 and 76.28 to 60.81. Two statements became one. Measured before the separation fix, on a common key. The exploratory check.py deliberately records the unresolved centering failure. Neither prototype is part of the package.

The SQL corpus now expects separate requests for sums with different keys. MIN and MAX retain the folding test. Both languages test that the small cancellation example still gives 1. make test passed 27871 results and make py-test passed 3325, skipped 349. Rebuilding the website exposed stale reads in Huber and the design_matrix example. Use as.vector(as.matrix(e)) when values are needed in R.
make website and make sync-check passed. The built site includes the weighted product migration.

## 5 resumed after e7a76ea6

Replaced full-height packing with the dense tile loop in c/src/tiles.c. The operation calls this loop directly with a matrix and weights. No graph or block is constructed. The positive path checks range as it packs a scaled tile, then uses the joint DSYRK update. Negative tiles use the existing signed triangular updates. Workers combine their upper triangles once. A flag per worker identifies signed inputs without a second sign scan. Absolute-weight norms for signed data require a separate read. Suspect entries are recomputed with compensated long-double sums before mirroring. Out-of-range data still takes the host route.

Initial tests passed 27873 R and 3326 Python, 349 skipped. Independent review found that sqrt(epsilon) missed a two-row product (1, 2^24), (1, -2^25 + 2) with weights 2 and 1. R measured 2 + 7.45e-9. Bound the scaling roundoff against the 1e-10 comparison instead. Added this regression alongside cross-tile signed and positive remainders. Added interrupt checks in the signed and repair loops. No performance tuning after the port.

Reproduce from the worktree with bash notes/dispatch/g1.sh main pr, then bash notes/dispatch/g1.sh current, redirecting stdout to separate files and passing both paths in that order to python3 notes/dispatch/gate.py. The reference runs save each set of outputs in .dispatch for numerical checks. Each cell alternates warm measurements in forward and reverse order, 61 repetitions on f and fg and 17 on dense designs. Same explicit XtX and BLAS budgets. Previous panel results in results/g1-panels.txt. Component medians profile the kernel through each language binding and the public call separately.

Final make sync-check passed. make test returned 27874 results with no failures. make py-test passed 3327, skipped 349, 86 warnings. python/.venv/bin/python tools/compare-languages.py 0:20 found zero differences in 1120 results. bash notes/dispatch/report.sh current measured the report grid, with CASES=logit repeated after the final rounding correction. The reference report rows were measured earlier with the same scripts and archived builds. See results/reports.txt.

G1 still fails. All output comparisons and exact symmetry checks passed, 12/20 cells met 1.25. The first eight rows in results/g1.txt exceed it. R 4-thread 10 columns is worst at 1.556. Its raw dense kernel took 1.81 ms and the public Gram 2.38 against a 3.69 ms joint reference. Separate prediction and score medians total 2.59 ms. No further tuning. Phase 6 is blocked, planner retained. Stop for Vincent. The full tier, database containers and CRAN check remain unrun at this stop.

## Phase 5 follow-up authorized after 057d411a

The quoted direct Gram timings came from 527b6188. Archived 057d411a as results/g1-tiles.txt. On that build I timed the individual operations before changing code. Same seeded inputs as g1.R and g1.py. R compared the default product with matprod set to blas for diagnosis only, 13 iterations per component. At 128 columns and one thread, prediction and score went from 2.16 and 1.81 ms to 1.31 and 1.12. At 10 columns and four threads they went from 1.02 and 0.75 to 0.51 and 0.35. At four threads the 10-column Gram took 1.78 against a raw 1.40. Rprof at its available 10 ms resolution implicated scaling and prediction on the one-factor loop. The profile timed both scaling and the full Gram so it counted scaling twice. In Python, 19 iterations at 128 columns and four threads gave 0.26 and 0.23 versus 0.18 and 0.18 for whole dense arrays. The compiler emitted scalar packing instructions in the R object.

Use one whole matrix-vector product when a dense array already exists. R retains the ordinary fallback for zero multipliers, nonfinite results, exceptional inputs and other matprod modes. R's unscaled structured products avoid temporary combinations. A single row scale skips the terms list. Indexed prediction writes and checks its final rows in each worker. SSE2 checks two input entries as it packs, with scalar code for odd tails and other machines. No thresholds changed. Independent agents reviewed R and Python dispatch separately.

make sync and make sync-check passed. make test passed 27874 checks and make py-test passed 3327, with 349 skipped. python/.venv/bin/python tools/compare-languages.py 0:20 matched all 1120 results. Focused comparisons covered 0 and 1 multipliers with NA, NaN and both infinities against base R, and NumPy vector, one-column and three-column products on 9 and 200001 rows, including cancellation between the first and last rows. All passed. The regular suites used the default arithmetic settings. Kept the private profiling scripts and transient build directories out of git.

Reran bash notes/dispatch/report.sh current, followed by bash notes/dispatch/g1.sh main pr and bash notes/dispatch/g1.sh current in isolation. Compared with python3 notes/dispatch/gate.py. All 20 numerical comparisons passed with exactly symmetric Grams. All 12 dense cases and seven of eight factor cases met 1.25. The only miss was R fg at four threads, 2.1973 ms versus 1.6592 at ccb4a2b5 and 1.7033 on main, ratio 1.324. The 61 alternating repetitions are retained. No selective reruns. Some ratios benefited from slower reference medians. See results/g1.txt and REPORT.md. Stop for Vincent with the planner retained. Phase 6 remains blocked.
