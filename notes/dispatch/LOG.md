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
