# Lazy construction experiments

These are process-local experiments for the single formula ~ x + z over two DOUBLE columns with an intercept. Never use the placeholder row count for real data or in production. The results use N from the top-left entry of the augmented Gram matrix. The fixture has a complete y among retained rows.

Both scripts construct a new XtX design on every iteration, build the augmented Gram, and compute beta and IID standard errors. They check agreement with baseline and compare generated aggregate SQL after normalizing temporary identifiers. Medians cover seven randomized iterations after a warm-up. Setup includes extracting y. SQL counts cover logged statements in Python or calls to xtx_db_get in R. Prototype changes are confined to the benchmark process.

Run with XtX installed from a39554c and these scripts as the working directory.

```sh
export OPENBLAS_NUM_THREADS=1
Rscript lazy.R 10000000
python lazy.py 10000000
Rscript missing.R 10000000
python missing.py 10000000
```

The missing fixture replaces every 17th x with SQL NULL. Baseline uses all production logic. The count-only bypass replaces the eager count result with a placeholder. In R the full bypass also skips the rowid probe and builds a synthetic one-row prototype of the same types. In Python it also caches the keyword list before timing. Do not assume this is safe for other kernels or formulas. A reliable implementation needs an unknown-row-count state, empty-design handling, and explicit guards on kernels requiring n.
