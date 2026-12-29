# Numerical guarantees in weighted and grouped aggregates

Run in this directory with an installed XtX R package at a39554c, R DuckDB 2.0.0 and Python DuckDB 2.0.1. The captured input SQL files are included, so the first command is optional.

```
Rscript capture.R
python test.py
python runtime.py
```

R generates SQL on a small table. Python replays the statements and narrowly modified variants against 10 million rows on DuckDB with eight threads. The tests verify every returned aggregate within relative 1e-9 or absolute 1e-8. Each variant has a warmup, then six randomized runs for static facts or eight alternating runs for runtime facts. Times cover SQL execution and fetch of a single result row. HC1 uses fixed coefficients to isolate SQL cost. Consult results.log and runtime.log for individual times.

- The Gram and grouped Gram variants retain checks for y, which is outside the filter of a design with formula ~ x + z. Only the intercept and filtered predictors are known free of NULL. Even these predictors may be infinite. A later SQL join, changed expression, missing-value policy, or filter can invalidate such facts.
- In HC1 the static bound is on the predictor pair product before the weight. For INTEGER and DECIMAL(10,7) columns cast to DOUBLE, nonzero products are between approximately 1e-14 and 5e18, with all operands finite. A product of zero has an exact zero operand. This is why the guarded CASE in c/src/sql.c can collapse to its first branch. The weight and response checks are unchanged. A plain DOUBLE column has no such guarantee.
- For DOUBLE inputs runtime.py separately tests one extra scalar in an existing first scan. The check restricts each predictor to exact zero or absolute value 1e-150 to 1e150. That conservative bound certifies pairwise products only. Reuse requires identical rows, expression, and snapshot. If the scalar is false or missing, keep the original guarded code. A sample is insufficient. On failing inputs, the proof attempt can only add cost. Do not collect it for unweighted OLS alone.
- Implementation targets include R/remote.R and R/primitives.R in the R package for proven non-NULL propagation, the remote descriptors feeding c/src/sql.c for bounded products, and python/src/XtX/_remote_columns.py for Python column properties. No package sources were changed.
