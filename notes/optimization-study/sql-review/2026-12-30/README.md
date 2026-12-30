# SQL generation review, 30 December 2026

Six independent reviews and a verification pass examined the shared C generator, both bindings and the SQL that DuckDB and SQLite execute at `cea8109a`. This follows the [earlier review](../README.md). The findings and timings below describe that revision. See the [implementation notes](changes.md) for the changes made after the review.

**Verdict — request changes.** Fix the fusion hang and the cases that silently change rows, keys or model columns first. For speed, keep the existing sparse DuckDB plan and test a wider range of grouping sets. For simplicity, route column operations through the same builders as formulas and let the planner return weight totals.

## What to keep

Both hosts already describe products to [one C planner](../../../../c/src/sql.c#L586). It gives each requested quantity a role, statement, output column and owning grouping set. Those assignments let many requests share a sum while preserving the mapping back to the design. [Fusion](../../../../c/src/fuse.c#L1280) can then combine compatible statements, and [dialect translation](../../../../c/src/dialect.c#L767) happens just before execution. Keep the conservative fallback to separate statements for unfamiliar shapes.

The [shared SQL corpus](../../../../r/inst/sql-corpus) checks results and query counts. The [R golden tests](../../../../r/inst/remote-golden) catch unintended SQL changes. Use both. The missing coverage is mostly pairs of paths that should agree, such as a named key and the same key written as an expression.

## 1. Stop the fusion hang

**Python and R, DuckDB.** In Python, create one row with `k = NULL::VARCHAR` and `x = 1`, then make a fresh `~ k` design. With `x = D.column("x")`, both `x.sum()` and `(x*x).sum()` return zero. Asking for the two in `design_fuse()` hangs with either calling convention.

[The scheduler](../../../../python/src/XtX/_fuse.py#L305) takes the pending queries off the queue. To estimate group sizes, [the planner call](../../../../python/src/XtX/_fuse.py#L340) reads `D._vars`, forcing [level discovery](../../../../python/src/XtX/_remote.py#L1145) for a factor that neither sum needs. Discovery raises on empty input. The inner callback records its error, but the outer callback still waits for a query that is no longer queued. I confirmed the empty queues and the original exception. Supplying an empty list of level estimates for this case returned both zeros.

- Read level counts only from an already resolved layout. Unknown counts already prevent speculative merges across different keys.
- If planning or splitting a result fails, finish every detached, unfinished query with an error. Guard against waiting when both queues are empty. Check the [analogous R loop](../../../../r/R/fuse.R#L341) with an injected failure. Claude subsequently reproduced the same hang with both calling conventions in R.
- Extend [the error tests](../../../../python/tests/test_fuse.py#L188) with both APIs, a forced planning error, a subsequent successful call, and a nonempty factor that should need no level query. The [diagnostic](probes.py) raises on the first stalled iteration.

## 2. Protect the data and the model

| Reproduction | Observed result | Smallest change to test |
|---|---|---|
| Python, DuckDB. Group values 1 and 2 by adjacent `HUGEINT` keys starting at 2⁵³. | `by="k"` gives two sums. `by="s.k"` or `by="(k)"` gives one sum of 3. With weights 2 and 3 the merged mean can even exceed 2. `to_frame(keep="k")` also loses the distinction. High-precision decimals reproduce the merge. | [Key handling](../../../../python/src/XtX/_remote.py#L584) recognizes literal names only. Preserve exact types before [conversion to a frame](../../../../python/src/XtX/_remote.py#L525). Reuse `_exact_key` for expression results. Test retained IDs as well as grouped sums and means. Multiple factor cells per key are legitimate. |
| R, DuckDB. In `design_matrices(cbind(round(k + v), round(k)) ~ u, ...)`, `k,u` are columns and `v` is a local vector of length three. | Accepted in this order. Swapping responses correctly rejects pairing the vector with unordered database rows. | [The fallback validator](../../../../r/R/remote_resolve.R#L348) stores both expressions under “response”, so the second overwrites the first. Append each item and keep its label separately. Test both orders and multiple offsets. |
| R, DuckDB. Fit `y ~ factor(g)` with `g = a,b,c` and `y = 1,2,NA`. | The remote fit adds an all-zero column for c. Standalone `design_matrix()` correctly retains that level. | At [level discovery](../../../../r/R/remote.R#L656) require `!drop_unused` before including omitted rows. Check character, integer and ENUM inputs. Reuse levels in [validation](../../../../r/R/remote.R#L880) when learned from the same filtered source. |
| R, DuckDB. Use the [NOCASE fixture](../../../../r/inst/tinytest/test_remote_keys.R#L8). | `subset = f == "A"` keeps 3 rows instead of 1. Membership in `c("A","b")` keeps 4 instead of 2. | Use binary text equality for DuckDB in [subset](../../../../r/R/remote_sql.R#L665), [column equality](../../../../r/R/primitives.R#L624) and [membership](../../../../r/R/with.R#L174). Preserve R's locale rules for ordering. |
| Python, SQLite. Take row maxima of `D.column("x")[:,None]` for 4, 2, 1, 9. | Shape reports four values but only 9 comes back. The minimum returns only 1. A product with raw `greatest(x)` gives 9 instead of 16 and caches one row. | [SQLite translation](../../../../c/src/dialect.c#L449) emits aggregate `max(x)` for scalar `greatest(x)`. For either one-argument extreme, emit the parenthesized operand. Check row counts and values through both entry points. |
| Python, SQLite. Use `~ .` on a table with one ordinary, one virtual generated and one stored generated column. | Only the ordinary column enters the model. | [Metadata discovery](../../../../python/src/XtX/_remote_dialects.py#L247) should use `pragma_table_xinfo` and exclude only `hidden = 1`. Keep the schema search order and test explicit names too. |

## 3. Evaluate each input consistently

**Weights.** [Python means](../../../../python/src/XtX/_remote.py#L733) read the weights twice. On one row with x = 2, a sequence starting at 1 used as the weight yields `[0.5, 1]` instead of `[1, 2]`. All-NULL weights on SQLite raise `float(None)`. Request the existing [SW role](../../../../c/include/xtx_core.h#L1212) over the projected `__xtx_w` in [column sums](../../../../c/src/sql.c#L1844). This lets the planner share the intercept's sum and removes `_weight_total()`. Test no intercept, missing weights, signed cancellation and groups split across factor cells. When multiple scans are unavoidable, reject known volatile inputs or materialize once. Tighten the [grouped mean query bound](../../../../r/inst/sql-corpus/requests.txt#L25) from 2/3 to 2 after verifying both hosts.

**Fusion.** With three rows, two calls reading `nextval('seq')` give intercept sums 6 and 15. Quoting the function as `"nextval"('seq')` makes fusion reuse 6. Share one quoted-name-aware function check between [plain](../../../../c/src/fuse.c#L329) and [redraws](../../../../c/src/fuse.c#L1232). Include UUID variants and sampling. Test an actual call and a column named “random”. Also check the [summary builder](../../../../c/src/sqltext.c#L699), where the same expression can run separately for a sum and two missing-value checks.

**Arithmetic and missing values.** Three small fixes are independent of the [documented limitations for infinite inputs](../../../../website/out-of-core.typ#L106).

- [Scaled Python sums](../../../../python/src/XtX/_remote_scaled.py#L160) form `s*w` too early. With x = 1e−200 and s = w = 1e200, the sum and mean are infinite. I verified that `D._moments([s], w, False, response_gram=False)` gives the correct numerator 1e200 and denominator 1e200 through the existing guarded product path.
- [The log1p template](../../../../c/src/sqltext.c#L58) overflows at 1e308. In its last branch compute `ln(1+v) * (v / ((1+v)-1))` with the ratio first. Keep the small-value guards and test the full finite range.
- [R Boolean coercion](../../../../r/R/primitives.R#L658) leaves a scalar NaN as a double. For FALSE, TRUE, NA, `z | NaN` gives three true values. Convert numeric scalars through `as.logical()` so the expected result is NA, TRUE, NA.

## 4. Bound the generated work

**Check the full result size after fusion.** With one 4,000-level factor and 128 numeric predictors, [the planner](../../../../c/src/sql.c#L639) separates 8,386 scalar sums and 129 sums per level. [Fusion](../../../../c/src/fuse.c#L1317) estimates the number of groups, then [checks column width](../../../../c/src/fuse.c#L1361). It combines the scans into 8,385 aggregates per level. The implied transfer grows from 524,386 to 33,540,000 values, roughly 4 to 256 MiB at eight bytes each. These are counts from generated SQL, excluding keys and client overhead. No large result was fetched.

For merges across different keys, retain the `joint_cells()` estimate and check it against `XTX_TABLE_CAP` divided by the final aggregate count, including NULL indicators. Reuse the existing fallback for excessive width. Test the boundary and keep same-key deduplication.

**Check backend limits after translation.** A SQLite model with two rows, 14 binary factors and their pairwise interactions needs 1,001 grouping sets. [The translation](../../../../c/src/dialect.c#L560) turns each into a compound SELECT term. The local limit was 500 and `crossprod()` failed. Thirteen factors passed because the planner used one combined key. The base projection can also exceed SQLite's 2,000 columns with `D.T @ (["x"] * 2000)` even though the [final projection is split](../../../../c/src/sql.c#L653).

Plan batches within the backend's branch, key and column limits. Keep item owners and masks local to each batch and project only the inputs it uses. Deduplicate only repeatable inputs. Batching would also address the observed jump from 1 statement for 30 binary main effects to 497 for 31 when the [mask limit](../../../../c/src/sql.c#L639) triggers.

**Reuse existing expression builders.** These measurements count expression bytes before execution.

| Operation | Current bytes | Smaller form |
|---|---:|---|
| Twelve nullable arguments to R `pmin` | 21,434,689 | 1,483 with one [n-ary core call](../../../../c/src/sqltext.c#L108) in place of [pairwise reduction](../../../../r/R/with.R#L85). The short form returned 1, 2, NA. |
| Six R `log1p` calls on a column | 16,702,277 | 1,573 through [formula translation](../../../../r/R/remote_sql.R#L36). Reuse that DuckDB path in [column methods](../../../../r/R/primitives.R#L780). |
| Seven Python `z = np.log(1 + z)` calls | 247,041 | 1,341 through [the expression translator](../../../../python/src/XtX/_remote.py#L262). Call the same `fn_once` builder from [the ufunc](../../../../python/src/XtX/_remote_columns.py#L722). |
| Nine nested reciprocals on SQLite | 1,358,079 | 239 before translation. [Each divisor is emitted three times](../../../../c/src/dialect.c#L666). Bind complex divisors once and measure database preparation as well as SQL length. |

For R extrema, preserve broadcasting, logical types and the order of NA and NaN. Limit the DuckDB-specific lambda to that dialect. Cover lengths and values in both hosts, including [nested guards](../../../../python/tests/test_remote_expressions.py#L42).

**Avoid temporary copies when selecting columns.** For a resolved `~ 0 + f` design with 2,048 distinct strings, `XtX.column_stack([D])` builds [a dense identity](../../../../python/src/XtX/_remote_columns.py#L204), copies it to double, then converts it to Fortran order. A scratch trial using `np.eye(base.p, order="F")` and `astype(np.float64, copy=False)` cut the peak measured by Python's `tracemalloc` from 96 to 36 MiB. That excludes C allocations. The trial checked SQL length only. Verify predicted values and ownership before adopting this change.

## 5. Measure the sparse DuckDB plan

The [original rule](../../../../c/src/sql.c#L437) caps the sparse plan at 32 sets to protect the binder. Nine factors create 36 pairwise sets and eleven create 55. In a temporary build I changed only `nsets <= 32` to `nsets <= 55`. This lets [the existing renderer](../../../../c/src/sql.c#L519) materialize the base once and compute only the sums each branch owns. For nine factors and ten numeric columns the ordinary plan applies 67 aggregates to each of 36 sets.

[The replay](grouping.py) uses eight levels per factor, deterministic numeric data and one DuckDB 2.0.1 thread. Each time is median process CPU milliseconds for five alternating warm `crossprod()` calls per plan, including planning, fetching and assembly. The layout is already resolved. The warmup Gram matrices matched exactly in all six cases. All timed results passed the numerical check.

| Factors | Numeric | Rows | Current ms | Trial ms | Speedup |
|---:|---:|---:|---:|---:|---:|
| 9 | 4 | 1,000 | 106 | 91 | 1.2× |
| 9 | 4 | 100,000 | 288 | 167 | 1.7× |
| 9 | 10 | 1,000 | 154 | 98 | 1.6× |
| 9 | 10 | 100,000 | 676 | 200 | 3.4× |
| 11 | 10 | 1,000 | 244 | 171 | 1.4× |
| 11 | 10 | 100,000 | 1,089 | 241 | 4.5× |

A separate profile on fresh connections with a 512 MB limit showed peak DuckDB buffer use falling from 64 to 34 MiB and 94 to 47 MiB on the two 100,000-row, ten-numeric cases. Neither version spilled in these profiles through 500,000 rows. The metric excludes Python allocations. The machine was shared. An earlier run of the nine-factor, ten-numeric, 100,000-row case measured 695 and 181 ms.

**Recommendation.** Test the wider cap on high-cardinality, skewed, weighted, threaded and memory-constrained designs before choosing a default. Include narrow cases, a case just above the cap, and [fused and unfused requests](../../../../python/tests/test_remote_grouping_sets.py#L15). A larger base materialization can cost more than it saves.

## Follow-up checks and reproduction

Lower priority items include comment handling in [the tokenizer](../../../../c/src/dialect.c#L58) and empty-input `SUM(1)` in [fusion](../../../../c/src/fuse.c#L634). Preserve the line break after a line comment, ignore parentheses inside block comments and keep fusion conservative. Restrict conversion to `COUNT(*)` to sums whose empty result is explicitly zero.

One design question remains for future work. Should callers be able to use volatile SQL in any operation that may need several scans? I recommend declining recognized volatile expressions in those cases until the operation can give them a single evaluation per row.

Before the fixes, `make sync-check` passed. The selected remote, SQL, dialect, CTE and fusion tests gave 5,931 passing R checks across 33 files and 583 passing Python tests with 344 skipped. The probes below cover discrepancies outside that baseline. R used a fresh install of XtX 0.0.1.8 and DuckDB 2.0.0. Python used XtX 0.0.5, DuckDB 2.0.1 and SQLite 3.53.1. RSQLite was unavailable. No external database servers were exercised.

From the repo root, with the current checkout installed in both languages, run [the R probes](probes.R) and [the Python probes](probes.py). They print differences independently so a single failure cannot hide later results.

```bash
review=notes/optimization-study/sql-review/2026-12-30
Rscript --vanilla "$review/probes.R"
python/.venv/bin/python "$review/probes.py"
```

To reproduce the comparison on Linux with the development environment from `make py-install`, build a copy with the original 32-set cutoff in a temporary directory. The replay compares that planner with the installed one.

```bash
trial=$(mktemp -d)
mkdir -p "$trial/python" "$trial/r/src"
cp -R c Makefile "$trial/"
cp -R python/src python/meson.build python/meson.options "$trial/python/"
sed -i 's/nsets <= 55/nsets <= 32/' "$trial/c/src/sql.c"
make -C "$trial" sync
export PATH="$PWD/python/.venv/bin:$PATH"
meson setup "$trial/build" "$trial/python"
meson compile -C "$trial/build"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python/.venv/bin/python "$review/grouping.py" "$trial"/build/_core*.so
```
