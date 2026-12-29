# XtX SQL generation review

## Implementation and verification

Both bindings now request moments from [the shared planner](../../../c/src/sql.c). It numbers distinct expressions in first-use order, splits wide result sets, and omits Y′Y when the caller only needs X′Y. The plain column sums builder delegates to the extended builder. The [fuser](../../../c/src/fuse.c) checks the keys of both whole groups before a merge, enforces the output width after merging and keeps the fallback for unfamiliar SQL.

The updated [R](probes.R) and [Python](probes.py) probes exercise source identity, host expression semantics, scaled products, compression, key equality and SQLite limits. All checks passed. The fused 31-factor example returned 36,064 rows in 16 queries, down from 1,176,539 rows in 11 queries. The largest result fell from 117,649 rows to 2,401. The five nested R `log1p` calls now take 1,323 SQL bytes on the DuckDB path. The 200 seeded scan plans and six numeric Gram plans still matched the original plans exactly.

With `XTX_TESTS=full`, R passed 20,232 checks in 121 files and Python passed 2,290 tests with 103 skips and 58 warnings. Four more R checks for sparse grouping were added during that run and passed in a separate run of the planner file. Regenerating the 15-case remote corpus changed 31 SQL statements. The data, specifications and expected products stayed byte-identical.

The updated [replay](queries.py) compares generated queries and checks the consumed results. These are five-round medians on one DuckDB 2.0.1 thread. Machine load varied, so use the paired measurements within each row.

| Case | Work before → after | SQL bytes before → after | Milliseconds before → after |
|---|---|---|---|
| 64 responses | 2,274 → 194 result columns | 130,167 → 15,077 | 524.4 → 36.3 |
| 4 factors and 3 numerics | 66 → 66 aggregate slots | 1,424 → 1,424 | 33.2 → 33.8 |
| 6 factors and 12 numerics | 1,380 → 154 aggregate slots | 7,053 → 10,472 | 434.3 → 90.8 |

A second run while both test suites were active measured 1,759.4 → 190.4 ms for 64 responses and 1,514.4 → 416.4 ms for the wider grouping case. Treat the timings as workload-specific. The SQL size, result counts and value checks were stable.

For an 80-predictor weighted Gram, the preliminary fusion check read the 9,393-byte base once instead of parsing the 2,229,185-byte statement at scheduling time. The median of three batches was 0.077 ms versus 36.23 ms. This measures only the scheduling check. The final fusion step still validates whole statements and runs unsupported shapes separately.

Only standalone, uncompressed DuckDB scans without an extra grouping key can use the sparse plan. It requires 2–32 grouping sets, at least 512 aggregate slots and at most one requested item per four slots. The base is materialized once. Each set computes the aggregates it owns and `UNION ALL BY NAME` fills missing columns. Smaller plans and fusion keep ordinary grouping sets. The materialization trades memory for less aggregation work. Check memory and spills on the target workload before broadening these thresholds.

## Original investigation

The findings and line references below describe `e0361ae` on 2026-12-29. Six parallel reviews covered numerical fidelity, query performance, maintainability, dialects, defensive API design and differential testing. The [planner patch](ordered-expressions.patch) preserves the initial experiment against that revision.

**Fix silent changes to the data and arithmetic first.** Small examples read the wrong source, lose rows or change finite products to zero or infinity. The best immediate speedup is to stop calculating the response Gram when only X′Y is requested. For simplicity, reuse the existing C request planner in R and remove the second recipe for the same moments.

## Where decisions are made

| Stage | Code | Keep this invariant |
|---|---|---|
| Resolve the source, formula, levels and complete cases | [R](../../../r/R/remote.R), [Python](../../../python/src/XtX/_remote.py) | The schema and all subsequent queries refer to the same data. Formula semantics match the host. |
| Describe terms and request sums | [R moments](../../../r/R/remote_sql.R#L468), [C moments](../../../c/src/sql.c#L1003), [Python caller](../../../python/src/XtX/_remote.py#L546) | Each term has numeric factors and a contrast lookup. Compute only requested products and their validation counts. |
| Plan scans and assign results | [sql.c](../../../c/src/sql.c#L593) | Each item maps to a statement, a result column and a grouping set. Preserve that map when deduplicating or splitting queries. |
| Combine compatible requests | [fuse.c](../../../c/src/fuse.c#L1229), [R](../../../r/R/fuse.R), [Python](../../../python/src/XtX/_fuse.py#L303) | The engine reads back two supported SQL shapes and shares sums. Other shapes execute separately. Bound the combined result before moving requests. |
| Translate, execute and assemble | [dialect.c](../../../c/src/dialect.c#L499), [assemble.c](../../../c/src/assemble.c), [R](../../../r/R/remote_assemble.R), [Python](../../../python/src/XtX/_remote.py#L546) | Preserve group identity and distinguish missing inputs from empty sums. |

## 1. Protect source and row identity

The first two examples read **different values without an error**. The third silently drops observations. Cover all three before changing the planner.

| Reproduction and impact | Cause and smallest fix |
|---|---|
| PostgreSQL, Python. Create `"MyTable"` with x = 1 and `mytable` with x = 10. For `~ 0 + x`, table `MyTable` gives 100 instead of 1. SQLite also rejects a table named `autoincrement`. | [Metadata](../../../python/src/XtX/_remote_dialects.py#L196) quotes the name, [execution](../../../python/src/XtX/_remote.py#L1039) may leave it bare. Use one quoted, component-aware reference in both places. Reuse metadata obtained at [discovery](../../../python/src/XtX/_remote_source.py#L117) for that construction. |
| DuckDB relation, Python. An existing `_xtx_values(k,v1)` table changes the result of looking up [3, 4] by groups [1, 2, 1] to [100, 200, 100]. | [RelationConnection.write](../../../python/src/XtX/_remote_source.py#L82) expects DuckDB to discover a local frame by name. A table takes precedence. Explicitly bind the frame, use a typed values relation for small lookups, or fail on ambiguity. |
| DuckDB, R. With x = 1…4 and `rowid = c(1, NA, 3, 4)`, a user transform `shift(x) = x + 1` sees only three rows. | The [probe](../../../r/R/remote.R#L185) accepts a user column and [batch ranges](../../../r/R/remote_resolve.R#L501) exclude NULL. If the schema contains `rowid` in any ASCII case, materialize once with a fresh ordinal or stream batches. A copy with the same column names still shadows the hidden ID. |

Also test SQLite tables `b` and `c`. The [generated CTEs](../../../c/src/sql.c#L666) can shadow them, producing a circular reference. Quoting alone leaves the collision. Qualify the actual resolved schema, including temporary tables, or use collision-free CTE names consistently in the generator and fuser. R's [non-DuckDB quoting](../../../r/R/dialects.R#L96) also coerces a documented [DBI::Id](../../../r/R/design_matrix.R#L148) to character and fails. Preserve its components.

## 2. Match the host computation

| Case | Observed | Repair and regression check |
|---|---|---|
| Ordinary Gram of `~ 0 + x:z`, one row with x = 2⁶⁰⁰ and z = 2⁻⁶⁰⁰ | Infinity, or zero with the magnitudes reversed. Unit weights give 1. | [xtx_sql_wprod](../../../c/src/sql.c#L914) constructs two operands, then the unweighted branch flattens and [sorts](../../../c/src/sql.c#L445) them into `x*x*z*z`. Render `(x*z)*(x*z)`. Preserve within-term evaluation order too. Compare with the Gram of the predicted column. |
| Weighted Gram, two repeated rows with x = 1e200, z = w = 1e-200 | Ordinary off-diagonals are both 2e-200. Compression yields 0 and 2e-200 in R and mirrors zero in Python. | [R](../../../r/R/remote_sql.R#L567) and [Python](../../../python/src/XtX/_remote_compress.py#L287) check row overflow but can lose a product during cell scaling. Fall back if a finite nonzero cell weight times a finite nonzero entry becomes zero, subnormal or nonfinite. Detect unsafe w·y before aggregation too. Test symmetry, permuted columns and elementwise relative error with zero absolute tolerance. |
| R scaled design, five copies of a = 1e200 and b = 1e-200, X = a | `crossprod("b" * X)` is 0 instead of 5. `crossprod("b" * X, "b")` changes from 5e-200 to 0 under compression. | [R squares the scale](../../../r/R/remote.R#L1207) before applying it. Keep separate scale operands on the exceptional path. [Python documents](../../../python/src/XtX/_remote_scaled.py#L73) the scale-squaring limitation. |
| Powers in both formula translators | With x = [1, 2, NULL], x⁰ retains two rows instead of three. 1 raised to a missing power has the same problem. | Bare `pow` runs before filtering in [R](../../../r/R/remote_sql.R#L128) and [Python](../../../python/src/XtX/_remote.py#L230). Reuse [R's power helper](../../../r/R/primitives.R#L994). Share the two identity cases with [Python column arithmetic](../../../python/src/XtX/_remote_columns.py#L803), checking infinite powers against each host separately. |
| R formula with locally defined `log <- function(x) x + 1`, x = 1…4 | The intercept cross-product is 3.178054 instead of 14. | [Translation](../../../r/R/remote_sql.R#L73) matches spelling. Check function identity in the formula environment as [deferred transforms](../../../r/R/remote.R#L505) already do. Use host evaluation for masked functions. |
| R scoring with `na.pass` and a two-column transform `cbind(x, log(x))` | One missing log value makes the unaffected x sum and square sum NA instead of 7 and 27. | [Missingness](../../../r/R/remote_sql.R#L411) is tracked by entire term. Retain numeric subcolumn provenance from [layout](../../../r/R/remote_sql.R#L164) and flag only affected output columns. Check grouped sums as well. |
| DuckDB dense prediction with two 16-level ENUMs and coefficients 1…256 | `UINT8` overflows at 255 + 1. Larger interactions can fail at stride multiplication. | Widen the code to INTEGER before [dense offset arithmetic](../../../c/src/sql.c#L1537). The rewritten expression matched predictions at 2, 15, 16, 17 and 64 levels per factor. Leave the single-level selection shortcut intact. |

The internal R [subset translator](../../../r/R/remote_sql.R#L765) also keeps NaN for `x > 0` and matches both `"1"` and `"01"` against numeric 1. Normalize numeric NaN before comparisons and decline mixed types unless host coercions are preserved.

## 3. Keep group keys distinct

* **SQLite grouping sets.** With x = [1,2,3,4], g = [1,1,2,2] and h = [1,2,1,2], R sums by a list of two eager groupings were both [0,0]. Expected [3,7] and [4,6]. [R projects expressions with aliases](../../../r/R/primitives.R#L2126). The [UNION ALL translation](../../../c/src/dialect.c#L507) nulls only absent bare identifiers. Both keys survive and the decoder discards every row. Project g1 and g2 in a CTE first and group by those bare names, or run separate sums. Test the same rewrite on MySQL and MariaDB.
* **PostgreSQL decimal keys.** For k = 2⁵³, keys [k,k+1,k+1] stored as NUMERIC(20,0) and x = [1,2,3], Python returns counts [2] and sums [5] instead of [1,2] and [1,5]. The SQL rows were correct. [Type conversion](../../../python/src/XtX/_remote_dialects.py#L82) loses precision and [assignment](../../../python/src/XtX/_remote_groups.py#L383) overwrites a position. Retain precision and scale, use the existing [exact key conversion](../../../python/src/XtX/_remote.py#L267) and reject duplicate mapped positions.
* **Text collation.** SQLite NOCASE collapses A and a into one factor. Four rows give [4] instead of a diagonal of [2,2]. DuckDB collated text also merges levels. Decide and document whether explicit grouping follows database collation. For model factors, use host-compatible equality for [discovery](../../../python/src/XtX/_remote.py#L1099), [aggregation](../../../c/src/sql.c#L379) and prediction joins together. Test NOCASE, trailing spaces and accents.

## 4. Bound work before optimizing query count

**Fusion bypasses the 10,000-cell rule.** In [the second pass](../../../c/src/fuse.c#L1265), the planner prices one request against the destination but moves its whole group. A and B each have 49 levels, so the estimate including a missing level is 50². The next check prices B and C at 50² again, then moves A and B together into C. The actual combined estimate is 50³.

[The public example](probes.py) uses 31 factors to force separate scan items, cycling through three independent keys. The sums agreed. The fused plan transferred **774 times as many rows**.

| Column sums | Queries | Rows returned in total | Largest result |
|---|---:|---:|---:|
| Alone | 32 | 1,520 | 49 |
| In design_fuse | 11 | 1,176,539 | 117,649 |

Compute the union of **both full groups** by expression ID before merging. Decline a merge on unknown cardinality or as soon as the product exceeds the limit. Test all permutations of three requests, overlapping keys and the exact threshold. Keep the scan planner's separate budget for cells times aggregates. Also cap projected columns after deduplication and again after fusion. SQLite here has a 2,000-column limit. With an intercept, 61 numeric predictors work and 62 fail. Splitting by factor set alone cannot split a single wide numeric Gram.

**Limit expression expansion.** [R log1p](../../../r/R/primitives.R#L977) repeats its operand eight times for numerical accuracy. In the ANSI quoting probe, one through five nested calls grew from 323 to 2,739, 22,067, 176,691 and 1,413,683 SQL bytes before complete-case predicates. Project a large deterministic operand once under a fresh name, then reference it. Keep short expressions inline. Test output length and numerical results near zero. Avoid duplicating or sharing arbitrary user SQL that may be volatile.

## 5. Measured speedups

These synthetic measurements isolate different parts of a request. Times are medians in milliseconds. The comparisons overlap and should not be added.

### Skip unused response products first

For a prebuilt `~ x` design, 100,000 rows and one DuckDB thread, [timing.R](timing.R) calls the same R moments routine twice, changing only `response_gram`. This includes planning, querying and assembly. Every X′Y matched the public call. [queries.py](queries.py) separately replays logged SQL and checks every retained result column. Both experiments use a warmup and five alternating rounds.

| Scope | Responses | With Y′Y | Without Y′Y |
|---|---:|---:|---:|
| R moments | 8 | 20 | 9 |
| R moments | 32 | 243 | 30 |
| R moments | 64 | 1,329 | 58 |
| Python SQL replay and fetch | 64 | 393.8 | 25.2 |

At 64 responses, 2,080 unused sums inflate the query from 194 to 2,274 columns and from 15,077 to 130,167 bytes. SQLite fails already at 60 responses in this design.

* [R crossprod](../../../r/R/remote.R#L1219) takes only `$xty`. Propagate `response_gram = FALSE` through [both scan paths](../../../r/R/remote.R#L1000). [The switch exists](../../../r/R/remote_sql.R#L547).
* [Python](../../../python/src/XtX/_remote.py#L927) likewise extracts only X′Y. Add an explicit output flag to the [C request](../../../c/src/sql.c#L1076) and honor it in both [ordinary](../../../python/src/XtX/_remote.py#L596) and [compressed](../../../python/src/XtX/_remote_compress.py#L257) decoders. Skip the K × K host allocation too. Keep Y′Y when requested and retain missing-response counts. A request for X′X and a request for Y′Y are independent.

### Assign expression IDs once

[sql.c lines 618–621](../../../c/src/sql.c#L618) and [751–754](../../../c/src/sql.c#L751) each search previous expression text. For p numeric predictors, a dense Gram has O(p²) items and these searches can take O(p⁴) comparisons. The [prototype](ordered-expressions.patch) sorts by text and original position once, assigns first-use IDs and remaps them per statement. It preserves SQL order, adds linear scratch space and leaves set selection unchanged.

[planner.R](planner.R) times C request generation through R, excluding database execution. Each entry is the median of three batches on the same prebuilt design without an intercept. All 200 seeded scans and six Gram plans matched exactly, including SQL, masks and item maps.

| Predictors | Plain baseline | Plain prototype | Weighted baseline | Weighted prototype |
|---:|---:|---:|---:|---:|
| 40 | 2.83 | 0.67 | 4.83 | 2.92 |
| 80 | 36 | 2 | 46 | 12.6 |
| 120 | 174 | 4.5 | 215.5 | 29.5 |

Check very small scans and memory pressure before adopting this change. Sorting only addresses the expression searches. It does not speed up all parts of fusion, factor-set selection or execution.

### Consider pruning grouping sets only for sparse usage

The [scan renderer](../../../c/src/sql.c#L617) emits every aggregate for every set, then chooses which set supplies each item. In [queries.py](queries.py), a DuckDB-only trial materializes the base once and emits one UNION ALL branch per set with NULL placeholders for unused aggregates. We checked keys, masks and every consumed value for 200,000 rows, ten levels per factor and one thread.

| Factors + numeric | Used / emitted aggregate slots | Baseline ms | Trial ms | SQL bytes, baseline → trial |
|---|---:|---:|---:|---:|
| 4 + 3 | 22 / 66 | 20.3 | 16.2 | 1,356 → 3,092 |
| 6 + 12 | 154 / 1,380 | 338.1 | 61.7 | 6,951 → 34,685 |

The wider SQL and materialized base cost memory. This shape also falls outside the current fuser. Defer it until measurements include mixed workloads, concurrent requests, spilling and the cost of losing fusion. The replay script deliberately recognizes only its two fixtures.

## 6. Simplify in small changes

1. **Use one moments request.** R [rebuilds the item list](../../../r/R/remote_sql.R#L483) in closures, duplicating [C](../../../c/src/sql.c#L1003). Extend the shared request to preserve R's `transpose`, `response_gram`, `sum_y`, missing parts, separate weights and compressed fallback. Then use [xtx_sql_request](../../../r/R/remote_generate.R#L222) and [xtx_sql_run](../../../r/R/remote_generate.R#L342). Index returned roles once. Repeated `which()` per term pair would reintroduce quadratic work. Compare both paths on the remote golden corpus before retiring the old closure.
2. **Make simple column sums a wrapper.** The [plain builder](../../../c/src/sql.c#L1107) repeats the [extended builder](../../../c/src/sql.c#L1938). Pass a zero-initialized extended request with group, weights and cap. Verify identical item order, weights and compressed maxima.
3. **Keep the existing fallback for unfamiliar SQL.** For package-generated sums, pass known key IDs, aggregate roles and row identity directly to the planner where possible. Extend this incrementally. Replacing the fuser with a general SQL parser or adopting a new database framework would add complexity before addressing the demonstrated failures.

For each change, check results against materialized columns, compare compressed and ordinary execution, compare fused and separate requests, and record SQL size, rows transferred and wall time. Review golden SQL changes deliberately. Include a mixed case where a caller explicitly requests both X′Y and Y′Y so the fast path cannot silently omit a live result.

## Reproduction and limits

Run from the repository root with the updated R package installed and Python virtual environment available. The probes print `DIFF` for discrepancies and continue. They use private in-memory databases. The replay scripts use the current internal APIs.

```sh
d=notes/optimization-study/sql-review
make sync-check
Rscript "$d/probes.R"
python/.venv/bin/python -B "$d/probes.py"
OPENBLAS_NUM_THREADS=1 Rscript "$d/timing.R"
python/.venv/bin/python -B "$d/queries.py"
```

To compare the prototype in a scratch copy without changing either installed package, use a clean checkout of the reviewed revision and the patch in this directory.

```sh
set -e
d=notes/optimization-study/sql-review
work=$(mktemp -d)
mkdir "$work/base" "$work/trial" "$work/src"
cp -R Makefile c r "$work/src/"
R CMD INSTALL --preclean -l "$work/base" "$work/src/r"
R_LIBS="$work/base" Rscript "$d/planner.R" save "$work/plans.rds"
patchfile="$PWD/$d/ordered-expressions.patch"
(cd "$work/src" && git apply "$patchfile" && make sync sync-check)
R CMD INSTALL --preclean -l "$work/trial" "$work/src/r"
R_LIBS="$work/trial" Rscript "$d/planner.R" check "$work/plans.rds"
```

Baseline and prototype each passed **4,448 R expectations** across the remote, graph, fuse and dialect files and **339 Python tests** in the matching selection, with 95 skips and two warnings in Python. A separate generated-formula check covered 70 formulas in two compression modes. These runs did not cover the full package or every database. The diagnostic examples above expose gaps in the passing suites.

Native runs used R 4.5.3 with DuckDB 2.0.0, Python 3.14 with DuckDB 2.0.1 and Python SQLite 3.53.1. The PostgreSQL checks used an isolated PostgreSQL 17.12 single-user process and a small DB-API adapter. The R multi-group example used a DBI adapter to SQLite 3.53.3 CLI because RSQLite was unavailable. The Python probe independently executes the same translation shape on native SQLite. Recheck these cases with production drivers. No live MySQL, MariaDB, SQL Server, BigQuery, Trino or Spark validation was performed.
