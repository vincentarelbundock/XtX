# Counting groups in a one-way fixed effect fit

The integrated R implementation took **251 ms for a complete XtX fit and 254 ms for dbreg** on the ten-million-row example in [profile.R](profile.R). The difference is smaller than the run-to-run variation. One XtX run took 1,030 ms. Both arms returned matching coefficients and covariance matrices at tolerance 1e-7.

| Full fit | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | Median ms |
|---|---:|---:|---:|---:|---:|---:|
| XtX | 1030 | 251 | 320 | 239 | 237 | 251 |
| dbreg | 254 | 267 | 288 | 249 | 237 | 254 |

The five measured rounds follow a warm-up and use shuffled order, fresh designs and eight DuckDB threads. The SQL-only experiments below isolate the change.

## What changed

The one-way fit in [profile.R](profile.R) asks for both the Gram matrix of demeaned columns and the number of workers. XtX at 3b931a2 computes the count with `COUNT(*) OVER ()` on the grouped means, carries that value through the left join to every observation and retrieves it with `COALESCE(MAX(ng), 0)`.

Instead, give the existing grouped query a unique CTE name and use a scalar subquery for its count. In outline the SQL becomes

```sql
WITH grouped_rows AS (
    -- The original grouped means, including key validation and missing-value guards
    SELECT worker AS k1, SUM(x) / COUNT(*) AS v1 FROM d GROUP BY worker
)
SELECT SUM(dx * dx) AS p1,
       COUNT(*) AS xtx_rows,
       (SELECT COUNT(*) FROM grouped_rows) AS ng
FROM (
    SELECT s.x - l.v1 AS dx
    FROM d AS s LEFT JOIN grouped_rows AS l ON s.worker = l.k1
) AS centered
```

The example shows a single complete numeric column. In the timed rewrite the grouped query, row filters, missing-value checks, six products and left join were unchanged. DuckDB's plan showed one grouped computation with two CTE readers, one for the join and one for the count. The window and the extra join payload disappeared. Both versions use one statement.

The implemented version explicitly uses `AS MATERIALIZED` and carries a Boolean match flag. The count is zero if no join keys match. This preserves the previous behavior even when two reads of a volatile view produce disjoint keys. The implementation applies to a requested count in a terminal DuckDB column product over simple grouped expressions. Other consumers, nested grouped inputs and unrecognized expressions retain the window count. No temporary tables or extra queries are required.

A second four-round replay compared the original (327 ms), the simple scalar count (222.5 ms) and the materialized version with the match flag (231 ms). Timing varied substantially with system load, so compare variants within each replay.

## SQL-only measurements

From the repository root, use the setup in [join.R](join.R) through capture of `q` and the data generator in [profile.R](profile.R). The relation has 10 million rows, 500,000 integer worker keys and three double columns. Use eight threads. Keep the last SQL statement emitted by XtX and the `query_string` of the corresponding dbreg demean fit. For the CTE version extract the SQL between `LEFT JOIN (SELECT *, COUNT(*) OVER () AS ng FROM (` and `) AS grouped_rows) AS l ON`. Bind that text to the CTE, join the CTE directly, remove the projection of `l.ng`, and replace the final aggregate over that alias with the scalar count. Leave its result alias intact.

Times are elapsed milliseconds for `DBI::dbGetQuery` in R, one warm-up per query and four rounds in shuffled order (seed 31). The variants ran together in each round. The system was also running other work.

| SQL variant | Round 1 | Round 2 | Round 3 | Round 4 | Median |
|---|---:|---:|---:|---:|---:|
| XtX original | 486 | 514 | 470 | 415 | 478 |
| Grouped CTE and scalar count | 308 | 332 | 312 | 331 | 321.5 |
| CTE plus raw grouping key and simpler predictor means | 353 | 342 | 325 | 347 | 344.5 |
| Previous variant plus AVG and simpler residual checks | 349 | 311 | 324 | 331 | 327.5 |
| dbreg | 372 | 309 | 301 | 331 | 320 |

The last two XtX variants tested further simplifications for predictors guaranteed present by the design filter. They offered no consistent advantage over changing the count alone. On smaller inputs the count rewrite had a smaller effect. With two million rows and 100,000 workers, the corresponding three-round medians were 193 and 181 ms.

All XtX variants matched the six upper-triangle sums, three missing counts, row count and worker count at tolerance 1e-7. For dbreg the six sums and both counts were mapped to the same order. The data were complete, so the three XtX missing counts were checked against zero. Separate small-table checks compared the original and rewritten SQL on complete rows, a missing response, a missing predictor, NULL and NaN keys, a NULL key on a filtered-out row, an empty table and a table with no complete rows. Both queries rejected missing keys on included rows and agreed on the other cases.
