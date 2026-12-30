# Remote designs for both front ends: one SQL generator

Kata g26y. Design note and decision, 2026-12-09, written against main at
e75bda0 (R remote layer: `r/R/remote*.R`, 2,702 lines). Python has no remote
designs today. I read the code; nothing here was measured, and the sizes of
"host-neutral" below are my estimates from reading.

## 1. What the R remote layer does

Pipeline, in the order the code runs it:

1. **Source** (`xtx_source`, remote.R). A DuckDB connection plus a table, a
   query, or Parquet paths, reduced to one `SELECT` (`src$select`) and a
   prototype with the column types.
2. **Variables** (`xtx_remote_var`, `xtx_sql_num`). Each variable of the
   formula (from R's `terms` and `predvars`) is classified: `factor`
   (`factor(x)`, `as.character(x)`, a character/ENUM column), `logical`,
   `numeric` (an R expression translated to SQL: `+ - * / ^ exp sqrt abs
   log log2 log10 log1p`, with R's semantics at 0 and below), or `other`
   (evaluated in R, batch by batch, into a temporary table:
   `xtx_materialize`, so `poly()`, `scale()`, `splines` end up as plain
   numeric columns).
3. **Levels and contrasts.** One `SELECT DISTINCT` per factor; R's
   `model.matrix` machinery on a prototype of a few rows gives the layout.
   `xtx_sql_layout` reads from that set-up, for each term, the contrast
   matrix C_t (rows: combined level of the term's factors, first factor
   fastest; columns: design columns of the term).
4. **Term structure** (`xtx_sql_prepare`). Each term t is `X_t[i,] = N_t(i)
   C_t[F_t(i),]`: S (factor variables), M (numeric variables, one scalar
   each; a matrix variable splits the term into parts), C, and the design
   columns `cols`.
5. **Queries** (`xtx_sql_base`, `xtx_sql_scan`). A base query `SELECT <keys,
   numeric exprs, y, w> FROM (<source>) s WHERE <na filter>`, then ONE scan
   that sums products of numeric columns within combined factor levels:
   `SELECT __xtx_c1, __xtx_c3, SUM(__xtx_x2 * __xtx_x5 * __xtx_w) ... GROUP
   BY GROUPING SETS (...)`. The sets are the factors of each pair of terms
   (X'X blocks) or of one term (X'y); items are merged into the fewest
   statements under a cell cap (2^23). Compression
   (`remote_compress.R`) is the same scan grouped also by the numeric
   variables, with `approx_count_distinct` and sampling to decide whether
   it pays; X'WX is then `Xc' diag(w) Xc` on the cells.
6. **Client algebra** (`xtx_sql_moments`). Keys decode to codes by matching
   the level strings; each block is `C_s' M_st C_t` with M_st a sparse
   matrix of the sums. This is small dense algebra, in R with Matrix.
7. Other users of the same machinery: grouped column sums and means
   (`xtx_sql_colsums`), predictions (`xtx_sql_predict`: C_t beta_t looked
   up at the row's level, in SQL), design columns/arith (`column.R`), and
   `design_groups` (a `SELECT DISTINCT` of keys with the ordering rule
   below).

### What depends on R, what does not

| Part | Host-neutral? |
|---|---|
| Shape of the base query, the scan, GROUPING SETS merging and the cell cap, `GROUPING()` masks, product ordering, the NA filter, the colsums and predict queries, compression trial (`WITH b AS ..., c AS MATERIALIZED ... LIMIT`) | Yes. Mostly in remote_sql.R, remote_compress.R. My estimate: 900 to 1,200 lines, none of which touches R objects except through `D`. |
| Client algebra from sums and C_t to X'X, X'y | Yes in structure (needs a sparse product or a scatter-add); today in R + Matrix. |
| Translation of a numeric expression to SQL | The SQL is neutral, the input is not: it walks an R call. Python would hand it a formulaic/Python expression (`np.log(x)`, `I(x**2)`, `center(x)`). |
| Variable classification, `factor()/as.character()` rules, `other` variables evaluated in R and `makepredictcall` | R only (about 600 lines in remote.R and remote_resolve.R). Python has its own equivalent (formulaic stateful transforms) and would need its own. |
| Contrast matrices, level order, column names | Host semantics. R: `model.matrix`, `contr.treatment`, levels via `as.factor` (locale sort). Python: formulaic (`C()`, treatment by default, Python sort). The two already differ in memory. |
| DBI calls (`dbGetQuery`, `dbQuoteIdentifier`, `dbWriteTable`) | R only, but trivial to replace: quoting is a DuckDB rule (double quote, double the embedded quotes) and can live in the generator. |

The point: the data flowing between host and SQL is small and
language-neutral (term structure, levels, C_t, expressions), and it is
already in that form in the middle of the pipeline (`D$vars`, `D$sql_terms`).
Python's `Structure`/`Term`/`Component` (`_formulaic.py`) already has per-term
components with `levels` and `contrast` (levels x columns), which is C_t
factor by factor.

## 2. Options

**(a) Port by hand to Python.** Rewrite the 900 to 1,200 neutral lines plus a
Python variable classifier. Cost: about two to three weeks, and then two
implementations that must be kept identical through every future
optimization (qpr8 was a SQL-shape fix that touched fit code, and the
compression thresholds are tuned). Risk: silent drift; "same queries" holds
only until the first R-only change. Cheapest to start, most expensive to own.

**(b) Neutral term description + one generator.** Each host builds the
description from its own formula machinery; one generator turns
(description, request) into SQL statements plus a decode recipe; each host
executes and assembles. Where the generator lives:

- *C in the core (my pick).* The core is already compiled into both
  packages, has no dependencies, and already has a builder-style term API
  (`xtx_core_term_begin/factor/numeric/end`). Same bytes of SQL by
  construction. Cost: string building in C is clumsy (a small growable
  buffer, about 300 lines of helpers), and no JSON: use builder calls from
  R's C interface and Python's C extension, or a flat text format parsed
  once. Adds a SQL-dialect module to a numeric core; keep it in its own
  file (`c/src/sql.c`) and keep DuckDB-only.
- *Rust.* Nicer strings and JSON (serde), but adds a toolchain and two
  binding layers (extendr, pyo3) to a package set whose point is plain C.
  Not worth it for string concatenation.
- *R generator, Python calls R.* That is option (c).
- *Python generator, R calls Python (reticulate).* Wrong dependency
  direction; R users would need Python.
- *DuckDB macros as the generator.* SQL cannot build dynamic column lists;
  rejected.

Sketch of the description (JSON for readability; the C API takes the same
fields):

```json
{ "version": 1,
  "source": {"select": "SELECT * FROM \"d\"",
             "columns": {"y":"double","x":"double","g":"character","e":"factor"},
             "enum": {"e": ["a","b"]}},
  "na": "omit",
  "vars": [
    {"id":1, "kind":"numeric", "exprs":[{"op":"log","args":[{"col":"x"}]}]},
    {"id":2, "kind":"factor",  "col":"g", "text":false, "levels":["a","b","c"]},
    {"id":3, "kind":"logical", "col":"flag"} ],
  "terms": [
    {"label":"log(x):g", "parts":[
       {"S":[2], "M":[1], "cols":[3,4],
        "C": [[0,0],[1,0],[0,1]] }]}],
  "y": [{"col":"y"}], "w": {"col":"w"}, "offset": null }
```

`exprs` is an AST over `col`, number, `op`; ops are the intersection both
hosts can promise the same semantics for (`+ - * / ^ exp sqrt abs log
log2 log10 log1p`, `log` with a constant base). Anything else is "other":
the host evaluates it itself and passes the result as a column of a
temporary table (as `xtx_materialize` does), so the generator never sees
host expressions. `levels` are given by the host and never sorted by the
generator.

Generator interface, one function:

```
plan(spec, request) -> { statements: [ {sql, items:[{id,kind,s,t}],
                          keys:[var ids], mask:[...]|null} ],
                         decode: {...} }
request: {op:"moments", y:[..], w, gram, compress:{cap}|null}
       | {op:"colsums", group, mean}  | {op:"predict", beta}
       | {op:"distinct", cols}        | {op:"count"}
```

The host runs each statement (DBI in R, `duckdb` in Python), turns key
columns to codes by matching `levels`, and hands (codes, sums) back to a
core routine that scatter-adds `C_s' M_st C_t` into X'X and X'y. That
second routine also belongs in the core, which removes the Matrix
dependency from this path. Compression decisions (the estimate
and the trial) are request-driven: the generator emits the estimate
statement, the host returns its two numbers, the generator emits the trial.
Two round trips, the same count as R today.

**(c) Python delegates to R.** `rpy2` or a subprocess. Zero drift, but
Python then needs R and the R package at runtime; unacceptable for a pip
package, and the Python results would be R's contrasts, not formulaic's.
Fine as an internal test oracle, not as a feature.

**(d) Stream batches, no SQL generation (a fallback, not parity).** Python
reads Arrow batches from DuckDB (`fetch_record_batch`) with levels fixed
by a `SELECT DISTINCT`, builds each chunk's design with the in-memory path
and accumulates X'X and X'y (they add over chunks). R already has this
shape as the `engine = "auto"` fallback (`xtx_chunk_design`). Memory stays
bounded but every row crosses into Python, so it is much slower than
`GROUP BY` and does not give "the same queries". Cheap (probably a few
days, assuming the core accumulates over chunks, which I did not check) and
useful as a baseline and for expressions the generator cannot translate.

**(e) Port to Python only the narrow scan layer, with golden-SQL
conformance tests against R.** A middle road: a ~500-line Python builder
whose output must equal R's SQL byte for byte on a fixed corpus. Lower risk
than (a), but drift is caught only by the corpus, and the cost of a second
copy remains.

## 3. Pitfalls already learned here

- **SQL expression size is performance** (Kata qpr8). Repeating an operand
  (the NaN-safe `CASE` in `pmax/pmin`) and wrapping it in macros
  (`dm_pmax`, `dm_log`) made a 300-row remote probit go from 1.3 s to
  6.4 s, because DuckDB binds and expands the big tree, and the macros
  cost on top. Fix was plain `greatest/least/ln` in fit code, where inputs
  are finite by construction. For the generator: it must expose "inputs
  known finite" (a fast variant) versus "NaN-safe", never use macros, and
  its tests must assert statement length (qpr8 acceptance: probit
  statement under 20,000 characters) and time one probit fit after any
  change to expression translation.
- **Remote rows have no order.** Everything is an aggregate or a
  per-row expression; nothing aligned with row position can be passed in
  (`groups_public.R`: a vector in R cannot be matched with remote rows;
  weights and columns must be SQL expressions or remote columns).
- **Level order is host and backend dependent.** `design_groups`: groups
  sorted by key, numbers increasing, strings in the C locale (radix),
  `FALSE` before `TRUE`; a remote source has no factors (ENUM sorted as
  strings), so the same groups on both backends needs character keys or
  factors with sorted levels. Model-frame levels differ from group levels:
  R's `as.factor`/`as.character` use the locale sort, formulaic uses Python
  ordering, DuckDB `ORDER BY` is binary. So the description carries
  explicit levels, and an ENUM key is compared with its dictionary
  (`xtx_sql_code`: `enum_code(x)+1`, or `list_extract` when the dictionary
  differs). Parity tests must use levels that sort the same in every
  locale.
- **Missingness has two forms**, NULL and NaN (`isnan` exists only on
  doubles), and R's `log(0)`, `log(-1)` need explicit SQL (`xtx_sql_rlog`),
  since DuckDB 2.0.1 `ln()` gives -Inf/NaN at 0 and below only in newer
  versions. Expression semantics must be specified in the description,
  not left to each host.
- **"Same results" means equal to rounding.** Parallel `SUM` order varies
  between runs and between DuckDB versions (R's duckdb and Python's
  duckdb will not be the same build). Compare with a tolerance, and
  compare the SQL text, not only the numbers.
- **Statement planning has thresholds** (cell cap 2^23, GROUPING SETS only
  when cheaper than one grouping set of all factors, compression ratio
  0.1, cap 1e6, a 10,000-row reservoir sample). They are tuned on R
  benchmarks; moving them into one place is a benefit, but changing them is
  a behavior change.
- **Test coverage that catches regressions already exists** in R
  (`test_query_counts.R`, `test_remote*.R`, `test_parity_glm.R`). Extraction
  must keep them green and unchanged.

## 4. Recommendation and first step

Recommendation: option (b) with the generator in the C core, built by
extracting R's existing builders, with (d) as an interim Python fallback if
Python users need out-of-core sooner. Reasons: the SQL is the part that
must be identical and it has no host semantics; the core is already the
shared artifact and already carries the term-builder idiom; host formula
semantics (contrasts, levels, stateful transforms) stay where they belong,
and the description is the contract between them. A hand port (a) is the
one to avoid: it doubles the maintenance of tuned SQL.

Decided by Vincent, 2026-12-09: the client assembly step (sums to X'X)
moves to the core too, which removes the Matrix dependency from this path;
the generator is DuckDB-only at first, as remote designs are today.

Status, 2026-12-09 (Kata xfhj): steps 1-3 below are done. The SQL log is
the internal option `xtx.sql_log`; the corpus (15 cases) is in
`r/inst/remote-golden/` and checked by `test_remote_golden.R`; the
description is `xtx_remote_describe(D)` (`xtx_remote_spec` was already
taken); the Python prototype, `notes/remote-spec/proto.py`, reproduces the
statements as text and the products exactly from the description alone,
in about 270 lines of generator, so option (b) stands. Unlike the sketch
above, numeric expressions and the row filter travel as SQL strings
translated by the host, not as an AST. See `notes/remote-spec/README.md`
for what the prototype leaves out and what the C generator must own
(identifier quoting, byte order of sorted names).
(The description and the prototype were removed on 2026-12-29: nothing used
them once the C generator was in place. Both are in the history of git.)

First small, verifiable step (no behavior change, R only):

1. Add a SQL log for remote queries (an option that records every
   `xtx_query` statement) and freeze a golden corpus: about 10 designs
   (numeric only; one factor; two factors with interaction; factor x
   numeric; logical; weights and y; two responses; `colsums` with a group;
   compression forced on; a probit fit) on a fixed small table, saving
   the exact statements and X'X, X'y.
2. Write `xtx_remote_spec(D)` in R that emits the description above from
   `D$vars`, `D$sql_terms`, `D$filter`, with a test that it contains
   everything `xtx_sql_base` and `xtx_sql_scan` read (no use of `D$src`
   beyond `select` and `types`).
3. Done when a throwaway Python script, given only that JSON and the
   `duckdb` module, produces the same base+scan statements (text
   equality on the corpus) and the same X'X and X'y to 1e-10 relative.
   This proves the description is complete and shows the size of the
   generator (the script is its first prototype), before any C is written or
   any R code is replaced. If the script exceeds about 600 lines, reconsider
   (b) and look at (d).

## 5. Plan after step 1 (2026-12-09)

Status, 2026-12-09: (a) 3x7y, (b) m6nd and (c) c190 are in main (ff10dc0). A second round moves the rest of R's remote statements into the core: column-sum extras, group totals and the patterns scan (y0cf, done), predictions (h7xr) and na.pass, DISTINCT/COUNT queries and the compression estimate (wby8).

Three issues under Kata ww1z, in this order of dependence: (a) and (b)
can run in parallel, (c) needs both.

**(a) Assembly in the core, R switched to it.** The scan already returns,
for each pair of terms, the sums by cell of the two terms' factors, with
the levels as integer codes. These are the moments that the in-memory
`xtx_core_struct_gram()` accumulates from the rows (its phase 1) before
`gram_block()` contracts them with the Kronecker contrasts (phase 2). So:

1. Split `xtx_core_struct_gram()` and the X'y kernel into accumulate and
   contract, with in-memory results bitwise unchanged and no slowdown.
2. A term structure without rows: the host builds the core's terms from
   the description (`xtx_remote_describe(D)`): factors, levels,
   contrasts, columns, no data.
3. Two ways into the contraction, chosen per pair of terms. When the dense
   table of the pair's cells is within the cap the in-memory path uses,
   scatter the returned cells into it and call the existing contraction:
   the products are then those the in-memory path computes from the same
   sums. Otherwise add each returned cell straight into the block (its sum
   times a row of each contrast matrix; one addition with treatment
   contrasts), so that client memory follows the cells returned, not the
   product of the levels (today's `Matrix::sparseMatrix`).
4. The compressed path's cell table is a small design in memory: the
   existing kernels with the cell weights.
5. The rules for missing values (NA columns, missing responses or weights)
   move into the core with the assembly.
6. R's `xtx_sql_moments()` and `xtx_sql_colsums()` use it; the
   `Matrix::sparseMatrix` calls of this path go. The statements of the
   remote golden corpus stay identical; its products change in the last
   bits once, deliberately (the core adds in another order than R's
   `crossprod()`), reviewed by the diff.

Everything that touches rows stays in DuckDB: reading, expressions, the NA
filter, the products and the sums. The client holds the returned cells
and the p x p result, as today.

**(b) SQL generator in the core, R switched to it.** `c/src/sql.c`: from
the description and a request (moments, column sums; cell cap; weights,
responses), the base and scan statements, with GROUPING SETS merging under
the cap, identifier quoting by DuckDB's keyword list, and names sorted by
bytes. Numeric expressions and the row filter stay SQL strings translated
by each host. R's `xtx_sql_base()`/`xtx_sql_scan()` statements come from
it, identical to the corpus as text. What the prototype left out (na.pass,
predict, the compression estimate, DISTINCT/count queries, group totals,
compressed column sums) stays in R until a later step.

**(c) Python remote designs.** `XtX.design_matrix(formula, con, table=...)`
with a DuckDB connection (duckdb optional): formulaic terms to the
description, statements from (b), assembly from (a). First scope: numeric
expressions formulaic and the R translator share (`+ - * / ** log exp
sqrt abs`), factors, interactions, weights; `crossprod`, `D.T @ y`, column
sums. Variables that need host evaluation (`other` in R) raise. Checked
against the R corpus: same statements for the same description, products
to 1e-12. Python design columns (6099) follow.
