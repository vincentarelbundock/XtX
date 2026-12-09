# Remote spec prototype (Kata xfhj)

Step 3 of `notes/remote-shared-sql.md` section 4: a throwaway Python script
that produces the remote SQL (base query and scan) and the products from the
neutral description of a design alone. It is not part of the package.

## Run

    uv venv -q /tmp/xfhj-venv && uv pip install -q -p /tmp/xfhj-venv duckdb numpy
    /tmp/xfhj-venv/bin/python -I notes/remote-spec/proto.py [r/inst/remote-golden]

Input: `r/inst/remote-golden/specs.jsonl` (spec and request per case, written
by `xtx_remote_describe()` and `xtx_remote_request()`), `data.csv`, and for the
comparison `statements.txt` and `products.txt` (R's statements and products).
Regenerate the corpus with `Rscript r/inst/remote-golden/make.R`.

## Result (2026-12-09, duckdb Python module, numpy)

All 15 cases: the scan statements equal R's text, character for
character, and X'X, X'y, y'y, n, sum of weights (moments) and the grouped or
plain column sums agree with R's to 0 relative difference (the table holds
values exact in binary, so the sums do not depend on the order). Cases:
numeric only, one factor, factor interaction, three factors (one set of all
factors), four factors (GROUPING SETS with GROUPING() masks), factor x
numeric, logical, expressions (`log`, `I(x^2)`, `sqrt`), weights, two
responses, separate response weights (`wy`), compressed products (the
`LIMIT` trial, with and without weights), column sums by group, column means
with weights.

Size: 393 lines (347 without blank lines and comments), of which about 40
read the corpus and compare. The generator proper is the `Spec` and `Scan`
classes: about 270 lines. Under the 600 of the note.

## What the spec had to carry

- the source `select`, the column types (only `select` and `types` of
  `D$src`), the row filter (`D$filter`, a SQL condition), `na`, `n`, `p`;
- per variable: kind, column, levels, and for a numeric variable the SQL
  of each column (translated by the host from its own expression: the
  translator `xtx_sql_num()`, about 70 lines of R, stays host-specific, as
  does the filter's construction);
- per part of a term: factors `S`, level counts `L`, `Lt`, numeric
  columns `M`, `strides`, design columns, and the matrix `C`;
- the request: responses, weights, response weights, gram, the
  compression cap (chosen by the host).

## What it found

- Quoting an identifier is a dialect rule that the generator must own:
  DuckDB's R driver leaves plain words bare (`s.f1`) and quotes the reserved
  words (`"group"`); the prototype asks `duckdb_keywords()` for them.
- `sort(M)` in `xtx_sql_prod()` orders the numeric column names with R's
  locale (`sort()` on character). Names such as `__xtx_v3` and `__xtx_v3_1`
  of a matrix variable can sort differently in another locale, and in Python.
  The generator should sort by bytes (C locale); in R that is
  `sort(M, method = "radix")`, which would be a behaviour change, so not done.
- `xtx_sql_scan()` is pure text and set algebra; the sparse client algebra
  is a few lines of numpy (`np.add.at` for the scatter, matrix products for
  `C_s' M C_t`).

## What the prototype leaves out

na.pass designs (the `xtx_remote_var_ok()` conditions per term), group
totals and compressed column sums, the compression estimate and
`xtx_sql_patterns()`, predictions (`xtx_sql_predict()`), `DISTINCT` keys and
counts, `other` variables evaluated in R (they reach the engine as columns
of a temporary table, with a name from a counter), and the translation of
R expressions into SQL.
