# Remote golden corpus

The SQL the remote engine (`R/remote_sql.R`) sends for fifteen designs on a
small fixed DuckDB table, and the products it computes from the answers
(Kata xfhj, step 1 of `notes/remote-shared-sql.md`). It freezes the text of
the statements, so that moving the generator to another implementation
(the shared core, a Python prototype) can be checked for equality.

- `data.csv`: the table `d` (24 rows, built from integer arithmetic, every
  value exact in binary floating point). `cases.R` loads it into DuckDB.
- `cases.R`: the cases (formula, operation, arguments) and `golden_run()`.
- `statements.txt`: `@ <case> setup <k>` or `@ <case> scan <k>`, then k
  statements, one per line. The `setup` section records queries for the
  layout and any count needed to size forced compression. It can be empty
  when the schema suffices. The `scan` section records the product queries.
- `products.txt`: `@ <case> <key> <nrow> <ncol>`, then the values
  column-major as hex floats (`sprintf("%a")`): `xtx`, `xty`, `yty`, `n`,
  `sumw` of `xtx_sql_moments()`, or `sums` (and `keys`) of
  `xtx_sql_colsums()`.
- `specs.jsonl`: one line per case with the neutral description of the design
  (`xtx_remote_describe()`) and the request of the product
  (`xtx_remote_request()`), as JSON. The Python prototype of
  `notes/remote-spec/` reads only this file and `data.csv`.

The statements are recorded with the internal option `xtx.sql_log` (an
environment, whose `sql` element collects them, or a file name).

Regenerate, from `r/`, with XtX installed (and DBI, duckdb):

    Rscript inst/remote-golden/make.R

Regenerate only when the SQL changes on purpose; the diff of
`statements.txt` is the review. `inst/tinytest/test_remote_golden.R` checks
the current statements against the corpus (products to 1e-10, since parallel
sums vary in the last bits) and that a design rebuilt from the spec alone
gives the same statements.
