# Contributing

## Layout

- `c/`: the C core shared by both packages (`c/include/xtx_core.h`, `c/src/*.c`). Plain C: no R or Python header. Edit the core here only.
- `r/`: the R package. `python/`: the Python package.
- `r/src/core/` and `python/src/XtX/core/`: committed copies of `c/`, so that each package builds from its own directory. Never edit them.
- `website/`: the site sources (Typst, built with calepin); `docs/` is the built site, committed for GitHub Pages. `notes/`: design notes and measured dead ends.

## Working on the core

```bash
make sync         # copy the files of c/ that changed into r/src/core and python/src/XtX/core
make sync-check   # fail if a copy differs from c/
make hooks        # once per clone: git refuses a commit whose staged core copies differ from c/
```

After editing `c/`, run `make sync` and commit the copies with the change. `make py-test` runs `make sync-check` first. The next installation compiles only what changed, and everything after a change to a header (`*.h`).

A host (R: `r/src/host.c`, `r/src/structured.c`, `r/src/kernels.c`; Python: `python/src/XtX/_core.c`) provides scratch memory, errors and BLAS, and describes a design to the core as a list of terms. The files of the core and what they hold are listed on the architecture page of the website.

Keep shared numerical algorithms, accumulation order, optimization thresholds and kernel selection rules in `c/`. The bindings handle language-specific representations, evaluation, allocation and calls into their numerical libraries. Add a shared fixture in `r/inst/golden/` when both bindings should make the same decision on a boundary case.

## Tests

```bash
make py-install   # editable install in python/.venv (needs uv)
make py-test      # pytest python/tests, in parallel workers (pytest-xdist)
XTX_TESTS=full make py-test  # include all in-memory and remote differential seeds

make test         # install the R package, run tinytest in parallel workers (tools/test-r.R, the fast tier)
XTX_TESTS=full make test   # the full tier (Parquet, parity loops, slow regressions)
make databases    # the tests of both packages on PostgreSQL, MySQL and MariaDB, in containers that are removed after
python tools/compare-languages.py 0:20   # the same random data and operations in R and Python
R_NOT_CRAN=true R CMD check r    # with the fast tier
env -u R_NOT_CRAN -u NOT_CRAN -u XTX_TESTS R CMD check r   # as CRAN: only r/inst/tinytest/test_cran.R, on one thread
```

On CRAN only `r/inst/tinytest/test_cran.R` runs: every exported function once, in memory, on one thread. `r/tests/tinytest.R` selects it by its name. Every other test file also starts with `if (!at_home()) exit_file("at home only: not run on CRAN")`, for a user who calls `tinytest::test_package("XtX")`, and a new test file must start with it too. A new exported function needs an example in `test_cran.R`: `test_exports.R` fails without one. `r/tests/tinytest.R` runs the files at home when `R_NOT_CRAN` (or `NOT_CRAN`) is `true` or `XTX_TESTS` is set. tinytest's `run_test_dir()` and `run_test_file()` are at home by default; `test_package()` is not: call `tinytest::test_package("XtX", at_home = TRUE)`. `make test` runs `tools/test-r.R`, which runs the files at home in load-balanced worker processes (tinytest's own `ncpu` gives each worker a fixed block of files); the differential tests are four files, `test_differential_1.R` to `_4.R`, each a quarter of the seeds of `differential.R`.

Tests keep their data small: a size is only large when the size is what is tested (a memory bound above a block size, a sample threshold). The threaded reductions split the rows in chunks of at least 8192 rows (the core's `xtx_red_min_rows`; R's fill uses half of it), so that small data run on one thread. A test lowers it to run the threaded paths on a few hundred rows: `old <- XtX:::xtx_min_chunk_rows(64)` then `XtX:::xtx_min_chunk_rows(old)` in R, `old = XtX._core.min_chunk_rows(64)` then `XtX._core.min_chunk_rows(old)` in Python (each returns the previous value; restore it, also on failure: `on.exit()`, `finally`). The structured kernels still split the rows in blocks of 2048 rows (`BLOCK`): their threaded tests need a few blocks, 6500 rows for 4 threads. The packages never change it.

The R and Python suites share golden fixtures, `r/inst/golden`: data and expected results that both packages recompute at one thread and compare bit for bit, except the quantities that go through BLAS, which are held to a documented error bound (`r/inst/tinytest/test_golden.R`, `python/tests/test_golden.py`). Regenerate them only when the cases change, or on purpose when R's results change, with `Rscript inst/golden/make.R` from `r/` (XtX installed), then run both suites. Review the diff of `results.txt`. The QR and Gram boundary cases in `qr.csv`, `gram.csv` and `selected.csv` are hand-written and checked against analytical answers. Those of `qr()` on a database, `qr_remote.csv`, are exact solutions written by `qr_remote.py`. See `r/inst/golden/README.md`.

Remote designs have their own golden corpus, `r/inst/remote-golden`: the exact SQL statements and products of 15 designs on a small DuckDB table, checked by `r/inst/tinytest/test_remote_golden.R`. A change to the SQL the engine sends shows up there; regenerate with `Rscript inst/remote-golden/make.R` from `r/` when the change is intended, and review the diff of `statements.txt`.

The R and Python suites also share `r/inst/sql-corpus` (`r/inst/tinytest/test_sql_corpus.R`, `python/tests/test_sql_corpus.py`), which checks the results of the SQL and never its text: a change of the text needs no change there. The first lines of each file give its format. Add a line for a new operation (`requests.txt`: the same call on a remote design and in memory, and the number of queries it may send), a statement that `design_fuse()` must combine or leave alone (`fuse.txt`, `refuse.txt`), and one to translate for other databases (`translate.txt`). A known difference between a host and the results in memory is written on its line of `requests.txt`. It is a bug to fix, not a difference that we accept: the test fails once it is gone, so the list can only get shorter.

In R, a variable with no SQL translation is evaluated by `xtx_materialize()` (`r/R/remote_resolve.R`) on whole columns. Only the functions of base R listed in `xtx_elementwise` are evaluated in batches of rows: add one there only if each value depends on its own element alone, for every column type and on every platform.

`r/inst/tinytest/test_routes.R` checks that every operation gives the same answer by every route: in memory, on DuckDB, inside a `design_fuse()` block, as a named argument of it, by another way to write the grouping or the weights, and on a design reused with new data. The oracle is base R on `model.matrix()`. A new operation is one line of `ops`. The list `known` holds the wrong answers of today, and `unsupported` the errors by design. The test fails when an entry is no longer true: remove the entry with the fix.

Every statement is written for DuckDB. `c/src/dialect.c` translates it for other databases just before it is sent (`r/R/dialects.R`, `python/src/XtX/_remote_dialects.py`), so a new statement needs a test on them: `r/inst/tinytest/test_dialects.R` and `python/tests/test_dialects.py` always run on SQLite, and on the servers that the environment variables listed at the top of each file name (PostgreSQL, MySQL, MariaDB; in Python also Spark and Trino). `make databases` starts PostgreSQL, MySQL and MariaDB (`tools/databases.yml`, with docker compose), runs these tests in both languages and removes the servers; `make databases-up`, `test-databases`, `py-test-databases` and `databases-down` are its steps, which the `databases` jobs of CI use too. A server or a driver that is missing is a failure there, and a skip in an ordinary run. Spark, Trino and BigQuery are not in CI: `test_sql_corpus.py` has sqlglot translate the statements for them back to DuckDB and compares the results.

Write SQL in the core, not in R or Python. `c/src/sqltext.c` has the functions, conditions and statistics of columns; both packages ask for a text by name (`xtx_sql_text()` in R, `_core.sql_text()` in Python), so a new one needs an entry in its table and no other C code. Where R and NumPy have different rules, such as for a power or a comparison with a missing value, the core has both and the package names the one it wants.

In R, the code of a `design_fuse({ })` block is rewritten before it runs (`r/R/fuse_block.R`), so that only functions which record an operation get deferred results. These are the names in `xtx_block_table`: a new function that records goes there. Any other gets ordinary values, which is always correct but shares nothing. `r/inst/tinytest/test_block_values.R` compares expressions in a block with the same ones outside.

Add requests for products and column sums to the shared planner in `c/src/sql.c`. Both bindings use the roles, statement numbers, column numbers and grouping sets it returns. Keep caller expressions in the base projection. Express X′X, X′Y and Y′Y requirements separately.

The C core plans a block for both languages (`xtx_plan()` in `c/src/plan.c`): the order of the operations, and the products that share a pass over the rows. The hosts describe each operation with a few numbers when it is recorded (`xtx_plan_kind()` in `r/R/graph_plan.R`, `_lower()` in `python/src/XtX/_plan.py`) and run the steps of the plan. An operation that the core does not know is `XTX_OP_HOST`, which is always correct but shares nothing. `r/inst/golden/plans.txt` has blocks in both languages with their plans, and both test suites compare them. `Rscript r/inst/golden/plans.R` writes the plans again: read the difference.

`design_fuse()` puts the sums of several operations in one statement (`c/src/fuse.c`). It reads two forms, `WITH b AS (SELECT ... FROM (<source>) AS s WHERE ...) SELECT <keys>, <sums> FROM b` and `SELECT <keys>, <sums> FROM (<source>) AS s WHERE ...`. Ordinary generated scans check their shared base once when queued. Fusion validates the complete statements before combining them. Write any other query of sums in one of these forms, name each column, and send it with `xtx_query()` (`_query()` in Python).

### Checking R interrupts manually

Run the following against an installed package on an otherwise idle machine with several GB of free memory. The largest dense result takes about 2.6 GB. Repeat the one-thread check with an `XTX_OPENMP=no` build.

```bash
OMP_NUM_THREADS=1 Rscript --vanilla tools/check-interrupts.R 1
OMP_NUM_THREADS=4 Rscript --vanilla tools/check-interrupts.R 4
```

The script times matrix construction, cross-products, grouped sums and pivoted QR, then repeats each with an elapsed time limit. One cross-product starts with 64 sparse rows before switching to dense rows. R enforces the limit at interrupt checks. Each operation should stop early and leave the session able to compute a small cross-product. Timing varies across machines, so this check runs outside CI.

If a baseline takes less than 0.2 seconds, the script marks that probe inconclusive and continues. Retry those probes with larger inputs or fewer threads. The summary lists how many probes passed, were inconclusive or failed. A failure to stop early gives a nonzero exit status after the summary.

To check Ctrl+C (Esc in RStudio), run each `invisible()` call separately in an interactive R session and interrupt it while it runs. The zero column in the QR example forces the pivoted Cholesky path.

```r
library(XtX)
D <- design_matrix(~ x * f, data.frame(x = runif(500000), f = gl(160, 3125)))
Z <- design_matrix(~ 0 + f + x, data.frame(f = gl(2200, 5), x = rep(0, 11000)))
invisible(as.matrix(D))
invisible(qr(Z))
```

After each interrupt, check that the session can still compute a small result with `stopifnot(qr(design_matrix(~ wt, mtcars))$rank == 2L)`.

## Continuous integration

GitHub Actions (`.github/workflows`) runs on every push and pull request, and `R.yml` every Monday too, for changes in R-devel and in the packages of CRAN:

- `sync.yml`: `make sync-check`.
- `R.yml`: `R CMD check` of the built tarball (default tier: `R_NOT_CRAN=true`) on Ubuntu (R release, devel, oldrel), macOS and Windows; on Ubuntu, the package installed from the tarball and tested under the reference BLAS and OpenBLAS (switched with `update-alternatives`; the golden tests hold to the BLAS bound), with `XTX_TESTS=full`, and built without OpenMP (`XTX_OPENMP=no`); `make test-databases` on PostgreSQL, MySQL and MariaDB.
- `python.yml`: `python -m build` (sdist, then the wheel from it), the wheel installed in a fresh virtual environment and `pytest python/tests` run from `python/`, on Linux, macOS and Windows and every supported Python, with polars, pyarrow and duckdb (>= 2), and with the full tier on Python 3.13 on Linux; on Linux, the oldest version of every dependency that `pyproject.toml` allows, the latest without the optional backends (their tests skip), polars without pyarrow, and a build without OpenMP (`-Csetup-args=-Dopenmp=disabled`); `make py-test-databases` on PostgreSQL, MySQL and MariaDB; `tools/compare-languages.py`, which compares the numbers of the two packages. On macOS, OpenMP is R's runtime, installed by `tools/install-libomp-macos.sh`; the other jobs check that the package runs on several threads.
- `sanitizers.yml`: both packages built with ASan and UBSan, default tier, and `make fuzz-plan`, random graphs for the planner of `design_fuse()` (allowed to fail for now).
- `wheels.yml` (on pull requests that touch `c/` or `python/`, on tags `py-v*` and by hand): the sdist and the PyPI wheels built with cibuildwheel, for CPython 3.11 to 3.14 on Linux (x86_64 and aarch64, manylinux and musllinux), macOS (x86_64 and arm64, for macOS 11 and later) and Windows (AMD64), all with OpenMP (bundled in the wheel), each tested in a fresh environment (3.11 and 3.14 only); publishes on PyPI on a tag (see Releasing the Python package).

## Naming

Public functions, in both packages:

- A primitive that is a base-language operation on a design takes that verb: `crossprod()`, `%*%` / `@`, `colSums()` / `sum()`, and so on.
- Give specialized quantities descriptive names such as `gram_diagonal()` and `quadratic_diagonal()`. Combine ordinary operations in `design_fuse()`.
- The `design_` prefix is only for generic nouns and constructors: `design_groups()`, `design_finite()`, `design_statistic()`.
- The packages differ in how a design is built. R has `design_matrix()`. Python has `FormulaicMaterializer`, an extension of formulaic, and `from_array()`, `from_blocks()` and `from_batches()`, which need no formula.

## Options

The public options are the same in both packages, under the same names: the R option `xtx.<name>` is `<name>` in Python's `XtX.options()` (`python/src/XtX/_options.py`), with the same default, for the options that Python implements. Python checks a value when it is set; R, when an operation reads the option.

- R: `xtx.threads`, `xtx.dedup`, `xtx.structured`, `xtx.chunk_size`, `xtx.remote_max_rows`, `xtx.remote_compress_max`. The section Options of `?XtX` (`r/R/xtx-package.R`) is the one place that gives the default and the meaning of each; the other help pages point to it.
- Python: `threads`, `remote_compress_max`. The others have nothing to set there (no grouping of repeated rows in the products, no switch for the structured kernels, no variable evaluated in Python and no rows collected for a remote design).

A new public option goes in that section, in `XtX.options()` when Python implements it, and in the tables of options of the website (`website/r.typ`, `website/python.typ` and `website/operations.typ`). `r/inst/tinytest/test_options.R` fails when the R code reads an option that is neither in that section nor in the list below, and `python/tests/test_options.py` when a Python option is not an R option with the same default.

### Developer options

Switches for the tests and for debugging, in R only. They are not in the user documentation and can change without notice.

- `xtx.implicit_contrasts` (default `TRUE`): `FALSE` gives the factors their dense contrast matrices instead of the index maps of their levels, to compare the two; read in C (`r/src/modelmatrix.c`).
- `xtx.qr_center` (default `TRUE`): `FALSE` skips the centering of the numeric variables in `qr()` of a badly conditioned design in memory, to compare the factor with and without it.
- `xtx.fe_center` (default `TRUE`): `FALSE` skips the centering of the numeric variables of a design in memory built from a formula (`xtx_center_memory()`), on which `qr()` relies.
- `xtx.remote_center` (default `TRUE`): `FALSE` skips the centering of the numeric variables of a remote design in `qr()`.
- `xtx.graph_tiles` defaults to `TRUE`. Set it to `FALSE` to benchmark local `design_fuse()` blocks without tiling row expressions and weighted products together.
- `xtx.remote_assemble_cap` (unset): the cap on the dense table of a pair of cells in the assembly of remote products (`c/src/assemble.c`); `1` forces the cell-by-cell addition.
- `xtx.remote_debug` (default `FALSE`): `TRUE` prints, as a message, each SQL statement that the package sends.
- `xtx.sql_log` (unset): an environment (each SQL statement is appended to its `sql`) or a file name (one statement per line); the remote golden corpus is recorded with it.

## Documentation

- R: roxygen comments in `r/R`; `r/man` is generated, with `Rscript -e 'roxygen2::roxygenise("r")'`, and committed. R's docs are not to be edited in `r/man`.
- Python: docstrings (numpydoc sections); examples in them run as doctests in `python/tests/test_docs.py`, with the examples of both READMEs.
- `README.md` and `python/README.md`: update them in the same commit as a public change.
- Website: `website/r.typ` and `website/python.typ` are the guides, and `website/operations.typ` the table of equivalents: run both calls of a row before you add it. `make website` builds `docs/` (needs calepin, R, and `make py-install`); `make reference` rebuilds the reference pages from `r/man` and the Python docstrings. These pages, in `website/reference`, are not committed. The build runs every example and stops at the first error. It uses typst-doc, calepin, and the R packages callr, DBI, duckdb, ggplot2, MASS, sandwich and scales.
- calepin keeps the results of the examples in `website/.calepin`, and does not run an example again when only the package has changed: before a release, run `make install py-install`, `./website/reference.sh`, then `CALEPIN_PYTHON="$PWD/python/.venv/bin/python" DUCKDB_R_HOME="$HOME/.duckdb" calepin compile --force website docs` and `touch docs/.nojekyll`.

## Benchmarks

`make bench` (R, website results) and `make bench-py` (Python) save the results the site reads; `make bench-quick` and `make bench-py-quick` run small grids outside the repository. Run them on a quiet machine.

## Releasing the R package

The R and Python packages have their own versions and their own releases. For the R package, on CRAN:

1. Bring the generated files up to date: run `make sync-check`, then `Rscript -e 'roxygen2::roxygenise("r")'`. After roxygen runs, `git status` must show no changes in `r/man` or `r/NAMESPACE`.
2. Run the tests: `XTX_TESTS=full make test`. CI must pass on the commit to be released, `sanitizers.yml` included. It is allowed to fail on other commits, but CRAN runs its own ASan and UBSan checks.
3. Set `Version` in `r/DESCRIPTION`, and give `r/NEWS.md` a `# XtX <version>` heading that lists the user-visible changes.
4. Build and check as CRAN does, without the variables that run the tests at home:
   ```bash
   R CMD build r
   env -u R_NOT_CRAN -u NOT_CRAN -u XTX_TESTS R CMD check --as-cran XtX_<version>.tar.gz
   ```
   The check must give no errors and no warnings. Explain each note in `cran-comments.md`. CRAN runs only `r/inst/tinytest/test_cran.R`, on one thread (see Tests).
5. Check on the other platforms: R-devel on Windows (`devtools::check_win_devel("r")`), macOS (`devtools::check_mac_release("r")`), and rhub's sanitizer platforms (`clang-asan`, `clang-ubsan`, `valgrind`). OpenMP and the C code are the parts most likely to fail there.
6. Write `r/cran-comments.md` (excluded from the tarball by `r/.Rbuildignore`). List the platforms checked and their results, and say that only `test_cran.R` runs on CRAN, while the other tests run in CI on every push.
7. Submit with `devtools::submit_cran("r")`, then confirm the submission from the email CRAN sends to the maintainer.
8. Once the package is accepted, tag the released commit `r-v<version>` and push the tag. Commit `r/CRAN-SUBMISSION`, which devtools writes and which records the submitted commit. Then set `Version` to `<version>.9000` and add a `# XtX (development version)` heading to `r/NEWS.md`.

## Releasing the Python package

The Python package goes to PyPI from `wheels.yml`, which builds the sdist and the wheels with cibuildwheel (configured in `python/pyproject.toml`, `[tool.cibuildwheel]`). It publishes through PyPI's trusted publishing, so no token is stored. Trusted publishing is set up on PyPI for this repository: workflow `wheels.yml`, environment `pypi`. That environment, in the repository settings, takes only tags `py-v*` and needs a maintainer's approval before each upload, so the build and tests run first and nothing is uploaded until it is approved.

1. Bring the copies of the core up to date: `make sync-check`. The README examples run as doctests in `python/tests/test_docs.py`, so a stale README fails the tests in step 2.
2. Run the tests: `XTX_TESTS=full make py-test`. CI must pass on the commit to be released, `python.yml` and `sanitizers.yml` included.
3. Set the version in its three places: `version` in `python/pyproject.toml`, `version` in `python/meson.build`, and `__version__` in `python/src/XtX/__init__.py`. `wheels.yml` fails when they differ, or when a tag names another version.
4. Optionally, build locally with uv: `uv build python` makes the sdist, then a wheel from it, in `python/dist/` (ignored by git). `uvx cibuildwheel --only cp314-manylinux_x86_64 python` builds and tests one of the release wheels (needs docker). PyPI accepts only the wheels from cibuildwheel: a local `uv build` wheel is tagged `linux_x86_64`, which PyPI refuses.
5. Tag the released commit `py-v<version>` and push the tag: `wheels.yml` builds and tests, then waits for a maintainer to approve the upload (the `pypi` environment), and publishes on PyPI. A version published on PyPI can never be uploaded again, not even after it is deleted. After the upload, check it with `tools/check-pypi-release.sh <version>` (optionally followed by a Python version, 3.13 by default), which installs it from PyPI in a new environment and runs the tests against it.
6. There is no Python changelog (`r/NEWS.md` is R's), so list the user-visible changes in a GitHub release for the tag.
7. Set the next version with `.dev0`, such as `0.0.7.dev0`, in the three places, so that a bug report says which code it is about.
