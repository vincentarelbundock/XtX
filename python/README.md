# XtX for Python

`XtX` builds model matrices from formulas that are identical, bit for bit, to those returned by [formulaic](https://matthewwardrop.github.io/formulaic/)'s `model_matrix()`. Its main benefit comes when the dense model matrix is only an intermediate input to something else: least squares needs `X'X` and `X'y`, predictions multiply it by coefficients, their standard errors need a quadratic form, and robust variances need sums of its rows by group. `XtX` computes these results directly from the factor codes and numeric columns, without forming the dense matrix, often an order of magnitude faster.

The kernels are the C core of the [R package of the same name](https://vincentarelbundock.github.io/XtX), shared by both: the same work splitting, so the same results for a given number of threads.

## Installation

```bash
pip install "git+https://github.com/vincentarelbundock/XtX#subdirectory=python"
pip install duckdb   # optional: designs of rows that stay in a DuckDB table (see below)
```

## Example

```python
import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix

d = pd.DataFrame({"x": [1.0, 2.0, 3.0], "group": ["a", "b", "a"]})
D = XtX.design_matrix("~ x + group", d)
beta = np.array([10.0, 2.0, -1.0])
D @ beta

new = pd.DataFrame({"x": [4.0, 5.0], "group": "a"})
D.with_data(new) @ beta

np.array_equal(np.asarray(D), model_matrix("~ x + group", d).to_numpy())
```

## What it computes without the matrix

| Expression | Result |
| --- | --- |
| `D @ B` | `X B` (a vector of coefficients or a matrix) |
| `D.T @ Y` | `X'Y` |
| `D.crossprod(w)` | `X' diag(w) X` |
| `D.sum()`, `D.mean()` | column sums and means (optionally weighted) |
| `XtX.quadratic_diagonal(D, V)` | `diag(X V X')`, the variance of predictions |
| `XtX.design_moments(D, z, w)` | `X'WX`, `X'Wz`, `z'Wz` and the total sum of squares, in one pass |
| `XtX.design_statistic(D, "sum", by=g)` | sums or means of the columns within groups |
| `g.T @ D`, `g.T @ Y`, `g @ v`, `g1.T @ g2` | grouped sums, the value of each row's group, and crosstabs of groupings (see below) |
| `XtX.design_finite(D)` | are all entries finite? |
| `q = XtX.qr(D, tol=1e-7)` | the QR factorization, as R's `qr(D)`, from `X'X`: `q.rank`, `q.pivot` (0-based, `lm()`'s rule), `q.coef(y)`, `q.fitted(y)`, `q.resid(y)`, `q.qty(y)`, `q.qy(z)`, `q.Q()`, `q.R()`, `q.solve(b)`; weights are a row scale, `XtX.qr(D * np.sqrt(w))` |
| `D[i]` | the design of rows `i` (slice, integers, booleans; 0-based, repeats allowed), subsetting the variables and never the dense matrix |
| `s * D`, `D * s`, `D / s`, `-D` | row scaling by a number or one value per row; every product above is that of the scaled matrix, and `D[i]` keeps the scales of the selected rows |
| `D.column("y - 2 * x")` | R's `with(D, expr)`: the expression over the data's variables (numpy arrays of the rows the design kept; `np`, the design's `context`, `log`, `exp`, `sqrt`, `I`), a float64 vector in the order of `np.asarray(D)` (after `D[i]` too, a row scale ignored), as in `y - D @ b`; a design from a numeric matrix has none. It keeps a reference to the data |

`np.asarray(D)` forms the dense matrix, and `D.to_formulaic(output)` returns it as formulaic's `ModelMatrix`, exactly as `model_matrix(..., output=output)` would: a pandas or polars data frame, a NumPy array or a SciPy sparse matrix, with formulaic's dtypes and `model_spec`. The sparse matrix is built one column at a time, without the dense one. Designs whose variables are not all finite, or so large that a product could overflow, go through the row-entry kernels of the C core instead (row by row, over the entries that can be non-zero), with the missing values and infinities of the dense matrix. `XtX.threads(n)` sets the number of threads.

## QR decomposition

`q = XtX.qr(D, tol=1e-7)` factors a design as R's `qr()` does, without forming `X` or `Q`: `R` is the pivoted Cholesky factor of `X'X`, with the columns kept and their order those of `lm()`, and the coefficients are refined from the residuals to the accuracy of a dense QR. Weights are a row scale: `XtX.qr(D * np.sqrt(w))`.

```python
d = pd.DataFrame({"y": [1.0, 2, 4, 3, 6], "x": [1.0, 2, 3, 4, 5]})
d["x2"] = 2 * d["x"]                 # aliased with x
q = XtX.qr(XtX.design_matrix("~ x + x2", d))
q.rank, q.pivot                      # 2, [0 1 2]: the aliased column is last
q.coef(d["y"].to_numpy())            # [-0.1, 1.1, nan]
q.fitted(d["y"].to_numpy())
```

It differs from the R package's `qr()` in these ways:

- `q.pivot` is 0-based, and `q.coef()` gives `nan` for an aliased column where R gives `NA`.
- A design made from a numeric matrix with a first column of ones is centered before the factorization (R does not center such designs); a design made from a formula is centered as in R.
- When the squares of the entries overflow or underflow, the columns are rescaled by powers of two and the scaling is undone in the results. R falls back to the dense `qr()`.
- As in R, there is no complete `Q`: `q.Q()` is `n x rank`, `q.qty(y)` has `rank` entries and `q.qy(z)` takes `rank` values. Signs of `R` and `Q` can differ from a Householder QR.

## Groupings

`XtX.design_groups(D, key)` gives each row of a design the number of its group, from the values of one or more key variables (an array or Series with one value per row, or a DataFrame, dict or list of them). A design in Python keeps only its terms, not the variables of its formula, so the key is always given by its values. The result is a `Groups` with `codes` (int32, `1..G`), `G`, `levels` (a DataFrame with one column per key variable, row `l` being group `l + 1`), `n` and `design`.

Levels are the combinations that occur, sorted by the first key, then the second, and so on: numbers increasing, strings in byte order (upper case before lower case), `False` before `True`, pandas categoricals in the order of their categories. A missing key value is an error. `levels=` codes the rows against the levels of an earlier grouping (code 0 for rows that match none; such a grouping works with `g @ values` only).

A grouping acts as its `n x G` indicator matrix without forming it:

```python
d = pd.DataFrame({"y": [1.0, 2, 3, 4], "x": [1.0, 0, 2, 5], "firm": ["b", "a", "b", "a"]})
D = XtX.design_matrix("y ~ x", d)
g = XtX.design_groups(D, d["firm"])
g.T @ D                              # sums of the columns of D within groups (G x p)
g.T @ d["y"].to_numpy()              # the same for an array
g @ np.array([10.0, 20.0])           # the value of each row's group (one value per group)
g.T @ XtX.design_groups(D, d["x"] > 1)   # crosstab: a SciPy sparse G1 x G2 matrix
XtX.design_statistic(D, "mean", by=g, w=None)
```

## Data in DuckDB

With a DuckDB connection in place of a data frame, the rows stay in the database: `X'X`, `X'y` and column sums are computed there (one `GROUP BY` scan of the table) and only the sums by cell of the factors' levels come back. The SQL is written by the C core, the same generator as the R package's remote designs, and the products are assembled by the same code.

```python
import duckdb

con = duckdb.connect()
con.register("df", pd.DataFrame({"y": [1.0, 2, 4, 3, 6, 5], "x": [1.0, 2, 3, 5, 1, 2], "g": list("aabbcc"), "w": [1.0, 2, 1, 2, 1, 2]}))
con.execute("CREATE TABLE d AS SELECT * FROM df")
R = XtX.design_matrix("y ~ x + g", con, table="d")     # or sql="SELECT ..."
R.crossprod()            # X'X
R.T @ "y"                # X'y: a column or a SQL expression of the table (a list: several responses)
XtX.design_statistic(R, "mean", by="g")   # column means within the values of a column
R.crossprod("w")         # weights: a column or SQL expression of the table
```

Per-row values are lazy columns: `R @ b` (a vector of coefficients, or a p x K matrix), `R.sum(axis=1)`, `R.mean(axis=1)`, `XtX.quadratic_diagonal(R, V)` and `R.column("y")` (a column or SQL expression of the table) return a `RemoteColumn`, a SQL expression over the rows of the design that nothing evaluates until its values are asked for. `+ - * / **` with numbers and with other columns of the same design, and numpy's `exp`, `log` (R's at zero and below), `sqrt` and `abs` build new columns; `np.asarray(col)` or `col.to_numpy()` runs one query, `col.to_frame(keep="id")` also reads columns of the data (remote rows have no order: keep a key to match the values), and `repr(col)` shows the SQL without reading anything. `R.column("expr")` first translates a string that is not a column name as a formula term (numeric columns, `+ - * / **`, `log`, `exp`, `sqrt`, `abs`, `np.<fn>`, `I()`, numbers: R's `with(R, expr)`), and uses it as SQL text only when it has no translation; `log` is the natural log, whereas `log()` in SQL text is DuckDB's base-10 logarithm (write `ln()` there). Numpy arrays do not combine with a column (a value per row, and no order); use `R.column("w")`.

```python
resid = R.column("y") - R @ np.array([0.5, 0.5, 0.0, 0.0])
resid.to_frame(keep="x")          # y - X b, computed by the database
np.sqrt(XtX.quadratic_diagonal(R, np.eye(4)))   # sqrt(diag(X V X')), lazily
```

Supported: `R.crossprod(w)`, `R.T @ y`, `R.sum(weights=)`, `R.mean(weights=)` and `XtX.design_statistic(R, "sum" | "mean", by=<column or SQL expression>, w=)`; factors (text and ENUM columns, `C(column)` of text, boolean and integer columns, with formulaic's levels and contrasts, interactions included) and numeric expressions with `+ - * / **`, `log`, `exp`, `sqrt`, `abs` (also `np.log` ...), `I()` and constants, translated with R's rules at zero and below (`log(0)` is `-Inf`); anything else raises `NotImplementedError`. Rows with a missing value in a variable of the formula are dropped (`na = "omit"`); a missing `y` or weight gives `NaN`. The response of the formula is ignored. A boolean column is read as 0/1, as formulaic does. `XtX.design_moments(R, "y", "w")` returns `xtx`, `xty` (a vector), `yty`, `n`, `sumw` and, with `centered`, `sumy` and `tss` (a second scan around the weighted mean), equal to the in-memory values to rounding. Parquet files are a data source as in R: `XtX.design_matrix("y ~ x + g", "path/*.parquet")` (a path with globs, or a list of paths) opens a private in-memory DuckDB connection that reads them with `read_parquet()` and is closed with the design; `table=` and `sql=` are refused with paths (to cap DuckDB's memory, give a connection of your own and `sql="SELECT * FROM read_parquet(...)"`). Compression, as in R: with few distinct rows (cells of the factors' levels and the values of the numeric variables), `crossprod()` and `D.T @ y` are computed from one scan of the cells and the core's design of the cells, with the same statements as R and the same result up to rounding. `design_matrix(..., compress=)` is `"auto"` (the default: designs with at least 8 numeric columns whose estimated number of distinct rows is at most 1% of the rows and at most 1e6; column sums are never compressed), `True` (`"always"`) or `False` (`"never"`); it is also the attribute `D.compress`, and `XtX._remote_compress.OPTIONS` holds R's `xtx.remote_compress_ratio` and `xtx.remote_compress_max`. R only for now: row selection and scaling of a remote design, the QR, groupings, storing columns in tables (`col_compute(table = TRUE)`), comparisons and summaries of columns, and `with_data()`.

## Promises

1. **Exact.** `np.asarray(D)` is identical, bit for bit, to `formulaic.model_matrix(formula, data).rhs`, and `D.to_formulaic()` is the same `ModelMatrix`, with the same column names and dtypes, for pandas and polars data, any contrasts, and stateful transforms such as `poly()`, `center()` and `bs()`.
2. **New data.** `D.with_data(new)` uses the levels, contrasts and transform state of the original data.
3. **Algebra.** Products computed without the dense matrix agree with numpy on the dense matrix up to floating point rounding, and are identical for a given number of threads, whatever the machine (the number of threads can change the last bits of a sum).

## Compared with the R package

The two packages share the C kernels, and give the same results bit for bit at one thread on the shared test cases (`r/inst/golden`). Python lacks what is built on R's model frame and its objects: arithmetic between designs (`D1 - D0`), `within()`, column selection (`D[, j]`), `with()` is `D.column(expr)` (an expression evaluated over every kept row, then selected by `D[i]`; R evaluates over the rows of `D[i, ]`), designs of fitted models, the compression of a fit by repeated rows (`xtx.dedup`; the grouping of identical rows is in the core, internal in both packages), and most of the out-of-core designs (Python has `X'X`, `X'y`, column sums and lazy columns of DuckDB tables, see above; not row selection or stored columns). Formulas follow formulaic, not `model.matrix()`, so the same formula need not give the same matrix. A grouping's key is given by its values, not by the name of a variable.

## Development

See [`CONTRIBUTING.md`](../CONTRIBUTING.md) at the root of the repository for the shared C core, `make sync` and the tests.

```bash
make py-install   # an editable install in python/.venv (with uv)
make py-test      # checks the core copies, then runs pytest
```
