# XtX for Python

`XtX` builds model matrices from formulas that are identical, bit for bit, to those returned by [formulaic](https://matthewwardrop.github.io/formulaic/)'s `model_matrix()`. Its main benefit comes when the dense model matrix is only an intermediate input to something else: least squares needs `X'X` and `X'y`, predictions multiply it by coefficients, their standard errors need a quadratic form, and robust variances need sums of its rows by group. `XtX` computes these results directly from the factor codes and numeric columns, without forming the dense matrix, often an order of magnitude faster.

One difference is deliberate: `XtX` computes in float64, and converts numeric variables to float64 before it multiplies them in an interaction. formulaic multiplies in the variables' own dtypes, so `a:b` can differ for narrow integer (`int8`, `uint8`, `int16`) or `float32` columns: `int8` 100 times 100 is 10000 in `XtX` and 16 (wrapped around) in formulaic. Every conversion (`D.to_formulaic()`, `D.to_sparse()`), product, subset and design of new data uses the float64 values.

The kernels are the C core of the [R package of the same name](https://vincentarelbundock.github.io/XtX), shared by both: the same work splitting, so the same results for a given number of threads.

## Installation

```bash
pip install formulaic "xtx @ git+https://github.com/vincentarelbundock/XtX#subdirectory=python"
pip install "duckdb>=2"   # optional: designs of rows that stay in a DuckDB table
```

The core needs only NumPy and SciPy: designs from `XtX.from_blocks()` or
`XtX.from_array()`, and all their operations. Formulas, data frames and DuckDB
designs need formulaic (1.2.1 or later, below 2), which installs pandas. Without
formulas, leave out `formulaic`. Packages that depend on `XtX` with formulas can
require `xtx[formula]`, which sets the versions.

## Example

```python
import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix

d = pd.DataFrame({"x": [1.0, 2.0, 3.0], "group": ["a", "b", "a"]})
D = model_matrix("~ x + group", d, materializer=XtX.FormulaicMaterializer)
beta = np.array([10.0, 2.0, -1.0])
D @ beta

new = pd.DataFrame({"x": [4.0, 5.0], "group": "a"})
D.model_spec.get_model_matrix(new) @ beta

np.array_equal(np.asarray(D), model_matrix("~ x + group", d).to_numpy())

D.to_sparse()   # a SciPy CSC matrix, without forming the dense one
```

A comparison and its standard error, without forming either design:
`D1 - D0` is a combination whose rows are differences, so that the
quadratic form has its cross terms, and `J[:, keep]` selects columns.

```python
D1 = D.model_spec.get_model_matrix(d.assign(x=d.x + 1))
D0 = D.model_spec.get_model_matrix(d)
J = D1 - D0                      # rows of D1 minus rows of D0
V = np.diag([0.5, 0.1, 0.2])     # the covariance of beta
with XtX.design_fuse() as z:
    z.output(estimate=J @ beta, se=np.sqrt(XtX.quadratic_diagonal(J, V)))
estimate, se = z["estimate"], z["se"]
J.mean() @ beta                  # the average comparison

keep = ["x", "group[T.b]"]
J[:, keep] @ beta[1:]            # columns, by name, position, slice or mask
```

## Building a design

| You have | Use | Needs formulaic |
|---|---|---|
| A formula, and a data frame, Parquet files, or a table of DuckDB or [another database](https://vincentarelbundock.github.io/XtX/out-of-core.html#other-databases) | `XtX.FormulaicMaterializer` | yes |
| A numeric matrix | `XtX.from_array(X)`, stored densely | no |
| Factor codes and numeric columns | `XtX.from_blocks(...)` | no |
| A design, and its data in batches | `XtX.from_batches(D, read, n_chunks=...)` | yes |

Formulas go through formulaic's own functions, with its options. The
materializer looks at the data to choose where the rows stay:

```python
import duckdb

M = XtX.FormulaicMaterializer
m = model_matrix("x ~ group", d, materializer=M)       # in memory: pandas, polars, pyarrow, ...
m.lhs, m.rhs                                           # the response and the design
m.rhs.column("2 * x")                                  # other variables on the same rows: weights, offsets
m.rhs.model_spec.get_model_matrix(d)                   # the same design of new data

con = duckdb.connect()
con.execute("CREATE TABLE t AS SELECT * FROM d")
r = model_matrix("x ~ group", con.table("t"), materializer=M)  # in DuckDB
r.rhs.T @ r.lhs                                        # computed by the database
```

Queries (`con.sql("SELECT ...")`) and paths of Parquet files
(`"data/*.parquet"`) take the place of the table. Lazy frames of polars and dask
are loaded with only the columns of the formula, and those of databases such as
Spark too, with `materializer_params={"collect": True}`.
Designs of rows in a database (`XtX.RemoteDesign`) have fewer operations, and
their formulas only what SQL can compute. They can be applied to new data in
a data frame, and no design to new data in a database.

Until version 0.0.5, `XtX.design_matrix()` and `XtX.design_matrices()` built
designs. Replace `design_matrix(formula, data)` by `model_matrix()` as above,
`design_matrix(D, new)` by `D.model_spec.get_model_matrix(new)` and
`design_matrix(X)` by `from_array(X)`. A formula with a response now drops the
rows where the response is missing, as formulaic does.

## What is stored densely

All of formulaic's syntax gives formulaic's matrix. Three things are stored
densely, without the memory and speed of a design: terms multiplied by a
constant (`2:x`), `hashed()`, and factors with an encoder of their own.
`D.structured` is then false.

## Using a design in NumPy and SciPy code

A design is a matrix for linear algebra. `@`, `np.dot()`, `np.sum()` and
`np.mean()` use the factor codes, as does SciPy when it takes a design as a
linear operator (`scipy.sparse.linalg.lsqr(D, y)`). Other NumPy functions
that take a matrix, such as `np.linalg.svd(D)`, form the dense one.

It is not an array. Use `np.asarray(D)` for elementwise work (`np.exp()`,
comparisons), and note these differences:

- `D.sum()` and `D.mean()` give one value per column. `np.sum(D)` is the
  sum of all entries.
- Selections keep two dimensions: `D[0]` is `1 x p` and `D[:, 1]` is `n x 1`.
- `D * w` and `w * D` scale the rows, with `w` a vector or an `n x 1` column.
  With a pandas Series, write `D * w`: pandas handles `w * D` itself, and
  does not scale the design.
- `np.matmul(D, b)` is an error. Write `D @ b`.

## Results by group

`XtX.design_statistic(D, by=g)` returns a `GroupStatistics`: a matrix with one
row per group. `s.values` is the NumPy array, `s.columns` its column names,
`s.index` the group of each row and `s["x"]` one column. Without `by`, the
result is an array in the order of `D.columns`. The `levels` of
`XtX.design_groups()` are a dictionary of arrays, one per key variable. For
pandas tables:

```python
s = XtX.design_statistic(D, by=d["group"])
pd.DataFrame(s.values, columns=s.columns, index=s.index)
pd.DataFrame(XtX.design_groups(D, d["group"]).levels)
```

## Building a design from compact blocks

Formula frontends can pass their encoded columns directly to `XtX.from_blocks`.
It uses the same design builder as the Formulaic interface. Both reuse
components across terms and check kernel eligibility on first use.
For example, the following design has an intercept, a slope and two
level-specific slope adjustments. Level zero is the reference.

```python
import numpy as np
import XtX

slope = np.array([1., 2., 3., 4.])
codes = np.array([0, 1, 2, 1])
design = XtX.from_blocks([
    {"names": ["1"]},
    {"names": ["x"], "values": [slope]},
    {"names": ["b:x", "c:x"], "positions": [1, 2], "codes": codes, "values": [slope]},
], n=4)
design.crossprod()
```

Positions and codes are zero-based. For multiple numeric vectors the numeric
column varies fastest within each level. Supply a boolean `valid` mask instead
of `n` to select rows. The design's index records their original positions.
Repeated blocks can share input buffers. Leave the input arrays unchanged
while the design is in use. For prediction, apply the frontend's fitted
transformations to new data and pass the resulting blocks again.

## Documentation

- [Formulas with formulaic](https://vincentarelbundock.github.io/XtX/python/formulaic.html): responses, weights, new data, DuckDB and Parquet.
- [Operations](https://vincentarelbundock.github.io/XtX/operations.html): products, sums, rows, QR, groupings, columns and out-of-core designs, in R and Python.
- [Comparison with the R package](https://vincentarelbundock.github.io/XtX/operations.html#r-and-python): what each language has.
- [Out-of-core data](https://vincentarelbundock.github.io/XtX/out-of-core.html): DuckDB tables and Parquet files, with groupings by a column (`XtX.design_groups(D, "firm")`) reused across operations.
- [Python reference](https://vincentarelbundock.github.io/XtX/reference/python/XtX.Design.html): every function and method.

## Development

See [`CONTRIBUTING.md`](../CONTRIBUTING.md) at the root of the repository for the shared C core, `make sync` and the tests.

```bash
make py-install   # an editable install in python/.venv (with uv)
make py-test      # checks the core copies, then runs pytest
```
