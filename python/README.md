# XtX for Python

`XtX` computes with the model matrix of a formula without building it: `X'X`, predictions and their standard errors, sums by group, least squares. The results come directly from the factor codes and numeric columns. The data can be a data frame, Parquet files or a database table.

For local data, the dense matrix matches [formulaic](https://matthewwardrop.github.io/formulaic/)'s `model_matrix()` on column names, order and finite entries, including the sign of zero. NaNs and signed infinities are preserved. XtX uses float64 for interactions of narrow integers or `float32` columns, so those entries can differ.

Local sums, means and group indicator products share the same cancellation checks. Changing the thread count, calculation method or database can change rounding.

The gain comes from factors, and grows with the number of rows and of dummy columns. With a few numeric columns, or a few thousand rows, expect about the speed of NumPy on the dense matrix.

The kernels are C code shared with the [R package of the same name](https://vincentarelbundock.github.io/XtX).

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
XtX.options(threads=1)

d = pd.DataFrame({"x": [1.0, 2.0, 3.0], "group": ["a", "b", "a"]})
D = model_matrix("~ x + group", d, materializer=XtX.FormulaicMaterializer)
beta = np.array([10.0, 2.0, -1.0])
D @ beta

new = pd.DataFrame({"x": [4.0, 5.0], "group": "a"})
D.model_spec.get_model_matrix(new) @ beta   # (a group other than "a" and "b" is an error)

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
estimate = J @ beta
se = np.sqrt(XtX.quadratic_diagonal(J, V))
J.mean() @ beta                  # the average comparison

keep = ["x", "group[T.b]"]
J[:, keep] @ beta[1:]            # columns, by name, position, slice or mask
```

## Repeated evaluations

Save the following function in a Python source file. XtX inspects the
function without calling it. Use straight-line array arithmetic and
return a dictionary of sums and products. Keep the optimizer loop outside.

```python
def least_squares(X, b, y):
    e = X @ b - y
    return dict(loss=np.sum(0.5 * e * e), gradient=X.T @ e)

y = np.array([5., 7., 10.])
step = XtX.design_prepare(least_squares, D, fixed={"y": y})
initial = step(b=np.zeros(D.p))
trial = step(b=beta, outputs="loss")
```

To reuse the same calculation across datasets, compile before supplying
data. The result of each binding accepts coefficients by name.

```python
plan = XtX.design_compile(least_squares, fixed=("y",))
first = plan.bind(D, fixed={"y": y})
second = plan.bind(D1, fixed={"y": y})
loss_change = second(b=beta, outputs="loss")["loss"] - first(b=beta, outputs="loss")["loss"]
```

When several functions share a local matrix, take one snapshot with
`owned = XtX.design_own(D, fixed={"y": y})`. Use `plan.bind(owned)` or
`XtX.design_prepare(least_squares, owned)`. Changes to the source array
leave the snapshot unchanged. To use fresh values, bind the source again.

For DuckDB, bind a remote design and supply the response column name
in `fixed`. Related reductions can share a query. Inspect the selected
calculation with `XtX.design_explain(first, outputs="loss")` without
querying the database. To sum gradients by cluster, supply a grouping
key in `by` when binding. Add `then` for a cross-product of those sums.

```python
def finish(gradient):
    return dict(meat=gradient.T @ gradient)

clustered = plan.bind(D, fixed={"y": y}, by=d["group"].to_numpy(), then=finish)
meat = clustered(b=beta)["meat"]
```

## Making a design

| You have | Use | Needs formulaic |
|---|---|---|
| A formula, and a data frame, Parquet files, or a table of DuckDB or [another database](https://vincentarelbundock.github.io/XtX/out-of-core.html#other-databases) | `model_matrix(..., materializer=XtX.FormulaicMaterializer)` | yes |
| A numeric matrix | `XtX.from_array(X)`, stored densely (a design is returned as it is) | no |
| Factor codes and numeric columns | `XtX.from_blocks(...)` | no |
| A design, and its data in batches | `XtX.from_batches(D, read, n_chunks=...)` | yes |

One grouping can supply several blocks. Here the first two columns
indicate group membership and the next two give a separate slope for
each group.

```python
g = XtX.design_groups(d, "group")
B = XtX.from_blocks([
    dict(names=["a", "b"], codes=g),
    dict(names=["a:x", "b:x"], codes=g, values=[d["x"]]),
], n=len(d))
B.T @ B
```

Pass `g` directly. Its `g.codes` count from 1, while `from_blocks()`
counts raw codes and column positions from 0. `XtX.column_stack([B, y])`
adds a numeric column while keeping the group codes. The
[guide](https://vincentarelbundock.github.io/XtX/python.html#columns-from-groups)
shows how to give one grouping different encodings.

For a local weighted sum, `XtX.design_statistic(D, "sum", by=g, weights=w)`
computes a checked dot product with `w` in each group. Writing `g.T @ (w * D)`
rounds each product first. For `"mean"`, supplying `weights=w` divides by the
group's sum of weights. Scaling the rows alone keeps the group size as divisor.

The data decide where the rows stay. Those of a DuckDB table, a query or Parquet files stay there, and the database computes the products:

```python
import duckdb

con = duckdb.connect()
con.execute("CREATE TABLE t AS SELECT * FROM d")
R = model_matrix("~ x + group", con.table("t"), materializer=XtX.FormulaicMaterializer)
R.crossprod()
```

## Documentation

- [Guide for Python](https://vincentarelbundock.github.io/XtX/python.html): designs, products, least squares, groups, databases and options.
- [Table of equivalents](https://vincentarelbundock.github.io/XtX/operations.html) between Python and R.
- [Out-of-core data](https://vincentarelbundock.github.io/XtX/out-of-core.html): which databases work, and what differs.
- [Reference](https://vincentarelbundock.github.io/XtX/reference/python/XtX.Design.html): every function and method.

## Development

See [`CONTRIBUTING.md`](../CONTRIBUTING.md) at the root of the repository for the shared C core, `make sync` and the tests.

```bash
make py-install   # an editable install in python/.venv (with uv)
make py-test      # checks the core copies, then runs pytest
```
