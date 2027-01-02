#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Python])
#metadata((title: "Python")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#title()

`XtX` computes with the model matrix $X$ of a formula without building it: $X^top X$, $X beta$, the standard errors of predictions, sums by group, least squares. The rows can be in a data frame, in Parquet files or in a database. This page is a complete tour of the Python package. The #link("r.html")[guide for R] does the same for that language, and a #link("operations.html")[table] puts the two side by side.

= Installation

```bash
#| eval: false
pip install formulaic "xtx @ git+https://github.com/vincentarelbundock/XtX#subdirectory=python"
```

The package needs NumPy and SciPy. #link("https://matthewwardrop.github.io/formulaic/")[formulaic], version 1.2.1 or later and below 2, reads the formulas, and installs pandas. Parquet files and DuckDB tables also need the duckdb package.

The examples use the wages of 2,000 workers in 100 firms:

```python
import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix

_ = XtX.options(threads=1)
rng = np.random.default_rng(1)
n = 2000
d = pd.DataFrame({
    "id": np.arange(n),
    "hours": rng.normal(38, 6, n).round(),
    "educ": rng.choice(["college", "graduate", "school"], n),
    "firm": rng.integers(1, 101, n),
    "w": rng.uniform(0.5, 2, n)})
noise = rng.normal(scale=3, size=n)
d["wage"] = 10 + 0.2 * d.hours + 5 * (d.educ == "graduate") + noise
```

= Making a design

Pass `materializer=XtX.FormulaicMaterializer` to formulaic's `model_matrix()`. The result is a design: a small object that holds the variables and the coding of the factors, and stands for $X$. The formula language, the options and the column names are those of formulaic.

```python
M = XtX.FormulaicMaterializer
m = model_matrix("wage ~ hours * educ", d, materializer=M)
D, y = m.rhs, np.ravel(m.lhs)
D
np.array_equal(np.asarray(D), model_matrix("wage ~ hours * educ", d).rhs)
```

A formula with a response gives the response in `m.lhs` and the design in `m.rhs`. A formula without one, such as `"~ hours * educ"`, gives the design itself. `m.lhs` has two dimensions, and `np.ravel()` makes it a vector.

The description of a design says `(structured)` when the products below use the codes of its factors, and `(dense)` when it holds the matrix. #link("terminology.html")[Terminology] explains the notation and the words of these pages.

`np.asarray(D)` builds the dense matrix, and `D.to_sparse()` the sparse one of SciPy. `D.to_formulaic()` gives the `ModelMatrix` of formulaic. The products below form none of these. `D.shape` and `D.columns` give the size and the column names.

*Weights and other variables.* formulaic leaves out the rows where a variable of the formula is missing. `D.column()` gives any variable of the data, or an expression, on the rows that remain. A missing weight stays missing.

```python
w = D.column("w")
len(w)
```

To use some of the rows only, select them in the data frame first.

*New data.* The `model_spec` of a design keeps its columns, the levels and contrasts of the factors, and the parameters of transformations such as `poly()` and `bs()`. It codes new data in the same way. As in R, a level that the first data do not have is an error, where formulaic warns and codes the row as the reference level:

```python
new = pd.DataFrame({"hours": [30, 40], "educ": ["school", "school"]})
D_new = D.model_spec.get_model_matrix(new)
np.asarray(D_new)
```

Rows with a missing value are left out of new data too, so there can be fewer predictions than rows. `get_model_matrix(new, na_action="ignore")` keeps every row: a missing number gives a prediction of `nan`, and a missing value of a factor is an error.

If the formula calls functions of your own, pass them again: `get_model_matrix(new, context={"f": f})`.

*Without a formula.* #link("reference/python/XtX.from_array.html")[`XtX.from_array(X)`] wraps a dense numeric matrix and returns an existing design unchanged. If you have group codes and numeric columns, #link("reference/python/XtX.from_blocks.html")[`XtX.from_blocks()`] can build a compact design. See #link("#columns-from-groups")[Columns from groups].

*Sharing data.* Formula designs store their own numeric columns. `from_array()` can borrow a column-major `float64` matrix, and `from_blocks()` can borrow contiguous `float64` vectors. Changes to borrowed values can affect later products. Leave the arrays unchanged during a calculation. To share a stable snapshot across prepared functions, use #link("reference/python/XtX.design_own.html")[`XtX.design_own()`].

== Data frames

formulaic reads data frames with #link("https://narwhals-dev.github.io/narwhals/")[Narwhals]. The data decide where the rows stay:

#table(
  columns: (1fr, 1fr),
  align: (left, left),
  [*Data*], [*Where the rows go*],
  [pandas, polars, pyarrow, Modin], [In memory, as they are],
  [A `LazyFrame` of polars, dask], [In memory, with only the columns of the formula],
  [DuckDB tables and queries, Parquet files], [They stay in DuckDB],
  [A connection to a database, with `materializer_params={"table": name}`], [They stay in the database],
  [Other lazy frames: PySpark, Ibis, SQLFrame], [In memory, if you pass `materializer_params={"collect": True}`, because they can be larger than memory],
)

With a lazy frame, name the other columns that `D.column()` will need in `materializer_params={"columns": ["w"]}`.

== Differences from formulaic

- Numeric variables are converted to float64 before they are multiplied in an interaction. formulaic multiplies them in their own types, so interactions of narrow integers or `float32` columns can differ.
- A few formulas are stored densely: a term multiplied by a constant (`2:hours`), `hashed()`, and factors with an encoder of their own, such as `i()` of pyfixest. So are variables with infinite or very large values. The results are the same, without the savings, and `D.structured` is false.

= Products

`@`, `.T` and the methods below work on a design as on the matrix. Local products check for rounding error and can recover small values lost to cancellation in a dense product. `weights` holds one number per row, and always goes by name.

#table(
  columns: (1fr, 1fr),
  align: (left, left),
  [*Call*], [*Result*],
  [`D @ b`], [$X b$, for one or two dimensions],
  [`D.T @ D`, `D.crossprod()`], [$X^top X$],
  [`D.T @ y`], [$X^top y$, for one or two dimensions],
  [`D.crossprod(weights=w)`], [$X^top W X$],
  [`D.T @ (w * y)`], [$X^top W y$],
  [`D.T @ Z`], [$X^top Z$, for two designs on the same rows],
  [`D[:, :2].crossprod(D[:, ["hours"]])`], [a block of $X^top X$, without the rest],
  [`D.crossprod(by=g)`], [$X^top X$ within each group, a $(G, p, p)$ array],
  [`D.sum()`, `D.mean()`], [sums and means of the columns, also with `weights=w`],
  [`D.sum(axis=1)`, `D.mean(axis=1)`], [sums and means of the rows],
  [`XtX.gram_diagonal(D, weights=w)`], [the diagonal of $X^top W X$],
  [`XtX.quadratic_diagonal(D, V)`], [the diagonal of $X V X^top$],
  [`XtX.design_finite(D)`], [whether every entry is finite],
)

With `by`, `groups` selects some of the groups by their position, and `max_size` limits the number of values of the result (default $10^8$).

= Least squares

#link("reference/python/XtX.qr.html")[`XtX.qr()`] gives the QR decomposition from $X^top X$, with the pivoting rule of R's `lm()`. The result has the attributes `rank` and `pivot` and the methods `coef()`, `fitted()`, `resid()`, `qty()`, `qy()`, `Q()`, `R()` and `solve()`.

```python
q = XtX.qr(D)
q.rank
beta = q.coef(y)
pd.Series(beta, index=D.columns).round(3)
```

A redundant column has the coefficient `nan`, and then all of `D @ beta` is `nan`: use `q.fitted(y)`, or `D @ np.nan_to_num(beta)`. `Q()` and `qty()` return the first `rank` columns or rows, and `pivot` counts from 0. For weighted least squares, scale the rows of both sides by the square root of the weights: `XtX.qr(np.sqrt(w) * D).coef(np.sqrt(w) * y)`.

When no column is redundant, `np.linalg.solve(D.crossprod(), D.T @ y)` gives the same coefficients. Prefer `qr()` when columns are nearly collinear. See #link("recipes.html#estimation")[Estimation] for weights, missing values and wide factors.

= Predictions and standard errors

The variance of the prediction $x_i^top beta$ is $x_i^top V x_i$, with $V$ the covariance matrix of the coefficients. #link("reference/python/XtX.quadratic_diagonal.html")[`XtX.quadratic_diagonal()`] computes it for every row:

```python
e = y - D @ beta
bread = np.linalg.inv(D.crossprod())
V = bread * (e @ e) / (D.n - D.p)
yhat = D_new @ beta
se = np.sqrt(XtX.quadratic_diagonal(D_new, V))
pd.DataFrame({"yhat": yhat, "se": se})
```

To change variables, make a design of the changed data. The difference of two designs is a design as well, so the effect of ten more hours for each worker and its standard error are:

```python
effect = D.model_spec.get_model_matrix(d.assign(hours=d.hours + 10)) - D
b = effect @ beta
se = np.sqrt(XtX.quadratic_diagonal(effect, V))
pd.DataFrame({"b": b, "se": se}).head(3)
```

See #link("recipes.html#average-effects")[Average effects] for the average over the rows.

= Sums by group

#link("reference/python/XtX.design_statistic.html")[`XtX.design_statistic()`] gives one number per column, or per group and column. The statistics are `"sum"`, `"mean"`, `"var"`, `"sd"`, `"min"`, `"max"`, `"nobs"` (values that are not missing) and `"varying"` (whether the column varies within groups). `by` names a variable of the data, or holds one value per row of the design. The result has the groups in `index`, the names in `columns` and the numbers in `values`:

```python
XtX.design_statistic(D, "mean", by="educ", weights=w)
```

The sums of the scores $e_i x_i$ by firm give the standard errors clustered by firm:

```python
scores = XtX.design_statistic(e * D, "sum", by="firm").values
np.sqrt(np.diag(bread @ (scores.T @ scores) @ bread)).round(4)
```

*Groupings.* #link("reference/python/XtX.design_groups.html")[`XtX.design_groups()`] sorts the rows into groups once, for several uses. It stands for the matrix with one indicator column per group:

```python
g = XtX.design_groups(D, "firm")
g
np.allclose(g.T @ D, XtX.design_statistic(D, "sum", by=g).values)
```

The key names one variable of the data or several, as `["firm", "educ"]`, or holds their values: an array, a Series, a data frame, or a list of arrays. In `by` and in a key, a name finds any variable of the data, in the formula or not, on the rows of the design. In a database, a name is a column of the table. A grouping has these operations:

#table(
  columns: (1fr, 1fr),
  align: (left, left),
  [*Call*], [*Result*],
  [`g.T @ D`, `g.T @ y`], [sums by group of a design or of columns],
  [`g.T @ (w * D)`], [weighted sums],
  [`g @ values`], [the value of its group for each row],
  [`g1.T @ g2`], [the number of rows of each pair of groups, sparse],
  [`g1.T @ (w * g2)`], [the sum of weights for each pair of groups, sparse],
  [`g.counts`], [the number of rows of each group],
  [`g.levels`, `g.codes`, `g.G`], [the groups, the number of the group of each row (from 1), how many groups],
)

By default, XtX sorts numeric keys by value and text with upper case before lower case. `design_groups()` keeps the category order of a categorical, while a categorical passed directly to `by` is sorted by value. Supply keys in the same row order as the design. Labeled indexes must agree.

Missing keys normally raise an error. To match new observations to an existing grouping, supply `levels=g.levels` to `design_groups()`. Missing and unknown keys then get code 0. Looking up group values gives `NaN` for those rows. Exclude them before computing group sums.

To subtract the means of the groups, write `y - g @ (g.T @ y / g.counts)`. See #link("recipes.html#fixed-effects")[Fixed effects].

== Columns from groups

Suppose the college group's slope for hours is the average of the graduate and school slopes. Each group has its own intercept. We can fit that model with one grouping and two encodings. The groups, in order, are college, graduate and school.

```python
edu = XtX.design_groups(d, "educ")
h = d["hours"].to_numpy()
edu.T @ np.column_stack([np.ones(n), h, h**2])
```

The same grouping that gave the counts and sums now supplies two indicators and a contrast. `positions` selects the indicators. `encoding` gives the multiplier of `h` in each group. Python counts positions and raw codes from 0. Pass the grouping itself as `codes=edu` because `edu.codes` counts from 1.

```python
B = XtX.from_blocks([
    dict(names=["intercept"]),
    dict(names=["graduate", "school"], codes=edu, positions=[1, 2]),
    dict(names=["hours:contrast"], codes=edu, values=[h], encoding=[[0], [1], [-1]]),
], n=n)
B = XtX.column_stack([B, d["hours"]])
```

Here is a check against ordinary columns. Signed weights subtract the contribution of workers below 38 hours from the cross-product. The QR fit gives every worker equal weight.

```python
grad = (d["educ"] == "graduate").to_numpy(dtype=float)
school = (d["educ"] == "school").to_numpy(dtype=float)
X = np.column_stack([np.ones(n), grad, school, h * (grad - school), h])
s = np.where(h < 38, -1.0, 1.0)
est = XtX.qr(B).coef(y)
np.testing.assert_array_equal(np.asarray(B), X)
np.testing.assert_allclose(B.T @ (s[:, None] * B), X.T @ (s[:, None] * X))
np.testing.assert_allclose(est, np.linalg.lstsq(X, y, rcond=None)[0])
pd.Series(est, index=B.columns).round(3)
```

= Rows, columns and scales

Each of these gives a design:

#table(
  columns: (1fr, 1fr),
  align: (left, left),
  [*Call*], [*Result*],
  [`D[i]`], [some rows, by position, slice or mask],
  [`D[:, j]`], [some columns, by position, name, slice or mask],
  [`D * w`, `D / w`, `-D`], [rows multiplied by a number, or by one number per row],
  [`D1 - D0`, `s1 * D1 + s0 * D0`], [the sum or difference of two designs with the same columns],
)

They have the operations of this page, with two exceptions. A selection of columns or a combination has no `column()`, `to_sparse()` or `to_formulaic()`, and its groupings are made from `D`. A scaled design has no `to_formulaic()`.

A selection always has two dimensions. Write `D[i][:, j]` for two arrays at once. A polars Series of weights goes on the right, `D * d["w"]`. Other weights go on either side. A combination holds at most two designs.

#link("reference/python/XtX.column_stack.html")[`XtX.column_stack([D, y])`] adds numeric columns to a local design while keeping its factor codes. Keep the original `model_spec` for new data. Use `np.column_stack([D, y])` for a dense matrix. #link("reference/python/XtX.design_sweep.html")[`XtX.design_sweep(D, stats)`] subtracts one number per column and also returns a dense matrix.

= In your own functions

`XtX.from_array()` lets one function serve every kind of input: it makes a design of an array, of a data frame of numbers or of a model matrix of formulaic, and returns a design as it is. This function gives the coefficients of least squares and their standard errors, clustered:

```python
def clustered(X, y, cluster):
    X, y = XtX.from_array(X), np.ravel(y)
    bread = np.linalg.inv(X.crossprod())
    beta = bread @ (X.T @ y)
    scores = XtX.design_statistic((y - X @ beta) * X, "sum", by=cluster).values
    return beta, np.sqrt(np.diag(bread @ (scores.T @ scores) @ bread))

X = model_matrix("~ hours * educ", d)   # a data frame
for x in [X.to_numpy(), X, D]:
    print(clustered(x, d["wage"], d["firm"])[1].round(4))
```

The three results are equal, and the last call uses the structure of the design. `cluster` can also be the name of a variable when `X` is a design made from a formula. As it inverts $X^top X$, the function needs independent columns.

= NumPy and SciPy

A design is a matrix for linear algebra, and not an array. `@`, `np.dot()`, `np.sum()` and `np.mean()` use the structure of the design, and SciPy takes it as a linear operator, as in `scipy.sparse.linalg.lsqr(D, y)`. Other NumPy functions that take a matrix, such as `np.linalg.svd(D)`, form the dense one. Elementwise work needs `np.asarray(D)`.

`D.sum()` gives one value per column, and `np.sum(D)` the sum of all entries. `np.matmul(D, b)` is an error: write `D @ b`.

= Several results at once

Ordinary operations compute the residuals and robust standard errors directly.

```python
e = y - D @ beta
meat = D.T @ ((e * e)[:, None] * D)
np.sqrt(np.diag(bread @ meat @ bread)).round(4)
```

For repeated calls, bind a function to data with `XtX.design_prepare()` or reuse a plan across datasets with `XtX.design_compile()`. See #link("fused-operations.html")[Fused operations].

#link("reference/python/XtX.design_reduce.html")[`XtX.design_reduce()`] calls a function on batches of rows and adds the results. Use it when the data arrive in pieces, or for a function that needs ordinary Python control flow. #link("reference/python/XtX.from_batches.html")[`XtX.from_batches()`] describes the pieces. Here `read(i)` returns piece `i`, counted from 0, and `D` gives the coding:

```python
s = XtX.from_batches(D, lambda i: d[500 * i:500 * (i + 1)], n_chunks=4)
z = XtX.design_reduce(
    s, lambda X, y: {"xtx": X.crossprod(), "xty": X.T @ y}, "wage")
np.allclose(np.linalg.solve(z["xtx"], z["xty"]), beta)
```

For iterative solvers on wide designs, #link("reference/python/XtX.gram_operator.html")[`XtX.gram_operator()`] multiplies $X^top W X$ by a vector without storing it: `A = XtX.gram_operator(D, weights=w)`, then `A.mult(v)`.

= Databases and Parquet files

Give a DuckDB table or the path of Parquet files in place of the data frame. The rows stay where they are, and DuckDB computes the products:

```python
import duckdb

con = duckdb.connect()
_ = con.execute("CREATE TABLE workers AS SELECT * FROM d")
R = model_matrix("~ hours * educ", con.table("workers"), materializer=M)
R
np.allclose(R.crossprod(), D.crossprod())
np.allclose(np.linalg.solve(R.crossprod(), R.T @ "wage"), beta)
```

A query works as a table does: `con.sql("SELECT * FROM workers WHERE hours > 30")`. For files, pass a path such as `"data/*.parquet"`, or a list of paths. For PostgreSQL, MySQL, SQLite and #link("out-of-core.html#other-databases")[others], pass the connection and `materializer_params={"table": "workers"}`.

Database rows have no order, so an array cannot be matched with them. Give the name of a column, a SQL expression, or a column of the design made by `D.column()`. A string that is a single name must be a column, so a misspelt name is an error:

```python
e = R.column("wage") - R @ beta
e
round((e ** 2).sum(), 3)
XtX.design_statistic(R, "mean", by="educ", weights="w")
```

Such a column is lazy: the database computes it when a sum, a product or its values are needed. Columns have arithmetic, comparisons, `np.log()`, `np.exp()`, `np.sqrt()`, `abs()`, `round()`, `np.maximum()`, `np.minimum()`, `XtX.where()`, `sum()`, `mean()`, `min()` and `max()`. In memory, `D.column("wage")` is an ordinary array, so that the same code runs on both.

#table(
  columns: (1fr, 1fr),
  align: (left, left),
  [*Call*], [*Result*],
  [`e.to_numpy()`], [the values, in the order in which the database sends them],
  [`e.to_frame(keep="id")`], [the values, with columns that identify the rows],
  [`R.filter(R.column("hours") > 40)`], [a design of the rows that satisfy a condition],
  [`R.column("w") * R`], [a design with scaled rows],
  [`XtX.design_statistic(e * R, "sum", by="firm")`], [the sums of the scores by firm, for clustered standard errors],
  [`XtX.column_stack([R, e])`], [columns side by side, with `Z.T @ Z`, `Z @ b` and `Z.sum(axis=0)`],
  [`XtX.design_groups(R, "firm")`], [a grouping by one column of the table],
)

Least squares with `qr()` stays in the database too. `coef()` and `qty()` return arrays, while `fitted()`, `resid()`, `qy()` and `Q()` return columns. Naming the response in `qr()` saves a query:

```python
q = XtX.qr(R, y="wage")
np.allclose(q.coef("wage"), beta)
q.resid("wage").to_frame(keep="id").head(3)
```

What differs from a data frame:

- SQL evaluates the formula: numeric columns, `C()`, interactions, arithmetic, `log()`, `exp()`, `sqrt()` and `abs()`. Other functions, such as `poly()`, and other contrasts are an error.
- The response must be numeric.
- Groups have the order that they have in memory. For a DuckDB `ENUM`, `design_groups(R, "e")` uses the order that the type declares, and `design_statistic(R, by="e")` sorts the values.
- These need a design in memory: rows by position, columns `D[:, j]`, `D1 - D0`, `D.T @ Z` of two designs, `crossprod(by=)`, `np.asarray(D)`, `gram_operator()`, `design_finite()`, and a grouping by several keys.
- A design codes new data in a data frame, not in a database.
- The table must #link("out-of-core.html#what-to-know-about-remote-rows")[stay the same] while the design is in use.

#calepin.chunk(echo: false, results: "hide")[
```python
con.close()
```
]

= Options

`XtX.options(threads=4)` sets an option and returns its previous value. `XtX.options()` shows them all, and `None` restores a default.

#table(
  columns: (auto, auto, 1fr),
  align: (left, left, left),
  [*Option*], [*Default*], [*Meaning*],
  [`threads`], [half of the threads], [The number of threads: a count, `0` for all, or a fraction. The default is lower in a container with a smaller CPU limit. #link("explorer/index.html")[Performance] compares one and four threads.],
  [`remote_compress_max`], [`1e6`], [The most distinct rows that `design_reduce(compress=True)` may have.],
)

= What the Python package does not have

- The design of a fitted model: keep the `model_spec` of the design that you fitted.
- In a database: predictions for new rows, terms that SQL cannot compute, and storing a column in a table.
- The options of R that turn off the structured kernels and the search for equal rows.
