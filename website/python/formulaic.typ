#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Formulas with formulaic])
#metadata((title: "formulaic")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#title()

In Python, designs are built from formulas by #link("https://matthewwardrop.github.io/formulaic/")[formulaic]. `XtX` adds an output to it: pass `materializer=XtX.FormulaicMaterializer` to formulaic's `model_matrix()`, and the result is a design of `XtX` instead of a dense matrix. The formula language, the options and the column names are those of formulaic.

Install formulaic, version 1.2.1 or later and below 2, with `XtX`. It installs pandas too:

```bash
#| eval: false
pip install formulaic "xtx @ git+https://github.com/vincentarelbundock/XtX#subdirectory=python"
```

= A first design

```python
import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix

rng = np.random.default_rng(1)
n = 1000
d = pd.DataFrame({
    "x": rng.normal(size=n),
    "f": rng.choice(["a", "b", "c"], n),
    "w": rng.uniform(0.5, 2, n)})
d["y"] = 1 + d["x"] + (d["f"] == "b") + rng.normal(size=n)

m = model_matrix("y ~ x * f", d, materializer=XtX.FormulaicMaterializer)
D = m.rhs
D
```

A formula with a response gives the response in `m.lhs` and the design in `m.rhs`. A formula without one, such as `"~ x * f"`, gives the design itself. The #link("../operations.html")[operations] of `XtX` then work without forming the dense matrix:

```python
beta = np.linalg.solve(D.crossprod(), D.T @ m.lhs)
pd.Series(beta[:, 0], index=D.columns).round(3)
```

The matrix is the one that formulaic builds, bit for bit:

```python
X = model_matrix("y ~ x * f", d).rhs
np.array_equal(np.asarray(D), X.to_numpy())
```

There is one deliberate exception. `XtX` converts numeric variables to float64 before it multiplies them in an interaction, and formulaic multiplies them in their own types. Interactions of narrow integers or `float32` columns can therefore differ.

= Response, weights and offsets

`m.lhs` is a matrix with one column, on the same rows as the design. For row arithmetic in `XtX.design_fuse()`, use `np.ravel(m.lhs)` to match the vector shape of `D @ b` when `b` is one-dimensional.

formulaic drops the rows where a variable of the formula is missing. For a variable that is not in the formula, `D.column()` gives the values on the rows that remain. Its argument is the name of a column, or an expression:

```python
gaps = d.copy()
gaps.loc[:4, "x"] = np.nan
gaps.loc[5:9, "y"] = np.nan

m = model_matrix("y ~ x + f", gaps, materializer=XtX.FormulaicMaterializer)
w = m.rhs.column("w")
Dw, yw = m.rhs, np.ravel(m.lhs)
with XtX.design_fuse() as z:
    z.output(xtwx=Dw.crossprod(weights=w), xtwy=Dw.T @ (w * yw))
len(gaps), m.rhs.n, len(w)
np.linalg.solve(z["xtwx"], z["xtwy"]).ravel().round(3)
```

A missing weight stays missing in the result of `D.column()`. To use some of the rows only, select them in the data frame first.

= New data

The `model_spec` of a design keeps its columns, factor levels, contrasts, and the parameters of transformations such as `poly()` and `bs()`. It codes new data in the same way, even when they lack some of the levels:

```python
new = pd.DataFrame({"x": [0.0, 1.0], "f": ["c", "c"]})
D_new = D.model_spec.get_model_matrix(new)
D_new.columns
D_new @ beta[:, 0]
```

If the formula calls functions of your own, pass them again: `D.model_spec.get_model_matrix(new, context={"my_function": my_function})`.

= DuckDB and Parquet

The materializer looks at the data to decide where the rows stay. A data frame gives a design in memory. A DuckDB table or query, or the path of Parquet files, gives a remote design: the rows stay in the database, which computes the products.

```python
import os, tempfile
import duckdb

con = duckdb.connect()
_ = con.register("frame", d)
_ = con.execute("CREATE TABLE d AS SELECT * FROM frame")
path = os.path.join(tempfile.mkdtemp(), "d.parquet")
_ = con.execute(f"COPY d TO '{path}' (FORMAT PARQUET)")

M = XtX.FormulaicMaterializer
table = model_matrix("y ~ x * f", con.table("d"), materializer=M)
files = model_matrix("y ~ x * f", path, materializer=M)
[np.allclose(np.linalg.solve(r.rhs.crossprod(), r.rhs.T @ r.lhs), beta) for r in (table, files)]
```

A query works in the same way as a table: `con.sql("SELECT * FROM d WHERE x > 0")`. You can also pass the connection itself, with the name of the table in `materializer_params={"table": "d"}`. A path can have wildcards, as in `"data/*.parquet"`, and a list of paths works too.

Remote designs differ from those in memory:

- SQL evaluates the formula, so it can use columns, `C()`, interactions, arithmetic, `log()`, `exp()`, `sqrt()` and `abs()`. Other functions raise an error.
- The response must be numeric.
- Rows with missing values are always dropped.
- New data must be in a data frame. New data in a database raise an error, for designs in memory as well.

A design of rows in a database codes new data in a data frame as the design in memory does:

```python
np.allclose(table.rhs.model_spec.get_model_matrix(new) @ beta[:, 0], D_new @ beta[:, 0])
```

See #link("../out-of-core.html")[Out-of-core data] for what remote designs can do.

= Other data frames

#link("https://narwhals-dev.github.io/narwhals/")[Narwhals], which formulaic uses, gives access to many kinds of data frames. This is what the materializer does with each:

#table(
  columns: (1fr, 1fr),
  align: (left, left),
  [*Data*], [*Where the rows go*],
  [pandas, polars, pyarrow, Modin], [In memory, as they are],
  [A `LazyFrame` of polars, dask], [In memory, with only the columns of the formula],
  [DuckDB tables and queries, Parquet files], [They stay in DuckDB],
  [A connection to another database, with `materializer_params={"table": name}`], [They stay in the database: see the #link("../out-of-core.html#other-databases")[list of databases]],
  [Other lazy frames: PySpark, Ibis, SQLFrame], [In memory, with only the columns of the formula, if you pass `materializer_params={"collect": True}`],
)

A frame wrapped by Narwhals is treated as the frame inside it. The last row of the table needs an argument because these data can be larger than memory.

To use other columns with `D.column()`, name them when you build the design from a lazy frame:

```python
import polars as pl

lazy = pl.DataFrame({k: d[k].to_numpy() for k in ("x", "w")}).lazy()
D_lazy = model_matrix("~ x", lazy, materializer=M, materializer_params={"columns": ["w"]})
D_lazy.crossprod(weights=D_lazy.column("w")).round(2)
```

= What is stored densely

The savings in memory and time come from storing factors as codes. A few formulas of formulaic do not fit that form: a term multiplied by a constant (`2:x`), `hashed()`, and factors with an encoder of their own, such as `i()` of pyfixest. They give the right matrix, stored densely. `D.structured` is then false. It is also false when a variable has values that are not finite, or very large.

```python
[model_matrix(f, d, materializer=M).structured for f in ("~ x * f", "~ x + 2:f")]
```

= Without a formula

Two functions build designs without formulaic or pandas:

```python
XtX.from_array(np.column_stack([np.ones(n), d["x"]]), names=["Intercept", "x"])

levels, codes = np.unique(d["f"].to_numpy(dtype=str), return_inverse=True)
XtX.from_blocks([
    {"names": ["Intercept"]},
    {"names": ["f[T.b]", "f[T.c]"], "positions": [1, 2], "codes": codes},
], n=n)
```

#link("../reference/python/XtX.from_array.html")[`XtX.from_array()`] stores the matrix that you give it. #link("../reference/python/XtX.from_blocks.html")[`XtX.from_blocks()`] takes the codes of factors and numeric columns, and keeps the savings of a design.

= From `design_matrix()`

Until version 0.0.5, the Python package had functions of its own for formulas. They were removed:

#table(
  columns: (1fr, 1fr),
  align: (left, left),
  [*Before*], [*Now*],
  [`XtX.design_matrix("~ x", d)`], [`model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)`],
  [`XtX.design_matrix(D, new)`], [`D.model_spec.get_model_matrix(new)`],
  [`XtX.design_matrix(X)`], [`XtX.from_array(X)`],
  [`XtX.design_matrix("~ x", con, table="d")`], [`model_matrix("~ x", con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"})`],
  [`XtX.design_matrix("~ x", read, n_chunks=10, prototype=d)`], [`XtX.from_batches(D, read, n_chunks=10)`, with `D` a design of `d`],
  [`XtX.design_matrices("y ~ x", d, weights="w")`], [`m = model_matrix("y ~ x", d, ...)`, then `m.lhs`, `m.rhs` and `m.rhs.column("w")`],
)

`design_matrix("y ~ x", d)` ignored the response. `model_matrix()` also drops the rows where `y` is missing.
