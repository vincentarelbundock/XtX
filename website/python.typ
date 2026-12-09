#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Python])
#metadata((title: "Python")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#title()

`xtx` is also a Python package. It builds design matrices from #link("https://matthewwardrop.github.io/formulaic/")[formulaic] formulas, and computes the same products as the R package, with the same C kernels: the core in `c/` of the #link("https://github.com/vincentarelbundock/xtx")[repository] is compiled into both packages. For a given number of threads the two split the work the same way.

= Installation

```bash
pip install "git+https://github.com/vincentarelbundock/xtx#subdirectory=python"
```

The package needs NumPy, SciPy (whose BLAS the kernels call), pandas and formulaic 1.x. Data frames can be pandas or polars.

= Example

#calepin.chunk(echo: false, results: "hide")[
```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=120)
```
]

```python
import numpy as np
import pandas as pd
import xtx
from formulaic import model_matrix

rng = np.random.default_rng(1)
n = 1000
d = pd.DataFrame({
    "x": rng.normal(size=n),
    "f1": rng.choice(list("abcde"), n),
    "f2": rng.choice(list("ABC"), n),
})
d["y"] = d.x + rng.normal(size=n)

D = xtx.design_matrix("y ~ x * f1 + f2", d)
D
```

The matrix is formulaic's, bit for bit, with the same column names. `D.to_formulaic()` returns it as formulaic's `ModelMatrix`, with the same dtypes and model spec (`output=` gives a NumPy array, a SciPy sparse matrix or, for polars data, a polars data frame):

```python
X = model_matrix("y ~ x * f1 + f2", d).rhs.to_numpy()
np.array_equal(np.asarray(D), X), D.columns[:4]
```

```python
D.to_formulaic().iloc[:3, :5]
```

Products are computed from the factor codes and numeric columns, without the matrix, and agree with numpy on the matrix up to rounding:

```python
y = d.y.to_numpy()
XtX = D.crossprod()                       # X'X
Xty = D.T @ y                             # X'y
beta = np.linalg.solve(XtX, Xty)          # least squares
yhat = D @ beta                           # predictions
V = np.linalg.inv(XtX)
se = np.sqrt(xtx.quadratic_diagonal(D, V))  # sqrt(diag(X V X'))
np.allclose(XtX, X.T @ X), np.allclose(se, np.sqrt(np.sum((X @ V) * X, axis=1)))
```

Sums by group, weighted or not, and the moments of a least squares problem in one pass:

```python
e = y - yhat
S = xtx.design_statistic(D, "sum", by=d.f2, w=e)   # sum of e * x by group
m = xtx.design_moments(D, y)                       # X'X, X'y, y'y, tss
S.iloc[:, :4], m["tss"]
```

New data are coded as the training data were: the same levels, contrasts and transform state (`poly()`, `center()`, `bs()`):

```python
new = pd.DataFrame({"x": [0.0, 1.0], "f1": "b", "f2": "C", "y": 0.0})
D.with_data(new) @ beta
```

= Interface

#table(
  columns: (auto, 1fr),
  [*Python*], [*Result*],
  [`xtx.design_matrix(formula, data)`], [A design; the response, if any, is ignored],
  [`xtx.design_matrix(D, newdata)`, `D.with_data(newdata)`], [The same design on new rows],
  [`xtx.design_matrix(X)`], [A dense numeric matrix, as a design],
  [`np.asarray(D)`, `D.to_numpy()`], [The dense matrix, identical to formulaic's],
  [`D.to_formulaic(output)`], [formulaic's `ModelMatrix`, as `model_matrix(..., output=output)` returns it: a pandas (default) or polars data frame, a NumPy array or a SciPy sparse matrix, with the same dtypes and `model_spec`],
  [`D @ B`, `A @ D`], [$X B$, $A X$],
  [`D.T @ Y`], [$X' Y$],
  [`D.crossprod(w)`], [$X' W X$],
  [`D.sum(weights=)`, `D.mean(weights=)`, `D.sum(axis=1)`], [Column sums and means, row sums],
  [`xtx.quadratic_diagonal(D, V)`], [$"diag"(X V X')$],
  [`xtx.design_moments(D, z, w)`], [$X' W X$, $X' W z$, $z' W z$ and the total sum of squares],
  [`xtx.design_statistic(D, stat, by, w)`], [Sums or means of the columns, overall or by group],
  [`xtx.design_finite(D)`], [Are all entries finite?],
  [`xtx.threads(n)`], [Get or set the number of threads (a count, 0 for all, or a fraction; half by default)],
)

= How it works

formulaic builds a model matrix in three steps: it evaluates each factor of the formula, decides which categorical factors lose a level so that the matrix is structurally full rank, and multiplies the encoded factors of each term column by column. `xtx` runs formulaic's own code for the first two steps and replaces the third. A numeric factor gives its encoded columns. A categorical factor gives integer codes and a small table: the encoded row of each level, obtained by running formulaic's encoder on the levels themselves, so that its entries are those formulaic puts in the matrix, whatever the contrasts. The C core receives this description, the same as the R package builds from R's model frame (see #link("architecture.html#shared-c-core")[Architecture]).

The dense matrix multiplies the factors of each term in the order formulaic does, which is why it is identical bit for bit. Designs with a value that is not finite, or so large that a product could overflow, go through blocks of the dense matrix, with numpy's results. A term formulaic scales by a constant is not described; such a design wraps formulaic's dense matrix.

= Differences with the R package

The Python package covers designs in memory and the products above. It has no remote designs (DuckDB, Parquet), no `qr()`, no sparse matrices, no columns or `with()`/`within()`, and no grouping objects (`design_statistic()` takes the group labels directly). Its reference is formulaic's `model_matrix()`, where the R package's is `stats::model.matrix()`: the two formula languages differ (column names, the default treatment of a numeric factor, `C()`), so the same formula need not give the same matrix in both languages.
