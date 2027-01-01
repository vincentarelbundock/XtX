#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Benchmark details])
#metadata((title: "Benchmark details")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code, bench-code-py

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#title()

#calepin.elements.callout(title: [#link("explorer/index.html")[Performance]])[
  Compare XtX with base R or NumPy by operation, design and number of columns.
  Include the time to build the model matrix or measure the algebra alone.
]

The usual way to compute anything from a regression model is to build the model matrix `X` from a formula and a data frame, then do some algebra on it. `XtX` replaces the first step: `design_matrix()` builds a design `D` that never materializes `X`, and the same algebra runs on `D`.

This page times one typical task on four kinds of data, from many factors to purely numeric, at three sizes, from 10,000 to 1,000,000 rows, in R against base R and in Python against formulaic and NumPy. Each time starts from the data frame, so it includes building the matrices.

#calepin.chunk(echo: false, results: "hide")[
```r
source(file.path("benchmarks", "chart.R"))
source(file.path("benchmarks", "python_chart.R"))
```
]

= A typical task

The task is written once and run on both sides. From a formula, a data frame `d` and new data `d_new`, it computes:

+ least squares coefficients,
+ cluster-robust standard errors,
+ predictions on the data,
+ predictions on the new data.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.setup(fenced-chunks: false)
```r
library(XtX)

# The algebra, shared: X and X_new are dense matrices or designs.
ols <- function(X, X_new, y, cl) {
    XtXi <- chol2inv(chol(crossprod(X)))
    b <- drop(XtXi %*% crossprod(X, y))
    fitted <- drop(X %*% b)
    S <- rowsum((y - fitted) * X, cl)            # scores summed by cluster
    V <- XtXi %*% crossprod(S) %*% XtXi          # cluster-robust variance (CR0)
    list(coef = b, se = sqrt(diag(V)), fitted = fitted,
         predicted = drop(X_new %*% b))
}

# The two sides differ only in the matrices.
# f[-2] is the right-hand side of the formula, for the new data.
ols_Base <- function(f, d, d_new) {
    ols(model.matrix(f, d), model.matrix(f[-2], d_new), d$y, d$cl)
}
ols_XtX <- function(f, d, d_new) {
    ols(design_matrix(f, d), design_matrix(f[-2], d_new), d$y, d$cl)
}

ols_Base(f, d, d_new)    # base R
ols_XtX(f, d, d_new)     # XtX
```
#calepin.setup(fenced-chunks: true)

Both sides run the same function, `ols()`. `ols_Base()` and `ols_XtX()` differ only in the matrices they give it, `model.matrix()` or `design_matrix()`. The rest is the same code: `crossprod()`, `%*%`, `y * X` and `rowsum()` are methods of the design.
  ]

  #calepin.elements.tab("Python")[
#calepin.setup(fenced-chunks: false)
```python
import numpy as np
from formulaic import model_matrix
from scipy.linalg import cho_factor, cho_solve

import XtX

# The algebra, shared: X and X_new are dense matrices or designs; `cp`
# computes X'X and `gsum` sums the rows of X, weighted, by cluster.
def ols(X, X_new, y, cl, cp, gsum):
    XtXi = cho_solve(cho_factor(cp(X)), np.eye(X.shape[1]))
    b = XtXi @ (X.T @ y)
    fitted = X @ b
    S = np.asarray(gsum(X, cl, y - fitted))     # scores summed by cluster
    V = XtXi @ (S.T @ S) @ XtXi                 # cluster-robust variance (CR0)
    return b, np.sqrt(np.diag(V)), fitted, X_new @ b


# The two sides differ only in the matrices, X'X and the sums by cluster.
def rhs(f):
    return "~ " + f.split("~", 1)[1]            # the right-hand side, for new data


def ols_Base(f, d, d_new):
    return ols(dense(f, d), dense(rhs(f), d_new), d.y.to_numpy(), d.cl.to_numpy(),
               crossprod_dense, gsum_dense)


def design(f, d):
    m = model_matrix(f, d, materializer=XtX.FormulaicMaterializer)
    return m.rhs if hasattr(m, "rhs") else m


def crossprod_XtX(D):
    return D.crossprod()


def rowsum_XtX(D, cl, w):                       # weighted sums of the rows by cluster
    return XtX.design_statistic(D, "sum", by=cl, weights=w)


def ols_XtX(f, d, d_new):
    return ols(design(f, d), design(rhs(f), d_new), d.y.to_numpy(), d.cl.to_numpy(),
               crossprod_XtX, rowsum_XtX)

ols_Base(f, d, d_new)    # formulaic + NumPy
ols_XtX(f, d, d_new)     # XtX
```
#calepin.setup(fenced-chunks: true)

Both sides run the same algebra, `ols()`; `ols_Base()` and `ols_XtX()` differ only in the matrices and two kernels, which use the same BLAS routines and algebra on both sides: `X'X` by `dsyrk` on the dense matrix (`crossprod_dense()`, one triangle, as `D.crossprod()`), and sums by cluster by adding rows into their groups (`gsum_dense()`, with `np.bincount`, as `design_statistic()`). `dense()` gets formulaic's matrix by its fastest route, its default pandas output converted with `.to_numpy()`; `output="numpy"` is slower.
  ]
]

= Data

Each data set has a numeric response `y`, 1,000 clusters `cl`, and new data drawn in the same way, with the same factor levels:

- *Many factors*: `y ~ x1 + f1 + f2 + f3 + f4 + f5`, with factors of 50, 20, 10, 10 and 5 levels: 92 columns, all but two of them dummies.
- *Mixed*: `y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2`, with factors of 10 and 5 levels: 28 columns, 22 of them dummies or their interactions with `x1`.
- *Few factors*: ten numeric variables and one factor of 5 levels: 15 columns.
- *Numeric only*: 27 numeric variables: 28 columns, no zeros to skip. This is the case least favourable to `XtX`.

Everything runs on one thread, `XtX` and the BLAS (OpenBLAS), and every result is checked against the other side.

= Results

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
Each line gives base R and `XtX` on a log scale, with the ratio on the right: the median time on the left, the memory allocated by R on the right. The times include building the two matrices, and garbage collection, since collecting the dense matrices is part of the cost of building them.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 11,
  fig-device-height: 7.5,
  fig-alt-text: "Dot plots of the median time and the memory allocated by the task, base R against XtX, for four kinds of data and three sizes.",
)[
```r
bench_workflow_chart(bench_workflow(), c("Base R", "XtX"),
                     c("Base R, model.matrix()", "XtX, design_matrix()"))
```
]

`XtX` is faster in every case, and the gain grows with the size and with the number of factors: about 2 to 5 times faster at 10,000 rows, 4 to 12 times at 100,000, and 6 to 15 times at 1,000,000, the most on many factors.

`XtX` allocates 5 to 10 times less memory at 10,000 rows and 11 to 47 times less from 100,000 rows on. At 1,000,000 rows, it allocates 50 to 170 MB, against 1.2 to 2.6 GB for base R, which holds `X`, `X_new` and the matrix of scores, `(y - fitted) * X`; `rowsum()` on a design adds the scores straight into their clusters.
  ]

  #calepin.elements.tab("Python")[
Each line gives the median time of formulaic with NumPy and of `XtX` on a log scale, with the ratio on the right. The times include building the two matrices. The memory allocated is not measured.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "65%",
  fig-device-width: 7.5,
  fig-device-height: 7.5,
  fig-alt-text: "Dot plots of the median time of the task in Python, formulaic and NumPy against XtX, for four kinds of data and three sizes.",
)[
```r
py_workflow_chart()
```
]

`XtX` is faster from 100,000 rows on: 1.4 to 4.3 times faster at 100,000 rows and 1.6 to 10 times at 1,000,000, the most on many factors. At 10,000 rows, it is about as fast on the data with few or many factors and 1.2 times slower on the mixed data, because building a design with factors has a fixed cost in Python, whatever the size; on the numeric data, it is about 1.1 times faster.
  ]
]

= Threads

This benchmark is in R only.

When the dense matrix is needed, `as.matrix(design_matrix())` builds it, bit for bit the same as `model.matrix()`. This benchmark times it on the mixed data with 200,000 rows, with one and with four threads (set with `options(xtx.threads = )`: an integer, `0` for all available threads, or a fraction of them; the default is half, or fewer in a container whose CPU limit is lower). On one thread, it is about 2.5 times faster than `model.matrix()` and allocates half the memory: the 45 MB of the matrix, with no copy of the data. Four threads are about 2 times faster than one. The memory column includes both the dense output and temporary allocations made while building it.

#bench("threads")

= Notes

- `as.matrix(design_matrix())` returns the same matrix as `model.matrix()`, bit for bit.
- The same code runs on a DuckDB table or on Parquet files: see #link("out-of-core.html")[Out-of-core data].
- Everything here runs on one thread. `XtX` can use several, with `options(xtx.threads = )`, which pays on larger data: see #link("#threads")[Threads].

The R benchmarks ran on this machine:

#raw(read("/benchmarks/results/page_machine.txt"), block: true)

The Python benchmarks ran on the same machine:

#raw(read("/benchmarks/results/python_machine.txt"), block: true)

= Code

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
Each benchmark runs in a fresh R process on top of `setup.R`, shown first. It puts `XtX` and the BLAS on one thread, sets `options(xtx.dedup = FALSE)` so that `XtX` computes every row rather than once per distinct row, and defines the checks for exact (`same()`) and approximate (`close()`) results. `datasets.R` defines the data, `workflow.R` times the task, and `threads.R` times building the dense matrix. `run.R` saves the results in CSV files that the charts above read; `make bench` runs them all. The scripts are read from #link("https://github.com/vincentarelbundock/XtX/tree/main/website/benchmarks")[`website/benchmarks`] when the site is built.

`setup.R`:

#bench-code("setup")

`datasets.R`, the four kinds of data, shared with the #link("recipes/least_squares.html#against-other-implementations")[least squares comparison]:

#bench-code("datasets")

`workflow.R`:

#bench-code("workflow")

`threads.R`:

#bench-code("threads")

`run.R`:

#bench-code("run")
  ]

  #calepin.elements.tab("Python")[
Each Python benchmark runs in a fresh process on top of `setup.py`, shown first. It defines the dense kernels (`crossprod_dense()` and `gsum_dense()`, with the BLAS kernels and algebra of `XtX`), `median_time()`, and a check that every result agrees with the dense computation. `XtX` and NumPy run on one thread (`XtX.options(threads=1)`, and `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` set by `run.py`). `run.py` saves the median times in CSV files that the charts above read; `make bench-py` runs them all. The scripts are in #link("https://github.com/vincentarelbundock/XtX/tree/main/website/benchmarks/python")[`website/benchmarks/python`].

#bench-code-py("setup")

#bench-code-py("workflow")

#bench-code-py("run")
  ]
]
