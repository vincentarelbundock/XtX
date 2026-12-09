#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [XtX: fast operations on design matrices in R and Python])
#metadata((title: "Introduction")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)


#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

Many statistical and machine learning tasks require users to build a "model matrix" $X$, with one column per term of a formula. For example, least squares coefficients need $X^top X$ and $X^top y$, predictions need $X beta$, their standard errors need the diagonal of $X V X^top$, and cluster-robust variances need sums of the rows of $X$ by cluster.

Building $X$ with `model.matrix()` can be very expensive in terms of CPU and memory because every factor becomes one dummy column per level, and every interaction a product of columns. The result is mostly zeros and repeated values, often many times larger than the data it came from.

`XtX` creates a design matrix as a "plan": a compact record of the factor codes, the numeric variables and the contrasts, with instructions for combining them into each column of $X$. Then, it uses that plan to compute the quantities of interest, such as cross-products, predictions, quadratic forms and sums by group, without ever forming $X$. It is an R package and a Python package, which share the same C kernels (see #link("operations.html#r-and-python")[R and Python]).

- *Fast.* On a typical model with factors, common tasks run about 1.7 to 22 times faster than in base R, and 3 to 5 times faster in Python than with formulaic's dense matrix; the dense matrix is never allocated. On purely numeric models, operations are about as fast as in base R or faster; in Python, NumPy is faster on simple products, up to twice as fast.
- *Exact.* `as.matrix()` produces a bit-for-bit copy of the matrix returned by `model.matrix()` in R, and `np.asarray()` of the one returned by formulaic's `model_matrix()` in Python.
- *In or out of core.* Design matrices can be built lazily from in-memory data frames or from out-of-core data stored in DuckDB or Parquet. The #link("operations.html#r-and-python")[comparison table] lists what each language does remotely.

The next figure shows timings for some common tasks, with the package defaults. Part of the gain on least squares comes from building the model frame without the copy of the data that `model.frame()` makes when no row is dropped; with missing values, the rows must be subset, and that part of the gain disappears (last task).

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 5.2,
  fig-alt-text: "Time and memory for five tasks, base R against XtX.",
)[
```r
source(file.path("benchmarks", "chart.R"))
s <- read.csv("benchmarks/results/summary.csv", check.names = FALSE)
long <- do.call(rbind, lapply(c("Base R", "XtX"), function(p) {
    parts <- do.call(rbind, strsplit(s[[p]], ",\\s*"))
    rbind(
        data.frame(task = s$Task, package = p, metric = "Time (ms)",
                   value = bench_ms(parts[, 1]), label = trimws(parts[, 1])),
        data.frame(task = s$Task, package = p, metric = "Memory (MB)",
                   value = bench_mb(parts[, 2]), label = trimws(parts[, 2])))
}))
# (memory is NA when the R build that ran the benchmarks does not record
# it: the panel is then left out)
long <- long[!is.na(long$value), ]
long$task <- sub(" \\(vs\\..*\\)$", "", long$task)
long$task <- factor(long$task, rev(unique(long$task)))
long$metric <- factor(long$metric, c("Time (ms)", "Memory (MB)"))
long$package <- factor(long$package, c("XtX", "Base R"))

ggplot(long, aes(value, task, fill = package)) +
    geom_col(position = position_dodge(width = 0.8), width = 0.75) +
    geom_text(aes(label = label), position = position_dodge(width = 0.8),
              hjust = -0.1, size = 3.5) +
    facet_wrap(~ metric, scales = "free_x") +
    scale_x_continuous(expand = expansion(mult = c(0, 0.25))) +
    scale_fill_manual(values = bench_colours) +
    guides(fill = guide_legend(reverse = TRUE)) +
    labs(x = NULL, y = NULL, fill = NULL) +
    bench_theme() +
    theme(legend.position = "bottom", axis.text.y = element_text(colour = "grey20"))
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 4,
  fig-alt-text: "Time for three tasks in Python: formulaic's dense matrix with NumPy, and XtX.",
)[
```r
source(file.path("benchmarks", "chart.R"))
source(file.path("benchmarks", "python_chart.R"))
py_task_chart(commands = FALSE)
```
]
  ]
]

The tasks run on one thread with 200,000 rows and 28 columns; the #link("performance.html")[Performance] page times each step, in R and in Python.

#calepin.chunk(echo: false, results: "hide")[
```r
set.seed(1)
n <- 1000
d <- data.frame(
    x = rnorm(n),
    f1 = factor(sample(letters[1:5], n, TRUE)),
    f2 = factor(sample(LETTERS[1:3], n, TRUE)))
d$y <- d$x + as.integer(d$f1) + rnorm(n)
cl <- sample(1:50, n, TRUE)
fit <- lm(y ~ x * f1 + f2, d)
beta <- coef(fit)
V <- vcov(fit)
e <- residuals(fit)
newdata <- d[1:5, ]
```
]

#calepin.chunk(echo: false, results: "hide")[
```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(1)
n = 1000
d = pd.DataFrame({"x": rng.normal(size=n), "f1": rng.choice(list("abcde"), n), "f2": rng.choice(list("ABC"), n)})
d["y"] = d.x + rng.normal(size=n)
cl = rng.integers(1, 51, n)
```
]

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
D <- design_matrix(y ~ x * f1 + f2, d)        # or "d.parquet", or a DuckDB table
X <- model.matrix(y ~ x * f1 + f2, d)         # the dense matrix, for comparison

XtX <- crossprod(D)                           # X'X
QR <- qr(D)                                   # least squares QR
yhat <- D %*% beta                            # predictions
se <- sqrt(quadratic_diagonal(D, V))          # diag(X V X'): standard errors
S <- design_statistic(e * D, "sum", by = cl)  # cluster sums for robust variances
D_new <- design_matrix(fit, newdata)          # a fitted model's columns on new data

c(matrix = identical(as.matrix(D), X),          # bit for bit
  crossprod = all.equal(crossprod(D), crossprod(X)))  # up to rounding
```
  ]

  #calepin.elements.tab("Python")[
```python
import XtX
from formulaic import model_matrix

D = XtX.design_matrix("y ~ x * f1 + f2", d)   # pandas or polars data, or "d.parquet"
X = model_matrix("y ~ x * f1 + f2", d).rhs    # the dense matrix, for comparison

XX = D.crossprod()                            # X'X
beta = np.linalg.solve(XX, D.T @ d.y)         # least squares
yhat = D @ beta                               # predictions
V = np.linalg.inv(XX)
se = np.sqrt(XtX.quadratic_diagonal(D, V))    # diag(X V X'): standard errors
e = d.y.to_numpy() - yhat
S = XtX.design_statistic(D, "sum", by=cl, w=e)  # cluster sums for robust variances
D_new = D.with_data(d.iloc[:5])               # the same columns on new data

np.array_equal(np.asarray(D), X.to_numpy())   # bit for bit
np.allclose(D.crossprod(), X.T @ X)           # up to rounding
```
  ]
]

= Installation

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
#| eval: false
# install.packages("remotes")
remotes::install_github("vincentarelbundock/XtX/r")
```
  ]

  #calepin.elements.tab("Python")[
```bash
pip install "git+https://github.com/vincentarelbundock/XtX#subdirectory=python"
```

The package needs NumPy, SciPy (whose BLAS the kernels call), pandas and formulaic 1.x. Data frames can be pandas or polars.
  ]
]

= Guarantees

#table(
  columns: (auto, 1fr),
  align: (left, left),
  [*Exact*], [Model matrices pass `identical(a, b, num.eq = FALSE, single.NA = FALSE, attrib.as.set = FALSE)` against `model.matrix()`: same bits (signed zeros and `NA`/`NaN` payloads included), attributes in the same order, and the same warnings and errors, for any number of threads (the dense fill does not depend on it). In Python, `np.asarray(D)` has the same bits and column names as formulaic's `model_matrix()`, and `D.to_formulaic()` is the same `ModelMatrix`, with the same dtypes and model spec.],
  [*New~data*], [A design built from a fitted model uses the same columns, factor coding, and transformations that the model uses for prediction. In Python, `D.with_data()` uses the levels, contrasts and transform state (`poly()`, `center()`, `bs()`) of the training data.],
  [*Algebra*], [Products and sums computed without the dense matrix agree with the dense computation up to floating point rounding, with `NA` and `NaN` in the same places.],
  [*Sparse*], [In R, sparse model matrices hold the same non-zero values as the dense ones, bit for bit. In Python, `D.to_formulaic("sparse")` builds the sparse matrix one column at a time, without the dense one.],
)

The test suites check these on hundreds of random formulas and data sets, in both languages.

= Setup

The benchmarks on this page ran on:

#raw(read("/benchmarks/results/page_machine.txt"), block: true)
