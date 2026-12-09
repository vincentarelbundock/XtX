#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Performance])
#metadata((title: "Performance")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code, bench-code-py

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#title()

`XtX` is fastest where a model matrix wastes the most: on factors, whose dummy columns are mostly zeros. It is also often faster on numeric data, but by less, and NumPy wins some simple products there. This page explains why, then times each operation and a few complete tasks against base R in R, and against NumPy and formulaic in Python.

Where the speed comes from:

- *Factor dummies.* A design with factors is mostly zeros and repeated dummy values. `XtX` keeps each factor as integer codes and works from small tables with one entry per level, so it never touches the zeros. NumPy and base R run dense matrix products over every zero.
- *A cheaper method for the quadratic form.* The usual code, `((X @ V) * X).sum(1)` in NumPy or `rowSums((X %*% V) * X)` in R, does a full matrix product. `XtX` does half the work by using only one triangle of `V`, which is symmetric. That isn't quite a fair comparison, because users could do the same through a triangular product (SciPy's in Python), and then NumPy would be a bit faster on purely numeric data.
- *Grouped sums.* `XtX` adds rows straight into their groups, instead of building the dense matrix and grouping it afterwards.
- *Building the design.* `XtX` stores factor codes and the numeric columns, not the full matrix, so it has much less to write.
- *Memory.* `XtX` never holds the full matrix. It rebuilds small blocks of rows when it needs them, which keeps memory low and, in R, allows data that doesn't fit in memory.
- *Repeated rows (R only).* When a combination of designs such as `D1 - D0` has few distinct rows, `XtX` computes each distinct row once and reuses the result.
- *No repeated missing-value checks (R only).* Base R scans the whole matrix for missing values before every product. `XtX` checks once, when it builds the design.

Where NumPy wins or ties: simple products such as `X b` and `X' w`, on purely numeric designs and on designs with few factor columns. NumPy multiplies a matrix it has already built, while `XtX` rebuilds blocks of it every time. `collapse` in R is also faster at column and grouped sums of a prebuilt matrix.

The benchmarks run on one thread, on data with 200,000 rows, five numeric variables and two factors. The tabs switch every section of the page between R and Python.

#calepin.setup(fenced-chunks: false)
#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
n <- 2e5
d <- data.frame(
    y = rnorm(n),
    x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n), x4 = rnorm(n), x5 = rnorm(n),
    f1 = factor(sample(sprintf("a%02d", 1:10), n, TRUE)),  # 10 levels
    f2 = factor(sample(letters[1:5], n, TRUE)))            # 5 levels
f <- y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2   # the model with factors: 28 columns
```
  ]

  #calepin.elements.tab("Python")[
```python
n = 200_000
d = pd.DataFrame({
    "y": rng.normal(size=n),
    **{f"x{k}": rng.normal(size=n) for k in range(1, 6)},
    "f1": pd.Categorical(rng.choice([f"a{i:02d}" for i in range(1, 11)], n)),  # 10 levels
    "f2": pd.Categorical(rng.choice(list("abcde"), n)),                          # 5 levels
})
f = "y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2"   # the model with factors: 28 columns, as in R
```
  ]
]
#calepin.setup(fenced-chunks: true)

Most of them time one step on its own:

- *Building the matrix*: `model.matrix()` against `design_matrix()`, from the formula and the data frame.
- *Operations on prebuilt matrices*: the dense model matrix `X` and the design matrix `D` are built before timing, and each bar times the operation alone. The cost of an operation from the data frame is the building time plus the operation time.

The first operation on a design scans its variables, once, to choose the kernels the operations use; the scan is one pass over each variable, a fraction of the operation that needs it, and a design that is never used in a product never pays for it. Operations can also keep other work in the design for the next call (grouped statistics keep a small map of the design's columns), and base R and `collapse` keep nothing between calls. So each `XtX` bar times the first call on a freshly built design, which is what one operation from the data costs, and its label gives the time of a repeated call on the same design in parentheses.

#calepin.setup(fenced-chunks: false)
```r
X <- model.matrix(f, d)          # timed on its own (first row of the base R chart)
D <- design_matrix(f, d)         # timed on its own (first row of the base R chart)

crossprod(X)                     # timed: base R on the dense matrix
crossprod(D)                     # timed: XtX on the design matrix
```
#calepin.setup(fenced-chunks: true)

In R, `XtX` is compared with base R; in Python, with NumPy on formulaic's dense matrix. *Operations* times each step on its own, and *Tasks* times whole tasks, from the data to the result. In R, `XtX` is also compared with #link("https://sebkrantz.github.io/collapse/")[`collapse`] on column and grouped statistics. In every chart, a label gives the commands that are timed: the other packages', then the one of `XtX`.

#calepin.chunk(echo: false, results: "hide")[
```r
source(file.path("benchmarks", "chart.R"))
ms <- bench_ms
models <- c("Numeric and factors", "Numeric only")
# The model with factors: each results file has base R, then XtX
ops <- c(construction = "model.matrix()", matmul = "%*%", crossprod_w = "crossprod(D, w)",
         crossprod = "crossprod(D)", colsums = 'design_statistic(w * D, "sum", by = g)', quadratic = "quadratic_diagonal()")
fac <- do.call(rbind, lapply(names(ops), function(f) {
    r <- read.csv(file.path("benchmarks", "results", paste0(f, ".csv")), colClasses = "character")
    # XtX: the first call on a fresh design, and its repeated time (none
    # for building the matrix)
    repeated <- if (is.null(r$repeated)) NA else ms(r$repeated)
    data.frame(model = models[1], operation = ops[[f]], ms = ms(r$median), repeated = repeated,
               package = c("Base R, dense matrix", "XtX, design matrix"))
}))
num <- read.csv(file.path("benchmarks", "results", "numeric.csv"))
num$model <- models[2]
num$repeated <- num$repeated_ms
# column means, both models (colmeans.R), placed after crossprod(D, w)
cm <- read.csv(file.path("benchmarks", "results", "colmeans.csv"))
cm$repeated <- cm$repeated_ms
base_res <- rbind(fac, num[names(fac)], cm[names(fac)])
base_ops <- c(ops[1:3], "colMeans(D)", ops[4:6])
base_res <- base_res[order(match(base_res$operation, base_ops)), ]
source(file.path("benchmarks", "python_chart.R"))
col_res <- read.csv(file.path("benchmarks", "results", "collapse.csv"))
col_res$repeated <- col_res$repeated_ms
# y-axis labels: the two commands of each row, the other package's, then XtX's
base_cmd <- c(
    "model.matrix()" = "X <- model.matrix(f, d)\nD <- design_matrix(f, d)",
    "%*%" = "X %*% b\nD %*% b",
    "crossprod(D, w)" = "crossprod(X, w)\ncrossprod(D, w)",
    "colMeans(D)" = "colMeans(X)\ncolMeans(D)",
    "crossprod(D)" = "crossprod(X)\ncrossprod(D)",
    'design_statistic(w * D, "sum", by = g)' = 'rowsum(w * X, g)\ndesign_statistic(w * D, "sum", by = g)',
    "quadratic_diagonal()" = "rowSums((X %*% V) * X)\nquadratic_diagonal(D, V)")
collapse_cmd <- c(
    "colMeans(D)" = "fmean(X, na.rm = FALSE)\ncolMeans(D)",
    "colSums(w * D)" = "fsum(X, w = w, na.rm = FALSE)\ncolSums(w * D)",
    'design_statistic(D, "mean", by = g)' = 'fmean(X, g, na.rm = FALSE)\ndesign_statistic(D, "mean", by = g)',
    'design_statistic(w * D, "sum", by = g)' = 'fsum(X, g, w, na.rm = FALSE)\ndesign_statistic(w * D, "sum", by = g)')
fmt <- bench_fmt
# One chart per comparison: one panel per model, median time; `commands` gives
# the label of each operation
time_chart <- function(res, other, colour, labels, commands) {
    stopifnot(res$operation %in% names(commands))
    res$label <- bench_time_label(res$ms, res$repeated)
    res$operation <- factor(res$operation, rev(unique(res$operation)))
    res$model <- factor(res$model, models)
    res$package <- factor(res$package, c("XtX, design matrix", other))
    ggplot(res, aes(ms, operation, fill = package)) +
        geom_col(position = position_dodge(width = 0.75), width = 0.7) +
        geom_text(aes(label = label), position = position_dodge(width = 0.75), hjust = -0.12, size = 3.4, colour = "grey30") +
        facet_wrap(~ model, scales = "free_x") +
        scale_x_continuous(expand = expansion(mult = c(0, 0.85)), labels = scales::label_comma()) +
        scale_y_discrete(labels = commands) +
        scale_fill_manual(values = setNames(c(bench_colours[["XtX"]], colour), c("XtX, design matrix", other)),
                          breaks = c(other, "XtX, design matrix"), labels = labels) +
        labs(x = "Median time, ms", y = NULL, fill = NULL) +
        bench_theme() +
        theme(legend.position = "bottom")
}
```
]

= Models

- *Numeric and factors.* The model is `y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2`, with a factor of 10 levels and one of 5: a typical applied regression, with several covariates, two factors and one interaction. Of its 28 columns, 6 are dense (the intercept and the five numeric variables) and 22 are factor dummies and their interactions with `x1`: at most 9 of the 28 entries of a row are non-zero, and `XtX` skips the others.
- *Numeric only.* The model has 27 numeric variables and an intercept: as many columns, but no zeros to skip.

= Operations

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
The first row times building the matrix; the other rows time each operation on the prebuilt matrices, for `XtX` its first call on a new design, with the time of a repeated call in parentheses. Each panel has its own scale. Shorter bars are better.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 11,
  fig-device-height: 6.2,
  fig-alt-text: "Bar charts of the median time of building the matrix, with model.matrix() and design_matrix(), and of six operations on the prebuilt matrices, base R on the dense model matrix against XtX on the design matrix, for the model with factors and the numeric model.",
)[
```r
time_chart(base_res, "Base R, dense matrix", "#a9a9a9",
           c("Base R on X, the dense model matrix", "XtX on D, the design matrix"), base_cmd)
```
]

On the model with factors, `XtX` is faster at every step, because it skips the zeros of the dummy columns. On a first call, which includes the scan of the variables, it is about 1.5 to 1.9 times faster on the products and the column means, 2.8 times on the grouped sums and 8 times on `quadratic_diagonal()`; on repeated calls, 1.7 to 3.1 times on the products, 3 times on the column means, 3.6 times on the grouped sums and 9.5 times on `quadratic_diagonal()`. Creating the design takes about a tenth of the time of `model.matrix()`: it never fills the dense matrix, and it builds the model frame without the copy of the data that `na.omit()` makes when no row has a missing value. The design does not hold the dense matrix, but building it with `as.matrix()` is also faster than `model.matrix()` (see #link("#threads")[Threads]).

On the numeric model there are no zeros to skip, and the scan reads five dense columns: about 3 ms, as long as a product. Creating the design takes about a tenth of the time of `model.matrix()`, mostly because it skips that copy. On a first call, which pays the scan, `XtX` is 1.4 to 1.8 times slower than base R on `%*%`, `crossprod(D, w)`, `crossprod(D)` and the column means, and about 2.5 times faster on the grouped sums and on `quadratic_diagonal()`, which takes a triangular matrix product (half the work of `X %*% V`). On repeated calls, it is about 1.8 times faster on `%*%`, 1.2 times on `crossprod(D, w)`, about as fast on `crossprod(D)`, 1.5 times faster on the column means, 3 times on `quadratic_diagonal()` and 5.6 times on the grouped sums. Built and used once, a design costs less than `model.matrix()` and the same operation on every row of the chart. On `%*%` and `crossprod(D, w)`, part of that difference is a check: by default, base R scans the whole matrix for missing values before every product (`options(matprod = "blas")` skips it), while `XtX` checks a design once, when it builds it. Products of dense blocks, in base R and in `XtX`, run on the BLAS of this machine, OpenBLAS on one thread. Base R's `colMeans()` adds in extended precision (`long double`), which is slow; `XtX` adds in double precision.
  ]

  #calepin.elements.tab("Python")[
The first row times building the matrix; the other rows time each operation on prebuilt matrices: `X`, formulaic's dense matrix as a NumPy array, and `D`, the design. For `XtX`, the bar is the first call on a new design, with the time of a repeated call in parentheses. Shorter bars are better.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 12,
  fig-device-height: 9,
  fig-alt-text: "Bar charts of the median time of building the matrix and of six operations on prebuilt matrices, NumPy on formulaic's dense matrix and XtX on the design matrix, for the model with factors and the numeric model.",
)[
```r
py_operations_chart()
```
]

On the model with factors, `XtX` builds the design about 1.8 times faster than formulaic builds its dense matrix. Against NumPy on the dense matrix, it is about even on `X' w`, somewhat faster on `X b` and `X'X`, twice as fast on the column means, and 5 to 7 times faster on the quadratic form and the grouped sums.

On the numeric model there are no zeros to skip. `XtX` evaluates the variables with formulaic's own code, so building the design takes as long as building the dense matrix. NumPy runs each product as one call to OpenBLAS on the whole matrix; `XtX` goes through blocks of rows, and is slower: by about 20 percent on the column means, 35 to 40 percent on `X b` and `X'X`, and twice as slow on `X' w`. It is faster on the quadratic form, by a factor of about 1.7, because a triangular matrix product does half the work of `X @ V`, and about 5 times faster on grouped sums than pandas.
  ]
]

= Tasks

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
The charts in #link("#operations")[Operations] time one step at a time. Here each task starts from the data frame or from a fitted model, so its time includes building the matrix, and the chart adds the memory allocated. The model is the one with factors. The fitted model and its plan are prepared before timing:

#calepin.setup(fenced-chunks: false)
```r
fit <- lm(f, d)
plan <- design_matrix(fit, output = "plan")  # the columns of the model, prepared once
```
#calepin.setup(fenced-chunks: true)

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 11,
  fig-device-height: 4.5,
  fig-alt-text: "Bar charts of the median time and of the memory allocated by five whole tasks, with base R and with XtX: predictions on new data, their standard errors, a sparse model matrix, and least squares coefficients without and with missing values. XtX is faster on all five.",
)[
```r
s <- read.csv(file.path("benchmarks", "results", "summary.csv"), check.names = FALSE)
task_cmd <- c(
    "Predictions on new data" = "predict(fit, d)\ndesign_matrix(plan, d) %*% coef(fit)",
    "Standard errors of predictions" = "predict(fit, d, se.fit = TRUE)$se.fit\nsqrt(quadratic_diagonal(design_matrix(plan, d), vcov(fit)))",
    "Sparse model matrix (vs. Matrix::sparse.model.matrix())" = 'Matrix::sparse.model.matrix(f, d)\nas(design_matrix(f, d), "CsparseMatrix")',
    "Least squares coefficients" = "X <- model.matrix(f, d); solve(crossprod(X), crossprod(X, d$y))\nqr.coef(qr(design_matrix(f, d)), d$y)",
    "Least squares coefficients, with missing values" = "mf <- model.frame(f, d); X <- model.matrix(terms(mf), mf); solve(...)\nD <- design_matrix(f, d); qr.coef(qr(D), with(D, y))")
stopifnot(identical(s$Task, names(task_cmd)))
# "135ms, 388MB": the median time and the memory
parts <- function(col) do.call(rbind, strsplit(s[[col]], ", "))
long <- do.call(rbind, lapply(c("Base R", "XtX"), function(pkg) {
    p <- parts(pkg)
    rbind(data.frame(task = s$Task, package = pkg, measure = "Median time, ms", value = bench_ms(p[, 1]), label = p[, 1]),
          data.frame(task = s$Task, package = pkg, measure = "Memory, MB", value = bench_mb(p[, 2]), label = p[, 2]))
}))
# (memory is NA when the R build that ran the benchmarks does not record
# it: the panel is then left out)
long <- long[!is.na(long$value), ]
long$task <- factor(long$task, rev(s$Task))
long$measure <- factor(long$measure, c("Median time, ms", "Memory, MB"))
long$package <- factor(long$package, c("XtX", "Base R"))
ggplot(long, aes(value, task, fill = package)) +
    geom_col(position = position_dodge(width = 0.75), width = 0.7) +
    geom_text(aes(label = label), position = position_dodge(width = 0.75), hjust = -0.12, size = 3.4, colour = "grey30") +
    facet_wrap(~ measure, scales = "free_x") +
    scale_x_continuous(expand = expansion(mult = c(0, 0.45)), labels = scales::label_comma()) +
    scale_y_discrete(labels = task_cmd) +
    scale_fill_manual(values = bench_colours, breaks = c("Base R", "XtX")) +
    labs(x = NULL, y = NULL, fill = NULL) +
    bench_theme() +
    theme(legend.position = "bottom")
```
]

From top to bottom: predictions on new data, their standard errors, a sparse model matrix, least squares coefficients, and least squares coefficients with 5% of the rows missing a value. `XtX` is about 22 times faster on predictions, 10 times on their standard errors, and 4 times on least squares; with missing values, the rows must be subset and the gain falls to 1.7 times. It builds the sparse matrix about 2.6 times faster than `Matrix::sparse.model.matrix()`. Both least squares computations solve the normal equations, as `qr()` of a design does (it also pivots and refines the solution); `lm()` would be slower, but it runs a Householder QR and computes much more.
  ]

  #calepin.elements.tab("Python")[
Each task starts from the data frame, so its time includes building the matrix. The model is the one with factors. formulaic's model spec and the design of the model, the Python equivalents of R's plan, are prepared before timing:

#calepin.setup(fenced-chunks: false)
```python
spec = model_matrix(f, d).rhs.model_spec  # formulaic: the columns of the model, prepared once
D = XtX.design_matrix(f, d)               # XtX: the same
```
#calepin.setup(fenced-chunks: true)

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 12,
  fig-device-height: 4.5,
  fig-alt-text: "Bar chart of the median time of three whole tasks in Python: predictions on new data, their standard errors and least squares coefficients, with formulaic's dense matrix and NumPy, and with XtX.",
)[
```r
py_task_chart()
```
]

From top to bottom: predictions on new data, their standard errors, and least squares coefficients. `XtX` is about 3 to 5 times faster than the dense matrix with NumPy. The memory allocated is not measured.
  ]
]

= collapse

These benchmarks are in R only.

#calepin.elements.callout(kind: "note", title: "Dense matrix or design")[
`collapse` runs on `X`, a dense matrix that must first be built with a call like `model.matrix()`; the times below leave that step out. `XtX` runs on the design `D` and never needs to materialize the dense matrix, which can save a lot of time and memory: see the `model.matrix()` row of the R chart in #link("#operations")[Operations].
]

#link("https://sebkrantz.github.io/collapse/")[`collapse`] computes column and grouped statistics quickly in C, on a dense matrix. The chart times four of them on the prebuilt matrices, with 1,000 groups and random weights; for `XtX`, the first call on a new design, with the time of a repeated call in parentheses. `collapse` runs with `na.rm = FALSE`: a design has no missing values to skip, and the default, `na.rm = TRUE`, checks every value, which makes its weighted sums about three times slower.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 11,
  fig-device-height: 4.5,
  fig-alt-text: "Bar charts of the median time of column means, weighted column sums, grouped means and grouped weighted sums, computed by collapse on the prebuilt dense matrix and by XtX on the prebuilt design matrix, for the model with factors and the numeric model; collapse is faster on both.",
)[
```r
time_chart(col_res, "collapse, dense matrix", "#a9a9a9",
           c("collapse on X, the dense model matrix", "XtX on D, the design matrix"), collapse_cmd)
```
]

On the model with factors, `XtX` is about as fast as `collapse` on a first call to the column sums and means, and 10 to 30 percent slower on a first grouped call, which also pays the scan of the variables; on repeated calls, it is about 1.6 times faster on the column sums and means and 20 to 45 percent faster on the grouped statistics, which reuse what `XtX` learned about the groups. On the numeric model, where there are no zeros to skip and the scan reads five dense columns, `collapse` is about 2 to 3 times faster on a first call; on repeated calls, it is about 25 percent faster on the column sums and means, and `XtX` about 20 percent faster on the grouped statistics.

= Threads

This benchmark is in R only.

This benchmark builds the dense matrix with one and with several threads (set with `options(xtx.threads = )`: an integer, `0` for all available threads, or a fraction of them; the default is half). The memory column includes both the dense output and temporary allocations made while building it. On this model, four threads are slower than one: the matrix takes 45 MB, and starting and coordinating the threads costs more than they save. Threads pay on larger matrices.

#bench("threads")

= Notes

- `as.matrix(design_matrix())` returns the same matrix as `model.matrix()`, bit for bit.
- The same code runs on a DuckDB table or on Parquet files: see #link("out-of-core.html")[Out-of-core data].
- Everything here runs on one thread. `XtX` can use several, with `options(xtx.threads = )`, which pays on larger data: see #link("#threads")[Threads].

The benchmarks ran on this machine, whose R build does not record the memory allocated:

#raw(read("/benchmarks/results/page_machine.txt"), block: true)

The threads benchmark ran on this one:

#raw(read("/benchmarks/results/machine.txt"), block: true)

The Python benchmarks ran on this one:

#raw(read("/benchmarks/results/python_machine.txt"), block: true)

= Code

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
Each benchmark runs in a fresh R process on top of `setup.R`, shown first: 200,000 rows, the model with factors (`fo`), its prebuilt dense and design matrices (`X`, `DX`), and the checks for exact (`same()`) and approximate (`close()`) results. Everything runs on one thread, `XtX` and the BLAS. `setup.R` also sets `options(xtx.dedup = FALSE)`, so that `XtX` computes every row rather than once per distinct row, and defines `first_call()`, which times an operation on a freshly built design (its first call) and then again on the same design (a repeated call). `run.R` saves the time and the memory allocated of each benchmark (`bench::mark()`'s `median` and `mem_alloc`, the memory allocated by R, which needs an R build with `capabilities("profmem")`) in CSV files that the charts above read (the charts show the time). `make bench` runs them all; the scripts are read from #link("https://github.com/vincentarelbundock/XtX/tree/main/website/benchmarks")[`website/benchmarks`] when the site is built.

`setup.R`:

#bench-code("setup")

`construction.R`:

#bench-code("construction")

`matmul.R`:

#bench-code("matmul")

`crossprod_w.R`:

#bench-code("crossprod_w")

`colmeans.R`:

#bench-code("colmeans")

`crossprod.R`:

#bench-code("crossprod")

`colsums.R`:

#bench-code("colsums")

`quadratic.R`:

#bench-code("quadratic")

`numeric.R`:

#bench-code("numeric")

`collapse.R`:

#bench-code("collapse")

`summary.R`:

#bench-code("summary")

`run.R`:

#bench-code("run")
  ]

  #calepin.elements.tab("Python")[
Each Python benchmark runs in a fresh process on top of `setup.py`, shown first: the same data and model, formulaic's dense matrix and the design prebuilt (`X`, `DX`), `first_call()`, which times an operation on a freshly built design and again on the same design, and a check that every result agrees with the dense computation. `XtX` and NumPy run on one thread (`XtX.threads(1)`, and `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` set by `run.py`). `run.py` saves the median times in CSV files that the charts above read; `make bench-py` runs them all. The scripts are in #link("https://github.com/vincentarelbundock/XtX/tree/main/website/benchmarks/python")[`website/benchmarks/python`].

#bench-code-py("setup")

#bench-code-py("operations")

#bench-code-py("summary")

#bench-code-py("run")
  ]
]
