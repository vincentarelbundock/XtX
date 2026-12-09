#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Benchmarks])
#metadata((title: "Benchmarks")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#title()

The benchmarks run on one thread, on data with 200,000 rows, a numeric variable and two factors:

#calepin.setup(fenced-chunks: false)
```r
n <- 2e5
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    f1 = factor(sample(sprintf("a%02d", 1:50), n, TRUE)),  # 50 levels
    f2 = factor(sample(letters[1:20], n, TRUE)))           # 20 levels
f <- y ~ x * f1 + f2      # the model with factors
fs <- y ~ x + f1 * f2     # the formula of the sparse matrix, with 1,001 columns
```
#calepin.setup(fenced-chunks: true)

Most of them time one step on its own:

- *Building the matrix*: `model.matrix()` against `design_matrix()`, from the formula and the data frame.
- *Operations on prebuilt matrices*: the dense model matrix `X` and the design matrix `D` are built before timing, and each bar times the operation alone. The cost of an operation from the data frame is the building time plus the operation time.

`design_matrix()` scans the variables of a design when it builds it (to choose the kernels the operations use), so that scan is part of the building time. An operation can still keep some work in the design for the next call (grouped statistics keep a small map of the design's columns), and base R and `collapse` keep nothing between calls. So each `xtx` bar times the first call on a freshly built design, which is what one operation from the data costs, and its label gives the time of a repeated call on the same design in parentheses.

#calepin.setup(fenced-chunks: false)
```r
X <- model.matrix(f, d)          # timed on its own (first row of the base R chart)
D <- design_matrix(f, d)         # timed on its own (first row of the base R chart)

crossprod(X)                     # timed: base R on the dense matrix
crossprod(D)                     # timed: xtx on the design matrix
```
#calepin.setup(fenced-chunks: true)

`xtx` is compared with base R, then with #link("https://sebkrantz.github.io/collapse/")[`collapse`]. A last chart times whole tasks, from the data to the result, with the memory they use. In every chart, a label gives the two commands that are timed: the other package's, then the one of `xtx`.

#calepin.chunk(echo: false, results: "hide")[
```r
source(file.path("benchmarks", "chart.R"))
ms <- bench_ms
models <- c("Numeric and factors", "Numeric only")
# The model with factors: each results file has base R, then xtx
ops <- c(construction = "model.matrix()", matmul = "%*%", crossprod_w = "crossprod(D, w)",
         crossprod = "crossprod(D)", colsums = 'design_statistic(w * D, "sum", by = g)', quadratic = "quadratic_diagonal()")
fac <- do.call(rbind, lapply(names(ops), function(f) {
    r <- read.csv(file.path("benchmarks", "results", paste0(f, ".csv")), colClasses = "character")
    # xtx: the first call on a fresh design, and its repeated time (none
    # for building the matrix)
    repeated <- if (is.null(r$repeated)) NA else ms(r$repeated)
    data.frame(model = models[1], operation = ops[[f]], ms = ms(r$median), repeated = repeated,
               package = c("Base R, dense matrix", "xtx, design matrix"))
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
col_res <- read.csv(file.path("benchmarks", "results", "collapse.csv"))
col_res$repeated <- col_res$repeated_ms
# y-axis labels: the two commands of each row, the other package's, then xtx's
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
    res$package <- factor(res$package, c("xtx, design matrix", other))
    ggplot(res, aes(ms, operation, fill = package)) +
        geom_col(position = position_dodge(width = 0.75), width = 0.7) +
        geom_text(aes(label = label), position = position_dodge(width = 0.75), hjust = -0.12, size = 3.4, colour = "grey30") +
        facet_wrap(~ model, scales = "free_x") +
        scale_x_continuous(expand = expansion(mult = c(0, 0.85)), labels = scales::label_comma()) +
        scale_y_discrete(labels = commands) +
        scale_fill_manual(values = setNames(c(bench_colours[["xtx"]], colour), c("xtx, design matrix", other)),
                          breaks = c(other, "xtx, design matrix"), labels = labels) +
        labs(x = "Median time, ms", y = NULL, fill = NULL) +
        bench_theme() +
        theme(legend.position = "bottom")
}
```
]

= Models

- *Numeric and factors.* The model is `y ~ x * f1 + f2`, with a factor of 50 levels and one of 20. All but two of its 119 columns are factor dummies and their interactions with `x`, so each row has only a few non-zero entries, which `xtx` skips.
- *Numeric only.* The model has 118 numeric variables and an intercept: as many columns, but no zeros to skip.

= Base R

The first row times building the matrix; the other rows time each operation on the prebuilt matrices, for `xtx` its first call on a new design, with the time of a repeated call in parentheses. Each panel has its own scale. Shorter bars are better.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 11,
  fig-device-height: 6.2,
  fig-alt-text: "Bar charts of the median time of building the matrix, with model.matrix() and design_matrix(), and of six operations on the prebuilt matrices, base R on the dense model matrix against xtx on the design matrix, for the model with factors and the numeric model.",
)[
```r
time_chart(base_res, "Base R, dense matrix", "#a9a9a9",
           c("Base R on X, the dense model matrix", "xtx on D, the design matrix"), base_cmd)
```
]

On the model with factors, `xtx` is faster at every step, because it skips the zeros of the dummy columns: by a factor of about 8 to 35 on the operations. Creating the design takes about a quarter of the time of `model.matrix()`, but the design does not hold the dense matrix: building that matrix, with `as.matrix()`, takes about as long as `model.matrix()` (see #link("#threads")[Threads]).

On the numeric model there are no zeros to skip. Creating the design, scan included, takes less than half the time of `model.matrix()`. `xtx` is about as fast as base R on `crossprod()`, somewhat faster on `quadratic_diagonal()`, and faster on the other operations. On `%*%` and `crossprod(D, w)`, part of that difference is a check: by default, base R scans the whole matrix for missing values before every product (`options(matprod = "blas")` skips it), while `xtx` checks a design once, when it builds it. Products of dense blocks, in base R and in `xtx`, run on the BLAS of this machine, OpenBLAS on one thread. Base R's `colMeans()` adds in extended precision (`long double`), which is slow; `xtx` adds in double precision.

= collapse

#calepin.elements.callout(kind: "note", title: "Dense matrix or design")[
`collapse` runs on `X`, a dense matrix that must first be built with a call like `model.matrix()`; the times below leave that step out. `xtx` runs on the design `D` and never needs to materialize the dense matrix, which can save a lot of time and memory: see the `model.matrix()` row of the chart above.
]

#link("https://sebkrantz.github.io/collapse/")[`collapse`] computes column and grouped statistics quickly in C, on a dense matrix. The chart times four of them on the prebuilt matrices, with 1,000 groups and random weights; for `xtx`, the first call on a new design, with the time of a repeated call in parentheses. `collapse` runs with `na.rm = FALSE`: a design has no missing values to skip, and the default, `na.rm = TRUE`, checks every value, which makes its weighted sums about three times slower.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 11,
  fig-device-height: 4.5,
  fig-alt-text: "Bar charts of the median time of column means, weighted column sums, grouped means and grouped weighted sums, computed by collapse on the prebuilt dense matrix and by xtx on the prebuilt design matrix, for the model with factors, where xtx is faster, and the numeric model, where collapse is faster.",
)[
```r
time_chart(col_res, "collapse, dense matrix", "#a9a9a9",
           c("collapse on X, the dense model matrix", "xtx on D, the design matrix"), collapse_cmd)
```
]

`xtx` is about 2 to 4.5 times faster on the model with factors, because it skips the zeros of the dummy columns. On the numeric model there are no zeros to skip and both read every value: `collapse` is faster on all four statistics, by about 5 to 25 percent.

= Whole tasks

The charts above time one step at a time. Here each task starts from the data frame or from a fitted model, so its time includes building the matrix, and the chart adds the memory allocated. The model is the one with factors; the sparse matrix is the one of `fs`, with 1,001 columns. The fitted model and its plan are prepared before timing:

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
  fig-alt-text: "Bar charts of the median time and of the memory allocated by four whole tasks, with base R and with xtx: predictions on new data, their standard errors, a sparse model matrix and least squares coefficients. xtx is many times faster and allocates many times less memory.",
)[
```r
s <- read.csv(file.path("benchmarks", "results", "summary.csv"), check.names = FALSE)
task_cmd <- c(
    "Predictions on new data" = "predict(fit, d)\ndesign_matrix(plan, d) %*% coef(fit)",
    "Standard errors of predictions" = "predict(fit, d, se.fit = TRUE)$se.fit\nsqrt(quadratic_diagonal(design_matrix(plan, d), vcov(fit)))",
    "Sparse model matrix (vs. Matrix::sparse.model.matrix())" = 'Matrix::sparse.model.matrix(fs, d)\nas(design_matrix(fs, d), "CsparseMatrix")',
    "Least squares coefficients" = "X <- model.matrix(f, d); solve(crossprod(X), crossprod(X, d$y))\nqr.coef(qr(design_matrix(f, d)), d$y)")
stopifnot(identical(s$Task, names(task_cmd)))
# "135ms, 388MB": the median time and the memory
parts <- function(col) do.call(rbind, strsplit(s[[col]], ", "))
long <- do.call(rbind, lapply(c("Base R", "xtx"), function(pkg) {
    p <- parts(pkg)
    rbind(data.frame(task = s$Task, package = pkg, measure = "Median time, ms", value = bench_ms(p[, 1]), label = p[, 1]),
          data.frame(task = s$Task, package = pkg, measure = "Memory, MB", value = bench_mb(p[, 2]), label = p[, 2]))
}))
# (memory is NA when the R build that ran the benchmarks does not record
# it: the panel is then left out)
long <- long[!is.na(long$value), ]
long$task <- factor(long$task, rev(s$Task))
long$measure <- factor(long$measure, c("Median time, ms", "Memory, MB"))
long$package <- factor(long$package, c("xtx", "Base R"))
ggplot(long, aes(value, task, fill = package)) +
    geom_col(position = position_dodge(width = 0.75), width = 0.7) +
    geom_text(aes(label = label), position = position_dodge(width = 0.75), hjust = -0.12, size = 3.4, colour = "grey30") +
    facet_wrap(~ measure, scales = "free_x") +
    scale_x_continuous(expand = expansion(mult = c(0, 0.45)), labels = scales::label_comma()) +
    scale_y_discrete(labels = task_cmd) +
    scale_fill_manual(values = bench_colours, breaks = c("Base R", "xtx")) +
    labs(x = NULL, y = NULL, fill = NULL) +
    bench_theme() +
    theme(legend.position = "bottom")
```
]

From top to bottom: predictions on new data, their standard errors, a sparse model matrix, and least squares coefficients. `xtx` is about 8 to 100 times faster. Both least squares computations solve the normal equations, as `qr()` of a design does (it also pivots and refines the solution); `lm()` would be slower, but it runs a Householder QR and computes much more.

= Threads

This benchmark builds the dense matrix with one and with several threads (set with `options(xtx.threads = )`: an integer, `0` for all available threads, or a fraction of them; the default is half). The memory column includes both the dense output and temporary allocations made while building it.

#bench("threads")

= Notes

- `as.matrix(design_matrix())` returns the same matrix as `model.matrix()`, bit for bit.
- The same code runs on a DuckDB table or on Parquet files: see #link("out-of-core.html")[Out-of-core data].
- Everything here runs on one thread. `xtx` can use several, with `options(xtx.threads = )`, for further speedups: see #link("#threads")[Threads].

The benchmarks ran on this machine, whose R build does not record the memory allocated:

#raw(read("/benchmarks/results/page_machine.txt"), block: true)

The threads benchmark ran on this one:

#raw(read("/benchmarks/results/machine.txt"), block: true)

= Code

Each benchmark runs in a fresh R process on top of `setup.R`, shown first: 200,000 rows, the model with factors (`fo`), its prebuilt dense and design matrices (`X`, `DX`), and the checks for exact (`same()`) and approximate (`close()`) results. Everything runs on one thread, `xtx` and the BLAS. `setup.R` also sets `options(xtx.skip_na_copy = FALSE, xtx.dedup = FALSE)`, so that `xtx` builds the model frame exactly as `model.matrix()` does and computes every row, and defines `first_call()`, which times an operation on a freshly built design (its first call) and then again on the same design (a repeated call). `run.R` saves the time and the memory allocated of each benchmark (`bench::mark()`'s `median` and `mem_alloc`, the memory allocated by R, which needs an R build with `capabilities("profmem")`) in CSV files that the charts above read (the charts show the time). `make bench` runs them all; the scripts are read from #link("https://github.com/vincentarelbundock/xtx/tree/main/website/benchmarks")[`website/benchmarks`] when the site is built.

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
