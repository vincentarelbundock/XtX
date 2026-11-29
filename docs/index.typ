#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [xtx])
#metadata((title: "Introduction")) <website-metadata>

#import "/benchmarks/bench.typ": bench-table

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)


#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

The `xtx` package builds model matrices that are identical, bit for bit, to those returned by `stats::model.matrix()`, and computes products, sums and quadratic forms of them without forming the dense matrix. It is an extremely fast way to compute design matrices and compute standard `X'X`-style transformations, both in and out of memory.

- *In or out of memory.* The same calls run on data frames, DuckDB tables and Parquet files, with the same results in memory and in the database.
- *Speed.* Products, least squares inputs, predictions and robust variances are computed directly from the factor codes and numeric variables, without building the dense matrix.
- *Memory.* The design stores only the codes, the numeric variables and the contrast matrices, not the dense matrix.

Use `xtx` when the model matrix is only an intermediate input to something else. When the dense matrix itself is what you need, there is no step to skip. If you already have the dense matrix `X`, use it directly.

= Installation

```r
#| eval: false
# install.packages("remotes")
remotes::install_github("vincentarelbundock/xtx")
```

= Example

Build a design with an intercept, a numeric predictor, and a two-level factor. Multiplying it by a coefficient vector gives one linear prediction per row.

```r
library(xtx)

d <- data.frame(x = c(1, 2, 3), group = factor(c("a", "b", "a")))
D <- design_matrix(~ x + group, d)
beta <- c("(Intercept)" = 10, x = 2, groupb = -1)
drop(D %*% beta)
```

More examples: #link("recipes/algebra.html")[Algebra] (products, `crossprod()`, `qr()`, sparse matrices, new data), #link("recipes/prediction.html")[Prediction], #link("fit/lm_xtx.html")[Model fitting], #link("out-of-core.html")[Out-of-core data] (DuckDB and Parquet), and #link("recipes/package-developers.html")[Estimators] (building estimators from the primitives).

= Performance

The plot compares prediction time on new batches of rows for two numeric predictors and for a numeric predictor interacting with a 20-level factor. Both methods reuse the fitted model's terms, factor coding, and coefficients. Timing starts after one-time setup and includes multiplying by the coefficients. The package uses one thread.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 5,
  fig-alt-text: "Median prediction time by batch size for base R and design_matrix().",
)[
```r
library(ggplot2)
times <- read.csv("benchmarks/results/batch_timing.csv")
ggplot(times, aes(rows, ms, colour = method)) +
    geom_line(linewidth = 1) + geom_point(size = 2.5) +
    facet_wrap(~ model) +
    expand_limits(y = 0) +
    scale_x_continuous(labels = scales::label_comma()) +
    scale_colour_manual(values = c("model.matrix()" = "#ad481e", "design_matrix()" = "#18756d")) +
    labs(title = "Predicting on new batches of rows",
         x = "Rows per batch", y = "Median prediction time (ms)", colour = NULL) +
    theme_minimal(base_size = 14) + theme(legend.position = "bottom")
```
]

Time and memory for other tasks, on data with 200,000 rows and 119 columns, on one thread (`xtx` in green, base R in grey):

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 4.5,
  fig-alt-text: "Bar charts of the median time and the memory of five tasks for base R and xtx: predictions on new data, their standard errors, grouped weighted sums, a sparse model matrix and least squares coefficients. xtx is many times faster and uses far less memory on each.",
)[
```r
library(ggplot2)
s <- read.csv("benchmarks/results/summary.csv", check.names = FALSE)
num <- function(x, unit) {
    v <- as.numeric(sub("[^0-9.]+$", "", x)); u <- sub("^[0-9.]+", "", x)
    v * c(ms = 1, s = 1e3, MB = 1, GB = 1024, KB = 1 / 1024)[u]
}
parts <- function(col) do.call(rbind, strsplit(s[[col]], ", "))
long <- do.call(rbind, lapply(c("Base R", "xtx"), function(pkg) {
    p <- parts(pkg)
    rbind(data.frame(task = s$Task, package = pkg, measure = "Median time, ms", value = num(p[, 1]), label = p[, 1]),
          data.frame(task = s$Task, package = pkg, measure = "Memory, MB", value = num(p[, 2]), label = p[, 2]))
}))
long$task <- factor(sub(" \\(vs\\. .*\\)$", "", long$task), rev(unique(sub(" \\(vs\\. .*\\)$", "", s$Task))))
long$measure <- factor(long$measure, c("Median time, ms", "Memory, MB"))
long$package <- factor(long$package, c("xtx", "Base R"))
ggplot(long, aes(value, task, fill = package)) +
    geom_col(position = position_dodge(width = 0.75), width = 0.7) +
    geom_text(aes(label = label), position = position_dodge(width = 0.75), hjust = -0.12, size = 3.6, colour = "grey30") +
    facet_wrap(~ measure, scales = "free_x") +
    scale_x_continuous(expand = expansion(mult = c(0, 0.35)), labels = scales::label_comma()) +
    scale_fill_manual(values = c("xtx" = "#18756d", "Base R" = "#a9a9a9"), breaks = c("Base R", "xtx")) +
    labs(x = NULL, y = NULL, fill = NULL) +
    theme_minimal(base_size = 14) +
    theme(legend.position = "none",
          panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
          panel.spacing = unit(2, "lines"), strip.text = element_text(face = "bold", hjust = 0))
```
]

Base R uses `lm()`, `predict()`, `Matrix::sparse.model.matrix()` and `rowsum()` on the dense model matrix.

When you need the dense matrix, `as.matrix()` returns the identical matrix. The #link("benchmarks.html")[Benchmarks] page and the #link("fit/fixed_effects.html")[fixed effects benchmark] give the details.

= Guarantees

#table(
  columns: (auto, 1fr),
  align: (left, left),
  [*Exact*], [Model matrices pass `identical(a, b, num.eq = FALSE, single.NA = FALSE, attrib.as.set = FALSE)` against `model.matrix()`: same bits (signed zeros and `NA`/`NaN` payloads included), attributes in the same order, and the same warnings and errors, for any number of threads.],
  [*New data*], [A design built from a fitted model uses the same columns, factor coding, and transformations that the model uses for prediction.],
  [*Algebra*], [Products and sums computed without the dense matrix agree with the dense computation up to floating point rounding, with `NA` and `NaN` in the same places.],
  [*Sparse*], [Sparse model matrices hold the same non-zero values as the dense ones, bit for bit.],
)

The test suite checks these on hundreds of random formulas and data sets.

= Model fitting

The companion package `xtx.fit` (#link("https://github.com/vincentarelbundock/xtx.fit")[GitHub]) fits linear and generalized linear models on these designs, with or without absorbed fixed effects, in memory or in DuckDB. `lm_xtx()` and `glm_xtx()` give the results of `lm()`, `glm()` and `fixest` without the dense model matrix. It is built on the exported functions of `xtx`. Install it with `remotes::install_github("vincentarelbundock/xtx.fit")`.

= Setup

The benchmarks on this site ran on:

#raw(read("/benchmarks/results/machine.txt"), block: true)
