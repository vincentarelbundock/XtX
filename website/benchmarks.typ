#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Benchmarks])
#metadata((title: "Benchmarks")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#title()

This page makes two comparisons, on data with 200,000 rows, on one thread:

- *Against base R, from the data frame.* Each time includes building the matrix: base R builds the dense matrix with `model.matrix()`, `xtx` builds the design matrix with `design_matrix()`, and each then computes the same result. This is the cost when the matrix is built to be used once, as when predicting on a new batch of data.
- *Against `collapse`, on prebuilt matrices.* The matrices are built once, before timing: `collapse` works on the dense matrix and `xtx` on the design matrix, and the times are those of the computation alone.

#calepin.chunk(echo: false, results: "hide")[
```r
library(ggplot2)
ms <- function(x) {
    x <- trimws(x)
    as.numeric(sub("[^0-9.]+$", "", x)) * c(ns = 1e-6, "\u00b5s" = 1e-3, us = 1e-3, ms = 1, s = 1e3, m = 6e4)[sub("^[0-9.]+", "", x)]
}
mb <- function(x) {
    x <- trimws(x)
    as.numeric(sub("[^0-9.]+$", "", x)) * c(B = 2^-20, KB = 2^-10, MB = 1, GB = 2^10)[sub("^[0-9.]+", "", x)]
}
starts <- c("From a data frame", "From a prebuilt design matrix")
models <- c("Numeric and factors", "Numeric only")
# The model with factors: each results file has base R then xtx, from a data
# frame, then (but for the construction) the same two from a prebuilt matrix
ops <- c(construction = "Build the matrix", matmul = "%*%", crossprod_w = "crossprod(D, w)",
         crossprod = "crossprod(D)", colsums = "colSums(w * D, group = )", quadratic = "quadratic_diagonal()")
fac <- do.call(rbind, lapply(names(ops), function(f) {
    r <- read.csv(file.path("benchmarks", "results", paste0(f, ".csv")), colClasses = "character")
    data.frame(operation = ops[[f]], ms = ms(r$median), MB = mb(r$mem_alloc),
               package = rep(c("Base R, dense matrix", "xtx, design matrix"), length.out = nrow(r)),
               start = rep(starts, each = 2)[seq_len(nrow(r))])
}))
fac$model <- models[1]
num <- read.csv(file.path("benchmarks", "results", "numeric.csv"))
if (is.null(num$MB)) num$MB <- NA_real_
num$model <- models[2]
all_res <- rbind(fac, num[names(fac)])
# One chart per starting point: models in rows, time and memory in columns.
# A panel whose saved results have no memory column says so (numeric.csv
# saved time only until numeric.R recorded memory too).
fmt <- function(x) vapply(x, function(v)
    if (is.na(v)) NA_character_ else if (v < 0.01) "<0.01"
    else format(signif(v, 3), big.mark = ",", scientific = FALSE, drop0trailing = TRUE, trim = TRUE), "")
bar_chart <- function(start) {
    res <- all_res[all_res$start == start, ]
    res$operation[res$operation == "Build the dense matrix"] <- "Build the matrix"
    long <- rbind(transform(res, measure = "Median time, ms", value = ms),
                  transform(res, measure = "Memory allocated, MB", value = MB))
    long$label <- fmt(long$value)
    long$operation <- factor(long$operation, rev(intersect(ops, long$operation)))
    long$model <- factor(long$model, models)
    long$measure <- factor(long$measure, c("Median time, ms", "Memory allocated, MB"))
    long$package <- factor(long$package, c("xtx, design matrix", "Base R, dense matrix"))
    none <- aggregate(value ~ model + measure, long, function(v) all(is.na(v)), na.action = na.pass)
    none <- none[none$value, ]
    p <- ggplot(long[!is.na(long$value), ], aes(value, operation, fill = package)) +
        labs(title = "From the data frame: building the matrix is part of every bar") +
        geom_col(position = position_dodge(width = 0.75), width = 0.7) +
        geom_text(aes(label = label), position = position_dodge(width = 0.75), hjust = -0.12, size = 3.4, colour = "grey30") +
        geom_blank(data = long, aes(y = operation)) +
        facet_grid(model ~ measure, scales = "free", space = "free_y", switch = "y") +
        scale_x_continuous(expand = expansion(mult = c(0, 0.3)), labels = scales::label_comma()) +
        scale_fill_manual(values = c("xtx, design matrix" = "#18756d", "Base R, dense matrix" = "#a9a9a9"),
                          breaks = c("Base R, dense matrix", "xtx, design matrix"),
                          labels = c("Base R: model.matrix(), then compute", "xtx: design_matrix(), then compute")) +
        labs(x = NULL, y = NULL, fill = NULL) +
        theme_minimal(base_size = 14) +
        theme(legend.position = "bottom", plot.title = element_text(size = 14, colour = "grey30"), plot.title.position = "plot",
              panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
              panel.spacing = unit(1.5, "lines"),
              strip.text = element_text(face = "bold", hjust = 0),
              strip.text.y.left = element_text(angle = 90, hjust = 0.5),
              strip.placement = "outside",
              axis.text.y = element_text(family = "mono", colour = "grey20"))
    if (nrow(none))
        p <- p + geom_text(data = transform(none, x = 0, y = 1), aes(x, y), inherit.aes = FALSE,
                           label = "Not recorded:\nthe saved results of\nthis benchmark have\ntime only",
                           hjust = 0, vjust = 0, size = 3.6, colour = "grey45", lineheight = 1)
    p
}
# Against collapse (collapse.R): time only, on prebuilt matrices, one
# panel per model
col <- read.csv(file.path("benchmarks", "results", "collapse.csv"))
collapse_chart <- function() {
    col$label <- fmt(col$ms)
    col$operation <- factor(col$operation, rev(unique(col$operation)))
    col$model <- factor(col$model, models)
    col$package <- factor(col$package, c("xtx, design matrix", "collapse, dense matrix"))
    ggplot(col, aes(ms, operation, fill = package)) +
        geom_col(position = position_dodge(width = 0.75), width = 0.7) +
        geom_text(aes(label = label), position = position_dodge(width = 0.75), hjust = -0.12, size = 3.4, colour = "grey30") +
        facet_wrap(~ model) +
        scale_x_continuous(expand = expansion(mult = c(0, 0.3)), labels = scales::label_comma()) +
        scale_fill_manual(values = c("xtx, design matrix" = "#18756d", "collapse, dense matrix" = "#d08c3d"),
                          breaks = c("collapse, dense matrix", "xtx, design matrix"),
                          labels = c("collapse on X, the prebuilt dense matrix", "xtx on D, the prebuilt design matrix")) +
        labs(title = "Prebuilt matrices: building them is not timed",
             x = "Median time, ms", y = NULL, fill = NULL) +
        theme_minimal(base_size = 14) +
        theme(legend.position = "bottom", plot.title = element_text(size = 14, colour = "grey30"), plot.title.position = "plot",
              panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
              panel.spacing = unit(1.5, "lines"),
              strip.text = element_text(face = "bold", hjust = 0),
              axis.text.y = element_text(family = "mono", colour = "grey20"))
}
```
]

= Models

- *Numeric and factors.* The model is `y ~ x * f1 + f2`, with a factor of 50 levels and one of 20. All but two of its 119 columns are factor dummies and their interactions with `x`, so each row has only a few non-zero entries, which `xtx` skips.
- *Numeric only.* The model has 118 numeric variables and an intercept: as many columns, but no zeros to skip.

= Against base R, from the data frame

Each bar times the whole expression, formula and data frame to result:

#calepin.setup(fenced-chunks: false)
```r
crossprod(model.matrix(f, d))    # base R: build the dense matrix, then compute
crossprod(design_matrix(f, d))   # xtx: build the design matrix, then compute
```
#calepin.setup(fenced-chunks: true)

The first row, "Build the matrix", times the first step alone: `model.matrix()` against `design_matrix()`. (For the numeric model, `xtx`'s bar is `as.matrix(design_matrix())`, the dense matrix itself.) Building the dense matrix is a large part of every base R bar below it. The two models are in rows, time and memory in columns; `xtx` is in green, base R in grey. Shorter bars are better.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 11,
  fig-device-height: 10,
  fig-alt-text: "Bar charts of the median time and the memory allocated by base R on the dense model matrix and by xtx on the design matrix, starting from a data frame, for six matrix operations, with the model with factors in the first row and the numeric model in the second.",
)[
```r
bar_chart("From a data frame")
```
]

= Against collapse

#link("https://sebkrantz.github.io/collapse/")[`collapse`] computes column and grouped statistics quickly in C, on a dense matrix. Here both matrices are built once, before timing, and each bar times the computation alone:

#calepin.setup(fenced-chunks: false)
```r
X <- model.matrix(f, d)          # built once, not timed
D <- design_matrix(f, d)         # built once, not timed

collapse::fmean(X, g)            # timed: collapse on the dense matrix
group_means(D, g)                # timed: xtx on the design matrix
```
#calepin.setup(fenced-chunks: true)

The chart times four statistics, with 1,000 groups and random weights, on the two models above. Shorter bars are better.

`xtx` is several times faster on the model with factors, because it skips the zeros of the dummy columns. On the numeric model there are no zeros to skip, and both read every value: `xtx` is faster on weighted column sums and slightly faster on grouped sums and means, and `collapse` is faster on plain column means.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 11,
  fig-device-height: 4.5,
  fig-alt-text: "Bar charts of the median time of column means, weighted column sums, grouped means and grouped weighted sums, computed by collapse on the prebuilt dense matrix and by xtx on the prebuilt design matrix, for the model with factors, where xtx is several times faster, and the numeric model, where the two are close.",
)[
```r
collapse_chart()
```
]

The `collapse` benchmark ran on:

#raw(read("/benchmarks/results/collapse_machine.txt"), block: true)

= Notes

- `as.matrix(design_matrix())` returns the same matrix as `model.matrix()`, bit for bit.
- The same code runs on a DuckDB table or on Parquet files: see #link("out-of-core.html")[Out-of-core data].
- Everything here runs on one thread. `xtx` can use several, with `options(xtx.threads = )`, for further speedups: see #link("recipes/algebra.html#threads")[Threads].

= Code

Each benchmark runs in a fresh R process on top of `setup.R`, shown first: 200,000 rows, the model with factors (`fo`), its prebuilt dense and design matrices (`X`, `DX`), and the checks for exact (`same()`) and approximate (`close()`) results. Everything runs on one thread, `xtx` and the BLAS. `setup.R` also sets `options(xtx.skip_na_copy = FALSE, xtx.dedup = FALSE)`, so that `xtx` builds the model frame exactly as `model.matrix()` does and computes every row. `run.R` saves the time and the memory allocated of each benchmark (`bench::mark()`'s `median` and `mem_alloc`, the memory allocated by R, which needs an R build with `capabilities("profmem")`) in CSV files that the charts above read. `make bench` runs them all; the scripts are read from #link("https://github.com/vincentarelbundock/xtx/tree/main/website/benchmarks")[`website/benchmarks`] when the site is built.

`setup.R`:

#bench-code("setup")

`construction.R`:

#bench-code("construction")

`matmul.R`:

#bench-code("matmul")

`crossprod_w.R`:

#bench-code("crossprod_w")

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

`run.R`:

#bench-code("run")
