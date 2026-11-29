#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Benchmarks])
#metadata((title: "Benchmarks")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#title()

This page times six common operations twice: once with base R, which builds the full matrix first, and once with `xtx`, which works from the design matrix instead. The data have 200,000 rows, the model matrix has 119 columns, and everything runs on one thread. There are two models: one with factors, one with numeric variables only.

Every operation starts from the formula and the data frame: the matrix is built and then used once, as when predicting on a new batch of data. For the model with factors, the chart also times predictions on new data, their standard errors and leverage from a fitted `lm()`, against the same quantities computed on the design matrix. The two models are in rows, time and memory in columns; `xtx` is in green, base R in grey. Shorter bars are better.

#calepin.elements.callout(kind: "tip", title: [Model fits])[
The benchmarks of model fitting, against base R and other packages, have their own pages: #link("fit/lm_xtx.html#benchmark")[linear models] (`lm_xtx()`, with #link("fit/lm_xtx.html#least-squares")[least squares] on designs from 5 to 100 columns), #link("fit/glm_xtx.html#benchmark")[generalized linear models] (`glm_xtx()`) and #link("fit/fixed_effects.html#benchmark")[fixed effects].
]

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
# Model fits and what follows them, from a data frame: base R (first row of
# each file) against xtx and xtx.fit (last row); leverage.csv has a middle
# row, base R's formula on the prebuilt matrix, left out here
fits <- c(predict = "predict(fit, newdata)",
          predict_se = "predict(, se.fit = TRUE)", leverage = "hatvalues()")
fac <- rbind(fac, do.call(rbind, lapply(names(fits), function(f) {
    r <- read.csv(file.path("benchmarks", "results", paste0(f, ".csv")), colClasses = "character")
    # (lm.csv and glm.csv have other fitters and a second model, ten numeric
    # predictors: base R and xtx.fit on the model with factors here)
    if (!is.null(r$model))
        r <- r[r$model == r$model[1L] & r$expression %in% c("lm()", "lm_xtx()", "glm()", "glm_xtx()"), ]
    k <- c(1, nrow(r))
    data.frame(operation = fits[[f]], ms = ms(r$median[k]), MB = mb(r$mem_alloc[k]),
               package = c("Base R, dense matrix", "xtx, design matrix"), start = starts[1])
})))
fac$model <- models[1]
num <- read.csv(file.path("benchmarks", "results", "numeric.csv"))
# (model fits have their own pages)
num <- num[!num$operation %in% c("lm()", "glm(, binomial)"), ]
num$start[num$start == "Model fits, from a data frame"] <- starts[1]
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
    long$operation <- factor(long$operation, rev(intersect(c(ops, fits), long$operation)))
    long$model <- factor(long$model, models)
    long$measure <- factor(long$measure, c("Median time, ms", "Memory allocated, MB"))
    long$package <- factor(long$package, c("xtx, design matrix", "Base R, dense matrix"))
    none <- aggregate(value ~ model + measure, long, function(v) all(is.na(v)), na.action = na.pass)
    none <- none[none$value, ]
    p <- ggplot(long[!is.na(long$value), ], aes(value, operation, fill = package)) +
        geom_col(position = position_dodge(width = 0.75), width = 0.7) +
        geom_text(aes(label = label), position = position_dodge(width = 0.75), hjust = -0.12, size = 3.4, colour = "grey30") +
        geom_blank(data = long, aes(y = operation)) +
        facet_grid(model ~ measure, scales = "free", space = "free_y", switch = "y") +
        scale_x_continuous(expand = expansion(mult = c(0, 0.3)), labels = scales::label_comma()) +
        scale_fill_manual(values = c("xtx, design matrix" = "#18756d", "Base R, dense matrix" = "#a9a9a9"),
                          breaks = c("Base R, dense matrix", "xtx, design matrix")) +
        labs(x = NULL, y = NULL, fill = NULL) +
        theme_minimal(base_size = 14) +
        theme(legend.position = "none",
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
```
]

= Models

- *Numeric and factors.* The model is `y ~ x * f1 + f2`, with a factor of 50 levels and one of 20. All but two of its 119 columns are factor dummies and their interactions with `x`, so each row has only a few non-zero entries, which `xtx` skips.
- *Numeric only.* The model has 118 numeric variables and an intercept: as many columns, but no zeros to skip.

= Results

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 11,
  fig-device-height: 10,
  fig-alt-text: "Bar charts of the median time and the memory allocated by base R on the dense model matrix and by xtx on the design matrix, starting from a data frame, for six matrix operations and for model fits and post-estimation, with the model with factors in the first row and the numeric model in the second.",
)[
```r
bar_chart("From a data frame")
```
]

= Notes

- For `crossprod(D)`, the design matrix adds up the products of each row's non-zero entries; base R computes all `p^2 / 2` products of each dense row.
- For `quadratic_diagonal()`, base R builds an `n` by `p` intermediate; the kernel works on the non-zero entries of each row.
- `as.matrix(design_matrix())` returns the same matrix as `model.matrix()`, bit for bit ("Build the matrix").
- A design can also be built on a DuckDB table or on Parquet files: see #link("out-of-core.html")[Out-of-core data].

Examples and benchmarks of threads, reuse on new data, sparse matrices and repeated rows are in the #link("recipes/algebra.html")[Algebra recipes].

= More benchmarks

Model fits: #link("fit/lm_xtx.html#benchmark")[linear models], #link("fit/glm_xtx.html#benchmark")[generalized linear models] and #link("fit/fixed_effects.html#benchmark")[fixed effects]. The recipes time #link("recipes/prediction.html")[predictions], #link("recipes/leverage.html")[leverage] and #link("recipes/standard_errors.html")[standard errors].

= Setup

The benchmarks of this site run on this data, with one thread unless stated otherwise. `X` and `DX` are prebuilt dense and design matrices, and `same()` and `close()` are the checks for exact and approximate results. Each benchmark runs in a fresh R process on top of this setup; the results shown were saved by `make bench` (see #link("https://github.com/vincentarelbundock/xtx/tree/main/website/benchmarks")[`website/benchmarks`]).

The benchmark tables report minimum and median elapsed time and `mem_alloc`, the total bytes allocated on the R heap during one evaluation. Reproducing the memory column requires an R build with `capabilities("profmem")` enabled. For fair comparisons with functions that call `model.matrix()`, the benchmarks set `options(xtx.skip_na_copy = FALSE)`, so that the model frame is built in exactly the same way (by default, `xtx` skips a copy of the frame that `na.omit()` makes even when no row has a missing value).

= Code

These are the scripts themselves, read from `website/benchmarks/` when the site is built. `run.R` runs each benchmark in a fresh R process, on top of `setup.R`, and saves its results as a CSV file, which the charts above read.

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

`predict.R`:

#bench-code("predict")

`predict_se.R`:

#bench-code("predict_se")

`leverage.R`:

#bench-code("leverage")

`numeric.R`:

#bench-code("numeric")

`run.R`:

#bench-code("run")
