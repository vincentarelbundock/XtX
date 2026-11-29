#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Bootstrap])
#metadata((title: "Bootstrap")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

A bootstrap resample draws $n$ rows with replacement. It is the original rows, each counted as many times as it was drawn, so the least squares coefficients of a resample solve $X' W X b = X' W y$, with $W$ the diagonal matrix of the counts. The design is built once, and each replicate is a weighted product with it, without copying rows.

```r
library(xtx)
set.seed(1)
n <- 1000
d <- data.frame(y = rnorm(n), x = rnorm(n), f = factor(sample(letters[1:5], n, TRUE)))
X <- model.matrix(y ~ x + f, d)
D <- design_matrix(y ~ x + f, d)

boot_rows <- function(idx) {
    Xi <- X[idx, ]
    solve(crossprod(Xi), crossprod(Xi, d$y[idx]))
}
boot_counts <- function(idx) {
    w <- tabulate(idx, n)
    solve(crossprod(D, w * D), crossprod(D, w * d$y))
}
```

The two give the same coefficients for the same resample:

```r
idx <- sample(n, n, replace = TRUE)
all.equal(drop(boot_rows(idx)), drop(boot_counts(idx)), check.attributes = FALSE)
```

Bootstrap standard errors from 200 replicates:

```r
draws <- replicate(200, drop(boot_counts(sample(n, n, replace = TRUE))))
apply(draws, 1, sd)
```

The benchmark times one replicate on 200,000 rows and 119 columns, on one thread, on top of the #link("../benchmarks.html#code")[benchmark setup]: resampling the rows of the prebuilt dense matrix, the same counts as weights on the dense matrix, and the counts as weights on the design matrix (`xtx` in green).

#bench-code("bootstrap")

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 3,
  fig-alt-text: "Bar charts of the median time and the memory allocated by one bootstrap replicate: base R resampling the rows of the dense matrix, base R with the counts as weights, and xtx with the counts as weights.",
)[
```r
library(ggplot2)
r <- read.csv("../benchmarks/results/bootstrap.csv", colClasses = "character")
val <- function(x, units) {
    x <- trimws(x)
    as.numeric(sub("[^0-9.]+$", "", x)) * units[sub("^[0-9.]+", "", x)]
}
r$ms <- val(r$median, c(ns = 1e-6, "\u00b5s" = 1e-3, us = 1e-3, ms = 1, s = 1e3))
r$MB <- val(r$mem_alloc, c(B = 2^-20, KB = 2^-10, MB = 1, GB = 2^10))
num <- function(v) ifelse(is.na(v), "", format(signif(v, 3), big.mark = ",", drop0trailing = TRUE, trim = TRUE))
long <- rbind(data.frame(method = r$expression, measure = "Median time, ms", value = r$ms),
              data.frame(method = r$expression, measure = "Memory allocated, MB", value = r$MB))
long$label <- num(long$value)
long$method <- factor(long$method, rev(r$expression))
long$measure <- factor(long$measure, c("Median time, ms", "Memory allocated, MB"))
long$xtx <- grepl("^xtx", long$method)
ggplot(long, aes(ifelse(is.na(value), 0, value), method, fill = xtx)) +
    geom_col(width = 0.7) +
    geom_text(aes(label = label), hjust = -0.12, size = 4, colour = "grey30") +
    facet_wrap(~ measure, scales = "free_x") +
    scale_x_continuous(expand = expansion(mult = c(0, 0.3)), labels = scales::label_comma()) +
    scale_fill_manual(values = c("TRUE" = "#18756d", "FALSE" = "#a9a9a9")) +
    labs(x = NULL, y = NULL) +
    theme_minimal(base_size = 14) +
    theme(legend.position = "none",
          panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
          panel.spacing = unit(2, "lines"),
          strip.text = element_text(face = "bold", hjust = 0))
```
]
