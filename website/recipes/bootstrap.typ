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

The benchmark times one replicate on 200,000 rows and 119 columns, on one thread, on top of the #link("../benchmarks.html#code")[benchmark setup]: resampling the rows of the prebuilt dense matrix, the same counts as weights on the dense matrix, and the counts as weights on the design matrix.

#bench("bootstrap")
