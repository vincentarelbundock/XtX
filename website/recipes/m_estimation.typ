#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [M-estimation])
#metadata((title: "M-estimation")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

An M-estimator, such as Huber's robust regression, is fitted by iteratively reweighted least squares: each step computes the residuals, turns them into weights, and solves a weighted least squares problem. Every step is a product, a column or a weighted crossproduct of the design, so the whole estimator is written once with the #link("../operations.html#columns")[columns] of `XtX` and runs on a data frame and on a database table. The examples are in R: the Python package has no columns. The remote examples need the DBI and duckdb packages.

= Data

The same data, as a data frame and as a DuckDB table: an outcome `y` with a few gross outliers, and a numeric and a categorical regressor.

```r
library(XtX)
set.seed(48)
n <- 5000
d <- data.frame(
    x = rnorm(n),
    f = sample(c("a", "b", "c"), n, TRUE))
d$y <- 1 + d$x + (d$f == "b") + rnorm(n)
out <- sample(n, 50)
d$y[out] <- d$y[out] + 20                     # 50 gross outliers

con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
DBI::dbWriteTable(con, "d", d)

D_mem <- design_matrix(y ~ x + f, d)
D_db  <- design_matrix(y ~ x + f, con, table = "d")
```

= Huber regression

The loop starts from least squares. Each step scales the residuals by their median absolute deviation, gives the rows with large residuals the Huber weights `pmin(1, k * s / abs(e))`, and solves the weighted normal equations, until the coefficients stop changing. `with(D, ..., compute = TRUE)` stores the residuals in a temporary table, since they are used several times (in memory it returns the vector). The median of the residuals is computed in R, from their values.

```r
huber <- function(D, k = 1.345, tol = 1e-8, maxit = 50) {
    y <- with(D, y)
    b <- drop(solve(crossprod(D), crossprod(D, y)))      # least squares start
    for (it in seq_len(maxit)) {
        e <- with(D, y - drop(D %*% b), compute = TRUE)
        s <- median(abs(as.vector(e))) / 0.6745           # MAD scale
        w <- with(D, pmin(1, k * s / abs(e)))             # Huber weights
        b1 <- drop(solve(crossprod(D, w * D), crossprod(D, w * y)))
        if (max(abs(b1 - b)) < tol) break
        b <- b1
    }
    list(coef = b1, scale = s, iterations = it)
}

h_mem <- huber(D_mem)
h_db  <- huber(D_db)
h_db
all.equal(h_mem, h_db)
```

The same estimator in `MASS::rlm()`, with the same tuning constant and scale, gives the same coefficients:

```r
r <- MASS::rlm(y ~ x + f, d, k = 1.345, scale.est = "MAD", acc = 1e-10, maxit = 100)
all.equal(h_db$coef, coef(r))
```

Least squares is pulled by the outliers; the Huber fit stays near the fit on the data without them:

```r
rbind(least_squares = coef(lm(y ~ x + f, d)),
      huber = h_db$coef,
      without_outliers = coef(lm(y ~ x + f, d[-out, ])))
```

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]
