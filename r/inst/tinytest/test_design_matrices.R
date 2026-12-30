if (!at_home()) exit_file("at home only: not run on CRAN")
## design_matrices(): the design, response, weights and offset of the same
## rows, against model.frame() and model.matrix(), in memory and on DuckDB.
library(XtX)

set.seed(1)
d <- data.frame(y = rnorm(40), x = rnorm(40), f = factor(sample(letters[1:3], 40, TRUE)),
                w = runif(40), o = runif(40), k = rbinom(40, 5, 0.5))
d$x[c(3, 7)] <- NA

check <- function(m, mf) {
    tt <- attr(mf, "terms")
    X <- model.matrix(tt, mf)
    expect_equal(unname(as.matrix(m$x)), unname(X), check.attributes = FALSE)
    expect_identical(m$weights, as.vector(model.weights(mf)))
    expect_identical(m$offset, as.vector(model.offset(mf)))
    expect_identical(unname(m$y), unname(mf[[1L]]))
    expect_identical(m$na.action, attr(mf, "na.action"))
}

check(design_matrices(y ~ x * f, d, weights = w, subset = k > 1, offset = o),
      model.frame(y ~ x * f, d, weights = w, subset = k > 1, offset = o, drop.unused.levels = TRUE))
check(design_matrices(cbind(k, 5 - k) ~ x + offset(o), d),
      model.frame(cbind(k, 5 - k) ~ x + offset(o), d))

## a character response is a factor; no response, no `y`
d$s <- as.character(d$f)
m <- design_matrices(s ~ x, d)
expect_identical(m$ylevels, c("a", "b", "c"))
expect_null(design_matrices(~x, d)$y)

## weights are found where the formula was made, as in lm()
g <- function() {
    ww <- d$w
    design_matrices(y ~ x, d, weights = ww)
}
expect_equal(length(g()$weights), 38L)

## a formula written in the call belongs to the caller
expect_identical(environment(design_matrices(y ~ x, d)$terms), environment())

## `data` is evaluated once
n <- 0L
invisible(design_matrices(y ~ x, {
    n <- n + 1L
    d
}))
expect_identical(n, 1L)

expect_error(design_matrices(y ~ x, d, table = "d"), "remote data")

if (requireNamespace("DBI", quietly = TRUE) && requireNamespace("duckdb", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    DBI::dbWriteTable(con, "d", d)
    mem <- design_matrices(y ~ x * f, d, weights = w, subset = k > 1, offset = o)
    rem <- design_matrices(y ~ x * f, con, table = "d", weights = w, subset = k > 1, offset = o)
    expect_equal(nrow(rem$x), nrow(mem$x))
    for (nm in c("y", "weights", "offset")) expect_equal(sum(rem[[nm]]), sum(mem[[nm]]))
    two <- design_matrices(cbind(k, 5 - k) ~ x, con, table = "d")
    expect_equal(ncol(two$y), 2L)
    expect_identical(design_matrices(s ~ x, con, table = "d")$ylevels, c("a", "b", "c"))
    expect_null(design_matrices(~x, con, table = "d")$y)
    DBI::dbDisconnect(con)
}
