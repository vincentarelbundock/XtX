if (!at_home()) exit_file("extended tests")
if (!requireNamespace("arrow", quietly = TRUE) || !arrow::arrow_with_dataset())
    exit_file("Arrow dataset support required")
library(XtX)
set.seed(295)
d <- data.frame(x = rnorm(101), g = rep(c("a", "b", "c"), length.out = 101),
                y = rnorm(101), w = runif(101), unused = 0)
path <- tempfile(fileext = ".parquet")
arrow::write_parquet(d, path, chunk_size = 13)
mom <- function(D, y, w) {
    stopifnot(nrow(D) <= 7)
    list(n = nrow(D), H = crossprod(D, weights = w), rhs = crossprod(D, y))
}
M <- model.matrix(~ x*g, d)
ref <- list(n = 101, H = crossprod(M, d$w*M), rhs = crossprod(M, d$y))
for (data in list(arrow::Table$create(d), arrow::RecordBatch$create(d), arrow::open_dataset(path))) {
    X <- design_matrix(~ x*g, data, prototype = d, chunk_size = 7L)
    expect_equal(design_reduce(X, mom, y = "y", w = "w"), ref)
    expect_equal(design_reduce(X, function(D, y) range(y), "y", merge = range), range(d$y))
    expect_error(design_reduce(X, function(D) stop("callback")), "callback")
    expect_equal(design_reduce(X, mom, y = "y", w = "w"), ref)
    expect_equal(design_reduce(X, function(D, y) range(y), "y", merge = range), range(d$y))
    expect_error(design_reduce(X, mom, y = "nope", w = "w"), "Unknown")
    G <- design_matrix(~ g, data, prototype = d, chunk_size = 7L)
    z <- design_reduce(G, y = "y", compress = TRUE)
    expect_equal(z$counts, c(34,34,33))
    expect_equal(sum(z$sums$y), sum(d$y))
}
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("DuckDB required")
d$x[c(1:14, 50)] <- NA
d$x[74] <- NaN
d$g[19] <- NA
d$y[31] <- NA
paths <- c(path, tempfile(fileext = ".parquet"))
arrow::write_parquet(d[1:51, ], paths[1], chunk_size = 13)
arrow::write_parquet(d[52:101, ], paths[2], chunk_size = 11)
a <- design_matrix(y ~ x*g, paths, chunk_size = 7)
ok <- complete.cases(d[c("x", "g", "y")])
m <- model.matrix(~ x*g, d[ok, ])
expect_equal(design_reduce(a, mom, y = "y", w = "w"),
             list(n = sum(ok), H = crossprod(m, d$w[ok]*m), rhs = crossprod(m, d$y[ok])))
expect_equal(design_reduce(design_matrix(~1, paths), function(D, w) sum(w), "w"), sum(d$w))
tform <- design_matrix(~ I(x + 1), path)
expect_equal(design_reduce(tform, nrow), nrow(tform))
expect_equal(design_reduce(design_matrix(y ~ 1, paths), nrow), sum(!is.na(d$y)))
expect_error(design_reduce(a, function(D) stop("parquet callback")), "parquet callback")
expect_equal(design_reduce(a, nrow), nrow(a))
unlink(paths)
X <- design_matrix(~1, arrow::Table$create(d), prototype = d, chunk_size = 7L)
expect_equal(design_reduce(X, nrow), nrow(d))
