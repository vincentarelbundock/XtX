if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

## Regression and robust standard errors use the same reductions on both backends.
fit <- function(D, y) {
    a <- crossprod(D)
    b <- solve(a, crossprod(D, y))
    e <- y - D %*% b
    meat <- crossprod(D, weights = e^2)
    V <- solve(a) %*% meat %*% solve(a)
    list(beta = b, V = V, se = sqrt(diag(V)), rss = sum(e^2))
}
within_gram <- function(Z, g) {
    m <- XtX::design_statistic(Z, "mean", by = g)
    w <- Z - g %*% m
    crossprod(w)
}
D <- design_matrix(~ wt + am, mtcars)
y <- mtcars$mpg
X <- as.matrix(D)
b <- solve(crossprod(X), crossprod(X, y))
e <- y - X %*% b
bread <- solve(crossprod(X))
V <- bread %*% crossprod(X, drop(e^2) * X) %*% bread
ref <- list(beta = b, V = V, se = sqrt(diag(V)), rss = sum(e^2))
expect_equal(fit(D, y), ref)
expect_equal(solve(crossprod(D), crossprod(D, y)), b)
expect_equal(local({A <- crossprod(D); cbind(a = A[, 1], b = A[, 2])}),
             cbind(a = crossprod(D)[, 1], b = crossprod(D)[, 2]))
expect_equal(local({A <- crossprod(D); A[, 1]}), crossprod(D)[, 1])
expect_equal(local({A <- crossprod(D); A <- A + A; A}), 2 * crossprod(D))
expect_equal(local({A <- crossprod(D); drop(A)}), crossprod(D))
expect_error(local({A <- crossprod(D); solve(A - A)}), "singular")
expect_true(is.matrix(crossprod(D)))

## More than one block, with a large shift to detect unstable Gram subtraction.
set.seed(231)
Z <- matrix(rnorm(70000 * 4) + 1e8, ncol = 4)
g <- design_groups(design_matrix(~ 1, data.frame(i = seq_len(nrow(Z)))), seq_len(nrow(Z)) %% 71L)
ref_centered <- apply(Z, 2L, function(x) x - ave(x, g$codes))
expect_equal(within_gram(Z, g), crossprod(ref_centered), tolerance = 1e-8)

if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "cars", mtcars)
R <- design_matrix(~ wt + am, con, table = "cars")
yr <- with(R, mpg)
gr <- design_groups(R, "cyl", lazy = TRUE)
g <- design_groups(D, mtcars$cyl)
log <- new.env()
old <- options(xtx.sql_log = log)
out <- fit(R, yr)
## Gram, score, sandwich meat and residual sum of squares.
expect_identical(length(log$sql), 4L)
expect_equal(out, ref)
log$sql <- NULL
expect_equal(crossprod(R - gr %*% design_statistic(R, "mean", by = gr)), within_gram(X, g))
expect_identical(length(log$sql), 1L)
log$sql <- NULL
expect_equal(local({s <- crossprod(gr, R); crossprod(s)}), crossprod(crossprod(g, D)))
expect_identical(length(log$sql), 1L)
log$sql <- NULL
expect_equal(local({A <- crossprod(R); cached <- A; cached + A}), 2 * crossprod(D))
expect_identical(length(log$sql), 1L)
log$sql <- NULL
within_twice <- function(Z, g, h) {
    for (k in list(g, h)) Z <- Z - k %*% design_statistic(Z, "mean", by = k)
    crossprod(Z)
}
h <- design_groups(D, mtcars$gear)
hr <- design_groups(R, "gear", lazy = TRUE)
log$sql <- NULL
expect_equal(local({
    W <- R - gr %*% design_statistic(R, "mean", by = gr)
    crossprod(W - hr %*% design_statistic(W, "mean", by = hr))
}), within_twice(X, g, h))
expect_identical(length(log$sql), 1L)
expect_true(any(grepl("WITH __xtx_grp", log$sql)))
scores <- function(Z, g, h) {
    M <- design_statistic(Z, "mean", by = g)
    W <- Z - g %*% M
    S <- design_statistic(W, "sum", by = h)
    crossprod(S)
}
log$sql <- NULL
expect_equal(local({
    W <- R - gr %*% design_statistic(R, "mean", by = gr)
    crossprod(design_statistic(W, "sum", by = hr))
}), scores(X, g, h))
expect_identical(length(log$sql), 1L)
sizes <- vapply(c(4, 8), function(n) {
    log$sql <- NULL
    Z <- R
    for (k in rep(list(gr, hr), n)) Z <- Z - k %*% design_statistic(Z, "mean", by = k)
    crossprod(Z)
    stopifnot(length(log$sql) == 1L)
    nchar(log$sql)
}, 0L)
expect_true(sizes[2] < 2.5 * sizes[1])
expect_true(!any(startsWith(DBI::dbListTables(con), "__xtx_grp")))
options(old)
DBI::dbDisconnect(con)
