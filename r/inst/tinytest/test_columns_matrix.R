## Matrix algebra on columns: cbind(), crossprod(), %*%, t(), tcrossprod(),
## colSums() and friends, and arithmetic of designs with columns. The same
## code gives the same values and names in memory and on DuckDB.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

set.seed(71)
n <- 400L
d <- data.frame(
    id = seq_len(n),
    y = rnorm(n),
    x = rnorm(n),
    w = runif(n, 0.5, 2),
    m = rnorm(n),
    f = sample(c("a", "b", "c"), n, TRUE),
    firm = sample(20L, n, TRUE),
    year = sample(c("2001", "2002", "it's"), n, TRUE)
)
d$x[1:4] <- NA
d$m[9] <- NA
con <- test_con()
DBI::dbWriteTable(con, "xtx_cm", d, overwrite = TRUE)
k <- d[!is.na(d$x), ]
fml <- y ~ x * f
memory <- list(D = design_matrix(fml, d, na.action = na.omit), col = function(v) k[[v]], g = function(v) k[v])
R <- design_matrix(fml, con, table = "xtx_cm", na.action = na.omit)
remote <- list(
    D = R,
    col = function(v) with(R, DBI::SQL(sprintf('s."%s"', v))),
    g = identity
)

value <- function(v) {
    if (inherits(v, "xtx_matrix")) v <- as.matrix(v)
    if (inherits(v, "xtx_column")) {
        m <- as.matrix(as.data.frame(v, keep = "id", nm = paste0("v", seq_len(ncol(v)))))
        m <- unname(m[order(m[, "id"]), -1L, drop = FALSE])
        colnames(m) <- colnames(v)
        return(m)
    }
    if (is.numeric(v) && NROW(v) == nrow(k)) {
        v <- as.matrix(v)
        rownames(v) <- NULL
    }
    v
}
both <- function(expr) {
    e <- substitute(expr)
    run <- function(s) {
        s <- c(s, list(
            Z = cbind(y = s$col("y"), x = s$col("x"), w = s$col("w")),
            w = s$col("w"),
            m = s$col("m"),
            firm = design_groups(s$D, s$g("firm")),
            year = design_groups(s$D, s$g("year"))
        ))
        value(eval(e, s, parent.frame(2L)))
    }
    expect_equal(run(remote), run(memory), tolerance = 1e-9, info = paste(deparse(e), collapse = " "))
}

B <- cbind(u = c(1, -0.5, 2), v = c(0, 1, 3))
both(crossprod(Z))
both(crossprod(Z, w * Z))
both(crossprod(Z, w))
both(crossprod(w, Z))
both(crossprod(Z[, 1:2], Z[, 3, drop = FALSE]))
both(crossprod(Z[, c("w", "y")]))
both(crossprod(Z, D))
both(crossprod(D, Z))
both(crossprod(Z, w * D))
both(crossprod(Z, D[, 2:3]))
both(crossprod(D[, 2:3], Z))
both(crossprod(cbind(a = m, Z)))
both(crossprod(Z, m))
both(crossprod(Z, cbind(p = w > 1, q = m > 0)))
both(t(Z) %*% Z)
both(t(Z) %*% D)
both(t(D) %*% Z)
both(t(Z) %*% w)
both(Z %*% c(1, -0.5, 2))
both(Z %*% B)
both(tcrossprod(Z, t(B)))
both(colSums(Z))
both(colMeans(Z))
both(colSums(cbind(a = m, Z)))
both(rowSums(Z))
both(rowMeans(Z))
both(exp(Z) - 2 * Z)
both(-Z / w)
both(cbind(D, Z))
both(cbind(Z, D[, 2:3], w, 1))
both(cbind(D, w = w))
both(cbind(w * D, w, deparse.level = 0))
both(crossprod(cbind(D, Z), w * cbind(D, Z)))
both(D - firm %*% design_statistic(D, "mean", by = firm))
both(firm %*% design_statistic(D, "mean", by = firm) - D)
both(D + cbind(D, Z)[, 1:6])
both(D[, 2:3] - Z[, 1:2])

## A selection can describe the same ordered columns at different offsets
## in the two parents. Ignore unselected nonfinite values. Apply a later
## scale to the selected difference, even if scaling either input overflows.
local({
    d <- data.frame(x = c(1e300, -1e300, 3, 4), f = gl(2, 2))
    A <- design_matrix(~ x * f, d)
    X <- model.matrix(~ x * f, d)
    attr(X, "assign") <- attr(X, "contrasts") <- NULL
    joined <- cbind(id = 1:4, A, unused = NaN)
    pick <- joined[, 1L + seq_len(ncol(A))]
    expect_identical(as.matrix(A + pick), X + X)
    expect_identical(as.matrix(pick + A), X + X)
    j <- c(4L, 2L, 4L, 1L)
    part <- X[, j]
    expect_identical(as.matrix(A[, j] + pick[, j]), part + part)
    expect_identical(as.matrix(1e300 * (pick[, j] - A[, j])), 1e300 * (part - part))
    expect_error(A[, 1:2] + pick[, 2:3], "subset alike")
})
both(2 * D - w)
both(design_statistic(Z, "mean", by = year))
both(design_statistic(Z, "sum", by = year, weights = w))
both(crossprod(year, Z))

## Two-way fixed effects and clustered standard errors, as least squares on
## the dummy variables gives them
two_way <- function(Z, w, g, h) {
    for (i in 1:12) {
        for (q in list(g, h)) {
            Z <- Z - q %*% design_statistic(Z, "mean", by = q, weights = w)
        }
    }
    A <- crossprod(Z, w * Z)
    b <- solve(A[-1, -1], A[-1, 1])
    e <- Z %*% c(1, -b)
    S <- design_statistic(Z[, -1], "sum", by = g, weights = w * e[, 1])
    V <- solve(A[-1, -1])
    unname(c(b, sqrt(diag(V %*% crossprod(S) %*% V))))
}
est <- lapply(list(memory, remote), function(s) {
    Z <- cbind(y = s$col("y"), x = s$col("x"), z = s$col("w") * s$col("x")^2)
    two_way(Z, s$col("w"), design_groups(s$D, s$g("firm")), design_groups(s$D, s$g("year")))
})
expect_equal(est[[1L]], est[[2L]])
X <- model.matrix(~ x + I(w * x^2) + factor(firm) + year, k)
A <- solve(crossprod(X, k$w * X))
b <- A %*% crossprod(X, k$w * k$y)
S <- rowsum(k$w * c(k$y - X %*% b) * X, k$firm)
expect_equal(est[[2L]], unname(c(b[2:3], sqrt(diag(A %*% crossprod(S) %*% A))[2:3])), tolerance = 1e-6)

## No row: sums of 0
E <- R[DBI::SQL("x > 1e6"), ]
expect_equal(unname(crossprod(cbind(with(E, y), with(E, x)))), matrix(0, 2, 2))

## Errors, not wrong results
Z <- cbind(y = with(R, y), x = with(R, x))
g <- design_groups(R, "firm")
gm <- design_groups(memory$D, k["firm"])
D <- memory$D
expect_error(cbind(g, g), "no columns to bind")
expect_error(cbind(R, g), "no columns to bind")
expect_error(cbind(Z, g), "no columns to bind")
expect_error(cbind(gm, gm), "no columns to bind")
expect_error(cbind(D, gm), "no columns to bind")
expect_error(cbind(D, R), "all in memory")
expect_error(cbind(D, 1:3), "rows")
expect_error(cbind(R, 1:3))
expect_error(tcrossprod(Z, weights = 1:2), "only")
gstat <- design_statistic(R, "sum", by = design_groups(R, "firm", lazy = TRUE))
expect_error(crossprod(gstat, weights = 1), "only")
expect_error(crossprod(Z, k$w), "same design")
expect_error(crossprod(Z, weights = with(R, w)), "w \\* y")
expect_error(Z %*% 1:3, "non-conformable")
expect_error(Z %*% c(1, NA), "missing")
expect_error(Z %*% Z, "crossprod")
expect_error(tcrossprod(Z), "n x n")
expect_error(D - 1, "design")
expect_error(D - matrix(1, 2, 2), "design")
expect_error(R - 1, "not supported")
expect_error(R - Z, "different numbers of columns")
expect_error(crossprod(Z, with(E, y)))

DBI::dbRemoveTable(con, "xtx_cm")

## a grouped mean of columns is one query, with its counts (or sums of weights)
local({
    d <- data.frame(g = c("a", "b", "a", "c", "b", "a"), h = c(1, 1, 2, 2, 3, 3), x = c(1, NA, 3, 4, 5, 7), w = 1:6 / 2)
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbWriteTable(con, "d", d)
    M <- design_matrix(~ w, d)
    R <- design_matrix(~ w, con, table = "d")
    gm <- list(design_groups(M, d["g"]), design_groups(M, d["h"]))
    gr <- list(design_groups(R, "g"), design_groups(R, "h"))
    Zm <- cbind(x = with(M, d$x), z = with(M, d$w^2))
    Zr <- cbind(x = with(R, x), z = with(R, w^2))
    for (w in c(FALSE, TRUE)) {
        a <- design_statistic(Zm, "mean", by = gm[[1]], weights = if (w) d$w)
        b <- design_statistic(Zr, "mean", by = gr[[1]], weights = if (w) with(R, w))
        expect_equal(as.matrix(b), as.matrix(a))
        a <- design_statistic(Zm, "mean", by = gm, weights = if (w) d$w)
        b <- design_statistic(Zr, "mean", by = gr, weights = if (w) with(R, w))
        expect_equal(lapply(b, as.matrix), lapply(a, as.matrix))
    }
    expect_equal(colnames(design_statistic(Zr, "mean", by = gr[[1]])), c("x", "z"))
})
