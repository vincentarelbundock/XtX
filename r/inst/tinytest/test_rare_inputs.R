# Rare inputs of the C core and of its binding: each block fails when the check
# named above it is taken out.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)
old <- options(xtx.structured = TRUE, xtx.threads = 1L)
close_to <- function(a, b, tol = 1e-10) {
    a <- unname(as.matrix(a))
    b <- unname(as.matrix(b))
    same_numbers(a, b, tol) && isTRUE(all.equal(a, b, tolerance = tol))
}

# range_scan() reads four values at a time, in two SSE lanes: a
# value that is not finite is found wherever it is (0 * NaN is NaN)
n <- 13L
f <- factor(rep(c("a", "b", "c"), length.out = n))
for (bad in c(NaN, NA, Inf, -Inf)) {
    for (i in seq_len(n)) {
        x <- as.numeric(seq_len(n))
        x[i] <- bad
        D <- design_matrix(~ f + x, stats::model.frame(~ f + x, data.frame(f, x), na.action = stats::na.pass))
        X <- as.matrix(D)
        expect_true(close_to(crossprod(D), crossprod(X)), info = paste("crossprod", bad, i))
        expect_true(close_to(crossprod(D, 1:n), crossprod(X, 1:n)), info = paste("X'y", bad, i))
    }
}

set.seed(4)
n <- 13L
d <- data.frame(x = rnorm(40))

# a scale that is not finite makes zeros of the design NaN
if (requireNamespace("Matrix", quietly = TRUE)) {
    D <- design_matrix(~ f + x, data.frame(f, x = as.numeric(1:n)))
    for (s in c(Inf, NA_real_, NaN, -Inf)) {
        s <- replace(rep(2, n), 4, s)
        S <- methods::as(s * D, "CsparseMatrix")
        expect_identical(unname(as.matrix(S)), unname(as.matrix(s * D)))
    }
}

# a comparison hides a missing value from the check of the result;
# the check of each step finds it, on the last row of an odd count too
n <- 65L
dq <- data.frame(x = rnorm(n), w = runif(n))
D <- design_matrix(~x, dq)
b <- c(0.1, 0.2)
step <- design_prepare(function(X, b, w, y) {
    e <- y - drop(X %*% b)
    list(g = crossprod(X, w * (0.3 - (e < 0))), n = sum(1.0 * (e < 0)))
}, D, fixed = list(w = dq$w), rows = "y")
for (i in c(1L, 2L, 64L, 65L)) {
    y <- replace(rnorm(n), i, NA)
    expect_error(step(b = b, y = y), "non-finite")
    out <- local({
        e <- y - D %*% b
        list(plain = crossprod(D, 0.3 - (e < 0)), weighted = crossprod(D, dq$w * (0.3 - (e < 0))))
    })
    expect_true(all(is.na(out$plain)), info = paste("plain, missing in row", i))
    expect_true(all(is.na(out$weighted)), info = paste("weighted, missing in row", i))
    one <- local({
        e <- y - D %*% b
        list(g = crossprod(D, dq$w * (0.3 - (e < 0))), n = sum(e < 0))
    })
    expect_true(all(is.na(one$g)) && is.na(one$n), info = paste("with a sum, missing in row", i))
}

# a difference of designs with the same columns in other terms
da <- list(m = cbind(a = d$x, b = d$x^2), mc = d$x^3)
db <- list(ma = d$x + 1, m = cbind(b = d$x, c = d$x^2 - 1))
A <- design_matrix(~ 0 + m + mc, da)
B <- design_matrix(~ 0 + ma + m, db)
expect_identical(colnames(A), colnames(B))
w <- runif(40)
J <- w * A - B
X <- w * as.matrix(A) - as.matrix(B)
for (st in c(TRUE, FALSE)) {
    options(xtx.structured = st)
    expect_true(close_to(crossprod(J), crossprod(X)))
    expect_true(close_to(gram_diagonal(J), colSums(X^2)))
    expect_true(close_to(J %*% 1:3, X %*% 1:3))
    expect_true(close_to(quadratic_diagonal(J, diag(3) + 0.5), rowSums((X %*% (diag(3) + 0.5)) * X)))
}

# a scale that overflows the entries of a dense design
Z <- matrix(rnorm(60), 12)
D <- design_matrix(Z)
for (s in c(1e200, 1e308)) {
    for (B in list(c(0, 1, 2, 3, 0), cbind(0:4, 1))) {
        # Keep any overflow in the scaled entries. On finite rows, bound
        # the absolute dot by 10 * DBL_MAX / 16 before scaling back.
        # A direct BLAS product can overflow even when the dot is finite.
        scaled <- s * Z
        finite <- rowSums(!is.finite(scaled)) == 0L
        ref <- matrix(NA_real_, nrow(Z), NCOL(B))
        ref[finite, ] <- ((scaled[finite, , drop = FALSE] / 16) %*% B) * 16
        if (any(!finite)) ref[!finite, ] <- scaled[!finite, , drop = FALSE] %*% B
        expect_true(close_to((s * D) %*% B, ref), info = paste("scale", s))
    }
}

# an infinite contrast meets the zeros of the other factor's
d <- data.frame(f = factor(rep(1:3, 4)), g = factor(rep(1:2, each = 6)))
k <- contr.treatment(3)
k[2, 1] <- Inf
D <- design_matrix(~ f * g, d, contrasts.arg = list(f = k))
y <- c(0, 2:12)
expect_true(close_to(crossprod(D, y), crossprod(as.matrix(D), y)))

# a response or a weight that is not finite meets the zeros of the
# design, on the last row too
d <- data.frame(x = rnorm(12), f = factor(rep(c("a", "b", "c"), 4)), g = factor(rep(c("u", "v"), each = 6)))
for (fo in list(~ x + f, ~ x * f + g, ~ f:g)) {
    D <- suppressWarnings(design_matrix(fo, d))
    X <- as.matrix(D)
    for (i in c(1L, 11L, 12L)) {
        y <- replace(rep(1, 12), i, Inf)
        expect_true(close_to(crossprod(D, y), crossprod(X, y)), info = paste(deparse(fo), "X'y", i))
        expect_true(close_to(crossprod(D, weights = y), crossprod(X, y * X)), info = paste(deparse(fo), "X'WX", i))
    }
}

# in a remote interaction of contrasts without zeros, a level has more
# entries than the first buffer holds
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb())
    n <- 600
    d <- data.frame(f = sample(letters[1:9], n, TRUE), g = sample(LETTERS[1:7], n, TRUE), x = rnorm(n))
    DBI::dbWriteTable(con, "d", d)
    k <- list(f = "contr.helmert", g = "contr.poly")
    D <- suppressMessages(design_matrix(~ f * g + x, con, table = "d", contrasts.arg = k))
    X <- model.matrix(~ f * g + x, d, contrasts.arg = k)
    op <- options(xtx.remote_assemble_cap = 1) # cell by cell
    expect_true(close_to(crossprod(D), crossprod(X)))
    expect_true(close_to(crossprod(D, "x"), crossprod(X, d$x)))
    options(op)
    DBI::dbDisconnect(con, shutdown = TRUE)
}

# a repeated row name is found among names that differ
u <- function(x) .Call(XtX:::C_xtx_str_unique, x)
expect_true(u(sprintf("r%d", 1:1000)))
expect_false(u(c("a", "b", "a")))
expect_false(u(c(sprintf("r%d", 1:1000), "r1")))

options(old)
