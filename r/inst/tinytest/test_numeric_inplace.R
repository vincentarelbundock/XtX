# Column-wise paths of the structured kernels: X'Y (crossprod(D, Y),
# colSums(), colMeans()) and X B (%*%) use the intercept and each single
# numeric variable in place, and the grouped sums (design_statistic() by groups)
# sum each single numeric variable column by column. Designs that mix
# these terms with factors, interactions, matrix-valued variables and
# transformations, with and without weights and an intercept, against
# the dense model matrix, the row kernel (xtx.structured = FALSE) and
# several threads.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

old_threads <- design_threads()
old_opts <- options(xtx.dedup = FALSE)

close <- function(a, b, tol = 1e-10) isTRUE(all.equal(unname(as.matrix(a)), unname(as.matrix(b)), tolerance = tol))

set.seed(7)
n <- 3000
d <- data.frame(
    y = rnorm(n),
    x1 = rnorm(n),
    x2 = rnorm(n, 5),
    z = runif(n, 1, 2),
    k = sample(1:9, n, TRUE),
    f = factor(sample(letters[1:6], n, TRUE)),
    g = sample(1:37, n, TRUE),
    h = sample(1:5, n, TRUE)
)
w <- runif(n, -1, 2)
Y <- cbind(d$y, d$z)
G <- max(d$g)
cnt <- tabulate(d$g, G)

formulas <- list(
    ~ x1 + x2 + z, # numeric only, with an intercept
    ~ 0 + x1 + x2, # without an intercept
    ~ x1 + k + log(z) + I(x2^2), # integer variable, transformations
    ~ x1 + poly(z, 2) + x2, # a matrix-valued variable (not in place)
    ~ x1 * f + x2 + x1:x2, # with factors and interactions
    ~ f + x1
) # factor first

for (fo in formulas) {
    lab <- deparse(fo)
    D <- design_matrix(fo, d)
    X <- model.matrix(fo, d)
    # X'Y and the column sums against the dense matrix
    expect_true(close(colSums(D), colSums(X)), info = paste(lab, "colSums"))
    expect_true(close(colMeans(D), colMeans(X)), info = paste(lab, "colMeans"))
    expect_true(close(colSums(w * D), colSums(w * X)), info = paste(lab, "weighted colSums"))
    expect_true(close(crossprod(D, Y), crossprod(X, Y)), info = paste(lab, "X'Y"))
    expect_true(close(crossprod(D, d$y), crossprod(X, d$y)), info = paste(lab, "X'y"))
    # X B, one and two columns
    b <- seq_len(ncol(X)) / ncol(X) - 0.5
    expect_true(close(D %*% b, X %*% b), info = paste(lab, "X b"))
    expect_true(close(D %*% cbind(b, rev(b)), X %*% cbind(b, rev(b))), info = paste(lab, "X B"))
    # grouped sums against the dense matrix
    expect_true(close(design_statistic(D, "sum", by = d$g), rowsum(X, d$g)), info = paste(lab, "grouped sums"))
    expect_true(
        close(design_statistic(w * D, "sum", by = d$g), rowsum(w * X, d$g)),
        info = paste(lab, "weighted grouped sums")
    )
    expect_true(close(design_statistic(D, "mean", by = d$g), rowsum(X, d$g) / cnt), info = paste(lab, "grouped means"))
    # two groupings on the same design
    two <- design_statistic(w * D, "sum", by = list(design_groups(D, d["g"]), design_groups(D, d["h"])))
    expect_true(close(two[[1L]], rowsum(w * X, d$g)), info = paste(lab, "two groupings, first"))
    expect_true(close(two[[2L]], rowsum(w * X, d$h)), info = paste(lab, "two groupings, second"))
    # the same on the row kernel
    options(xtx.structured = FALSE)
    expect_true(close(colSums(w * D), colSums(w * X)), info = paste(lab, "row kernel colSums"))
    rk <- design_statistic(w * D, "sum", by = d$g)
    options(xtx.structured = TRUE)
    expect_true(close(design_statistic(w * D, "sum", by = d$g), rk), info = paste(lab, "structured vs row kernel"))
}

# a column summed in place, by group: the exact sums of a
# variable whose values sum exactly (multiples of 1/8), however the rows
# are grouped
d$q <- sample(-40:40, n, TRUE) / 8
D <- design_matrix(~q, d)
expect_identical(unname(as.matrix(design_statistic(D, "sum", by = d$g))[, 2L]), as.vector(rowsum(d$q, d$g)))
expect_identical(unname(colSums(D)[2L]), sum(d$q))

# several threads: repeatable, and the same sums up to rounding (scheduling scale
# lowered to 64 rows, 8192 by default; blocks of 2048 rows: 4 blocks)
if (.Call(XtX:::C_xtx_omp_max_threads) > 1L) {
    old_chunk <- XtX:::xtx_min_chunk_rows(64)
    m <- 6500
    dd <- data.frame(
        x1 = rnorm(m),
        x2 = rnorm(m),
        z = runif(m),
        g = sample(1:50, m, TRUE),
        f = factor(sample(letters[1:4], m, TRUE))
    )
    ww <- runif(m)
    run <- function() {
        D <- design_matrix(~ x1 + x2 + z + f, dd)
        list(
            colSums(D),
            colSums(ww * D),
            crossprod(D, cbind(dd$x1, dd$z)),
            D %*% seq_len(ncol(D)),
            D %*% cbind(1, seq_len(ncol(D))),
            design_statistic(ww * D, "sum", by = dd$g),
            design_statistic(D, "mean", by = dd$g)
        )
    }
    X <- model.matrix(~ x1 + x2 + z + f, dd)
    cnt <- as.vector(table(dd$g))
    ref <- function(f) {
        list(
            colSums(f(X)),
            colSums(f(ww * X)),
            crossprod(f(X), f(cbind(dd$x1, dd$z))),
            f(X) %*% seq_len(ncol(X)),
            f(X) %*% cbind(1, seq_len(ncol(X))),
            rowsum(f(ww * X), dd$g),
            rowsum(f(X), dd$g) / cnt
        )
    }
    value <- ref(identity)
    mass <- ref(abs)
    terms <- c(m, m, m, ncol(X), ncol(X), max(cnt), max(cnt))
    design_threads(1)
    r1 <- run()
    design_threads(min(4L, .Call(XtX:::C_xtx_omp_max_threads)))
    ra <- run()
    rb <- run()
    for (i in seq_along(r1)) {
        expect_true(strict_identical(ra[[i]], rb[[i]]), info = paste("threads, repeated:", i))
        want <- list(value = value[[i]], absolute = mass[[i]], terms = terms[i])
        expect_true(within_roundoff(r1[[i]], want), info = paste("one thread:", i))
        expect_true(within_roundoff(ra[[i]], want), info = paste("several threads:", i))
    }
    XtX:::xtx_min_chunk_rows(old_chunk)
}

design_threads(old_threads)
options(old_opts)
