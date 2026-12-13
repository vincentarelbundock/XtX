## Treatment contrasts and indicators as index maps (xtx#1qr7): the set-up
## holds the column of each level's single 1 instead of the dense matrix of
## stats::contr.treatment() or contrasts(x, FALSE), and every product is the
## same, bit for bit, as with the dense matrices
## (options(xtx.implicit_contrasts = FALSE)).
if (!at_home()) exit_file("at home only: not run on CRAN")
source("helpers.R")
library(XtX)

set.seed(1324)
n <- 150L
d <- data.frame(y = rnorm(n), x = rnorm(n), w = runif(n, 0.5, 2),
                f = factor(sample(letters[1:5], n, TRUE)), h = factor(sample(c("u", "v", "w"), n, TRUE)),
                o = factor(sample(c("lo", "mid", "hi"), n, TRUE), levels = c("lo", "mid", "hi"), ordered = TRUE),
                g = factor(sample(sprintf("l%02d", 1:30), n, TRUE)), id = sample(1:7, n, TRUE))

build <- function(implicit, ...) {
    old <- options(xtx.implicit_contrasts = implicit)
    on.exit(options(old))
    design_matrix(...)
}
has_map <- function(D) any(vapply(c(D$setup$contr1, D$setup$contr2), inherits, NA, "xtx_cmap"))

cases <- list(
    list(y ~ x + f),
    list(y ~ 0 + f),
    list(y ~ f * x),
    list(y ~ f:h),
    list(y ~ f * h + x),
    list(y ~ 0 + f:x + h),
    list(y ~ f + g + f:g + x),
    list(y ~ o + f),                                         # contr.poly stays dense
    list(y ~ f + h, contrasts.arg = list(f = "contr.sum")),  # a dense contrast and a map
    list(y ~ f + f:h, contrasts.arg = list(f = "contr.sum")),# dense contr1, map contr2 of one variable
    list(y ~ h + f:x, contrasts.arg = list(h = "contr.helmert")),
    list(y ~ f * h, contrasts.arg = list(h = "contr.treatment"))
)
for (cs in cases) {
    fo <- cs[[1L]]
    ca <- cs$contrasts.arg
    info <- paste(deparse(fo), if (!is.null(ca)) "(contrasts.arg)")
    A <- build(TRUE, fo, d, contrasts.arg = ca)
    B <- build(FALSE, fo, d, contrasts.arg = ca)
    expect_true(has_map(A), info = info)
    expect_false(has_map(B), info = info)
    expect_identical(dimnames(A), dimnames(B), info = info)
    p <- ncol(A)
    bb <- matrix(rnorm(p * 3L), p)
    V <- crossprod(matrix(rnorm(p * p), p))
    Y <- matrix(rnorm(n * 2L), n)
    expect_identical(as.matrix(A), as.matrix(B), info = info)
    expect_identical(as.matrix(A), {M <- stats::model.matrix(fo, d, contrasts.arg = ca); attr(M, "contrasts") <- attr(as.matrix(B), "contrasts"); M}, info = info)
    expect_identical(crossprod(A), crossprod(B), info = info)
    expect_identical(crossprod(A, Y), crossprod(B, Y), info = info)
    expect_identical(crossprod(d$w * A), crossprod(d$w * B), info = info)
    expect_identical(A %*% bb, B %*% bb, info = info)
    expect_identical(quadratic_diagonal(A, V), quadratic_diagonal(B, V), info = info)
    expect_identical(as(A, "sparseMatrix"), as(B, "sparseMatrix"), info = info)
    expect_identical(colSums(A), colSums(B), info = info)
    i <- sample(n, 40L, TRUE)
    expect_identical(A[i, ] %*% bb, B[i, ] %*% bb, info = info)
    expect_identical(quadratic_diagonal(A[i, ], V), quadratic_diagonal(B[i, ], V), info = info)
    expect_identical(design_statistic(A, "sum", by = d$id), design_statistic(B, "sum", by = d$id), info = info)
    ## joint rows of new data
    nd <- transform(d, x = x + 1)
    JA <- design_matrix(A, newdata = nd) - A
    JB <- design_matrix(B, newdata = nd) - B
    expect_identical(JA %*% bb, JB %*% bb, info = info)
    expect_identical(quadratic_diagonal(JA, V), quadratic_diagonal(JB, V), info = info)
    expect_identical(crossprod(JA), crossprod(JB), info = info)
}

## missing levels, and the design of a model at one level of a factor
dn <- d
dn$f[c(3, 9)] <- NA
A <- build(TRUE, y ~ f * x, dn, na.action = "na.pass")
B <- build(FALSE, y ~ f * x, dn, na.action = "na.pass")
expect_identical(as.matrix(A), as.matrix(B))
expect_identical(A %*% seq_len(ncol(A)), B %*% seq_len(ncol(B)))
fit <- lm(y ~ f * x + h, d)
old <- options(xtx.implicit_contrasts = TRUE)
A <- design_matrix(fit, newdata = d)
RA <- design_replace(A, list(f = factor("c", levels = levels(d$f))))
options(xtx.implicit_contrasts = FALSE)
B <- design_matrix(fit, newdata = d)
RB <- design_replace(B, list(f = factor("c", levels = levels(d$f))))
options(old)
expect_true(has_map(A))
b <- coef(fit)
expect_identical(RA %*% b, RB %*% b)
expect_identical(as.matrix(RA), as.matrix(RB))

## a factor of L levels holds L integers
L <- 3000L
dl <- data.frame(y = as.numeric(seq_len(2L * L)), g = factor(sprintf("%05d", seq_len(2L * L) %% L)))
D <- design_matrix(y ~ g, dl)
cm <- D$setup$contr1[[2L]]
expect_true(inherits(cm, "xtx_cmap"))
expect_true(as.numeric(object.size(D$setup)) < 1e6)
expect_identical(crossprod(D, dl$y), crossprod(build(FALSE, y ~ g, dl), dl$y))
## a contrast function that is not stats::contr.treatment is evaluated
assign("xtx_test_contr", function(n, contrasts = TRUE) stats::contr.treatment(n, contrasts = contrasts),
       envir = globalenv())
old <- options(contrasts = c("xtx_test_contr", "contr.poly"))
D <- design_matrix(y ~ f, d)
options(old)
rm("xtx_test_contr", envir = globalenv())
expect_false(inherits(D$setup$contr1[[2L]], "xtx_cmap"))
expect_identical(as.matrix(D), {M <- stats::model.matrix(y ~ f, d); attr(M, "contrasts") <- list(f = "xtx_test_contr"); M})

## remote designs (DuckDB, one thread: sums in a fixed order)
if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    DBI::dbExecute(con, "SET threads = 1")
    dd <- d
    dd$o <- NULL
    DBI::dbWriteTable(con, "d", dd)
    for (fo in list(y ~ x + f, y ~ f * h + x, y ~ 0 + f:x + h, y ~ f + g + f:g + x)) {
        info <- deparse(fo)
        A <- build(TRUE, fo, con, table = "d")
        B <- build(FALSE, fo, con, table = "d")
        expect_identical(crossprod(A), crossprod(B), info = info)
        expect_identical(crossprod(A, "y"), crossprod(B, "y"), info = info)
        expect_identical(crossprod(A, "w" * A), crossprod(B, "w" * B), info = info)
        bb <- rnorm(ncol(A))
        expect_identical(as.matrix(A %*% bb), as.matrix(B %*% bb), info = info)
    }
    DBI::dbDisconnect(con, shutdown = TRUE)
}
