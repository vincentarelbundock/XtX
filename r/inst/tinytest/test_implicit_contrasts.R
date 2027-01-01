## Treatment and indicator maps store the column of each level's single 1.
## Check both encodings against model.matrix() and dense arithmetic.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

set.seed(1324)
n <- 150L
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    w = runif(n, 0.5, 2),
    f = factor(sample(letters[1:5], n, TRUE)),
    h = factor(sample(c("u", "v", "w"), n, TRUE)),
    o = factor(sample(c("lo", "mid", "hi"), n, TRUE), levels = c("lo", "mid", "hi"), ordered = TRUE),
    g = factor(sample(sprintf("l%02d", 1:30), n, TRUE)),
    id = sample(1:7, n, TRUE)
)

build <- function(implicit, ...) {
    old <- options(xtx.implicit_contrasts = implicit)
    on.exit(options(old))
    design_matrix(...)
}
has_map <- function(D) any(vapply(c(D$setup$contr1, D$setup$contr2), inherits, NA, "xtx_cmap"))

check_gram <- function(D, X, info) {
    gram <- crossprod(D)
    expect_true(within_roundoff(gram, product_reference(t(X), X)), info = info)
    expect_identical(dimnames(gram), list(colnames(X), colnames(X)), info = info)
    expect_true(strict_identical(gram, t(gram)), info = info)
}

check_rows <- function(D, X, bb, V, info) {
    expect_true(within_roundoff(D %*% bb, product_reference(X, bb)), info = info)
    expect_true(within_roundoff(quadratic_diagonal(D, V), quad_reference(X, V)), info = info)
}

cases <- list(
    list(y ~ x + f),
    list(y ~ 0 + f),
    list(y ~ f * x),
    list(y ~ f:h),
    list(y ~ f * h + x),
    list(y ~ 0 + f:x + h),
    list(y ~ f + g + f:g + x),
    list(y ~ o + f), # contr.poly stays dense
    list(y ~ f + h, contrasts.arg = list(f = "contr.sum")), # a dense contrast and a map
    list(y ~ f + f:h, contrasts.arg = list(f = "contr.sum")), # dense contr1, map contr2 of one variable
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
    M <- stats::model.matrix(fo, d, contrasts.arg = ca)
    sum_ref <- list(value = colSums(M), absolute = colSums(abs(M)), terms = n)
    groups <- group_reference(M, d$id)
    i <- sample(n, 40L, TRUE)
    gathered <- stats::model.matrix(fo, d[i, ], contrasts.arg = ca)
    nd <- transform(d, x = x + 1)
    delta <- stats::model.matrix(fo, nd, contrasts.arg = ca) - M
    for (D in list(A, B)) {
        expect_true(strict_identical(as.matrix(D), M), info = info)
        sparse <- as(D, "sparseMatrix")
        expect_identical(dimnames(sparse), dimnames(M), info = info)
        expect_identical(as.vector(as.matrix(sparse)), as.vector(M), info = info)
        check_gram(D, M, info)
        check_gram(d$w * D, d$w * M, info)
        score <- crossprod(D, Y)
        expect_true(within_roundoff(score, product_reference(t(M), Y)), info = info)
        expect_identical(dimnames(score), list(colnames(M), colnames(Y)), info = info)
        sums <- colSums(D)
        expect_true(within_roundoff(sums, sum_ref), info = info)
        expect_identical(names(sums), colnames(M), info = info)
        grouped <- design_statistic(D, "sum", by = d$id)
        expect_true(within_roundoff(grouped, groups), info = info)
        expect_identical(dimnames(grouped), dimnames(groups$value), info = info)
        check_rows(D, M, bb, V, info)
        picked <- D[i, ]
        expect_true(strict_identical(as.matrix(picked), gathered), info = info)
        check_rows(picked, gathered, bb, V, info)
        J <- design_matrix(D, nd) - D
        check_rows(J, delta, bb, V, info)
        check_gram(J, delta, info)
    }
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

## The dense fill writes each column of a map as a table over its levels and
## reads the cells from it; a block with fewer rows than the map has levels
## compares the map for each cell instead (xtx#41jd). Both give the cells of
## the dense contrasts: with more levels than rows (25 rows, 60 levels), in
## chunks of rows on several threads (32 rows here: fewer than the levels of
## k, more than those of f), on new rows with missing codes, and for single
## columns.
dk <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    f = d$f,
    k = factor(sample(sprintf("k%02d", 1:60), n, TRUE), levels = sprintf("k%02d", 1:60))
)
dm <- dk
dm$k[c(2L, 17L, 140L)] <- NA
dm$f[c(5L, 17L)] <- NA
old_threads <- design_threads()
old_chunk <- XtX:::xtx_min_chunk_rows(64)
for (rows in list(seq_len(n), 1:25)) {
    for (th in c(1L, 4L)) {
        design_threads(th)
        for (fo in list(y ~ k, y ~ 0 + k + x, y ~ x:k, y ~ f:k, y ~ f * k)) {
            info <- paste(deparse(fo), length(rows), "rows,", th, "threads")
            A <- build(TRUE, fo, dk[rows, ])
            B <- build(FALSE, fo, dk[rows, ])
            expect_true(has_map(A), info = info)
            expect_false(has_map(B), info = info)
            expect_identical(as.matrix(A), as.matrix(B), info = info)
            MA <- build(TRUE, A, dm[rows, ])
            MB <- build(FALSE, B, dm[rows, ])
            expect_true(anyNA(as.matrix(MA)), info = info)
            expect_identical(as.matrix(MA), as.matrix(MB), info = info)
            j <- c(1L, 2L, ncol(A))
            expect_identical(as.matrix(MA[, j]), as.matrix(MB[, j]), info = info)
        }
    }
}
XtX:::xtx_min_chunk_rows(old_chunk)
design_threads(old_threads)

## a factor of L levels holds L integers
L <- 500L
dl <- data.frame(y = as.numeric(seq_len(2L * L)), g = factor(sprintf("%05d", seq_len(2L * L) %% L)))
D <- design_matrix(y ~ g, dl)
cm <- D$setup$contr1[[2L]]
expect_true(inherits(cm, "xtx_cmap"))
expect_true(as.numeric(object.size(D$setup)) < 1e6)
expect_identical(crossprod(D, dl$y), crossprod(build(FALSE, y ~ g, dl), dl$y))
## a contrast function that is not stats::contr.treatment is evaluated
assign(
    "xtx_test_contr",
    function(n, contrasts = TRUE) stats::contr.treatment(n, contrasts = contrasts),
    envir = globalenv()
)
old <- options(contrasts = c("xtx_test_contr", "contr.poly"))
D <- design_matrix(y ~ f, d)
options(old)
rm("xtx_test_contr", envir = globalenv())
expect_false(inherits(D$setup$contr1[[2L]], "xtx_cmap"))
expect_identical(as.matrix(D), {
    M <- stats::model.matrix(y ~ f, d)
    attr(M, "contrasts") <- list(f = "xtx_test_contr")
    M
})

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
