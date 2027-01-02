if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)
if (!requireNamespace("Matrix", quietly = TRUE)) {
    exit_file("Matrix not installed")
}

sparse_of <- function(x) methods::as(x, "CsparseMatrix")
same_sparse <- function(a, b) {
    identical(class(a), class(b)) &&
        identical(a@Dim, b@Dim) &&
        identical(a@Dimnames, b@Dimnames) &&
        identical(a@p, b@p) &&
        identical(a@i, b@i) &&
        strict_identical(a@x, b@x)
}
# as(<matrix>, "CsparseMatrix") may return a triangular or symmetric class
# for square matrices; as(<design>, "CsparseMatrix") always returns a general dgCMatrix
dense_ref <- function(x) {
    methods::as(methods::as(methods::as(as.matrix(x), "dMatrix"), "generalMatrix"), "CsparseMatrix")
}

# fixed and random designs, including NA rows, Inf, -0, overflow
set.seed(21)
d <- fuzz_data(300, special = TRUE)
for (fo in list(y ~ x1 * f1 + f2, ~ 0 + f1:f2:o1, y ~ poly(z, 3) * ch + m:lg, ~1, ~ 0 + x1:x2:f1, y ~ f1 * f2)) {
    D <- suppressWarnings(design_matrix(fo, d, contrasts.arg = list(f2 = "contr.sum")))
    expect_true(same_sparse(sparse_of(D), dense_ref(D)), info = deparse(fo))
}
dn <- fuzz_data(200, special = TRUE, na = TRUE)
p <- design_matrix(y ~ x1 * f1 + x2:o1 + ch + lg, dn[stats::complete.cases(dn), ])
D <- design_matrix(p, dn)
expect_true(anyNA(as.matrix(D)))
expect_true(same_sparse(sparse_of(D), dense_ref(D)))

set.seed(22)
for (k in 1:80) {
    dk <- fuzz_data(sample(c(1, 5, 60), 1), special = TRUE, na = stats::runif(1) < 0.3)
    fk <- fuzz_formula(stats::runif(1) < 0.7)
    D <- tryCatch(suppressWarnings(design_matrix(fk, dk, contrasts.arg = fuzz_contrasts(dk))), error = function(e) NULL)
    if (is.null(D)) {
        next
    }
    expect_true(same_sparse(sparse_of(D), dense_ref(D)), info = paste(k, deparse(fk)))
}

# Jacobians, including non-finite scales and cancellation
tr <- fuzz_data(100, special = FALSE)
p <- design_matrix(y ~ x1 * f1 + ch, tr)
X0 <- design_matrix(p, tr)
X1 <- design_matrix(p, transform(tr, x1 = x1 + 1))
s0 <- runif(100)
s0[3] <- Inf
J <- runif(100) * X1 - s0 * X0
expect_true(same_sparse(sparse_of(J), dense_ref(J)))
expect_identical(Matrix::nnzero(sparse_of(rep(1, 100) * X0 - X0)), 0L)

# dense fallback and dimensions
fit <- stats::lm(y ~ i1 + f1, data = tr)
Dfit <- XtX:::xtx_dense_design(stats::model.matrix(fit))
expect_true(same_sparse(sparse_of(Dfit), dense_ref(Dfit)))
S <- sparse_of(design_matrix(y ~ f1 * f2, tr))
expect_identical(dim(S), dim(design_matrix(y ~ f1 * f2, tr)))

# both target classes give the same matrix
D <- design_matrix(y ~ f1 * f2 + x1, tr)
expect_true(same_sparse(methods::as(D, "dgCMatrix"), methods::as(D, "CsparseMatrix")))
J <- runif(nrow(tr)) * D
expect_true(same_sparse(methods::as(J, "dgCMatrix"), dense_ref(J)))
expect_false("xtx_sparse" %in% getNamespaceExports("XtX"))

## built from the row entries in row chunks (xtx#8mj9): the dense matrix's
## CSC form, bit for bit, for any number of threads, on plain designs (the
## path that filled every column), subsets, scaled designs and Jacobians,
## with NA, NaN, Inf, -0, missing levels, dense contrasts and a matrix column
local({
    set.seed(23)
    n <- 400 # row chunks of at least 64 rows (8192 by default): up to 3
    d <- data.frame(
        x = rnorm(n),
        z = runif(n),
        g = factor(sample(letters[1:4], n, TRUE)),
        f = factor(sample.int(60, n, TRUE), levels = 1:62)
    )
    d$x[c(3, 100, 350)] <- c(NA, Inf, -0)
    d$z[c(5, n)] <- c(0, -Inf)
    d$f[c(7, 9)] <- NA
    d$M <- matrix(rnorm(2 * n), n)
    d$M[1:3, 2] <- c(NaN, 0, -Inf)
    old <- options(xtx.threads = 1L)
    old_chunk <- XtX:::xtx_min_chunk_rows(64)
    on.exit({
        options(old)
        XtX:::xtx_min_chunk_rows(old_chunk)
    })
    for (fo in list(~ 0 + f, ~ f:x + g, ~ g * f, ~ I(z^2):g + x:z + M:g + f:z)) {
        D <- design_matrix(fo, d, contrasts.arg = if ("g" %in% all.vars(fo)) list(g = "contr.sum"))
        m <- nrow(D)
        s <- runif(m)
        s[seq(1, m, 7)] <- 0
        E <- list(D, D[seq(1, m, 3), ], D[, rev(seq_len(ncol(D)))], s * D, s * D - D)
        R <- lapply(E, dense_ref)
        for (T in 1:3) {
            options(xtx.threads = T)
            for (k in seq_along(E)) {
                expect_true(same_sparse(sparse_of(E[[k]]), R[[k]]), info = paste(deparse(fo), T, k))
            }
        }
    }
})

## O(n + nnz + p), not O(n p) (xtx#8mj9): 200k rows of a 20k-level factor
## took 3.5 s, filling every column. On 4000 rows, 5000 levels instead of
## 20 cost about as much; filling every column, some 100 times more.
local({
    set.seed(24)
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    S <- NULL
    secs <- function(L) {
        D <- design_matrix(~ 0 + f, data.frame(f = factor(sample.int(L, 4000, TRUE), levels = seq_len(L))))
        min(vapply(
            1:5,
            function(k) {
                system.time(
                    for (i in 1:20) {
                        S <<- sparse_of(D)
                    }
                )[["elapsed"]]
            },
            0
        ))
    }
    few <- secs(20)
    many <- secs(5000)
    expect_true(Matrix::nnzero(S) == 4000 && all(S@x == 1) && ncol(S) == 5000)
    expect_true(many < 10 * max(few, 0.005), info = paste(many, few, "seconds"))
})

## crossprod(W, D) with a sparse W (Matrix): t(W) %*% X without the dense
## design, rows of D feeding several results, as the dense product
local({
    set.seed(4)
    n <- 3000
    d <- data.frame(y = rnorm(n), x = rnorm(n), f = factor(sample(letters[1:5], n, TRUE)), z = runif(n))
    D <- design_matrix(y ~ x * f + z, d)
    Dm <- as.matrix(D)
    W <- Matrix::sparseMatrix(
        i = c(1:n, sample(n, 500)),
        j = c(sample(40, n, TRUE), sample(40, 500, TRUE)),
        x = rnorm(n + 500),
        dims = c(n, 40),
        dimnames = list(NULL, paste0("o", 1:40))
    )
    W[100:200, ] <- 0
    W <- Matrix::drop0(W)
    a <- crossprod(W, D)
    expect_true(is.matrix(a) && !methods::is(a, "Matrix"))
    expect_identical(dimnames(a), list(colnames(W), colnames(D)))
    expect_equal(a, as.matrix(Matrix::crossprod(W, Dm)), tolerance = 1e-12)
    s <- runif(n)
    expect_equal(crossprod(W, s * D), as.matrix(Matrix::crossprod(W, s * Dm)), tolerance = 1e-12)
    Wn <- methods::as(W != 0, "nMatrix")
    expect_equal(crossprod(Wn, D), as.matrix(Matrix::crossprod(Wn, Dm)), tolerance = 1e-12, check.attributes = FALSE)
    expect_equal(crossprod(methods::as(W, "TsparseMatrix"), D), a, tolerance = 1e-12)
    expect_true(all(
        crossprod(Matrix::sparseMatrix(i = integer(), j = integer(), x = numeric(), dims = c(n, 3)), D) == 0
    ))
    expect_error(crossprod(W[-1, ], D), "non-conformable")
    ## the difference of two designs (a Jacobian of a contrast)
    d0 <- d
    d0$f <- factor("a", levels = levels(d$f))
    D0 <- design_matrix(D, d0)
    s0 <- runif(n)
    J <- s * D - s0 * D0
    Jm <- s * Dm - s0 * as.matrix(D0)
    expect_equal(crossprod(W, J), as.matrix(Matrix::crossprod(W, Jm)), tolerance = 1e-12)
    expect_equal(crossprod(W, D - D0), as.matrix(Matrix::crossprod(W, Dm - as.matrix(D0))), tolerance = 1e-12)
    ## a reference row compared with every other row: one heavy row
    Wr <- Matrix::sparseMatrix(
        i = c(rep(1L, n - 1L), 2:n),
        j = c(1:(n - 1L), 1:(n - 1L)),
        x = c(rep(-1, n - 1L), rep(1, n - 1L)),
        dims = c(n, n - 1L)
    )
    expect_equal(crossprod(Wr, D), as.matrix(Matrix::crossprod(Wr, Dm)), tolerance = 1e-12, check.attributes = FALSE)
})

## Each column of W defines a complete dot product. The unrelated first
## column must not split (1 - e)(1 + e) - 1 across rounded partial sums.
local({
    e <- 2^-27
    D <- design_matrix(~ 0 + x, data.frame(x = c(1 + e, -1)))
    W <- Matrix::sparseMatrix(i = c(2, 1, 2), j = c(1, 2, 2), x = c(1, 1 - e, 1))
    want <- matrix(c(-1, -2^-54), ncol = 1L)
    expect_identical(unname(crossprod(W[, 2, drop = FALSE], D)), want[2, , drop = FALSE])
    expect_identical(unname(crossprod(W, D)), want)
    J <- design_matrix(D, data.frame(x = c(2 + e, 0))) - design_matrix(D, data.frame(x = c(1, 1)))
    expect_identical(unname(crossprod(W, J)), want)

    ## The signed column cancels both 2^60 and an overflowing 2^1024.
    ## Repeat a selected column and leave the last column of W empty.
    D <- design_matrix(~ 0 + x + z, data.frame(x = c(2^1023, 3, 2^1023), z = c(2^59, 1, 2^59)))
    W <- Matrix::sparseMatrix(i = c(3, 1:3), j = c(1, 2, 2, 2), x = c(1, 2, 1, -2), dims = c(3, 3))
    want <- rbind(c(2^59, 2^1023, 2^59), c(1, 3, 1), c(0, 0, 0))
    expect_identical(unname(crossprod(W, D[, c(2, 1, 2)])), want)

    ## An absent entry skips the row. A stored zero multiplies it.
    D <- design_matrix(~ 0 + x + z, data.frame(x = c(NA_real_, 3), z = c(Inf, 5)), na.action = "na.pass")
    W <- Matrix::sparseMatrix(i = c(2, 1, 2), j = c(1, 2, 2), x = c(1, 0, 1))
    expect_true(any(W@x == 0))
    expect_identical(unname(crossprod(W, D)), rbind(c(3, 5), c(NA_real_, NaN)))
    expect_identical(unname(crossprod(Matrix::drop0(W), D)), rbind(c(3, 5), c(3, 5)))
})
