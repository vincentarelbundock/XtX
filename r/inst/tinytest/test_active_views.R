library(XtX)

local({
    old <- options(xtx.threads = 1L, matprod = "internal")
    on.exit(options(old))

    d <- data.frame(x = c(2, -1, NA_real_, NaN, 5, 6),
                    f = factor(c("b", "a", "a", "b", "a", "b")),
                    omitted = rep(c(Inf, -Inf), 3L), z = 1:6)
    M <- cbind(1, d$x, as.double(d$f == "b"), d$omitted, d$z)
    dimnames(M) <- list(rownames(d), c("(Intercept)", "x", "fb", "omitted", "z"))
    dense <- design_matrix(M)
    structured <- design_matrix(~ x + f + omitted + z, d, na.action = stats::na.pass,
                                contrasts.arg = list(f = "contr.treatment"))
    j <- c(3L, 2L, 3L)
    rows <- c(6L, 4L, 2L, 3L, 6L)
    B <- cbind(a = c(1, -1, 2), b = c(1, 0, 0))
    w <- c(2, 3, -1, 2, 1, 0)

    ## A host panel contains exactly the selected columns, in order, even
    ## when every row has a nonfinite value elsewhere in the parent.
    check <- function(X, A) {
        values <- NULL
        XtX:::xtx_sub_blocks(X, rows, function(r, block, pos) {
            values <<- rbind(values, block)
        })
        expect_identical(unname(values), unname(A[rows, , drop = FALSE]))
        expect_identical(XtX:::finite_rows(X), unname(rowSums(!is.finite(A)) == 0))
        expect_identical(X %*% B, unname(A) %*% B)
        expect_identical(is.nan(X %*% B), is.nan(unname(A) %*% B))
    }
    for (D in list(dense, structured)) {
        check(D[, j], M[, j])
        check(((w * D - D) * 2)[, j], ((w * M - M) * 2)[, j])
        expect_true(design_finite(D[, c(3L, 5L)]))
        expect_identical(XtX:::finite_rows(D[, integer()]), rep(TRUE, nrow(M)))
        for (class in c("CsparseMatrix", "dgCMatrix")) {
            S <- methods::as(D[, j], class)
            expect_identical(as.matrix(S), M[, j])
        }
    }

    V <- diag(c(1, -2, 3))
    A <- unname(M[, j])
    expect_identical(quadratic_diagonal(dense[, j], V), rowSums((A %*% V) * A))
    F <- design_matrix(M[, c(1L, 3L, 5L)])
    expect_identical(quadratic_diagonal(F[, c(2L, 2L)], diag(2)), 2 * unname(M[, 3L])^2)
})

local({
    old <- options(xtx.threads = 1L, matprod = "default")
    on.exit(options(old))

    d <- data.frame(x = c(1L, 2L, 3L, -1L, -2L, 0L), f = gl(2, 3), z = 6:1)
    d$unused <- matrix(seq_len(24L), 6L)
    form <- ~ x + unused + f + z + x:f
    D <- design_matrix(form, d)
    M <- model.matrix(form, d)
    i <- c(2L, 1L, 2L)
    j <- ncol(M) - c(0L, 1L, 2L, 0L)
    w <- c(1, -2, 3, 0, 1, 2)
    L <- M[, i]
    R <- M[, j]

    ## Selectors on one parent can name disjoint terms. A weight must
    ## neither lose the other side's terms nor shift the column offsets.
    for (X in list(D, unserialize(serialize(D, NULL)))) {
        expect_identical(as.matrix(X[, j]), R)
        expect_identical(crossprod(X[, i], X[, j]), crossprod(L, R))
        expect_identical(crossprod(X[, i], X[, j] * w), crossprod(L, R * w))
        expect_identical(crossprod(X[, i], X), crossprod(L, M))
        expect_identical(crossprod(X, X[, j]), crossprod(M, R))
        expect_identical(X[, j] %*% 1:4, unname(R) %*% 1:4)
        expect_identical(crossprod(X[, j], w), crossprod(R, w))
        expect_identical(gram_diagonal(X[, j]), colSums(R^2))
        expect_identical(quadratic_diagonal(X[, j], diag(4)), unname(rowSums(R^2)))
    }

    ## A shared term can be the second base of a sum with a different
    ## layout. Keep the order of scales on that base and outside the sum.
    E <- design_matrix(M + 2)
    mixed <- (2 * E - w * D) * w
    A <- (2 * (M + 2) - w * M) * w
    expect_identical(crossprod(D[, i], mixed[, j]), crossprod(L, A[, j]))
    expect_identical(crossprod(mixed[, j], D[, i]), crossprod(A[, j], L))
    expect_identical(mixed[, j] %*% 1:4, unname(A[, j]) %*% 1:4)
})

## An omitted integer matrix must not be converted to doubles at binding.
if (at_home() && isTRUE(capabilities("profmem"))) local({
    old <- options(xtx.threads = 1L, matprod = "default")
    path <- tempfile("active-views-")
    on.exit({ options(old); unlink(path) })
    d <- data.frame(x = rep(1L, 16384L), z = rep(-1L, 16384L))
    d$unused <- matrix(1L, nrow(d), 64L)
    X <- design_matrix(~ x + unused + z, d)
    left <- X[, "x"]
    right <- X[, "z"]
    utils::Rprofmem(path, threshold = 8 * length(d$unused) - 1)
    value <- tryCatch(crossprod(left, right), finally = utils::Rprofmem(NULL))
    expect_identical(as.double(value), -as.double(nrow(d)))
    expect_false(any(grepl("^[0-9]+", readLines(path))))
})
