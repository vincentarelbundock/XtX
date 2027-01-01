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
