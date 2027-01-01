library(XtX)

local({
    old <- options(xtx.threads = 1L, matprod = "default", xtx.structured = TRUE,
                   contrasts = c("contr.treatment", "contr.poly"))
    on.exit(options(old))

    ## At level b the first and third coefficients cancel. Doubling the
    ## entries overflows both products in the second direction, but only
    ## level a has a genuinely infinite answer.
    d <- data.frame(x = rep(c(1, -3), 4L), f = gl(2, 2, 8L, labels = c("a", "b")))
    M <- model.matrix(~ x * f, d)
    h <- 2^100
    m <- .Machine$double.xmax
    B <- cbind(residual = c(h, 1, -h, 0), range = c(m, 1, -m, 0))
    for (dedup in c(FALSE, TRUE)) {
        options(xtx.dedup = dedup)
        for (X in list(design_matrix(M), design_matrix(~ x * f, d))) {
            for (s in c(1, 2)) {
                Z <- if (s == 1) X else X * s
                want <- cbind(residual = ifelse(d$f == "b", s * d$x, s * h),
                              range = ifelse(d$f == "b", s * d$x, s * m))
                expect_identical(Z %*% B, want)
                for (j in 1:2) expect_identical(Z %*% B[, j], unname(want[, j, drop = FALSE]))
                expect_identical(Z %*% B[, 2:1], want[, 2:1])
                expect_identical(Z %*% matrix(numeric(), 4L, 0L), matrix(0, 8L, 0L))
            }
        }
    }

    ## Ordinary prediction returns R's surviving NA or NaN, even at a
    ## zero coefficient. Repeated rows must stay aligned after expansion.
    M <- cbind(x = c(NA_real_, NaN, Inf, -Inf, 2, NA_real_), z = c(NaN, 1, 2, 3, 4, NaN))
    B <- cbind(c(0, 1), c(1, 0), c(1, -1))
    for (X in list(design_matrix(M), design_matrix(~ x + z - 1, as.data.frame(M), na.action = na.pass))) {
        expect_identical(X %*% B, unname(M %*% B))
        expect_identical(is.nan(X %*% B), unname(is.nan(M %*% B)))
        expect_identical(X %*% B[, 1L], unname(M %*% B[, 1L]))
    }

    ## A dense design respects the host's explicit matrix product choice.
    options(matprod = "internal")
    A <- matrix(c(h, 1, -h), 1L)
    expect_identical(design_matrix(A) %*% rep(1, 3L), A %*% rep(1, 3L))
})
