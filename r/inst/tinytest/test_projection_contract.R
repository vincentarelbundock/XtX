library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L, matprod = "default", xtx.structured = TRUE,
                   contrasts = c("contr.treatment", "contr.poly"))
    on.exit(options(old))

    ## At level b the first and third coefficients cancel, up to the error
    ## of a projection. Doubling the entries overflows both products in the
    ## second direction, but only level a has a genuinely infinite answer.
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
                ## (times 2^-10, for a finite sum of the magnitudes)
                mass <- abs(M * s * 2^-10) %*% abs(B)
                near <- function(got, j) {
                    expect_identical(colnames(got), if (length(j) > 1L) colnames(B)[j])
                    within_contract(unname(got) * 2^-10, unname(want[, j, drop = FALSE]) * 2^-10, mass[, j], 4)
                }
                expect_true(near(Z %*% B, 1:2))
                for (j in 1:2) expect_true(near(Z %*% B[, j], j))
                expect_true(near(Z %*% B[, 2:1], 2:1))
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

local({
    old <- options(xtx.threads = 1L, matprod = "default", xtx.structured = TRUE)
    on.exit(options(old))

    ## The first and penultimate rows cancel opposite overflowing products.
    ## The last row has a true overflow. Two half-quanta can lose q.
    n <- 8195L
    q <- 2^-1074
    m <- .Machine$double.xmax
    A <- matrix(c(0, 0, 1, 0, 0), n, 5L, byrow = TRUE)
    A[1L, ] <- A[n-1L, ] <- c(2, 2, 0, .5, .5)
    A[n, ] <- c(2, 0, 0, .5, .5)
    X <- design_matrix(A)
    B <- cbind(c(1, 1, 1, 0, 0), c(m, -m, 1, 2, 0), c(0, 0, 1, q, q))
    want <- matrix(1, n, 3L)
    want[1L, ] <- want[n-1L, ] <- c(4, 1, q)
    want[n, ] <- c(2, Inf, q)

    ## A late infinite response also meets an implicit zero. Finite
    ## responses on both sides must retain their own cancellation residuals.
    D <- design_matrix(~ 0 + f, data.frame(f = gl(2, 3)))
    j <- as.double(seq_len(131L))
    Y <- rbind(2^100, j, -2^100, -2^100, -j, 2^100)
    Y[1L, 130L] <- Inf
    scores <- rbind(j, -j)
    scores[, 130L] <- c(Inf, NaN)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        got <- unname(X %*% B)
        expect_identical(got[, 1:2], want[, 1:2])
        expect_true(within_contract(got[, 3L], want[, 3L], want[, 3L], 5, under = ifelse(want[, 3L] == q, q, 0)))
        got <- unname(crossprod(D, Y))
        expect_identical(got, unname(scores))
        expect_true(is.nan(got[2L, 130L]))
    }
})
