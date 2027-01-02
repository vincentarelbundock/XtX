library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE, xtx.implicit_contrasts = TRUE,
                   matprod = "default", contrasts = c("contr.treatment", "contr.poly"))
    on.exit(options(old))

    d <- data.frame(f = gl(3, 3), x = rep(1:3, each = 3L))
    changed <- d[c(4:6, 1:3, 7:9), ]
    changed$x <- rep(c(4L, -1L, 2L), each = 3L)
    ## The opposing powers multiply identical rows. Remove them in the
    ## dense reference so summing in binary64 cannot lose the residual.
    w <- c(2^100, 1, -2^100, 2^100, -2, -2^100, 0, 0, 0)
    residual <- c(0, 1, 0, 0, -2, 0, 0, 0, 0)
    unit <- rep(1, 9)
    keep <- c(2L, 1L, 2L)
    overflow <- replace(w, 7:8, .Machine$double.xmax)

    check <- function(D, M) {
        j <- if (ncol(M) == 4L) c(4L, keep) else keep
        scores <- function(X) {
            ## Only the numeric column by itself has the error of a dot product.
            A <- M[, j]
            expect_true(within_contract(crossprod(X[, j], w), base::crossprod(A, residual),
                                        base::crossprod(abs(A), abs(w)), ifelse(colnames(A) == "x", 520, 0)))
            ## The omitted third level overflows. Its value must not
            ## affect either occurrence of a requested level.
            A <- M[, keep]
            expect_identical(crossprod(X[, keep], overflow), base::crossprod(A, residual))
            ## A nonfinite response still multiplies every structural zero.
            for (value in c(Inf, NA_real_, NaN)) {
                y <- replace(unit, 1L, value)
                expect_identical(crossprod(X[, keep], y), base::crossprod(A, y))
            }
        }
        scores(D)
        expect_identical(crossprod(D, unit), base::crossprod(M, unit))
        scores(D)
        scores(unserialize(serialize(D, NULL)))
        options(xtx.structured = FALSE)
        on.exit(options(xtx.structured = TRUE))
        scores(D)
    }

    for (fo in list(~ 0 + f + x, ~ 0 + x:f)) {
        D <- design_matrix(fo, d)
        check(D, model.matrix(fo, d))
        R <- XtX:::design_replace(D, list(f = changed$f, x = changed$x))
        check(R, model.matrix(fo, changed))
    }
})

## These terms round differently with a change of accumulation tree.
## Warming a validation cache must not change the tree for this call.
local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE, xtx.implicit_contrasts = TRUE)
    on.exit(options(old))
    d <- data.frame(f = gl(2L, 4L), x = rep(1, 8L))
    X <- design_matrix(~ 0 + f + x, d)
    S <- X[, c(3L, 1L)]
    y <- c(1, 2^-53, 2^-106, 0, 0, 0, 2^-107, 0)
    cold <- crossprod(S, y)
    crossprod(X, rep(1, 8L))
    expect_identical(crossprod(S, y), cold)
    expect_true(all(abs(cold - 1) <= .Machine$double.eps))
})

## The product a:b has no values in place. The projection of a row needs it
## before the score does.
local({
    n <- 4096L
    d <- data.frame(a = 2, b = as.numeric(seq_len(n)))
    D <- design_matrix(~ 0 + a:b, d)
    score <- function(X, b) {
        eta <- as.vector(X %*% b)
        list(s = crossprod(X, eta))
    }
    got <- design_prepare(score, D, coefficients = "b")(b = 1)
    expect_equal(as.vector(got$s), sum((d$a * d$b)^2), tolerance = 1e-12)
})
