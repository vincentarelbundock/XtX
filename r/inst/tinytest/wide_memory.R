## Run by test_wide_designs.R in a process of its own, whose memory it limits.
library(XtX)
gram_diagonal <- XtX:::gram_diagonal

## Designs whose dense matrix takes several times the memory that R may use here: an operation that builds it is an
## error, not only slower. The data are integers, so that every sum is exact, and the answers are identities that need
## no matrix: the adjoint, t(b) G b as a sum over the rows, and the sum over a partition of the rows.
local({
    set.seed(5)
    n <- 60000L
    d <- data.frame(f = gl(4000L, 1L, n), h = factor(sample(3000L, n, TRUE), 1:3000), x = sample(-3:3, n, TRUE) * 1)
    few <- data.frame(f = factor(sample(800L, n, TRUE), 1:800), k = factor(sample(3L, n, TRUE), 1:3), x = d$x)
    y <- sample(-5:5, n, TRUE) * 1
    w <- sample(0:3, n, TRUE) * 1
    key <- sample(3L, n, TRUE)
    ## (R ignores a limit below the size that triggers its next collection, which is small in a new process)
    mem.maxVSize(gc()[2L, 2L] + 250) # (MB; the dense matrices take 3200 and 730)
    expect_error(matrix(0, n, 1000L), "memory|allocate")

    D <- design_matrix(~ f + h + x, d)
    b <- sample(-2:2, ncol(D), TRUE) * 1
    Db <- as.vector(D %*% b)
    level <- function(f, b) c(0, b)[as.integer(f)]
    expect_identical(Db, b[1L] + level(d$f, b[2:4000]) + level(d$h, b[4001:6999]) + d$x * b[7000L])
    Dy <- as.vector(crossprod(D, w * y))
    expect_identical(Dy[2:4000], as.vector(rowsum(w * y, d$f))[-1L])
    expect_identical(sum(Dy * b), sum(w * y * Db))
    expect_identical(as.vector(crossprod(w * D, y)), Dy)
    expect_identical(sum(colSums(D) * b), sum(Db))
    expect_identical(as.vector(design_statistic(D, "sum", by = key) %*% b), as.vector(rowsum(Db, key)))
    ## (the columns of dummies are their own squares)
    expect_identical(unname(gram_diagonal(D, w))[-7000L], unname(colSums(w * D))[-7000L])

    D <- design_matrix(~ f * x + k, few)
    b <- sample(-2:2, ncol(D), TRUE) * 1
    G <- crossprod(D, weights = w)
    expect_identical(sum(b * (G %*% b)), sum(w * as.vector(D %*% b)^2))
    expect_identical(unname(diag(G)), unname(gram_diagonal(D, w)))
    expect_identical(as.vector(gram_operator(D, w)$mult(b)), as.vector(G %*% b))
    expect_identical(sum(b * (crossprod(D) %*% b)), sum(as.vector(D %*% b)^2))
    parts <- lapply(1:3, function(k) crossprod(D[key == k, ], weights = w[key == k]))
    expect_identical(Reduce(`+`, parts), G)
    again <- sample(n)
    expect_identical(crossprod(design_matrix(~ f * x + k, few[again, ]), weights = w[again]), G)
})
