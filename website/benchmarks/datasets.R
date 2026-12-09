# The four kinds of data of the benchmarks, shared by workflow.R (the
# performance page) and bench/ols (the least squares comparison). Each has a
# formula `f`, a short `key` (for file names), and `make(n)`, which draws n
# rows of the variables on the right-hand side; the caller adds the response
# and any clusters. Factors keep all their levels, so that new data drawn
# with make() give a matrix with the same columns.
fac <- function(k, n) factor(sample(sprintf("l%02d", seq_len(k)), n, TRUE), levels = sprintf("l%02d", seq_len(k)))
nums <- function(k, n) setNames(as.data.frame(matrix(rnorm(n * k), n, k)), paste0("x", seq_len(k)))
datasets <- list(
    # 92 columns, all but two of them dummies
    "Many factors" = list(
        key = "many_factors",
        f = y ~ x1 + f1 + f2 + f3 + f4 + f5,
        make = function(n) data.frame(nums(1, n), f1 = fac(50, n), f2 = fac(20, n), f3 = fac(10, n),
                                      f4 = fac(10, n), f5 = fac(5, n))),
    # 28 columns, 22 of them dummies or their interactions with x1
    "Mixed" = list(
        key = "mixed",
        f = y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2,
        make = function(n) data.frame(nums(5, n), f1 = fac(10, n), f2 = fac(5, n))),
    # 15 columns
    "Few factors" = list(
        key = "few_factors",
        f = reformulate(c(paste0("x", 1:10), "f1"), "y"),
        make = function(n) data.frame(nums(10, n), f1 = fac(5, n))),
    # 28 columns, no zeros to skip
    "Numeric only" = list(
        key = "numeric",
        f = reformulate(paste0("x", 1:27), "y"),
        make = function(n) nums(27, n)))
