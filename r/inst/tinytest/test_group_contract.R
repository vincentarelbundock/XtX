if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    moments <- function(X, u, w) list(score = crossprod(X, u), gram = crossprod(X, X * w))
    key <- rep(1:2, 16385L)
    x <- ifelse(key == 1L, 3, 2^-80)
    g <- design_groups(matrix(x), key)
    X <- design_blocks(list(list(names = "one"), list(names = c("a", "b"), codes = g, values = list(x))),
                       n = length(x))
    step <- design_prepare(moments, X, coefficients = NULL, rows = c("u", "w"), by = g)
    u <- sin(seq_along(x))
    ## Group 1 cancels to one row. In group 2 the weighted square is
    ## subnormal and must be checked by exact replay.
    w <- numeric(length(x))
    w[c(1, length(x) / 2, length(x) - 1)] <- c(2^100, 1, -2^100)
    w[2] <- 2^-900
    bits <- function(z) writeBin(as.double(z), raw())
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        full <- step(u = u, w = w)
        expect_identical(unname(full$gram[1, , ]), rbind(c(1, 3, 0), c(3, 9, 0), c(0, 0, 0)))
        expect_identical(unname(full$gram[2, , ]), rbind(c(2^-900, 0, 2^-980), c(0, 0, 0), c(2^-980, 0, 2^-1060)))
        for (name in c("score", "gram")) {
            only <- step(u = u, w = w, outputs = name)[[name]]
            expect_identical(bits(only), bits(full[[name]]))
        }
    }
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    key <- c(20, 10, 20, 10, 30, 30)
    X <- matrix(as.double(0:11), 6L, 2L)
    w <- c(.5, 1, 1.5, 2.5, .25, .75)
    g <- design_groups(X, key)
    h <- design_groups(X, rep(1:2, 3))
    ref <- function(by) {
        numerator <- design_statistic(X * w, "sum", by = by)
        denominator <- design_statistic(w, "sum", by = by)
        numerator / as.vector(denominator)
    }
    a <- ref(g)
    b <- ref(h)

    ## Both sums use the same membership. A repeated grouping in a list
    ## also keeps its name and its original position.
    calls <- 0L
    count <- function() calls <<- calls + 1L
    ns <- asNamespace("XtX")
    suppressMessages(trace("xtx_key_groups", tracer = as.call(list(count)), print = FALSE, where = ns))
    on.exit(suppressMessages(untrace("xtx_key_groups", where = ns)), add = TRUE)
    expect_identical(unname(design_statistic(X, "mean", by = key, weights = w)), unname(a))
    expect_identical(calls, 1L)
    calls <- 0L
    expect_identical(design_statistic(X, "mean", by = g, weights = w), a)
    got <- design_statistic(X, "mean", by = list(first = g, second = h, again = g), weights = w)
    expect_identical(got, list(first = a, second = b, again = a))
    expect_identical(calls, 0L)
})
