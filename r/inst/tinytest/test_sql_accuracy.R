if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

if (requireNamespace("duckdb", quietly = TRUE)) local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
    h <- 2^-27
    d <- data.frame(x = c(1 - h, 1, 1, 1, 1), w = c(1 + h, -1, 1e20, 1, -1e20),
                    g = c(1, 1, 2, 2, 2), i = 1:5)
    DBI::dbWriteTable(con, "obs", d)
    X <- design_matrix(~ x, con, table = "obs")
    moments <- function(X, w) {
        list(score = crossprod(X, w), total = sum(w), gram = crossprod(X, X * w))
    }
    scores <- function(X, w) list(score = crossprod(X, w), plain = crossprod(X, w * 0 + 1))
    finish <- function(plain, score) list(mixed = crossprod(plain, score))
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        DBI::dbExecute(con, paste("SET threads =", threads))
        grouped <- design_prepare(moments, X, coefficients = NULL, fixed = list(w = "w"), by = "g")
        z <- grouped()
        expect_identical(as.numeric(z$total), c(h, 1))
        expect_identical(as.numeric(z$score), c(h, 1, -h*h, 1))
        expect_identical(z$score, grouped(outputs = "score")$score)
        expect_identical(z$gram, grouped(outputs = "gram")$gram)
        expect_identical(as.numeric(z$gram[, 1, 2]), c(-h*h, 1))

        ## One observation per group makes the outer product itself a
        ## cancellation test, independent of the grouped sums.
        outer <- design_prepare(scores, X, coefficients = NULL, fixed = list(w = "w"),
                                by = "i", then = finish)
        expect_identical(outer()$mixed[1, 1], 1 + h)
    }
})
