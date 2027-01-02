if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, xtx.fe_center = TRUE, xtx.remote_center = TRUE)
    on.exit(options(old))

    ## Both shifts are 2s. The coefficient of a in the shifted a:x:z
    ## column is 4s^2. At s = 2^-540 it rounds to zero even though
    ## multiplying a by that coefficient gives a representable result.
    a <- rep(c(1, -1), 4) * 2^500
    for (s in c(2^-500, 2^-540)) {
        x <- rep(c(1, 1, 3, 3), 2) * s
        z <- rep(c(1, 3), each = 4) * s
        D <- design_matrix(~ a + a:x + a:z + a:x:z, data.frame(a, x, z))
        moved <- XtX:::xtx_p_center(D)
        if (s == 2^-540) {
            expect_null(moved)
        } else {
            expect_identical(moved$T[2, 5], 2^-998)
            expected <- a * (x - 2*s) * (z - 2*s)
            expect_identical(as.vector(as.matrix(moved$x)[, 5]), expected)
        }
    }

    ## Each group has its own intercept and slope, with no global intercept.
    mu <- 2^16
    i <- rep(1:2, 4)
    u <- rep(c(-3, -1, 1, 3), each = 2)
    d <- data.frame(f = c("A", "B")[i], x = mu + u, y = c(3, -5)[i] + c(2, -3)[i] * u)
    Tm <- diag(4)
    Tm[1, 3] <- Tm[2, 4] <- -mu
    beta <- c(3 - 2*mu, -5 + 3*mu, 2, -3)
    check <- function(D, y) {
        moved <- XtX:::xtx_p_center(D)
        expect_identical(moved$T, Tm)
        expect_identical(unname(crossprod(moved$x)), diag(c(4, 4, 20, 20)))
        fit <- qr(D)
        expect_equal(fit$rank, 4L)
        got <- as.vector(qr.coef(fit, y))
        expect_true(length(got) == 4L && all(abs(got - beta) <= sqrt(.Machine$double.eps) * abs(beta)))
    }
    check(design_matrix(~ 0 + f + f:x, d), d$y)
    check(design_blocks(list(
        list(names = c("A", "B"), codes = i),
        list(names = c("Ax", "Bx"), codes = i, values = list(d$x))
    ), n = nrow(d)), d$y)
    expect_null(XtX:::xtx_p_center(design_matrix(~ 0 + f:x, d)))
    if (at_home() && requireNamespace("duckdb", quietly = TRUE)) {
        con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
        on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
        DBI::dbWriteTable(con, "observations", d)
        check(design_matrix(~ 0 + f + f:x, con, table = "observations"), "y")
    }
})
