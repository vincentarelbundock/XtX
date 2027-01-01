## DuckDB cluster scores from two designs can cancel at both stages (#43).
if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

if (requireNamespace("duckdb", quietly = TRUE)) local({
    log <- new.env(parent = emptyenv())
    old <- options(xtx.threads = 1L, xtx.sql_log = log)
    on.exit(options(old))
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
    ## The b slope in group 1 sums L + 1 - L. Across groups, the first
    ## mixed entry sums 1 + L - L. Neither reference relies on BLAS order.
    L <- 2^60
    obs <- data.frame(g = c(1, 1, 1, 1, 2, 3, 3, 4), f = c("a", "b", "b", "b", "a", "a", "a", "b"),
                      x = c(-1, 1, 1, 1, 1, -1, 1, -1), y = c(2, L, 1, -L, 1, 1, 2, 1),
                      z = c(-.25, 0, 0, 0, L, -L, 0, .5))
    DBI::dbExecute(con, "SET threads = 1")
    DBI::dbWriteTable(con, "obs", obs)
    designs <- list(X = design_matrix(~ 0 + f:x, con, table = "obs"),
                    Z = design_matrix(~ 0 + z, con, table = "obs"))
    scores <- function(X, Z, y) list(s = crossprod(X, y), t = crossprod(Z, y))
    finish <- function(s, t) list(meat = crossprod(s), mixed = crossprod(s, t))
    bind <- design_compile(scores, designs = c("X", "Z"), coefficients = NULL, fixed = "y")
    grouped <- bind(designs, fixed = list(y = "y"), by = "g")
    cluster <- bind(designs, fixed = list(y = "y"), by = "g", then = finish)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        DBI::dbExecute(con, paste("SET threads =", threads))
        for (out in list("s", c("t", "s"))) {
            got <- grouped(outputs = out)
            expect_equal(got$keys, 1:4)
            expect_identical(got$s, matrix(c(-2, 1, 1, 0, 1, 0, 0, -1), 4))
            if ("t" %in% out) expect_identical(got$t, matrix(c(-.5, L, -L, .5)))
        }
        meat <- cluster(outputs = "meat")$meat
        mixed <- cluster(outputs = "mixed")$mixed
        log$sql <- NULL
        both <- cluster(outputs = c("mixed", "meat"))
        expect_identical(length(log$sql), 1L)
        expect_identical(both$meat, meat)
        expect_identical(both$mixed, mixed)
        expect_identical(mixed, matrix(c(1, -1)))
        ## X'y = 0 and X'X = 4 I, so y is the OLS residual at zero
        ## and the unadjusted cluster covariance is meat / 16.
        expect_identical(meat / 16, matrix(c(.375, -.125, -.125, .125), 2))
    }
})
