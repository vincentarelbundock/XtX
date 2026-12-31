## First-read prototype from the phase 7 experiment.
source("notes/dispatch/prototypes/pending.R")
library(XtX)
options(xtx.threads = 4L)
cat(find.package("XtX"), "\n")
con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE), config = list(threads = "4"))
for (n in c(300000L, 5000000L)) {
    DBI::dbExecute(con, sprintf(paste("CREATE OR REPLACE TABLE d AS SELECT (i%%2)::DOUBLE AS y,",
        "sin(i) AS x, cos(i) AS z, sin(i/7) AS a, cos(i/3) AS b FROM range(%d) t(i)"), n))
    X <- design_matrix(~x + z + a + b, con, table = "d")
    y <- with(X, y)
    beta <- seq_len(ncol(X)) / 10
    step <- function(batch) {
        mu <- with(X, plogis(X %*% beta))
        w <- mu * (1 - mu)
        u <- y - mu
        if (batch) {
            G <- pending_gram(X, w)
            r <- pending_rhs(X, u)
        } else {
            G <- crossprod(X, X * w)
            r <- crossprod(X, u)
        }
        solve(G, r)
    }
    count <- function(batch) {
        old <- options(xtx.remote_debug = TRUE)
        on.exit(options(old))
        statements <- 0L
        res <- withCallingHandlers(step(batch), message = function(m) {
            statements <<- statements + 1L
            invokeRestart("muffleMessage")
        })
        cat(n, if (batch) "merged" else "eager", statements, "statements\n")
        res
    }
    step(FALSE)
    stopifnot(isTRUE(all.equal(count(FALSE), count(TRUE), tolerance = 1e-10)))
    times <- matrix(0, 9, 2)
    for (i in 1:9) for (j in if (i %% 2) 1:2 else 2:1) {
        start <- Sys.time()
        step(j == 2)
        times[i, j] <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000
    }
    cat(n, "eager merged ms", apply(times, 2, median), "MAD", apply(times, 2, mad), "\n")
}
DBI::dbDisconnect(con, shutdown = TRUE)
