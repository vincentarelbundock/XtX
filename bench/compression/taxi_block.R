## Run from the repository root on the 2012 dbreg taxi Parquet files.
## A fresh design per fit, one warmup, then three alternating paired trials.
library(XtX)
library(dbreg)
options(xtx.threads = 1L)

benchmark <- function() {
    con <- DBI::dbConnect(duckdb::duckdb(), config = list(threads = "4", memory_limit = "256MB"))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbExecute(con, "
        CREATE VIEW taxi AS
        SELECT *, CAST(month AS VARCHAR) AS m, passenger_count + 1.0 AS w
        FROM read_parquet('cache/dbreg-taxi/nyc-taxi/**/*.parquet')
    ")
    cells <- function(kind) {
        log <- new.env()
        old <- options(xtx.sql_log = log)
        on.exit(options(old))
        D <- design_matrix(~ fare_amount + passenger_count + m + vendor_name, con, table = "taxi")
        y <- with(D, tip_amount)
        w <- with(D, w)
        a <- switch(kind,
            weighted = design_cells(D, w = w, wy = w * y, ww = w * w,
                                    wwy = w * w * y, wwyy = w * w * y * y),
            cluster = design_cells(D, y = y, by = "month"),
            hc1 = design_cells(D, y = y, yy = y * y)
        )
        X <- a$X
        totals <- a$totals
        mass <- if (kind == "weighted") totals$w else a$n
        response <- if (kind == "weighted") totals$wy else totals$y
        R <- chol(crossprod(X, X * mass))
        beta <- solve(R, solve(t(R), crossprod(X, response)))
        eta <- drop(X %*% beta)
        if (kind == "cluster") {
            scores <- rowsum(X * (response - mass * eta), a$by)
            stopifnot(nrow(scores) == 12L)
            meat <- crossprod(scores)
        } else {
            rss <- if (kind == "weighted") totals$wwyy - 2 * eta * totals$wwy + eta^2 * totals$ww else
                totals$yy - 2 * eta * totals$y + eta^2 * a$n
            meat <- crossprod(X, X * rss)
        }
        V <- chol2inv(R)
        N <- sum(a$n)
        ## The zero-row schema probe is separate from data queries.
        stopifnot(length(log$sql) == 1L, grepl("GROUP BY", log$sql[[1L]]))
        ## The full-year panel has 12 month clusters.
        correction <- if (kind == "cluster") {
            (12 / 11) * (N - 1) / (N - ncol(D))
        } else {
            N / (N - ncol(D))
        }
        se <- sqrt(diag(V %*% meat %*% V) * correction)
        c(drop(beta)[2:3], se[2:3])
    }
    reference <- function(kind) {
        fit <- dbreg(tip_amount ~ fare_amount + passenger_count | m + vendor_name,
            conn = con, table = "taxi", strategy = "compress",
            vcov = if (kind == "cluster") ~month else "hc1",
            weights = if (kind == "weighted") "w" else NULL
        )
        c(coef(fit), sqrt(diag(as.matrix(vcov(fit))))[2:3])
    }
    fits <- list(XtX = cells, dbreg = reference)
    for (kind in c("hc1", "weighted", "cluster")) {
        times <- matrix(0, 4, 2, dimnames = list(NULL, names(fits)))
        for (i in 1:4) {
            results <- list()
            for (j in if (i %% 2) 1:2 else 2:1) {
                start <- proc.time()[3]
                results[[j]] <- fits[[j]](kind)
                times[i, j] <- proc.time()[3] - start
            }
            stopifnot(max(abs(results[[1]] - results[[2]])) < 1e-8)
        }
        print(data.frame(model = kind, t(apply(times[-1, ], 2, median))))
    }
}
benchmark()
