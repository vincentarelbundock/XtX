## Run from the repository root on the 2012 dbreg taxi Parquet files.
## A fresh design per fit, one warmup, then three alternating paired trials.
library(XtX)
library(dbreg)

benchmark <- function() {
    con <- DBI::dbConnect(duckdb::duckdb(), config = list(threads = "4", memory_limit = "256MB"))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbExecute(con, "
        CREATE VIEW taxi AS
        SELECT *, CAST(month AS VARCHAR) AS m, passenger_count + 1.0 AS w
        FROM read_parquet('cache/dbreg-taxi/nyc-taxi/**/*.parquet')
    ")
    graph <- function(kind) {
        log <- new.env()
        old <- options(xtx.sql_log = log)
        on.exit(options(old))
        D <- design_matrix(~ fare_amount + passenger_count + m + vendor_name, con, table = "taxi")
        y <- with(D, tip_amount)
        w <- with(D, w)
        g <- design_groups(D, "month")
        out <- design_fuse({
            A <- if (kind == "weighted") crossprod(D, w * D) else crossprod(D)
            b <- if (kind == "weighted") crossprod(D, w * y) else crossprod(D, y)
            R <- chol(A)
            beta <- solve(R, solve(t(R), b))
            e <- y - D %*% beta
            meat <- switch(kind,
                cluster = crossprod(crossprod(g, e * D)),
                weighted = crossprod(D, (w * e)^2 * D),
                hc1 = crossprod(D, e^2 * D)
            )
            list(beta = beta, R = R, meat = meat)
        }, compress = TRUE)
        V <- chol2inv(out$R)
        N <- nrow(D)
        ## The zero-row schema probe is separate from data queries.
        stopifnot(length(log$sql) == 1L, grepl("GROUP BY", log$sql[[1L]]))
        ## The full-year panel has 12 month clusters.
        correction <- if (kind == "cluster") {
            (12 / 11) * (N - 1) / (N - ncol(D))
        } else {
            N / (N - ncol(D))
        }
        se <- sqrt(diag(V %*% out$meat %*% V) * correction)
        c(drop(out$beta)[2:3], se[2:3])
    }
    reference <- function(kind) {
        fit <- dbreg(tip_amount ~ fare_amount + passenger_count | m + vendor_name,
            conn = con, table = "taxi", strategy = "compress",
            vcov = if (kind == "cluster") ~month else "hc1",
            weights = if (kind == "weighted") "w" else NULL
        )
        c(coef(fit), sqrt(diag(as.matrix(vcov(fit))))[2:3])
    }
    fits <- list(XtX = graph, dbreg = reference)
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
