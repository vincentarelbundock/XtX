# Run with Rscript website/benchmarks/dev/dbreg.R [rows] [rounds]
# Benchmark only. Use the installed dbreg internals so the solver, rank
# threshold, RSS and finite-sample corrections are identical in both arms.
library(XtX)
library(dbreg)

fit_ols <- getFromNamespace("fit_ols", "dbreg")
compute_vcov <- getFromNamespace("compute_vcov", "dbreg")
gen_coeftable <- getFromNamespace("gen_coeftable", "dbreg")

xtx_fit <- function(con, method, pushdown = FALSE) {
    within <- method == "within"
    D <- design_matrix(if (within) ~ 0 + x + z else ~ x + z, con, table = "d")
    y <- with(D, y)
    if (within || method == "cluster") g <- design_groups(D, "worker")
    moments <- design_fuse({
        Z <- cbind(D, y)
        if (within) Z <- Z - g %*% design_statistic(Z, "mean", by = g)
        list(S = crossprod(Z), groups = if (within) g$G)
    })
    S <- moments$S
    vars <- colnames(D)
    dimnames(S) <- rep(list(c(vars, "y")), 2)
    fit <- fit_ols(S, "y", vars, drop_collinear = TRUE)
    kept <- fit$x
    n <- nrow(D)
    p <- length(kept) + if (within) moments$groups else 0
    df <- max(n - p, 1)
    meat <- NULL
    if (method %in% c("hc1", "cluster")) {
        X <- if (identical(kept, vars)) D else D[, kept, drop = FALSE]
        e <- y - X %*% fit$coef
        if (method == "hc1") {
            meat <- crossprod(X, weights = e * e)
        } else if (pushdown) {
            reduced <- design_fuse({list(meat = crossprod(crossprod(g, e * X)), groups = g$G)})
            meat <- reduced$meat
            attr(meat, "n_clusters") <- reduced$groups
        } else {
            scores <- design_fuse({crossprod(g, e * X)})
            meat <- crossprod(scores)
            attr(meat, "n_clusters") <- nrow(scores)
        }
    }
    V <- compute_vcov(if (within) "iid" else method, if (within) "demean" else "moments",
                      fit$bread, fit$rss, df, n, p, meat = meat)
    gen_coeftable(fit$coef, V, df)
    list(beta = as.numeric(fit$coef), covariance = unname(as.matrix(V)))
}

dbreg_fit <- function(con, method) {
    within <- method == "within"
    fit <- dbreg(if (within) y ~ x + z | worker else y ~ x + z, conn = con, table = "d",
                 strategy = if (within) "demean" else "moments",
                 cluster = if (method == "cluster") "worker" else NULL,
                 vcov = if (method == "hc1") "hc1" else "iid")
    list(beta = as.numeric(coef(fit)), covariance = unname(as.matrix(vcov(fit))))
}

benchmark <- function(n = 10000000L, rounds = 6L) {
    stopifnot(n >= 200L, n %% 20L == 0L, rounds >= 1L)
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con))
    DBI::dbExecute(con, "SET threads = 8")
    DBI::dbExecute(con, "SELECT setseed(0.42)")
    DBI::dbExecute(con, sprintf(paste(
        "CREATE TABLE d AS SELECT *, 2*x - z + random() + (worker%%11)*0.1 AS y",
        "FROM (SELECT (i%%%d)::INT AS worker, random() AS x, random() AS z FROM range(%d) t(i))"
    ), n %/% 20L, n))
    print(sapply(c("XtX", "dbreg", "duckdb"), function(x) as.character(packageVersion(x))))
    for (method in c("iid", "hc1", "cluster", "within")) {
        runs <- list(XtX = function() xtx_fit(con, method), dbreg = function() dbreg_fit(con, method))
        if (method == "cluster") runs$XtX_SQL <- function() xtx_fit(con, method, TRUE)
        times <- matrix(NA_real_, rounds, length(runs), dimnames = list(NULL, names(runs)))
        orders <- if (length(runs) == 2L) list(1:2, 2:1) else
            list(1:3, 3:1, c(2,3,1), c(1,3,2), c(3,1,2), c(2,1,3))
        for (i in 0:rounds) {
            results <- list()
            for (j in orders[[1L + (i %% length(orders))]]) {
                gc()
                start <- proc.time()[["elapsed"]]
                value <- runs[[j]]()
                elapsed <- proc.time()[["elapsed"]] - start
                results[[names(runs)[j]]] <- value
                if (i > 0) times[i, j] <- elapsed
            }
            for (value in results) {
                for (field in names(value)) {
                    stopifnot(isTRUE(all.equal(value[[field]], results$dbreg[[field]],
                                               check.attributes = FALSE, tolerance = 1e-7)))
                }
            }
        }
        print(method)
        print(times)
        print(apply(times, 2, median))
    }
}
do.call(benchmark, as.list(as.integer(commandArgs(TRUE))))
