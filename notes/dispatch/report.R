# Launch in a fresh Linux process per cell. Set R_LIBS for the build and
# OMP_NUM_THREADS and the BLAS thread budget to the same value before launch.
# Rscript notes/dispatch/report.R main plain f
# build: main, pr, current. route: plain, block (references only).
# case: f, fg, 128, 512, leverage, gramdiag, small, db [rows].
library(XtX)
args <- commandArgs(TRUE)
build <- match.arg(args[1], c("main", "pr", "current"))
route <- match.arg(args[2], c("plain", "block"))
tag <- match.arg(args[3], c("f", "fg", "128", "512", "leverage", "gramdiag", "small", "db", "logit"))
current <- build == "current"
if (build == "pr") {
    # The reference branch made both kernels internal.
    quadratic_diagonal <- XtX:::quadratic_diagonal
    gram_diagonal <- XtX:::gram_diagonal
}
t <- as.integer(Sys.getenv("OMP_NUM_THREADS"))
stopifnot(t > 0L, !(current && route == "block"))
options(xtx.threads = t)
message("XtX ", find.package("XtX"), " threads ", t, " BLAS ", sessionInfo()$BLAS)

# Process resident peak includes input construction, interpreter and libraries.
rss <- function(field) {
    entry <- grep(paste0("^", field, ":"), readLines("/proc/self/status"), value = TRUE)
    as.numeric(strsplit(entry, "[[:space:]]+")[[1]][2]) / 1024
}

set.seed(33)
n <- switch(tag, logit = 20000L, "128" = 20000L, "512" = 4000L, small = 100L,
            db = if (length(args) > 3L) as.integer(args[4]) else 300000L, 200000L)
if (tag == "db") {
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE), config = list(threads = as.character(t)))
    invisible(DBI::dbExecute(con, sprintf(paste(
        "CREATE TABLE obs AS SELECT sin(i * 0.1) AS x, cos(i * 0.3) AS z,",
        "CAST(i %% 5 AS VARCHAR) AS f, sin(i * 0.7) AS y, CAST(i %% 211 AS INTEGER) AS cl",
        "FROM range(%d) AS r(i)"), n)))
    X <- design_matrix(~ x + z + f, con, table = "obs")
    y <- with(X, y)
    cl <- if (current) with(X, cl) else "cl"
} else {
    if (tag %in% c("128", "512", "small", "logit")) {
        p <- if (tag == "small") 4L else if (tag == "logit") 128L else as.integer(tag)
        X <- design_matrix(matrix(rnorm(n * p), n))
    } else {
        d <- data.frame(x = rnorm(n), f = factor(sample(100, n, TRUE)), g = factor(sample(30, n, TRUE)))
        X <- design_matrix(if (tag == "fg") ~ x + f + g else ~ x + f, d)
    }
    y <- rnorm(n)
    cl <- sample(211, n, TRUE)
}
if (tag == "logit") {
    b0 <- rnorm(ncol(X)) / 30
    y <- as.numeric(y > 0)
}
if (tag == "leverage") V0 <- solve(crossprod(X))

report <- function(X, y, cl) {
    G <- crossprod(X)
    r <- crossprod(X, y)
    V <- solve(G)
    b <- V %*% r
    e <- y - X %*% b
    h <- if (current) rowSums((X %*% V) * X) else quadratic_diagonal(X, V)
    hc1 <- V %*% crossprod(X * e) %*% V
    hc3 <- V %*% crossprod(X * (e / (1 - h))) %*% V
    S <- if (current) rowsum(X * e, cl) else design_statistic(X * e, "sum", by = cl)
    list(b = b, hc1 = hc1, hc3 = hc3, cr0 = V %*% crossprod(S) %*% V)
}
operation <- switch(tag,
    logit = function() {
        m <- plogis(X %*% b0)
        list(G = crossprod(X, X * (m * (1 - m))), r = crossprod(X, y - m))
    },
    leverage = if (current) function() rowSums((X %*% V0) * X) else function() quadratic_diagonal(X, V0),
    gramdiag = if (current) function() colSums(X^2) else function() gram_diagonal(X),
    small = function() solve(crossprod(X), crossprod(X, y)),
    function() report(X, y, cl)
)
run <- if (route == "block") function() design_fuse({ operation() }) else operation
invisible(gc())
base <- rss("VmRSS")
warm <- unlist(run(), use.names = FALSE)
stopifnot(length(warm) > 0, all(is.finite(warm)))
if (tag == "leverage") stopifnot(abs(sum(warm) - ncol(X)) < 1e-6)
invisible(gc())
batch <- if (tag == "small") 50L else 1L
times <- numeric(7)
for (i in seq_along(times)) {
    start <- Sys.time()
    for (j in seq_len(batch)) run()
    times[i] <- 1000 * as.numeric(difftime(Sys.time(), start, units = "secs")) / batch
}
peak <- rss("VmHWM")
statements <- scans <- NA_integer_
if (tag == "db") {
    # Replay one warm call's SQL outside timing. Count physical scans of the
    # table, excluding CTE references and the queries to discover levels.
    log <- new.env()
    old <- options(xtx.sql_log = log)
    invisible(unlist(run()))
    options(old)
    statements <- length(log$sql)
    scans <- sum(vapply(log$sql, function(sql) {
        plan <- DBI::dbGetQuery(con, paste("EXPLAIN (ANALYZE, FORMAT JSON)", sql))[[2]][1]
        hits <- gregexpr('"(?:operator_type|type)"\\s*:\\s*"TABLE_SCAN"', plan, perl = TRUE)
        length(regmatches(plan, hits)[[1]])
    }, integer(1)))
    DBI::dbDisconnect(con, shutdown = TRUE)
    stopifnot(statements > 0, scans > 0)
}
# Language, build, route, case, threads, rows, median ms, peak MiB, pre-call
# MiB, statements, table scans, squared norm of all outputs for spot checks.
cat("R", build, route, tag, t, n, median(times), peak, base, statements, scans, sum(warm^2), "\n")
