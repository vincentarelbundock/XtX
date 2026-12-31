# Swap only changed functions, inside a disposable process. Keep the same
# numerical library, inputs and R runtime. Clear rewritten calls after
# switching since they embed function objects.
library(XtX)
library(microbenchmark)
options(xtx.threads = as.integer(Sys.getenv("OMP_NUM_THREADS", "1")))
ns <- asNamespace("XtX")
changed <- c("xtx_graph_add", "xtx_graph_run", "xtx_block_product", "xtx_block_cross",
             "xtx_plan_steps", "xtx_block_record")
args <- commandArgs(TRUE)
if (args[1L] == "save") {
    saveRDS(mget(changed, ns), args[2L])
    quit()
}
variants <- list(base = readRDS(args[2L]), new = mget(changed, ns))
switch_code <- function(v) {
    cache <- XtX:::xtx_block_cache
    cache$entries <- list()
    for (key in changed) assignInNamespace(key, variants[[v]][[key]], "XtX")
}
set.seed(37)
run <- function(n, p, rounds) {
    X <- matrix(rnorm(n * p), n)
    y <- rnorm(n)
    D <- design_matrix(X)
    fs <- list(eager = function() crossprod(X),
               fused = function() design_fuse({crossprod(X)}),
               assigned = function() design_fuse({g <- crossprod(X); g}),
               rhs = function() design_fuse({crossprod(X, y)}),
               eager_rhs = function() crossprod(X, y),
               wrapped = function() crossprod(D))
    if (p <= 32L) {
        z <- X
        z[1L, 1L] <- Inf
        S <- design_matrix(~ x * f, data.frame(x = X[, 1L], f = factor(seq_len(n) %% 4L)))
        fs <- c(fs, list(
            unsupported = function() design_fuse({cumsum(y)}),
            reduced = function() design_fuse({list(diag(crossprod(X)), crossprod(X, y))}),
            nonfinite = function() design_fuse({list(diag(crossprod(z)), crossprod(z, y))}),
            mixed = function() design_fuse({list(diag(crossprod(X)), crossprod(S, y))}),
            structured = function() design_fuse({crossprod(S)}),
            explicit = function() design_fuse({g <- crossprod(X); list(g, diag(g))}),
            many = function() design_fuse({
                g <- crossprod(X)
                list(g, diag(g), g + 1, g + 2, g + 3, g + 4, g + 5, g + 6, g + 7, g + 8)
            })))
    }
    if (args[1L] == "check") fs <- fs[c("eager", "fused", "mixed", "explicit", "many")]
    switch_code(1L)
    results <- lapply(fs, function(f) f())
    switch_code(2L)
    for (j in seq_along(fs)) stopifnot(isTRUE(all.equal(results[[j]], fs[[j]]())))
    stopifnot(identical(results$eager, results$fused))
    if ("rhs" %in% names(results)) stopifnot(identical(results$eager_rhs, results$rhs))
    times <- array(NA_real_, dim = c(2L, length(fs), rounds))
    k <- if (n == 16L) 10L else 1L
    for (i in seq_len(rounds)) {
        ord <- sample(seq_along(fs))
        for (v in sample(1:2)) {
            switch_code(v)
            for (j in ord) {
                f <- fs[[j]]
                f()
                t <- get_nanotime()
                for (h in seq_len(k)) f()
                times[v, j, i] <- (get_nanotime() - t) / 1000 / k
            }
        }
    }
    res <- t(apply(times, 1:2, median))
    out <- data.frame(n, p, mode = names(fs), rounds,
                      base_us = round(res[, 1], 2), new_us = round(res[, 2], 2),
                      ratio = round(res[, 2] / res[, 1], 3))
    write.table(out, stdout(), sep = ",", row.names = FALSE, col.names = FALSE, quote = FALSE)
}
cat("n,p,mode,rounds,base_us,new_us,ratio\n")
if (args[1L] == "check") {
    run(32768L, 32L, 121L)
    quit()
}
run(16L, 4L, 41L)
run(32768L, 32L, 41L)
run(128L, 768L, 51L)
run(1024L, 1024L, 15L)
