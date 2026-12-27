# OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript benchmark.R results.csv
library(XtX)
library(microbenchmark)
options(xtx.threads = 1L)
set.seed(83)
n <- 100000L
ws <- replicate(7L, runif(n), simplify = FALSE)

allocation <- function(f) {
    path <- tempfile()
    on.exit(unlink(path))
    Rprofmem(path)
    tryCatch(f(), finally = Rprofmem(NULL))
    sum(suppressWarnings(as.numeric(sub(" .*", "", readLines(path)))), na.rm = TRUE)
}

compare <- function(kind) {
    L <- switch(kind, repeated = 100L, slopes = 80L, poly = 60L, weak = 300L)
    d <- data.frame(
        a = factor(sample.int(L, n, TRUE)),
        b = factor(sample.int(L, n, TRUE)),
        g = factor(sample.int(L, n, TRUE)),
        x = rnorm(n)
    )
    if (kind == "weak") {
        d$b <- d$a
        mov <- sample.int(n, .03 * n)
        d$b[mov] <- sample(d$a, length(mov))
    }
    f <- switch(kind, slopes = ~ (a + b + g) * x, poly = ~ (a + b + g) * poly(x, 2), ~ a + b + g)
    X <- design_matrix(f, d)
    P <- design_prepare(X)
    run <- function(P, w) {
        A <- gram_operator(P, w)
        if (kind == "weak") return(A$diagonal)
        stopifnot(A$compact && is.null(A$cells))
        A$diagonal
    }
    invisible(run(P, ws[[1L]]))
    stopifnot(max(abs(run(P, ws[[2L]]) - run(design_prepare(X), ws[[2L]]))) < 1e-8)
    warm <- function() lapply(ws, function(w) run(P, w))
    cold <- function() run(design_prepare(X), ws[[1]])
    invisible(warm())
    bytes <- allocation(warm) / length(ws)
    serialized <- length(serialize(P$cells, NULL)) - length(serialize(design_prepare(X)$cells, NULL))
    gc()
    mt <- microbenchmark(cold = cold(), warm = warm(), times = 7L)
    tt <- tapply(mt$time / 1e6, mt$expr, median)
    data.frame(kind, n, p = ncol(X), cold_ms = tt[["cold"]], warm_ms = tt[["warm"]] / length(ws),
               warm_bytes = bytes, serialized_extra = serialized)
}
out <- do.call(rbind, lapply(c("repeated", "slopes", "poly", "weak"), compare))
print(out)
args <- commandArgs(TRUE)
if (length(args)) write.csv(out, args[1L], row.names = FALSE)
