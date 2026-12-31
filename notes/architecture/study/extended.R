# One process per build and thread budget. See extended.md for replay.
args <- commandArgs(TRUE)
if (!length(args) || length(args) > 4L) stop("extended.R THREADS [REPS [SEED [FAMILY]]]")
threads <- as.integer(args[1])
reps <- if (length(args) > 1L) as.integer(args[2]) else 3L
seed <- if (length(args) > 2L) as.integer(args[3]) else 73191L
only <- if (length(args) > 3L) args[4] else "all"
stopifnot(threads >= 1L, reps >= 1L, is.finite(seed))
options(xtx.threads = threads, contrasts = c("contr.treatment", "contr.poly"))
suppressPackageStartupMessages(library(XtX))
fast <- requireNamespace("microbenchmark", quietly = TRUE)
clock <- if (fast) microbenchmark::get_nanotime else function() proc.time()[3] * 1e9
dll <- getLoadedDLLs()[["XtX"]][["path"]]
if (nzchar(Sys.getenv("XTX_EXPECT"))) stopifnot(startsWith(dll, normalizePath(Sys.getenv("XTX_EXPECT"))))
build <- Sys.getenv("BUILD", basename(Sys.getenv("XTX_EXPECT", "local")))
message("XtX ", dll, " threads ", threads, " BLAS ", sessionInfo()$BLAS,
        " clock ", if (fast) "get_nanotime" else "proc.time")
peak <- function() {
    if (!file.exists("/proc/self/status")) return(NA_real_)
    line <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
    if (length(line)) as.numeric(strsplit(line, "[[:space:]]+")[[1]][2]) else NA_real_
}
invisible(gc.time(TRUE))
cat("build\tblock\tthreads\tseed\tfamily\tcase\tn\tp\tround\tbatch\telapsed_ms\tcpu_ms\tgc_ms\tpeak_rss_kib\tmax_abs\tmax_scaled\tchecksum\n")

# One warm call, then a pilot for batching. Validate outside the clock.
runner <- function(family, X) {
    n <- nrow(X)
    p <- ncol(X)
    force(family)
    function(id, call, ref, view = identity, tol = 1e-9, scale = pmax(1, abs(ref))) {
        force(ref)
        force(scale)
        check <- function(z) {
            a <- view(z)
            stopifnot(identical(dim(a), dim(ref)), length(a) == length(ref),
                      identical(unname(is.na(a)), unname(is.na(ref))), !any(is.nan(a)))
            err <- abs(a - ref)
            gap <- max(err / scale, na.rm = TRUE)
            if (!is.finite(gap) || gap > tol) stop(id, " scaled error ", gap)
            c(max(err, na.rm = TRUE), gap, sum(a, na.rm = TRUE))
        }
        check(call())
        start <- clock()
        z <- call()
        batch <- as.integer(min(64, ceiling(8e6 / max(1, clock() - start))))
        for (i in seq_len(reps)) {
            gc0 <- gc.time()[3]
            cpu0 <- proc.time()
            start <- clock()
            for (j in seq_len(batch)) z <- call()
            wall <- (clock() - start) / 1e6
            cpu <- sum((proc.time() - cpu0)[1:2]) * 1000
            gc <- (gc.time()[3] - gc0) * 1000
            metrics <- c(c(wall, cpu, gc) / batch, peak(), check(z))
            cat(paste(c(build, Sys.getenv("BLOCK", "1"), threads,
                        seed, family, id, n, p, i, batch, metrics), collapse = "\t"), "\n", sep = "")
        }
    }
}

codes <- function(n, k) factor(sample(rep_len(seq_len(k), n)))
selection <- function() {
    n <- 8209L
    d <- as.data.frame(matrix(rnorm(n * 33), n))
    d$f <- codes(n, 96)
    D <- design_matrix(~ ., d)
    X <- model.matrix(~ ., d)
    time <- runner("selection", X)
    w <- runif(n, -1, 1)
    G <- crossprod(X, w * X)
    blocks <- list(numeric = list(2:33, 2:33), indicators = list(35:66, 35:66),
                   disjoint = list(2:17, 35:98), overlap = list(2:17, 10:73),
                   repeated = list(rep(2:9, 2), 10:73), strip = list(2:9, 2:129),
                   reverse = list(2:129, 2:9))
    for (key in names(blocks)) {
        a <- blocks[[key]][[1]]
        b <- blocks[[key]][[2]]
        time(paste0(key, "_selected"), function() crossprod(D[, a], w * D[, b]), G[a, b])
        time(paste0(key, "_full"), function() crossprod(D, w * D)[a, b], G[a, b])
    }
}

quadratic <- function() {
    n <- 16397L
    for (k in c(63L, 65L)) {
        f <- codes(n, k)
        x <- sample(1:4, n, TRUE)
        V <- crossprod(matrix(rnorm((2*k)^2), 2*k)) / (2*k)
        for (kind in c("repeated", "distinct")) {
            d <- data.frame(f, x = if (kind == "repeated") x else x + seq_len(n) / (2*n))
            X <- model.matrix(~ f * x, d)
            D <- design_matrix(~ f * x, d)
            ref <- rowSums((X %*% V) * X)
            time <- runner("quadratic", X)
            time(paste0(kind, "_build"), function() quadratic_diagonal(design_matrix(~ f * x, d), V), ref)
            time(paste0(kind, "_ready"), function() quadratic_diagonal(D, V), ref)
        }
    }
}

operator <- function() {
    n <- 12289L
    d <- data.frame(f = codes(n, 33), h = codes(n, 19), x = rnorm(n))
    X <- model.matrix(~ f + h + x, d)
    D <- design_matrix(~ f + h + x, d)
    time <- runner("operator", X)
    W <- replicate(5, runif(n))
    B <- matrix(rnorm(ncol(X) * 100), ncol(X))
    w <- W[, 1]
    G <- crossprod(X, w * X)
    ref <- G %*% B
    refreshed <- crossprod(X, W * as.vector(X %*% B[, 1]))
    setup <- function(d, weights) {
        A <- gram_operator(d, weights)
        force(A$diagonal) # force lazy numerical setup before the first product
        A
    }
    time("build_setup", function() setup(design_matrix(~ f + h + x, d), w)$diagonal, diag(G))
    time("setup", function() setup(D, w)$diagonal, diag(G))
    for (mode in c("rows", "setup")) {
        make <- if (mode == "rows") function(w) gram_operator(D, w, cells = FALSE) else function(w) setup(D, w)
        label <- if (mode == "rows") "rows" else if (make(w)$compact) "compact" else "setup_rows"
        for (r in c(1L, 5L, 20L, 100L)) {
            time(paste0(label, "_", r), function() {
                A <- make(w)
                vapply(seq_len(r), function(j) A$mult(B[, j]), numeric(ncol(X)))
            }, ref[, seq_len(r), drop = FALSE])
        }
        time(paste0(label, "_refresh5"), function() {
            vapply(1:5, function(j) make(W[, j])$mult(B[, 1]), numeric(ncol(X)))
        }, refreshed)
    }
}

solve_fill <- function() {
    n <- 16391L
    d <- data.frame(f = codes(n, 21), x = rnorm(n), z = rnorm(n))
    Y <- matrix(rnorm(n * 4), n)
    for (kind in c("regular", "offset", "alias")) {
        a <- d
        if (kind == "offset") a$x <- a$x + 1e5
        if (kind == "alias") a$z <- a$x
        X <- model.matrix(~ f + x + z, a)
        D <- design_matrix(~ f + x + z, a)
        time <- runner("solve_fill", X)
        q <- base::qr(X)
        stopifnot(qr(D)$rank == q$rank)
        time(paste0("qr_", kind), function() qr.coef(qr(D), Y), base::qr.coef(q, Y), tol = 1e-7)
        if (kind != "regular") next
        time("solve", function() solve(crossprod(D), crossprod(D, Y)), base::qr.coef(q, Y))
        time("center", function() design_sweep(D, colMeans(D)), sweep(X, 2, colMeans(X)))
        time("dense", function() as.matrix(D), X, tol = 0)
        time("sparse", function() methods::as(D, "CsparseMatrix"), X, view = as.matrix, tol = 0)
        for (r in c(2L, 32L)) {
            B <- matrix(rnorm(ncol(X) * r), ncol(X))
            time(paste0("XB_", r), function() D %*% B, X %*% B)
        }
    }
}

groups <- function() {
    n <- 32771L
    d <- data.frame(f = codes(n, 17), x = rnorm(n))
    X <- model.matrix(~ f + x, d)
    D <- design_matrix(~ f + x, d)
    time <- runner("groups", X)
    for (kind in c("balanced", "skewed")) {
        key <- sample(if (kind == "balanced") rep_len(1:97, n) else c(rep(1L, n - 2880L), rep(2:97, 30)))
        g <- design_groups(D, key)
        count <- tabulate(key)
        mu <- rowsum(X, key) / count
        variance <- rowsum((X - mu[key, ])^2, key) / (count - 1)
        time(paste0(kind, "_coding"), function() design_groups(D, key)$codes, key, tol = 0)
        time(paste0(kind, "_counts"), function() design_statistic(g, "counts"), count, tol = 0)
        time(paste0(kind, "_mean_raw"), function() design_statistic(D, "mean", by = key), mu)
        time(paste0(kind, "_mean_codes"), function() design_statistic(D, "mean", by = g), mu)
        time(paste0(kind, "_variance"), function() design_statistic(D, "var", by = g), variance)
        time(paste0(kind, "_lookup"), function() g %*% mu, mu[key, ])
    }
    # The residual after the two large terms cancel is known exactly.
    I <- design_matrix(~ 1, d)
    time <- runner("groups", I)
    k <- sort(key)
    weights <- rep(1, n)
    weights[c(1, count[1])] <- c(2^54, -2^54)
    ref <- matrix(as.double(count))
    ref[1] <- ref[1] - 2
    scale <- ref
    scale[1] <- scale[1] + 2^55
    for (kind in c("ordered", "shuffled")) {
        ix <- if (kind == "ordered") seq_len(n) else sample.int(n)
        g <- design_groups(I, k[ix])
        w <- weights[ix]
        time(paste0("cancel_", kind), function() design_statistic(I, "sum", by = g, weights = w),
             ref, scale = scale, tol = 2e-13)
    }
}

families <- list(selection = selection, quadratic = quadratic, operator = operator,
                 solve_fill = solve_fill, groups = groups)
stopifnot(only %in% c("all", names(families)))
for (i in seq_along(families)) {
    if (only != "all" && only != names(families)[i]) next
    set.seed(seed + i)
    families[[i]]()
}
