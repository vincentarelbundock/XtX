# Manual check against an installed XtX. Run in a fresh Rscript process.
# R checks elapsed time limits at the same checkpoints as user interrupts.
# Allow for R's timer granularity and vary the problem size on fast machines.
library(XtX)
args <- commandArgs(trailingOnly = TRUE)
threads <- if (length(args)) as.integer(args[1]) else 1L
stopifnot(threads > 0L)
options(xtx.threads = threads)
actual <- XtX:::design_threads()
if (actual != threads) stop("Requested ", threads, " XtX threads, but only ", actual, " available")
cat("XtX threads:", actual, "\n")
set.seed(22)

results <- character()
probe <- function(label, expr) {
    expr <- substitute(expr)
    env <- parent.frame()
    elapsed <- function() proc.time()[["elapsed"]]
    gc()
    start <- elapsed()
    invisible(eval(expr, env))
    baseline <- elapsed() - start
    if (baseline < 0.2) {
        cat(sprintf("%-16s inconclusive (%.3fs, too fast to time reliably)\n", label, baseline))
        results[label] <<- "inconclusive"
        return(invisible(NULL))
    }

    gc()
    start <- elapsed()
    limit <- baseline / 4
    timeout <- tryCatch({
        setTimeLimit(elapsed = limit, transient = TRUE)
        invisible(eval(expr, env))
        FALSE
    }, error = function(e) {
        if (!identical(conditionMessage(e), gettext("reached elapsed time limit", domain = "R"))) stop(e)
        TRUE
    }, finally = setTimeLimit())
    duration <- elapsed() - start
    status <- if (timeout && duration < baseline * 0.85) "passed" else "failed"
    cat(sprintf("%-16s %s (normal %.3fs, limit %.3fs, returned after %.3fs)\n",
        label, status, baseline, limit, duration))
    X <- design_matrix(~ wt * factor(cyl), mtcars)
    stopifnot(isTRUE(all.equal(crossprod(X), crossprod(as.matrix(X)))))
    results[label] <<- status
}

D <- design_matrix(~ x * f, data.frame(x = runif(1e6), f = gl(160, 6250)))
probe("matrix fill", as.matrix(D))
# A nonsymmetric matrix keeps the streaming product path.
V <- diag(ncol(D)) + 0.01
V[1L, 2L] <- 0
probe("streamed diagonal", design_fuse({
    M <- D %*% V
    diag(M %*% t(D))
}))
rm(V)
rm(D)

# One block of rows.
D <- design_matrix(~ 0 + f, data.frame(f = factor(1:2048, 1:200000)))
probe("wide matrix fill", as.matrix(D))
rm(D)

# The first 64 rows have one entry each. Non-finite scales force all
# subsequent rows to enumerate every column in the row kernel.
saved <- options(xtx.structured = FALSE, xtx.dedup = FALSE)
n <- 20000L
X <- design_matrix(~ 0 + f, data.frame(f = factor(seq_len(n) %% 400L)))
S <- c(rep(1, 64), rep(Inf, n - 64)) * X
probe("sparse prefix", crossprod(S))
rm(S, X)

# Each row has just one active factor but visits every interaction.
n <- 50000L
active <- rep_len(1:50, n)
d <- as.data.frame(lapply(1:50, function(j) factor(active == j)))
X <- design_matrix(~ (.)^2, d)
probe("sparse terms", crossprod(X))
rm(d, X, active)

# Each interaction scans the same numeric matrix, even when its
# contrast is zero. A single response keeps the result small.
n <- 250000L
a <- matrix(runif(n * 256L), n)
d <- as.data.frame(replicate(32, factor(seq_len(n) == n), simplify = FALSE))
names(d) <- paste0("V", seq_along(d))
d$a <- I(a)
X <- design_matrix(~ . * a, d)
probe("numeric scans", crossprod(X, rep(1, n)))
rm(d, a, X)

# The sparse row pass is cheap. Most time goes into the large result.
X <- design_matrix(~ 0 + f, data.frame(f = factor(seq_len(11000L))))
probe("wide sparse Gram", crossprod(X))
options(saved)
rm(X)

# Few rows but a dense contrast matrix. Time is spent applying the
# contrasts after the per-level sums are complete.
f <- factor(seq_len(900L))
cm <- list(f = matrix(runif(900L * 899L), 900L))
X <- design_matrix(~ f, contrasts.arg = cm)
probe("dense contrasts", crossprod(X))
f <- rep(f, 4L)
X <- design_matrix(~ f, contrasts.arg = cm)
g <- design_groups(X, data.frame(id = seq_along(f)))
probe("group contrasts", design_statistic(X, "sum", by = g))
rm(g)
rm(f, X)

# Many dense term pairs, each below the individual polling threshold.
d <- as.data.frame(replicate(14, factor(sample(rep(1:160, 2))), simplify = FALSE))
names(d) <- paste0("f", seq_along(d))
cm <- lapply(d, function(x) matrix(runif(160L * 159L), 160L))
X <- design_matrix(~ ., d, contrasts.arg = cm)
stopifnot(XtX:::xtx_struct_ok(X))
probe("contrast pairs", crossprod(X))
rm(d, cm, X)

# A single row block, with enough columns to require multiple BLAS calls.
a <- matrix(runif(2048L * 2816L), 2048L)
b <- matrix(runif(2048L * 2816L), 2048L)
A <- design_matrix(~ 0 + a)
B <- design_matrix(~ 0 + b)
stopifnot(XtX:::xtx_struct_ok(A), XtX:::xtx_struct_ok(B))
probe("wide product", crossprod(A, B))
rm(a, b, A, B)

# No dense BLAS component. The factor sums alone must be interruptible.
f <- gl(2, 1024)
a <- matrix(runif(2048L * 768L), 2048L)
M <- design_matrix(~ 0 + f:a)
probe("wide interaction", crossprod(M))
rm(f, a, M)

# A small set of moments expands to a large structured Gram matrix.
f <- gl(400, 2)
a <- matrix(runif(800L * 30L), 800L)
M <- design_matrix(~ 0 + f:a)
stopifnot(XtX:::xtx_struct_ok(M))
probe("structured Gram", crossprod(M))
rm(f, a, M)

# Additive numeric terms use in-place dot products, one per response.
A <- design_matrix(~ . - 1, as.data.frame(matrix(runif(2048L * 256L), 2048L)))
Y <- matrix(runif(2048L * 4096L), 2048L)
probe("wide response", crossprod(A, Y))
rm(A, Y)

# The two contrast maps expand a small input into a wide result.
d <- data.frame(f = factor(seq_len(50)), g = factor(rev(seq_len(50))))
X <- design_matrix(~ 0 + f:g, d)
Y <- matrix(runif(50L * 30000L), 50L)
probe("response maps", crossprod(X, Y))
rm(X, d, Y)

# Many groupings in a single row block. Time the row pass in isolation.
a <- matrix(runif(2048L * 1024L), 2048L)
X <- design_matrix(~ 0 + a)
codes <- replicate(200L, sample.int(2L, 2048L, TRUE), simplify = FALSE)
probe("many groupings", .Call(XtX:::C_xtx_fe_struct_gsum, X, NULL,
    codes, rep(2L, length(codes)), actual))
rm(X, a, codes)

n <- 3000000L
d <- as.data.frame(replicate(36, factor(sample.int(6, n, TRUE)), simplify = FALSE))
X <- design_matrix(~ ., d)
probe("cross-product", crossprod(X))
d$x <- runif(n)
W <- design_matrix(~ x * ., d)
g <- design_groups(W, data.frame(id = sample.int(5000, n, TRUE)))
probe("grouped sums", design_statistic(W, "sum", by = g))
rm(d, X, W, g)

# Many groups and separate numeric columns stress the final scatter.
n <- 2500000L
X <- design_matrix(~ ., as.data.frame(matrix(runif(n * 32L), n)))
g <- design_groups(X, data.frame(id = rep(seq_len(n %/% 2L), 2L)))
probe("many groups", design_statistic(X, "sum", by = g))
rm(X, g)

# The zero column forces the pivoted Cholesky path.
Z <- design_matrix(~ 0 + f + x, data.frame(f = gl(2200, 5), x = rep(0, 11000)))
probe("pivoted QR", qr(Z))

cat(sprintf("\n%d probes: %d passed, %d inconclusive, %d failed\n",
    length(results), sum(results == "passed"), sum(results == "inconclusive"), sum(results == "failed")))
if (any(results == "inconclusive")) {
    cat("Too fast to time:", paste(names(results)[results == "inconclusive"], collapse = ", "), "\n")
    cat("Retry these probes with larger inputs or fewer threads.\n")
}
if (any(results == "failed")) {
    stop("Did not stop early: ", paste(names(results)[results == "failed"], collapse = ", "))
}
