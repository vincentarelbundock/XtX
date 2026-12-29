# Rscript --vanilla bench.R [rows=500000] [repetitions=7] [fastglm=FALSE]
# Set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 before R.
# The optional fastglm comparison requires its XtX backend branch.
library(XtX)
args <- commandArgs(trailingOnly = TRUE)
n <- if (length(args)) as.integer(args[1L]) else 500000L
reps <- if (length(args) >= 2L) as.integer(args[2L]) else 7L
fits <- length(args) >= 3L && isTRUE(as.logical(args[3L]))
stopifnot(n >= 1000L, reps >= 1L, capabilities("profmem"))
options(xtx.threads = 1L, width = 150)
cat(R.version.string, "XtX", as.character(packageVersion("XtX")), "n", n, "reps", reps, "\n")
if (fits) {
    options(fastglm.backend = "xtx")
    invisible(fastglm::fastglm_threads(1L))
    cat("fastglm", as.character(packageVersion("fastglm")), "\n")
}

# Both graph modes use precisely the same arithmetic. Include construction
# and execution of the graph, excluding construction of X and the input data.
graph_step <- function(X, beta, y, pois, explain = FALSE) {
    design_fuse({
        eta <- X %*% beta
        mu <- if (pois) exp(eta) else plogis(eta)
        w <- if (pois) mu else mu * (1 - mu)
        z <- eta + (y - mu) / w
        products <- list(A = crossprod(X, w * X), b = crossprod(X, w * z))
        if (explain) design_explain(products, analyze = TRUE) else products
    })
}

# An independent reference. Work in blocks to avoid expanding a 500k x 101
# model matrix at once. The score form avoids the division used in z.
reference <- function(formula, data, y, beta, pois) {
    p <- length(beta)
    A <- matrix(0, p, p)
    b <- numeric(p)
    for (first in seq.int(1L, length(y), 8192L)) {
        idx <- first:min(length(y), first + 8191L)
        x <- model.matrix(formula, data[idx, , drop = FALSE])
        eta <- drop(x %*% beta)
        mu <- if (pois) exp(eta) else plogis(eta)
        w <- if (pois) mu else mu * (1 - mu)
        A <- A + crossprod(x, x * w)
        b <- b + crossprod(x, w * eta + y[idx] - mu)
    }
    list(A = A, b = b)
}

# Rprofmem counts allocated payloads including freed objects. Measure the
# increase in R's vector heap high-water mark above the live input size.
# This excludes native allocations. A fork isolates the GC counters.
memory <- function(f) {
    one <- function() {
        file <- tempfile()
        on.exit(unlink(file))
        before <- gc(reset = TRUE)["Vcells", "used"]
        Rprofmem(file)
        result <- f()
        Rprofmem(NULL)
        peak <- gc()["Vcells", "max used"]
        lines <- grep("^[0-9]", readLines(file), value = TRUE)
        sizes <- as.numeric(sub(" .*", "", lines))
        c(alloc_MiB = sum(sizes) / 2^20, row_doubles = sum(sizes >= 8*n & sizes < 8*n+1024),
          peak_R_vec_MiB = (peak - before) * 8 / 2^20)
    }
    if (.Platform$OS.type == "windows") one() else parallel::mccollect(parallel::mcparallel(one()))[[1L]]
}

measure <- function(methods) {
    # Warm each method before measuring. Force a GC before each interval
    # outside the clock, and include any GC incurred during the operation.
    for (f in methods) invisible(f())
    mem <- t(vapply(methods, memory, numeric(3)))
    times <- matrix(NA_real_, reps, length(methods), dimnames = list(NULL, names(methods)))
    for (i in seq_len(reps)) for (name in sample(names(methods))) {
        gc()
        start <- proc.time()[["elapsed"]]
        invisible(methods[[name]]())
        times[i, name] <- 1000 * (proc.time()[["elapsed"]] - start)
    }
    print(times)
    print(round(cbind(median_ms = apply(times, 2L, median), mem), 3))
    flush.console()
}

check <- function(a, b) {
    stopifnot(identical(dim(a), dim(b)), all(is.finite(a)), max(abs(a - b)) < 1e-7)
    max(abs(a - b))
}

compare <- function(label, data, formula, y, pois = FALSE) {
    X <- design_matrix(formula, data)
    beta <- rep(0.05, ncol(X))
    cat("\n", label, "p", ncol(X), "\n")
    graph <- function(tile) {
        options(xtx.graph_tiles = tile)
        graph_step(X, beta, y, pois)
    }
    steps <- list(ordinary = function() graph(FALSE), tiled = function() graph(TRUE))
    for (tile in c(FALSE, TRUE)) {
        options(xtx.graph_tiles = tile)
        optim <- graph_step(X, beta, y, pois, explain = TRUE)$optimizations
        stopifnot(("tiled row expressions" %in% optim) == tile)
    }
    ref <- reference(formula, data, y, beta, pois)
    print(t(vapply(steps, function(f) {
        a <- f()
        c(A_error = check(a$A, ref$A), b_error = check(a$b, ref$b))
    }, numeric(2))))
    measure(steps)
    # rbinom and rpois return integer responses. Check the effect of
    # converting the response to double once, outside the measured call.
    yd <- as.double(y)
    options(xtx.graph_tiles = TRUE)
    cat("Tiled with preconverted response\n")
    print(memory(function() graph_step(X, beta, yd, pois)))
    if (!fits) return(invisible(NULL))

    # This is a separate check. Replay only the accepted updates with a
    # known iteration count. fastglm includes additional solver and fit work.
    fit <- function() {
        z <- fastglm::fastglm(X, y, family = if (pois) poisson() else binomial(),
                              method = "llt", start = beta, tol = 1e-10, covariance = "estimate")
        stopifnot(z$converged)
        list(beta = coef(z), iterations = z$iter)
    }
    target <- fit()
    cat("Accepted iterations", target$iterations, "\n")
    replay <- function(tile) {
        options(xtx.graph_tiles = tile)
        b <- beta
        for (i in seq_len(target$iterations)) {
            a <- graph_step(X, b, y, pois)
            U <- chol(a$A)
            b <- drop(backsolve(U, forwardsolve(t(U), a$b)))
        }
        list(beta = b)
    }
    runs <- list(ordinary = function() replay(FALSE), tiled = function() replay(TRUE), fastglm = fit)
    print(vapply(runs, function(f) check(f()$beta, target$beta), 0.0))
    measure(runs)
}

set.seed(42)
data <- as.data.frame(matrix(rnorm(n * 10), n))
names(data) <- paste0("x", 1:10)
eta <- 0.3 * data$x1 - 0.2 * data$x2
y <- rbinom(n, 1, plogis(eta))
counts <- rpois(n, exp(eta))
g <- factor(sample.int(50, n, replace = TRUE))
factor_data <- data.frame(x1 = data$x1, x2 = data$x2, g = g)
binary <- rbinom(n, 1, plogis(rnorm(50, 0.3, 0.1)[g] * data$x1 - 0.2 * data$x2))
compare("numeric logistic", data, ~ ., y)
compare("numeric Poisson", data, ~ ., counts, TRUE)
compare("factor logistic", factor_data, ~ x1 * g + x2, binary)
