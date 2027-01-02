## From the architecture worktree, with the desired XtX build installed:
## ulimit -c 0
## OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript notes/architecture/fit.R --dense
## Optional argument points to XtX.fit/R/objective.R in a sibling checkout.
## Append --dense for eight measured rounds and one warm-up (iteration 0).
## Run main with --reference after the objective path, then the draft without it.
## For trace and --time comparisons set XTX_TRACE to the same fresh RDS path
## in both processes. Use a different file for each case.
## Set OMP_NUM_THREADS and the BLAS thread count to the same value (1 or 4).
options(xtx.threads = 1L)
library(XtX)
args <- commandArgs(TRUE)
reference <- "--reference" %in% args
args <- args[args != "--reference"]
path <- if (length(args) && !startsWith(args[[1L]], "--")) {
    first <- args[[1L]]
    args <- args[-1L]
    first
} else "../XtX.fit/R/objective.R"
trace_path <- Sys.getenv("XTX_TRACE")
if (!"--dense" %in% args && !nzchar(trace_path)) stop("Set XTX_TRACE to a comparison file")
baseline <- if (reference || "--dense" %in% args) list() else readRDS(trace_path)
message("XtX ", find.package("XtX"))
if (reference) {
    fit <- new.env(parent = globalenv())
    sys.source(path, envir = fit)
    message("objective.R MD5 ", unname(tools::md5sum(path)))
}

## Use the same objective implementation as XtX.fit on one side. On the
## other, define its row mathematics explicitly. A zero-weight row must
## not overflow exp() even when its offset is large.
logistic_products <- function(X, b, y, active, a, offset) {
    linear <- as.vector(X %*% b)
    eta <- (linear + offset) * active
    p <- plogis(eta)
    q <- plogis(-eta)
    tail <- log1p(exp(-abs(eta)))
    loss <- a * (y * (tail + pmax(-eta, 0)) + (1 - y) * (tail + pmax(eta, 0)))
    u <- a * ((1 - y) * p - y * q)
    w <- a * p * q
    list(value = sum(loss), gradient = crossprod(X, u), hessian = crossprod(X, X * w))
}

## Same arithmetic as the downstream objective. Share exp(-abs(eta))
## between the loss and both derivatives. Mask y once during setup.
logistic_shared <- function(X, b, y, active, a, offset) {
    eta <- (as.vector(X %*% b) + offset) * active
    neg <- eta < 0
    base <- (1 - neg) - y
    t <- exp(-abs(eta))
    inv <- 1 / (1 + t)
    tail <- t * inv
    v <- a * (log1p(t) + base * eta)
    u <- a * (base - (1 - 2 * neg) * tail)
    w <- a * (tail * inv)
    list(value = sum(v), gradient = crossprod(X, u), hessian = crossprod(X, X * w))
}

poisson_products <- function(X, b, y, active, a, offset) {
    linear <- as.vector(X %*% b)
    eta <- (linear + offset) * active
    mu <- exp(eta)
    loss <- a * (mu - y * eta)
    u <- a * (mu - y)
    w <- a * mu
    list(value = sum(loss), gradient = crossprod(X, u), hessian = crossprod(X, X * w))
}

objectives <- list(logistic = logistic_products, poisson = poisson_products)
methods_for <- function(family, X, y, a, offset) {
    if (reference) {
        kind <- fit$xo_objective(family, y, NULL, NULL)$kind
        rows <- fit$xo_rows(kind, y, a, NULL)
        return(list(original = function(b, second) fit$xo_products(X, b, rows, offset, second)))
    }
    step <- XtX::design_prepare(objectives[[family]], X,
                                   fixed = list(y = y, active = as.double(a != 0)),
                                   rows = c("a", "offset"))
    force(offset)
    force(a)
    list(
        prepared = function(b, second) {
            out <- if (!second) c("value", "gradient")
            step(b = b, offset = offset, a = a, outputs = out)
        }
    )
}

## Record every call including rejected trials, so the two solvers can
## run independently and a change of path cannot hide behind equal optima.
newton <- function(products, b, scale) {
    trace <- list()
    evaluate <- function(b, second) {
        out <- products(b, second)
        wanted <- c("value", "gradient", if (second) "hessian")
        stopifnot(identical(names(out), wanted), length(out$value) == 1L,
                  is.null(dim(out$gradient)), length(out$gradient) == length(b))
        if (second) stopifnot(identical(dim(out$hessian), rep(length(b), 2L)))
        trace[[length(trace) + 1L]] <<- c(list(b = b), out)
        out
    }
    rejected <- 0L
    for (iteration in 0:50) {
        z <- evaluate(b, TRUE)
        if (max(abs(z$gradient)) <= 1e-8 * scale) {
            return(list(converged = TRUE, iterations = iteration, rejected = rejected,
                        b = b, value = z$value, trace = trace))
        }
        delta <- as.vector(solve(z$hessian, z$gradient))
        slope <- sum(z$gradient * delta)
        stopifnot(is.finite(slope), slope > 0)
        accepted <- FALSE
        for (alpha in 2^-(0:30)) {
            trial <- b - alpha * delta
            next_value <- evaluate(trial, FALSE)$value
            if (is.finite(next_value) && next_value <= z$value - 1e-4 * alpha * slope) {
                b <- trial
                accepted <- TRUE
                break
            }
            rejected <- rejected + 1L
        }
        if (!accepted) break
    }
    list(converged = FALSE, iterations = iteration, rejected = rejected, b = b, value = z$value, trace = trace)
}

## Optional complete fits. Use the downstream products with the same
## Newton solver in both arms. The design and input data are available
## before each fit, all setup specific to either arm is timed.
time_fits <- function(n, matched = FALSE) {
    set.seed(2027)
    d <- data.frame(x = rnorm(n), f = factor(sample(rep_len(1:100, n))))
    X <- design_matrix(~ x + f, d)
    a <- sample(c(0, 0.5, 1, 2, 3), n, replace = TRUE)
    offset <- runif(n, -0.25, 0.25)
    eta <- -0.3 + 0.4 * d$x + as.integer(d$f) / 200 + offset
    y <- as.double(rbinom(n, 1, plogis(eta)))
    offset[a == 0] <- 1000
    start <- c(3, numeric(ncol(X) - 1L))
    scale <- sum(a)
    run <- function(method) {
        t <- Sys.time()
        if (method == "block") {
            rows <- fit$xo_rows(2L, y, a, NULL)
            products <- function(b, second) fit$xo_products(X, b, rows, offset, second)
        } else {
            active <- a != 0
            fun <- if (matched) logistic_shared else logistic_products
            fixed <- if (matched) list(y = y * active, active = active) else list(y = y, active = as.double(active))
            step <- XtX::design_prepare(fun, X, fixed = fixed, rows = c("a", "offset"))
            products <- function(b, second) {
                out <- if (!second) c("value", "gradient")
                step(b = b, a = a, offset = offset, outputs = out)
            }
        }
        setup <- 1000 * as.numeric(difftime(Sys.time(), t, units = "secs"))
        z <- newton(products, start, scale)
        z$ms <- 1000 * as.numeric(difftime(Sys.time(), t, units = "secs"))
        z$setup <- setup
        z
    }
    cat("n\titeration\tmethod\tsetup_ms\ttotal_ms\tsteps\trejected\tcalls\tobjective\tmax_coef_diff\n")
    method <- if (reference) "block" else "prepared"
    for (i in 0:17) {
        z <- run(method)
        if (reference) baseline[[i + 1L]] <- z
        u <- baseline[[i + 1L]]
        gap <- max(abs(u$b - z$b))
        stopifnot(u$converged, z$converged, u$iterations == z$iterations, u$rejected == z$rejected,
                  length(u$trace) == length(z$trace), gap < 1e-9, abs(u$value - z$value) < 1e-9 * (1 + abs(u$value)))
        cat(paste(n, i, method, z$setup, z$ms, z$iterations, z$rejected,
                  length(z$trace), z$value, gap, sep = "\t"), "\n", sep = "")
    }
    if (reference) saveRDS(baseline, trace_path)
}

## Start each fit from the same dense matrix. Include the design wrapper,
## any owned copies and compilation, and all method-specific row setup.
time_dense <- function(threads) {
    set.seed(2027)
    n <- 20000L
    p <- 128L
    M <- cbind(1, matrix(rnorm(n * (p - 1L)), n))
    a <- sample(c(0, 0.5, 1, 2, 3), n, replace = TRUE)
    offset <- runif(n, -0.25, 0.25)
    eta <- -0.3 + 0.4 * M[, 2L] - 0.2 * M[, 3L] + offset
    y <- as.double(rbinom(n, 1, plogis(eta)))
    offset[a == 0] <- 1000
    start <- c(3, numeric(p - 1L))
    scale <- sum(a)

    run <- function(method) {
        t0 <- Sys.time()
        X <- if (method == "base") M else design_matrix(M)
        if (method == "block") {
            rows <- fit$xo_rows(2L, y, a, NULL)
            products <- function(b, second) fit$xo_products(X, b, rows, offset, second)
        } else {
            active <- a != 0
            response <- y * active
            if (method == "prepared") {
                step <- XtX::design_prepare(logistic_shared, X, fixed = list(y = response, active = active),
                                               rows = c("a", "offset"))
                products <- function(b, second) {
                    out <- if (!second) c("value", "gradient")
                    step(b = b, a = a, offset = offset, outputs = out)
                }
            } else {
                ## Ordinary dispatch and base R use identical code. In a
                ## line search skip both the weights and the Hessian.
                products <- function(b, second) {
                    eta <- (as.vector(X %*% b) + offset) * active
                    neg <- eta < 0
                    base <- (1 - neg) - response
                    t <- exp(-abs(eta))
                    inv <- 1 / (1 + t)
                    tail <- t * inv
                    v <- a * (log1p(t) + base * eta)
                    u <- a * (base - (1 - 2 * neg) * tail)
                    out <- list(value = sum(v), gradient = as.vector(crossprod(X, u)))
                    if (second) {
                        w <- a * (tail * inv)
                        out$hessian <- crossprod(X, X * w)
                    }
                    out
                }
            }
        }
        setup <- 1000 * as.numeric(difftime(Sys.time(), t0, units = "secs"))
        z <- newton(products, start, scale)
        z$ms <- 1000 * as.numeric(difftime(Sys.time(), t0, units = "secs"))
        z$setup <- setup
        z
    }

    cat("n\tp\tthreads\titeration\tposition\tmethod\tsetup_ms\ttotal_ms\tsteps\trejected\tcalls\tobjective\tmax_coef_diff\tobjective_diff\n")
    methods <- c(if (reference) "block" else "prepared", "dispatch", "base")
    for (i in 0:8) {
        ## Rotate each pair of forward and reverse rounds.
        if (i %% 2L) methods <- c(methods[-1L], methods[1L])
        order <- if (i %% 2L) methods else rev(methods)
        batch <- list()
        for (method in order) batch[[method]] <- run(method)
        ref <- batch$base
        for (method in order) {
            z <- batch[[method]]
            gap <- max(abs(z$b - ref$b))
            dv <- abs(z$value - ref$value)
            stopifnot(z$converged, z$iterations == ref$iterations, z$rejected == ref$rejected,
                      length(z$trace) == length(ref$trace), gap < 1e-9, dv < 1e-9 * (1 + abs(ref$value)))
            cat(paste(n, p, threads, i, match(method, order), method, z$setup, z$ms,
                      z$iterations, z$rejected, length(z$trace), z$value, gap, dv, sep = "\t"), "\n", sep = "")
        }
    }
}

if ("--dense" %in% args) {
    threads <- as.integer(Sys.getenv("OMP_NUM_THREADS", "1"))
    stopifnot(threads %in% c(1L, 4L))
    options(xtx.threads = threads)
    time_dense(threads)
    quit(save = "no")
}

if (length(args) >= 2L && args[1] == "--time") {
    options(xtx.threads = 4L)
    time_fits(as.integer(args[2]), matched = length(args) >= 3L && args[3] == "matched")
    quit(save = "no")
}

set.seed(2027)
n <- 1200L
d <- data.frame(x = rnorm(n), f = factor(rep(letters[1:6], n / 6L)))
X <- design_matrix(~ x + f, d)
M <- model.matrix(~ x + f, d)
a <- sample(c(0, 0.5, 1, 2, 3), n, replace = TRUE)
offset <- runif(n, -0.25, 0.25)
eta <- drop(M %*% seq(-0.3, 0.3, length.out = ncol(M))) + offset
response <- list(logistic = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(eta)))
offset[a == 0] <- 1000
for (family in names(response)) {
    calls <- methods_for(family, X, response[[family]], a, offset)
    ## Deliberately poor intercept to exercise backtracking.
    start <- c(if (family == "logistic") 3 else -2.5, numeric(ncol(M) - 1L))
    if (reference) {
        baseline[[family]] <- newton(calls$original, start, sum(a))
        next
    }
    original <- baseline[[family]]
    prepared <- newton(calls$prepared, start, sum(a))
    for (key in c("converged", "iterations", "rejected", "value", "b")) {
        cat(family, key, "original", format(original[[key]], digits = 14),
            "prepared", format(prepared[[key]], digits = 14), "\n")
    }
    stopifnot(original$converged, prepared$converged, original$rejected > 0L,
              identical(original$iterations, prepared$iterations),
              identical(original$rejected, prepared$rejected),
              length(original$trace) == length(prepared$trace))
    gap <- c(b = 0, value = 0, gradient = 0, hessian = 0)
    for (i in seq_along(original$trace)) {
        z <- original$trace[[i]]
        v <- prepared$trace[[i]]
        stopifnot(identical(names(z), names(v)))
        for (key in names(z)) {
            relative <- max(abs(z[[key]] - v[[key]])) / max(1, max(abs(z[[key]])))
            gap[key] <- max(gap[key], relative)
        }
    }
    cat(family, "maximum scaled gaps across", length(original$trace), "calls\n")
    print(gap)
    stopifnot(all(gap < 1e-9))
}

if (reference) saveRDS(baseline, trace_path)
## One observation at a time. No absolute tolerance can detect a rounded
## zero in these residuals. Use a relative comparison even for the loss.
tail_X <- design_matrix(matrix(1, 1L, 1L))
worst <- 0
for (eta in c(-40, 40)) {
    for (y in c(0, 1)) {
        a <- 1.5
        calls <- methods_for("logistic", tail_X, y, a, offset = eta)
        t <- exp(-abs(eta))
        small <- (eta > 0) == (y == 1)
        expected <- a * c(log1p(t) + if (small) 0 else abs(eta),
                          (1 - 2 * y) * (if (small) t else 1) / (1 + t),
                          t / (1 + t)^2)
        for (second in c(FALSE, TRUE)) {
            want <- if (second) expected else expected[1:2]
            for (fn in calls) {
                got <- unlist(fn(0, second), use.names = FALSE)
                stopifnot(length(got) == length(want))
                worst <- max(worst, abs(got / want - 1))
            }
        }
    }
}
cat("logistic +/-40 maximum relative error against tail reference", worst, "\n")
stopifnot(worst < 1e-13)
