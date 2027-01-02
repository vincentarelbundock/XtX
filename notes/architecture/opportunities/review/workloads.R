## Run in a fresh R process with the intended library first in R_LIBS.
## Arguments: version [reps=3] [n=20000]. Headerless TSV on stdout:
## version workload mode n p rep ms max_abs_error checksum
suppressPackageStartupMessages(library(XtX))
args <- commandArgs(TRUE)
stopifnot(length(args) >= 1L)
version <- args[1]
reps <- if (length(args) > 1L) as.integer(args[2]) else 3L
n <- if (length(args) > 2L) as.integer(args[3]) else 20000L
options(xtx.threads = 1L, contrasts = c("contr.treatment", "contr.poly"))
prepared <- "design_prepare" %in% getNamespaceExports("XtX")
stopifnot(n >= 1000L, reps > 0L, XtX:::design_threads() == 1L)
message(version, "  ", find.package("XtX"), "  prepared=", prepared)
clock <- microbenchmark::get_nanotime

## Warm three times to absorb JIT compilation. Materialization of a newly built design, inspection of a
## binding and all reference work stay outside the measured interval.
measure <- function(workload, mode, p, run, reference, read = identity) {
    ref <- as.double(reference)
    for (k in -2:reps) {
        profile <- k == -2L && nzchar(Sys.getenv("RSS_LOG"))
        if (profile) {
            gc()
            rss <- function(key) as.integer(strsplit(grep(key, readLines("/proc/self/status"), value = TRUE), "[[:space:]]+")[[1]][2])
            cat("5\n", file = "/proc/self/clear_refs")
            base <- rss("^VmRSS:")
        }
        t <- clock()
        result <- run()
        ms <- (clock() - t) / 1e6
        if (profile) {
            peak <- rss("^VmHWM:")
            cat(version, workload, mode, base, peak, max(0, peak-base), sep="\t", file=Sys.getenv("RSS_LOG"), append=TRUE)
            cat("\n", file=Sys.getenv("RSS_LOG"), append=TRUE)
        }
        got <- as.double(read(result))
        if (length(got) != length(ref) || any(!is.finite(got)) ||
            any(abs(got - ref) > 1e-8 * (1 + abs(ref))))
            stop("Numerical mismatch for ", workload, " / ", mode)
        if (k > 0L) cat(sprintf("%s\t%s\t%s\t%d\t%d\t%d\t%.6f\t%.9g\t%.15g\n",
                           version, workload, mode, n, p, k, ms, max(abs(got - ref)), sum(got)))
    }
    invisible(result)
}

set.seed(4107)
d <- data.frame(x = runif(n, -1, 1), f = factor(sample.int(8L, n, TRUE)),
                g = factor(sample.int(3L, n, TRUE)))
group <- sample.int(10L, n, TRUE)
w <- runif(n, 0.5, 1.5)
M <- model.matrix(~ x * f, d)
p <- ncol(M)
signal <- as.vector(M %*% seq(-0.5, 0.5, length.out = p))
y <- rbinom(n, 1, plogis(signal))
z <- signal + rnorm(n)
X <- measure("construct", "ordinary", p, function() design_matrix(~ x * f, d), M, as.matrix)

## Five Newton updates from zero on a well-conditioned, nonseparable sample.
## Check against base R fits via QR, independent of the timed normal equations.
logit <- function(X, b, y) {
    eta <- as.vector(X %*% b)
    prob <- plogis(eta)
    tail <- plogis(-eta)
    list(score = crossprod(X, (1 - y) * prob - y * tail), H = crossprod(X, X * (prob * tail)))
}
newton <- function(step) {
    b <- numeric(p)
    for (i in 1:5) {
        q <- step(b = b)
        b <- b - as.vector(solve(q$H, q$score))
    }
    b
}
normal <- function(X, w, z) list(H = crossprod(X, X * w), rhs = crossprod(X, w * z))
wls <- function(q) as.vector(solve(q$H, q$rhs))
fit <- glm.fit(M, y, family = binomial(), control = glm.control(epsilon = 1e-12))
stopifnot(fit$converged, fit$rank == p)
beta <- unname(fit$coefficients)
coef <- lm.wfit(M, z, w)$coefficients
measure("logistic", "ordinary", p, function() newton(function(b) logit(X, b, y)), beta)
measure("wls", "ordinary", p, function() wls(normal(X, w, z)), coef)
measure("prediction", "ordinary", p, function() plogis(as.vector(X %*% beta)), fit$fitted.values)

group_ref <- vapply(1:10, function(k) {
    i <- group == k
    A <- M[i, , drop = FALSE]
    crossprod(A, A * w[i])
}, matrix(0, p, p))
measure("grouped_gram", "ordinary", p, function() crossprod(X, X * w, by = group), group_ref)
gram <- function(X, w) list(G = crossprod(X, X * w))
if (prepared) {
    step <- measure("prepare_logistic", "prepared", p,
                    function() design_prepare(logit, X, fixed = list(y = y)),
                    beta, newton)
    measure("logistic", "prepared", p, function() newton(step), beta)
    ls_step <- design_prepare(normal, X, fixed = list(z = z), coefficients = NULL, rows = "w")
    measure("wls", "prepared", p, function() wls(ls_step(w = w)), coef)
    by_step <- design_prepare(gram, X, coefficients = NULL, rows = "w", by = group)
    measure("grouped_gram", "prepared", p, function() by_step(w = w)$G, aperm(group_ref, c(3, 1, 2)))
}

## Cross two independent partitions with both intercepts and slopes.
C <- model.matrix(~ 0 + f:g + x:f:g, d)
pc <- ncol(C)
target <- crossprod(C, C * w)
Z <- measure("construct_crossed", "ordinary", pc,
             function() design_matrix(~ 0 + f:g + x:f:g, d), C, as.matrix)
measure("crossed_gram", "ordinary", pc, function() crossprod(Z, Z * w), target)
if (prepared) {
    cross_step <- design_prepare(gram, Z, coefficients = NULL, rows = "w")
    measure("crossed_gram", "prepared", pc, function() cross_step(w = w)$G, target)
}
