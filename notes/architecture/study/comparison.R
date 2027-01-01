## One isolated R worker. See compare.py for fixtures and timing.
suppressPackageStartupMessages(library(XtX))
args <- commandArgs(TRUE)
mode <- args[1]
reps <- as.integer(args[2])
threads <- as.integer(Sys.getenv("XTX_PROFILE_THREADS", "4"))
options(xtx.threads = threads, contrasts = c("contr.treatment", "contr.poly"))
stopifnot(startsWith(find.package("XtX"), paste0(Sys.getenv("XTX_EXPECT"), "/")),
          XtX:::design_threads() == threads)
now <- microbenchmark::get_nanotime
if (!reps) {
    source(Sys.getenv("XTX_HEAP_R"))
    meter <- heap_meter()
}

logistic <- function(X, b, y) {
    eta <- drop(X %*% b)
    neg <- eta < 0
    base <- (1 - neg) - y
    t <- exp(-abs(eta))
    inv <- 1 / (1 + t)
    tail <- t * inv
    w <- tail * inv
    list(value = sum(log1p(t) + base * eta),
         score = crossprod(X, base - (1 - 2 * neg) * tail), gram = crossprod(X, X * w))
}

fit <- function(initial_beta) {
    X <- build()
    if (mode == "prepared") {
        step <- design_prepare(logistic, X, fixed = list(y = y))
        evaluate <- function(b, full) step(b = b, outputs = if (!full) "value")
    } else {
        evaluate <- function(b, full) {
            if (!full) return(design_fuse({
                eta <- X %*% b
                base <- (1 - (eta < 0)) - y
                list(value = sum(log1p(exp(-abs(eta))) + base * eta))
            }))
            design_fuse({
                eta <- X %*% b
                neg <- eta < 0
                base <- (1 - neg) - y
                t <- exp(-abs(eta))
                inv <- 1 / (1 + t)
                tail <- t * inv
                wt <- tail * inv
                list(value = sum(log1p(t) + base * eta),
                     score = crossprod(X, base - (1 - 2 * neg) * tail), gram = crossprod(X, X * wt))
            })
        }
    }
    b <- numeric(p)
    b[1L] <- initial_beta
    rejected <- 0L
    for (i in 0:40) {
        z <- evaluate(b, TRUE)
        if (!i) initial <- z
        delta <- solve(z$gram, as.vector(z$score))
        if (max(abs(delta)) < 1e-8) {
            return(list(solution = c(b, z$value), first = initial, steps = i, rejects = rejected))
        }
        slope <- sum(as.vector(z$score) * delta)
        for (k in 0:30) {
            a <- 2^-k
            trial <- b - a * delta
            if (evaluate(trial, FALSE)$value <= z$value * (1 + 2e-15) - 1e-4 * a * slope) {
                b <- trial
                break
            }
            rejected <- rejected + 1L
            if (k == 30L) stop("Line search failed")
        }
    }
    stop("No convergence")
}

read <- function(name, size = n, type = double()) readBin(file.path(folder, name), type, n = size)
gap <- function(got, ref) {
    stopifnot(length(got) == length(ref))
    err <- max(abs(as.vector(got) - ref) / (1 + abs(ref)))
    if (!is.finite(err) || err >= 2e-8) stop("Scaled gap ", err)
    err
}
for (folder in args[-(1:2)]) {
    parts <- strsplit(basename(folder), "-", fixed = TRUE)[[1L]]
    layout <- parts[1L]
    n <- as.integer(parts[2L])
    p <- as.integer(parts[3L])
    if (layout == "continuous") {
        data <- matrix(read("X", n * p), n)
        build <- function() design_matrix(data)
    } else {
        data <- data.frame(x = read("x"), b = read("b", n, integer()), f = factor(read("f", n, integer())))
        formula <- if (layout == "mixed") ~ x + b + f else ~ x * f
        build <- function() design_matrix(formula, data)
    }
    u <- read("Y")
    y <- as.double(u > 0)
    w <- read("w")
    beta <- seq_len(p) / p
    X <- build()
    refs <- list(xb = read("xb"), gram = read("gram", p*p), score = read("rhs", p), fit = read("solution", p+1))
    g0 <- read("score0", p)
    H0 <- read("gram0", p*p)
    calls <- list(xb = function() X %*% beta, gram = function() crossprod(X, X * w),
                  score = function() crossprod(X, u), fit = function() fit(0), backtrack = function() fit(3))
    for (op in names(calls)) {
        if (op == "fit") rm(X)
        invisible(gc())
        steps <- rejects <- 0L
        call <- calls[[op]]
        if (!reps) {
            invisible(call())
            mem <- meter(call)
            cat(sprintf("%s\t%s\t%.0f\t%.0f\n", layout, op, mem$peak, mem$allocated))
            rm(mem)
            next
        }
        for (j in 0:reps) {
            start <- now()
            ans <- call()
            ms <- (now() - start) / 1e6
            peak <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
            rss <- as.numeric(strsplit(peak, "[[:space:]]+")[[1]][2])
            if (op %in% c("fit", "backtrack")) {
                steps <- ans$steps
                rejects <- ans$rejects
                err <- gap(ans$solution, refs$fit)
                if (op == "backtrack") err <- max(err, gap(ans$first$score, g0), gap(ans$first$gram, H0))
            } else err <- gap(ans, refs[[op]])
            if (j) cat(paste(layout, n, p, op, j, ms, err, steps, rejects, rss, sep = "\t"), "\n", sep = "")
        }
    }
}
