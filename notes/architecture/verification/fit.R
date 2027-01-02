## R worker for fit.py. Input is the same integer cell table used by Python.
suppressPackageStartupMessages(library(XtX))
threads <- as.integer(Sys.getenv("XTX_THREADS"))
options(xtx.threads = threads, contrasts = c("contr.treatment", "contr.poly"))
stopifnot(XtX:::design_threads() == threads)
if (nzchar(Sys.getenv("XTX_EXPECT")))
    stopifnot(startsWith(find.package("XtX"), paste0(Sys.getenv("XTX_EXPECT"), "/")))

logistic <- function(X, b, y, a) {
    eta <- as.vector(X %*% b)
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

fit <- function(X, y, a, mode) {
    evaluate <- switch(mode,
        ordinary = function(b) logistic(X, b, y, a),
        prepared = design_prepare(logistic, X, fixed = list(y = y, a = a)),
        block = function(b) design_fuse({ logistic(X, b, y, a) }))
    b <- c(3, 0, 0, 0)
    rejected <- 0L
    for (step in 0:40) {
        q <- evaluate(b = b)
        g <- as.vector(q$gradient)
        converged <- max(abs(g)) <= 1e-9 * length(y)
        if (converged || step == 40L) break
        delta <- as.vector(solve(q$hessian, g))
        slope <- sum(g * delta)
        stopifnot(is.finite(slope), slope > 0)
        for (k in 0:40) {
            trial <- b - 2^-k * delta
            next_q <- evaluate(b = trial)
            target <- q$value - 1e-4 * 2^-k * slope
            ## When the required decrease rounds away, compare scores.
            if (if (target == q$value) max(abs(next_q$gradient)) < max(abs(g))
                else next_q$value <= target) break
            rejected <- rejected + 1L
            if (k == 40L) stop("line search failed")
        }
        b <- trial
    }
    se <- sqrt(diag(solve(q$hessian)))
    c(converged, step, rejected, b, se, q$value, g, as.vector(q$hessian))
}

cells <- read.table(file("stdin"), col.names = c("x", "v", "f", "y", "count"))
d <- cells[rep(seq_len(nrow(cells)), 3L * cells$count), ]
modes <- c("ordinary", if ("design_prepare" %in% getNamespaceExports("XtX")) "prepared" else "block")
for (shift in c(0L, 13L)) {
    z <- if (shift) d$x + 2^-shift * d$v else as.double(d$v)
    frame <- data.frame(x = as.double(d$x), z = z, f = factor(d$f))
    X <- design_matrix(~ x + z + f, frame)
    stopifnot(all(as.matrix(X) == cbind(1, d$x, z, d$f)))
    for (signed in 0:1) for (mode in modes) {
        a <- rep(if (signed) c(3, 1, -1) else c(1, 1, 1), length.out = nrow(d))
        answer <- fit(X, as.double(d$y), a, mode)
        cat(shift, signed, mode, sprintf("%.17g", answer), "\n")
    }
}
