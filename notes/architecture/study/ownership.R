## Measure one-time ownership separately from each bind. Run in an
## isolated installation with four XtX threads and matching BLAS limits.
options(xtx.threads = 4L)
suppressPackageStartupMessages(library(XtX))
stopifnot(startsWith(find.package("XtX"), Sys.getenv("XTX_EXPECT")), XtX:::design_threads() == 4L)
set.seed(3911)
now <- microbenchmark::get_nanotime
bind <- design_compile(function(X, b) list(value = sum(drop(X %*% b))))
other <- design_compile(function(X, b) { z <- drop(X %*% b); list(ss = sum(z * z)) })
for (layout in c("continuous", "mixed", "large")) {
    n <- if (layout == "large") 5000000L else 100000L
    if (layout == "continuous") {
        data <- list(Z = matrix(rnorm(n * 128L), n))
        form <- ~ 0 + Z
    } else {
        data <- data.frame(x = rnorm(n), b = sample(c(TRUE, FALSE), n, TRUE),
                           f = factor(sample(126L, n, TRUE)))
        form <- ~ x + b + f
    }
    X <- design_matrix(form, data)
    invisible(bind(X))
    for (i in 0:9) {
        invisible(gc())
        t0 <- now()
        a <- bind(X)
        t1 <- now()
        owned <- design_own(X)
        t2 <- now()
        b <- bind(owned)
        t3 <- now()
        second <- other(owned)
        t4 <- now()
        if (i) cat(layout, n, ncol(X), i, diff(c(t0, t1, t2, t3, t4)) / 1e6, "\n")
        if (!i) {
            beta <- seq_len(ncol(X)) / ncol(X)
            stopifnot(identical(a(b = beta), b(b = beta)), is.finite(second(b = beta)$ss))
        }
        rm(a, b, second, owned)
    }
    rm(data, X)
}
