library(XtX)
library(microbenchmark)
options(xtx.threads = 1L)
set.seed(51)
cat("rows,cols,mode,us,visible_bytes,input_sized_allocations\n")
for (n in c(128L, 32768L)) {
    X <- matrix(rnorm(n * 32L), n)
    fs <- list(
        eager = function() {
            g <- crossprod(X)
            list(g, g)
        },
        alias = function() design_fuse({
            g <- crossprod(X)
            h <- g
            list(g, h)
        }),
        cached_edit = function() design_fuse({
            g <- crossprod(X)
            h <- design_compute(g)
            h[1L, 1L] <- 7
            list(g, h)
        }),
        eager_input_edit = function() {
            x <- X
            g <- crossprod(x)
            x[1L, 1L] <- 7
            list(g, crossprod(x))
        },
        input_edit = function() design_fuse({
            x <- X
            g <- crossprod(x)
            x[1L, 1L] <- 7
            list(g, crossprod(x))
        }))
    expected <- fs$eager()
    stopifnot(identical(fs$alias(), expected), identical(fs$eager_input_edit(), fs$input_edit()))
    expected[[2L]][1L, 1L] <- 7
    stopifnot(identical(fs$cached_edit(), expected))
    samples <- replicate(51L, {
        elapsed <- numeric(length(fs))
        for (j in sample(seq_along(fs))) {
            f <- fs[[j]]
            start <- get_nanotime()
            f()
            elapsed[j] <- (get_nanotime() - start) / 1000
        }
        elapsed
    })
    for (j in seq_along(fs)) {
        f <- fs[[j]]
        file <- tempfile()
        Rprofmem(file, threshold = 0)
        for (i in 1:10) f()
        Rprofmem(NULL)
        lines <- grep("^[0-9]+ ", readLines(file), value = TRUE)
        vals <- as.numeric(sub(" .*", "", lines))
        cat(n, ncol(X), names(fs)[j], round(median(samples[j, ]), 1), sum(vals) / 10,
            sum(vals >= length(X) * 8) / 10, sep = ",")
        cat("\n")
    }
}
