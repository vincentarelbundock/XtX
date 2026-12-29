## A local split-and-apply reference for the public grouped reductions.
library(XtX)
set.seed(300)
G <- 30000L
n <- G * 10L
codes <- sample(rep(seq_len(G), 10L))
x <- rnorm(n)
w <- sample(0:4, n, replace = TRUE)
for (stat in c("varying", "var", "sd")) {
    weights <- if (stat == "sd") w else NULL
    reference <- function() {
        rows <- split(seq_len(n), codes)
        if (stat == "varying") return(any(vapply(rows, function(i) min(x[i]) != max(x[i]), TRUE)))
        vapply(rows, function(i) {
            if (stat == "var") return(var(x[i]))
            a <- x[i]
            f <- w[i]
            if (sum(f) < 2L) return(NA_real_)
            sqrt(sum(f * (a - weighted.mean(a, f))^2) / (sum(f) - 1))
        }, 0)
    }
    native <- function() design_statistic(x, stat, by = codes, weights = weights)
    stopifnot(isTRUE(all.equal(as.numeric(reference()), as.numeric(native()))))
    measure <- function(f, iter) {
        median(replicate(3, system.time(for (i in seq_len(iter)) f())["elapsed"] * 1000 / iter))
    }
    cat(stat, "split", measure(reference, 1L), "XtX", measure(native, 5L), "ms\n")
}
