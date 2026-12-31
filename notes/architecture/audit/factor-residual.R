# Run with R_LIBS selecting the installation. Report exact hits rather
# than assert hardware support. The two powers probe different mantissas.
options(xtx.threads = 1L)
library(XtX)
products <- function(X, w) list(gram = crossprod(X, X * w))
levels <- 32L
pairs <- 2048L
half <- pairs * levels
cat("power threads correct levels computed expected\n")
for (power in c(27L, 35L)) {
    h <- 2^-power
    # For each level the exact answer is pairs * ((1+h)*(1-h) - 1).
    # Store opposite signs in different halves of the table.
    d <- data.frame(f = factor(rep(seq_len(levels), 2L * pairs)),
                    x = rep(c(1 + h, 1), each = half))
    w <- rep(c(1 - h, -1), each = half)
    X <- design_matrix(~ 0 + f + x, d)
    step <- design_prepare(products, X, coefficients = NULL, rows = "w")
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        g <- step(w = w)$gram
        stopifnot(identical(g, t(g)))
        z <- g[seq_len(levels), levels + 1L]
        ref <- -pairs * h * h
        cat(power, threads, sum(z == ref), levels, z[1], ref, "\n")
    }
}
