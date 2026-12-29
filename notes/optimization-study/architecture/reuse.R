# Run with Rscript in a fresh session with the checkout's XtX installed.
library(XtX)
X <- design_matrix(~ wt + hp, mtcars)
y <- mtcars$mpg
keys <- c("xtx", "xty", "yty")
calls <- 0L
trace("xtx_gram_xty", where = asNamespace("XtX"),
      tracer = quote(calls <<- calls + 1L), print = FALSE)
z <- design_fuse({
    p <- design_products(X, y = y, outputs = keys)
    list(p = p, xx = crossprod(X), xy = crossprod(X, y))
})
untrace("xtx_gram_xty", where = asNamespace("XtX"))
stopifnot(isTRUE(all.equal(z$p$xtx, z$xx)), isTRUE(all.equal(z$p$xty, z$xy)))
cat("Joint Gram and transpose calls for overlapping requests:", calls, "\n")
