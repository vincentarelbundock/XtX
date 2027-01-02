## Inspect two distinct surface spellings of the same ordered Gram.
options(xtx.threads = 4L)
suppressPackageStartupMessages(library(XtX))
stopifnot(startsWith(find.package("XtX"), Sys.getenv("XTX_EXPECT")))
duplicate <- function(X, w) list(a = crossprod(X, X * w), b = crossprod(X, w * X))
bind <- design_compile(duplicate, coefficients = NULL, rows = "w")
records <- environment(bind)$code$results
print(records)
stopifnot(ncol(records) == 2L, identical(records[-1L, 1L], records[-1L, 2L]))
step <- bind(diag(3))
stopifnot(identical(step(w = 1:3)$a, step(w = 1:3, outputs = "b")$b))

## A compact ALTREP input with a forced integer pointer becomes expanded.
selection <- function(X, u, w) list(total = sum(u), H = crossprod(X, X * w))
n <- 1000000L
step <- design_prepare(selection, matrix(1, n), coefficients = NULL, rows = c("u", "w"))
w <- seq_len(n)
.Internal(inspect(w))
stopifnot(step(u = rep(1, n), w = w, outputs = "total")$total == n)
.Internal(inspect(w))

## Both paths enter xtx_run_rows when a local weighted primitive is available.
set.seed(14)
d <- data.frame(x = rnorm(1000), z = rnorm(1000), f = factor(seq_len(1000) %% 5L))
weights <- rnorm(nrow(d))
gram <- function(X, w) list(G = crossprod(X, X * w))
local({
    ns <- asNamespace("XtX")
    trace("xtx_run_rows", quote(cat("row executor ")), where = ns, print = FALSE)
    on.exit(untrace("xtx_run_rows", where = ns))
    for (form in list(~ x + z, ~ x * f)) {
        D <- design_matrix(form, d)
        run <- design_prepare(gram, D, coefficients = NULL, rows = "w")
        cat(deparse(form), "ordinary ")
        a <- gram(D, weights)$G
        cat("prepared ")
        b <- run(w = weights)$G
        cat("\n")
        stopifnot(max(abs(a - b)) < 1e-11)
    }
})
