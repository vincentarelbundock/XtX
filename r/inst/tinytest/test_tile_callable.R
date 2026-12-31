# The C callable "xtx_eval_v4" (inst/include/xtx_tiles.h), as another package
# calls it: value, gradient, information, scores by group, diagonal and
# curvature of a logistic objective, on one thread and on several.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)
dir <- tempfile("callable")
dir.create(dir)
writeLines(c(
    "#include <math.h>", "#include \"xtx_tiles.h\"",
    "static double logit(const void *ctx, R_xlen_t first, int m, const double *eta, const double *q, double *g, double *h) {",
    "    if (!ctx) Rf_error(\"client stopped\");",
    "    const double *y = (const double *) ctx + first; double s = 0;",
    "    for (int i = 0; i < m; i++) {",
    "        double p = 1 / (1 + exp(-eta[i]));",
    "        s += log1p(exp(eta[i])) - y[i] * eta[i];",
    "        if (g) g[i] = p - y[i];",
    "        if (h) h[i] = p * (1 - p);",
    "    }",
    "    return s;", "}",
    "SEXP client(SEXP x, SEXP b, SEXP off, SEXP y, SEXP by, SEXP G, SEXP threads, SEXP extra) {",
    "    return xtx_tile_evaluator()(x, b, off, 2, 1, asInteger(threads), logit, isNull(y) ? NULL : REAL(y),",
    "                                asInteger(extra) & 1, asInteger(extra) & 2, by, asInteger(G), R_NilValue, 0);", "}"
), file.path(dir, "client.c"))
inc <- system.file("include", package = "XtX")
ok <- local({
    old <- setwd(dir)
    on.exit(setwd(old))
    Sys.setenv(PKG_CPPFLAGS = paste0("-I", shQuote(inc)))
    on.exit(Sys.unsetenv("PKG_CPPFLAGS"), add = TRUE)
    system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "client.c"), stdout = FALSE, stderr = FALSE)
})
if (ok != 0L) {
    exit_file("no C compiler")
}
dll <- dyn.load(file.path(dir, paste0("client", .Platform$dynlib.ext)))

set.seed(2)
n <- 60000L # several blocks per worker
d <- data.frame(x = rnorm(n), z = rnorm(n), f = factor(sample(5L, n, TRUE)), g = factor(sample(8L, n, TRUE)))
y <- as.numeric(rbinom(n, 1L, 0.4))
off <- rnorm(n) / 5
by <- sample(6L, n, TRUE)
for (fo in list(~ x + z, ~ f, ~ x * f, ~ x + f + g)) {
    D <- design_matrix(fo, d)
    X <- as.matrix(D)
    b <- seq_len(ncol(X)) / 20
    p <- plogis(drop(X %*% b) + off)
    ref <- list(
        gradient = drop(crossprod(X, p - y)), info = crossprod(X, p * (1 - p) * X),
        scores = rowsum((p - y) * X, by), diagonal = colSums(p * (1 - p) * X^2), curvature = p * (1 - p)
    )
    for (threads in c(1L, 4L)) {
        for (scores in c(FALSE, TRUE)) {
            for (rep in 1:3) {
                a <- .Call(dll$client, D, b, off, y, if (scores) by, if (scores) 6L else 0L, threads, if (rep == 1L) 0L else 3L)
                if (is.null(a)) next # a layout without tiles
                for (k in intersect(names(a), names(ref))) {
                    expect_equal(unname(a[[k]]), unname(ref[[k]]), tolerance = 1e-10, info = paste(deparse(fo), k, threads, scores))
                }
            }
        }
    }
}
# A single-worker callback may return to R by error. It must not
# leave the process with a different BLAS or OpenMP thread setting.
thread_state <- function() {
    list(.Call(XtX:::C_xtx_threads, NA_real_, 4L), .Call(XtX:::C_xtx_blas_state)[1L])
}
before <- thread_state()
expect_error(.Call(dll$client, matrix(1, 100L, 4L), numeric(4L), NULL, NULL, NULL, 0L, 1L, 0L),
             "client stopped")
expect_identical(thread_state(), before)
dyn.unload(dll[["path"]])
