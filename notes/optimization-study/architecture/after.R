# From the repo root run Rscript notes/optimization-study/architecture/after.R
# Optional arguments are the old and new R library directories, in that order.
args <- commandArgs(trailingOnly = TRUE)
if (!identical(args[1], "--worker")) {
    libs <- c("cache/dbreg-library", "/tmp/graph-clean/lib")
    if (length(args)) {
        stopifnot(length(args) == 2L)
        libs <- args
    }
    script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
    Sys.setenv(OPENBLAS_NUM_THREADS = 1L, OMP_NUM_THREADS = 1L, MKL_NUM_THREADS = 1L)
    results <- lapply(normalizePath(libs, mustWork = TRUE), function(lib) {
        path <- tempfile(fileext = ".rds")
        status <- system2(file.path(R.home("bin"), "Rscript"),
                          c("--vanilla", shQuote(script), "--worker", shQuote(lib), shQuote(path)))
        stopifnot(status == 0L)
        readRDS(path)
    })
    old <- results[[1]]
    new <- results[[2]]
    stopifnot(isTRUE(all.equal(old$values, new$values, tolerance = 1e-9)),
              isTRUE(all.equal(old$diagonals, new$diagonals, tolerance = 1e-9)))
    cat("Products and all six operator diagonals agree within tolerance 1e-9.\n")
    cat("Median milliseconds per call on one thread.\n")
    print(round(cbind(old$times, new$times), 3))
    print(round(c(old$operator, new$operator), 3))
    quit(save = "no")
}

.libPaths(c(args[2], .libPaths()))
library(XtX)
stopifnot(normalizePath(find.package("XtX")) == normalizePath(file.path(args[2], "XtX")))
options(xtx.threads = 1L)
legacy <- "design_products" %in% getNamespaceExports("XtX")
message(find.package("XtX"), if (legacy) " (products)" else " (graph)")
median_ms <- function(b) {
    setNames(as.numeric(tapply(b$time, b$expr, median)) / 1e6, levels(b$expr))
}

# As in products.R. Restore the RNG state after timing so different numbers
# of benchmark expressions cannot change the next case's inputs.
set.seed(424)
run <- function(n, factor_design, weighted) {
    d <- as.data.frame(matrix(rnorm(n * 10), n))
    d$g <- factor(sample.int(40L, n, replace = TRUE))
    X <- design_matrix(if (factor_design) ~ V1 * g + V2 else ~ . - g, d)
    y <- rnorm(n)
    w <- if (weighted) runif(n, .2, 1.5)
    seed <- .Random.seed
    on.exit(assign(".Random.seed", seed, envir = .GlobalEnv))
    reps <- if (n < 2000L) 51L else 11L
    if (legacy) {
        plan <- design_prepare(X)
        keys <- if (weighted) c("xtwx", "xtwy") else c("xtx", "xty")
        raw <- function() design_products(X, y = y, w = w, outputs = keys)
        prepared <- function() design_products(plan, y = y, w = w, outputs = keys)
        z <- raw()
        stopifnot(isTRUE(all.equal(z, prepared(), tolerance = 1e-9)))
        b <- microbenchmark::microbenchmark(raw = raw(), prepared = prepared(), times = reps)
        times <- c(n = n, p = ncol(X), weighted = weighted, median_ms(b))
    } else {
        response <- function() design_fuse({
            if (weighted) list(xtwx = crossprod(X, w * X), xtwy = crossprod(X, w * y))
            else list(xtx = crossprod(X), xty = crossprod(X, y))
        })
        design <- function() design_fuse({
            list(xtwx = crossprod(X, w * X), xtwy = crossprod(w * X, y))
        })
        z <- response()
        if (weighted) {
            stopifnot(isTRUE(all.equal(z, design(), tolerance = 1e-9)))
            b <- microbenchmark::microbenchmark(response = response(), design = design(), times = reps)
            times <- median_ms(b)
        } else {
            b <- microbenchmark::microbenchmark(response = response(), times = reps)
            times <- c(median_ms(b), design = NA_real_)
        }
    }
    list(times = times, values = z)
}

cases <- expand.grid(weighted = c(FALSE, TRUE), factor_design = c(FALSE, TRUE), n = c(1000L, 300000L))
products <- do.call(Map, c(list(f = run), as.list(cases)))

# Same factor design and six weights as prepare.R, including the numeric
# draws preceding the factors. Exclude initial construction and warm-up.
set.seed(387)
n <- 20000L
invisible(rnorm(n * 8L))
F <- design_matrix(~ a + b + h, data.frame(
    a = gl(34, 1, n), b = gl(32, 5, n), h = factor(sample.int(36L, n, TRUE))
))
weights <- replicate(6L, runif(n), simplify = FALSE)
diagonal <- function(x, w) gram_operator(x, w)$diagonal
batch <- function(x) {
    for (w in weights) invisible(diagonal(x, w))
}
diagonals <- lapply(weights, function(w) diagonal(F, w))
if (legacy) {
    plan <- design_prepare(F)
    stopifnot(isTRUE(all.equal(diagonals, lapply(weights, function(w) diagonal(plan, w)), tolerance = 1e-9)))
    b <- microbenchmark::microbenchmark(raw = batch(F), prepared = batch(plan), times = 9L)
} else {
    b <- microbenchmark::microbenchmark(automatic = batch(F), times = 9L)
}
saveRDS(list(times = do.call(rbind, lapply(products, "[[", "times")),
             values = lapply(products, "[[", "values"), diagonals = diagonals,
             operator = median_ms(b) / length(weights)), args[3])
