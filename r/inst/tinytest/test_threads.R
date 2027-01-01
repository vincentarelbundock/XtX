# Multithreaded reductions (crossprod(), colSums() and colMeans() with or
# without groups): the rows are split into fixed blocks, one per thread,
# whose sums are added in a fixed order. Results are identical for a given
# number of threads; with one thread they are those of the single-threaded
# kernels; with different numbers of threads they agree up to rounding.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

old_threads <- design_threads()
# (xtx.threads: at the end tinytest restores the value that the first options() of the file finds)
old_opts <- options(xtx.dedup = FALSE, xtx.threads = old_threads)

set.seed(42)
n <- 40000
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = runif(n),
    f1 = factor(sample(sprintf("a%02d", 1:12), n, TRUE)),
    f2 = factor(sample(letters[1:5], n, TRUE)),
    g = sample(1:40, n, TRUE)
)
w <- runif(n)
wna <- w
wna[c(7, 20000, 39999)] <- NA
Y <- cbind(d$y, d$z)
Yna <- Y
Yna[c(11, 30001), 2] <- NA

# every reduction, on the structured and the row kernels
reductions <- function(d, w, wna, Y, Yna) {
    out <- list()
    for (st in c(TRUE, FALSE)) {
        options(xtx.structured = st)
        for (fo in list(~ x * f1 + f2, ~ f1 * f2, ~ x + z + x:z, ~ z:f1:f2 + x)) {
            D <- design_matrix(fo, d)
            k <- paste(if (st) "structured" else "row", deparse(fo))
            out[[paste(k, "X'X")]] <- crossprod(D)
            out[[paste(k, "X'WX")]] <- crossprod(w * D)
            out[[paste(k, "X'WX NA")]] <- crossprod(wna * D)
            out[[paste(k, "X'Y")]] <- crossprod(D, Y)
            out[[paste(k, "X'Y NA")]] <- crossprod(D, Yna)
            out[[paste(k, "X'Z")]] <- crossprod(D, design_matrix(~ f2 * z, d))
            out[[paste(k, "J'J")]] <- crossprod(w * D - D)
            out[[paste(k, "colSums")]] <- colSums(D)
            out[[paste(k, "colMeans")]] <- colMeans(w * D)
            out[[paste(k, "colSums group")]] <- design_statistic(D, "sum", by = d$g)
            out[[paste(k, "colMeans group")]] <- design_statistic(w * D, "mean", by = d$g)
            out[[paste(k, "%*%")]] <- D %*% seq_len(ncol(D))
        }
    }
    options(xtx.structured = TRUE)
    out
}

# One thread: the values of the single-threaded kernels before threading,
# stored as hexadecimal strings by sprintf("%a"). The file holds
# r1 (without %*%) as computed by the package before multithreaded
# reductions (main at 369557e), with this file's code up to `r1 <- ...`:
# lapply(r1, function(v) sprintf("%a", as.vector(v))). The structured X'Y,
# colSums and colMeans entries were recomputed when X'Y began to sum the
# intercept and single numeric variables in place (four chains per block):
# they moved by at most 1e-14 relative. (The stored values need these 40000
# rows; the threaded checks below run on fewer rows, with smaller chunks.)
# Both BLAS and non-BLAS sums can differ across platforms. Bound each
# entry separately. Repeated runs below still match bit for bit.
matches_reference <- function(value, hex, atol = 0) {
    x <- as.vector(value)
    hex[hex == "NA"] <- NA_character_
    expected <- as.numeric(hex)
    if (length(x) != length(expected)) return(FALSE)
    exact <- !is.finite(expected) | expected == 0
    target <- expected[!exact]
    identical(x[exact], expected[exact]) &&
        all(is.finite(x[!exact])) &&
        all(abs(x[!exact] - target) <= pmax(atol, 1e-12 * abs(target)))
}
design_threads(1)
r1 <- reductions(d, w, wna, Y, Yna)
ref <- readRDS("threads_ref.rds")
for (k in names(ref)) {
    # Grouped means can nearly cancel. For x:f1a07 in group 8 a one-ulp
    # change to a single input can move the mean by more than 1e-12
    # relative. Allow one machine epsilon absolute for nonzero means.
    atol <- if (endsWith(k, "colMeans group")) .Machine$double.eps else 0
    expect_true(matches_reference(r1[[k]], ref[[k]], atol), info = paste("1 thread, stored:", k))
}

# the threaded checks on 6500 rows: scheduling scale lowered to 64 rows
# (XtX:::xtx_min_chunk_rows(), 8192 by default); the structured kernels
# split the rows in blocks of 2048 rows, so 4 blocks for up to 4 threads
small <- 1:6500
args <- list(d[small, ], w[small], wna[small], Y[small, ], Yna[small, ])
args[[3]][c(7, 4000, 6499)] <- NA
args[[5]][c(11, 5001), 2] <- NA
old_chunk <- XtX:::xtx_min_chunk_rows(64)
r1 <- do.call(reductions, args)
r1b <- do.call(reductions, args)
for (k in names(r1)) {
    expect_true(strict_identical(r1[[k]], r1b[[k]]), info = paste("1 thread, repeated:", k))
}

# several threads (when OpenMP is available)
if (.Call(XtX:::C_xtx_omp_max_threads) > 1L) {
    nmax <- min(4L, .Call(XtX:::C_xtx_omp_max_threads))
    for (nt in unique(c(2L, nmax))) {
        design_threads(nt)
        ra <- do.call(reductions, args)
        rb <- do.call(reductions, args)
        # Compensated sums can agree bit for bit across team sizes.
        # notes/architecture/metadata/thread_check.R observes the actual
        # OpenMP workers on both paths in an instrumented archive.
        expect_identical(names(ra), names(r1))
        expect_identical(names(rb), names(r1))
        for (k in names(r1)) {
            expect_true(strict_identical(ra[[k]], rb[[k]]), info = paste(nt, "threads, repeated:", k))
            expect_equal(ra[[k]], r1[[k]], tolerance = 1e-10, info = paste(nt, "threads vs 1:", k))
            bad <- !is.finite(ra[[k]]) | !is.finite(r1[[k]])
            if (any(bad)) {
                expect_identical(ra[[k]][bad], r1[[k]][bad], info = paste(nt, "threads, nonfinite:", k))
            }
        }
    }
    # small problems run on one thread (the default chunks)
    XtX:::xtx_min_chunk_rows(old_chunk)
    design_threads(nmax)
    ds <- d[1:2000, ]
    Ds <- design_matrix(~ x * f1 + f2, ds)
    s4 <- list(crossprod(Ds), design_statistic(Ds, "sum", by = ds$g), crossprod(Ds, ds$y))
    design_threads(1)
    s1 <- list(crossprod(Ds), design_statistic(Ds, "sum", by = ds$g), crossprod(Ds, ds$y))
    expect_true(strict_identical(s4, s1))
}
XtX:::xtx_min_chunk_rows(old_chunk)

# Seven blocks, the last partial. Keep the same worker count while
# lowering the interrupt budget to force a break after every block.
batch_results <- function(chunk, threads) {
    saved <- XtX:::xtx_min_chunk_rows(chunk)
    op <- options(xtx.threads = threads, xtx.structured = TRUE)
    on.exit({
        XtX:::xtx_min_chunk_rows(saved)
        options(op)
    })
    data <- d[1:13001, ]
    X <- design_matrix(~ x * f2 + z, data)
    Z <- design_matrix(~ x + z, data)
    data$m <- I(cbind(data$x, data$z) %*% matrix(seq_len(16), 2))
    A <- design_matrix(~ m, data)
    B <- design_matrix(~ m + y, data)
    groups <- design_groups(X, data["g"])
    results <- list(
        crossprod(X, weights = data$y),
        crossprod(X, data$y),
        crossprod(A, B),
        design_statistic(X, "sum", by = groups),
        design_statistic(Z, "sum", by = data$g)
    )
    options(xtx.structured = FALSE)
    # Only the second worker encounters dense rows. It must resume its
    # own chunk after the first worker has finished.
    scale <- rep(1, nrow(data))
    scale[7001:nrow(data)] <- Inf
    sparse <- design_matrix(~ 0 + f1, data)
    y <- cbind(scale, seq_len(nrow(data)))
    xy <- crossprod(sparse, y)
    expect_identical(as.numeric(xy[, 2]), as.numeric(rowsum(y[, 2, drop = FALSE], data$f1)))
    c(results, list(
        crossprod(X),
        crossprod(X, data$y),
        crossprod(X[, c(3L, 1L, 3L)]),
        crossprod(scale * sparse),
        xy,
        design_statistic(X, "sum", by = groups)
    ))
}
for (nt in unique(c(1L, min(2L, .Call(XtX:::C_xtx_omp_max_threads))))) {
    expect_true(strict_identical(batch_results(1024, nt), batch_results(2, nt)), info = paste(nt, "threads, batches"))
}

# Use small integers so dense reference products are exact on every BLAS.
local({
    saved <- XtX:::xtx_min_chunk_rows(128)
    op <- options(xtx.structured = TRUE)
    on.exit({
        XtX:::xtx_min_chunk_rows(saved)
        options(op)
    })
    # Exercise the production tile boundary without repeating a large
    # reference product. Both the final column and row start a new tile.
    v <- as.double(rep_len(-3:3, 2049L))
    b0 <- as.double(rep_len(1:5, 513L))
    wide <- outer(v, b0)
    tiled <- design_matrix(~ 0 + wide)
    expect_identical(unname(crossprod(tiled, weights = v)), sum(v^3) * outer(b0, b0))

    n <- 4097L
    a <- matrix(sample(-3:3, n * 65L, TRUE) * 1.0, n)
    b <- matrix(sample(-3:3, n * 69L, TRUE) * 1.0, n)
    w <- rep_len(c(-1, 2, 3), n)
    x <- design_matrix(~ 0 + a)
    z <- design_matrix(~ 0 + b)
    # Mixed products share the packed dense block while the factor
    # accumulators visit several row ranges within it.
    f <- factor(seq_len(n) %% 2L)
    mixed <- design_matrix(~ a + f:b)
    dense <- as.matrix(mixed)
    # In-place terms split the response columns across ranges. The
    # one-row tail still has to include every response exactly once.
    additive <- design_matrix(~ . - 1, as.data.frame(a))
    response <- cbind(a, b)
    for (nt in unique(c(1L, min(2L, .Call(XtX:::C_xtx_omp_max_threads))))) {
        options(xtx.threads = nt)
        expect_identical(unname(crossprod(x, z)), crossprod(a, b))
        expect_identical(unname(crossprod(x)), crossprod(a))
        expect_identical(unname(crossprod(x, weights = w)), crossprod(a, w * a))
        expect_identical(unname(crossprod(x, b)), crossprod(a, b))
        expect_identical(unname(crossprod(mixed, weights = w)), unname(crossprod(dense, w * dense)))
        expect_identical(unname(crossprod(mixed, dense)), unname(crossprod(dense, dense)))
        expect_identical(unname(crossprod(additive, response)), crossprod(a, response))
    }
})

# A single row has more products than the budget, so workers must
# resume within it. Use exact sums to detect skipped or repeated entries.
local({
    saved <- XtX:::xtx_min_chunk_rows(2)
    op <- options(xtx.structured = FALSE)
    on.exit({
        XtX:::xtx_min_chunk_rows(saved)
        options(op)
    })
    a <- matrix(rep_len(as.double(-3:3), 101L * 75L), 101L)
    b <- a[, 1:63]
    x <- design_matrix(~ 0 + a)
    y <- design_matrix(~ 0 + b)
    j <- c(60:1, 1L)
    for (nt in unique(c(1L, min(2L, .Call(XtX:::C_xtx_omp_max_threads))))) {
        options(xtx.threads = nt)
        expect_identical(unname(crossprod(x)), crossprod(a))
        expect_identical(unname(crossprod(x, y)), crossprod(a, b))
        expect_identical(unname(crossprod(x, b)), crossprod(a, b))
        expect_identical(unname(crossprod(x[, j])), crossprod(a[, j]))
    }
})

# Direct grouped sums with two workers split one column by rows and two
# columns by column. Both paths end with a partial batch at chunk = 2.
direct_sums <- function(chunk, k) {
    saved <- XtX:::xtx_min_chunk_rows(chunk)
    on.exit(XtX:::xtx_min_chunk_rows(saved))
    i <- seq_len(13001L)
    .Call(XtX:::C_xtx_fe_gsum, d$g[i], 40L, Y[i, seq_len(k), drop = FALSE], 2L)
}
for (k in 1:2) {
    ref <- direct_sums(128, k)
    expect_true(strict_identical(direct_sums(2, k), ref))
    i <- seq_len(13001L)
    expect_equal(ref, unname(rowsum(Y[i, seq_len(k), drop = FALSE], d$g[i])), tolerance = 1e-12)
}

# With fewer rows than one block, only the last worker owns any rows.
# The other workers must contribute zeros to every sum.
if (.Call(XtX:::C_xtx_omp_max_threads) >= 3L) {
    XtX:::xtx_min_chunk_rows(2)
    short <- d[1:400, ]
    X <- design_matrix(~ x * f2, short)
    design_threads(1)
    ref <- list(crossprod(X), colSums(X), design_statistic(X, "sum", by = short$g))
    design_threads(3)
    expect_true(strict_identical(list(crossprod(X), colSums(X), design_statistic(X, "sum", by = short$g)), ref))
    XtX:::xtx_min_chunk_rows(old_chunk)
}

design_threads(old_threads)
options(old_opts)

# Numeric columns and factor moments share the same grouped accumulator.
# Check both groupings, including the implicit weight sum and a partial block.
local({
    i <- seq_len(13001L)
    D <- design_matrix(~ x + f2 + y + z + x:f2, d[i, ])
    codes <- list(d$g[i], as.integer(d$f1[i]))
    for (weight in list(NULL, w[i])) {
        X <- as.matrix(D)
        if (!is.null(weight)) X <- weight * X
        for (nt in c(1L, 4L)) {
            M <- .Call(XtX:::C_xtx_fe_struct_gsum, D, weight, codes, c(40L, 12L), nt)
            for (k in seq_along(codes)) {
                expect_equal(unname(M[[k]]), unname(rowsum(X, codes[[k]])), tolerance = 1e-12)
            }
        }
    }
})
