# Repeated reductions agree exactly at fixed settings. Check different
# thread counts and implementations against independent dense arithmetic.
# The diagnostic archive observes actual teams in metadata/thread_check.R.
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

forms <- list(~ x * f1 + f2, ~ f1 * f2, ~ x + z + x:z, ~ z:f1:f2 + x)

# Form each term in base R and bound rounding using its absolute value.
# For scaled sums and differences the scale rounds before reduction.
dense_reductions <- function(d, w, wna, Y, Yna) {
    out <- list()
    Z <- model.matrix(~ f2 * z, d)
    for (fo in forms) {
        X <- model.matrix(fo, d)
        calc <- function(f) list(
            "X'X" = crossprod(f(X)),
            "X'WX" = crossprod(f(w * X)),
            "X'WX NA" = crossprod(f(wna * X)),
            "X'Y" = crossprod(f(X), f(Y)),
            "X'Y NA" = crossprod(f(X), f(Yna)),
            "X'Z" = crossprod(f(X), f(Z)),
            "J'J" = crossprod(f(w * X - X)),
            "colSums" = colSums(f(X)),
            "colMeans" = colMeans(f(w * X)),
            "colSums group" = rowsum(f(X), d$g),
            "colMeans group" = rowsum(f(w * X), d$g) / as.vector(table(d$g)),
            "%*%" = f(X) %*% seq_len(ncol(X))
        )
        value <- calc(identity)
        mass <- calc(abs)
        for (key in names(value)) {
            terms <- if (key == "%*%") ncol(X) else if (endsWith(key, " group")) max(table(d$g)) else nrow(X)
            out[[paste(deparse(fo), key)]] <- list(value = value[[key]], absolute = mass[[key]], terms = terms)
        }
    }
    out
}

reductions <- function(d, w, wna, Y, Yna) {
    out <- list()
    for (st in c(TRUE, FALSE)) {
        options(xtx.structured = st)
        for (fo in forms) {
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

# Include a partial final block and allow several workers on a small case.
small <- 1:6500
args <- list(d[small, ], w[small], wna[small], Y[small, ], Yna[small, ])
args[[3]][c(7, 4000, 6499)] <- NA
args[[5]][c(11, 5001), 2] <- NA
old_chunk <- XtX:::xtx_min_chunk_rows(64)
oracle <- do.call(dense_reductions, args)
nmax <- min(4L, .Call(XtX:::C_xtx_omp_max_threads))
for (nt in unique(pmin(c(1L, 2L, 4L), nmax))) {
    design_threads(nt)
    ra <- do.call(reductions, args)
    rb <- do.call(reductions, args)
    expect_identical(names(ra), c(paste("structured", names(oracle)), paste("row", names(oracle))))
    expect_identical(names(rb), names(ra))
    for (k in names(ra)) {
        expected <- oracle[[sub("^[^ ]+ ", "", k)]]
        expect_true(strict_identical(ra[[k]], rb[[k]]), info = paste(nt, "threads, repeated:", k))
        expect_true(within_roundoff(ra[[k]], expected), info = paste(nt, "threads, dense:", k))
        if (endsWith(k, " group")) expect_identical(dimnames(ra[[k]]), dimnames(expected$value))
        if (any(endsWith(k, c(" X'X", " X'WX", " X'WX NA", " J'J")))) {
            expect_true(strict_identical(ra[[k]], t(ra[[k]])), info = paste(nt, "threads, symmetry:", k))
        }
    }
}
XtX:::xtx_min_chunk_rows(old_chunk)

# Use small integers for exact checks even if the worker split changes.
check_short <- function(n, fo, threads) {
    ds <- d[seq_len(n), ]
    ds$x <- round(8 * ds$x)
    ds$y <- round(8 * ds$y)
    D <- design_matrix(fo, ds)
    X <- model.matrix(fo, ds)
    for (nt in threads) {
        design_threads(nt)
        expect_identical(crossprod(D), crossprod(X))
        expect_identical(colSums(D), colSums(X))
        expect_identical(design_statistic(D, "sum", by = ds$g), rowsum(X, ds$g))
        expect_identical(crossprod(D, ds$y), crossprod(X, ds$y))
    }
}
check_short(2000, ~ x * f1 + f2, unique(c(1L, nmax)))
design_threads(1)

# Changing the frequency of interrupt checks must preserve partial sums.
# Keep the worker count and numerical kernel fixed.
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

# A partial block can leave workers with no rows.
if (nmax >= 3L) {
    XtX:::xtx_min_chunk_rows(2)
    check_short(400, ~ x * f2, c(1L, 3L))
    XtX:::xtx_min_chunk_rows(old_chunk)
}

design_threads(old_threads)
options(old_opts)

# Check several groupings, including a partial row block.
local({
    i <- seq_len(13001L)
    D <- design_matrix(~ x + f2 + y + z + x:f2, d[i, ])
    codes <- list(d$g[i], as.integer(d$f1[i]))
    by <- lapply(codes, function(key) design_groups(D, key))
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    for (weight in list(NULL, w[i])) {
        X <- as.matrix(D)
        if (!is.null(weight)) X <- weight * X
        for (nt in c(1L, 4L)) {
            options(xtx.threads = nt)
            M <- design_statistic(D, by = by, weights = weight)
            for (k in seq_along(codes)) {
                expect_true(within_roundoff(M[[k]], group_reference(X, codes[[k]])))
            }
        }
    }
})
