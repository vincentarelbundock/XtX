## Golden fixtures shared with the Python package (python/tests/test_golden.py):
## data and results written by inst/golden/make.R as hex floats, recomputed
## here at threads = 1. The contract (inst/golden/README.md): the matrix and
## the quantities whose arithmetic the shared C core controls are reproduced
## bit for bit; those that go through BLAS (golden_bounds()) within the error
## bound of a different summation order, since the BLAS R loads may not be the
## one that wrote the fixtures. XTX_GOLDEN_BITWISE=1 compares everything bit
## for bit.

if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")

dir <- system.file("golden", package = "XtX")
if (!nzchar(dir)) {
    dir <- file.path("..", "golden")
}
if (!file.exists(file.path(dir, "results.txt"))) {
    exit_file("golden fixtures not found")
}

hexnum <- function(x) as.numeric(x) # as.numeric("0x1.8p+1") reads a hex float

dat <- read.table(
    file.path(dir, "data.txt"),
    sep = "\t",
    header = TRUE,
    colClasses = "character",
    stringsAsFactors = FALSE
)
for (v in c("y", "x", "z", "w")) {
    dat[[v]] <- hexnum(dat[[v]])
}
dat$f <- factor(dat$f)
dat$g <- factor(dat$g)
dat$by <- as.integer(dat$by)

cs <- read.table(
    file.path(dir, "cases.txt"),
    sep = "\t",
    quote = "",
    col.names = c("name", "formula"),
    stringsAsFactors = FALSE
)

lines <- readLines(file.path(dir, "results.txt"))
heads <- seq(1L, length(lines), by = 2L)
res <- list()
for (i in heads) {
    h <- strsplit(lines[i], " ")[[1L]]
    v <- hexnum(strsplit(lines[i + 1L], " ")[[1L]])
    res[[h[2L]]][[h[3L]]] <- matrix(v, as.integer(h[4L]), as.integer(h[5L]))
}

old <- options(xtx.threads = 1L)
expect_equal(XtX:::design_threads(), 1L)

strict <- Sys.getenv("XTX_GOLDEN_BITWISE") == "1"

## For each quantity that goes through BLAS (dsyrk, dgemm, dgemv, dtrmm in
## src/core/structured.c and contract.c): M, the same product with the
## absolute values of the exact inputs, and m, the number of summands of an
## entry. Two summation orders each have an error of at most gamma_K M,
## K = m + 4 (products of up to 5 factors), gamma_k = k u / (1 - k u)
## (Higham, Accuracy and Stability of Numerical Algorithms, section 3.1),
## so they differ by at most 2 gamma_K M.
golden_bounds <- function(r, y, w) {
    X <- abs(r$X)
    n <- nrow(X)
    p <- ncol(X)
    G <- crossprod(X)
    Gw <- crossprod(X, abs(w) * X)
    c(
        list(
            xtx = list(G, n),
            mo_xtx = list(G, n),
            w_mo_xtx = list(Gw, n),
            xty = list(crossprod(X, abs(y)), n),
            mo_xty = list(crossprod(X, abs(y)), n),
            w_mo_xty = list(crossprod(X, abs(w) * abs(y)), n),
            colsums = list(colSums(X), n),
            xb = list(X %*% abs(r$b), p),
            quad = list(rowSums((X %*% abs(r$V)) * X), p * p)
        ),
        if (!x87) golden_moment_bounds(y, w)
    )
}
## The core sums the response moments in long double (as sum() does): the
## fixtures were written with x87's 64-bit significand, and where long double
## is another type (double on arm64 macOS, binary128 on Linux arm64) yty and
## tss are held to the bound of a sum, M from |z| and |z| + |zbar|.
x87 <- identical(.Machine$longdouble.digits, 64L)
golden_moment_bounds <- function(y, w) {
    n <- length(y)
    ay <- abs(y)
    aw <- abs(w)
    yb <- abs(mean(y))
    ybw <- abs(weighted.mean(y, w))
    list(
        mo_yty = list(sum(ay * ay), n),
        w_mo_yty = list(sum(aw * ay * ay), n),
        mo_tss = list(sum((ay + yb)^2), n),
        w_mo_tss = list(sum(aw * (ay + ybw)^2), n)
    )
}
golden_gamma <- function(k) {
    u <- .Machine$double.eps / 2
    k * u / (1 - k * u)
}

## The problems with `got` against `expected` within `bound` (character(0)
## if none).
golden_problems <- function(key, got, expected, bound) {
    tol <- 2 * golden_gamma(bound[[2L]] + 4) * matrix(bound[[1L]], nrow(expected))
    out <- character()
    if (!identical(is.nan(got), is.nan(expected)) || !identical(is.na(got), is.na(expected))) {
        out <- c(out, "NaN/NA entries differ")
    }
    inf <- is.infinite(got) | is.infinite(expected)
    if (any(inf & (got != expected | is.na(got != expected)))) {
        out <- c(out, "infinite entries differ")
    }
    fin <- is.finite(got) & is.finite(expected)
    d <- ifelse(fin, abs(got - expected), 0)
    over <- d > tol # (a structural zero, M = 0, must be exactly zero)
    if (any(over)) {
        out <- c(
            out,
            sprintf(
                "%d of %d entries beyond the bound (max abs diff %.3g, up to %.3g times the bound)",
                sum(over),
                length(over),
                max(d),
                max(d[over] / pmax(tol[over], .Machine$double.xmin))
            )
        )
    }
    if (any(fin & abs(expected) > tol & sign(got) != sign(expected))) {
        out <- c(out, "entries change sign")
    }
    if (length(out)) paste(key, out, sep = ": ") else out
}

bits <- function(x) matrix(as.numeric(x), nrow = NROW(x))
expect_golden <- function(key, got, r, bounds, info) {
    got <- bits(got)
    if (strict || is.null(bounds[[key]])) {
        ## bit for bit (strict_identical(): -0 is not 0)
        e <- r[[key]]
        nbad <- if (identical(dim(got), dim(e))) {
            sum(!mapply(identical, got, e, MoreArgs = list(num.eq = FALSE)))
        } else {
            NA
        }
        return(expect_true(
            strict_identical(got, e),
            info = sprintf("%s: %s: %s of %d entries differ in their bits", info, key, nbad, length(e))
        ))
    }
    p <- golden_problems(key, got, r[[key]], bounds[[key]])
    expect_true(length(p) == 0L, info = paste(info, paste(p, collapse = "; "), sep = ": "))
}
for (k in seq_len(nrow(cs))) {
    nm <- cs$name[k]
    r <- res[[nm]]
    D <- design_matrix(as.formula(cs$formula[k]), dat)
    info <- paste("case", nm)
    bounds <- golden_bounds(r, dat$y, dat$w)
    expect_golden("X", as.matrix(D), r, bounds, info)
    expect_golden("xtx", crossprod(D), r, bounds, info)
    ## (as Python's D.crossprod(weights=w), "wxtx" in test_golden.py)
    expect_golden("w_mo_xtx", crossprod(D, weights = dat$w), r, bounds, info)
    expect_golden("xty", crossprod(D, dat$y), r, bounds, info)
    expect_golden("xb", D %*% drop(r$b), r, bounds, info)
    expect_golden("quad", quadratic_diagonal(D, r$V), r, bounds, info)
    expect_golden("colsums", colSums(D), r, bounds, info)
    expect_golden("gsum", design_statistic(D, "sum", by = dat$by), r, bounds, info)
    for (pre in c("", "w_")) {
        mo <- XtX:::xtx_augmented_gram(D, dat$y, if (pre == "w_") dat$w)
        for (key in c("xtx", "xty", "yty", "tss")) {
            expect_golden(paste0(pre, "mo_", key), mo[[key]], r, bounds, info)
        }
    }
}
options(old)

cases <- read.csv(file.path(dir, "qr.csv"))
for (i in seq_len(nrow(cases))) {
    case <- cases[i, ]
    q <- qr(design_matrix(~ 0 + x, data.frame(x = rep(case$x, 4))))
    b <- as.numeric(qr.coef(q, rep(case$y, 4)))
    expect_true(abs(b - case$coef) <= 1e-12 * abs(case$coef))
    D <- design_matrix(~ 0 + x + z, data.frame(x = c(1, 0), z = c(1, case$delta)))
    expect_equal(qr(D)$rank, case$rank)
}

cases <- read.csv(file.path(dir, "gram.csv"))
for (i in seq_len(nrow(cases))) {
    case <- cases[i, ]
    f <- rep_len(seq_len(case$p), case$n)
    D <- design_matrix(~ 0 + f, data.frame(f = factor(rep(f, 2))))
    actual <- crossprod(D[, seq_len(case$width)], by = rep(1:2, each = case$n))
    expected <- diag(tabulate(f)[seq_len(case$width)], nrow = case$width)
    expect_equal(unname(actual), array(expected, c(case$width, case$width, 2)))
}

d <- read.csv(file.path(dir, "selected.csv"))
D <- design_matrix(~x, d)
expect_true(all(abs(qr.coef(qr(D), 3 * d$x - 2) - c(-2, 3)) <= 1e-7))
J <- D * d$s - D * d$t
V <- matrix(c(1e16, -1e16, 1, 1), 2L)
expect_identical(as.numeric(quadratic_diagonal(J[, c(1, 1)], V)), as.double(d$quad))
