## Compare the same model.matrix() inputs and independent dense R
## references in both languages. See inst/golden/README.md.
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

golden_bounds <- function(r, y, w, by) {
    X <- abs(r$X)
    n <- nrow(X)
    p <- ncol(X)
    G <- crossprod(X)
    Gw <- crossprod(X, abs(w) * X)
    list(
        xtx = list(G, n),
        mo_xtx = list(G, n),
        w_mo_xtx = list(Gw, n),
        xty = list(crossprod(X, abs(y)), n),
        mo_xty = list(crossprod(X, abs(y)), n),
        w_mo_xty = list(crossprod(X, abs(w) * abs(y)), n),
        colsums = list(colSums(X), n),
        gsum = list(rowsum(X, by), max(table(by))),
        xb = list(X %*% abs(r$b), p),
        quad = list(rowSums((X %*% abs(r$V)) * X), p * p)
    )
}

expect_golden <- function(key, got, r, bounds, info) {
    got <- matrix(as.numeric(got), nrow = NROW(got))
    expected <- r[[key]]
    ok <- if (key == "X") {
        strict_identical(got, expected)
    } else {
        b <- bounds[[key]]
        stopifnot(!is.null(b))
        ref <- list(value = expected, absolute = matrix(b[[1L]], nrow(expected)), terms = b[[2L]])
        within_roundoff(got, ref)
    }
    expect_true(ok, info = paste(info, key))
}

for (k in seq_len(nrow(cs))) {
    nm <- cs$name[k]
    r <- res[[nm]]
    D <- design_matrix(as.formula(cs$formula[k]), dat)
    info <- paste("case", nm)
    bounds <- golden_bounds(r, dat$y, dat$w, dat$by)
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
        w <- if (pre == "w_") dat$w
        mo <- list(xtx = crossprod(D, weights = w),
                   xty = crossprod(D, if (is.null(w)) dat$y else w * dat$y))
        for (key in c("xtx", "xty")) {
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
