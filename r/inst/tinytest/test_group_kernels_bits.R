if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)
ns <- asNamespace("XtX")
set.seed(7)
n <- 3000
G <- 40L
codes <- sample.int(G, n, TRUE)
# crosstab entries: sums in row order, rows by level of a, sorted columns
b <- sample.int(7L, n, TRUE)
w <- runif(n)
ct <- .Call(ns$C_xtx_fe_crosstabs, codes, list(b), w, G, 7L, 1L)[[1L]]
ref <- tapply(w, list(factor(codes, 1:G), factor(b, 1:7)), function(z) Reduce(`+`, z, 0))
ref[is.na(ref)] <- 0
dense <- matrix(0, G, 7L)
for (g in seq_len(G)) {
    e <- seq_len(ct[[1L]][g + 1L] - ct[[1L]][g]) + ct[[1L]][g]
    dense[g, ct[[2L]][e] + 1L] <- ct[[3L]][e]
}
expect_identical(dense, unname(ref))

# lookup, nested, codes of pairs
vals <- rnorm(G)
cc <- c(codes[1:10], NA, 0L, G + 1L)
expect_identical(.Call(ns$C_xtx_fe_lookup, vals, cc), c(vals[codes[1:10]], NA, NA, NA))
expect_true(.Call(ns$C_xtx_fe_nested, rep(1:2, each = n / 2), rep(1:6, each = n / 6), 6L))
expect_false(.Call(ns$C_xtx_fe_nested, b, codes, G))
p <- ns$xtx_key_groups(list(a = codes, b = b))
key <- (codes - 1L) * 7L + b
expect_identical(p$codes, match(key, sort(unique(key))))
expect_identical(p$levels$b, b[match(sort(unique(key)), key)])

# Mix logical codes, simple terms and compound terms over a partial final block.
local({
    set.seed(19)
    n <- 4101
    d <- data.frame(f = factor(sample.int(4, n, TRUE)), h = sample(c(TRUE, FALSE), n, TRUE), x = rnorm(n), z = rnorm(n))
    D <- design_matrix(~ x * f + f:h + z + z:h + x:z, d)
    X <- as.matrix(D)
    g <- seq_len(n) %% 7
    for (w in list(NULL, rnorm(n))) {
        WX <- if (is.null(w)) X else w * X
        scores <- if (is.null(w)) rowsum(D, g) else rowsum(w * D, g)
        expect_equal(unname(scores), unname(rowsum(WX, g)), tolerance = 1e-10)
        expect_equal(unname(crossprod(D, weights = w)), unname(crossprod(X, WX)), tolerance = 1e-10)
    }
})

# Long columns keep small residuals across blocks and workers.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    for (width in c(1L, 7L)) {
        raw <- matrix(0, 65539L, width)
        raw[c(1L, 2049L, 65537L), ] <- c(2^60, 1, -2^60)
        key <- as.integer(seq_len(nrow(raw)) %% 4L == 0L)
        X <- design_matrix(raw)
        group <- design_groups(X, key)
        for (threads in c(1L, 4L)) {
            options(xtx.threads = threads)
            ref <- matrix(c(1, 0), 2L, width)
            expect_identical(unname(design_statistic(X, by = group)), ref)
            for (j in list(1L, c(width, 1L, width))) {
                expect_identical(unname(rowsum(X[, j], group)), ref[, j, drop = FALSE])
            }
        }
    }
})
