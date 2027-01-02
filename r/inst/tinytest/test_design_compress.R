if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(381)
d <- data.frame(fare = rep(1:13, 60), g = gl(3, 5, 780),
                off = rep(c(0, .25), 390), w = runif(780), y = rbinom(780, 1, .5))
D <- design_matrix(~ fare * g, d)
X <- model.matrix(~ fare * g, d)
stats <- function(y, w, off) list(w = w, wy = w*y, wyy = w*y*y)
first <- function(D, y, w, off) list(n = nrow(D), rhs = crossprod(D, w*y))
a <- design_reduce(D, y = d$y, w = d$w, off = d$off, FUN = first,
                   compress = list(by = "off", statistics = stats))
expect_true(a$compressed)
expect_equal(a$result, first(D, d$y, d$w, d$off))
expect_equal(a$rows, nrow(d))
expect_equal(sum(a$counts), nrow(d))
expect_equal(nrow(a$x), nrow(unique(d[c("fare", "g", "off")])))
expect_equal(crossprod(a$x, a$sums$wy), a$result$rhs)
expect_equal(crossprod(a$x, weights = a$sums$w), crossprod(X, d$w*X))
expect_equal(sum(a$sums$wyy), sum(d$w*d$y^2))

## Match logistic derivatives at a nonzero point including weights and offsets.
score <- function(x, w, wy, off) {
    p <- plogis(drop(x %*% seq(-.1, .1, length.out = ncol(x))) + off)
    list(g = crossprod(x, w*p - wy), H = crossprod(x, weights = w*p*(1-p)))
}
target <- score(D, d$w, d$w*d$y, d$off)
expect_equal(score(a$x, a$sums$w, a$sums$wy, a$keys$off), target)

## Check growth, collisions and a row pattern seen in non-adjacent batches.
calls <- new.env()
calls$n <- 0L
calls$stats <- 0L
read <- function(i) {
    calls$n <- calls$n + 1L
    if (i == 2L) return(d[0, ])
    j <- i - (i > 2L)
    d[(j-1L)*13L + seq_len(13L), ]
}
s <- design_matrix(~ fare * g, read, n_chunks = 61L, prototype = d)
b <- design_reduce(s, y = "y", w = "w", off = "off", FUN = first,
                   compress = list(by = "off", statistics = stats))
expect_equal(calls$n, 61L)
expect_true(b$compressed)
expect_equal(b$result, a$result)
expect_equal(b$sums, a$sums)
expect_equal(b$counts, a$counts)
expect_equal(b$keys, a$keys)
expect_equal(as.matrix(b$x), as.matrix(a$x), check.attributes = FALSE)
expect_equal(score(b$x, b$sums$w, b$sums$wy, b$keys$off), target)

## Discard the table on the second nonempty batch. The normal reduction
## must include the first, overflowing, and all remaining batches once.
calls$n <- 0L
old <- options(xtx.remote_compress_max = 13L)
fallback <- design_reduce(s, y = "y", w = "w", off = "off", FUN = first,
    compress = list(by = "off", statistics = function(...) {
        calls$stats <- calls$stats + 1L
        stats(...)
    }))
options(old)
expect_false(fallback$compressed)
expect_equal(calls$n, 61L)
expect_equal(calls$stats, 2L)
expect_equal(fallback$result, a$result)
expect_true(is.null(fallback$x) && is.null(fallback$sums))
expect_false(design_reduce(D, compress = list(max_bytes = 1))$compressed)
expect_false(design_reduce(matrix(1:15, 5), compress = TRUE)$compressed)
expect_equal(design_reduce(design_matrix(~ 1, d), compress = TRUE)$counts, nrow(d))
expect_equal(design_reduce(design_matrix(y ~ fare * g, d), compress = TRUE)$counts, rep(20,39))
expect_equal(design_reduce(matrix(c(1,1,2,2), 4), compress = TRUE, y = 1:4)$sums$y, c(3,7))
expect_equal(design_reduce(matrix(c(0,-0,0,-0), 4), compress = TRUE)$counts, c(2,2))
expect_false(design_reduce(D, compress = TRUE, y = rep(.Machine$double.xmax, nrow(d)))$compressed)
expect_error(design_reduce(D, compress = TRUE, FUN = NULL, d$y), "named")
expect_error(design_reduce(D, y = d$y, compress = list(by = "oops")), "column")
expect_error(design_reduce(D, y = d$y, compress = list(statistics = function(y) list(a = 1))), "finite")
expect_error(design_reduce(D, compress = list(max_bytes = -1)))
expect_error(design_reduce(s, compress = TRUE, FUN = function(D) stop("callback")), "callback")
expect_error(design_reduce(s, y = "y", compress = list(statistics = function(y) {
    if (calls$n %% 2) list(y = y) else list(z = y)
})), "changed")

if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("arrow", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb())
    DBI::dbWriteTable(con, "trips", d)
    file <- tempfile(fileext = ".parquet")
    DBI::dbExecute(con, sprintf("COPY trips TO %s (FORMAT PARQUET)", DBI::dbQuoteString(con, file)))
    for (src in list(design_matrix(~ fare * g, con, table = "trips", chunk_size = 43),
                     design_matrix(~ fare * g, file, chunk_size = 31))) {
        z <- design_reduce(src, y = "y", w = "w", off = "off", FUN = first,
                           compress = list(by = "off", statistics = stats))
        expect_true(z$compressed)
        expect_equal(z$result, a$result)
        expect_equal(score(z$x, z$sums$w, z$sums$wy, z$keys$off), target)
        f <- design_reduce(src, y = "y", w = "w", off = "off", FUN = first, compress = list(max_bytes = 1))
        expect_false(f$compressed)
        expect_equal(f$result, a$result)
    }
    DBI::dbDisconnect(con, shutdown = TRUE)
    unlink(file)
}

## Centered sums must survive a large common location and zero total weights.
A <- matrix(rep(1:2, 3L), 6L)
m <- design_reduce(A, y = 1e12 + c(1, 1, 2, 2, 3, 3), w = rep(c(2, 0), 3L),
                     compress = list(moments = c("y", "w")))
expect_equal(m$moments$mean, c(1e12 + 2, 0))
expect_equal(m$moments$ss, c(4, 0))
expect_error(design_reduce(A, y = 1:6, w = -(1:6), compress = list(moments = c("y","w"))))

## The small terms of a sum survive large ones that cancel, in any order, within a batch and between batches.
set.seed(12)
far <- round(rnorm(400) * 2^60)
near <- rep(1:3, length.out = 400)
h <- data.frame(k = rep(1:4, 300), y = c(far, near, -far))
orders <- c(list(seq_len(1200)), replicate(3, sample(1200), simplify = FALSE))
for (o in orders) {
    e <- h[o, ]
    want <- as.vector(tapply(rep(c(0, 1, 0), each = 400)[o] * e$y, factor(e$k, unique(e$k)), sum))
    expect_identical(design_reduce(design_matrix(~ k, e), y = e$y, compress = TRUE)$sums$y, want)
    b <- design_matrix(~ k, function(i) e[seq(7 * i - 6, min(7 * i, 1200)), ], n_chunks = 172, prototype = h)
    z <- design_reduce(b, y = "y", compress = TRUE)
    expect_identical(z$sums$y, want)
    expect_identical(z$counts, rep(300, 4))
}
expect_identical(design_reduce(matrix(1, 3), y = c(2^60, 1, -2^60), compress = TRUE)$sums$y, 1)
## (also beside the cells of the moments, and next to the largest number)
m <- design_reduce(matrix(1, 4), y = c(2^60, 1, 3, -2^60), w = rep(1, 4), compress = list(moments = c("y", "w")))
expect_identical(m$sums, list(y = 4, w = 4))
big <- .Machine$double.xmax
expect_identical(design_reduce(matrix(1, 3), y = c(big, 1, -big), compress = TRUE)$sums$y, 1)
