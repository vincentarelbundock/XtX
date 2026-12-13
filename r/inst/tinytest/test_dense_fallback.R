if (!at_home()) exit_file("at home only: not run on CRAN")
source("helpers.R")
library(XtX)

# as_design(), plain matrices in the design functions, and
# design_matrix(fallback = TRUE): one code path whether a design could be
# built or not.

set.seed(21)
d <- data.frame(y = rnorm(40), x = rnorm(40), f = gl(4, 10))
m <- lm(y ~ x * f, d)
M <- model.matrix(m)
S <- design_matrix(m, newdata = d)
D <- as_design(M)
w <- runif(40)
V <- crossprod(matrix(rnorm(64), 8)) / 8
g <- rep(c(2, 1, 3), length.out = 40)
H <- matrix(rnorm(40 * 3), 40, 3)

# as_design(): a design backed by the matrix, which it gives back
expect_true(inherits(D, "xtx_matrix"))
expect_identical(as.matrix(D), M)
expect_identical(dim(D), dim(M))
expect_identical(colnames(D), colnames(M))
expect_identical(as_design(S), S)
expect_identical(as.matrix(as_design(unname(M))), unname(M))
expect_equal(design_statistic(w * as_design(unname(M)), "sum", by = g), rowsum(w * unname(M), g), check.attributes = FALSE)
expect_error(as_design(M[, c(1, 1)]), "unique")
expect_error(as_design(matrix("a", 2, 2, dimnames = list(NULL, c("a", "b")))), "numeric")
Mi <- matrix(1:4, 2, dimnames = list(NULL, c("a", "b")))
expect_identical(as.matrix(as_design(Mi)), matrix(as.double(1:4), 2, dimnames = list(NULL, c("a", "b"))))

# Scaled dense predictions with several coefficient columns and a final
# partial block. Row scales must be applied before the dot product.
Mb <- matrix(rnorm(35001L * 2L), ncol = 2L)
Bb <- matrix(rnorm(6L), nrow = 2L)
for (s in list(-2, runif(nrow(Mb))))
    expect_equal((s * as_design(Mb)) %*% Bb, (s * Mb) %*% Bb)
Mc <- rbind(c(1 + .Machine$double.eps, 1), c(1, 1))
bc <- c(1, -1)
expect_identical((3 * as_design(Mc)) %*% bc, (3 * Mc) %*% bc)
# Extreme values, NA and NaN follow R's choice of matrix product.
for (v in list(c(NA, NaN, Inf, -Inf), c(1e308, 1e-308, 0, -1))) {
    Me <- matrix(v, 2L)
    se <- c(2, 0)
    expect_identical((se * as_design(Me)) %*% bc, (se * Me) %*% bc)
}

# every operation agrees between the dense-backed and the structured design
for (X in list(D, S)) {
    expect_equal(drop(X %*% coef(m)), drop(M %*% coef(m)), check.attributes = FALSE)
    expect_equal(as.matrix(w * X - (2 * w) * X), w * M - 2 * w * M, check.attributes = FALSE)
    expect_equal(as.matrix(X[c(5, 1, 2), ]), M[c(5, 1, 2), ], check.attributes = FALSE)
    expect_equal(crossprod(X, w), crossprod(M, w), check.attributes = FALSE)
    expect_equal(crossprod(H, X), crossprod(H, M), check.attributes = FALSE)
    expect_equal(design_statistic(w * X, "sum", by = g), rowsum(w * M, g), check.attributes = FALSE)
    expect_equal(quadratic_diagonal(w * X, V), unname(rowSums(((w * M) %*% V) * (w * M))))
}
# a dense-backed and a structured design combine
expect_equal(as.matrix(w * D - (2 * w) * S), w * M - 2 * w * M, check.attributes = FALSE)

# plain matrices: quadratic_diagonal(), grouped design_statistic(),
# design_group_sums()
J <- w * M
expect_identical(quadratic_diagonal(J, V), unname(rowSums((J %*% V) * J)))
expect_identical(design_statistic(J, "sum", by = g), rowsum(J, g))
expect_equal(design_statistic(J, "mean", by = g), rowsum(J, g) / as.vector(table(g)), check.attributes = FALSE)
expect_identical(colSums(J), base::colSums(J))
expect_identical(colMeans(J), base::colMeans(J))
codes <- structure(list(codes = as.integer(g), G = 3L), class = "xtx_codes")
expect_equal(XtX:::design_group_sums(M, list(codes), w = w)[[1L]]$S,
             XtX:::design_group_sums(S, list(codes), w = w)[[1L]]$S)
expect_error(quadratic_diagonal(matrix("a", 2, 2), diag(2)), "numeric")

# design_matrix(fallback = TRUE)
# a design that can be built: unchanged
expect_identical(as.matrix(design_matrix(m, newdata = d, fallback = TRUE)), as.matrix(S))
# one that cannot (here a fitted class whose design_parts() method fails,
# while stats can still build its matrix): the dense matrix of
# predict.lm(), as a design
registerS3method("design_parts", "xtx_test_broken",
                 function(model, ...) stop("cannot build"), envir = asNamespace("XtX"))
obj <- structure(list(terms = terms(m), xlevels = m$xlevels, contrasts = m$contrasts),
                 class = "xtx_test_broken")
nd <- d[c(3, 17, 40), ]
expect_error(design_matrix(obj, newdata = nd), "cannot build")
fb <- design_matrix(obj, newdata = nd, fallback = TRUE)
expect_true(inherits(fb, "xtx_matrix"))
expect_equal(as.matrix(fb), M[c(3, 17, 40), ], check.attributes = FALSE)
expect_equal(drop(fb %*% coef(m)), unname(predict(m, nd)))
expect_equal(quadratic_diagonal(fb, V), quadratic_diagonal(S[c(3, 17, 40), ], V))
# when stats fails too, the original error
expect_error(design_matrix(obj, newdata = d[, c("y", "f")], fallback = TRUE), "cannot build")
expect_error(design_matrix(structure(list(), class = "xtx_test_none"), newdata = d, fallback = TRUE),
             "terms")
expect_error(design_matrix(m, newdata = d, fallback = NA), "fallback")

# grouped sums of dense-backed designs (the sparse indicator kernel) agree
# with rowsum() on the dense matrix: plain, scaled, combined, means, NA
# groups, groups not sorted, an integer matrix; a missing group in a plain
# vector is an error
gg <- c(NA, rep(c(3, 1, 2), length.out = 39))
gg2 <- gg
gg2[1L] <- 3
for (X in list(D, w * D, w * D - (2 * w) * D, w * D - (2 * w) * as_design(2 * M))) {
    Md <- as.matrix(X)
    expect_error(design_statistic(X, "sum", by = gg), "missing values")
    expect_equal(design_statistic(X, "sum", by = gg2), rowsum(Md, gg2), check.attributes = FALSE)
    expect_identical(rownames(design_statistic(X, "sum", by = gg2)), c("1", "2", "3"))
    expect_equal(design_statistic(X, "mean", by = g), rowsum(Md, g) / as.vector(table(g)),
                 check.attributes = FALSE)
}
Di <- as_design(matrix(1:12, 6, dimnames = list(NULL, c("a", "b"))))
expect_identical(design_statistic(Di, "sum", by = rep(1:2, 3)), rowsum(matrix(as.double(1:12), 6, dimnames = list(NULL, c("a", "b"))), rep(1:2, 3)))
# non-finite values propagate as in rowsum()
Mn <- M; Mn[2, 3] <- NA; Mn[5, 1] <- Inf
expect_equal(design_statistic(as_design(Mn), "sum", by = g), rowsum(Mn, g), check.attributes = FALSE)
# integer codes 1..G (the shortcut) and codes with gaps or out of order
for (gi in list(as.integer(g), c(4L, as.integer(g[-1])), c(2L, rep(1L, 39)))) {
    expect_equal(design_statistic(w * D, "sum", by = gi), rowsum(w * M, gi), check.attributes = FALSE)
    expect_equal(design_statistic(w * S, "sum", by = gi), rowsum(w * M, gi), check.attributes = FALSE)
    expect_identical(rownames(design_statistic(w * D, "sum", by = gi)), rownames(rowsum(w * M, gi)))
}
