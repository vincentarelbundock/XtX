if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

# Row subsetting: design_matrix(plan, nd)[i, ] is design_matrix(plan, nd[i, ]),
# in the strict sense, on fuzzed data and formulas with transformations,
# interactions, ordered and character factors, logicals and matrix columns.
set.seed(101)
formulas <- list(
    y ~ x1 * f1 + f2,
    y ~ poly(z, 2) * f1 + o1 + ch + lg,
    y ~ x1:f2 + m + log(z),
    y ~ f1 * f2 * ch,
    y ~ 0 + f1 + x2
)
for (k in 1:30) {
    n <- sample(8:40, 1)
    d <- fuzz_data(n, special = TRUE, na = k %% 3 == 0)
    fo <- formulas[[1 + k %% length(formulas)]]
    p <- design_matrix(fo, d)
    D <- design_matrix(p, d)
    idx <- list(
        sample(n, sample(1:n, 1)),
        sample(n, n + 3, replace = TRUE), # repeats
        -sample(n, 2), # negative
        sample(c(TRUE, FALSE), n, TRUE), # logical
        integer(0),
        rev(seq_len(n))
    )
    for (i in idx) {
        a <- capture(function() as.matrix(design_matrix(p, d[i, , drop = FALSE])))
        b <- capture(function() as.matrix(D[i, ]))
        expect_true(same_outcome(a, b), info = paste(deparse(fo), "k =", k))
    }
}

# from a fitted model, and on the fast and general paths alike
d <- fuzz_data(30, special = FALSE)
fit <- lm(y ~ poly(z, 2) * f1 + ch + x1:f2, d)
D <- design_matrix(fit, newdata = d)
i <- c(5, 1, 30, 5)
expect_true(strict_identical(as.matrix(D[i, ]), as.matrix(design_matrix(fit, newdata = d[i, ]))))

# Compact source row names, including a repeated index in a small selection
# and a named logical mask whose names should not reach the selected rows.
plain <- data.frame(x = seq_len(100L))
Dp <- design_matrix(~x, plain)
mask <- setNames(plain$x %% 17L == 0L, letters[(plain$x %% 26L) + 1L])
for (idx in list(c(99L, 3L, 99L), mask, -c(20L, 20L))) {
    expect_identical(as.matrix(Dp[idx, ]), model.matrix(~x, plain[idx, , drop = FALSE]))
}

# products and summaries on the subset agree with the subset of the products
b <- rnorm(ncol(D))
V <- crossprod(matrix(rnorm(ncol(D)^2), ncol(D))) / ncol(D)
X <- as.matrix(D)
expect_equal(drop(D[i, ] %*% b), unname(drop(X[i, ] %*% b)))
expect_equal(quadratic_diagonal(D[i, ], V), unname(rowSums((X[i, ] %*% V) * X[i, ])))
w <- rnorm(length(i))
expect_equal(drop(crossprod(D[i, ], w)), drop(crossprod(X[i, ], w)))

# combinations keep their scales for the selected rows
D1 <- design_matrix(fit, newdata = transform(d, z = z + 0.1))
s0 <- runif(30)
s1 <- runif(30)
J <- s1 * D1 - s0 * D
M <- s1 * as.matrix(D1) - s0 * X
expect_equal(unname(as.matrix(J[i, ])), unname(M[i, ]))
expect_equal(quadratic_diagonal(J[i, ], V), unname(rowSums((M[i, ] %*% V) * M[i, ])))
expect_equal(as.matrix((2 * D)[i, ]), 2 * as.matrix(D[i, ]), check.attributes = FALSE)

# grouped column sums and sparse matrices of a subset
g <- sample(c("a", "b", "c"), length(i), TRUE)
expect_equal(design_statistic(D[i, ], "sum", by = g), rowsum(X[i, ], g), check.attributes = FALSE)
expect_equal(design_statistic(J[i, ], "sum", by = g), rowsum(M[i, ], g), check.attributes = FALSE)
expect_true(strict_identical(as(D[i, ], "CsparseMatrix"), as(as.matrix(D[i, ]), "CsparseMatrix")))

# Reordered and repeated rows must stay aligned whether the parent has
# already served a quadratic diagonal or the subset is its first use.
local({
    op <- options(xtx.structured = FALSE, xtx.dedup = TRUE)
    on.exit(options(op))
    dd <- fuzz_data(400, special = FALSE)
    dd <- dd[sample(400, 3000, TRUE), ]
    fo <- y ~ f1 * f2 + o1
    Dg <- design_matrix(design_matrix(fo, dd), dd)
    ig <- c(sample(3000, 500), 7, 7)
    ## Distinguish levels even when they have the same number of nonzeros.
    Vg <- tcrossprod(sqrt(seq_len(ncol(Dg))))
    M <- model.matrix(fo, dd[ig, ])
    ref <- quad_reference(M, Vg)
    check <- function(sub) {
        q <- quadratic_diagonal(sub, Vg)
        expect_true(within_roundoff(q, ref))
        expect_true(strict_identical(q, quadratic_diagonal(sub, Vg)))
        expect_true(strict_identical(as.matrix(sub), M))
    }
    check(Dg[ig, ])
    invisible(quadratic_diagonal(Dg, Vg))
    warm <- Dg[ig, ]
    check(warm)
    options(xtx.dedup = FALSE)
    expect_true(within_roundoff(quadratic_diagonal(Dg[ig, ], Vg), ref))

    key <- ig %% 7L
    groups <- design_groups(warm, key)
    expected <- group_reference(M, key)
    got <- crossprod(groups, warm)
    expect_true(within_roundoff(got, expected))
    expect_identical(dimnames(got), dimnames(expected$value))
    expect_error(crossprod(groups, Dg[rev(ig), ]), "row selections")
})

# dense designs (non-default model.matrix methods) are subset too
Dd <- XtX:::xtx_dense_design(model.matrix(~ x1 + f1, d))
expect_true(strict_identical(as.matrix(Dd[c(2, 4), ]), model.matrix(~ x1 + f1, d[c(2, 4), ])))

# the subset is a design of its own: reuse, and cached groups are not shared
expect_identical(dim(D[i, ]), c(length(i), ncol(D)))
expect_true(strict_identical(
    as.matrix(design_matrix(D[1:3, ], d[4:6, ])),
    as.matrix(design_matrix(fit, newdata = d[4:6, ]))
))

# errors
expect_equal(as.matrix(D[, 1]), as.matrix(D)[, 1, drop = FALSE], check.attributes = FALSE)
expect_error(D[1:2], "x\\[i, \\]")
expect_error(D[c(1, NA), ], "missing")
expect_error(D[c(1, -2), ], "mix")
expect_error(D[31, ], "out of bounds")
expect_error(D[c(TRUE, FALSE), ], "one per row")
expect_error(D["a", ], "integer or logical")
