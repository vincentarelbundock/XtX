if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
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
expect_equal(
    design_statistic(w * as_design(unname(M)), "sum", by = g),
    rowsum(w * unname(M), g),
    check.attributes = FALSE
)
expect_error(as_design(M[, c(1, 1)]), "unique")
expect_error(as_design(matrix("a", 2, 2, dimnames = list(NULL, c("a", "b")))), "numeric")
Mi <- matrix(1:4, 2, dimnames = list(NULL, c("a", "b")))
expect_identical(as.matrix(as_design(Mi)), matrix(as.double(1:4), 2, dimnames = list(NULL, c("a", "b"))))

# Scaled dense predictions with several coefficient columns and a final
# partial block. Row scales must be applied before the dot product.
Mb <- matrix(rnorm(35001L * 2L), ncol = 2L)
Bb <- matrix(rnorm(6L), nrow = 2L)
for (s in list(-2, runif(nrow(Mb)))) {
    expect_equal((s * as_design(Mb)) %*% Bb, (s * Mb) %*% Bb)
}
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
    ## (several groupings: one pass over the rows)
    by <- list(design_groups(X, data.frame(g = g)), design_groups(X, data.frame(h = w > 1)))
    s2 <- design_statistic(w * X, "sum", by = by)
    expect_equal(s2[[1L]], rowsum(w * M, g), check.attributes = FALSE)
    expect_equal(s2[[2L]], rowsum(w * M, w > 1), check.attributes = FALSE)
    expect_equal(quadratic_diagonal(w * X, V), unname(rowSums(((w * M) %*% V) * (w * M))))
}
# a dense-backed and a structured design combine
expect_equal(as.matrix(w * D - (2 * w) * S), w * M - 2 * w * M, check.attributes = FALSE)

# plain matrices: quadratic_diagonal(), grouped design_statistic()
J <- w * M
expect_equal(quadratic_diagonal(J, V), unname(rowSums((J %*% V) * J)), tolerance = 1e-14)
count <- as.vector(table(g))
for (stat in c("sum", "mean")) {
    divisor <- if (stat == "mean") count else 1
    ref <- list(value = rowsum(J, g) / divisor, absolute = rowsum(abs(J), g) / divisor, terms = max(count))
    got <- design_statistic(J, stat, by = g)
    expect_identical(dimnames(got), dimnames(ref$value))
    expect_true(within_roundoff(got, ref))
}
expect_identical(colSums(J), base::colSums(J))
expect_identical(colMeans(J), base::colMeans(J))
expect_error(quadratic_diagonal(matrix("a", 2, 2), diag(2)), "numeric")

# design_matrix(fallback = TRUE)
# a design that can be built: unchanged
expect_identical(as.matrix(design_matrix(m, newdata = d, fallback = TRUE)), as.matrix(S))
# a model that is not supported, or whose method fails, stays an error:
# nothing says that the matrix of stats is that of the model
registerS3method(
    "design_parts",
    "xtx_test_broken",
    function(model, ...) stop("cannot build"),
    envir = asNamespace("XtX")
)
obj <- structure(list(terms = terms(m), xlevels = m$xlevels, contrasts = m$contrasts), class = "xtx_test_broken")
nd <- d[c(3, 17, 40), ]
expect_error(design_matrix(obj, newdata = nd, fallback = TRUE), "cannot build")
class(obj) <- "xtx_test_none"
expect_error(design_matrix(obj, newdata = nd, fallback = TRUE), "not supported")
# when stats fails too, the original error
expect_error(design_matrix(y ~ x + nowhere, d, fallback = TRUE), "nowhere")
expect_error(design_matrix(m, newdata = d, fallback = NA), "fallback")
# a level that the plan does not know is an error, never a column of its own
new <- transform(nd, f = factor(c("1", "z", "4")))
for (obj in list(design_matrix(y ~ x * f, d, output = "plan"), design_matrix(m, output = "plan"), S)) {
    expect_error(design_matrix(obj, new), "new level")
    expect_error(design_matrix(obj, new, fallback = TRUE), "new level")
}
expect_error(design_matrix(m, newdata = new, fallback = TRUE), "new level")
# the dense matrix of a plan has its columns
plan <- design_matrix(m, output = "plan")
dense <- XtX:::xtx_fallback_dense(plan, nd[nd$f != "4", ], NULL, NULL, na.pass, NULL, FALSE, list(), environment())
expect_equal(dense, M[c(3, 17), ], check.attributes = FALSE)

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
    expect_equal(design_statistic(X, "mean", by = g), rowsum(Md, g) / as.vector(table(g)), check.attributes = FALSE)
}
Di <- as_design(matrix(1:12, 6, dimnames = list(NULL, c("a", "b"))))
expect_identical(
    design_statistic(Di, "sum", by = rep(1:2, 3)),
    rowsum(matrix(as.double(1:12), 6, dimnames = list(NULL, c("a", "b"))), rep(1:2, 3))
)
# non-finite values propagate as in rowsum()
Mn <- M
Mn[2, 3] <- NA
Mn[5, 1] <- Inf
expect_equal(design_statistic(as_design(Mn), "sum", by = g), rowsum(Mn, g), check.attributes = FALSE)
# integer codes 1..G (the shortcut) and codes with gaps or out of order
for (gi in list(as.integer(g), c(4L, as.integer(g[-1])), c(2L, rep(1L, 39)))) {
    expect_equal(design_statistic(w * D, "sum", by = gi), rowsum(w * M, gi), check.attributes = FALSE)
    expect_equal(design_statistic(w * S, "sum", by = gi), rowsum(w * M, gi), check.attributes = FALSE)
    expect_identical(rownames(design_statistic(w * D, "sum", by = gi)), rownames(rowsum(w * M, gi)))
}

# Regressions found by Roborev job 1265 (was test_review2_regressions.R)
set.seed(11)
d <- fuzz_data(50, special = FALSE)

# 1. A plan refuses a formula whose response is also on the right-hand side
expect_error(plan_of(y ~ y + x1, d), "right-hand side")
expect_inherits(plan_of(y ~ x1 + y:f1, d), "xtx_plan") # interactions with y are fine

# 2. The stats fallback does not evaluate the caller's arguments twice
calls <- 0
make_data <- function() {
    calls <<- calls + 1
    d
}
X <- as.matrix(design_matrix(stats::lm(y ~ x1 + f1, data = make_data())))
expect_equal(calls, 1)
calls <- 0
D <- design_matrix(stats::lm(y ~ x1, data = make_data()))
expect_equal(calls, 1)
# omitted arguments stay omitted; supplied ones are passed on
registerS3method("model.matrix", "xtx_args_formula", function(object, ...) names(list(...)), envir = globalenv())
fo <- structure(y ~ x1, class = c("xtx_args_formula", "formula"))
expect_null(as.matrix(design_matrix(fo)))
expect_identical(as.matrix(design_matrix(fo, data = d)), "data")
expect_identical(as.matrix(design_matrix(fo, xlev = list())), "xlev")

# 3. Fast path falling back after evaluating: transformations run once
counter <- new.env()
counter$n <- 0
tick <- function(x) {
    counter$n <- counter$n + 1
    x
}
p <- plan_of(y ~ tick(x1) + f1, d)
nd <- d[1:5, ]
nd$f1 <- factor(as.character(nd$f1), levels = rev(levels(d$f1))) # forces fallback
counter$n <- 0
X3 <- as.matrix(design_matrix(p, nd))
expect_equal(counter$n, 1)
ref <- stats::model.matrix(
    p$terms,
    stats::model.frame(p$terms, nd, xlev = p$xlevels, na.action = stats::na.pass),
    contrasts.arg = p$contrasts
)
expect_true(strict_identical(X3, ref))
# fallback errors are the reference's errors
nd2 <- d[1:5, ]
nd2$f1 <- factor(c("a", "b", "q", "a", "b"))
expect_true(same_outcome(
    capture(function() as.matrix(design_matrix(p, nd2))),
    capture(function() {
        stats::model.matrix(
            p$terms,
            stats::model.frame(
                p$terms,
                nd2,
                xlev = p$xlevels,
                na.action = stats::na.pass
            ),
            contrasts.arg = p$contrasts
        )
    })
))
# a fallback with NA rows dropped by na.omit keeps the reference row names
nd3 <- transform(d[1:6, ], x1 = replace(x1, 2, NA))
nd3$f1 <- factor(as.character(nd3$f1), levels = rev(levels(d$f1)))
expect_true(strict_identical(
    as.matrix(design_matrix(p, nd3, na.action = stats::na.omit)),
    stats::model.matrix(
        p$terms,
        stats::model.frame(p$terms, nd3, xlev = p$xlevels, na.action = stats::na.omit),
        contrasts.arg = p$contrasts
    )
))

# 4. The quadratic form sums like rowSums(): no overflow from cancelling terms
d4 <- data.frame(a = 1, b = 1)
D4 <- design_matrix(~ 0 + a + b, d4)
V4 <- matrix(c(1e308, 1e308, 1e308, -1e308), 2)
X4 <- as.matrix(D4)
expect_identical(quadratic_diagonal(D4, V4), unname(rowSums((X4 %*% V4) * X4)))

# 5. A method returning NULL is returned as is
registerS3method("model.matrix", "xtx_null_formula", function(object, ...) NULL, envir = globalenv())
fo5 <- structure(y ~ x1, class = c("xtx_null_formula", "formula"))
expect_null(as.matrix(design_matrix(fo5)))
expect_null(as.matrix(design_matrix(fo5)))

## a request that is an error stays one with `fallback`
local({
    d <- data.frame(y = c(1, 3, 2, 5, 4, 6), h = gl(3, 2))
    m <- lm(y ~ h, d)
    contrasts <- list(h = "contr.sum")
    for (fallback in c(FALSE, TRUE)) {
        expect_error(design_matrix(m, d[1:3, ], newdata = d, fallback = fallback), "only one of `data` and `newdata`")
        expect_error(design_matrix(m, newdata = d, contrasts.arg = contrasts, fallback = fallback), "has its own")
        expect_error(design_matrix(m, xlev = list(h = levels(d$h)), fallback = fallback), "has its own")
        expect_error(design_matrix(~h, d, contrasts.arg = "contr.sum", fallback = fallback), "list")
    }
    expect_equal(as.matrix(design_matrix(m, newdata = d, fallback = TRUE)), model.matrix(m), check.attributes = FALSE)
})
