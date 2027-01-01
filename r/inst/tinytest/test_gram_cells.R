if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)
set.seed(4321)
n <- 6000L
d <- data.frame(a = gl(5, 10, n), b = gl(3, 50, n), g = gl(4, 150, n), x = rnorm(n, 2))
w <- runif(n)
w[seq(1, n, 7)] <- 0
y <- rnorm(n)
# Changing the weights or disabling joint cells must leave the first
# operator unchanged. Compare each call with the dense calculation.
local({
    D <- design_matrix(~ a + b + x, d)
    M <- as.matrix(D)
    v <- seq_len(ncol(D))
    first <- gram_operator(D, w, rhs = y)
    expect_true(first$compact)
    expect_equal(first$cells, 15)
    before <- first$mult(v)
    expected <- drop(crossprod(M, w * (M %*% v)))
    rhs <- drop(crossprod(M, y))
    expect_equal(before, expected)
    expect_equal(first$transpose, rhs)
    rows <- gram_operator(D, w, rhs = y, cells = FALSE)
    expect_false(rows$compact)
    expect_null(rows$cells)
    expect_equal(rows$mult(v), expected)
    expect_equal(rows$transpose, rhs)
    second <- gram_operator(D, 1 - w, rhs = y)
    expect_true(second$compact)
    expect_identical(first$mult(v), before)
    expect_equal(second$mult(v), drop(crossprod(M, (1 - w) * (M %*% v))))
    expect_equal(second$transpose, rhs)
    # Subsets, row scales and data replacements have different layouts.
    for (Z in list(D[1:100, ], D[, 1:3], w * D, within(D, x <- x + 1))) {
        op <- gram_operator(Z)
        M <- as.matrix(Z)
        expect_equal(op$diagonal, diag(crossprod(M)))
        expect_equal(op$mult(v[seq_len(ncol(Z))]), drop(crossprod(M, M %*% v[seq_len(ncol(Z))])))
    }
    # An opt-out on the first call must not block later joint summaries.
    fresh <- design_matrix(~ a + b, d)
    expect_false(gram_operator(fresh, cells = FALSE)$compact)
    expect_true(gram_operator(fresh)$compact)
    expect_true(gram_operator(design_matrix(~ a, d), cells = FALSE)$compact)
})

for (formula in list(
    ~ a + b,
    ~ a + b + g,
    ~ a + b + x,
    ~ a * x + b,
    ~ a * b,
    ~ b * a * x,
    ~ x * (a + b),
    ~ x * (b + g + a),
    ~ g * b * a,
    ~ g * x * b * a,
    ~ a * b + g * x
)) {
    D <- design_matrix(formula, d)
    M <- as.matrix(D)
    p <- ncol(M)
    v <- rnorm(p)
    for (ridge in list(rep(0, p), runif(p, .1, .5))) {
        A <- gram_operator(D, w, ridge, rhs = y)
        G <- crossprod(M, w * M) + diag(ridge, p)
        expect_true(A$compact && A$cells %in% c(15, 60))
        expect_equal(A$diagonal, diag(G))
        expect_equal(A$transpose, drop(crossprod(M, y)))
        expect_equal(A$mult(v), drop(G %*% v))
        expect_equal(A$mult(v), gram_operator(D, w, ridge, cells = FALSE)$mult(v))
        expect_equal(gram_operator(D, w, ridge, FALSE)$precondition(v), v / diag(G))
        # A CG preconditioner must be symmetric positive definite.
        z <- rnorm(p)
        expect_equal(sum(z * A$precondition(v)), sum(v * A$precondition(z)))
        expect_true(sum(v * A$precondition(v)) > 0)
        if (!any(ridge != 0) && p == A$cells * (1L + as.integer("x" %in% all.vars(formula)))) {
            expect_equal(A$precondition(v), solve(G, v), tolerance = 1e-8)
        }
    }
    P <- unserialize(serialize(gram_operator(D), NULL))
    expect_equal(P$mult(v), drop(crossprod(M, M %*% v)))
    expect_equal(gram_operator(D, 2 * w)$mult(v), drop(crossprod(M, 2 * w * drop(M %*% v))))
}

# Missing combinations, zero weights and singular slopes cannot use
# the inverse for the complete factorial. Products still apply exactly.
for (data in list(subset(d, a != 1 | b != 1), transform(d, x = 1), d)) {
    D <- design_matrix(~ x * a * b, data)
    v <- rnorm(ncol(D))
    w0 <- as.numeric(data$b != 3)
    A <- gram_operator(D, w0, .1)
    expect_true(all(is.finite(gram_operator(D, w0)$precondition(v))))
    expect_equal(A$mult(v), gram_operator(D, w0)$mult(v) + .1 * v)
}
# Explicit contrasts and all-distinct tuples fall back to rows.
expect_false(gram_operator(design_matrix(~ a + b, d, contrasts.arg = list(a = "contr.sum")))$compact)
expect_true(gram_operator(design_matrix(~ a + b + x + I(x^2), d))$compact)
D <- design_matrix(~ a + b, expand.grid(a = factor(1:20), b = factor(1:30)))
expect_false(gram_operator(D)$compact)
expect_error(gram_operator(D, cells = 1))
expect_error(gram_operator(D, cells = NA))

# The same local solve covers scalar and matrix-valued terms, reordered
# interactions, shared covariates and non-default reference levels.
d$z <- rnorm(n)
d$s <- runif(n)
d$t <- rnorm(n)
d$flag <- seq_len(n) %% 11 < 4
d$a <- relevel(d$a, "3")
for (f in list(
    ~ a * (x + z) + s + t,
    ~ (x + z) * a * b + s,
    ~ b * poly(x, 2) * a,
    ~ splines::ns(x, 3) * a * b + s,
    ~ a * b + x + z,
    ~ a * (x * z) + s,
    ~ a * b * g * (x + z),
    ~ a * b * I(cbind(x, z)) + s,
    ~ a * (poly(x, 2) * poly(z, 3)),
    ~ a * flag * x
)) {
    D <- design_matrix(f, d)
    X <- as.matrix(D)
    v <- rnorm(ncol(D))
    A <- gram_operator(D, w, rhs = y)
    H <- crossprod(X, w * X)
    expect_true(A$compact)
    expect_equal(A$diagonal, diag(H))
    expect_equal(A$mult(v), drop(H %*% v))
    expect_equal(A$transpose, drop(crossprod(X, y)))
    expect_equal(A$mult(A$precondition(v)), setNames(v, colnames(D)), tolerance = 1e-7)
    expect_equal(A$precondition(v), solve(H, v), tolerance = 1e-7)
    pen <- runif(ncol(D))
    B <- gram_operator(D, w, ridge = pen)
    expect_equal(B$mult(v), drop(H %*% v) + pen * v)
    expect_true(sum(v * B$precondition(v)) > 0)
    if (length(intersect(all.vars(f), c("a", "b", "g", "flag"))) == 1L) {
        expect_equal(B$precondition(v), solve(H + diag(pen), v))
    } else {
        ## (a penalty on crossed factors: the diagonal and the blocks)
        expect_equal(B$precondition(v), gram_operator(D, w, pen, cells = FALSE)$precondition(v))
    }
}
# Partial interactions, zero information and dependencies in either
# the local or shared basis must not invalidate the exact product.
for (f in list(~ a * b * x + a * z + s, ~ a * b * (x + z) + s, ~ (a + b) * (x + z) + s)) {
    for (bad in list(transform(d, z = x), transform(d, s = z), d)) {
        D <- design_matrix(f, bad)
        v <- rnorm(ncol(D))
        weight <- if (identical(bad, d)) w * (d$a != 2) else w
        A <- gram_operator(D, weight, cells = FALSE)
        expect_equal(A$mult(v), gram_operator(D, weight)$mult(v))
        expect_true(all(is.finite(A$precondition(v))))
        expect_true(sum(v * A$precondition(v)) > 0)
    }
}

# Many potential cells with few observed tuples uses the bounded hash map.
d <- data.frame(a = gl(200, 20), b = gl(200, 20), x = rnorm(4000))
D <- design_matrix(~ a + b + x, d)
v <- rnorm(ncol(D))
op <- gram_operator(D)
expect_equal(op$cells, 200L)
expect_equal(op$mult(v), gram_operator(D)$mult(v))
