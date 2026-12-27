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
    plan <- design_prepare(D)
    v <- rnorm(p)
    for (ridge in list(rep(0, p), runif(p, .1, .5))) {
        A <- gram_operator(plan, w, ridge, rhs = y)
        G <- crossprod(M, w * M) + diag(ridge, p)
        expect_true(A$compact && A$cells %in% c(15, 60))
        expect_equal(A$diagonal, diag(G))
        expect_equal(A$transpose, drop(crossprod(M, y)))
        expect_equal(A$mult(v), drop(G %*% v))
        expect_equal(A$mult(v), gram_operator(design_prepare(D, cells = FALSE), w, ridge)$mult(v))
        expect_equal(gram_operator(plan, w, ridge, FALSE)$precondition(v), v / diag(G))
        # A CG preconditioner must be symmetric positive definite.
        z <- rnorm(p)
        expect_equal(sum(z * A$precondition(v)), sum(v * A$precondition(z)))
        expect_true(sum(v * A$precondition(v)) > 0)
        if (!any(ridge != 0) && p == A$cells * (1L + as.integer("x" %in% all.vars(formula)))) {
            expect_equal(A$precondition(v), solve(G, v), tolerance = 1e-8)
        }
    }
    P <- unserialize(serialize(plan, NULL))
    expect_equal(gram_operator(P)$mult(v), drop(crossprod(M, M %*% v)))
    expect_equal(gram_operator(plan, 2 * w)$mult(v), drop(crossprod(M, 2 * w * drop(M %*% v))))
}

# Missing combinations, zero weights and singular slopes cannot use
# the inverse for the complete factorial. Products still apply exactly.
for (data in list(subset(d, a != 1 | b != 1), transform(d, x = 1), d)) {
    D <- design_matrix(~ x * a * b, data)
    v <- rnorm(ncol(D))
    w0 <- as.numeric(data$b != 3)
    A <- gram_operator(design_prepare(D), w0, .1)
    expect_true(all(is.finite(gram_operator(D, w0)$precondition(v))))
    expect_equal(A$mult(v), gram_operator(D, w0)$mult(v) + .1 * v)
}
# Explicit contrasts and all-distinct tuples fall back to rows.
expect_false(gram_operator(design_matrix(~ a + b, d, contrasts.arg = list(a = "contr.sum")))$compact)
expect_true(gram_operator(design_matrix(~ a + b + x + I(x^2), d))$compact)
D <- design_matrix(~ a + b, expand.grid(a = factor(1:20), b = factor(1:30)))
expect_false(gram_operator(D)$compact)
expect_error(design_prepare(D, cells = 1))
expect_error(design_prepare(design_prepare(D), cells = FALSE))

# The same local solve covers scalar and matrix-valued terms, reordered
# interactions, shared covariates and non-default reference levels.
d$z <- rnorm(n)
d$s <- runif(n)
d$t <- rnorm(n)
d$a <- relevel(d$a, "3")
for (f in list(
    ~ a * (x + z) + s + t,
    ~ (x + z) * a * b + s,
    ~ b * poly(x, 2) * a,
    ~ splines::ns(x, 3) * a * b + s,
    ~ a * b + x + z,
    ~ a * (x * z) + s,
    ~ a * b * g * (x + z),
    ~ a * b * I(cbind(x, z)) + s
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
    if (length(intersect(all.vars(f), c("a", "b", "g"))) == 1L) {
        expect_equal(B$precondition(v), solve(H + diag(pen), v))
    }
}
# Partial interactions, zero information and dependencies in either
# the local or shared basis must not invalidate the exact product.
for (f in list(~ a * b * x + a * z + s, ~ a * b * (x + z) + s, ~ (a + b) * (x + z) + s)) {
    for (bad in list(transform(d, z = x), transform(d, s = z), d)) {
        D <- design_matrix(f, bad)
        v <- rnorm(ncol(D))
        weight <- if (identical(bad, d)) w * (d$a != 2) else w
        A <- gram_operator(design_prepare(D), weight)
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
