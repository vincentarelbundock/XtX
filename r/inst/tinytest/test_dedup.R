# Reuse of identical rows preserves accuracy, missing values and order.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)
## the search of a costly row kernel, cost the square of a row
search_groups <- function(D) {
    J <- XtX:::as_jac(D)
    XtX:::xtx_dedup_groups(J, cost = XtX:::xtx_row_cost(J)^2)
}
old <- options(xtx.dedup = "auto")

with_mode <- function(mode, f) {
    op <- options(xtx.dedup = mode)
    on.exit(options(op))
    f()
}

set.seed(31)
base <- fuzz_data(40, special = TRUE, na = TRUE)
d <- base[sample(nrow(base), 4000, replace = TRUE), ] # many duplicates
d$x1[1:3] <- c(0, -0, NaN) # distinct bits, same value
p <- design_matrix(
    y ~ x1 * f1 + poly(z, 2) + ch + lg + o1,
    base[stats::complete.cases(base), ],
    contrasts.arg = list(f1 = "contr.sum")
)

for (k in 1:2) {
    # fresh objects, then cached groups
    D_on <- design_matrix(p, d)
    D_off <- design_matrix(p, d)
    P <- ncol(D_on)
    b <- rnorm(P)
    B <- matrix(rnorm(2 * P), P)
    w <- rnorm(nrow(d))
    w[5] <- NA
    V <- crossprod(matrix(rnorm(P * P), P))
    g <- sample(c("a", "b", "c"), nrow(d), TRUE)
    X <- as.matrix(D_off)
    refs <- list(
        diagonal = quad_reference(X, V), vector = product_reference(X, b),
        matrix = product_reference(X, B), score = product_reference(t(X), w),
        groups = group_reference(w * X, g)
    )
    for (mode in c(TRUE, FALSE)) {
        D <- if (mode) D_on else D_off
        run <- function() with_mode(mode, function() list(
            diagonal = quadratic_diagonal(D, V), vector = D %*% b,
            matrix = D %*% B, score = crossprod(D, w),
            groups = design_statistic(w * D, "sum", by = g)
        ))
        results <- run()
        expect_true(strict_identical(results, run()))
        for (key in names(refs)) {
            expect_true(within_roundoff(results[[key]], refs[[key]]), info = paste(mode, key))
        }
        expect_identical(dimnames(results$groups), dimnames(refs$groups$value))
    }
    expect_true(is.list(D_on$cache$groups))
    expect_true(length(D_on$cache$groups$first) < nrow(d) / 2)
}

# Jacobians: scales are part of each row's pattern
X0 <- design_matrix(p, d)
X1 <- design_matrix(p, transform(d, x1 = x1 + 1))
s0 <- stats::plogis(rnorm(40))[match(rownames(d), rownames(d))]
s0 <- rep_len(stats::runif(13), nrow(d)) # breaks some duplicate patterns
J_on <- 0.5 * X1 - s0 * X0
J_off <- 0.5 * X1 - s0 * X0
V <- crossprod(matrix(rnorm(ncol(X0)^2), ncol(X0)))
J <- 0.5 * as.matrix(X1) - s0 * as.matrix(X0)
qref <- quad_reference(J, V)
ones <- rep(1, nrow(d))
sref <- product_reference(t(J), ones)
for (mode in c(TRUE, FALSE)) {
    D <- if (mode) J_on else J_off
    expect_true(within_roundoff(with_mode(mode, function() quadratic_diagonal(D, V)), qref))
    expect_true(within_roundoff(with_mode(mode, function() crossprod(D, ones)), sref))
}

# auto mode: no groups when every row is distinct
du <- data.frame(x = rnorm(5000), f = gl(5, 1000))
Du <- design_matrix(~ x * f, du)
q <- quadratic_diagonal(Du, diag(ncol(Du)))
expect_null(Du$cache$groups) # no search
ref <- quad_reference(model.matrix(~ x * f, du), diag(ncol(Du)))
expect_true(within_roundoff(q, ref))
expect_true(within_roundoff(with_mode(FALSE, function() quadratic_diagonal(Du, diag(ncol(Du)))), ref))

options(old)

# a costly kernel on distinct rows: no search of the rows either. The bound
# on the distinct rows (the product of the distinct values of each input)
# stops counting the values of x as soon as the search can no longer pay,
# long before the end of the column, and nothing is cached as the groups.
op <- options(xtx.dedup = "auto")
Dd <- design_matrix(~ poly(x, 3) * f, du, contrasts.arg = list(f = "contr.sum"))
Dd <- XtX:::xtx_freeze(Dd)
qd <- quadratic_diagonal(Dd, diag(ncol(Dd)))
invisible(search_groups(Dd))
expect_null(Dd$cache$groups)
memo <- Dd$cache
cnt <- memo[[paste0("distinct", match("poly(x, 3)", names(Dd$vars)))]]
expect_false(cnt$exact)
expect_true(cnt$count < nrow(du) / 2)
ref <- quad_reference(model.matrix(~ poly(x, 3) * f, du, contrasts.arg = list(f = "contr.sum")), diag(ncol(Dd)))
expect_true(within_roundoff(qd, ref))
expect_true(within_roundoff(with_mode(TRUE, function() quadratic_diagonal(Dd, diag(ncol(Dd)))), ref))
options(op)

# The bound sees repeated rows of factors and of numeric columns with few
# values. Check the automatic and both forced settings against base R.
op <- options(xtx.dedup = "auto")
set.seed(32)
dl <- data.frame(
    f = factor(sample(5, 6000, TRUE)),
    g = factor(sample(4, 6000, TRUE)),
    h = factor(sample(3, 6000, TRUE)),
    x50 = sample(rnorm(50), 6000, TRUE)
)
## (poly() can give equal inputs rows that differ in the last bits: the
## distinct rows of its matrix, not the 50 values of x50)
u <- nrow(unique(unclass(poly(dl$x50, 2))))
most <- c(5 * 4 * 3, 5 * u)
for (k in 1:2) {
    f <- list(~ f * g * h, ~ poly(x50, 2) * f)[[k]]
    D <- XtX:::xtx_freeze(design_matrix(f, dl))
    V <- crossprod(matrix(rnorm(ncol(D)^2), ncol(D)))
    q <- quadratic_diagonal(D, V)
    expect_null(D$cache$groups) # the structured kernel computes every row
    invisible(search_groups(D))
    expect_true(is.list(D$cache$groups))
    expect_true(length(D$cache$groups$first) <= most[k])
    ref <- quad_reference(model.matrix(f, dl), V)
    expect_true(within_roundoff(q, ref))
    for (mode in c(FALSE, TRUE)) {
        expect_true(within_roundoff(with_mode(mode, function() quadratic_diagonal(design_matrix(f, dl), V)), ref))
    }
}
# a double column counts its distinct values (rows), not its type
D <- XtX:::xtx_freeze(design_matrix(~ poly(x50, 2) * f, dl))
expect_true(XtX:::xtx_dedup_bound_below(XtX:::as_jac(D), 5 * u + 1))
expect_false(XtX:::xtx_dedup_bound_below(XtX:::as_jac(D), 5 * u))
# Derived counts must not expose the private variable or travel with a changed column.
D2 <- design_replace(D, list(f = factor(rep(1, 6000), levels = 1:5)))
J2 <- 0.5 * D2 - 0.25 * D
memo <- D$cache
key <- paste0("distinct", match("poly(x50, 2)", names(D$vars)))
expect_equal(memo[[key]]$count, u)
expect_null(memo[[key]]$v)
## (f in each design: 5 levels each; the shared column once: 5 * 5 * u)
expect_true(XtX:::xtx_dedup_bound_below(J2, 25 * u + 1))
expect_false(XtX:::xtx_dedup_bound_below(J2, 25 * u))
options(op)

# xtx_distinct_count(): by the bits (0 and -0, NA and NaN differ), rows of a
# matrix, integers as doubles, factors by their levels and NA; a count
# stopped at a limit is limit + 1
cnt <- XtX:::xtx_distinct_count
expect_identical(cnt(c(0, -0, NA, NaN, 1, 1), Inf), 5)
expect_identical(cnt(cbind(c(1, 1, 2), c(1, 3, 3)), Inf), 3)
expect_identical(cnt(c(1L, 2L, 2L, NA), Inf), 3)
expect_identical(cnt(as.double(1:100), 10), 11)
expect_equal(cnt(factor(c("a", NA), levels = c("a", "b", "c")), Inf, nlevs = 3L), 4)


# Explicit grouping can discover correlated repeats that a product of
# marginal cardinalities misses. Keep the partition for the next call.
local({
    old <- options(xtx.dedup = TRUE)
    on.exit(options(old))
    for (copies in 1:2) {
        i <- rep(seq_len(64L), copies)
        D <- XtX:::xtx_freeze(design_matrix(~ x + y, data.frame(x = i, y = 2 * i)))
        J <- D + D
        b <- seq_len(ncol(J))
        ref <- with_mode(FALSE, function() J %*% b)
        expect_identical(J %*% b, ref)
        expect_equal(length(J$cache$groups$first), 64L)
        g <- XtX:::xtx_projection_groups(J, NULL, Inf)
        expect_identical(is.null(g), copies == 1L)
        expect_identical(with_mode("auto", function() J %*% b), ref)
        expect_identical(quadratic_diagonal(J, diag(ncol(J))),
                         with_mode(FALSE, function() quadratic_diagonal(J, diag(ncol(J)))))
    }
})
