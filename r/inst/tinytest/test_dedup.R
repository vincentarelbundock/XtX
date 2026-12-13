# Grouping identical rows never changes results.
if (!at_home()) exit_file("at home only: not run on CRAN")
source("helpers.R")
library(XtX)
## the search of a costly row kernel, cost the square of a row
search_groups <- function(D) { J <- XtX:::as_jac(D); XtX:::xtx_dedup_groups(J, cost = XtX:::xtx_row_cost(J)^2) }
old <- options(xtx.dedup = "auto")

with_mode <- function(mode, f) {
    op <- options(xtx.dedup = mode)
    on.exit(options(op))
    f()
}

set.seed(31)
base <- fuzz_data(40, special = TRUE, na = TRUE)
d <- base[sample(nrow(base), 4000, replace = TRUE), ]  # many duplicates
d$x1[1:3] <- c(0, -0, NaN)                              # distinct bits, same value
p <- design_matrix(y ~ x1 * f1 + poly(z, 2) + ch + lg + o1, base[stats::complete.cases(base), ],
             contrasts.arg = list(f1 = "contr.sum"))

for (k in 1:2) { # fresh objects, then cached groups
    D_on <- design_matrix(p, d)
    D_off <- design_matrix(p, d)
    P <- ncol(D_on)
    b <- rnorm(P); B <- matrix(rnorm(2 * P), P); w <- rnorm(nrow(d))
    w[5] <- NA
    V <- crossprod(matrix(rnorm(P * P), P))
    g <- sample(c("a", "b", "c"), nrow(d), TRUE)
    for (rep in 1:2) {
        expect_true(strict_identical(with_mode(TRUE, function() quadratic_diagonal(D_on, V)),
                                     with_mode(FALSE, function() quadratic_diagonal(D_off, V))))
        expect_true(strict_identical(with_mode(TRUE, function() D_on %*% b),
                                     with_mode(FALSE, function() D_off %*% b)))
        expect_true(strict_identical(with_mode(TRUE, function() D_on %*% B),
                                     with_mode(FALSE, function() D_off %*% B)))
        a <- with_mode(TRUE, function() crossprod(D_on, w))
        e <- with_mode(FALSE, function() crossprod(D_off, w))
        expect_identical(is.na(a), is.na(e))
        expect_equal(a, e, tolerance = 1e-10)
        a <- with_mode(TRUE, function() design_statistic(w * D_on, "sum", by = g))
        e <- with_mode(FALSE, function() design_statistic(w * D_off, "sum", by = g))
        expect_identical(is.na(a), is.na(e))
        expect_equal(a, e, tolerance = 1e-10)
    }
    expect_true(is.list(D_on$cache$groups))
    expect_true(length(D_on$cache$groups$first) < nrow(d) / 2)
}

# Jacobians: scales are part of each row's pattern
X0 <- design_matrix(p, d)
X1 <- design_matrix(p, transform(d, x1 = x1 + 1))
s0 <- stats::plogis(rnorm(40))[match(rownames(d), rownames(d))]
s0 <- rep_len(stats::runif(13), nrow(d))  # breaks some duplicate patterns
J_on <- 0.5 * X1 - s0 * X0
J_off <- 0.5 * X1 - s0 * X0
V <- crossprod(matrix(rnorm(ncol(X0)^2), ncol(X0)))
expect_true(strict_identical(with_mode(TRUE, function() quadratic_diagonal(J_on, V)),
                             with_mode(FALSE, function() quadratic_diagonal(J_off, V))))
expect_equal(with_mode(TRUE, function() crossprod(J_on, rep(1, nrow(d)))),
             with_mode(FALSE, function() crossprod(J_off, rep(1, nrow(d)))), tolerance = 1e-10)

# auto mode: no groups when every row is distinct
du <- data.frame(x = rnorm(5000), f = gl(5, 1000))
Du <- design_matrix(~ x * f, du)
q <- quadratic_diagonal(Du, diag(ncol(Du)))
expect_null(Du$cache$groups) # no search
expect_true(strict_identical(q, with_mode(FALSE, function() quadratic_diagonal(design_matrix(~ x * f, du), diag(ncol(Du))))))

options(old)

# a costly kernel on distinct rows: no search of the rows either. The bound
# on the distinct rows (the product of the distinct values of each input)
# stops counting the values of x as soon as the search can no longer pay,
# long before the end of the column, and nothing is cached as the groups.
op <- options(xtx.dedup = "auto")
Dd <- design_matrix(~ poly(x, 3) * f, du, contrasts.arg = list(f = "contr.sum"))
qd <- quadratic_diagonal(Dd, diag(ncol(Dd)))
invisible(search_groups(Dd))
expect_null(Dd$cache$groups)
memo <- attr(Dd$setup, "xtx_shared")
cnt <- memo[[paste0("distinct", match("poly(x, 3)", names(Dd$vars)))]]
expect_false(cnt$exact)
expect_true(cnt$count < nrow(du) / 2)
expect_true(strict_identical(qd, with_mode(TRUE, function()
    quadratic_diagonal(design_matrix(~ poly(x, 3) * f, du, contrasts.arg = list(f = "contr.sum")), diag(ncol(Dd))))))
options(op)

# The bound sees repeated rows of factors and of numeric columns with few
# values, which are still grouped in auto mode; results are the same bit
# for bit with the groups forced on or off.
op <- options(xtx.dedup = "auto")
set.seed(32)
dl <- data.frame(f = factor(sample(5, 6000, TRUE)), g = factor(sample(4, 6000, TRUE)),
                 h = factor(sample(3, 6000, TRUE)), x50 = sample(rnorm(50), 6000, TRUE))
## (poly() can give equal inputs rows that differ in the last bits: the
## distinct rows of its matrix, not the 50 values of x50)
u <- nrow(unique(unclass(poly(dl$x50, 2))))
most <- c(5 * 4 * 3, 5 * u)
for (k in 1:2) {
    f <- list(~ f * g * h, ~ poly(x50, 2) * f)[[k]]
    D <- design_matrix(f, dl)
    V <- crossprod(matrix(rnorm(ncol(D)^2), ncol(D)))
    q <- quadratic_diagonal(D, V)
    expect_null(D$cache$groups) # the structured kernel computes every row
    invisible(search_groups(D))
    expect_true(is.list(D$cache$groups))
    expect_true(length(D$cache$groups$first) <= most[k])
    expect_true(strict_identical(q, with_mode(FALSE, function() quadratic_diagonal(design_matrix(f, dl), V))))
    expect_true(strict_identical(q, with_mode(TRUE, function() quadratic_diagonal(design_matrix(f, dl), V))))
}
# a double column counts its distinct values (rows), not its type
D <- design_matrix(~ poly(x50, 2) * f, dl)
expect_true(XtX:::xtx_dedup_bound_below(XtX:::as_jac(D), 5 * u + 1))
expect_false(XtX:::xtx_dedup_bound_below(XtX:::as_jac(D), 5 * u))
# designs of design_replace() share the counts of the variables they share
D2 <- design_replace(D, list(f = factor(rep(1, 6000), levels = 1:5)))
J2 <- 0.5 * D2 - 0.25 * D
memo <- attr(D$setup, "xtx_shared")
key <- paste0("distinct", match("poly(x50, 2)", names(D$vars)))
expect_true(identical(memo[[key]]$v, D2$vars[["poly(x50, 2)"]]))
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

# The decision to fit on patterns (at most half as many patterns as rows,
# xtx_fit_groups() in "auto" mode) uses a bound and an early stop: the
# distinct values of one numeric key column are counted first, and the
# search stops once they exceed the limit; the search on every column also
# stops at the limit. The decision is that of the full count of patterns
# (design_row_groups(), which never stops early), on designs with few
# patterns, many, exactly the limit and one more, and a numeric column
# with few values whose rows still have many patterns.
fit_groups <- function(D) XtX:::xtx_fit_groups(D, "auto")
full_count <- function(D) length(XtX:::design_row_groups(D)$first)
check_decision <- function(dd, f) {
    D1 <- design_matrix(f, dd)
    D2 <- design_matrix(f, dd)
    g <- with_mode("auto", function() fit_groups(D1))
    U <- full_count(D2)
    n <- nrow(dd)
    expect_identical(is.null(g), U > 0.5 * n || U == n)
    if (!is.null(g)) expect_identical(g$map, XtX:::design_row_groups(D2)$map)
}
set.seed(77)
n <- 1000L
vals <- function(k) sample(rnorm(k))[rep_len(seq_len(k), n)]
dd <- data.frame(y = rnorm(n), x = rnorm(n), f = factor(sample(4, n, TRUE)), k = sample(5, n, TRUE) + 0.5)
check_decision(dd, y ~ x + f)                        # all distinct: rows
check_decision(dd, y ~ k * f)                        # few patterns
check_decision(transform(dd, x = vals(500)), y ~ x)  # exactly n / 2 patterns
check_decision(transform(dd, x = vals(501)), y ~ x)  # one more
# a numeric column (the first) with few values, and many row patterns
check_decision(transform(dd, x = vals(501)), y ~ k + x)
check_decision(transform(dd, x = vals(450)), y ~ k + x)
check_decision(transform(dd, x = vals(250), z = vals(3)), y ~ z + x)
# the first numeric column at the limit, the rows beyond it (a factor)
dl <- transform(dd, x = vals(500), g = factor(rep(1:2, each = 500)))
check_decision(dl, y ~ x + g)
# 0 and -0, NaN: distinct bits, as in the full search
d0 <- transform(dd, x = c(rep(c(0, -0), 250), rnorm(500)))
check_decision(d0, y ~ x)
