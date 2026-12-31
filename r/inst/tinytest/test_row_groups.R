if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)
## the groups of the kernels, searched whatever the search costs
row_groups <- function(x) {
    old <- options(xtx.dedup = TRUE)
    on.exit(options(old))
    XtX:::xtx_dedup_groups(XtX:::as_jac(x))
}
op <- options(xtx.dedup = "auto")

same_partition <- function(a, b) identical(a$map, b$map) && identical(a$first, b$first)

set.seed(41)
base <- fuzz_data(30, special = FALSE)
d <- base[sample(30, 3000, replace = TRUE), ]
p <- design_matrix(y ~ x1 * f1 + ch + poly(z, 2), base)

# map and first
g <- row_groups(design_matrix(p, d))
expect_true(max(g$map) <= 30)
expect_identical(length(g$map), nrow(d))
expect_identical(g$map[g$first], seq_along(g$first))
key <- do.call(paste, d[c("x1", "f1", "ch", "z")])
expect_identical(length(g$first), length(unique(key)))

# Jacobian groups derived from the designs' cached groups
X0 <- design_matrix(p, d)
X1 <- design_matrix(p, transform(d, x1 = x1 + 1))
invisible(row_groups(X0))
invisible(row_groups(X1))
b <- rnorm(ncol(X0), sd = 0.3)
e0 <- drop(X0 %*% b)
e1 <- drop(X1 %*% b) # scales are functions of the row
J <- stats::dlogis(e1) * X1 - stats::dlogis(e0) * X0
derived <- XtX:::xtx_groups_from_designs(J)
expect_false(is.null(derived))
J_hash <- stats::dlogis(e1) * X1 - stats::dlogis(e0) * X0
direct <- .Call(XtX:::C_xtx_row_groups, J_hash)
names(direct) <- c("map", "first")
expect_true(same_partition(derived, direct))
V <- crossprod(matrix(rnorm(ncol(X0)^2), ncol(X0)))
q_seeded <- quadratic_diagonal(J, V)
op2 <- options(xtx.dedup = FALSE)
q_plain <- quadratic_diagonal(stats::dlogis(e1) * X1 - stats::dlogis(e0) * X0, V)
options(op2)
expect_true(strict_identical(q_seeded, q_plain))

# a scale that differs within a design group: not derived, hashed instead
s_noise <- stats::dlogis(e0) + seq_len(nrow(d)) * 1e-9
J2 <- s_noise * X0
expect_null(XtX:::xtx_groups_from_designs(J2))
op2 <- options(xtx.dedup = FALSE)
ref2 <- quadratic_diagonal(s_noise * X0, V)
options(op2)
expect_true(strict_identical(quadratic_diagonal(J2, V), ref2))

options(op)

# Preserve first-occurrence ids as the hash table grows and rehashes.
set.seed(537)
keys <- sample.int(300L, 2000L, replace = TRUE) # (the table starts with 128 slots)
g <- row_groups(design_matrix(~x, data.frame(x = as.double(keys))))
u <- unique(keys)
expect_identical(g$map, match(keys, u))
expect_identical(g$first, match(u, keys))

# Cached partitions retain first occurrence order in the table and hash
# routes. Large Cartesian keys cannot be represented exactly as doubles.
local({
    regroup <- XtX:::xtx_regroup
    a <- c(2L, 1L, 2L, 2L, 1L, 2L)
    b <- c(1L, 2L, 2L, 1L, 2L, 2L)
    ref <- list(map = c(1L, 2L, 3L, 1L, 2L, 3L), first = 1:3)
    expect_identical(regroup(a, 2L, b, 2L), ref)
    expect_identical(regroup(a, 2L, b, 3L), ref)
    expect_identical(regroup(a, 2L, b, 4L), ref)
    expect_identical(regroup(a + 100000000L, 200000000L, b, 200000000L), ref)
    expect_identical(regroup(integer(), 0L), list(map = integer(), first = integer()))
    expect_identical(regroup(c(2L, 1L, 2L, NA, 0L, NA), 2L),
                     list(map = c(1L, 2L, 1L, 3L, 4L, 3L), first = c(1L, 2L, 4L, 5L)))
    D <- design_matrix(~ f, data.frame(f = factor(a)))
    J <- XtX:::as_jac(D)
    old <- options(xtx.dedup = TRUE)
    on.exit(options(old))
    expect_identical(XtX:::xtx_dedup_groups(J, b), ref)
    expect_identical(XtX:::xtx_dedup_groups(J, rep(0L, length(a))), J$cache$groups)
    expect_identical(XtX:::xtx_dedup_groups(J, rep(NA_integer_, length(a))), J$cache$groups)
})
