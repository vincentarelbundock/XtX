## quadratic_diagonal() and grouped column sums through the structured
## kernels: the dense columns (intercept, numeric variables) and the terms
## with factors are handled separately (xtx_struct_quad(), and the kernel
## of design_statistic(, by =)). Results agree with the
## dense computation and with the row kernels up to rounding, and a row's
## result does not depend on the other rows.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)
quadratic_diagonal <- XtX:::quadratic_diagonal
set.seed(11)
n <- 3000
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = runif(n),
    f1 = factor(sample(letters[1:6], n, TRUE)),
    f2 = factor(sample(LETTERS[1:4], n, TRUE)),
    f3 = factor(sample(c("u", "v", "w"), n, TRUE))
)
forms <- list(
    y ~ x + z,
    y ~ 0 + x + z,
    y ~ f1,
    y ~ 0 + f1,
    y ~ x * f1 + f2,
    y ~ x * z * f1,
    y ~ f1:f2:f3 + x,
    y ~ poly(x, 3) * f1 + z:f2,
    y ~ f1 * f2 * f3 + poly(z, 2):f1
)
close_rel <- function(a, b) max(abs(a - b) / (1 + abs(b))) < 1e-11
w <- runif(n, 0.5, 2)
g <- sample(c("a", "b", "c"), n, TRUE)
rows_kernel <- function(code) {
    op <- options(xtx.structured = FALSE)
    on.exit(options(op))
    code()
}
op <- options(xtx.dedup = FALSE)
for (contr in c("contr.treatment", "contr.sum")) {
    oc <- options(contrasts = c(contr, "contr.poly"))
    for (f in forms) {
        X <- model.matrix(f, d)
        D <- design_matrix(f, d)
        p <- ncol(X)
        V <- matrix(rnorm(p * p), p) # any finite matrix: not symmetric
        ref <- unname(rowSums((X %*% V) * X))
        st <- XtX:::xtx_struct_single(XtX:::as_jac(D))
        expect_false(is.null(st))
        expect_true(close_rel(XtX:::xtx_struct_quad(st$design, V), ref))
        expect_true(close_rel(XtX:::quadratic_diagonal(D, V), ref))
        expect_true(close_rel(XtX:::quadratic_diagonal(D, V), rows_kernel(function() XtX:::quadratic_diagonal(D, V))))
        expect_true(close_rel(XtX:::quadratic_diagonal(w * D, V), w^2 * ref))
        ## grouped sums, with and without weights
        expect_true(close_rel(design_statistic(D, "sum", by = g), rowsum(X, g)))
        expect_true(close_rel(design_statistic(w * D, "sum", by = g), rowsum(w * X, g)))
        expect_identical(
            dimnames(design_statistic(w * D, "sum", by = g)),
            dimnames(rows_kernel(function() design_statistic(w * D, "sum", by = g)))
        )
        expect_true(close_rel(design_statistic(D, "mean", by = g), rowsum(X, g) / as.vector(table(g))))
    }
    options(oc)
}

## a row's position in a block of rows can change its last bits (the dense
## part is a matrix product by block of rows); so can one thread against
## several when the BLAS runs on threads of its own (see below)
f <- y ~ poly(x, 3) * f1 + z:f2 + z
D <- design_matrix(f, d)
V <- crossprod(matrix(rnorm(ncol(D)^2), ncol(D)))
q <- XtX:::quadratic_diagonal(D, V)
i <- sample(n, 700)
expect_true(close_rel(XtX:::quadratic_diagonal(D[i, ], V), q[i]))
dm <- cbind(d, matrix(rnorm(n * 20), n, dimnames = list(NULL, paste0("v", 1:20))))
many <- reformulate(c(paste0("v", 1:20), "f1"), "y") # enough dense columns for the BLAS
Dm <- design_matrix(many, dm)
Vm <- crossprod(matrix(rnorm(ncol(Dm)^2), ncol(Dm))) / ncol(Dm)
qm <- XtX:::quadratic_diagonal(Dm, Vm)
expect_true(close_rel(XtX:::quadratic_diagonal(Dm[i, ], Vm), qm[i]))
expect_true(close_rel(qm, rowSums((as.matrix(Dm) %*% Vm) * as.matrix(Dm))))
## Several threads: the same bits for any number of them. One thread
## against several: the same bits with a sequential BLAS; an OpenMP BLAS
## splits a block's product among its own threads when xtx runs on one
## (outside a parallel region), which can change a row's last bits.
ot <- options(xtx.threads = 1L)
q1 <- XtX:::quadratic_diagonal(Dm, Vm)
options(xtx.threads = 2L)
q2 <- XtX:::quadratic_diagonal(Dm, Vm)
options(xtx.threads = 3L)
q3 <- XtX:::quadratic_diagonal(Dm, Vm)
expect_identical(q3, q2)
expect_true(close_rel(q3, q1))
options(ot)

## identical rows: computed every one, with no search for groups
dd <- d[sample(60, n, TRUE), ]
Dd <- design_matrix(f, dd)
options(xtx.dedup = TRUE)
q_on <- XtX:::quadratic_diagonal(Dd, V)
expect_null(Dd$cache$groups)
options(xtx.dedup = FALSE)
expect_identical(q_on, XtX:::quadratic_diagonal(design_matrix(f, dd), V))

## tables too large for the cap: NULL, and the row kernel answers
st <- XtX:::xtx_struct_single(XtX:::as_jac(D))
expect_null(XtX:::xtx_struct_quad(st$design, V, cap = 10))

## non-finite values are left to the row kernel: NaN where the dense
## computation has them
dn <- d
dn$x[5] <- Inf
Dn <- design_matrix(y ~ x * f1, dn)
Xn <- model.matrix(y ~ x * f1, dn)
Vn <- diag(ncol(Xn))
expect_identical(is.nan(XtX:::quadratic_diagonal(Dn, Vn)), unname(is.nan(rowSums((Xn %*% Vn) * Xn))))
expect_equal(design_statistic(Dn, "sum", by = g), rowsum(Xn, g), check.attributes = FALSE)
options(op)

## one thread: the dense part never uses the threads of the BLAS, so the
## result is that of several threads bit for bit, and the number of OpenMP
## threads available to other code is unchanged
op <- options(xtx.threads = 1)
nb <- 6500
db <- data.frame(x = rnorm(nb), z = rnorm(nb), f = factor(sample(letters[1:5], nb, TRUE)))
threads <- XtX:::xtx_max_threads()
for (f in list(~ x + z, ~ poly(x, 6) * poly(z, 5) + x:f, ~ poly(x, 12) * poly(z, 12))) {
    Db <- design_matrix(f, db)
    Vb <- crossprod(matrix(rnorm(ncol(Db)^2), ncol(Db)))
    options(xtx.threads = 1)
    one <- XtX:::quadratic_diagonal(Db, Vb)
    options(xtx.threads = 4)
    expect_identical(one, XtX:::quadratic_diagonal(Db, Vb))
    expect_equal(one, rowSums((as.matrix(Db) %*% Vb) * as.matrix(Db)), check.attributes = FALSE)
}
expect_identical(XtX:::xtx_max_threads(), threads)
options(op)
