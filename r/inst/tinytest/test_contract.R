## The contraction of the core's moments with the contrasts into finished
## products (src/contract.c): X'Y, X B, diag(X V X') and the grouped sums,
## against the dense matrix, for several contrasts, weights and K > 1.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)
set.seed(21)
n <- 2500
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
g <- sample(7L, n, TRUE)
op <- options(xtx.dedup = FALSE, xtx.threads = 1L)
for (contr in c("contr.treatment", "contr.sum", "contr.helmert")) {
    oc <- options(contrasts = c(contr, "contr.poly"))
    for (f in forms) {
        D <- design_matrix(f, d)
        X <- unname(model.matrix(f, d))
        p <- ncol(X)
        st <- XtX:::xtx_struct_single(XtX:::as_jac(D))$design
        Y1 <- rnorm(n)
        Y3 <- matrix(rnorm(3 * n), n)
        B <- matrix(rnorm(2 * p), p)
        V <- matrix(rnorm(p * p), p)
        ## X'Y: a vector, K = 3, and the column sums
        expect_true(close_rel(XtX:::xtx_struct_xty(st, Y1), crossprod(X, Y1)))
        expect_true(close_rel(XtX:::xtx_struct_xty(st, Y3), crossprod(X, Y3)))
        expect_true(close_rel(XtX:::xtx_struct_xty(st, NULL), crossprod(X, rep(1, n))))
        ## X B, and with no column of B
        expect_true(close_rel(XtX:::xtx_struct_mult(st, B), X %*% B))
        expect_equal(dim(XtX:::xtx_struct_mult(st, B[, integer(), drop = FALSE])), c(n, 0L))
        ## diag(X V X'), V not symmetric; NULL beyond the cap (a negative one: always)
        expect_true(close_rel(XtX:::xtx_struct_quad(st, V), rowSums((X %*% V) * X)))
        expect_null(XtX:::xtx_struct_quad(st, V, cap = -1))
        ## grouped sums, unweighted and weighted
        for (ww in list(NULL, w)) {
            M <- .Call(XtX:::C_xtx_fe_struct_gsum, st$setup, st$vars, ww, list(g), 7L, NULL, TRUE, NULL, 1L)[[1L]]
            S <- .Call(XtX:::C_xtx_contract_gsum, st$setup, st$vars, M, NULL)
            ## (the plan made once per design gives the same bits)
            expect_identical(S, .Call(XtX:::C_xtx_contract_gsum, st$setup, st$vars, M, XtX:::xtx_gsum_plan(st)))
            Xw <- if (is.null(ww)) X else ww * X
            expect_true(close_rel(S, unname(rowsum(Xw, g))))
        }
    }
    options(oc)
}

## the sparse-rows predicate: wide designs with few non-zeros per row
dw <- data.frame(y = rnorm(n), a = factor(sample(300, n, TRUE)), b = factor(sample(5, n, TRUE)))
Dw <- design_matrix(y ~ a + b, dw)
expect_true(XtX:::xtx_quad_sparse_rows(XtX:::xtx_struct_single(XtX:::as_jac(Dw))$design))
Dn <- design_matrix(y ~ b, dw)
expect_false(XtX:::xtx_quad_sparse_rows(XtX:::xtx_struct_single(XtX:::as_jac(Dn))$design))

## threads: the same bits for a given number
f <- y ~ poly(x, 3) * f1 + z:f2 + f3
D <- design_matrix(f, d)
st <- XtX:::xtx_struct_single(XtX:::as_jac(D))$design
Y <- matrix(rnorm(2 * n), n)
options(xtx.threads = 2L)
a <- XtX:::xtx_struct_xty(st, Y)
b <- XtX:::xtx_struct_xty(st, Y)
expect_identical(a, b)
options(op)
