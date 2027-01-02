## Compare row-wise quadratics and grouped sums with independent dense
## references for numeric terms, factors and their interactions.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)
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
        ref <- quad_reference(X, V)
        expect_true(within_roundoff(quadratic_diagonal(D, V), ref))
        expect_true(within_roundoff(quadratic_diagonal(w * D, V), quad_reference(w * X, V)))
        ## Check both settings against base R, including group order and names.
        weighted <- group_reference(w * X, g)
        for (got in list(design_statistic(w * D, "sum", by = g),
                         rows_kernel(function() design_statistic(w * D, "sum", by = g)))) {
            expect_true(within_roundoff(got, weighted))
            expect_identical(dimnames(got), dimnames(weighted$value))
        }
        expect_true(within_roundoff(design_statistic(D, "sum", by = g), group_reference(X, g)))
        expect_true(within_roundoff(design_statistic(D, "mean", by = g), group_reference(X, g, mean = TRUE)))
    }
    options(oc)
}

## Subsetting rows leaves the full-design basis and contrasts intact.
f <- y ~ poly(x, 3) * f1 + z:f2 + z
D <- design_matrix(f, d)
V <- crossprod(matrix(rnorm(ncol(D)^2), ncol(D)))
i <- sample(n, 700)
expect_true(within_roundoff(quadratic_diagonal(D[i, ], V), quad_reference(model.matrix(f, d)[i, ], V)))
dm <- cbind(d, matrix(rnorm(n * 20), n, dimnames = list(NULL, paste0("v", 1:20))))
many <- reformulate(c(paste0("v", 1:20), "f1"), "y")
Dm <- design_matrix(many, dm)
Vm <- crossprod(matrix(rnorm(ncol(Dm)^2), ncol(Dm))) / ncol(Dm)
Xm <- model.matrix(many, dm)
expect_true(within_roundoff(quadratic_diagonal(Dm[i, ], Vm), quad_reference(Xm[i, ], Vm)))
ref <- quad_reference(Xm, Vm)
ot <- options(xtx.threads = 1L)
for (nt in 1:3) {
    options(xtx.threads = nt)
    q <- quadratic_diagonal(Dm, Vm)
    expect_true(within_roundoff(q, ref))
    expect_true(strict_identical(q, quadratic_diagonal(Dm, Vm)))
}
options(ot)

## An explicit request to reuse identical rows must preserve row order.
dd <- d[sample(60, n, TRUE), ]
fd <- y ~ x * f1 + z:f2 + z
Dd <- XtX:::xtx_freeze(design_matrix(fd, dd))
Vd <- diag(ncol(Dd))
options(xtx.dedup = TRUE)
q_on <- quadratic_diagonal(Dd, Vd)
expect_true(length(Dd$cache$groups$first) > 0L && length(Dd$cache$groups$first) <= 60L)
options(xtx.dedup = FALSE)
ref <- quad_reference(model.matrix(fd, dd), Vd)
expect_true(within_roundoff(q_on, ref))
expect_true(within_roundoff(quadratic_diagonal(Dd, Vd), ref))

## non-finite values are left to the row kernel: NaN where the dense
## computation has them
dn <- d
dn$x[5] <- Inf
Dn <- design_matrix(y ~ x * f1, dn)
Xn <- model.matrix(y ~ x * f1, dn)
Vn <- diag(ncol(Xn))
expect_identical(is.nan(quadratic_diagonal(Dn, Vn)), unname(is.nan(rowSums((Xn %*% Vn) * Xn))))
expect_equal(design_statistic(Dn, "sum", by = g), rowsum(Xn, g), check.attributes = FALSE)
options(op)

## Check the numerical result and the OpenMP setting independently.
op <- options(xtx.threads = 1)
nb <- 6500
db <- data.frame(x = rnorm(nb), z = rnorm(nb), f = factor(sample(letters[1:5], nb, TRUE)))
threads <- XtX:::xtx_max_threads()
for (f in list(~ x + z, ~ poly(x, 6) * poly(z, 5) + x:f, ~ poly(x, 12) * poly(z, 12))) {
    Db <- design_matrix(f, db)
    Vb <- crossprod(matrix(rnorm(ncol(Db)^2), ncol(Db)))
    ref <- quad_reference(model.matrix(f, db), Vb)
    for (nt in c(1L, 4L)) {
        options(xtx.threads = nt)
        expect_true(within_roundoff(quadratic_diagonal(Db, Vb), ref))
    }
}
expect_identical(XtX:::xtx_max_threads(), threads)
options(op)
