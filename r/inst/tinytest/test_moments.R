if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

## The structured kernels accumulate each distinct moment once and share it
## between the pairs of terms that need it. Integer-valued data make every
## sum exact, so that the products must be those of the dense matrix, bit
## for bit, in any order of accumulation and on any number of threads.
set.seed(812)
n <- 6500L
d <- data.frame(
    x = as.double(sample(-4:5, n, TRUE)),
    z = as.double(sample(-3:3, n, TRUE)),
    i = sample.int(7L, n, TRUE),
    f = factor(sample.int(5L, n, TRUE)),
    g = factor(sample.int(4L, n, TRUE), levels = 1:5), # level 5 is empty
    h = factor(sample.int(3L, n, TRUE))
)
d$m <- I(matrix(as.double(sample(-2:2, 2L * n, TRUE)), n))
w <- as.double(sample(-1:3, n, TRUE))
forms <- list(
    ~ x + f + g + h,
    ~ x * f,
    ~ (x + z + i) * f,
    ~ x * z * f + I(z * x):g,
    ~ f * g * h,
    ~ 0 + f:x + f:z + g:f:x + x:z,
    ~ m * f + m:x + x:m:g,
    ~ m * z * (f + g)
)
sums <- list(f = "contr.sum", g = "contr.sum")
old <- XtX:::xtx_min_chunk_rows(64)
old_threads <- design_threads()
for (form in forms) {
    for (ca in list(NULL, sums[intersect(names(sums), all.vars(form))])) {
        X <- design_matrix(form, d, contrasts.arg = ca)
        M <- as.matrix(X)
        for (th in c(1L, 3L)) {
            design_threads(th)
            for (v in list(NULL, w)) {
                expect_identical(if (is.null(v)) crossprod(X) else crossprod(X, X * v), crossprod(M, if (is.null(v)) M else v * M), info = deparse(form))
            }
        }
    }
}
## Rounded sums: still symmetric, and equal up to rounding
e <- d
e$x <- rnorm(n)
e$z <- rnorm(n)
e$m <- I(matrix(rnorm(2L * n), n))
for (form in forms) {
    X <- design_matrix(form, e)
    M <- as.matrix(X)
    for (v in list(NULL, runif(n))) {
        G <- if (is.null(v)) crossprod(X) else crossprod(X, X * v)
        expect_identical(G, t(G))
        expect_equal(G, crossprod(M, if (is.null(v)) M else v * M))
    }
}

## Several responses: the sums of a cell side by side, in tiles of 64 rows
for (form in forms) {
    X <- design_matrix(form, d)
    M <- as.matrix(X)
    for (k in c(1L, 2L, 3L, 9L)) {
        Y <- matrix(as.double(sample(-5:5, n * k, TRUE)), n)
        for (th in c(1L, 3L)) {
            design_threads(th)
            expect_identical(crossprod(X, Y), crossprod(M, Y), info = paste(deparse(form), k))
        }
    }
}
j <- 1:3 # fewer rows than a tile
expect_identical(crossprod(X[j, ], Y[j, ]), crossprod(M[j, ], Y[j, ]))

## X b reads the coefficient of a level from a table, zero at the reference
for (form in list(~ x + f + g + h, ~ 0 + g + x:f + z, ~ x * f + z:h)) {
    X <- design_matrix(form, d)
    M <- as.matrix(X)
    b <- as.double(sample(-9:9, ncol(M), TRUE))
    for (th in c(1L, 3L)) {
        design_threads(th)
        expect_identical(as.vector(X %*% b), as.vector(M %*% b), info = deparse(form))
    }
}

## The squares of the columns by level: also integer and logical variables
d$l <- d$x > 0
for (form in c(forms, ~ l * f + i:g, ~ i:l:h + x)) {
    X <- design_matrix(form, d, contrasts.arg = sums[intersect(names(sums), all.vars(form))])
    M <- as.matrix(X)
    for (th in c(1L, 3L)) {
        design_threads(th)
        for (v in list(NULL, w)) {
            expect_identical(gram_diagonal(X, v), colSums(M * (if (is.null(v)) M else v * M)), info = deparse(form))
        }
    }
}

design_threads(old_threads)
XtX:::xtx_min_chunk_rows(old)
