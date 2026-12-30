if (!at_home()) exit_file("at home only: not run on CRAN")
# X'X and X'y where the core chooses another loop: rows sorted by the factors,
# terms with a single column (two levels) in the dense part, few dense columns
# in place.
library(XtX)
set.seed(33)
near <- function(got, a, b) {
    max(abs(got - crossprod(a, b)) / (crossprod(abs(a), abs(b)) + 1e-300)) < 1e-14
}
frame <- function(n) {
    d <- data.frame(x = rnorm(n), z = rnorm(n), u = runif(n) > 0.3, f = factor(sample(6L, n, TRUE), 1:6), g = factor(sample(4L, n, TRUE), 1:4))
    for (k in c("a", "b", "c", "e")) d[[k]] <- factor(sample(2L, n, TRUE), 1:2)
    contrasts(d$e) <- "contr.sum"
    d
}
formulas <- list(
    ~ x * f, ~ f * g, ~ x + z + f + g, ~ a + b + c + e, ~ a * b * c * e, ~ x * (a + b + c + e) + f,
    ~ x:a + z:b + c + e + u + a:b, ~ 0 + x + z + I(x^2) + x:z, ~ poly(x, 6) * poly(z, 5)
)
for (n in c(300L, 5000L)) {
    d <- frame(n)
    w <- rnorm(n)
    for (rows in list(seq_len(n), order(d$f, d$g), order(d$a, d$b, d$c, d$e, d$f))) {
        for (f in formulas) {
            D <- design_matrix(f, d[rows, ])
            X <- as.matrix(D)
            G <- crossprod(D)
            W <- crossprod(D, weights = w)
            expect_true(isSymmetric(G, tol = 0) && isSymmetric(W, tol = 0))
            expect_true(near(G, X, X) && near(W, X, w * X))
            expect_true(near(crossprod(D, w), X, cbind(w)) && near(crossprod(D, cbind(w, X[, 1L])), X, cbind(w, X[, 1L])))
            expect_true(near(cbind(colSums(D)), X, matrix(1, n)))
        }
    }
}
# counts are exact
D <- design_matrix(~ a + b + c + u + f, d)
expect_identical(crossprod(D), crossprod(as.matrix(D)))
