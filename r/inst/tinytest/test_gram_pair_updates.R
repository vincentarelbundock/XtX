if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)

# Multiple complete panels plus a short tail. Check both slot sums and
# numeric products against direct row arithmetic with changing weights.
set.seed(222)
n <- 12003L
d <- as.data.frame(lapply(1:4, function(i) factor(sample.int(12, n, TRUE))))
names(d) <- letters[1:4]
d$x <- rnorm(n)
for (form in list(~ a + b + c + d, ~ (a + b + c + d) * x)) {
    D <- design_matrix(form, d)
    M <- as.matrix(D)
    V <- matrix(rnorm(2 * ncol(M)), ncol(M))
    for (w in list(NULL, rnorm(n), rep(c(0, .1, 1), length.out = n))) {
        A <- gram_operator(D, w)
        expect_true(A$compact && is.null(A$cells))
        weights <- if (is.null(w)) 1 else w
        expect_equal(A$mult(V), crossprod(M, weights * (M %*% V)))
        expect_equal(A$diagonal, colSums(M * (weights * M)))
    }
}
