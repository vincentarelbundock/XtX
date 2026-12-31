library(XtX)

## model.matrix stores doubles even for integer input. Powering the
## predictors must leave the response of the model frame alone.
d <- data.frame(y = c(-3L, 4L), x = c(50000L, -50000L))
D <- design_matrix(y ~ x, d)
for (A in list(D * D, D^2, abs(D))) {
    expect_identical(with(A, y), d$y)
}
expect_equal(as.vector(as.matrix(D * D)), as.vector(as.matrix(D)^2))
expect_equal(as.vector(as.matrix(D^2)), as.vector(as.matrix(D)^2))

## Squaring the components would turn each row into Inf * 0. The column
## selection includes a repeat so its order and width are observable.
d <- data.frame(x = c(1e200, 1e-200), z = c(2e-200, -3e200))
D <- design_matrix(~ x:z, d)
S <- design_matrix(~ 0 + x, d) * d$z
for (A in list(D, D[, c(2, 1, 2)], S)) {
    M <- as.matrix(A)
    expect_equal(as.vector(as.matrix(A^2)), as.vector(M^2))
    expect_equal(as.vector(as.matrix(A * A)), as.vector(M * M))
    expect_equal(as.vector(as.matrix(A^3)), as.vector(M^3))
}

## A large exponent also breaks components of otherwise ordinary size.
D <- design_matrix(~ 0 + x:z, data.frame(x = 2, z = .5))
expect_equal(as.vector(as.matrix(D^2048)), 1)

## Each mapped factor contributes a single slope per row. Probe reference
## levels, crossed indicators, varying slopes and a scale on the whole design.
d <- data.frame(x = seq_len(12), f = factor(rep(letters[1:3], 4)), g = factor(rep(1:2, 6)))
for (fo in list(~ f * g + x * f, ~ 0 + f + x)) {
    D <- design_matrix(fo, d)
    M <- matrix(seq_len(prod(dim(D))) - 11, nrow(D))
    for (A in list(D, D * (d$x - 4))) {
        ref <- as.matrix(A) * M
        for (B in list(A * M, M * A)) {
            expect_true(inherits(B, "xtx_matrix") && is.null(B$dense))
            expect_equal(as.vector(as.matrix(B)), as.vector(ref))
            expect_equal(rowSums(B), rowSums(ref))
            expect_equal(colSums(B), colSums(ref))
            expect_equal(crossprod(B), crossprod(ref))
        }
    }
}
M[1L, 2L] <- Inf
expect_equal(as.vector(D * M), as.vector(as.matrix(D) * M))
D <- design_matrix(~ f, d, contrasts.arg = list(f = "contr.sum"))
M <- matrix(seq_len(prod(dim(D))), nrow(D))
expect_equal(as.vector(M * D), as.vector(M * as.matrix(D)))

D <- design_matrix(~ x + f, d)
V <- diag(ncol(D))
colnames(V) <- colnames(D)
M <- D %*% V
B <- M * D
expect_true(inherits(B, "xtx_matrix") && is.null(B$dense))
expect_equal(rowSums(B), rowSums(M * as.matrix(D)))
