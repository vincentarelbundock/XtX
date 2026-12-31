library(XtX)
D <- design_matrix(~ wt, mtcars)
G <- crossprod(D)
b <- c(a = 1, b = 2)
y <- matrix(b, 2, 1, dimnames = list(NULL, "one"))
z <- cbind(y, two = c(5, 4))
result <- design_fuse({
    A <- crossprod(D)
    list(solve(A, b), solve(A, y), solve(A, z), A)
})
expect_equal(result, list(solve(G, b), solve(G, y), solve(G, z), G))
expect_identical(names(result[[1]]), colnames(G))
expect_identical(dimnames(result[[2]]), dimnames(solve(G, y)))
expect_identical(dimnames(result[[3]]), dimnames(solve(G, z)))
result <- design_fuse({
    A <- crossprod(D)
    x <- solve(A, b)
    list(x, solve(A, x), solve(A, y, tol = 0), solve(A, 1:2))
})
expect_equal(result, list(solve(G, b), solve(G, solve(G, b)), solve(G, y, tol = 0), solve(G, 1:2)))
expect_error(design_fuse({
    A <- crossprod(D)
    Z <- A - A
    list(solve(Z, b), solve(Z, y))
}), "singular")
expect_error(design_fuse({
    A <- crossprod(D)
    list(solve(A, b), solve(A, c(1, 2, 3)))
}), "compatible|dimension")
