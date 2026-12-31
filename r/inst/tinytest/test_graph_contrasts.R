if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

## A single level can still expand to several columns or scale a slope.
d <- data.frame(g = gl(3, 1, 60), x = sin(1:60), z = cos(1:60))
for (cm in list(matrix(2), matrix(c(2, 3), 1))) {
    d$f <- structure(factor(rep("a", 60)), contrasts = cm)
    for (form in list(~ g + f, ~ g + x:z + f:x:z, ~ g + poly(x, 2) + poly(x, 2):f)) {
        G <- crossprod(model.matrix(form, d))
        D <- design_matrix(form, d)
        ij <- cbind(1L, ncol(G))
        got <- design_fuse({
            A <- crossprod(D)
            list(A[ij], diag(A))
        })
        expect_equal(got, list(G[ij], diag(G)))
    }
}
