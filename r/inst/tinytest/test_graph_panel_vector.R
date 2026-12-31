if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(571)
x <- matrix(rnorm(240), 80, 3)
b <- rnorm(ncol(x))
y <- rnorm(nrow(x))
for (D in list(x, design_matrix(x), design_matrix(~ a + b, data.frame(a=x[,2], b=x[,3])))) {
    eta <- drop(D %*% b)
    want <- list(eta, crossprod(D, y - plogis(eta)))
    got <- design_fuse({
        e <- drop(D %*% b)
        out <- list(e, crossprod(D, y - plogis(e)))
        list(out, design_explain(out, analyze = TRUE)$optimizations)
    })
    expect_equal(got[[1L]], want)
    expect_true("tiled row expressions" %in% got[[2L]])
}
## Preserve labels on a dropped plain product, and dimensions if both escape.
rownames(x) <- paste0("r", seq_len(nrow(x)))
z <- design_fuse({
    m <- x %*% b
    e <- drop(m)
    list(m, e, crossprod(x, y - plogis(e)))
})
m <- x %*% b
expect_equal(z, list(m, drop(m), crossprod(x, y - plogis(drop(m)))))
