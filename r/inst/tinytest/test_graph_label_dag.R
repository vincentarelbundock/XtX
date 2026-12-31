if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

## Each update reuses one graph result twice. Label lookup should visit
## the recorded nodes once instead of expanding every path to the input.
X <- matrix(seq(0, 1, length.out = 128L), 32L)
for (D in list(X, design_matrix(X))) {
    for (b in list(seq_len(4L) / 4, matrix(seq_len(4L) / 4, dimnames = list(NULL, "fit")))) {
        result <- design_fuse({
            h <- D %*% b
            for (i in 1:12) h <- h + h
            list(diag(crossprod(D)), crossprod(D, h))
        })
        expect_equal(result, list(diag(crossprod(D)), crossprod(D, (D %*% b) * 2^12)))
    }
}
