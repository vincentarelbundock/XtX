if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(18)
for (shape in list(c(57L, 5L), c(19L, 1L), c(1L, 1L), c(4L, 4L))) {
    n <- shape[1L]
    p <- shape[2L]
    x <- matrix(rnorm(n*p), n, p)
    b <- rnorm(p)
    y <- rnorm(n)
    eager <- function() {
        mu <- plogis(drop(x %*% b))
        w <- mu * (1 - mu)
        list(mu, w, crossprod(x, y - mu), crossprod(x, w * x))
    }
    fit <- function() design_fuse({
        mu <- plogis(drop(x %*% b))
        w <- mu * (1 - mu)
        out <- list(mu, w, crossprod(x, y - mu), crossprod(x, w * x))
        list(out, XtX:::xtx_plan_request(XtX:::xtx_graph_context$current, out))
    })
    z <- fit()
    expect_equal(z[[1L]], eager())
    ## A one-element coefficient is described as a scalar. Keep the host
    ## product when the compiler cannot establish an input vector.
    expect_identical("rows" %in% names(z[[2L]]$steps), p > 1L)
    expect_equal(design_fuse({
        eta <- x %*% b
        w <- drop(eta)
        wx <- x * w
        list(eta, w, wx, crossprod(x, y - w), crossprod(x, wx))
    }), list(x %*% b, drop(x %*% b), x * drop(x %*% b),
             crossprod(x, y - drop(x %*% b)), crossprod(x, x * drop(x %*% b))))
    if (p > 1L) expect_error(design_fuse({
        w <- plogis(x %*% b)
        list(crossprod(x, y - w), crossprod(x, w * x))
    }))
    dimnames(x) <- list(rows = paste0("r",seq_len(n)), cols = paste0("c",seq_len(p)))
    expect_equal(fit()[[1L]], eager())
    dimnames(x) <- NULL
    x[1L] <- NA_real_
    expect_equal(fit()[[1L]], eager())
}

## Preserve the original BLAS call for both full products. The two
## spellings have the same diagonal demand but can round differently.
a <- matrix(rnorm(19*57), 19)
other <- a
other[1L] <- 20
expect_identical(design_fuse({list(crossprod(a),crossprod(a,a))}),
                 list(crossprod(a),crossprod(a,a)))
expect_equal(design_fuse({list(diag(crossprod(a,a)), diag(crossprod(a,other)),
                                crossprod(a,a)[,c(5L,2L,5L)])}),
             list(diag(crossprod(a,a)), diag(crossprod(a,other)), crossprod(a,a)[,c(5L,2L,5L)]))

## A late range failure must discard all earlier panel outputs.
x <- matrix(rnorm(20000L * 8L), 20000L)
x[length(x)] <- 1e-180
b <- rnorm(ncol(x))
y <- rnorm(nrow(x))
expect_equal(fit()[[1L]], eager())
