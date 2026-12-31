if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE)
    on.exit(options(old))
    d <- data.frame(y = seq_len(5L), row.names = letters[1:5])
    z <- matrix(as.double(1:15), 5, dimnames = list(NULL, c("foo", "bar", "baz")))
    attr(z, "source") <- "payload only"
    d$Z <- z
    check <- function(D, M) {
        expect_identical(as.matrix(D), M)
        plain <- M
        attr(plain, "assign") <- attr(plain, "contrasts") <- NULL
        a <- setNames(seq_len(ncol(M)) / 2, rev(colnames(M)))
        for (op in c("-", "+", "*", "/")) {
            expect_identical(design_sweep(D, a, op), sweep(plain, 2L, unname(a), op))
        }
        expect_identical(as.matrix(D), M)
    }

    D <- design_matrix(y ~ 0 + Z, d)
    M <- model.matrix(y ~ 0 + Z, d)
    check(D, M)
    idx <- c(2, 2, 4, 1)
    check(D[idx, ], model.matrix(y ~ 0 + Z, d[idx, ]))
    check(D[1, ], model.matrix(y ~ 0 + Z, d[1, , drop = FALSE]))
    expect_identical(d$Z, z)

    ## The formula supplies column names and assignments. The input
    ## matrix's custom attributes stay with its owner.
    d$Z <- z[, 1, drop = FALSE]
    check(design_matrix(~ 0 + Z, d), model.matrix(~ 0 + Z, d))
    d$Z <- I(z)
    check(design_matrix(~ 0 + Z, d), model.matrix(~ 0 + Z, d))
    d$Z <- z
    before <- design_sweep(D, colMeans(D))
    options(xtx.structured = FALSE)
    expect_identical(design_sweep(D, colMeans(D)), before)
})
