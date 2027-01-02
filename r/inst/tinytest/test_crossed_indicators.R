if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.structured = TRUE)
    on.exit(options(old))
    i <- 0:256
    d <- data.frame(f = factor(i %% 3), g = factor((i %% 7) %% 3),
                    h = factor((i %% 3 + i %% 2) %% 3), x = i %% 5 - 2)
    d$g[d$f == 2 & d$g == 1] <- "0"
    w <- i %% 9 - 4
    ## Explicit maps can mix with implicit ones. Check both conversions
    ## within one term, including an omitted level other than the first.
    coding <- list(f = contr.treatment(3, base = 2), g = contr.treatment(3, base = 3))
    for (f in list(~ x * f * g, ~ 0 + h:f:g + h:f:x:g, ~ 0 + f:g + f:g:x + f:h)) {
        X <- design_matrix(f, d, contrasts.arg = coding)
        A <- unname(model.matrix(f, d, contrasts.arg = coding))
        b <- seq_len(ncol(A)) - 4
        G <- crossprod(A, w * A)
        expect_identical(as.vector(X %*% b), as.vector(A %*% b))
        expect_identical(unname(crossprod(X, X * w)), G)
        expect_identical(unname(gram_diagonal(X, w)), diag(G))
        grouped <- crossprod(X, X * w, by = i %% 2)
        for (k in 0:1) {
            take <- i %% 2 == k
            expect_identical(unname(grouped[, , k + 1L]), crossprod(A[take, ], w[take] * A[take, ]))
        }
        bad <- replace(w, 1L, Inf)
        expect_identical(unname(crossprod(X, bad)), crossprod(A, bad))
    }
})
