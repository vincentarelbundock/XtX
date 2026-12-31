if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    products <- function(X, Z, u) {
        list(g = crossprod(X, u), xz = crossprod(X, Z * u), zx = crossprod(Z, X * u))
    }
    bind <- design_compile(products, designs = c("X", "Z"), rows = "u", coefficients = NULL)
    for (n in c(6L, 131072L)) {
        design <- list(X = design_matrix(~ 0 + f, data.frame(f = gl(2, n / 2))),
                       Z = matrix(1, n, 1))
        step <- bind(design)
        same_design <- design_prepare(function(X, u) list(g = crossprod(X, u), H = crossprod(X, X * u)),
                                      design$X, rows = "u", coefficients = NULL)
        grouped <- bind(design, by = rep(1:2, each = n / 2))
        for (threads in c(1L, 4L)) {
            options(xtx.threads = threads)
            for (large in c(1e16, 1e20)) {
                u <- numeric(n)
                u[c(1, 2, n / 2, n)] <- c(large, 1, -large, -3)
                want <- c(1, -3)
                X <- design$X
                expect_identical(as.numeric(crossprod(X, u)), want)
                if (n == 6L) {
                    W <- matrix(u, n, 129L)
                    W[, 129L] <- -u
                    expect_identical(unname(crossprod(X, W)), outer(want, c(rep(1, 128), -1)))
                }
                expect_identical(unname(crossprod(X, X * u)), diag(want))
                z <- same_design(u = u)
                expect_identical(as.numeric(z$g), want)
                expect_identical(unname(z$H), diag(want))
                for (keys in list("g", "xz", "zx", c("g", "xz", "zx"), c("zx", "g", "xz"))) {
                    got <- step(u = u, outputs = keys)
                    expect_identical(names(got), keys)
                    for (key in keys)
                        expect_identical(as.numeric(got[[key]]), want)
                }
                direct <- design_statistic(X, "sum", by = rep(1:2, each = n / 2), weights = u)
                expect_identical(unname(direct), diag(want))
                by_group <- grouped(u = u)
                for (key in c("g", "xz", "zx"))
                    expect_identical(as.numeric(by_group[[key]]), c(1, 0, 0, -3))
            }
        }
    }
})
