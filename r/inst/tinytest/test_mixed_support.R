if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE)
    on.exit(options(old))

    ## Level 1 occurs but has no treatment column. Level 7 has a column
    ## but no observations. There are enough rows to fold the intercept
    ## into the first treatment block and recover it as a level margin.
    i <- 0:2047
    n <- length(i)
    f <- rep_len(c(1L, 4L, 3L, 1L, 6L, 2L, 8L, 5L, 2L), n)
    shuffled <- f[1L + (37L * i) %% n]
    groups <- function(key) design_groups(data.frame(key), "key", levels = data.frame(key = 1:8))
    g <- groups(f)
    x <- (i %% 11 - 5) / 2
    w <- (i %% 13 - 4) / 4
    full <- diag(8)
    signed <- rbind(diag(7), rep(-1, 7))
    reordered <- full[, c(4, 1, 8, 2, 5, 7, 3, 6)]

    X <- design_blocks(list(
        list(names = "(Intercept)"),
        list(names = paste0("t", 2:8), codes = g, positions = 2:8),
        list(names = paste0("s", 1:7), codes = g, encoding = signed, values = list(x)),
        list(names = paste0("f", 1:8), codes = g)
    ), n)
    other <- function(h) design_blocks(list(
        list(names = paste0("r", 1:8), codes = h, encoding = reordered),
        list(names = paste0("s", 1:7), codes = h, encoding = signed),
        list(names = paste0("t", 2:8), codes = h, positions = 2:8, values = list(x))
    ), n)
    products <- function(X, Z, w) {
        list(xx = crossprod(X, X * w), xz = crossprod(X, Z * w),
             zx = crossprod(Z, X * w), zz = crossprod(Z, Z * w))
    }
    bind <- design_compile(products, designs = c("X", "Z"), coefficients = NULL, rows = "w")
    M <- unname(cbind(1, full[f, 2:8], x * signed[f, ], full[f, ]))

    ## Keep widths and encodings unchanged while breaking and restoring
    ## shared membership. Cached offsets must depend on that distinction.
    check <- function(h, key) {
        Z <- other(h)
        N <- unname(cbind(reordered[key, ], signed[key, ], x * full[key, 2:8]))
        ref <- products(M, N, w)
        expect_identical(lapply(products(X, Z, w), unname), ref)
        step <- bind(list(X = X, Z = Z))
        expect_identical(step(w = w), ref)
        expect_identical(step(w = w, outputs = c("zx", "xz")), ref[c("zx", "xz")])
    }
    check(g, f)
    check(groups(shuffled), shuffled)
    check(g, f)
})
