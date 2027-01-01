## Compact Gram operators with fewer observed cells than possible factor pairs.
if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, contrasts = c("contr.treatment", "contr.poly"))
    on.exit(options(old))
    check <- function(n, shift = 0L) {
        ## Ten shuffled pairs in a 6 x 8 domain. Each factor skips its
        ## third level. Choose b instead of a as the reference for f.
        i <- seq_len(n) - 1L
        j <- (7L * i + i %/% 10L + shift) %% 10L + 1L
        f <- c(4, 1, 0, 3, 5, 4, 0, 1, 5, 3)[j]
        g <- c(5, 0, 6, 3, 4, 7, 0, 5, 1, 1)[j]
        x <- (i %% 11 - 5) / 4
        d <- data.frame(x = x, f = relevel(factor(letters[f + 1], letters[1:6]), ref = "b"),
                        g = factor(letters[g + 9], letters[9:16]))
        D <- design_matrix(~ x + f + g, d)
        M <- unname(cbind(1, x, outer(f, c(0, 2:5), "=="), outer(g, 1:7, "==")))
        ## More responses than numeric basis columns exercises direct scatter.
        y <- (outer(i, 1:5) %% 13 - 6) / 8
        v <- matrix(seq_len(2 * ncol(M)) %% 7 - 3, ncol(M))
        w <- (i %% 7 + 1) / 8
        first <- gram_operator(D, w, ridge = 1, rhs = y)
        second <- gram_operator(D, w - .5, ridge = 1, rhs = y)
        saved <- serialize(first, NULL)
        for (case in list(list(first, w), list(second, w - .5), list(unserialize(saved), w))) {
            op <- case[[1L]]
            weights <- case[[2L]]
            H <- crossprod(M, weights * M) + diag(ncol(M))
            expect_true(op$compact && op$cells == 10)
            expect_identical(unname(op$diagonal), diag(H))
            expect_identical(unname(op$transpose), crossprod(M, y))
            expect_identical(unname(op$mult(v)), H %*% v)
        }
        length(saved)
    }

    check(40L)  # The domain exceeds the row count.
    small <- check(160L)
    check(160L, shift = 3L)  # New membership with the same levels and dimensions.
    ## Repeating a small grid must cost less than one extra integer per row.
    expect_true(check(3200L) - small < (3200L - 160L) * 4)
})
