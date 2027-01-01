if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    M <- cbind(x = c(2, 3, 5, 7, 11, 13), z = c(4, 3, 2, 1, 0, -1))
    D <- design_matrix(M)
    times <- c(0, .25, -.25, 1, .25, 0)
    f <- factor(c("z", "b", "z", "a", "z", "b"), levels = c("b", "unused", "a", "z"))
    keys <- list(
        c(8L, 2L, 8L, 7L, 9L, 2L),
        c(2L, 1L, 1L, 3L, 3L, 2L),
        c(Inf, -0, 0, -Inf, 2^-40, -2^-40),
        c("zz", "a", "\u00e9", "Z", "a", "A"),
        c(TRUE, TRUE, FALSE, FALSE, TRUE, TRUE),
        f, ordered(f), factor(c("a", "z", NA, "a", NA, "z"), exclude = NULL),
        as.Date("2026-01-01") + times,
        as.POSIXct("2026-01-01", tz = "UTC") + times / 1e5,
        as.difftime(times, units = "hours")
    )
    for (k in keys) {
        v <- if (inherits(k, c("Date", "POSIXct", "difftime"))) unclass(k) else k
        for (sorted in c(FALSE, TRUE)) {
            lv <- unique(k)
            if (sorted) lv <- sort(lv, na.last = TRUE, method = "quick")
            values <- if (inherits(k, c("Date", "POSIXct", "difftime"))) unclass(lv) else lv
            ids <- match(v, values)
            want <- rowsum(M, ids)
            rownames(want) <- as.character(lv)
            expect_identical(rowsum(D, k, reorder = sorted), want)
            if (sorted) {
                part <- XtX:::xtx_vector_codes(k)
                expect_identical(part$codes, ids)
                expect_identical(part$counts, tabulate(ids))
                expect_identical(part$levels, lv)
                expect_identical(design_statistic(M, "mean", by = k), want / tabulate(ids))
            }
        }
        empty <- XtX:::xtx_vector_codes(k[integer()])
        expect_identical(empty$codes, integer())
        expect_identical(empty$counts, integer())
        expect_identical(length(empty$levels), 0L)
    }
    for (k in list(c(1:5, NA_integer_), c(1:5, NaN), c(letters[1:5], NA), replace(f, 3, NA))) {
        expect_error(design_statistic(D, "sum", by = k), "missing values")
    }
})
