if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

# A factor made by hand can hold codes that are not those of a level. The
# dense fill read the memory beside the contrasts (a wrong number or a crash):
# such a cell is missing, as in the products.
base <- rep(1:3, 20)
make <- function(codes, sum) {
    f <- structure(as.integer(codes), levels = c("a", "b", "c"), class = "factor")
    if (sum) {
        attr(f, "contrasts") <- "contr.sum"
    }
    data.frame(x = seq_along(codes) / 3, g = factor(rep(1:2, 30)), f = f)
}
for (sum in c(FALSE, TRUE)) {
    for (formula in list(~ f + x, ~ g * f, ~ x:f + g:f)) {
        good <- as.matrix(design_matrix(formula, make(base, sum)))
        for (code in c(0L, 4L, -5L, 100000000L, .Machine$integer.max)) {
            D <- design_matrix(formula, make(replace(base, 7, code), sum))
            M <- as.matrix(D)
            expect_identical(M[-7, ], good[-7, ])
            uses <- grepl("f", colnames(M))
            expect_true(all(is.na(M[7, uses])))
            expect_identical(M[7, !uses], good[7, !uses])
            one <- which(uses)[1:2]
            expect_identical(as.matrix(D[, one]), M[, one])
            b <- rep(1, ncol(D))
            expect_true(same_numbers(D %*% b, M %*% b))
        }
    }
}

# fewer rows than levels: the fill compares the index map for each cell
d <- data.frame(f = structure(c(1L, 30L, 0L), levels = as.character(1:20), class = "factor"))
M <- as.matrix(design_matrix(~f, d))
expect_identical(unname(is.na(M[, 2])), c(FALSE, TRUE, TRUE))

# variables that do not have the size of the design are an error
D <- design_matrix(~ f + x, make(base, FALSE))
D <- replace(unclass(D), "vars", list(D$vars))
short <- lapply(D$vars, function(v) v[1:10])
short[[1L]] <- D$vars[[1L]]
expect_error(.Call(XtX:::C_xtx_fill, replace(D, "vars", list(short)), NULL, 1L), "size of its design")
expect_error(.Call(XtX:::C_xtx_fill, replace(D, "vars", list(short)), 2:4, 1L), "size of its design")
expect_error(.Call(XtX:::C_xtx_fill, replace(D, "vars", list(D$vars[1L])), NULL, 1L), "lacks a variable")
