if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

# Changing attribute storage order or the payload of a quiet NaN must
# leave the value intact. Ordered dimensions and attribute values matter.
local({
    nan <- function(i) readBin(as.raw(c(0x7f, 0xf8, 0, 0, 0, 0, 0, i)), "double", endian = "big")
    a <- structure(matrix(c(-0, NA_real_, nan(1)), 1L), assign = 0:2, tag = "x")
    b <- structure(matrix(c(-0, NA_real_, nan(2)), 1L), tag = "x", assign = 0:2)
    expect_true(is.nan(a[3]) && is.nan(b[3]))
    expect_true(strict_identical(a, b))
    expect_false(strict_identical(a, structure(b, assign = 2:0)))
    expect_false(strict_identical(a, structure(b, tag = NULL)))
    expect_false(strict_identical(a, replace(b, 1L, 0)))
    expect_false(strict_identical(a, replace(b, 2L, NaN)))
    expect_false(strict_identical(a, replace(b, 3L, NA_real_)))
    expect_false(strict_identical(a, replace(b, 1L, .Machine$double.xmin)))
    x <- matrix(1, 1, 2, dimnames = list(NULL, c("a", "b")))
    expect_false(strict_identical(x, x[, 2:1, drop = FALSE]))
})

# model.matrix.default() of R is run up to its C routine, whatever its text
make <- XtX:::xtx_make_prep
the <- get("the", asNamespace("XtX"))
stats_f <- stats::model.matrix.default
c_call <- quote(ans <- .External2(C_modelmatrix, t, data))
at <- which(vapply(as.list(body(stats_f)), identical, NA, c_call))
variant <- function(edit) {
    g <- stats_f
    body(g) <- as.call(edit(as.list(body(g))))
    g
}
variants <- list(R = stats_f)
if (length(at) == 1L) {
    variants$braces <- variant(function(s) {
        s[[at]] <- call("{", c_call)
        s
    })
    variants$renamed_result <- variant(function(s) lapply(s, function(e) {
        do.call(substitute, list(e, list(ans = quote(X))))
    }))
    variants$renamed_isF <- variant(function(s) lapply(s, function(e) {
        do.call(substitute, list(e, list(isF = quote(fac))))
    }))
    variants$unclassed <- variant(function(s) append(s, list(quote(data <- unclass(data))), at - 1L))
    variants$unclassed_call <- variant(function(s) {
        s[[at]] <- quote(ans <- .External2(C_modelmatrix, t, unclass(data)))
        s
    })
    variants$argument <- variant(function(s) {
        s[[at]] <- quote(ans <- .External2(C_modelmatrix, t, data, FALSE))
        s
    })
    variants$returned <- variant(function(s) {
        s[[length(s)]] <- quote(return(invisible(ans)))
        s
    })
}
set.seed(1)
d <- data.frame(
    y = rnorm(20),
    x = c(NA, rnorm(19)),
    f = gl(4, 5),
    s = rep(c("a", "b"), 10),
    l = rep(c(TRUE, FALSE), each = 10),
    o = factor(rep(1:4, 5), ordered = TRUE)
)
calls <- list(
    list(y ~ x * f + s + l * o, d, contrasts.arg = list(f = "contr.sum")),
    list(~ poly(x, 2) + f, d[-1, ]),
    list(~ s + f, d, xlev = list(s = c("b", "a"))),
    list(y ~ 1, d),
    list(~ 0 + f:l, model.frame(~ f + l, d))
)
the_prep <- the$prep
for (name in names(variants)) {
    the$prep <- make(variants[[name]])
    expect_true(is.function(the$prep), info = name)
    for (args in calls) {
        D <- do.call(design_matrix, args)
        expect_true(is.null(D$dense), info = name)
        expect_true(strict_identical(as.matrix(D), do.call(model.matrix, args)), info = name)
    }
}

# functions that do something else are not used, and that is said once
expect_null(make(function(object, data, contrasts.arg, ...) NULL))
expect_null(make(function(object, data, contrasts.arg, ...) stop("no")))
expect_null(make(function(object, data, contrasts.arg, ...) .External2(1, object, unclass(data)[1])))
first_use <- XtX:::xtx_prep
environment(first_use) <- list2env(list(xtx_make_prep = function() NULL), parent = asNamespace("XtX"))
the$prep <- NULL
expect_warning(first_use(), "does not understand model.matrix.default")
expect_silent(first_use())
expect_identical(the$prep, FALSE)
D <- design_matrix(y ~ x + f, d)
expect_true(is.matrix(D$dense))
expect_identical(as.matrix(D), model.matrix(y ~ x + f, d))
expect_equal(nrow(design_matrix(y ~ x + f, d, na.action = na.pass)), 20L)
expect_error(design_matrix(y ~ x + f, d, na.action = na.fail), "missing values")
the$prep <- the_prep
expect_silent(design_matrix(y ~ x + f, d))
