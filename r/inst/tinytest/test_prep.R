if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)

# model.matrix.default() of R is run up to its C routine, whatever its text
make <- XtX:::xtx_make_prep
the <- get("the", asNamespace("XtX"))
stats_f <- stats::model.matrix.default
same <- function(a, b) identical(a, b, num.eq = FALSE, single.NA = FALSE, attrib.as.set = FALSE)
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
        expect_true(same(as.matrix(D), do.call(model.matrix, args)), info = name)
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
