## design_frame(): stats::model.frame() without the work that changes nothing.
##
## On a large data frame, most of the time of model.frame() goes to two steps
## that often return what they were given:
##
##  * na.omit() and na.exclude() subset the whole frame,
##    `object[!omit, , drop = FALSE]`, even when no row is omitted: every
##    column is copied, and the row names are hashed to check that they
##    are unique;
##  * with `xlev`, every factor is recoded twice, even when it already has
##    the requested levels, and with `drop.unused.levels` it is copied.
##
## As for model.matrix.default() (see prep.R), we do not copy one version of
## model.frame.default(): we patch the installed one at its first use, four
## expressions (xtx_frame_patches), only when the code is the one that they
## were written for. xtx_na() replaces stats::na.omit and stats::na.exclude
## (and nothing else) by a wrapper that returns the frame without copying it
## when that is what the real function would produce (xtx_wrap_na()); the
## `xlev` loop skips its recoding calls when xtx_same_factor() shows that
## they are no-ops, and still runs, with its warnings, errors and
## `data[[nm]] <-` assignment.
##
## Everything else (non-standard evaluation of `subset` and `...`, the order
## in which arguments are forced, how a missing `na.action` is resolved, the
## 'newdata' warning) is R's own code, and every other name in the patched
## function resolves in the stats namespace. Without the patch,
## design_frame() is stats::model.frame().

#' Build a model frame without redundant copies
#'
#' `design_frame()` takes the arguments of [stats::model.frame()] and returns
#' the same model frame, faster on large data. [design_matrix()] uses it to
#' build its model frames.
#'
#' @details
#' The result is identical to that of `model.frame()` in the
#' strict sense described in [design_matrix()]: same values, same attributes
#' in the same order, same row names; warnings and errors are the same too.
#' `design_frame()` skips two steps of `model.frame()` when they would
#' return their input unchanged:
#'
#' * [stats::na.omit()] and [stats::na.exclude()] copy every column of the
#'   frame and check its row names for duplicates, even when no row has a
#'   missing value. `design_frame()` skips the copy when the frame has
#'   nothing to omit, and makes the check with a faster one.
#' * With `xlev`, `model.frame()` recodes every factor twice, even when it
#'   already has the requested levels. `design_frame()` leaves such factors
#'   as they are.
#'
#' Anything else runs the code of `model.frame()`: other `na.action`
#' functions, columns of a class with its own methods, factors whose levels
#' differ from `xlev`, and objects with their own `model.frame()` method (the method is chosen by
#' [stats::model.frame()] itself).
#'
#' `design_frame()` is built at its first use, from the
#' `model.frame.default()` of the running version of R. If that function,
#' the data frame methods of `na.omit()` and `na.exclude()` or
#' `[.data.frame` are not the ones this package was written for,
#' `design_frame()` is `model.frame()`.
#'
#' @param ... Arguments of [stats::model.frame()]: `formula`, `data`,
#'   `subset`, `na.action`, `drop.unused.levels`, `xlev`, and further
#'   variables such as `weights` or `offset`.
#' @return A model frame, as returned by [stats::model.frame()].
#' @examples
#' d <- data.frame(y = rnorm(10), x = rnorm(10), f = gl(2, 5))
#' identical(design_frame(y ~ x * f, d), model.frame(y ~ x * f, d))
#' @noRd
design_frame <- function(...) {
    ## stats::model.frame() does the dispatch, called from an environment
    ## on top of the caller's, so that it finds every method where it
    ## would if the caller had called it. The arguments travel in `...`
    ## only: they stay the caller's promises, nothing is forced here, and
    ## substitute() and missing() give in the method what they give under
    ## model.frame().
    env <- caller <- parent.frame()
    frame <- xtx_frame_patched()
    if (!isFALSE(frame) && xtx_frame_default_is_stats(frame$original, caller)) {
        ## S3 dispatch looks for methods in the calling environment before
        ## the registered ones: with the patched function there under the
        ## name `model.frame.default`, it is found where stats' default
        ## method would have been.
        env <- new.env(parent = caller)
        env$model.frame.default <- frame$fun
    }
    generic <- xtx_frame_generic
    environment(generic) <- env
    generic(...)
}

## The patched function (xtx_make_frame()), built by the first model frame,
## not when the package is loaded; FALSE without one.
xtx_frame_patched <- function() {
    if (is.null(the$frame)) {
        the$frame <- tryCatch(xtx_make_frame(), error = function(e) NULL) %||% FALSE
    }
    the$frame
}

xtx_frame_generic <- function(...) stats::model.frame(...)

## Would stats::model.frame(), called from `caller`, use stats' own default
## method when it reaches the default? Not if a method was registered over
## it, or if another `model.frame.default` is visible from the caller.
xtx_frame_default_is_stats <- function(original, caller) {
    tbl <- asNamespace("stats")[[".__S3MethodsTable__."]]
    if (!identical(tbl[["model.frame.default"]], original)) {
        return(FALSE)
    }
    f <- get0("model.frame.default", envir = caller, mode = "function")
    is.null(f) || identical(f, original)
}

## The na.action ----------------------------------------------------------

## Evaluated in the patched model.frame.default(), in place of `na.action`
## in the call of C_modelframe. `rho` is the frame of that call: the C code
## turns a string into a symbol and calls it there, so a string names the
## first function of that name seen from `rho`.
xtx_na <- function(na.action, rho) {
    fn <- na.action
    if (is.character(fn)) {
        if (!length(fn) || is.na(fn[1L])) {
            return(na.action)
        }
        fn <- get0(fn[1L], envir = rho, mode = "function")
    }
    if (!is.function(fn)) {
        return(na.action)
    }
    if (identical(fn, stats::na.omit)) {
        return(the$na_omit)
    }
    if (identical(fn, stats::na.exclude)) {
        return(the$na_exclude)
    }
    na.action
}

## Which attributed columns can we leave as they are when no row
## is omitted? na.omit() subsets each column with an all-TRUE logical
## index, `x[i]` or `x[i, , drop = FALSE]`, and C_modelframe then copies
## back most of the attributes that this dropped. The result is `x` itself,
## attributes in the same order, for the columns listed here. A column with
## other attributes (names, a label, the knots of ns(), the contrasts of a
## factor) is subset as R does, alone, see xtx_col_subset(). A column with a
## missing value is handled separately below.
xtx_col_standard <- function(x, n, an) {
    cl <- oldClass(x)
    if (identical(cl, "AsIs")) {
        methods <- baseenv()[[".__S3MethodsTable__."]]
        if (!identical(methods[["[.AsIs"]], base::`[.AsIs`) ||
            !is.null(methods[["is.na.AsIs"]]) || !is.null(methods[["anyNA.AsIs"]])) return(FALSE)
    }
    d <- attr(x, "dim")
    if (is.null(d)) {
        length(x) == n &&
            if (identical(cl, "factor") || identical(cl, c("ordered", "factor"))) {
                typeof(x) == "integer" && identical(an, c("levels", "class"))
            } else {
                identical(cl, "AsIs") && identical(an, "class")
            }
    } else {
        dn <- attr(x, "dimnames")
        length(d) == 2L &&
            d[1L] == n &&
            d[2L] >= 1L &&
            (is.null(cl) || identical(cl, "AsIs")) &&
            identical(an, c("dim", if (!is.null(dn)) "dimnames", if (!is.null(cl)) "class")) &&
            (is.null(dn) || all(names(attributes(dn)) %in% "names"))
    }
}

## Can another column be subset alone, with the expression of
## `[.data.frame`? Not when a class has its own method for one of the
## functions that na.omit() applies to a column (they are R's own for
## "AsIs"): the frame then goes to the real function, so that no method of a
## user runs twice. Nor an array that is not a matrix, a matrix without
## columns, or a column longer than the frame, as `subset` makes of a 3-d
## array.
xtx_col_subsettable <- function(x, n) {
    methods <- baseenv()[[".__S3MethodsTable__."]]
    for (cl in setdiff(oldClass(x), c("factor", "ordered"))) {
        for (nm in paste0(c("[", "is.na", "anyNA", "dim", "length"), ".", cl)) {
            f <- methods[[nm]] %||% get0(nm, envir = globalenv(), mode = "function")
            if (!is.null(f) && !(identical(nm, "[.AsIs") && identical(f, base::`[.AsIs`))) return(FALSE)
        }
    }
    d <- attr(x, "dim")
    if (is.null(d)) length(x) == n else length(d) == 2L && d[1L] == n && d[2L] >= 1L
}

## (in the base environment, where `[.data.frame` finds the methods)
xtx_col_subset <- function(xj, i) if (length(dim(xj)) != 2L) xj[i] else xj[i, , drop = FALSE]
environment(xtx_col_subset) <- baseenv()

## For compact row names the kept indices are also the output labels.
## Reuse one index across the plain columns and keep the omitted indices
## for naresid() and napredict(). R handles class-specific subsetting.
xtx_compact_frame <- function(object, cols, n, omit, method, action) {
    if (is.null(omit)) {
        ## Subsetting all rows makes 1:n explicit. R stores one or
        ## two labels literally and longer sequences compactly.
        rows <- if (n <= 2L) seq_len(n) else c(NA_integer_, n)
    } else {
        for (x in cols) {
            if (!is.null(dim(x)) || identical(oldClass(x), "AsIs")) return(method(object))
        }
        rows <- which(!omit)
        for (j in seq_along(cols)) cols[[j]] <- cols[[j]][rows]
    }
    attr(cols, "row.names") <- NULL
    attr(cols, "row.names") <- rows
    oldClass(cols) <- "data.frame"
    if (!is.null(omit)) {
        gone <- which(omit)
        names(gone) <- gone
        attr(gone, "class") <- action
        attr(cols, "na.action") <- gone
    }
    cols
}

## The replacement of stats::na.omit or stats::na.exclude (`generic`), whose
## method for data frames is `method`. C_modelframe calls it with the frame:
## a list of class "data.frame" with attributes names, terms, row.names.
##
## When no column would change, what is left of
## `object[!omit, , drop = FALSE]` is what `[.data.frame` does to the data
## frame itself: its attributes are kept in order, with row.names then
## class moved last, and row names that are NA or duplicated are rewritten
## by make.unique(). (They can be: when `data` is not a data frame they are
## the names of the response.)
##  * Row names known to be unique stay as they are, and the attributes
##    are reordered here: automatic row names, and row names that a pass
##    over them shows to be without NA or duplicates (xtx_int_unique(),
##    xtx_str_unique() in C, much faster than anyDuplicated()).
##  * Otherwise (duplicates, NA, or row names for which the pass cannot
##    tell) subset a copy of the frame without columns. R checks and
##    repairs the row names without having to copy the columns.
xtx_wrap_na <- function(method, generic) {
    force(method)
    force(generic)
    stats_ns <- asNamespace("stats")
    ## R 4.6 leaves complete frames of attribute-free atomic columns
    ## alone. In particular it preserves the original row names.
    action <- if (identical(generic, stats::na.omit)) "omit" else "exclude"
    keep_plain <- identical(body(method), xtx_frame_na_body(action, TRUE))
    function(object, ...) {
        ## (C_modelframe never does this: dispatch as it would)
        if (...length() || !identical(oldClass(object), "data.frame")) {
            return(do.call(generic, list(object, ...), envir = stats_ns))
        }
        n <- .row_names_info(object, 2L)
        if (n < 1L || !length(object)) {
            return(method(object))
        }
        methods <- baseenv()[[".__S3MethodsTable__."]]
        ## Check registrations at call time, before anyNA() or subsetting.
        if (!identical(methods[["[.data.frame"]], base::`[.data.frame`) ||
            !identical(methods[["[[.data.frame"]], base::`[[.data.frame`) ||
            !identical(methods[["[.factor"]], base::`[.factor`) ||
            !is.null(methods[["[.ordered"]]) ||
            !is.null(methods[["length.factor"]]) || !is.null(methods[["length.ordered"]]) ||
            !is.null(methods[["is.na.ordered"]]) || !is.null(methods[["is.na.factor"]]) ||
            !is.null(methods[["anyNA.ordered"]]) || !is.null(methods[["anyNA.factor"]])) {
            return(method(object))
        }
        cols <- unclass(object)
        omit <- NULL
        subset <- !keep_plain
        alone <- integer()
        for (j in seq_along(cols)) {
            x <- cols[[j]]
            if (!is.atomic(x) || is.null(x) || isS4(x)) return(method(object))
            a <- attributes(x)
            if (is.null(a)) {
                if (length(x) != n) return(method(object))
            } else {
                if (!xtx_col_standard(x, n, names(a))) {
                    if (!xtx_col_subsettable(x, n)) return(method(object))
                    alone <- c(alone, j)
                }
                subset <- TRUE
            }
            if (anyNA(x)) {
                if (!is.null(dim(x)) || identical(oldClass(x), "AsIs")) return(method(object))
                miss <- is.na(x)
                omit <- if (is.null(omit)) miss else omit | miss
            }
        }
        if (!subset && is.null(omit)) return(object)
        if (length(alone)) {
            if (!is.null(omit)) return(method(object))
            every <- rep.int(TRUE, n)
            for (j in alone) cols[[j]] <- xtx_col_subset(cols[[j]], every)
        }
        rn <- .row_names_info(object, 0L)
        if (is.integer(rn) && length(rn) == 2L && is.na(rn[1L]) && is.null(attributes(rn))) {
            return(xtx_compact_frame(object, cols, n, omit, method, action))
        }
        if (!is.null(omit)) return(method(object))
        a <- attributes(object)
        if (
            is.null(attributes(rn)) &&
                if (is.integer(rn)) {
                    isTRUE(.Call(C_xtx_int_unique, rn))
                } else {
                    is.character(rn) && isTRUE(.Call(C_xtx_str_unique, rn))
                }
        ) {
            keep <- !(names(a) %in% c("row.names", "class"))
            a <- c(a[keep], a["row.names"], a["class"])
        } else {
            shell <- list()
            a[["names"]] <- character()
            attributes(shell) <- a
            ## Even a zero-column frame needs the row-name checks here.
            ## na.omit() itself skips them on such a frame since R 4.6.
            shell <- shell[rep.int(TRUE, n), , drop = FALSE]
            a <- attributes(shell)
            if (length(shell) || !identical(a[["names"]], character())) {
                return(method(object))
            }
            a[["names"]] <- names(cols)
        }
        attributes(cols) <- a
        cols
    }
}

## The xlev loop -----------------------------------------------------------

## Is `factor(xi[, drop = TRUE], levels = xl, exclude = NULL)` the factor
## `xi` itself? Yes for a plain factor whose levels are `xl`: integer codes
## that are NA or in range, no attribute but levels and class (names and
## contrasts would be dropped or moved), class exactly "factor" or
## c("ordered", "factor") (factor() returns nothing else), levels and `xl`
## plain character vectors, identical and with the same encoding marks
## (identical() takes a string marked latin1 and the same string marked
## UTF-8 for one; the result would have the marks of `xl`), without NA
## (factor() would give the NA level to missing values) or duplicates (an
## error in R).
xtx_same_factor <- function(xi, xl) {
    if (typeof(xi) != "integer" || !identical(names(attributes(xi)), c("levels", "class"))) {
        return(FALSE)
    }
    cl <- oldClass(xi)
    if (!identical(cl, "factor") && !identical(cl, c("ordered", "factor"))) {
        return(FALSE)
    }
    lv <- attr(xi, "levels")
    if (!is.character(xl) || !is.null(attributes(xl)) || !is.character(lv) || !is.null(attributes(lv))) {
        return(FALSE)
    }
    if (!identical(lv, xl) || !identical(Encoding(lv), Encoding(xl)) || anyNA(xl) || anyDuplicated(xl)) {
        return(FALSE)
    }
    .Call(C_xtx_codes_ok, xi, length(xl))
}

## For drop.unused.levels: length(unique(x[!is.na(x)])) < length(levels(x))
## for a factor x, from its codes in C when they are all NA or in range.
xtx_unused_levels <- function(x) {
    r <- if (typeof(x) == "integer") .Call(C_xtx_levels_unused, x, nlevels(x)) else NA
    if (is.na(r)) length(unique(x[!is.na(x)])) < nlevels(x) else r
}

## Building the patched function -------------------------------------------

## The statements this code was written for. A version of R where one of
## them reads differently does not get the corresponding patch.

## model.frame.default(): what is replaced, and by what. `.xtx_same` is a
## variable of the patched function's frame; R's code runs unchanged
## whenever it is FALSE.
xtx_frame_patches <- list(
    list(
        quote(.External2(C_modelframe, formula, rownames, variables, varnames, extras, extranames, subset, na.action)),
        quote(.External2(
            C_modelframe, formula, rownames, variables, varnames, extras, extranames, subset,
            .xtx_na(na.action, environment())
        ))
    ),
    list(
        quote(xi <- xi[, drop = TRUE]),
        quote(xi <- if (.xtx_same <- .xtx_same_factor(xi, xl)) xi else xi[, drop = TRUE])
    ),
    list(
        quote(data[[nm]] <- factor(xi, levels = xl, exclude = NULL)),
        quote(data[[nm]] <- if (.xtx_same) xi else factor(xi, levels = xl, exclude = NULL))
    ),
    list(quote(length(unique(x[!is.na(x)])) < length(levels(x))), quote(.xtx_unused_levels(x)))
)

## na.omit.data.frame(); na.exclude.data.frame() is the same with the class
## "exclude".
# fmt: skip
xtx_frame_na_body <- function(class, keep_plain = FALSE) {
    if (keep_plain) {
        return(bquote({
            n <- length(object)
            omit <- logical(nrow(object))
            vars <- seq_len(n)
            update <- FALSE
            for (j in vars) {
                x <- object[[j]]
                update <- update || !is.null(attributes(x))
                if (!is.atomic(x)) {
                    update <- TRUE
                    next
                }
                x <- is.na(x)
                d <- dim(x)
                if (is.null(d) || length(d) != 2L) omit <- omit | x
                else for (ii in 1L:d[2L]) omit <- omit | x[, ii]
            }
            if (any(omit > 0L)) {
                xx <- object[!omit, , drop = FALSE]
                temp <- setNames(seq(omit)[omit], attr(object, "row.names")[omit])
                attr(temp, "class") <- .(class)
                attr(xx, "na.action") <- temp
                object <- xx
            } else if (update) object <- object[!omit, , drop = FALSE]
            object
        }))
    }
    bquote({
        n <- length(object)
        omit <- logical(nrow(object))
        vars <- seq_len(n)
        for (j in vars) {
            x <- object[[j]]
            if (!is.atomic(x)) next
            x <- is.na(x)
            d <- dim(x)
            if (is.null(d) || length(d) != 2L) omit <- omit | x
            else for (ii in 1L:d[2L]) omit <- omit | x[, ii]
        }
        xx <- object[!omit, , drop = FALSE]
        if (any(omit > 0L)) {
            temp <- setNames(seq(omit)[omit], attr(object, "row.names")[omit])
            attr(temp, "class") <- .(class)
            attr(xx, "na.action") <- temp
        }
        xx
    })
}

## `[.data.frame`: the statements that make `x[i, , drop = FALSE]` what
## xtx_wrap_na() takes it to be (attributes copied, row.names and class set
## last, columns subset one by one, row names subset).
## These are patterns, never evaluated: xtx_make_frame() checks that each
## occurs once in the body of base's `[.data.frame` (the .Internal() below
## is base's own code, which XtX does not call).
xtx_frame_subset_stmts <- list(
    quote(x <- .Internal(copyDFattr(xx, x))),
    quote(oldClass(x) <- attr(x, "row.names") <- NULL),
    quote(x[[j]] <- if (length(dim(xj)) != 2L) xj[i] else xj[i, , drop = FALSE]),
    quote(rows <- rows[i]),
    quote(attr(x, "row.names") <- rows),
    quote(oldClass(x) <- oldClass(xx))
)

## Replace every occurrence of `from` in `e` by `to`.
xtx_replace <- function(e, from, to) {
    if (identical(e, from)) return(to)
    if (is.call(e)) {
        for (i in seq_along(e)) {
            ei <- e[[i]]
            if (!missing(ei) && !is.null(ei)) e[[i]] <- xtx_replace(ei, from, to)
        }
    }
    e
}

## Number of occurrences of `what` in `e`.
xtx_count <- function(e, what) {
    if (identical(e, what)) return(1L)
    if (!is.call(e)) return(0L)
    sum(vapply(as.list(e), function(ei) if (missing(ei)) 0L else xtx_count(ei, what), 0L))
}

## Returns list(fun, original): the patched copy of `f` and `f`, or NULL
## when one of these functions is not the one this was written for (they are
## arguments so that tests can alter them).
xtx_make_frame <- function(
    f = get("model.frame.default", envir = asNamespace("stats")),
    omit = get("na.omit.data.frame", envir = asNamespace("stats")),
    exclude = get("na.exclude.data.frame", envir = asNamespace("stats")),
    subset = get("[.data.frame", envir = baseenv())
) {
    known <- function(keep_plain) {
        identical(body(omit), xtx_frame_na_body("omit", keep_plain)) &&
            identical(body(exclude), xtx_frame_na_body("exclude", keep_plain))
    }
    once <- function(b, e) xtx_count(b, e) == 1L
    if (!(known(FALSE) || known(TRUE)) ||
        !all(vapply(xtx_frame_patches, function(p) once(body(f), p[[1L]]), NA)) ||
        !all(vapply(xtx_frame_subset_stmts, function(s) once(body(subset), s), NA))) {
        return(NULL)
    }
    fun <- f
    for (p in xtx_frame_patches) body(fun) <- xtx_replace(body(fun), p[[1L]], p[[2L]])
    ## Every name resolves as in stats, except the helpers.
    helpers <- list(.xtx_na = xtx_na, .xtx_same_factor = xtx_same_factor, .xtx_unused_levels = xtx_unused_levels)
    environment(fun) <- list2env(helpers, parent = environment(f))
    the$na_omit <- xtx_wrap_na(omit, stats::na.omit)
    the$na_exclude <- xtx_wrap_na(exclude, stats::na.exclude)
    list(fun = compiler::cmpfun(fun), original = f)
}
