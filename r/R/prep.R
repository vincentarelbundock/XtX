## The R-level preparation of stats:::model.matrix.default, taken from the
## installed version of R.
##
## model.matrix.default() builds the model frame, turns character columns
## into factors and sets contrasts, then calls its C routine:
##
##     ans <- .External2(C_modelmatrix, t, data)
##     if (any(isF)) attr(ans, "contrasts") <- lapply(data[isF], attr, "contrasts")
##     ans
##
## This code changes between R versions (for example the handling of
## `contrasts.arg` changed after R 4.5). Rather than copy one version, or
## compare its text, we run the installed function in an environment, child of
## that of stats, with two names of our own: `.External2`, which returns what
## the C routine would have received, and `model.frame`, which is
## design_frame() (see frame.R: the same model frame, without redundant
## copies). Every other name resolves as in stats.

the <- new.env(parent = emptyenv())

## `f` in that environment, or NULL when what it returns is not what the C
## routine would have received: list(t, data, rho), with the contrasts as an
## attribute.
xtx_make_prep <- function(f = get("model.matrix.default", envir = asNamespace("stats"))) {
    env <- new.env(parent = environment(f))
    env$.External2 <- function(routine, t, data, ...) list(t = t, data = data, rho = parent.frame())
    env$model.frame <- design_frame
    environment(f) <- env
    ## (a formula of the base environment, whose names nothing masks)
    probe <- stats::as.formula("~ x + f", env = baseenv())
    data <- data.frame(x = c(1, 2), f = c("a", "b"))
    contr <- matrix(c(1, -1), 2L, dimnames = list(c("a", "b"), NULL))
    out <- tryCatch(f(probe, data, contrasts.arg = list(f = contr)), error = function(e) NULL)
    ok <- is.list(out) && inherits(out$t, "terms") && is.environment(out$rho) && is.list(out$data) &&
        identical(names(out$data), c("x", "f")) && is.factor(out$data[[2L]]) &&
        identical(attr(out, "contrasts"), list(f = contr))
    if (ok) f
}

## The function of xtx_make_prep(), built by the first design, not when the
## package is loaded; FALSE when this version of R has one that is not
## understood.
xtx_prep <- function() {
    if (is.null(the$prep)) {
        the$prep <- xtx_make_prep() %||% FALSE
        if (isFALSE(the$prep)) {
            warning(
                "XtX does not understand model.matrix.default() of this version of R: a design made from a formula ",
                "is a dense matrix, slower and larger. Please report it.",
                call. = FALSE
            )
        }
    }
    the$prep
}

.onLoad <- function(libname, pkgname) {
    if (xtx_in_fork()) {
        .Call(C_xtx_loaded_in_fork)
    }
    ## The shared library is available now. Cache policy defaults once.
    defaults <- .Call(C_xtx_core_defaults)
    the$table_cap <- defaults[[1L]]
    the$compress_max <- defaults[[2L]]
    the$group_max <- defaults[[3L]]
    the$plan <- .Call(C_xtx_graph_names)
    names(the$plan) <- c("kind", "type", "step", "primitive")
    the$plan$primitive <- lapply(the$plan$primitive, xtx_row_code)
}

## Returns list(t, data, rho, contrasts), or NULL when the preparation code
## of this version of R is not understood.
xtx_prepare <- function(object, data, contrasts.arg, xlev, data_missing) {
    prep <- xtx_prep()
    if (isFALSE(prep)) {
        return(NULL)
    }
    out <- if (data_missing) {
        prep(object, contrasts.arg = contrasts.arg, xlev = xlev)
    } else {
        prep(object, data, contrasts.arg = contrasts.arg, xlev = xlev)
    }
    ## R-devel (4.7) unclasses the frame before its C routine: the design
    ## keeps a data frame, as with earlier versions (nrow(), `[`)
    if (is.list(out$data) && is.null(oldClass(out$data)) && !is.null(attr(out$data, "row.names"))) {
        oldClass(out$data) <- "data.frame"
    }
    out$contrasts <- attr(out, "contrasts")
    out
}

## The same with an `na.action`, which model.matrix.default() does not take:
## it is given the model frame.
xtx_prepare_na <- function(object, data, contrasts.arg, xlev, data_missing, na.action) {
    frame <- xtx_frame_na(object, data, xlev, data_missing, na.action)
    tt <- if (data_missing) stats::terms(object) else stats::terms(object, data = data)
    xtx_prepare(tt, frame, contrasts.arg, NULL, FALSE)
}

## The model frame of a formula with an `na.action`. `data` can be a model
## frame, whose variables are evaluated already.
xtx_frame_na <- function(object, data, xlev, data_missing, na.action) {
    if (data_missing) {
        return(design_frame(object, xlev = xlev, na.action = na.action))
    }
    if (is.null(attr(data, "terms"))) {
        return(design_frame(object, data, xlev = xlev, na.action = na.action))
    }
    if (is.null(na.action)) data else match.fun(na.action)(data)
}
