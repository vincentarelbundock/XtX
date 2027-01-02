## design_matrices(): both sides of a model formula over the same rows. In
## memory, a model frame (design_frame(), frame.R) taken apart; on remote
## data, the remote frame (xtx_frame_remote(), remote_resolve.R) in the same
## shape.

#' Design matrix, response, weights and offset of a model
#'
#' `design_matrices()` returns both sides of a model formula over the same
#' rows: the design matrix, as [design_matrix()] builds it, and the response,
#' with the weights and offset, after `subset` and `na.action` are applied to
#' all of them together. Use [design_matrix()] when the design matrix is all
#' that is needed.
#'
#' The arguments mean what they mean in [stats::model.frame()]: `weights`,
#' `offset` and `subset` are expressions evaluated in `data`, then in the
#' environment of the formula. Unused factor levels are dropped.
#' The result omits the model frame. In memory the design keeps private
#' copies of model-frame vectors. Matrix terms may share their source's
#' storage, as in [design_matrix()].
#'
#' With remote data (a database connection with `table`, or Parquet paths), the
#' rows stay in the database: `x` is a remote design, and `y`, `weights` and
#' `offset` are columns over its rows. `weights`, `offset` and `subset` are
#' the name of a column, a `DBI::SQL()` expression or an R expression over the
#' columns; expressions without a SQL translation are evaluated in R, on every
#' row, into a temporary table (with a message; `engine = "sql"` refuses).
#' In `subset`, a number or a string of R (`x > cut0`) and up to 1000 of them
#' after `%in%` are sent with the condition.
#' Vectors in R are not weights, offsets or conditions of remote rows, which have
#' no order: an expression that pairs one with the columns, such as `w * x`, is an
#' error, also in the response. Store its values in a column of the remote data.
#'
#' @param formula A model formula.
#' @param data A data frame, a database connection, or Parquet paths. It can be
#'   missing, as in [stats::model.frame()].
#' @param weights,offset,subset,na.action As in [stats::lm()]. With remote
#'   data, `na.action` is [stats::na.omit()] (the default),
#'   [stats::na.exclude()], [stats::na.fail()] or [stats::na.pass()].
#' @param include Optional one-sided formula of additional column names
#'   joined by `+`, or a character vector. Apply the same subset and missing
#'   value rules to these columns without adding them to the design. Use
#'   this for instruments, fixed effects and cluster identifiers.
#' @param contrasts.arg As in [stats::model.matrix()].
#' @param table,engine,chunk_size For remote data, as in [design_matrix()].
#' @return A list with:
#'   * `x`: the design matrix (a remote design for remote data).
#'   * `y`: the response: a vector, a factor, or a matrix; `NULL` for a
#'     one-sided formula. A character response is returned as a factor. With
#'     remote data it is a column, two columns for `cbind()` of two
#'     expressions, or for a factor response a column of its values as text.
#'     A logical response is 0 and 1 remotely.
#'   * `ylevels`: the levels of a factor response, else `NULL`.
#'   * `weights`, `offset`: vectors (columns for remote data), or `NULL`.
#'     `offset` is the sum of the `offset()` terms and of the `offset`
#'     argument.
#'   * `terms`, `contrasts`, `xlevels`: the terms of the formula, and the
#'     contrasts and factor levels of the design.
#'   * `include`, when requested, is a named list of aligned vectors in memory.
#'     Remotely it holds the corresponding column names, for use with
#'     [crossprod()] or [design_groups()] on `x`.
#'   * `na.action`: the rows omitted, as the `"na.action"` attribute of a
#'     model frame; `NULL` if none, and for remote data.
#' @examples
#' d <- data.frame(y = rnorm(10), x = c(NA, rnorm(9)), w = runif(10))
#' m <- design_matrices(y ~ x, d, weights = w)
#' dim(m$x)
#' length(m$y)
#' m$na.action
#' X <- m$x
#' w <- m$weights
#' list(A = crossprod(X, w * X), b = crossprod(w * X, m$y))
#' d$firm <- rep(1:2, 5)
#' m <- design_matrices(y ~ x, d, weights = w, include = ~ firm)
#' g <- design_groups(m$x, m$include$firm)
#' @export
design_matrices <- function(formula, data, weights, offset, subset, na.action,
                            contrasts.arg = NULL, table = NULL, engine = NULL, chunk_size = NULL,
                            include = NULL) {
    call <- match.call()
    caller <- parent.frame()
    fields <- xtx_include_names(include)
    ## `data` is evaluated here, once, and handed on by name; the other
    ## expressions of the call travel unevaluated, to be evaluated as
    ## model.frame() evaluates them
    env <- new.env(parent = caller)
    ## (the formula too: written in the call, it is made where the caller is)
    env$.xtx_formula <- formula
    call$formula <- quote(.xtx_formula)
    remote <- FALSE
    if (!missing(data)) {
        xtx_refuse_lazy_table(data)
        env$.xtx_data <- data
        remote <- xtx_is_remote_source(data)
        call$data <- quote(.xtx_data)
    }
    mf <- call[c(1L, match(c("formula", "data", "subset", "weights", "na.action", "offset"), names(call), 0L))]
    if (remote) {
        env$.xtx_frame <- xtx_frame_remote
        mf$contrasts <- contrasts.arg
        mf$table <- table
        mf$engine <- engine
        mf$chunk_size <- chunk_size
        mf$.caller <- caller
        mf[[1L]] <- quote(.xtx_frame)
        ## The remote frame treats unnamed bare columns as presence checks.
        mf <- as.call(c(as.list(mf), lapply(fields, as.name)))
        out <- xtx_matrices_remote(eval(mf, env))
        if (length(fields)) out$include <- stats::setNames(as.list(fields), fields)
        return(out)
    }
    if (!is.null(table) || !is.null(engine) || !is.null(chunk_size)) {
        stop("`table`, `engine` and `chunk_size` are for remote data.", call. = FALSE)
    }
    if (length(fields)) {
        if (!missing(data)) {
            absent <- setdiff(fields, names(data))
            if (length(absent)) stop("Unknown column in `include`: ", absent[1L], call. = FALSE)
        }
        ## Use model.frame extras so subsetting, duplicate rows and custom
        ## na.action functions see every variable in a single evaluation.
        tags <- paste0(".xtx_include_", seq_along(fields))
        mf <- as.call(c(as.list(mf), stats::setNames(lapply(fields, as.name), tags)))
    }
    mf$drop.unused.levels <- TRUE
    env$.xtx_frame <- design_frame
    mf[[1L]] <- quote(.xtx_frame)
    mf <- eval(mf, env)
    if (length(fields)) {
        keys <- paste0("(", tags, ")")
        included <- stats::setNames(lapply(keys, function(key) mf[[key]]), fields)
        for (key in keys) mf[[key]] <- NULL
    }
    tt <- attr(mf, "terms")
    if (length(fields)) {
        classes <- attr(tt, "dataClasses")
        attr(tt, "dataClasses") <- classes[!names(classes) %in% keys]
        attr(mf, "terms") <- tt
    }
    y <- if (attr(tt, "response") > 0L) mf[[attr(tt, "response")]]
    if (is.character(y)) {
        y <- factor(y)
    }
    x <- design_matrix(tt, mf, contrasts.arg = contrasts.arg)
    out <- list(
        x = x,
        y = y,
        ylevels = if (is.factor(y)) levels(y),
        weights = as.vector(stats::model.weights(mf)),
        offset = as.vector(stats::model.offset(mf)),
        terms = tt,
        ## (from the dense matrix of one row)
        contrasts = if (nrow(x) > 0L) attr(as.matrix(x[1L, ]), "contrasts"),
        xlevels = stats::.getXlevels(tt, mf),
        na.action = attr(mf, "na.action")
    )
    if (length(fields)) out$include <- included
    out
}

xtx_include_names <- function(include) {
    if (is.null(include)) return(character())
    invalid <- function() stop("Use `include = ~ a + b` or a character vector of column names.", call. = FALSE)
    names_in <- function(e) {
        if (is.name(e) && !identical(e, quote(.))) return(as.character(e))
        if (is.call(e) && identical(e[[1L]], quote(`+`)) && length(e) == 3L) {
            return(c(names_in(e[[2L]]), names_in(e[[3L]])))
        }
        invalid()
    }
    if (inherits(include, "formula") && length(include) == 2L) include <- names_in(include[[2L]])
    if (!is.character(include) || anyNA(include) || any(!nzchar(include))) invalid()
    unique(unname(include))
}

## A remote frame (xtx_frame_remote()) in the shape of design_matrices(). The
## frame is a list of class "xtx_remote_frame":
##   x         the remote design of the rows used;
##   response  a list with `kind` and `ncol`, and by kind: "numeric" and
##             "logical" (as 0/1): `y`, a column (`ncol` is above 1 when an
##             expression evaluated in R gave a matrix, `y` its first column);
##             "factor" (a character or factor column): `y`, its values as a
##             text column, which compares with a string, and `levels`, those
##             on the rows used; "matrix" (cbind() of `ncol` expressions):
##             `cols`, a list of its first two columns (cbind() of one
##             expression is that expression, but for a factor column, whose
##             codes are then the one column); "other" (a date, say) and
##             "none" (a one-sided formula): nothing;
##   weights   a column, or NULL;
##   offset    the sum of the offset() terms and of `offset`, a column, or NULL;
##   ncol      the numbers of columns of the weights and of the offset, above 1
##             when an expression evaluated in R gave a matrix;
##   types     the kind of each column of the data ("double", "integer",
##             "logical", "character", "factor" or "other");
##   terms, contrasts, xlevels    those of the formula and of the design;
##   na.action    "omit", "exclude", "fail" or "pass".
xtx_matrices_remote <- function(f) {
    r <- f$response
    D <- f$x
    ## (expressions evaluated in R that gave a matrix)
    n <- nrow(D)
    if (f$ncol[["weights"]] > 1L) {
        stop(sprintf("A design matrix can only be scaled by a number or a numeric vector of length %d (one value per row).", n),
             call. = FALSE)
    }
    if (f$ncol[["offset"]] > 1L) {
        stop(gettextf("number of offsets is %d, should equal %d (number of observations)",
                      f$ncol[["offset"]] * n, n), call. = FALSE)
    }
    y <- switch(
        r$kind,
        none = NULL,
        numeric = ,
        logical = if (r$ncol == 1L) r$y else stop("The response must be one column, or cbind() of two.", call. = FALSE),
        factor = r$y,
        matrix = switch(
            as.character(r$ncol),
            "1" = r$cols[[1L]],
            "2" = cbind(r$cols[[1L]], r$cols[[2L]]),
            stop("With remote data, a matrix response has two columns at most.", call. = FALSE)
        ),
        stop("The response must be numeric, logical or a factor.", call. = FALSE)
    )
    list(
        x = D,
        y = y,
        ylevels = r$levels,
        weights = f$weights,
        offset = f$offset,
        terms = f$terms,
        contrasts = f$contrasts,
        xlevels = f$xlevels,
        na.action = NULL
    )
}
