## with() and within() on designs: R expressions over the variables of a
## design, evaluated in memory, translated to SQL remotely.

#' @rdname design_methods
#' @export
with.xtx_matrix <- function(data, expr, compute = FALSE, overwrite = FALSE, ...) {
    xtx_with(data, substitute(expr), parent.frame())
}

#' @rdname design_methods
#' @export
with.xtx_remote <- function(data, expr, compute = FALSE, overwrite = FALSE, nm = NULL, ..., project = FALSE) {
    checkmate::assert_flag(project)
    if (project && !isFALSE(compute)) {
        stop("Choose either project or compute.", call. = FALSE)
    }
    out <- xtx_with(data, substitute(expr), parent.frame())
    if (project) return(xtx_c_freeze(out, barrier = TRUE))
    if (isFALSE(compute) || !xtx_is_column(out)) {
        return(out)
    }
    if (isTRUE(compute)) {
        return(col_compute(out))
    }
    checkmate::assert_string(compute, min.chars = 1L, .var.name = "compute")
    col_compute(out, name = compute, overwrite = overwrite, nm = nm)
}

xtx_with <- function(x, e, env) {
    if (inherits(x, "xtx_remote")) {
        return(xtx_with_remote(x, e, env))
    }
    vars <- (if (xtx_is_comb(x)) x$design else x)$vars
    if (!is.list(vars) || is.null(names(vars))) {
        stop(
            "This design has no variables (a design backed by a dense matrix): use the vectors themselves.",
            call. = FALSE
        )
    }
    eval(e, as.list(vars), env)
}

## The functions of R that have no generic, for remote columns: each calls
## the base function unless an argument is a remote column.
xtx_with_functions <- function() {
    any_col <- function(...) any(vapply(list(...), xtx_is_column, NA))
    no_logp <- function(log.p, fun) {
        if (!isFALSE(log.p)) stop(sprintf("%s() of a remote column: only `log.p = FALSE`.", fun), call. = FALSE)
    }
    ## (a finite location and a positive finite scale, both numbers: the
    ## macros alone, on (x - location) / scale; otherwise case(Q, M, S, Z),
    ## the SQL of the cases that R treats apart, from the operands as
    ## doubles and Z = (Q - M) / S: a scale that is a column, zero,
    ## negative, infinite or missing, a location that is a column or not
    ## finite)
    plain <- function(m, s) {
        !xtx_is_column(m) &&
            !xtx_is_column(s) &&
            length(m) == 1L &&
            length(s) == 1L &&
            is.finite(m) &&
            is.finite(s) &&
            s > 0
    }
    cases <- function(x, m, s, case) {
        f <- xtx_column_frame(x, m, s)
        xtx_sql_macros(f)
        d <- function(v) sprintf("CAST(%s AS DOUBLE)", xtx_column_arith(v))
        xtx_column(
            f,
            xtx_sql_once(function(Q, M, S) case(Q, M, S, sprintf("((%s - %s) / %s)", Q, M, S)), d(x), d(m), d(s))
        )
    }
    nan <- "CAST('NaN' AS DOUBLE)"
    pext <- function(fun, two, fast) {
        force(fun)
        force(two)
        force(fast)
        function(..., na.rm = FALSE) {
            args <- list(...)
            if (!any(vapply(args, xtx_is_column, NA))) {
                return(fun(..., na.rm = na.rm))
            }
            if (!isFALSE(na.rm)) {
                stop("pmin() and pmax() of remote columns: only `na.rm = FALSE`.", call. = FALSE)
            }
            if (!length(args)) {
                stop("No arguments.", call. = FALSE)
            }
            Reduce(
                function(a, b) {
                    nn <- all(xtx_operand_notnull(a)) && all(xtx_operand_notnull(b))
                    if (nn && !is.null(fast)) fast(a, b) else two(a, b)
                },
                args
            )
        }
    }
    ## Functions with no SQL translation. Without a method, some would take
    ## the column for the list that it is, and return numbers.
    none <- c(
        "nchar", "nzchar", "duplicated", "unique", "format", "as.numeric", "as.double", "as.integer", "as.character",
        "as.logical", "median", "quantile", "sd", "var", "cor"
    )
    none <- lapply(stats::setNames(none, none), function(name) {
        f <- get(name, asNamespace("stats"))
        function(...) {
            if (any_col(...)) stop(sprintf("%s() has no SQL translation", name), call. = FALSE)
            f(...)
        }
    })
    c(none, list(
        ifelse = function(test, yes, no) {
            if (!any_col(test, yes, no)) {
                return(base::ifelse(test, yes, no))
            }
            col_ifelse(test, yes, no)
        },
        ## (greatest() is pmax wherever no input is NULL: it orders NaN
        ## above every number, as pmax gives NaN; least() skips NaN, so pmin
        ## keeps its guards)
        pmax = pext(base::pmax, xtx_c_pmax, xtx_fast_pmax),
        pmin = pext(base::pmin, xtx_c_pmin, NULL),
        pnorm = function(q, mean = 0, sd = 1, lower.tail = TRUE, log.p = FALSE) {
            if (!any_col(q, mean, sd)) {
                return(stats::pnorm(q, mean, sd, lower.tail, log.p))
            }
            no_logp(log.p, "pnorm")
            lo <- isTRUE(lower.tail)
            if (plain(mean, sd)) {
                z <- if (identical(mean, 0) && identical(sd, 1)) q else (q - mean) / sd
                return(if (lo) xtx_c_pnorm(z) else xtx_c_pnorm(-z))
            }
            ## (pnorm.c: NaN for a negative scale and for x = mean infinite;
            ## a point mass at a zero scale and where Z is not finite)
            cases(q, mean, sd, function(Q, M, S, Z) {
                sprintf(
                    paste(
                        "CASE WHEN %s > 0 AND isfinite(%s) THEN xtx_pnorm(%s%s)",
                        "WHEN %s < 0 OR isnan(%s) OR isnan(%s - %s) THEN %s * %s WHEN %s IS NULL THEN NULL",
                        "WHEN %s < %s THEN %s ELSE %s END"
                    ),
                    S,
                    Z,
                    if (lo) "" else "-",
                    Z,
                    S,
                    S,
                    Q,
                    M,
                    Z,
                    nan,
                    Z,
                    Q,
                    M,
                    if (lo) "0.0" else "1.0",
                    if (lo) "1.0" else "0.0"
                )
            })
        },
        qnorm = function(p, mean = 0, sd = 1, lower.tail = TRUE, log.p = FALSE) {
            if (!any_col(p, mean, sd)) {
                return(stats::qnorm(p, mean, sd, lower.tail, log.p))
            }
            no_logp(log.p, "qnorm")
            ## (the upper tail by symmetry, exact in the tails, where 1 - p
            ## would lose p)
            z <- if (isTRUE(lower.tail)) xtx_c_qnorm(p) else -xtx_c_qnorm(p)
            if (plain(mean, sd)) {
                return(if (identical(mean, 0) && identical(sd, 1)) z else mean + sd * z)
            }
            ## (qnorm.c: -Inf/Inf at p = 0 or 1 before the scale, NaN for a
            ## negative scale, the mean at a zero scale)
            cases(z, mean, sd, function(Z, M, S, Zs) {
                sprintf(
                    paste(
                        "CASE WHEN %s > 0 AND isfinite(%s) THEN %s + %s * %s WHEN (%s + %s + %s) IS NULL THEN NULL",
                        "WHEN isnan(%s) OR isnan(%s) OR isnan(%s) OR (%s < 0 AND isfinite(%s)) THEN %s",
                        "WHEN isinf(%s) THEN %s ELSE %s END"
                    ),
                    S,
                    Z,
                    M,
                    S,
                    Z,
                    Z,
                    M,
                    S,
                    Z,
                    M,
                    S,
                    S,
                    Z,
                    nan,
                    Z,
                    Z,
                    M
                )
            })
        },
        dnorm = function(x, mean = 0, sd = 1, log = FALSE) {
            if (!any_col(x, mean, sd)) {
                return(stats::dnorm(x, mean, sd, log))
            }
            if (!isFALSE(log)) {
                stop("dnorm() of a remote column: only `log = FALSE`.", call. = FALSE)
            }
            if (plain(mean, sd)) {
                return(
                    if (identical(mean, 0) && identical(sd, 1)) xtx_c_dnorm(x) else xtx_c_dnorm((x - mean) / sd) / sd
                )
            }
            ## (dnorm.c: NaN for a negative scale, 0 for an infinite one, NaN
            ## for x = mean infinite, Inf at x = mean for a zero scale)
            cases(x, mean, sd, function(Q, M, S, Z) {
                sprintf(
                    paste(
                        "CASE WHEN %s > 0 AND isfinite(%s) THEN xtx_dnorm(%s) / %s",
                        "WHEN %s < 0 OR isnan(%s) OR isnan(%s) OR isnan(%s) THEN %s * %s WHEN %s IS NULL THEN NULL",
                        "WHEN isinf(%s) THEN 0.0 WHEN isnan(%s - %s) THEN %s",
                        "WHEN %s = 0 AND %s = %s THEN CAST('Infinity' AS DOUBLE) ELSE 0.0 END"
                    ),
                    S,
                    Z,
                    Z,
                    S,
                    S,
                    S,
                    Q,
                    M,
                    Z,
                    nan,
                    Z,
                    S,
                    Q,
                    M,
                    nan,
                    S,
                    Q,
                    M
                )
            })
        },
        plogis = xtx_plogis,
        `%in%` = function(x, table) {
            if (!any_col(x, table)) {
                return(base::`%in%`(x, table))
            }
            type <- if (xtx_is_column(x) && !xtx_is_column(table) && xtx_ncols(x) == 1L) xtx_column_type(x) else "other"
            text <- type %in% c("character", "factor")
            if (type == "other" || is.object(table) || !(if (text) is.character(table) else is.numeric(table))) {
                stop("%in% of a remote column needs values of its type", call. = FALSE)
            }
            fr <- unclass(x)$frame
            vals <- table[!is.na(table) | is.nan(table)]
            vals <- if (text) xtx_db_string(xtx_con(fr), vals) else if (length(vals)) xtx_sql_double(vals)
            missing <- length(vals) < length(table)
            sql <- xtx_sql_text(fr, "condition", "%in%", xtx_column_arith(x), FALSE, paste(vals, collapse = ", "), missing, FALSE)
            xtx_column(fr, sql, notnull = TRUE, lgl = TRUE)
        },
        pcauchy = function(q, location = 0, scale = 1, lower.tail = TRUE, log.p = FALSE) {
            if (!any_col(q, location, scale)) {
                return(stats::pcauchy(q, location, scale, lower.tail, log.p))
            }
            no_logp(log.p, "pcauchy")
            lo <- isTRUE(lower.tail)
            if (plain(location, scale)) {
                z <- if (identical(location, 0) && identical(scale, 1)) q else (q - location) / scale
                return(if (lo) xtx_c_pcauchy(z) else xtx_c_pcauchy(-z))
            }
            ## (pcauchy.c: NaN for a zero or negative scale; the macro gives
            ## NaN for a NaN scale, which DuckDB orders above 0)
            cases(q, location, scale, function(Q, M, S, Z) {
                sprintf(
                    "CASE WHEN %s > 0 THEN xtx_pcauchy(%s%s) ELSE %s * %s END",
                    S,
                    if (lo) "" else "-",
                    Z,
                    Z,
                    nan
                )
            })
        }
    ))
}

xtx_with_remote <- function(x, e, env) {
    D <- xtx_remote_unscaled(x)
    types <- D$src$types
    used <- intersect(all.vars(e), names(types))
    ## (the variables of a design that drops the rows with missing values
    ## are never NULL: its filter keeps only the rows where they are present)
    schema <- xtx_pending_schema(D) %||% D
    present <- if (identical(D$na, "omit") || identical(D$na, "exclude")) names(schema$vars) else character()
    cols <- lapply(used, function(nm) {
        if (!types[[nm]] %in% c("double", "integer", "logical")) {
            return(xtx_column_label(xtx_c_key(D, nm, NULL), nm))
        }
        col <- design_column(D, nm)
        if (nm %in% present) {
            u <- unclass(col)
            u$notnull <- TRUE
            col <- structure(u, class = class(col))
        }
        col
    })
    names(cols) <- used
    ## (a function of the caller with one of these names is the caller's)
    fns <- xtx_with_functions()
    ns <- asNamespace("stats")
    fns <- fns[vapply(names(fns), function(f) identical(get0(f, env, mode = "function"), get(f, ns)), NA)]
    ev <- list2env(c(fns, cols), parent = env)
    ## (warnings of an attempt that fails say nothing about the result)
    warned <- list()
    out <- tryCatch(
        withCallingHandlers(eval(e, ev), warning = function(w) {
            warned <<- c(warned, list(w))
            invokeRestart("muffleWarning")
        }),
        error = function(err) err
    )
    if (!inherits(out, "error")) {
        for (w in warned) warning(w)
        if (inherits(out, "SQL")) {
            return(design_column(D, out))
        }
        return(out)
    }
    ## (no translation: evaluated in R into a table, when the expression
    ## reads only columns of the remote data; the column read from it
    ## combines with the other columns of the design)
    free <- setdiff(all.vars(e), used)
    from_env <- vapply(
        free,
        function(nm) {
            v <- tryCatch(get(nm, envir = env), error = function(err) NULL)
            xtx_is_column(v) || inherits(v, c("xtx_matrix", "xtx_remote"))
        },
        NA
    )
    if (any(from_env) || !length(used)) {
        stop(out)
    }
    ## (a comparison of dates has no method for a column)
    condition <- xtx_sql_bool(e, types, xtx_con(D), env)$sql
    if (!is.null(condition)) return(xtx_column(D, condition, lgl = TRUE))
    message(sprintf(
        "Evaluated in R: `%s` (no SQL translation: %s).",
        paste(deparse(e, width.cutoff = 500L), collapse = " "),
        conditionMessage(out)
    ))
    ## (one value, as median(x): that value, as in memory)
    tryCatch(xtx_p_resolve(D, list(value = e), env, logical = NA)$cols$value, xtx_scalar = function(s) s$value)
}

#' @rdname design_methods
#' @export
within.xtx_matrix <- function(data, expr, ...) {
    x <- data
    if (xtx_is_comb(x) || identical(x$path, "dense") || !is.list(x$vars) || is.null(names(x$vars))) {
        stop(
            "`within()` needs a design in memory from design_matrix() (not a dense design nor a combination of designs).",
            call. = FALSE
        )
    }
    env <- parent.frame()
    vars <- x$vars
    e <- substitute(expr)
    ## (each variable an active binding that records the assignments to it
    ## as they are evaluated: assign(), `<-` in a branch taken, in a
    ## function called, ...)
    ev <- new.env(parent = env)
    assigned <- character()
    for (nm in names(vars)) {
        local({
            nm <- nm
            val <- vars[[nm]]
            makeActiveBinding(
                nm,
                function(v) {
                    if (missing(v)) {
                        return(val)
                    }
                    assigned <<- union(assigned, nm)
                    val <<- v
                },
                ev
            )
        })
    }
    eval(e, ev)
    now <- as.list(ev, all.names = TRUE)
    changed <- names(now)[vapply(names(now), function(nm) !identical(now[[nm]], vars[[nm]]), NA)]
    if (!length(changed)) {
        return(x)
    }
    ## (the variables assigned keep their values, even if one of their
    ## inputs changed too)
    kept <- intersect(union(changed, assigned), names(vars))
    ## (the terms of the plan have the predvars that fix the parameters of
    ## the transformations to the training data, as design_matrix(x, data))
    tt <- tryCatch(xtx_plan_for_design(x)$terms, error = function(err) xtx_design_terms(x))
    vlist <- as.list(attr(tt, "variables"))[-1L]
    pv <- attr(tt, "predvars")
    pv <- if (is.null(pv)) vlist else as.list(pv)[-1L]
    vnames <- vapply(vlist, function(v) paste(deparse(v, width.cutoff = 500L), collapse = " "), "")
    tenv <- environment(tt) %||% env
    values <- list()
    ## (every name assigned is an input of the variables computed from it,
    ## a variable of the model frame too: `x` in ~ x + I(x^2); a single
    ## value (row) is one for every row, as in the data it stands for)
    ## A matrix (a variable, or a column of the data recorded by
    ## design_matrix()) keeps its columns: a single value, or one row as a
    ## vector, is one for every row.
    ## The values get their n rows only where `data` is read below: for a
    ## matrix, and when a variable is computed again.
    data <- now[union(changed, intersect(names(now), names(vars)))]
    redo <- pv[vnames %in% setdiff(names(vars), kept)]
    redo <- any(vapply(redo, function(v) any(all.vars(v) %in% changed), NA))
    for (nm in changed) {
        if (!redo && !is.matrix(vars[[nm]])) {
            next
        }
        rec <- x$data_inputs[[nm]]
        shape <- if (is.matrix(vars[[nm]])) {
            list(ncol = ncol(vars[[nm]]), colnames = colnames(vars[[nm]]))
        } else if (is.list(rec)) {
            rec
        }
        if (!is.null(shape)) {
            data[[nm]] <- xtx_within_rows(data[[nm]], x$n, shape$ncol, shape$colnames)
        } else {
            data[[nm]] <- xtx_within_rows(data[[nm]], x$n)
        }
    }
    again <- function(nm, msg) {
        stop(
            sprintf(
                "`%s` cannot be computed again from the new values (%s): assign it, or all of its inputs.",
                nm,
                msg
            ),
            call. = FALSE
        )
    }
    for (nm in names(vars)) {
        if (nm %in% kept) {
            values[[nm]] <- xtx_within_value(vars[[nm]], if (is.matrix(vars[[nm]])) data[[nm]] else now[[nm]], nm)
            next
        }
        k <- match(nm, vnames)
        if (is.na(k)) {
            next
        }
        inp <- all.vars(pv[[k]])
        if (!length(intersect(inp, changed))) {
            next
        }
        ## (an input that is not a variable of the model frame nor assigned
        ## is read from the environment of the formula: a constant, such as
        ## c0 in I(x - c0), or a column of the training data, w in I(x * w),
        ## that a variable of the same name there would silently replace.
        ## When the other inputs are variables of the model frame, the term
        ## must give its stored values from them: the same evaluation of the
        ## same values, so equal up to rounding, while a stand-in for a column
        ## differs by far more than the tolerance)
        free <- setdiff(inp, names(data))
        ## (a column of the training data that design_matrix() recorded is
        ## never read from the environment: its stored values may match a
        ## stand-in there by coincidence, as with x all 0 in I(x * w))
        col <- intersect(free, names(x$data_inputs))
        if (length(col)) {
            again(
                nm,
                sprintf(
                    "%s: a column of the data, not a variable of the model frame",
                    paste0("`", col, "`", collapse = ", ")
                )
            )
        }
        if (length(free) && all(intersect(inp, changed) %in% names(vars))) {
            v0 <- tryCatch(eval(pv[[k]], as.list(vars), tenv), error = function(err) again(nm, conditionMessage(err)))
            if (!xtx_within_same(vars[[nm]], v0)) {
                again(nm, sprintf("%s did not give its values in the design", paste0("`", free, "`", collapse = ", ")))
            }
        }
        ## (computed again from the new inputs, with the parameters of the
        ## model frame; the other inputs are variables of the model frame)
        v <- tryCatch(eval(pv[[k]], data, tenv), error = function(err) again(nm, conditionMessage(err)))
        values[[nm]] <- xtx_within_value(vars[[nm]], v, nm)
    }
    unused <- setdiff(changed, c(names(vars), unlist(lapply(pv, all.vars))))
    if (length(unused)) {
        stop(
            sprintf(
                "Not a variable of the design, nor an input of one: %s (its variables: %s).",
                paste0("`", unused, "`", collapse = ", "),
                paste0("`", names(vars), "`", collapse = ", ")
            ),
            call. = FALSE
        )
    }
    design_replace(x, values)
}

## A value assigned in within(), with one value (row) for each of the n rows
## of the design when it is a single value (row) for all of them; for a
## matrix of k columns (k not NA), a single value or a vector of k values
## is that row in every row.
xtx_within_rows <- function(v, n, k = NA_integer_, cn = NULL) {
    if (!is.na(k) && is.null(dim(v)) && is.atomic(v) && length(v) %in% c(1L, k)) {
        v <- matrix(v, n, k, byrow = TRUE)
        if (length(cn) == k) {
            colnames(v) <- cn
        }
        return(v)
    }
    if (n <= 1L) {
        return(v)
    }
    if (is.matrix(v) && nrow(v) == 1L) {
        return(v[rep.int(1L, n), , drop = FALSE])
    }
    if (is.null(dim(v)) && length(v) == 1L && (is.atomic(v) || is.factor(v))) {
        return(v[rep.int(1L, n)])
    }
    v
}

## Does a variable computed again from the values of the model frame give
## the values it has in the design?
xtx_within_same <- function(old, new) {
    if (is.factor(old)) {
        return(identical(as.character(old), as.character(new)))
    }
    if (!is.numeric(new) && !is.logical(new)) {
        return(FALSE)
    }
    if (length(new) != length(old)) {
        return(FALSE)
    }
    isTRUE(all.equal(as.double(old), as.double(new), tolerance = 1e-10))
}

## A new value of a variable as design_replace() takes it: a factor gets
## the labels of its levels as a factor with the same levels and class.
xtx_within_value <- function(old, new, nm) {
    ## (a factor computed again, factor(x) say, has the levels of the new
    ## values: those of the model frame are kept)
    relabel <- !is.factor(new) || !identical(levels(new), levels(old)) || !identical(class(new), class(old))
    if (is.factor(old) && relabel && (is.factor(new) || is.character(new) || is.logical(new) || is.numeric(new))) {
        f <- factor(as.character(new), levels = levels(old))
        if (any(is.na(f) & !is.na(new))) {
            stop(sprintf("`%s`: not a level of the factor.", nm), call. = FALSE)
        }
        attributes(f) <- c(attributes(f)[c("levels")], list(class = class(old)))
        if (!is.null(attr(old, "contrasts"))) {
            attr(f, "contrasts") <- attr(old, "contrasts")
        }
        return(f)
    }
    new
}
