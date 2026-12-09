## with() and within() on designs: R expressions over the variables of a
## design, evaluated in memory, translated to SQL remotely.

#' Columns of a design from R expressions
#'
#' `with(D, expr)` evaluates an R expression over the variables of a design
#' and returns a *column*, one value per row of the design. In memory, it is
#' ordinary R: `expr` is evaluated with the variables of the model frame of
#' the design (the response and the variables of the formula, by their names
#' in the model frame: `` `log(z)` ``) in scope, then the environment where
#' `with()` is called, and the result is whatever R returns. A design in
#' memory keeps only the variables of its model frame: other columns of the
#' data are used from the calling environment (`d$id`). For a remote
#' design (see [design_remote]), the same expression becomes a lazy SQL
#' expression over the rows of the design, which nothing evaluates until
#' its values are asked for. So the same code runs on a data frame and on a
#' DuckDB table:
#'
#' ```
#' eta <- D %*% beta                    # a vector in memory, a column remotely
#' r   <- with(D, y - exp(eta))
#' with(D, ifelse(r > 0, r, 0))
#' as.vector(r)                         # the values, in R
#' ```
#'
#' `within(D, a <- value)` returns the design with new values of some of its
#' variables (see *Replacing variables*).
#'
#' @section Remote columns:
#' In the expression, the names of columns of the remote data are columns
#' over the rows of the design: numeric and logical columns as doubles
#' (logical as 0 and 1), text and factor columns as text, which compares
#' with strings (`firm == "a"`, `is.na(firm)`). Other names, such as `eta`
#' above, are looked up where `with()` is called: numbers, and columns of the
#' same design (products with it, results of earlier calls), which are
#' inlined. A column of the remote data takes precedence over an object of the
#' same name in the calling environment, as a column of a data frame does in
#' `with()`. A `DBI::SQL()` expression is taken as SQL over the columns of the
#' remote data.
#'
#' These have a SQL translation, with R's results and missing values:
#' arithmetic and comparisons (`+`, `-`, `*`, `/`, `^`, `==`, `<`, ...,
#' `&`, `|`, `!`), `is.na()`, `is.nan()`, `is.finite()`, `is.infinite()`,
#' the `Math` functions (`exp()`, `log()` (with a base: a number or a column),
#' `sqrt()`, `abs()`, `log1p()`, `expm1()`, `log2()`, `log10()`, `cos()`,
#' `sin()`, `tan()`, `floor()`, `ceiling()`, `sign()`, `trunc()`,
#' `round(x, digits)` (R's algorithm), `signif(x, digits)`, `gamma()`,
#' `lgamma()`), `ifelse()`, `pmin()`, `pmax()`, and `pnorm()`, `qnorm()`,
#' `dnorm()` and `pcauchy()` (with `mean`/`sd` or `location`/`scale`, and
#' `lower.tail`). `pmax()` of columns known never to be missing (variables
#' of the model, after `na.omit`, and numbers) is DuckDB's `greatest()`,
#' without the guards that give R's `NA` and `NaN` otherwise.
#'
#' An expression that has no translation (a function of yours, say) and that
#' uses only columns of the remote data is evaluated in R, batch by batch,
#' into a temporary table that the column then reads, with a message; one
#' that also uses columns from the calling environment is an error.
#'
#' The base generics then work on a remote column as on a vector:
#' arithmetic and the functions above build new columns lazily (no query);
#' `sum()`, `prod()`, `min()`, `max()`, `range()`, `any()`, `all()` and
#' `mean()` return numbers, one query whatever the number of arguments;
#' `as.vector()`, `as.matrix()` and `as.data.frame()` read the values (with
#' `keep`, columns of the remote data to read with them, such as a key);
#' `cbind()` binds columns of the same design side by side; `rowSums()`
#' sums them. [design_statistic()] gives the sums or means of several
#' columns, within groups and weighted, in one query.
#'
#' Columns of different designs do not combine (a subset `D[i, ]` is another
#' design). SQL `NULL` is `NA` and IEEE `NaN` is `NaN`, with R's rules.
#' Remote values are doubles: a comparison sums to a double, and
#' `as.vector()` returns it as 0 and 1. Sums over many rows can differ from
#' R's in the last bits. Remote rows have no order: `x[i]` with numbers is
#' refused, and `x[, j]` selects columns of a column with several.
#'
#' @section Replacing variables:
#' `within(D, a <- value)` (in memory only) evaluates the assignments with
#' the variables of the model frame in scope and returns the design with
#' the variables they change: the same rows, columns, contrasts and set-up,
#' and products equal to those of the design of the data with these values.
#' A value is one per row, or a single value for every row; a factor takes
#' a factor with the same levels, or the labels of levels. A variable of the
#' model frame can be assigned under its own name (`` `log(z)` <- ... ``). A
#' name that is not one, such as `a` in `y ~ splines::ns(a, 3) * f`, is an
#' input of the variables computed from it, which are computed again from
#' the new values with the parameters of the model frame (its `predvars`:
#' the knots of the spline fitted to the training data). The other variables
#' are shared, not copied, so designs of the same model at many values of a
#' few variables (counterfactual predictions over a grid, say) cost little
#' more than the products with them.
#'
#' @section Storing a column:
#' `with(D, expr, compute = TRUE)` computes a remote column once into a
#' temporary table and returns a column that reads it: later queries scan
#' the table instead of recomputing the expression and the products under
#' it. `compute = "preds"` stores it in a permanent table `preds` of the
#' connection instead (`CREATE TABLE ... AS`; an error if the table exists,
#' unless `overwrite = TRUE`), for use outside the package: the table holds
#' the rows of the design, each with the columns of the data, the values
#' (named `nm`) and internal columns of the
#' package (names starting with `__xtx_`), which can be ignored. Join on a
#' key column of the data to match the values with other data. Two columns
#' each stored separately do not combine (the database has no key to align
#' the rows of two tables): store one column made from both. In memory,
#' `compute` is ignored.
#'
#' @section Lifetime:
#' A remote column is valid while its connection is open: the temporary
#' tables it reads live in the session of that connection. To keep values
#' beyond the session, store them in a permanent table (`compute = "name"`)
#' or read them with `as.data.frame()`.
#'
#' @param data A design: a `design_matrix` or a remote design (`with()`); a
#'   `design_matrix` in memory (`within()`).
#' @param expr An R expression: for `with()`, the column to compute; for
#'   `within()`, assignments of new values to variables.
#' @param compute For a remote design: `FALSE` (default), a lazy column;
#'   `TRUE`, the column stored in a temporary table; a string, the name of a
#'   permanent table to store it in (see *Storing a column*).
#' @param overwrite With `compute` a table name: replace a table of that
#'   name if it exists.
#' @param x For the methods of columns, a column.
#' @param mode As in [as.vector()].
#' @param row.names,optional Not used.
#' @param keep For `as.data.frame()`: names of columns of the remote data to
#'   read with the values (for instance a key, to match the rows with other
#'   data).
#' @param nm Names of the value columns, one per column (default: `.fitted`
#'   for `D %*% b`, `.rowsum`, `.rowmean`, `.quad`, the column name for a
#'   column of the data, else `.value`): of the data frame for
#'   `as.data.frame()`, of the permanent table for `with()` with `compute` a
#'   table name.
#' @param i Not supported for a remote column (remote rows have no order).
#' @param j Indices (numeric or logical) of columns of `x`.
#' @param drop Not used.
#' @param na.rm For the `Summary` methods and `mean()`, drop `NA` and `NaN`
#'   values (as base R). For `rowSums()`, only the default.
#' @param trim Only `0` is supported for a remote column.
#' @param deparse.level Not used.
#' @param dims For `rowSums()`, only the default.
#' @param ... For `cbind()`, columns or numbers. Otherwise not used, or as
#'   in base R.
#' @return `with()`: in memory, the value of `expr`; remotely, a column (or a
#'   number, for an expression that uses no column). `within()`: a design
#'   with the rows and columns of `data`. `as.vector()`: a double vector
#'   (one column). `as.matrix()`: an `n x k` double matrix.
#'   `as.data.frame()`: a data frame. The `Summary` methods and `mean()`: a
#'   number, two for `range()`, a logical value for `any()` and `all()`.
#' @examples
#' d <- data.frame(y = rnorm(100), x = rnorm(100), f = gl(4, 25))
#' D <- design_matrix(y ~ x * f, d)
#' b <- solve(crossprod(D), crossprod(D, d$y))
#' eta <- D %*% b
#' r <- with(D, y - eta)
#' with(D, ifelse(abs(r) > 1, sign(r), r))[1:5]
#'
#' ## counterfactual designs
#' fit <- lm(y ~ splines::ns(x, 3) * f, data = d)
#' D <- design_matrix(fit)
#' D0 <- within(D, x <- 0)
#' all.equal(drop(D0 %*% coef(fit)), unname(predict(fit, transform(d, x = 0))))
#'
#' if (requireNamespace("duckdb", quietly = TRUE)) {
#'     con <- DBI::dbConnect(duckdb::duckdb())
#'     d$id <- seq_len(nrow(d))
#'     DBI::dbWriteTable(con, "d", d)
#'     R <- design_matrix(y ~ x * f, con, table = "d")
#'     eta <- R %*% b
#'     r <- with(R, y - eta)
#'     r
#'     sum(with(R, pmax(r, 0)))
#'     head(as.data.frame(r, keep = "id", nm = "resid"))
#'     DBI::dbDisconnect(con)
#' }
#' @name with.xtx_matrix
#' @aliases with.xtx_remote within.xtx_matrix
#' @export
with.xtx_matrix <- function(data, expr, compute = FALSE, overwrite = FALSE, ...) {
    xtx_with(data, substitute(expr), parent.frame())
}

#' @rdname with.xtx_matrix
#' @export
with.xtx_remote <- function(data, expr, compute = FALSE, overwrite = FALSE, nm = NULL, ...) {
    out <- xtx_with(data, substitute(expr), parent.frame())
    if (isFALSE(compute) || !xtx_is_column(out)) return(out)
    if (isTRUE(compute)) return(col_compute(out))
    checkmate::assert_string(compute, min.chars = 1L, .var.name = "compute")
    col_compute(out, name = compute, overwrite = overwrite, nm = nm)
}

xtx_with <- function(x, e, env) {
    if (inherits(x, "xtx_remote")) return(xtx_with_remote(x, e, env))
    vars <- (if (xtx_is_comb(x)) x$design else x)$vars
    if (!is.list(vars) || is.null(names(vars)))
        stop("This design has no variables (a design backed by a dense matrix): use the vectors themselves.",
             call. = FALSE)
    eval(e, as.list(vars), env)
}

## The functions of R that have no generic, for remote columns: each calls
## the base function unless an argument is a remote column.
xtx_with_functions <- function() {
    any_col <- function(...) any(vapply(list(...), xtx_is_column, NA))
    no_logp <- function(log.p, fun) {
        if (!isFALSE(log.p)) stop(sprintf("%s() of a remote column: only `log.p = FALSE`.", fun), call. = FALSE)
    }
    tail <- function(p, lower.tail) if (isTRUE(lower.tail)) p else 1 - p
    pext <- function(fun, two, fast) {
        force(fun); force(two); force(fast)
        function(..., na.rm = FALSE) {
            args <- list(...)
            if (!any(vapply(args, xtx_is_column, NA))) return(fun(..., na.rm = na.rm))
            if (!isFALSE(na.rm)) stop("pmin() and pmax() of remote columns: only `na.rm = FALSE`.", call. = FALSE)
            if (!length(args)) stop("No arguments.", call. = FALSE)
            Reduce(function(a, b) {
                nn <- all(xtx_operand_notnull(a)) && all(xtx_operand_notnull(b))
                if (nn && !is.null(fast)) fast(a, b) else two(a, b)
            }, args)
        }
    }
    list(
        ifelse = function(test, yes, no) {
            if (!any_col(test, yes, no)) return(base::ifelse(test, yes, no))
            col_ifelse(test, yes, no)
        },
        ## (greatest() is pmax wherever no input is NULL: it orders NaN
        ## above every number, as pmax gives NaN; least() skips NaN, so pmin
        ## keeps its guards)
        pmax = pext(base::pmax, xtx_c_pmax, xtx_fast_pmax),
        pmin = pext(base::pmin, xtx_c_pmin, NULL),
        pnorm = function(q, mean = 0, sd = 1, lower.tail = TRUE, log.p = FALSE) {
            if (!any_col(q, mean, sd)) return(stats::pnorm(q, mean, sd, lower.tail, log.p))
            no_logp(log.p, "pnorm")
            z <- if (identical(mean, 0) && identical(sd, 1)) q else (q - mean) / sd
            if (isTRUE(lower.tail)) xtx_c_pnorm(z) else xtx_c_pnorm(-z)
        },
        qnorm = function(p, mean = 0, sd = 1, lower.tail = TRUE, log.p = FALSE) {
            if (!any_col(p, mean, sd)) return(stats::qnorm(p, mean, sd, lower.tail, log.p))
            no_logp(log.p, "qnorm")
            z <- xtx_c_qnorm(tail(p, lower.tail))
            if (identical(mean, 0) && identical(sd, 1)) z else mean + sd * z
        },
        dnorm = function(x, mean = 0, sd = 1, log = FALSE) {
            if (!any_col(x, mean, sd)) return(stats::dnorm(x, mean, sd, log))
            if (!isFALSE(log)) stop("dnorm() of a remote column: only `log = FALSE`.", call. = FALSE)
            if (identical(mean, 0) && identical(sd, 1)) xtx_c_dnorm(x) else xtx_c_dnorm((x - mean) / sd) / sd
        },
        pcauchy = function(q, location = 0, scale = 1, lower.tail = TRUE, log.p = FALSE) {
            if (!any_col(q, location, scale)) return(stats::pcauchy(q, location, scale, lower.tail, log.p))
            no_logp(log.p, "pcauchy")
            z <- if (identical(location, 0) && identical(scale, 1)) q else (q - location) / scale
            if (isTRUE(lower.tail)) xtx_c_pcauchy(z) else xtx_c_pcauchy(-z)
        }
    )
}

xtx_with_remote <- function(x, e, env) {
    D <- xtx_remote_unscaled(x)
    types <- D$src$types
    used <- intersect(all.vars(e), names(types))
    ## (the variables of a design that drops the rows with missing values
    ## are never NULL: its filter keeps only the rows where they are present)
    present <- if (identical(D$na, "omit") || identical(D$na, "exclude")) names(D$vars) else character()
    cols <- lapply(used, function(nm) {
        if (!types[[nm]] %in% c("double", "integer", "logical")) return(xtx_column_label(xtx_c_key(D, nm, NULL), nm))
        col <- design_column(D, nm)
        if (nm %in% present) {
            u <- unclass(col)
            u$notnull <- TRUE
            col <- structure(u, class = class(col))
        }
        col
    })
    names(cols) <- used
    ev <- list2env(c(xtx_with_functions(), cols), parent = env)
    out <- tryCatch(eval(e, ev), error = function(err) err)
    if (!inherits(out, "error")) {
        if (inherits(out, "SQL")) return(design_column(D, out))
        return(out)
    }
    ## (no translation: evaluated in R into a table, when the expression
    ## reads only columns of the remote data; the column read from it
    ## combines with the other columns of the design)
    free <- setdiff(all.vars(e), used)
    from_env <- vapply(free, function(nm) {
        v <- tryCatch(get(nm, envir = env), error = function(err) NULL)
        xtx_is_column(v) || inherits(v, c("xtx_matrix", "xtx_remote"))
    }, NA)
    if (any(from_env) || !length(used)) stop(out)
    message(sprintf("Evaluated in R: `%s` (no SQL translation: %s).",
                    paste(deparse(e, width.cutoff = 500L), collapse = " "), conditionMessage(out)))
    r <- xtx_p_resolve(D, list(value = e), env)
    r$cols$value
}

#' @rdname with.xtx_matrix
#' @export
within.xtx_matrix <- function(data, expr, ...) {
    x <- data
    if (xtx_is_comb(x) || identical(x$path, "dense") || !is.list(x$vars) || is.null(names(x$vars)))
        stop("`within()` needs a design in memory from design_matrix() (not a dense design nor a combination of designs).",
             call. = FALSE)
    env <- parent.frame()
    vars <- x$vars
    ev <- list2env(as.list(vars), parent = env)
    eval(substitute(expr), ev)
    now <- as.list(ev, all.names = TRUE)
    changed <- names(now)[vapply(names(now), function(nm) !identical(now[[nm]], vars[[nm]]), NA)]
    if (!length(changed)) return(x)
    tt <- xtx_design_terms(x)
    vlist <- as.list(attr(tt, "variables"))[-1L]
    pv <- attr(tt, "predvars")
    pv <- if (is.null(pv)) vlist else as.list(pv)[-1L]
    vnames <- vapply(vlist, function(v) paste(deparse(v, width.cutoff = 500L), collapse = " "), "")
    values <- list()
    inputs <- setdiff(changed, names(vars))
    for (nm in names(vars)) {
        if (nm %in% changed) {
            values[[nm]] <- xtx_within_value(vars[[nm]], now[[nm]], nm)
            next
        }
        k <- match(nm, vnames)
        if (is.na(k) || !length(intersect(all.vars(pv[[k]]), inputs))) next
        ## (computed again from the new inputs, with the parameters of the
        ## model frame; the other inputs are variables of the model frame)
        values[[nm]] <- xtx_within_value(vars[[nm]], eval(pv[[k]], now[union(inputs, intersect(names(now), names(vars)))],
                                                         environment(tt) %||% env), nm)
    }
    unused <- setdiff(inputs, unlist(lapply(pv, all.vars)))
    if (length(unused))
        stop(sprintf("Not a variable of the design, nor an input of one: %s (its variables: %s).",
                     paste0("`", unused, "`", collapse = ", "), paste0("`", names(vars), "`", collapse = ", ")),
             call. = FALSE)
    design_replace(x, values)
}

## A new value of a variable as design_replace() takes it: a factor gets
## the labels of its levels as a factor with the same levels and class.
xtx_within_value <- function(old, new, nm) {
    if (is.factor(old) && !is.factor(new) && (is.character(new) || is.logical(new) || is.numeric(new))) {
        f <- factor(as.character(new), levels = levels(old))
        if (anyNA(f) && !anyNA(new))
            stop(sprintf("`%s`: not a level of the factor.", nm), call. = FALSE)
        attributes(f) <- c(attributes(f)[c("levels")], list(class = class(old)))
        if (!is.null(attr(old, "contrasts"))) attr(f, "contrasts") <- attr(old, "contrasts")
        return(f)
    }
    new
}
