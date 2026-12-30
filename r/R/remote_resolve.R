## The remote frame of a model: a formula and remote data (see remote.R)
## with weights, an offset and a subset, turned into the remote design of
## the rows used, the response and the arguments as columns over them (in
## SQL, or evaluated in R, batch by batch, into a temporary table):
## xtx_frame_remote(), the remote path of design_matrices().

## The arguments of remote data that design_matrix() takes.
xtx_remote_keys <- c("table", "engine", "chunk_size")

## The remote path of design_matrices() (its arguments, documented there).
## `weights`, `offset` and `subset` are taken unevaluated; the other
## arguments in `...` are bare names of columns that must be present on the
## rows used. `.caller`: the frame design_matrices() was called from, where R
## expressions are evaluated when the formula has no environment.
## The steps, in order (the errors of each are those of lm() and glm() on a
## data frame where they have one): `na.action`; unknown arguments; the
## source (one query for its columns); the response of the formula, by the
## type of its columns (xtx_response_spec()); the types of the columns
## given as weights and offset (xtx_frame_arg_types()); the design and the
## columns (xtx_remote_frame()); the response over the rows used
## (xtx_response_result()).
xtx_frame_remote <- function(
    formula,
    data,
    ...,
    subset,
    weights,
    na.action,
    offset,
    contrasts = NULL,
    table = NULL,
    engine = NULL,
    chunk_size = NULL,
    .caller = parent.frame()
) {
    na <- if (missing(na.action)) "omit" else xtx_frame_na_kind(na.action)
    extra <- eval(substitute(alist(...)))
    ## (other arguments: unnamed bare names of columns that must be present;
    ## a named one is a misspelt argument, such as `weight = w`)
    nm <- names(extra) %||% rep("", length(extra))
    bad <- !vapply(extra, is.name, NA) | nzchar(nm)
    if (any(bad)) {
        nm <- ifelse(nzchar(nm), nm, vapply(extra, deparse2, ""))
        stop("Unknown arguments: ", paste(nm[bad], collapse = ", "), call. = FALSE)
    }
    xtx_need_duckdb()
    src <- xtx_source(data, table)
    ## (R expressions are evaluated in the formula's environment, as
    ## model.frame() evaluates them in memory)
    env <- environment(formula) %||% .caller
    tt <- stats::terms(formula, data = src$proto)
    resp <- attr(tt, "response")
    spec <- if (resp > 0L) {
        xtx_response_spec(attr(tt, "variables")[[resp + 1L]], src$types, src$holder$con, env)
    } else {
        list(kind = "none", ncol = 0L, args = list(), present = character())
    }
    args <- list(
        weights = if (!missing(weights)) substitute(weights),
        offset = if (!missing(offset)) substitute(offset),
        subset = if (!missing(subset)) substitute(subset)
    )
    tv <- xtx_terms_vars(tt)
    xtx_frame_arg_types(
        src$types,
        args$weights,
        args$offset,
        lapply(attr(tt, "offset"), function(k) tv$exprs[[k]][[2L]])
    )
    dots <- Filter(Negate(is.null), list(table = table, engine = engine, chunk_size = chunk_size))
    f <- xtx_remote_frame(
        formula,
        src,
        c(spec$args, args),
        env,
        dots,
        contrasts,
        logical = "subset",
        present = unique(c(vapply(extra, as.character, ""), spec$present)),
        na = na
    )
    D <- f$x
    structure(
        list(
            x = D,
            response = xtx_response_result(D, spec, f$cols, f$yk),
            weights = f$cols$weights,
            offset = f$off,
            ncol = c(weights = f$wk, offset = f$offk),
            types = src$types,
            terms = tt,
            contrasts = D$plan$contrasts,
            xlevels = D$plan$xlevels,
            na.action = na
        ),
        class = "xtx_remote_frame"
    )
}

#' @export
print.xtx_remote_frame <- function(x, ...) {
    d <- dim(x$x)
    cat(sprintf("<remote model frame: %s rows, design of %d columns>\n", xtx_fmt_count(d[1L]), d[2L]))
    r <- x$response
    cat(
        "response:",
        switch(
            r$kind,
            none = "none",
            matrix = sprintf("matrix of %d columns", r$ncol),
            factor = sprintf("factor with %d levels", length(r$levels)),
            r$kind
        ),
        "\n"
    )
    given <- c(weights = !is.null(x$weights), offset = !is.null(x$offset))
    if (any(given)) {
        cat("with:", paste(names(given)[given], collapse = ", "), "\n")
    }
    invisible(x)
}

## na.action of a remote frame as one of "omit", "exclude", "fail", "pass":
## the functions of stats, or their names.
xtx_frame_na_kind <- function(na.action) {
    if (is.null(na.action)) {
        return("omit")
    }
    for (nm in c("omit", "exclude", "fail", "pass")) {
        f <- get(paste0("na.", nm), envir = asNamespace("stats"))
        if (identical(na.action, f) || identical(na.action, paste0("na.", nm))) return(nm)
    }
    stop("`na.action` must be na.omit, na.exclude, na.fail, na.pass.", call. = FALSE)
}

## The left-hand side `lhs` of a formula on remote data, by the types of
## the columns it names, as model.frame() returns a response of any type:
## list(kind, ncol, args, present).
##   kind "numeric": an expression (a numeric column, or any expression
##     over the columns), resolved as argument `y`;
##   kind "logical": a logical column, as 0/1 (`y`);
##   kind "factor": a character or factor column, which no SQL makes
##     numeric: it only selects the rows where it is present (`present`);
##   kind "other": a column of another type (a date, say), likewise;
##   kind "matrix": cbind() of `ncol` expressions; the first two are
##     resolved as arguments `a` and `b`, and the columns named beyond
##     them only select rows. cbind() of one expression is that expression,
##     as a one-column matrix is its column in memory (but cbind() of a
##     factor gives its codes there: it stays a matrix of one column, the
##     call itself resolved as `a`, which R evaluates).
xtx_response_spec <- function(lhs, types, con, env = NULL) {
    col <- function(e) if (is.name(e) && as.character(e) %in% names(types)) as.character(e)
    ty <- function(e) if (is.null(col(e))) "" else types[[col(e)]]
    if (is.call(lhs) && identical(lhs[[1L]], as.name("cbind")) && xtx_base_call("cbind", env)) {
        es <- unname(as.list(lhs)[-1L])
        k <- length(es)
        if (k == 1L && ty(es[[1L]]) != "factor") {
            return(xtx_response_spec(es[[1L]], types, con, env))
        }
        if (k == 1L) {
            return(list(kind = "matrix", ncol = 1L, args = list(a = lhs), present = col(es[[1L]])))
        }
        return(list(
            kind = "matrix",
            ncol = k,
            args = if (k >= 2L) list(a = es[[1L]], b = es[[2L]]) else list(),
            present = as.character(unlist(lapply(if (k >= 2L) es[-(1:2)] else es, col)))
        ))
    }
    ## (factor(x), as.factor(x), as.character(x) of a text, ENUM or integer
    ## column: the factor of the column, xtx_factor_call())
    fc <- xtx_factor_call(lhs, types, env)
    if (!is.null(fc)) {
        return(list(kind = "factor", ncol = 1L, args = list(), present = fc$col, text = fc$text))
    }
    t <- ty(lhs)
    if (t %in% c("character", "factor", "other")) {
        return(list(kind = if (t == "other") "other" else "factor", ncol = 1L, args = list(), present = col(lhs)))
    }
    if (t == "logical") {
        y <- DBI::SQL(xtx_sql_number(col(lhs)))
        return(list(kind = "logical", ncol = 1L, args = list(y = y), present = character()))
    }
    list(kind = "numeric", ncol = 1L, args = list(y = lhs), present = character())
}

## The response of a remote frame over the rows of design D, from its
## description (xtx_response_spec()) and the columns resolved for it
## (`cols`: y, or a and b): list(kind, ncol) with
##   numeric, logical: `y`, a column; `ncol` is more than 1 when the
##     expression, evaluated in R, gave a matrix (`yk` columns; `y` is then
##     its first column);
##   factor: `y`, the values as a text column (which compares with a
##     string: y == "a"), and `levels`, those of the rows of D (in the
##     order of the levels of a factor column; sorted for a character
##     column): one query;
##   matrix: `cols`, the columns resolved (the first two, when `ncol` is at
##     least 2; the codes of cbind() of one factor column);
##   other, none: nothing.
xtx_response_result <- function(D, spec, cols, yk) {
    out <- list(kind = spec$kind, ncol = spec$ncol)
    if (spec$kind %in% c("numeric", "logical")) {
        out$y <- cols$y
        out$ncol <- yk
    } else if (spec$kind == "matrix") {
        out$cols <- unname(Filter(Negate(is.null), cols[c("a", "b")]))
    } else if (spec$kind == "factor") {
        col <- spec$present
        vals <- xtx_query(D, xtx_sql_distinct(D, D$src$select, D$filter, col, alias = "v"))$v
        proto <- D$src$proto[[col]]
        f <- if (is.factor(proto) && !isTRUE(spec$text)) {
            factor(as.character(vals), levels = levels(proto))
        } else {
            factor(if (isTRUE(spec$text)) as.character(vals) else vals)
        }
        out$levels <- levels(droplevels(f))
        out$y <- xtx_column(D, xtx_sql_fn("text", xtx_sql_fn("column", col)), type = "character")
    }
    out
}

## The types of the columns that a model on remote data takes as its
## `weights` and `offset` (and the expressions of its offset() terms,
## `offt`), checked before their SQL translation, with the errors of lm()
## and glm() on a data frame, in their order: the weights, then the offset
## (model.offset()). Only bare names of columns are checked here (an
## expression over a column of the wrong type fails when evaluated, as in
## memory).
xtx_frame_arg_types <- function(types, weights, offset, offt) {
    ty <- function(e) if (is.name(e) && as.character(e) %in% names(types)) types[[as.character(e)]] else NA_character_
    wt <- ty(weights)
    if (!is.na(wt) && !wt %in% c("double", "integer")) {
        stop("'weights' must be a numeric vector", call. = FALSE)
    }
    omsg <- xtx_offset_type_msg(ty(offset), vapply(offt, ty, ""))
    if (!is.null(omsg)) {
        stop(omsg, call. = FALSE)
    }
    invisible()
}

## The error of model.offset() for an `offset` argument and offset() terms
## of these column types (NA: not a column, taken as numeric), or NULL: the
## argument alone must be numeric; with offset() terms, model.offset()
## adds them up (`+` fails on text, gives NA on a factor) and the sum must
## be numeric.
xtx_offset_type_msg <- function(arg, terms) {
    num <- c("double", "integer")
    if (!length(terms)) {
        return(if (!is.na(arg) && !arg %in% num) "'offset' must be numeric")
    }
    s <- if (is.na(arg)) "double" else arg
    for (t in terms) {
        if (is.na(t)) {
            t <- "double"
        }
        if ("character" %in% c(s, t)) {
            return("non-numeric argument to binary operator")
        }
        s <- if ("factor" %in% c(s, t)) {
            "logical"
        } else if ("other" %in% c(s, t)) {
            "other"
        } else if (s == "logical" && t == "logical") {
            "integer"
        } else {
            "double"
        }
    }
    if (!s %in% num) "'offset' must be numeric"
}

## The remote design of a model and the columns of its arguments (one code
## path for linear models, GLMs and fixed effects).
##   formula: the model formula; the design is that of its right-hand side
##     (offset() terms included; their values are columns too), and its
##     response is given by the caller in `args` (`y`, or `a` and `b`).
##   src: an opened source (xtx_source()).
##   args: named list of unevaluated arguments (NULL: absent), resolved in
##     env: column names, DBI::SQL() or R expressions over the columns.
##     Numeric, except those named in `logical` (`subset`, which restricts
##     the rows).
##   present: columns that must not be missing (FE and cluster variables, a
##     factor response).
##   na: "omit" (or "exclude": the same rows), "fail" or "pass" (lm()'s
##     errors when a row has a missing value).
## R expressions with no SQL translation are evaluated in R into a
## temporary table (`engine = "sql"` refuses). The
## rows used are those of the subset where no model variable, argument or
## `present` column is missing, and factor levels are those of these rows,
## as model.frame(drop.unused.levels = TRUE) gives them in memory.
## Returns list(x = the design, cols = named list of columns (NULL for
## absent arguments), off = the offset (offset() terms plus the `offset`
## argument) or NULL, offk = the largest number of columns of an offset
## evaluated in R (a matrix: the caller reports its length, as in memory),
## wk = the number of columns of the weights evaluated in R (likewise),
## yk = that of the response `y` (likewise)).
xtx_remote_frame <- function(
    formula,
    src,
    args,
    env,
    dots = list(),
    contrasts = NULL,
    logical = character(),
    present = character(),
    na = "omit"
) {
    miss <- setdiff(present, names(src$types))
    if (length(miss)) {
        stop(sprintf("No column `%s` in the remote data.", miss[1L]), call. = FALSE)
    }
    tt <- stats::terms(formula, data = src$proto)
    tv <- xtx_terms_vars(tt)
    rhs <- if (attr(tt, "response") > 0L) stats::delete.response(tt) else tt
    attr(rhs, "predvars") <- NULL
    rhs <- stats::formula(rhs)
    environment(rhs) <- environment(formula)
    ## offset() terms are arguments too: their SQL, or the column computed
    ## in R, replaces the variable of the design (`override`)
    offt <- list()
    for (k in attr(tt, "offset")) {
        offt[[tv$names[[k]]]] <- tv$exprs[[k]][[2L]]
    }
    all <- c(Filter(Negate(is.null), args), offt)
    label <- function(nm) {
        if (nm %in% names(offt)) {
            "offset term"
        } else if (nm %in% c("y", "a", "b")) {
            "response"
        } else {
            nm
        }
    }
    con <- src$holder$con
    pre <- xtx_free_prefix(src, "__xtx_eval")
    res <- list()
    items <- list()
    exprs <- list()
    mat <- list()
    for (nm in names(all)) {
        a <- xtx_resolve_or_eval(all[[nm]], env, src$types, con, label(nm), bool = nm %in% logical, filter = TRUE)
        if (is.null(a$expr)) {
            res[[nm]] <- a
            next
        }
        col <- paste0(pre, length(exprs) + 1L)
        ## Multiple responses and offsets can share a diagnostic label.
        items <- c(items, stats::setNames(list(a), label(nm)))
        exprs[[col]] <- a$expr
        ## (`a` alone: cbind() of one factor column, a one-column matrix)
        if (nm %in% c("y", "offset", "weights") || nm %in% names(offt) || (nm == "a" && is.null(all[["b"]]))) {
            mat[[col]] <- "count"
        }
        res[[nm]] <- list(
            sql = if (nm %in% logical) xtx_sql_fn("column", col) else xtx_sql_number(col),
            inputs = col,
            logical = nm %in% logical
        )
    }
    if (length(exprs)) {
        dots <- xtx_untranslated_engine(items, dots, src, env)
        lg <- unlist(lapply(res, function(r) if (isTRUE(r$logical)) r$inputs))
        src <- xtx_materialize(
            src,
            exprs,
            env,
            logical = lg,
            chunk_size = dots$chunk_size %||% getOption("xtx.chunk_size", 250000),
            matrix = mat
        )
    }
    ## (the number of columns of the offsets and weights evaluated in R)
    nc <- attr(src, "ncol")
    ncols <- function(nms) max(c(1L, unlist(nc[unlist(lapply(res[intersect(nms, names(res))], `[[`, "inputs"))])))
    offk <- ncols(c("offset", names(offt)))
    wk <- ncols("weights")
    yk <- ncols("y")
    dots$table <- dots$sql <- NULL
    nonlog <- setdiff(names(res), c(logical, names(offt)))
    extra <- stats::setNames(
        lapply(res[nonlog], function(r) list(sql = r$sql, inputs = r$inputs, kind = "numeric")),
        sprintf("(%s)", nonlog)
    )
    for (col in present) {
        extra[[paste0("(present:", col, ")")]] <- list(inputs = col, kind = "present")
    }
    override <- lapply(res[names(offt)], function(r) list(sql = r$sql, inputs = r$inputs))
    if (offk > 1L && length(offt)) {
        ## (an offset() term gave a matrix, which the caller reports with
        ## the number of rows used: the offset() terms are then columns
        ## that only select rows, and the design that of the other terms)
        for (nm in names(offt)) {
            extra[[sprintf("(%s)", nm)]] <- c(override[[nm]], kind = "numeric")
        }
        override <- list()
        tr <- stats::terms(rhs, data = src$proto)
        tl <- attr(tr, "term.labels")
        rhs <- stats::reformulate(
            if (length(tl)) tl else "1",
            intercept = attr(tr, "intercept") > 0L,
            env = environment(rhs)
        )
    }
    ## (conditions of the user, in brackets)
    sub <- if (any(logical %in% names(res))) {
        Reduce(function(a, b) xtx_sql_fn("&", a, b),
               sprintf("(%s)", vapply(res[intersect(logical, names(res))], `[[`, "", "sql")))
    }
    ## (no rows left: the error of lm())
    D <- tryCatch(
        xtx_remote(
            rhs,
            src,
            contrasts,
            NULL,
            dots,
            drop_unused = TRUE,
            subset = sub,
            extra = extra,
            override = override
        ),
        xtx_no_rows = function(e) stop("0 (non-NA) cases", call. = FALSE)
    )
    if (na %in% c("fail", "pass")) {
        xtx_remote_fit_na(D, res, na, nonlog, names(offt))
    }
    cols <- lapply(names(args), function(nm) if (!is.null(res[[nm]])) xtx_column(D, res[[nm]]$sql))
    names(cols) <- names(args)
    off <- c(res[["offset"]]$sql, vapply(res[names(offt)], `[[`, "", "sql"))
    list(
        x = D,
        cols = cols,
        off = if (length(off)) xtx_column(D, paste(sprintf("(%s)", off), collapse = " + ")),
        offk = offk,
        wk = wk,
        yk = yk
    )
}

## na.fail and na.pass: the errors of lm() when rows have missing values.
xtx_remote_fit_na <- function(D, res, na, args, offt) {
    total <- as.numeric(xtx_query(D, xtx_sql_count(D, D$src$select))$n)
    if (total == xtx_remote_rows(D)) {
        return(invisible())
    }
    if (na == "fail") {
        stop("missing values in object", call. = FALSE)
    }
    bad <- function(nm) {
        r <- res[[nm]]
        if (is.null(r)) {
            return(FALSE)
        }
        as.numeric(xtx_query(D, xtx_sql_count_missing(D, D$src$select, r$sql))$n) > 0
    }
    if (any(vapply(c("y", "a", "b", "offset", offt), bad, NA))) {
        stop("NA/NaN/Inf in 'y'", call. = FALSE)
    }
    if (bad("weights")) {
        stop("missing or negative weights not allowed", call. = FALSE)
    }
    stop("NA/NaN/Inf in 'x'", call. = FALSE)
}

## R expressions over the remote data with no SQL translation (a response,
## an offset() term, the `weights`, `offset` or `subset` of a fit): R reads
## the columns that they use, evaluates them, and writes the values to a
## temporary table, which the database joins to the columns of the source.
## The result reads like any other table: rows, levels and missing values are
## exact, as for translated expressions.
##   exprs: named list of R expressions (the names of the new columns);
##   logical: names of the expressions that must be logical (subset), or NA
##     for with(): a single value is then a condition "xtx_scalar" (`value`);
##   chunk_size: rows per batch, when every expression can be evaluated
##     row by row (xtx_rowwise()); otherwise the columns are read whole, as
##     R would evaluate them;
##   model: for the expressions that are model variables (named as in
##     exprs), list(inputs, factor, label, class, call), see
##     xtx_eval_model(), whose `info` is returned in the attribute "model";
##   matrix: for expressions that may give a matrix with one row per row
##     (named as in exprs): "count" (an offset or weights: its first column
##     is written, and its number of columns returned in the attribute
##     "ncol" of the result, for the caller's error), or the message of the
##     error for a matrix with several columns. A one-column matrix is its
##     column;
##   filter: SQL, the rows to evaluate (NULL: all), the others being NULL.
## Returns the new source (xtx_source() of the temporary table), which keeps
## the connection of the original one alive. Its attribute "logical" names
## the logical values.
xtx_materialize <- function(
    src,
    exprs,
    env,
    logical = character(),
    chunk_size = 250000,
    model = list(),
    matrix = list(),
    filter = NULL
) {
    info <- list()
    ncols <- list()
    lgl <- character()
    con <- src$holder$con
    xtx_db_only(con, sprintf("`%s`, which R evaluates,", deparse2(exprs[[1L]])))
    text <- function(op, ...) xtx_sql_text(list(src = src), op, ...)
    drop <- function(name) xtx_db_execute(con, text("drop_table", name))
    batched <- all(vapply(exprs, xtx_rowwise, NA, types = src$types, env = env))
    ## A user column named rowid shadows DuckDB's physical row number, a view
    ## or a file has none, and that of an attached table can be a key with
    ## gaps wider than the batches: number the rows of a copy.
    bounds <- function(from, key) lapply(xtx_db_get(con, text("key_range", key, from)), as.numeric)
    cols <- names(src$types)
    id <- xtx_free_prefix(src, "__xtx_row")
    from <- if (src$rowid && !xtx_starts_ci(cols[nchar(cols) == 5L], "rowid")) src$base_table
    key <- "rowid"
    if (!is.null(from)) {
        rows <- bounds(from, key)
        if (batched && isTRUE(rows$hi - rows$lo > 10 * (rows$n + chunk_size))) from <- NULL
    }
    own <- is.null(from)
    if (own) {
        from <- xtx_tmp_name("xtx_raw")
        xtx_db_execute(con, text("eval_copy", from, src$select, id))
        on.exit(drop(from), add = TRUE)
        key <- id
        rows <- bounds(from, key)
    }
    inputs <- intersect(unlist(lapply(exprs, all.vars)), cols)
    evaluate <- function(chunk) {
        new <- list()
        for (nm in names(exprs)) {
            if (!is.null(model[[nm]])) {
                r <- xtx_eval_model(exprs[[nm]], chunk, env, model[[nm]], nm, info[[nm]])
                info[[nm]] <<- r$info
                new[names(r$cols)] <- r$cols
                next
            }
            v <- eval(exprs[[nm]], chunk, env)
            if (length(v) == 1L && nrow(chunk) != 1L) {
                if (anyNA(logical)) stop(structure(class = c("xtx_scalar", "condition"), list(value = v)))
                v <- rep(v, nrow(chunk))
            }
            if (!is.null(matrix[[nm]]) && length(dim(v)) == 2L && nrow(v) == nrow(chunk)) {
                if (ncol(v) > 1L) {
                    if (!identical(matrix[[nm]], "count")) {
                        stop(matrix[[nm]], call. = FALSE)
                    }
                    ncols[[nm]] <<- max(ncols[[nm]] %||% 1L, ncol(v))
                }
                v <- v[, 1L]
            }
            if (length(v) != nrow(chunk) || !is.null(dim(v))) {
                stop(
                    sprintf("`%s` gives %d values for %d rows.", deparse2(exprs[[nm]]), length(v), nrow(chunk)),
                    call. = FALSE
                )
            }
            if (is.logical(v)) {
                lgl <<- union(lgl, nm)
            } else if (nm %in% logical) {
                stop(sprintf("`%s` is not logical.", deparse2(exprs[[nm]])), call. = FALSE)
            } else if (is.numeric(v)) {
                v <- as.double(v)
            } else {
                stop(sprintf("`%s` is not numeric.", deparse2(exprs[[nm]])), call. = FALSE)
            }
            new[[nm]] <- as.vector(v)
        }
        new
    }
    values <- xtx_tmp_name("xtx_values")
    write <- function(rows, new) {
        df <- as.data.frame(c(stats::setNames(list(rows), id), new), optional = TRUE)
        if (created) {
            DBI::dbAppendTable(con, values, df)
        } else {
            DBI::dbWriteTable(con, values, df, temporary = TRUE)
            created <<- TRUE
        }
    }
    created <- FALSE
    on.exit(if (created) drop(values), add = TRUE)
    if (rows$n > 0) {
        step <- if (batched) chunk_size else rows$hi - rows$lo + 1
        for (a in seq(rows$lo, rows$hi, by = step)) {
            chunk <- xtx_db_columns(xtx_db_get(con, text("eval_rows", from, key, id, filter, a, min(rows$hi, a + step - 1), inputs)))
            ## (evaluated before the write, so that its errors are not
            ## reported as errors of dbWriteTable())
            if (nrow(chunk)) {
                write(chunk[[1L]], evaluate(chunk[-1L]))
            }
        }
    }
    if (!created) {
        write(numeric(), tryCatch(evaluate(src$proto), error = function(e) xtx_no_rows()))
    }
    new <- c(unlist(lapply(info, `[[`, "cols"), use.names = FALSE), setdiff(names(exprs), names(info)))
    out <- xtx_tmp_name("xtx_eval")
    xtx_db_execute(con, text("eval_join", out, from, key, own, values, id, new))
    new <- xtx_source(con, out, own = TRUE)
    xtx_drop_later(new$holder, out)
    ## (the holder of the connection; an evaluated source is not needed)
    new$parent <- src$parent %||% src$holder
    new$data <- src$data
    new$label <- paste(src$label, "(with columns computed in R)")
    attr(new, "model") <- info
    attr(new, "ncol") <- ncols
    attr(new, "logical") <- lgl
    new
}

## Say that R evaluates `exprs` (a list of expressions over the columns of
## the source `src`), because of `why`, unless they pair values in R with the
## rows by position: remote rows have no order. The largest parts of an
## expression without a column, evaluated in `env`, are an error when they
## have several values, depending on their place:
##   "each": the operand of a function that pairs its arguments by position,
##     recycling them (xtx_paired), or the whole expression: any number;
##   "rows": the argument of another function: as many as the table has rows,
##     unless the part names no variable, as the constant c(0, 5, 10);
##   "none": a parameter (xtx_first_by_row), or the vector that `[` looks
##     values up in: never.
xtx_evaluate_in_r <- function(exprs, src, env, why) {
    is_function <- function(e) identical(e[[1L]], as.name("function"))
    column <- function(e) {
        if (is.name(e)) return(as.character(e) %in% names(src$types))
        if (!is.call(e)) return(FALSE)
        if (is_function(e)) return(any(setdiff(all.vars(e[[3L]]), names(e[[2L]])) %in% names(src$types)))
        any(vapply(xtx_call_args(e), column, NA))
    }
    rows <- NULL
    check <- function(e, pairs) {
        if (!column(e)) {
            if (pairs == "none" || (pairs == "rows" && !length(all.vars(e)))) return()
            v <- tryCatch(suppressWarnings(eval(e, env)), error = function(err) NULL)
            n <- if (is.atomic(v) || is.data.frame(v) || inherits(v, "POSIXlt")) NROW(v) else 1L
            if (n < 2L) return()
            if (pairs == "rows") {
                D <- list(src = src)
                if (is.null(rows)) rows <<- as.numeric(xtx_query(D, xtx_sql_count(D, src$select))[[1L]])
                if (n != rows) return()
            }
            stop(
                sprintf("Remote rows have no order, so the %d values of `%s` in R cannot be paired with them: ", n, deparse2(e)),
                "store them in a column of the table",
                if (pairs == "rows") ", or, if they are not one per row, use them inside a function of the column",
                ".",
                call. = FALSE
            )
        }
        if (!is.call(e) || is_function(e)) return()
        args <- xtx_call_args(e)
        fn <- sub("^(base|splines)::", "", deparse2(e[[1L]]))
        known <- is.call(e[[1L]]) || xtx_base_call(fn, env) || !is.null(xtx_transform_name(e, env))
        pairs <- rep(if (known && fn %in% xtx_paired) "each" else "rows", length(args))
        if (known && fn %in% xtx_first_by_row) pairs[-match("x", names(args), nomatch = 1L)] <- "none"
        if (fn %in% c("[", "[[")) pairs[1L] <- "none"
        for (i in seq_along(args)) check(args[[i]], pairs[i])
    }
    xtx_keep_seed(for (e in exprs) check(e, "each"))
    message("Evaluated in R: ", why, ".")
}

## The arguments of a call that are expressions: not the missing ones, as in
## x[, 1], nor the name after `$`.
xtx_call_args <- function(e) {
    args <- as.list(e)[-1L]
    if (is.name(e[[1L]]) && as.character(e[[1L]]) %in% c("$", "@")) args <- args[1L]
    args[!vapply(args, identical, NA, quote(expr = ))]
}

## Drop temporary table `name` once nothing refers to `holder`. A finalizer
## runs at any time, also while a result is being read from the connection:
## it only lists the table, and the next new design or table of values on
## the connection drops it (xtx_drop_unused()).
xtx_drop_later <- function(holder, name) {
    holder$table <- name
    reg.finalizer(holder, function(e) {
        xtx_tmp$unused <- c(xtx_tmp$unused, list(list(con = e$con, name = e$table)))
    })
}

xtx_drop_unused <- function(con) {
    unused <- xtx_tmp$unused
    if (!length(unused)) return(invisible())
    xtx_tmp$unused <- NULL
    for (u in unused) {
        ## (each design on another database has its own record of the connection)
        if (identical(xtx_db_raw(u$con), xtx_db_raw(con))) {
            sql <- xtx_db_sql(con, xtx_sql_text(NULL, "drop_table", u$name))
            try(DBI::dbExecute(xtx_db_raw(con), sql), silent = TRUE)
        } else if (DBI::dbIsValid(xtx_db_raw(u$con))) {
            xtx_tmp$unused <- c(xtx_tmp$unused, list(u))
        }
    }
}

## Functions of base R whose values depend on their own element alone.
xtx_elementwise <- c(
    "(", "I", "+", "-", "*", "/", "^", "%%", "%/%", "==", "!=", "<", "<=", ">", ">=", "!", "&", "|",
    "abs", "sign", "sqrt", "exp", "expm1", "log", "log2", "log10", "log1p", "floor", "ceiling", "round", "trunc",
    "signif", "cos", "sin", "tan", "acos", "asin", "atan", "cosh", "sinh", "tanh", "gamma", "lgamma",
    "is.na", "is.nan", "is.finite", "is.infinite", "as.numeric", "as.double", "as.integer", "as.logical",
    "nchar", "tolower", "toupper"
)
## Those that pair the values of all of their arguments by position.
xtx_paired <- c(xtx_elementwise, "ifelse", "pmin", "pmax", "atan2", "xor", "cbind", "paste", "paste0", "interaction")
## Those whose first argument (`x`) alone has a value per row: the others are
## parameters, such as breaks, levels, knots or a table to match.
xtx_first_by_row <- c("%in%", "match", "findInterval", "cut", "factor", "ordered", "scale", "ns", "bs", "%*%")

## Can expression `e` be evaluated on batches of rows? Only when every
## function is known to work element by element, on columns and single
## constants: mean(x), rank(x) or cut(x, 4) give other values on a batch
## than on the column, and a function of the user might. FALSE is always
## right, and only takes more memory.
xtx_rowwise <- function(e, types, env) {
    if (is.name(e)) {
        nm <- as.character(e)
        if (nm %in% names(types)) return(types[[nm]] != "other")
        e <- get0(nm, envir = env)
    }
    if (!is.call(e)) return(is.atomic(e) && !is.object(e) && length(e) == 1L)
    args <- as.list(e)[-1L]
    if (xtx_fixed_transform(e, env)) {
        args <- args[1L]
    } else if (!is.name(e[[1L]])) {
        return(FALSE)
    } else {
        fn <- as.character(e[[1L]])
        if (!fn %in% xtx_elementwise || !xtx_base_call(fn, env)) return(FALSE)
    }
    all(vapply(args, xtx_rowwise, NA, types = types, env = env))
}

## A call of poly(), scale(), ns() or bs() with the parameters that
## makepredictcall() sets: the values of a row then depend on that row.
xtx_fixed_transform <- function(e, env) {
    fun <- xtx_transform_name(e, env)
    if (is.null(fun)) return(FALSE)
    a <- as.list(e)
    if (fun == "poly") return(!is.null(a[["coefs"]]))
    arg <- if (fun == "scale") c("center", "scale") else c("knots", "Boundary.knots")
    all(vapply(a[arg], function(v) is.numeric(v) || isFALSE(v), NA))
}

## The value of a model variable (the R expression `expr`) on `chunk`, all
## the rows or a batch of them, as columns named after `nm`: one numeric
## column, or one per column of a numeric matrix (nm_1, nm_2, ...: poly(),
## ns()); a text column for a factor or character value, or when the
## specification holds levels for the variable (m$factor); a logical column.
## As model.frame() does, the expression sees the rows with missing values;
## one that fails on them, as poly() does, is evaluated on the rows where
## its input columns (m$inputs) are present, and missing in the others.
## m$class: the class of the variable in training (one named element of the
## plan's data classes), checked on each batch. `prev`: the info of the
## earlier batches, whose kind and columns every batch must have.
## Returns list(cols, info = list(kind, cols, names (of the columns of a
## matrix), levels, ordered and contrasts (of a factor), call (m$call with
## the parameters that stats::makepredictcall() adds, or NULL))).
xtx_eval_model <- function(expr, chunk, env, m, nm, prev = NULL) {
    n <- nrow(chunk)
    ok <- rep(TRUE, n)
    bad <- function(msg) stop(sprintf("`%s` %s.", m$label, msg), call. = FALSE)
    v <- tryCatch(eval(expr, chunk, env), error = function(e) e)
    if (inherits(v, "error")) {
        ok <- if (length(m$inputs)) stats::complete.cases(chunk[m$inputs]) else ok
        if (all(ok)) stop(v)
        v <- eval(expr, chunk[ok, , drop = FALSE], env)
    }
    ## a variable of another type than in training: the error of
    ## predict.lm() (a character variable with levels is a factor, as
    ## model.frame() makes it)
    if (!is.null(m$class)) {
        stats::.checkMFClasses(
            m$class,
            stats::setNames(list(if (is.character(v) && isTRUE(m$factor)) factor(v) else v), names(m$class))
        )
    }
    if (NROW(v) != sum(ok)) {
        bad(sprintf("gives %d values for %d rows", NROW(v), sum(ok)))
    }
    kind <- if (is.matrix(v)) {
        if (!is.numeric(v)) {
            bad("gives a matrix that is not numeric")
        }
        "numeric"
    } else if (isTRUE(m$factor) || is.factor(v) || is.character(v)) {
        "factor"
    } else if (is.logical(v)) {
        "logical"
    } else if (is.numeric(v)) {
        "numeric"
    } else {
        bad(sprintf("gives values of class %s, which a remote design cannot use", class(v)[1L]))
    }
    if (is.factor(v) && anyNA(levels(v))) {
        bad("has a level for missing values, which a remote design cannot represent: give them a name")
    }
    info <- list(
        kind = kind,
        cols = if (is.matrix(v)) paste0(nm, "_", seq_len(ncol(v))) else nm,
        matrix = is.matrix(v),
        names = colnames(v),
        levels = levels(v),
        ordered = is.ordered(v),
        contrasts = attr(v, "contrasts"),
        call = if (!is.null(m$call)) stats::makepredictcall(v, m$call)
    )
    if (identical(info$call, m$call)) info["call"] <- list(NULL)
    if (!is.null(prev)) {
        if (!identical(prev[c("kind", "cols")], info[c("kind", "cols")])) bad("gives values of different kinds on different rows")
        info <- prev
    }
    fill <- function(x) {
        out <- x[NA_integer_][rep(1L, n)]
        out[ok] <- x
        out
    }
    cols <- if (is.matrix(v)) {
        lapply(seq_len(ncol(v)), function(u) fill(as.double(v[, u])))
    } else {
        list(fill(switch(kind, numeric = as.double(v), factor = as.character(v), logical = as.logical(v))))
    }
    list(cols = stats::setNames(cols, info$cols), info = info)
}

## The expressions of a fit that SQL cannot compute, as one message:
## "weights `myfun(x)` cannot be translated to SQL (myfun() has no SQL
## translation)".
xtx_untranslated_msg <- function(items) {
    nm <- names(items)[1L]
    sprintf("%s `%s` cannot be translated to SQL (%s)", nm, deparse2(items[[1L]]$expr), items[[1L]]$reason)
}

## A fit with expressions evaluated in R: a message names the first one;
## `engine = "sql"` refuses.
xtx_untranslated_engine <- function(items, dots, src, env) {
    why <- xtx_untranslated_msg(items)
    if (identical(dots$engine, "sql")) {
        stop("The SQL engine cannot compute this fit: ", why, ".", call. = FALSE)
    }
    xtx_evaluate_in_r(lapply(items, `[[`, "expr"), src, env, why)
    dots
}
