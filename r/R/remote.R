## Out-of-core designs: the rows of the design live in a DuckDB table or
## view, or in Parquet files, and never all at once in R.
##
## A remote design holds the source (connection and SQL), a design_plan
## (terms with fixed transformations, levels, contrasts), a description of
## each model variable (how to compute it, or its missingness, in SQL).
## Products run in the database: each term t has X_t[i, ] = N_t(i)
## C_t[F_t(i), ], with F_t(i) the combined level of its factors and N_t(i)
## the product of its numeric variables (see structured.R). Sums over rows
## of products of such columns are GROUP BY aggregates over factor codes;
## the small dense products with the C_t are done in R (remote_sql.R).
## A variable that SQL cannot compute is evaluated in R once, batch by
## batch, into columns of a temporary table (xtx_remote_evaluate()), and is
## then a column like any other.

## Is `x` remote data for design_matrix()? (A character vector is never
## valid data for model.frame(), so it can only mean Parquet paths.)
xtx_is_remote_source <- function(x) {
    inherits(x, "DBIConnection") || (is.character(x) && length(x) > 0L && is.null(dim(x)))
}

## A dplyr table in a database is a query, not data: model.frame() would read
## all its rows into memory without a word.
xtx_refuse_lazy_table <- function(x, arg = "data") {
    if (!inherits(x, "tbl_lazy")) {
        return(invisible())
    }
    stop(
        sprintf("`%s` is a dplyr table in a database, and its rows would all be read into memory.\n", arg),
        sprintf("- To keep them in the database, give the connection and the name of the table: `%s = con, table = \"name\"`.\n", arg),
        "- For a query, first save it as a table with `dplyr::compute(name = \"name\")`.\n",
        sprintf("- To work in memory, read the rows yourself: `%s = dplyr::collect(...)`.", arg),
        call. = FALSE
    )
}

xtx_need_duckdb <- function() {
    for (p in c("DBI", "duckdb")) {
        if (!requireNamespace(p, quietly = TRUE)) {
            stop(sprintf("Remote designs need the '%s' package.", p), call. = FALSE)
        }
    }
}


## Entry point from design_matrix(), and from the fits (xtx_remote_frame()).
## For the fits: `subset` (SQL over the source) restricts the rows, after
## the variables that R evaluates are computed from all of them; `extra`
## (named list of list(sql, inputs, kind), kind "numeric" for a numeric
## argument such as weights, "present" for columns that must only be
## present) adds variables in no term, which select rows; factor levels
## absent from the rows used are dropped with `drop_unused`, as lm() builds
## its model frame. `source` can also be an opened source
## (xtx_source()); `override` gives SQL for model variables whose
## values were computed in R (xtx_materialize()).
xtx_remote <- function(
    object,
    source,
    contrasts.arg,
    xlev,
    dots,
    na.action = stats::na.pass,
    drop_unused = FALSE,
    subset = NULL,
    extra = list(),
    override = list()
) {
    xtx_need_duckdb()
    nms <- names(dots)
    if (is.null(nms)) {
        nms <- rep("", length(dots))
    }
    ra <- dots[nms %in% xtx_remote_keys]
    rest <- dots[!nms %in% xtx_remote_keys]
    ## (only a fitted model takes other arguments: those of design_parts())
    if (length(rest) && inherits(object, c("formula", "xtx_formula", "xtx_plan", "xtx_matrix"))) {
        stop("Unknown arguments: ", paste(names(rest), collapse = ", "), call. = FALSE)
    }
    engine <- ra$engine %||% "auto"
    checkmate::assert_choice(engine, c("auto", "sql"), .var.name = "engine")
    chunk_size <- ra$chunk_size %||% getOption("xtx.chunk_size", 250000)
    checkmate::assert_number(chunk_size, lower = 1, finite = TRUE, .var.name = "chunk_size")
    src <- if (inherits(source, "xtx_src")) source else xtx_source(source, ra$table)
    supplied <- inherits(object, "xtx_formula")
    if (supplied) {
        contrasts.arg <- object$contrasts
        xlev <- object$xlevels
        object <- object$formula
    }
    if (inherits(object, "formula")) {
        return(xtx_remote_formula(
            object, src, contrasts.arg, xlev, extra, drop_unused, override, engine, chunk_size, supplied, subset
        ))
    } else {
        if (!is.null(contrasts.arg) || !is.null(xlev)) {
            stop("`contrasts.arg` and `xlev` apply only to a formula.", call. = FALSE)
        }
        plan <- if (inherits(object, "xtx_plan")) {
            object
        } else if (inherits(object, "xtx_matrix")) {
            xtx_plan_for_design(object)
        } else {
            do.call(xtx_plan_of, c(list(object), rest))
        }
        D <- xtx_remote_spec(plan, src, xtx_remote_na(na.action))
    }
    D$chunk_size <- as.integer(chunk_size)
    xtx_remote_finish(D, engine)
}

## na.action of a specification applied to remote data: "pass" (rows with
## missing values kept, as by default in memory) or "omit".
xtx_remote_na <- function(na.action) {
    if (identical(na.action, stats::na.pass) || identical(na.action, "na.pass")) {
        return("pass")
    }
    if (
        identical(na.action, stats::na.omit) ||
            identical(na.action, "na.omit") ||
            identical(na.action, stats::na.exclude) ||
            identical(na.action, "na.exclude")
    ) {
        return("omit")
    }
    stop("For remote data, `na.action` must be na.pass or na.omit.", call. = FALSE)
}

## The source: remote data before a design is built on it. The connection
## (in a holder environment, so that a private connection is closed once
## nothing refers to it), the SELECT statement that reads the rows, and the
## columns with their types. `source`: a DuckDB connection (with `table`, the
## name of a table or view), that of another database (see dialects.R), or Parquet paths. Returns a list of
## class `xtx_src`: `holder` (holder$con, the connection), `select`,
## `base_table` (the name of the table or view), `rowid` (does it have row
## numbers, for reads in batches), `label`,
## `proto` (a data frame with no rows and the columns of the data),
## `types` (the kind of each column: "double", "integer", "logical",
## "character", "factor" or "other") and `data` (the names of the columns of
## the user: the package can add others later).
## Each query names the source again, so the names are complete: the path of
## a file from the root, and the database and schema of a DuckDB table.
## `own`: a temporary table that the package has just made.
xtx_source <- function(source, table = NULL, own = FALSE) {
    holder <- new.env(parent = emptyenv())
    base_table <- NULL
    rowid <- own
    if (is.character(source)) {
        if (!is.null(table)) {
            stop("Give `table` only with a connection.", call. = FALSE)
        }
        local <- all(file.exists(source)) && !any(dir.exists(source))
        holder$con <- xtx_parquet_connect(local)
        reg.finalizer(
            holder,
            function(e) {
                try(DBI::dbDisconnect(e$con), silent = TRUE)
            },
            onexit = TRUE
        )
        con <- holder$con
        select <- xtx_sql_text(NULL, "parquet", xtx_full_paths(source))
        label <- sprintf("parquet %s", paste(source, collapse = ", "))
        if (local) holder$parquet <- TRUE
    } else {
        con <- holder$con <- xtx_db(source)
        if (is.null(table)) {
            stop("A connection needs `table`, the name of a table or view.", call. = FALSE)
        }
        qt <- xtx_db_table(con, table)
        label <- sprintf("table %s", qt)
        found <- if (!own && !xtx_is_db(con)) xtx_find_table(con, table)
        if (!is.null(found)) {
            qt <- found$table
            rowid <- found$rowid
        }
        select <- xtx_sql_fn("table", qt)
        if (!xtx_is_db(con)) {
            if (!rowid) select <- xtx_source_views(con, select, label)
            base_table <- qt
        }
    }
    xtx_drop_unused(con)
    proto <- if (xtx_is_db(con)) {
        xtx_db_proto(con, select)
    } else {
        xtx_db_get(con, xtx_sql_fn("schema", select))
    }
    if (!is.null(holder$parquet)) {
        ## Only our private instance, of local files. Planning can otherwise cache most
        ## of a local file during the complete-case count before a reduction.
        xtx_db_execute(con, sprintf("SET threads = %d", design_threads()))
        settings <- xtx_db_get(con, xtx_sql_text(NULL, "fn", "settings", NULL))$name
        if ("disable_parquet_prefetching" %in% settings)
            xtx_db_execute(con, "SET disable_parquet_prefetching = true")
        if ("enable_external_file_cache" %in% settings)
            xtx_db_execute(con, "SET enable_external_file_cache = false")
    }
    proto <- xtx_db_columns(proto)
    types <- xtx_col_types(proto)
    structure(
        list(
            holder = holder, select = select, base_table = base_table, rowid = rowid,
            label = label, proto = proto, types = types, data = names(proto)
        ),
        class = "xtx_src"
    )
}

## Paths that keep their meaning after setwd(), as DuckDB reads them: it
## takes [, * and ? for a pattern, also in the name of a file that exists.
xtx_full_paths <- function(paths) {
    literal <- function(x) gsub("([][*?])", "[\\1]", x)
    full <- grepl("^([A-Za-z][A-Za-z0-9+.-]*:|[/\\\\~])", paths)
    ifelse(
        file.exists(paths),
        literal(normalizePath(paths, "/", mustWork = FALSE)),
        ifelse(full, paths, file.path(literal(normalizePath(".", "/")), paths))
    )
}

## The DuckDB table or view that `table` stands for now: its complete name,
## and whether it has row numbers. NULL when the catalog has not exactly
## one, for DuckDB to say what is wrong with the name, or for SQL() text.
xtx_find_table <- function(con, table) {
    parts <- if (inherits(table, "Id")) unname(table@name) else if (!inherits(table, "SQL")) table
    if (!length(parts) %in% 1:3) return(NULL)
    at <- xtx_db_get(con, .Call(C_xtx_c_sql_text, "catalog", list(enc2utf8(parts))))
    if (nrow(at) != 1L) return(NULL)
    list(table = paste(xtx_qi(con, c(at$db, at$schema, at$name)), collapse = "."), rowid = at$stored)
}

## A private connection for Parquet files. The designs of a session share one
## DuckDB, whose threads and buffers would otherwise be there once per
## design, and one for local files, which has other settings. Temporary
## tables, macros and open results belong to the connection, and each design
## has its own. A process that was forked has none of its threads: it starts
## its own. DuckDB stops with the last connection, and the next connection
## starts another, which only the driver of that connection knows.
xtx_parquet_connect <- function(local) {
    key <- paste(Sys.getpid(), local)
    con <- DBI::dbConnect(xtx_tmp$parquet[[key]] %||% duckdb::duckdb())
    xtx_tmp$parquet[[key]] <- con@driver
    con
}

## The rows of a view or a query, which each product reads again. A sample,
## or a random function, would give other rows to X'X than to X'y: refuse
## them, in the text of the source or of a view that it reads. And DuckDB
## looks up the names in these texts again: the statement stops when a
## temporary table made later hides one of the tables.
xtx_source_views <- function(con, select, name) {
    read <- xtx_db_get(con, .Call(C_xtx_c_sql_text, "definitions", list(enc2utf8(select))))
    names <- enc2utf8(read$name)
    texts <- enc2utf8(read$text)
    if (.Call(C_xtx_c_sql_volatile, enc2utf8(select), names, texts)) {
        stop(
            sprintf("%s gives other rows or values each time it is read (a sample, or a random function), ", name),
            "and each product of a remote design reads it again. Store its rows in a table first.",
            call. = FALSE
        )
    }
    place <- enc2utf8(read$place[seq_len(min(nrow(read), 1L))])
    .Call(C_xtx_c_sql_text, "source", list(select, enc2utf8(select), names, texts, as.numeric(read$temporary), place))
}

xtx_con <- function(D) D$src$holder$con

## The kind of each column. The attribute "dates" names those of kind
## "other" that hold dates, which conditions compare (xtx_sql_bool()).
xtx_col_types <- function(proto) {
    structure(vapply(proto, xtx_col_type, ""), dates = names(proto)[vapply(proto, inherits, NA, "Date")])
}

xtx_col_type <- function(x) {
    if (is.factor(x)) {
        return("factor")
    }
    if (is.character(x)) {
        return("character")
    }
    if (is.logical(x)) {
        return("logical")
    }
    if (is.integer(x) && !is.object(x)) {
        return("integer")
    }
    if (is.double(x) && !is.object(x)) {
        return("double")
    }
    "other"
}

## Run a query (with the option xtx.remote_debug, print it; with the option
## xtx.sql_log, record it). In design_fuse(), see xtx_queries().
xtx_query <- function(D, sql) {
    if (is.null(xtx_fusing$todo)) xtx_query_now(D, sql) else xtx_queries(D, as.character(sql))[[1L]]
}

xtx_query_now <- function(D, sql) {
    if (!is.null(xtx_graph_context$inspect)) xtx_preview_queries(D, sql)
    if (isTRUE(getOption("xtx.remote_debug"))) {
        message(sql)
    }
    xtx_log_sql(sql)
    xtx_db_get(xtx_con(D), sql)
}

xtx_execute <- function(D, sql) {
    if (isTRUE(getOption("xtx.remote_debug"))) {
        message(sql)
    }
    xtx_log_sql(sql)
    xtx_db_execute(xtx_con(D), sql)
}

## Internal option xtx.sql_log, for the golden corpus of the SQL the engine
## sends (inst/remote-golden) and for tests: an environment (each statement is
## appended to its character vector `sql`) or a file name (one statement per
## line, appended). Unset by default, then this costs one getOption().
xtx_log_sql <- function(sql) {
    log <- getOption("xtx.sql_log")
    if (is.null(log)) {
        return(invisible())
    }
    if (is.environment(log)) {
        log$sql <- c(log$sql, sql)
    } else {
        cat(sql, "\n", file = log, sep = "", append = TRUE)
    }
    invisible()
}

## Names of temporary tables, views and columns: a counter (8 hex digits,
## right after the prefix) and a token of the process, without using (or
## being reset by) R's random numbers.
xtx_tmp <- new.env(parent = emptyenv())
## The prefix of columns added to source `src`, made longer until no column
## of the source starts with it: a column of the data named like an added
## one (`__xtx_var2`) would otherwise be overwritten. (DuckDB matches
## names regardless of ASCII case, quoted or not: so does the test.)
xtx_free_prefix <- function(src, prefix) {
    while (xtx_starts_ci(names(src$types), prefix)) {
        prefix <- paste0(prefix, "_")
    }
    prefix
}

## Does any of `x` start with `prefix`, ignoring ASCII case (as DuckDB
## matches identifiers)?
xtx_starts_ci <- function(x, prefix) {
    low <- function(s) chartr("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz", s)
    any(startsWith(low(x), low(prefix)))
}

xtx_tmp_name <- function(prefix) {
    if (is.null(xtx_tmp$token)) {
        xtx_tmp$token <- sprintf("%x%x", Sys.getpid(), as.integer((as.numeric(Sys.time()) * 1000) %% 1e9))
    }
    xtx_tmp$i <- (xtx_tmp$i %||% 0) + 1
    sprintf("%s_%08x%s", prefix, as.integer(xtx_tmp$i), xtx_tmp$token)
}

## Describe one model variable: how SQL can compute it, or test whether it
## is missing.
##   kind: "factor" (a character or ENUM column), "logical" (a logical
##         column), "numeric" (an expression with a SQL translation) or
##         "other" (evaluated in R).
## factor(x), as.factor(x) or as.character(x) of a column x that is text,
## an ENUM or an integer: a factor variable on that column, which the
## database groups by its text (xtx_sql_base()). Its levels are those R
## gives: of factor(x), the values that occur (`used`) in their order (of an
## integer column, numeric; of an ENUM, that of its type); of as.factor(x),
## the same, but every level of an ENUM; of as.character(x), a character
## variable, which a model frame makes a factor with levels sorted as text
## (`text`). A column that R reads as double (BIGINT, DOUBLE, DECIMAL) is one
## in DuckDB when its values are whole (xtx_remote_numbers()). Other columns
## (a logical has other labels) and other calls (with `levels` or `labels`)
## are evaluated in R. list(col, text, used), or NULL.
xtx_factor_call <- function(e, types, env = NULL) {
    if (!is.call(e) || length(e) != 2L || !is.name(e[[1L]]) || !is.name(e[[2L]])) {
        return(NULL)
    }
    if (!is.null(names(e)) && any(nzchar(names(e)))) {
        return(NULL)
    }
    fn <- as.character(e[[1L]])
    col <- as.character(e[[2L]])
    if (
        !fn %in% c("factor", "as.factor", "as.character") || !xtx_base_call(fn, env) ||
            !isTRUE(types[col] %in% c("character", "factor", "integer"))
    ) {
        return(NULL)
    }
    list(col = col, text = fn == "as.character", used = fn == "factor" || (fn == "as.factor" && types[[col]] != "factor"))
}

xtx_remote_var <- function(name, expr, types, D, xlevels, formula_case, env) {
    v <- list(
        name = name,
        expr = expr,
        inputs = intersect(all.vars(expr), names(types)),
        kind = "other",
        reason = NULL,
        sql = NULL,
        col = NULL,
        levels = NULL
    )
    in_xlev <- name %in% names(xlevels)
    if (is.name(expr) && as.character(expr) %in% names(types)) {
        col <- as.character(expr)
        ty <- types[[col]]
        if (ty %in% c("character", "factor")) {
            if (formula_case || in_xlev) {
                v$kind <- "factor"
                v$col <- col
            } else {
                v$reason <- sprintf("`%s` is a character column but not a factor in the specification", col)
            }
            return(v)
        }
        if (ty == "logical") {
            if (formula_case || !in_xlev) {
                v$kind <- "logical"
                v$col <- col
            } else {
                v$reason <- sprintf("`%s` is a logical column but a factor in the specification", col)
            }
            return(v)
        }
    }
    ## factor(x), as.factor(x), as.character(x) of a text, ENUM or integer
    ## column: the factor of the column
    number <- types == "double" & !xtx_is_db(xtx_con(D))
    fc <- xtx_factor_call(expr, replace(types, number, "integer"), env)
    if (!is.null(fc) && in_xlev && number[[fc$col]]) {
        x <- suppressWarnings(as.numeric(xlevels[[name]]))
        in_xlev <- !anyNA(x) && all(x == floor(x))
    }
    if (!is.null(fc) && (formula_case || in_xlev)) {
        v$kind <- "factor"
        v$col <- fc$col
        v$text <- fc$text
        v$used <- fc$used
        return(v)
    }
    if (name %in% names(xlevels)) {
        v$reason <- sprintf("`%s` is a factor in the specification", name)
        return(v)
    }
    ## offset(e): a numeric variable in no term
    e <- if (is.call(expr) && identical(expr[[1L]], as.name("offset")) && length(expr) == 2L) expr[[2L]] else expr
    tr <- xtx_sql_num(e, types, xtx_con(D), env)
    if (is.null(tr$sql)) {
        v$reason <- tr$reason
    } else {
        v$kind <- "numeric"
        v$sql <- tr$sql
    }
    v
}

## SQL condition: is variable `v` present (not NULL, not NaN) in a row?
## Exact for variables with a SQL translation; a variable evaluated in R
## counts as present when all its input columns are, as do the columns of
## a "present" variable (FE variables, a factor response).
xtx_remote_var_ok <- function(D, v) {
    ## (a factor of a double column is missing where that is NaN too)
    kind <- if (xtx_is_number(D, v)) 4L else xtx_sql_kind(v$kind)
    inputs <- if (kind > 3L) as.character(v$inputs)
    xtx_sql_text(
        D,
        "var_ok",
        kind,
        v$col,
        as.character(v$sql),
        inputs,
        vapply(inputs, function(col) identical(D$src$types[[col]], "double"), NA, USE.NAMES = FALSE)
    )
}

## WHERE clause: the rows used. With na.omit, the rows with no missing model
## variable; with na.pass (a specification scoring remote data), all rows.
xtx_remote_filter <- function(D) {
    if (identical(D$na, "pass")) {
        return("TRUE")
    }
    xtx_sql_text(D, "filter_ok", vapply(D$vars, function(v) xtx_remote_var_ok(D, v), "", USE.NAMES = FALSE))
}

## Variables of a terms object, with their predvars.
xtx_terms_vars <- function(tt) {
    vars <- as.list(attr(tt, "variables"))[-1L]
    pv <- attr(tt, "predvars")
    exprs <- if (is.null(pv)) vars else as.list(pv)[-1L]
    list(names = vapply(vars, deparse2, ""), exprs = exprs, calls = vars)
}

## A remote design from a formula: learn levels and transformations from the
## remote data.
xtx_remote_formula <- function(
    formula,
    src,
    contrasts.arg,
    xlev,
    extra = list(),
    drop_unused = FALSE,
    override = list(),
    engine = "auto",
    chunk_size = 250000,
    supplied = FALSE,
    subset = NULL
) {
    D <- list(src = src, na = "omit", chunk_size = as.integer(chunk_size), subset = subset)
    tt <- stats::terms(formula, data = src$proto)
    tv <- xtx_terms_vars(tt)
    types <- src$types
    D$vars <- Map(function(nm, e) xtx_remote_var(nm, e, types, D, NULL, TRUE, environment(tt)), tv$names, tv$exprs)
    names(D$vars) <- tv$names
    ## (a misspelt name, before anything is read)
    for (v in D$vars) {
        if (v$kind == "other" && is.name(v$expr) && !length(v$inputs) && !exists(v$expr, envir = environment(tt))) {
            stop(sprintf("object '%s' not found", as.character(v$expr)), call. = FALSE)
        }
    }
    ## variables computed in R into columns of the source
    for (nm in names(override)) {
        D$vars[[nm]]$kind <- "numeric"
        D$vars[[nm]]$sql <- override[[nm]]$sql
        D$vars[[nm]]$reason <- NULL
        D$vars[[nm]]$inputs <- unique(c(D$vars[[nm]]$inputs, override[[nm]]$inputs))
    }
    ## arguments of a fit (weights, offset, response): variables in no term,
    ## which select rows
    for (nm in names(extra)) {
        D$vars[[nm]] <- list(
            name = nm,
            expr = NULL,
            inputs = extra[[nm]]$inputs,
            kind = extra[[nm]]$kind %||% "numeric",
            reason = NULL,
            col = NULL,
            levels = NULL,
            sql = extra[[nm]]$sql
        )
    }
    D$filter <- xtx_remote_filter(D)
    for (j in seq_along(D$vars)) {
        v <- D$vars[[j]]
        if (!xtx_is_number(D, v)) next
        keys <- xtx_remote_numbers(D, v$col)
        if (all(grepl("^-?[0-9]+$", keys))) {
            v$found <- xtx_number_labels(keys)
        } else {
            v$kind <- "other"
            v$col <- NULL
            v$reason <- sprintf("the values of `%s` are not whole numbers", v$inputs)
        }
        D$vars[[j]] <- v
    }

    ## Only a standalone formula can defer learning. Fits, supplied levels
    ## and scoring plans must validate their rows and classes immediately.
    standalone <- !supplied && !drop_unused && !length(extra) && !length(override) && !length(xlev) &&
        !length(contrasts.arg)
    kinds <- vapply(D$vars, function(v) v$kind, "")
    other <- D$vars[kinds == "other"]
    D$schema_only <- standalone && !length(other) &&
        all(vapply(D$vars, function(v) length(v$inputs) > 0L, NA))
    resp <- attr(tt, "response")
    D$response <- if (resp > 0L) tv$names[[resp]] else NULL
    defer <- standalone && (any(kinds == "factor") || length(other)) &&
        all(vapply(other, xtx_defer_transform, NA, env = environment(tt))) &&
        (!length(other) || !xtx_is_db(xtx_con(D)))
    if (defer) {
        ## Report an unsupported SQL engine at the call site, even when
        ## fitting the transformation itself waits for the first consumer.
        if (length(other)) D$notice <- xtx_remote_notice(D, tt, engine)
        force(contrasts.arg)
        force(engine)
        ## Plain SQL designs can expose their rows before learning contrasts.
        ## A compressed scan can then supply the levels from its own keys.
        schema <- NULL
        if (D$schema_only && !xtx_is_db(xtx_con(D))) {
            D$id <- xtx_tmp_name("xtx")
            D$cache <- new.env(parent = emptyenv())
            D["n"] <- list(NULL)
            schema <- D
        }
        return(xtx_pending_remote(
            xtx_remote_learn(D, tt, tv, contrasts.arg, xlev, drop_unused, engine), schema
        ))
    }
    xtx_remote_learn(D, tt, tv, contrasts.arg, xlev, drop_unused, engine)
}

## User-defined functions and expressions with external arguments may have
## side effects or change before a design is used. Evaluate those eagerly.
xtx_defer_transform <- function(v, env) {
    e <- v$expr
    is.call(e) && length(e) >= 2L && is.name(e[[2L]]) && as.character(e[[2L]]) %in% v$inputs &&
        all(vapply(as.list(e)[-(1:2)], is.atomic, NA)) && !is.null(xtx_transform_name(e, env))
}

## The transformation that call `e` makes, one whose parameters
## makepredictcall() keeps: "poly", "scale", "ns" or "bs"; NULL for another.
xtx_transform_name <- function(e, env) {
    fun <- e[[1L]]
    if (is.call(fun)) {
        nm <- c("stats::poly", "base::scale", "splines::ns", "splines::bs")
        return(if (deparse2(fun) %in% nm) sub(".*::", "", deparse2(fun)))
    }
    nm <- as.character(fun)
    if (!is.name(fun) || !nm %in% c("poly", "scale", "ns", "bs")) return(NULL)
    impl <- get0(nm, envir = env, mode = "function", inherits = TRUE)
    known <- switch(nm, poly = stats::poly, scale = base::scale, ns = splines::ns, bs = splines::bs)
    if (identical(impl, known)) nm
}

## An R promise memoizes the layout across copies. A modification unwraps
## the design first, so ordinary list copy-on-write still isolates changes.
xtx_pending_remote <- function(value, schema = NULL) {
    contrasts <- getOption("contrasts")
    ready <- FALSE
    force(schema)
    resolve <- function(schema_only = FALSE, ready_only = FALSE) {
        if (ready_only) return(ready)
        if (schema_only) return(if (!ready) schema)
        if (!ready) {
            old <- options(contrasts = contrasts)
            on.exit(options(old))
            xtx_fuse_apart(value)
            ready <<- TRUE
        }
        value
    }
    structure(list(resolve), class = c("xtx_pending_remote", "xtx_remote"))
}

## Planning may read the cached width but must not trigger layout discovery.
xtx_remote_ready <- function(x) {
    !inherits(x, "xtx_pending_remote") || unclass(x)[[1L]](ready_only = TRUE)
}

xtx_pending_schema <- function(x) {
    if (inherits(x, "xtx_pending_remote")) unclass(x)[[1L]](schema_only = TRUE)
}

#' @export
`$.xtx_pending_remote` <- function(x, name) {
    if (name %in% c("src", "na", "id", "scale", "base", "nodes", "cache", "n", "filter")) {
        schema <- xtx_pending_schema(x)
        if (!is.null(schema)) return(schema[[name]])
    }
    unclass(x)[[1L]]()[[name]]
}

#' @export
`$<-.xtx_pending_remote` <- function(x, name, value) {
    out <- unclass(x)[[1L]]()
    out[[name]] <- value
    out
}

#' @export
`[[.xtx_pending_remote` <- function(x, ...) unclass(x)[[1L]]()[[...]]

#' @export
`[[<-.xtx_pending_remote` <- function(x, ..., value) {
    out <- unclass(x)[[1L]]()
    out[[...]] <- value
    out
}

## The variables that R evaluates are evaluated first, on every row of the
## source, as model.frame() does before it drops rows and takes a subset.
xtx_remote_learn <- function(D, tt, tv, contrasts.arg, xlev, drop_unused, engine) {
    D$terms_full <- tt
    D <- xtx_remote_evaluate(D, engine, tv$calls)
    predvars <- tv$exprs
    for (j in seq_along(D$vars)) {
        v <- D$vars[[j]]
        if (!is.null(v$call)) predvars[[j]] <- v$call
        ## (contrasts given in the formula, as C(g, contr.sum))
        if (!is.null(v$contrasts) && is.null(contrasts.arg[[v$name]])) contrasts.arg[[v$name]] <- v$contrasts
    }
    ## (the levels found before this are not those of the rows now used)
    moved <- !is.null(D$evaluated) || !is.null(D$subset)
    if (!is.null(D$subset)) {
        D$src$select <- xtx_sql_text(D, "where", D$src$select, D$subset)
        D$src$base_table <- NULL
        D$src$label <- paste(D$src$label, "(subset)")
        D$subset <- NULL
    }
    src <- D$src
    sample <- if (D$schema_only) src$proto else xtx_remote_sample(D)
    xlevels <- learned <- list()
    for (v in D$vars) {
        if (v$kind != "factor") next
        lv <- if (src$types[[v$col]] == "factor" && !isTRUE(v$text)) levels(src$proto[[v$col]]) else v$levels
        if (is.null(lv) || drop_unused || isTRUE(v$used)) {
            ## (as.character(x): a character variable, whose levels are the
            ## values that occur, sorted as text)
            ## (factor(x) or as.factor(x) in the formula: also the values only in
            ## rows left out, unless the fit drops unused levels)
            every <- !drop_unused && isTRUE(v$used) && !identical(D$filter, "TRUE")
            rows <- if (every) list(src = D$src, filter = "TRUE") else D
            x <- if (xtx_is_number(D, v)) {
                labels <- if (!moved && !every) v$found
                labels <- labels %||% xtx_number_labels(xtx_remote_numbers(rows, v$col))
                factor(labels, levels = labels)
            } else {
                (if (!every) D$cache$cell_levels[[match(v$name, names(D$vars))]]) %||% xtx_remote_distinct(rows, v$col)[[1L]]
            }
            used <- levels(droplevels(as.factor(if (isTRUE(v$text)) as.character(x) else x)))
            if (!every) learned[[v$name]] <- used
            if (!is.null(v$contrasts) && length(used) < length(lv)) {
                warning(sprintf("contrasts dropped from factor %s due to missing levels", v$name), call. = FALSE)
                if (identical(contrasts.arg[[v$name]], v$contrasts)) contrasts.arg[[v$name]] <- NULL
            }
            lv <- if (is.null(lv)) used else intersect(lv, used)
        }
        xlevels[[v$name]] <- lv
    }
    for (nm in names(xlev)) {
        xlevels[[nm]] <- xlev[[nm]]
    }
    if (!D$schema_only && !nrow(sample)) {
        xtx_no_rows()
    }
    plan <- xtx_plan_formula(
        D$terms_full, sample, contrasts.arg = contrasts.arg, xlev = if (length(xlevels)) xlevels else NULL
    )
    ## (the sample has factors for text: new data in memory must not take the
    ## order of their levels for that of a key, see xtx_groups_variable())
    text <- vapply(D$vars, function(v) {
        v$kind == "factor" && !isTRUE(v$used) && (isTRUE(v$text) || src$types[[v$col]] == "character")
    }, NA)
    plan$data_classes[names(plan$data_classes) %in% names(D$vars)[text]] <- "character"
    if (!is.null(attr(D$terms_full, "predvars"))) {
        ## The variables of this design are columns; those of new data are
        ## computed again, with the parameters learned here.
        attr(tt, "predvars") <- as.call(c(list(as.name("list")), predvars))
        plan <- xtx_new_plan(tt, plan$xlevels, plan$contrasts, NULL, data_classes = plan$data_classes)
    }
    D$plan <- plan
    D$prototype_rows <- sample
    xtx_remote_finish(D, engine, learned)
}

xtx_no_rows <- function() {
    stop(structure(
        class = c("xtx_no_rows", "error", "condition"),
        list(message = "The remote data has no complete rows.", call = NULL)
    ))
}

## A remote design from a specification: score the remote data.
xtx_remote_spec <- function(plan, src, na = "pass") {
    D <- list(src = src, plan = plan, terms_full = plan$terms, response = NULL, na = na)
    tv <- xtx_terms_vars(plan$terms)
    xl <- plan$xlevels
    xtx_remote_check_classes(plan, src, tv, xl)
    env <- environment(plan$terms)
    D$vars <- Map(function(nm, e) xtx_remote_var(nm, e, src$types, D, xl, FALSE, env), tv$names, tv$exprs)
    names(D$vars) <- tv$names
    D$filter <- xtx_remote_filter(D)
    D
}

## Columns of another type than in training (a numeric variable stored as
## text, say): the error of predict.lm(), before anything is built. Only
## plain columns are checked here; variables computed by R expressions are
## checked when the prototype rows are built (xtx_chunk_design()).
xtx_remote_check_classes <- function(plan, src, tv, xl) {
    cl <- plan$data_classes
    if (is.null(cl)) {
        return(invisible())
    }
    m <- list()
    for (j in seq_along(tv$exprs)) {
        e <- tv$exprs[[j]]
        nm <- tv$names[[j]]
        if (!is.name(e) || !as.character(e) %in% names(src$proto) || !nm %in% names(cl)) {
            next
        }
        x <- src$proto[[as.character(e)]]
        ## model.frame() turns a character variable with levels into a factor
        if (is.character(x) && nm %in% names(xl)) {
            x <- factor(x)
        }
        m[[nm]] <- x
    }
    if (length(m)) {
        stats::.checkMFClasses(cl, m)
    }
    invisible()
}

## Model variables that SQL cannot compute (kind "other": in a term, or the
## response) are evaluated in R into columns of a temporary table, which
## becomes the source of the design (xtx_materialize()): a numeric variable
## is then a column (several for a matrix, as poly(x, 2) gives), a factor,
## character or logical one a column of that type. The variables of the
## design (D$vars, and the predvars of D$terms_full) then read these
## columns: nothing evaluates the expression a second time, on other rows.
## With engine = "sql" this is refused; otherwise a message names the first
## such term. (offset() terms in no term stay as they are: a fit or a
## prediction evaluates them.)
xtx_remote_notice <- function(D, tt, engine) {
    tv <- xtx_terms_vars(tt)$names
    fac <- attr(tt, "factors")
    labels <- attr(tt, "term.labels")
    other <- names(D$vars)[vapply(D$vars, function(v) v$kind == "other", NA)]
    in_term <- function(t) intersect(tv[fac[, t] > 0], other)
    used <- unique(unlist(lapply(seq_along(labels), in_term)))
    todo <- intersect(other, c(used, D$response, setdiff(other, tv[attr(tt, "offset")])))
    if (!length(todo)) return(NULL)
    first <- todo[1L]
    what <- "variable"
    if (length(used)) {
        t <- which(vapply(seq_along(labels), function(t) length(in_term(t)) > 0L, NA))[1L]
        first <- in_term(t)[1L]
        what <- "term"
        label <- labels[t]
    } else if (isTRUE(D$response %in% todo)) {
        first <- label <- D$response
        what <- "response"
    } else {
        label <- first
    }
    why <- sprintf("%s `%s` cannot be translated to SQL (%s)", what, label, D$vars[[first]]$reason)
    if (engine == "sql") {
        stop("The SQL engine cannot compute this design: ", why, ".", call. = FALSE)
    }
    xtx_evaluate_in_r(lapply(D$vars[todo], `[[`, "expr"), D$src, environment(tt) %||% globalenv(), why)
    list(todo = todo, what = what, label = label)
}

## `calls`: the calls of the variables in the formula, when the design
## learns the parameters of their transformations.
xtx_remote_evaluate <- function(D, engine, calls = NULL) {
    tt <- D$terms_full
    notice <- D$notice %||% xtx_remote_notice(D, tt, engine)
    if (is.null(notice)) return(D)
    D$notice <- NULL
    idx <- match(notice$todo, names(D$vars))
    cols <- paste0(xtx_free_prefix(D$src, "__xtx_var"), idx)
    xl <- names(D$plan$xlevels)
    cl <- D$plan$data_classes
    src <- xtx_materialize(
        D$src,
        stats::setNames(lapply(D$vars[idx], function(v) v$expr), cols),
        environment(tt) %||% globalenv(),
        chunk_size = D$chunk_size,
        model = stats::setNames(
            lapply(idx, function(j) {
                v <- D$vars[[j]]
                list(
                    inputs = v$inputs,
                    factor = v$name %in% xl,
                    label = v$name,
                    class = if (v$name %in% names(cl)) cl[v$name],
                    call = calls[[j]]
                )
            }),
            cols
        )
    )
    D$src <- src
    info <- attr(src, "model")
    predvars <- xtx_terms_vars(tt)$exprs
    for (i in seq_along(idx)) {
        v <- D$vars[[idx[i]]]
        f <- info[[cols[i]]]
        v$evaluated <- v$reason
        v$reason <- NULL
        v$kind <- f$kind
        v$inputs <- f$cols
        v[c("levels", "contrasts", "call")] <- f[c("levels", "contrasts", "call")]
        if (f$kind == "numeric") {
            v$sql <- xtx_sql_number(f$cols)
            v[["k"]] <- length(f$cols)
        } else {
            v$col <- f$cols
        }
        v$expr <- predvars[[idx[i]]] <- xtx_evaluated_expr(f)
        D$vars[[idx[i]]] <- v
    }
    attr(D$terms_full, "predvars") <- as.call(c(list(as.name("list")), predvars))
    D$filter <- xtx_remote_filter(D)
    D$evaluated <- sprintf("%s `%s` is evaluated in R", notice$what, notice$label)
    D
}

## The value of an evaluated variable (the info of xtx_eval_model()) as an
## expression over its columns: a matrix has its column names, a factor its
## levels, which the text of its column does not give.
xtx_evaluated_expr <- function(f) {
    cols <- lapply(f$cols, as.name)
    if (!is.null(f$levels)) {
        as.call(list(base::factor, cols[[1L]], levels = f$levels, ordered = f$ordered))
    } else if (f$matrix) {
        as.call(c(list(xtx_evaluated_matrix, f$names), cols))
    } else {
        cols[[1L]]
    }
}

xtx_evaluated_matrix <- function(names, ...) matrix(c(...), ncol = ...length(), dimnames = list(NULL, names))

## Levels, columns, term structures.
xtx_remote_finish <- function(D, engine, learned = list()) {
    sample <- D$prototype_rows
    D$prototype_rows <- NULL
    source <- D$src$select
    filter <- D$filter
    D <- xtx_remote_evaluate(D, engine)
    plan <- D$plan
    xl <- plan$xlevels
    ## levels of the factors, and new levels (as model.frame() reports them)
    for (j in seq_along(D$vars)) {
        v <- D$vars[[j]]
        if (v$kind == "logical") {
            D$vars[[j]]$levels <- c("FALSE", "TRUE")
        }
        if (v$kind != "factor") {
            next
        }
        lv <- xl[[v$name]]
        if (is.null(lv) && !is.null(D$plan$model)) {
            xtx_stop_levels(v$name)
        }
        D$vars[[j]]$levels <- lv
        ## No second DISTINCT when the plan kept exactly the levels just
        ## read from these complete rows. Scoring new data still validates.
        if (isTRUE(D$schema_only)) next
        if (!is.null(lv) && identical(learned[[v$name]], lv) &&
            identical(source, D$src$select) && identical(filter, D$filter)) next
        x <- if (xtx_is_number(D, v)) {
            xtx_number_labels(xtx_remote_numbers(D, v$col))
        } else {
            xtx_remote_distinct(D, v$col)[[1L]]
        }
        if (isTRUE(v$text)) {
            x <- as.character(x)
        }
        xi <- if (is.factor(x)) x[, drop = TRUE] else as.factor(x)
        nxl <- levels(xi)
        m <- is.na(match(nxl, lv))
        if (any(m)) {
            stop(
                sprintf(
                    ngettext(length(m), "factor %s has new level %s", "factor %s has new levels %s"),
                    v$name,
                    paste(nxl[m], collapse = ", ")
                ),
                call. = FALSE
            )
        }
    }
    if (is.null(sample) || !identical(source, D$src$select) || !identical(filter, D$filter)) {
        sample <- xtx_remote_sample(D)
        D$schema_only <- FALSE
    }
    proto <- xtx_chunk_design(D, sample)$design
    D$assign <- if (is.null(proto$setup)) attr(proto$dense, "assign") else proto$setup$assign
    D$colnames <- colnames(proto)
    D$p <- length(D$colnames)
    D$cache <- D$cache %||% new.env(parent = emptyenv())
    if (isTRUE(D$schema_only)) {
        D["n"] <- list(NULL) # keep $n from partially matching $na
    } else {
        D$n <- if (nrow(sample) < XTX_SAMPLE_LIMIT) as.numeric(nrow(sample)) else
            as.numeric(xtx_query(D, xtx_sql_count(D, D$src$select, D$filter))$n)
    }
    D$schema_only <- NULL
    ## identifies the design through copies with scaled rows
    D$id <- D$id %||% xtx_tmp_name("xtx")
    D$terms <- xtx_remote_terms(D)
    D$engine <- "sql"
    D <- xtx_sql_prepare(D, proto$setup)
    class(D) <- "xtx_remote"
    D
}

## All copies on the same rows share the count, including derived columns.
## Another count than before: the rows are not those of the earlier results.
xtx_remote_set_n <- function(D, n) {
    n <- as.numeric(n)
    cache <- D$cache
    known <- cache$n %||% D$n
    if (!is.null(known) && !identical(as.numeric(known), n)) {
        stop(
            sprintf(
                "The remote data gave %s rows, and %s before: it changed, or its source gives other rows each time it is read. Build the design again, on a table.",
                xtx_fmt_count(n), xtx_fmt_count(known)
            ),
            call. = FALSE
        )
    }
    if (is.environment(cache)) cache$n <- n
    n
}

xtx_remote_rows <- function(D) {
    n <- D$cache$n %||% D$n
    if (!is.null(n)) return(n)
    ## Never recurse into a busy driver to print dimensions in an error.
    if (!is.null(xtx_graph_context$busy) && identical(xtx_graph_context$busy, xtx_con(D))) return(NA_real_)
    xtx_remote_set_n(D, xtx_query(D, xtx_sql_count(D, D$src$select, D$filter))$n)
}

## Distinct values of columns, in the rows used.
xtx_remote_distinct <- function(D, cols) {
    xtx_query(D, xtx_sql_distinct(D, D$src$select, D$filter, cols))
}

## A factor of numbers that R reads as double (BIGINT, DOUBLE, DECIMAL, ...),
## which DuckDB groups. The database writes its keys, the digits of the
## whole values, exact beyond 2^53; the labels are those of factor() in R:
## "1e+05" for 100000.
xtx_is_number <- function(D, v) {
    identical(v$kind, "factor") && identical(D$src$types[[v$col]], "double")
}

xtx_remote_numbers <- function(D, col) {
    xtx_query(D, xtx_sql_text(D, "numbers", D$src$select, D$filter, col))$v
}

xtx_number_labels <- function(keys) {
    x <- as.numeric(keys)
    ifelse(abs(x) < 1e15, as.character(x), keys)
}

## R reads BIGINT as double, which merges neighbours above 2^53. The database
## keeps them apart, so only rows brought to R would be wrong.
xtx_check_rows <- function(D) {
    for (v in D$vars) {
        if (xtx_is_number(D, v) && any(abs(as.numeric(v$levels)) >= 2^53)) {
            stop(
                sprintf(
                    "The rows of `%s` cannot be read in R, which rounds whole numbers above 2^53: cast `%s` to VARCHAR in the source.",
                    v$name,
                    v$col
                ),
                call. = FALSE
            )
        }
    }
}

## The columns that the model variables read.
xtx_remote_inputs <- function(D) {
    unique(unlist(lapply(D$vars, function(v) v$inputs)))
}

XTX_SAMPLE_LIMIT <- 2000L
xtx_remote_sample <- function(D) {
    xtx_db_columns(xtx_query(D, xtx_chunk_sql(D, xtx_remote_inputs(D), XTX_SAMPLE_LIMIT)))
}

## Terms of the design: their variables, and whether SQL computes them
## (`sql_ok`; otherwise `reason` says why a variable was evaluated in R).
xtx_remote_terms <- function(D) {
    tt <- D$plan$terms
    fac <- attr(tt, "factors")
    labels <- attr(tt, "term.labels")
    ## rows of `factors` are the variables, in order
    pv <- xtx_terms_vars(tt)$names
    out <- list()
    if (attr(tt, "intercept") == 1L && !isTRUE(D$plan$drop_intercept)) {
        out[[1L]] <- list(index = 0L, label = "(Intercept)", vars = integer(), sql_ok = TRUE, reason = NULL)
    }
    for (t in seq_along(labels)) {
        vnames <- pv[fac[, t] > 0]
        L <- prod(vapply(D$vars[vnames], function(v) max(1L, length(v$levels)), 1L))
        if (L * sum(D$assign == t) > the$table_cap) {
            stop(
                sprintf(
                    "Term `%s` has %s combined levels: too many for a remote design (for a factor with many levels, use fixed effects: y ~ x | f).",
                    labels[t],
                    format(L, big.mark = ",")
                ),
                call. = FALSE
            )
        }
        reason <- unlist(lapply(D$vars[vnames], function(v) v$evaluated))[1L]
        out[[length(out) + 1L]] <- list(
            index = t,
            label = labels[t],
            vars = match(vnames, names(D$vars)),
            sql_ok = is.null(reason),
            reason = if (!is.null(reason)) unname(reason)
        )
    }
    out
}

#' @export
print.xtx_remote <- function(x, ...) {
    cat(sprintf("<remote design_matrix: %s rows x %d columns>\n", xtx_fmt_count(xtx_remote_rows(x)), x$p))
    cat("source: ", x$src$label, "\n", sep = "")
    if (!is.null(x$scale)) {
        cat("rows scaled by: ", x$scale, "\n", sep = "")
    }
    if (is.null(x$evaluated)) {
        cat("engine: sql (all terms pushed down)\n")
    } else {
        cat(sprintf("engine: sql, on columns computed in R (%s)\n", x$evaluated))
    }
    xtx_print_columns(x$colnames)
    invisible(x)
}

xtx_fmt_count <- function(n) format(n, big.mark = ",", scientific = FALSE, trim = TRUE)

#' @export
dim.xtx_remote <- function(x) {
    graph <- xtx_graph_context$current
    if (!is.null(graph) && is.null(xtx_nrows(x))) {
        return(xtx_graph_add(graph, "remote_dim", dim, list(x), TRUE))
    }
    c(xtx_remote_rows(x), x$p)
}

#' @export
dimnames.xtx_remote <- function(x) list(NULL, x$colnames)


## Columns of the remote data that must be numeric (double, integer or
## logical).
xtx_numeric_cols <- function(D, cols) {
    for (col in cols) {
        if (!D$src$types[[col]] %in% c("double", "integer", "logical")) {
            stop(sprintf("Column `%s` is not numeric.", col), call. = FALSE)
        }
    }
}

## A column name argument (y, weights, group): check and quote.
xtx_remote_column <- function(D, x, what, several = FALSE) {
    if (several) {
        checkmate::assert_character(x, min.len = 1L, any.missing = FALSE, .var.name = what)
    } else {
        checkmate::assert_string(x, .var.name = what)
    }
    miss <- setdiff(x, names(D$src$types))
    if (length(miss)) {
        stop(
            sprintf("`%s`: no column %s in the remote data.", what, paste0("`", miss, "`", collapse = ", ")),
            call. = FALSE
        )
    }
    x
}

## Columns of a remote design as SQL expressions over its source `s`, the
## one form in which the products take them: from the names of columns of
## the remote data, a DBI::SQL() expression over them (checked here), or
## remote columns of the fitting core (primitives.R; the design then has
## their nodes in its source). Returns list(D = the design to use, sql, names).
## `numeric`: named columns must be numeric.
xtx_remote_cols <- function(D, x, what, several = FALSE, numeric = TRUE) {
    if (xtx_is_column(x)) {
        return(list(D = xtx_design_with(D, x, short = FALSE), sql = unclass(x)$sql, names = NULL))
    }
    if (inherits(x, "SQL")) {
        checkmate::assert_string(as.character(x), .var.name = what)
        e <- sprintf("(%s)", as.character(x))
        sql <- xtx_sql_text(D, "rows", D$src$select, "TRUE", e, NULL, 0)
        tryCatch(xtx_query(D, sql), error = function(err) {
            stop(sprintf("`%s`: invalid SQL expression: %s", what, conditionMessage(err)), call. = FALSE)
        })
        return(list(D = D, sql = e, names = as.character(x)))
    }
    xtx_remote_column(D, x, what, several)
    if (numeric) {
        xtx_numeric_cols(D, x)
    }
    sql <- xtx_sql_fn("column", x)
    if (what %in% c("key", "group")) {
        binary <- xtx_binary_keys(D, x)
        sql[binary] <- sprintf('%s COLLATE "binary"', sql[binary])
    }
    list(D = D, sql = sql, names = x)
}

## The design over the same rows, with extra columns `exprs` (named SQL
## expressions over the columns of the source) added to the source.
xtx_remote_extend <- function(D, exprs, what = "expression") {
    con <- xtx_con(D)
    select <- xtx_sql_text(D, "items", D$src$select, sprintf("(%s)", exprs), names(exprs))
    schema <- xtx_sql_fn("schema", select)
    proto <- tryCatch(xtx_db_columns(xtx_db_get(con, schema)), error = function(e) {
        stop(sprintf("`%s`: invalid SQL expression: %s", what, conditionMessage(e)), call. = FALSE)
    })
    ## (the nodes of the design are in the select extended)
    D$src$select <- select
    D$base <- NULL
    D$nodes <- NULL
    D$src$proto <- proto
    D$src$types <- vapply(proto, xtx_col_type, "")
    ## the extra columns are not in the base table: batches read a copy
    D$src$base_table <- NULL
    D
}

## The product of row scales (SQL expressions, or NULL), or NULL.
xtx_sql_times <- function(...) {
    w <- c(...)
    if (length(w)) paste(sprintf("(%s)", w), collapse = " * ")
}

## X'X of a remote design (rows possibly scaled) and, with the remote
## columns Y, X'Y, from one scan: list(xtx, xty). (Without Y,
## crossprod(x), and xty NULL.)
xtx_remote_gram_xty <- function(x, Y = NULL) {
    if (is.null(Y) || (!xtx_is_column(Y) && !length(Y))) {
        return(list(xtx = crossprod(x), xty = NULL))
    }
    yc <- xtx_remote_cols(x, Y, "y")
    sc <- yc$D$scale
    xtx_sql_moments(
        xtx_remote_unscaled(yc$D), yc$sql, wy = sc, response_gram = FALSE, scales = c(sc, sc)
    )[c("xtx", "xty")]
}

#' @export
print.xtx_remote_table <- function(x, ...) {
    cat(sprintf(
        "<remote table \"%s\">: read it with as.data.frame(), or query it on attr(, \"connection\")\n",
        unclass(x)[1L]
    ))
    invisible(x)
}

#' @export
as.data.frame.xtx_remote_table <- function(x, ...) {
    con <- xtx_db(attr(x, "connection"))
    xtx_db_get(con, xtx_sql_fn("table", xtx_db_quote(con, unclass(x)[1L])))
}

#' @export
`%*%.xtx_remote` <- function(x, y) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer("%*%", list(x, y)))
    }
    if (!inherits(x, "xtx_remote")) {
        return(xtx_left_mult(x, y))
    }
    ## a remote column (design_column), as a vector in memory
    k <- if (is.matrix(y)) ncol(y) else 1L
    lab <- if (k == 1L) ".fitted" else colnames(y)
    if (k > 1L && (is.null(lab) || anyNA(lab) || any(lab == "") || anyDuplicated(lab))) {
        lab <- paste0(".fitted", seq_len(k))
    }
    xtx_column_label(xtx_column_name(xtx_p_mult(x, y), colnames(y)), lab)
}

## Scaled rows, as `w * D` for a design in memory: the scale is a SQL
## expression over the columns of the remote data (a number, a column
## name, or a DBI::SQL() expression), kept unevaluated in `x$scale`.
xtx_remote_scale_sql <- function(D, s, op, what = "scale") {
    if (inherits(s, "SQL")) {
        checkmate::assert_string(as.character(s), .var.name = what)
        e <- sprintf("(%s)", as.character(s))
    } else if (is.character(s)) {
        xtx_numeric_cols(D, xtx_remote_column(D, s, what))
        e <- xtx_sql_number(s)
    } else if (is.numeric(s) && length(s) == 1L && is.null(dim(s))) {
        e <- xtx_sql_double(s)
    } else {
        stop(
            "A remote design can only be scaled by a number, the name of a column or a DBI::SQL() expression.",
            call. = FALSE
        )
    }
    if (op == "/") {
        e <- sprintf("(%s / %s)", xtx_sql_double(1), e)
    }
    out <- if (is.null(D$scale)) e else sprintf("%s * %s", D$scale, e)
    ## check the expression now
    xtx_remote_extend(D, c(`__xtx_scale` = out), what)
    ## Keep the last multiplication available for crossprod(x, w * y).
    ## The product of the weight and y's scale may be out of range.
    if (!is.null(D$scale) && op == "*") attr(out, "operands") <- c(D$scale, e)
    out
}

## A remote design (or columns of one) with its rows scaled by the weights
## of crossprod(x, y, weights = w): the name of a column, a DBI::SQL()
## expression or a remote column of the design, as `w * D` takes them (a
## number is not a weight per row: Python refuses it too).
xtx_remote_weighted <- function(D, weights) {
    if (xtx_is_sub(D)) {
        return(xtx_sub(xtx_remote_weighted(xtx_sub_of(D), weights), xtx_sub_cols(D)))
    }
    if (xtx_is_column(weights)) {
        if (xtx_ncols(weights) != 1L) {
            stop("`weights` must be one column.", call. = FALSE)
        }
        return(xtx_p_scale(D, weights))
    }
    if (!is.character(weights)) {
        stop(
            "For a remote design, `weights` must be a column name, a DBI::SQL() expression or a remote column of the design.",
            call. = FALSE
        )
    }
    D$scale <- xtx_remote_scale_sql(D, weights, "*", "weights")
    D
}

#' @export
Ops.xtx_remote <- function(e1, e2) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer(.Generic, if (missing(e2)) list(e1) else list(e1, e2)))
    }
    op <- .Generic
    if (nargs() == 1L) {
        if (op == "+") {
            return(e1)
        }
        if (op == "-") {
            e1$scale <- xtx_remote_scale_sql(e1, -1, "*")
            return(e1)
        }
    } else if (op %in% c("*", "/")) {
        d1 <- inherits(e1, "xtx_remote")
        d2 <- inherits(e2, "xtx_remote")
        if (d1 && d2) {
            stop(sprintf("`%s` between two remote designs is not supported.", op), call. = FALSE)
        }
        if (op == "/" && d2) {
            stop("Only `design / scale` is supported, with the design first.", call. = FALSE)
        }
        D <- if (d1) e1 else e2
        s <- if (d1) e2 else e1
        ## (a remote column of the design, as `e * D` or `D / w`: the design
        ## moves to the column's frame, see xtx_p_scale(); tapx)
        if (xtx_is_column(s)) {
            if (xtx_ncols(s) != 1L) {
                stop("A remote design is scaled by a column with one column.", call. = FALSE)
            }
            return(xtx_p_scale(D, if (op == "/") 1 / s else s))
        }
        D$scale <- xtx_remote_scale_sql(D, s, op)
        return(D)
    } else if (op %in% c("+", "-")) {
        out <- xtx_ops_columns(op, e1, e2)
        if (!is.null(out)) {
            return(out)
        }
    }
    stop(sprintf("`%s` is not supported for remote designs.", op), call. = FALSE)
}

## `col * D` and `D * col` with a remote column (design_column) and a
## remote design: both classes have Ops methods, so R asks which one to use
## (base::chooseOpsMethod(), R >= 4.3): the design's, which scales rows.
#' @export
chooseOpsMethod.xtx_remote <- function(x, y, mx, my, cl, reverse) inherits(y, "xtx_column")

## The design without its row scale.
xtx_remote_unscaled <- function(D) {
    if (!is.null(xtx_pending_schema(D))) return(D)
    D$scale <- NULL
    D
}

## Is `b` the same remote design as `a` (up to the row scale)?
xtx_remote_same <- function(a, b) identical(a$id, b$id)

#' @export
as.matrix.xtx_remote <- function(x, force = FALSE, ...) as.matrix(xtx_remote_collect(x, force))

#' @method crossprod xtx_remote
#' @export
crossprod.xtx_remote <- function(x, y = NULL, ...) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer_cross(sys.call(), c(list(x), if (!missing(y)) list(y), list(...)), parent.frame()))
    }
    ## crossprod() is a primitive: its dispatch drops argument names, so
    ## that `crossprod(D, weights = "w")` arrives as `y = "w"`: they are
    ## read from the call (`by` is refused there for a remote design)
    a <- xtx_crossprod_args(sys.call(), c(list(x), if (!missing(y)) list(y), list(...)), parent.frame())
    if (!is.null(a)) {
        return(xtx_crossprod_by(a$x, a$y, a$by, a$groups, a$max_size, a$weights))
    }
    if (xtx_is_column(x)) {
        return(t(crossprod(y, x)))
    }
    if (!inherits(x, "xtx_remote")) {
        stop(
            "Only `crossprod(design)`, `crossprod(design, design)` and `crossprod(design, \"column\")` are supported, with a design first.",
            call. = FALSE
        )
    }
    if (is.null(y) || inherits(y, "xtx_remote")) {
        ## X' diag(s_x s_y) X
        if (!is.null(y) && !xtx_remote_same(x, y)) {
            stop("`crossprod(x, y)` of remote designs needs the same design, possibly with scaled rows.", call. = FALSE)
        }
        ## (scales can read nodes: the products of the fit)
        if (!is.null(y)) {
            x <- xtx_design_with(x, y, short = FALSE)
        }
        right <- if (is.null(y)) x$scale else y$scale
        left <- x$scale
        if (is.null(attr(right, "operands")) && !is.null(attr(left, "operands"))) {
            right <- left
            left <- y$scale
        }
        operands <- attr(right, "operands")
        if (!is.null(left) && !is.null(operands) && !identical(left, right)) {
            return(xtx_sql_moments(
                xtx_remote_unscaled(x), w = operands[2L], scales = c(left, operands[1L])
            )$xtx)
        }
        scales <- c(left, right)
        ## One scale is an ordinary weight. With two, scale each column
        ## separately so their product need not be representable.
        if (length(scales) == 2L) return(xtx_sql_moments(xtx_remote_unscaled(x), scales = scales)$xtx)
        return(xtx_sql_moments(xtx_remote_unscaled(x), w = xtx_sql_times(scales))$xtx)
    }
    ## X' diag(s_x) Y for columns: names, a DBI::SQL() expression, or the
    ## remote columns of the fitting core (primitives.R)
    if (!xtx_is_column(y) && !inherits(y, "SQL") && !is.character(y)) {
        stop(
            "For a remote design, `y` must be another remote design, column names or a DBI::SQL() expression.",
            call. = FALSE
        )
    }
    yc <- xtx_remote_cols(x, y, "y", several = TRUE)
    out <- xtx_sql_moments(xtx_remote_unscaled(yc$D), yc$sql, yc$D$scale, gram = FALSE, response_gram = FALSE)$xty
    colnames(out) <- yc$names %||% colnames(y)
    out
}

xtx_remote_colsums <- function(x, by, mean, weights = NULL) {
    if (!is.null(weights)) {
        x <- xtx_design_with(x, weights)
        weights <- xtx_column_arith(weights)
    }
    g <- if (!is.null(by)) xtx_remote_group(x, by)
    if (!is.null(g)) x <- g$D
    xtx_sql_colsums(xtx_remote_unscaled(x), g, x$scale, mean, weights = weights)
}

## The groups of a grouping for xtx_sql_colsums(): list(D = the design with
## the nodes that the key reads, sql, name, bare). Several keys: their codes.
xtx_remote_group <- function(x, by) {
    xtx_groups_design(x, by)
    cache <- attr(by, "group_cache")
    several <- length(cache$names) > 1L
    c(xtx_remote_cols(x, if (several) by$codes else xtx_groups_key(by), "group")[c("D", "sql")],
      list(name = if (!several) cache$names, bare = cache$bare))
}

setOldClass(c("xtx_pending_remote", "xtx_remote"))

#' @rdname design_methods
#' @export
setMethod("colSums", "xtx_remote", function(x, na.rm = FALSE, dims = 1, ...) {
    if (!is.null(xtx_graph_context$current)) return(xtx_defer("colSums", list(x, na.rm = na.rm, dims = dims, ...), TRUE))
    xtx_no_extra_args("colSums", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_remote_colsums(x, NULL, FALSE)
})

#' @rdname design_methods
#' @export
setMethod("colMeans", "xtx_remote", function(x, na.rm = FALSE, dims = 1, ...) {
    if (!is.null(xtx_graph_context$current)) return(xtx_defer("colMeans", list(x, na.rm = na.rm, dims = dims, ...), TRUE))
    xtx_no_extra_args("colMeans", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_remote_colsums(x, NULL, TRUE)
})

#' @rdname design_methods
#' @export
setMethod("rowSums", "xtx_remote", function(x, na.rm = FALSE, dims = 1, ...) {
    xtx_no_extra_args("rowSums", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_column_label(xtx_p_mult(x, rep(1, x$p)), ".rowsum")
})

#' @rdname design_methods
#' @export
setMethod("rowMeans", "xtx_remote", function(x, na.rm = FALSE, dims = 1, ...) {
    xtx_no_extra_args("rowMeans", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_column_label(xtx_p_mult(x, rep(1 / x$p, x$p)), ".rowmean")
})

## The rows of a remote design where a logical remote column, or a
## DBI::SQL() predicate over its data, is TRUE (see xtx_p_subset()). Numeric
## indices are refused: remote rows have no order.
#' @rdname design_methods
#' @export
`[.xtx_remote` <- function(x, i, j, ..., drop = FALSE) {
    if (!missing(i)) {
        if (is.numeric(i) || is.logical(i)) {
            stop(
                "Rows of a remote design are selected by a DBI::SQL() predicate or a logical remote column, not by position: remote rows have no order.",
                call. = FALSE
            )
        }
        x <- xtx_p_subset(x, i)
    }
    if (missing(j)) {
        return(x)
    }
    xtx_sub(x, xtx_col_index(j, colnames(x), x$p))
}

## A sparse matrix of the collected rows, with the guard of as.matrix().
setAs("xtx_remote", "CsparseMatrix", function(from) as(xtx_remote_collect(from), "CsparseMatrix"))
setAs("xtx_remote", "dgCMatrix", function(from) as(xtx_remote_collect(from), "CsparseMatrix"))

## The in-memory design of the rows of a remote design, refused above
## getOption("xtx.remote_max_rows", 1e5) rows unless force.
xtx_remote_collect <- function(x, force = FALSE) {
    max_rows <- getOption("xtx.remote_max_rows", 1e5)
    if (!isTRUE(force) && nrow(x) > max_rows) {
        stop(
            sprintf(
                "The remote design has %s rows (more than %s): use `force = TRUE`, or raise the option `xtx.remote_max_rows`, to collect it in memory.",
                xtx_fmt_count(nrow(x)),
                xtx_fmt_count(max_rows)
            ),
            call. = FALSE
        )
    }
    xtx_check_rows(x)
    sc <- x$scale
    x <- xtx_remote_unscaled(x)
    cols <- xtx_remote_inputs(x)
    if (!is.null(sc)) {
        sn <- xtx_free_prefix(x$src, "__xtx_scale")
        x <- xtx_remote_extend(x, stats::setNames(sc, sn), "scale")
        cols <- c(cols, sn)
    }
    chunk <- xtx_db_columns(xtx_query(x, xtx_chunk_sql(x, cols)))
    cd <- xtx_chunk_design(x, chunk)
    if (is.null(sc)) cd$design else chunk[[sn]][cd$keep] * cd$design
}

#' @rdname design_methods
#' @export
summary.xtx_remote <- function(object, sql = FALSE, ...) {
    x <- object
    checkmate::assert_flag(sql)
    tab <- data.frame(
        term = vapply(x$terms, function(t) t$label, ""),
        sql = vapply(x$terms, function(t) t$sql_ok, NA),
        reason = vapply(x$terms, function(t) t$reason %||% "", ""),
        stringsAsFactors = FALSE
    )
    attr(tab, "engine") <- if (is.null(x$evaluated)) {
        "sql"
    } else {
        sprintf("sql, on columns computed in R (%s)", x$evaluated)
    }
    attr(tab, "scale") <- x$scale
    if (sql) {
        attr(tab, "sql") <- c(
            paste0("-- model variables\n", xtx_sql_base(x)),
            paste0("-- crossprod\n", xtx_sql_moments(x, sql_only = TRUE))
        )
    }
    class(tab) <- c("summary.xtx_remote", class(tab))
    tab
}

#' @export
print.summary.xtx_remote <- function(x, ...) {
    cat("engine: ", attr(x, "engine"), "\n", sep = "")
    if (!is.null(attr(x, "scale"))) {
        cat("rows scaled by: ", attr(x, "scale"), "\n", sep = "")
    }
    sql <- attr(x, "sql")
    tab <- x
    attr(tab, "engine") <- attr(tab, "sql") <- attr(tab, "scale") <- NULL
    class(tab) <- "data.frame"
    print(tab, row.names = FALSE)
    for (q in sql) {
        cat("\n", q, "\n", sep = "")
    }
    invisible(x)
}

## ---- the in-memory design of rows read from the database ----

## The query reading columns of the rows used, or of `limit` of them (-1: all).
xtx_chunk_sql <- function(D, cols, limit = -1L) {
    xtx_sql_text(D, "rows", D$src$select, D$filter, xtx_sql_fn("column", cols), NULL, limit)
}

## The in-memory design of rows read from the database (a sample for the
## prototype of a design, or all of them for as.matrix()): rows with a
## missing model variable (response included) are dropped, as na.omit()
## drops them, unless the design keeps them (na.pass).
## Returns list(design, keep = rows of the chunk kept, y = response).
xtx_chunk_design <- function(D, chunk) {
    plan <- D$plan
    na <- if (identical(D$na, "pass")) stats::na.pass else stats::na.omit
    mf <- design_frame(D$terms_full, chunk, xlev = plan$xlevels, na.action = na)
    ## variables of another type than in training: the error of predict.lm()
    if (!is.null(plan$data_classes)) {
        stats::.checkMFClasses(plan$data_classes, mf)
    }
    if (!is.null(plan$model)) {
        xtx_check_levels(plan, mf)
    }
    design <- design_matrix(plan$terms, mf, contrasts.arg = plan$contrasts)
    if (isTRUE(plan$drop_intercept)) {
        design <- xtx_drop_intercept(design)
    }
    xtx_check_columns(plan, design)
    omit <- attr(mf, "na.action")
    keep <- seq_len(nrow(chunk))
    if (length(omit)) {
        keep <- keep[-omit]
    }
    y <- if (is.null(D$response)) NULL else unname(stats::model.response(mf))
    list(design = design, keep = keep, y = y)
}
