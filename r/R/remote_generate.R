## The statements of remote designs are written by the SQL generator of the C
## core (core/sql.c, Kata m6nd), which Python calls too: this file turns a
## design D into the description it takes (plain vectors) and runs what comes
## back. The generator knows the text of the base statement, the scan,
## GROUPING SETS, and (Kata wby8) the na.pass conditions and
## DISTINCT/count queries; the translation of
## expressions and the filter's variables stay in R (predictions are the core's
## too, Kata h7xr: xtx_sql_predict()).

## Identifiers, always quoted.
xtx_qi <- function(D, x) {
    x <- as.character(x)
    if (anyNA(x)) {
        stop("Cannot quote a missing name", call. = FALSE)
    }
    .Call(C_xtx_c_sql_quote, enc2utf8(x))
}

xtx_sql_kind <- function(kind) match(kind, c("factor", "logical", "numeric"), 4L)

xtx_sql_coltype <- function(type) {
    if (is.null(type)) {
        return(0L)
    }
    if (identical(type, "logical")) {
        1L
    } else if (type %in% c("character", "factor")) {
        2L
    } else {
        0L
    }
}

## A database collation can merge distinct factor levels or group keys.
## DuckDB supports COLLATE on VARCHAR only. Other backends use dialect.c.
xtx_binary_keys <- function(D, cols) {
    if (xtx_is_db(xtx_con(D)) || is.null(D$src$types)) return(rep(FALSE, length(cols)))
    D$src$types[cols] %in% "character"
}

## Certify only a direct cast of a DuckDB integer. The R prototype cannot
## distinguish a DECIMAL or BIGINT returned as double from an arbitrary DOUBLE.
xtx_sql_var_type <- function(D, v) {
    types <- D$src$types
    if (identical(v$kind, "factor") && !xtx_is_db(xtx_con(D))) {
        ## XTX_SQL_COL_BINARY, _INTEGER, _NUMBER, _TEXT
        return(switch(types[[v$col]], character = 4L, integer = 5L, double = 6L, factor = 2L, 0L))
    }
    if (identical(v$kind, "numeric") && is.name(v$expr)) {
        nm <- as.character(v$expr)
        if (isTRUE(types[nm] == "integer") && !xtx_is_db(xtx_con(D)) &&
            identical(v$sql, xtx_sql_number(nm))) {
            return(3L) # XTX_SQL_COL_BOUNDED
        }
    }
    xtx_sql_coltype(if (!is.null(v$col)) types[[v$col]])
}

## The description of the design for the generator: its source and filter,
## variables (kind, column, type of the column, levels, the SQL of each numeric
## column) and, unless `parts` is FALSE, the parts of the terms (factors S,
## numeric columns M, strides, number of design columns).
xtx_sql_args <- function(D, parts = TRUE) {
    vars <- D$vars
    st <- if (parts) D$sql_terms
    list(
        D$src$select,
        D$filter,
        vapply(vars, function(v) xtx_sql_kind(v$kind), 1L, USE.NAMES = FALSE),
        vapply(vars, function(v) as.character(v$col %||% NA_character_), "", USE.NAMES = FALSE),
        vapply(vars, function(v) xtx_sql_var_type(D, v), 1L, USE.NAMES = FALSE),
        vapply(vars, function(v) length(v$levels), 1L, USE.NAMES = FALSE),
        lapply(vars, function(v) if (identical(v$kind, "numeric")) as.character(v$sql)),
        lapply(st, function(t) as.integer(t$S)),
        lapply(st, function(t) as.character(t$M)),
        lapply(st, function(t) as.numeric(t$strides)),
        vapply(st, function(t) length(t$cols), 1L, USE.NAMES = FALSE),
        xtx_dialect(D)
    )
}

## Names, in the base query, of the numeric columns of variables j (with
## k columns each): column u of a matrix variable is __xtx_v<j>_<u>.
xtx_sql_vnames <- function(j, k, u) {
    n <- max(length(j), length(u))
    .Call(C_xtx_c_sql_vnames, rep_len(as.integer(j), n), rep_len(as.integer(k), n), rep_len(as.integer(u), n))
}

## The query computing, for each row used, the factor keys (__xtx_c<j>) and
## numeric variables (__xtx_v<j>), plus `extra`: named SQL expressions over
## the source `s` (the responses, weights and groups of a product), each
## computed as a column of that name (doubles, except those in `asis`).
## The key of a factor or logical variable is its column as stored (no
## join to a table of codes: GROUP BY over a raw column is cheapest), and
## xtx_sql_decode() turns the keys of a small aggregated result into codes;
## the code of a variable as SQL, where a row needs it, is the core's (xtx_sqlpred_*()).
xtx_sql_base <- function(D, extra = character(), asis = character()) {
    nm <- names(extra) %||% character()
    .Call(C_xtx_c_sql_base, xtx_sql_args(D, parts = FALSE), nm, as.character(extra), nm %in% asis)
}

## A function of SQL expressions (character vectors, one per column), as the
## core writes it (xtx_sql_fn() in core/sqltext.c).
xtx_sql_fn <- function(fn, ..., .once = FALSE) {
    args <- list(...)
    n <- if (all(lengths(args))) max(lengths(args)) else 0L
    args <- vapply(args, function(a) rep_len(as.character(a), n), character(n))
    dim(args) <- c(n, ...length())
    op <- if (.once) "fn_once" else "fn"
    vapply(seq_len(n), function(i) .Call(C_xtx_c_sql_text, op, list(fn, args[i, ])), "")
}

## Guarded logs can bind their argument once in DuckDB.
xtx_sql_log <- function(con, fn, ...) xtx_sql_fn(fn, ..., .once = !xtx_is_db(con))

## R compares text by value even when a DuckDB column ignores case.
xtx_sql_string <- function(con, x) {
    xtx_sql_fn(if (xtx_is_db(con)) "text" else "binary_text", x)
}

## Columns of the source `s`, by their names, as numbers.
xtx_sql_number <- function(names) xtx_sql_fn("double", xtx_sql_fn("column", names))

## Numbers as constants, exactly; and the constants of a list, numbers or
## strings, in one text.
xtx_sql_double <- function(x) vapply(as.double(x), xtx_sql_list, "")
xtx_sql_list <- function(x) {
    if (is.character(x)) xtx_sql_text(NULL, "constants", x) else xtx_sql_text(NULL, "constants", NULL, as.double(x))
}

## A comparison of R between two SQL expressions, NULL where one is missing
## (xtx_sql_condition() in core/sqltext.c). `nan_a`, `nan_b`: can it be NaN?
xtx_sql_compare <- function(op, a, b, nan_a = FALSE, nan_b = FALSE) {
    args <- data.frame(a, nan_a, b, nan_b)
    vapply(seq_len(nrow(args)), function(i) .Call(C_xtx_c_sql_text, "condition", c(op, as.list(args[i, ]))), "")
}

## The core plans the aggregates for both hosts, combining factor sets
## when they fit in one query. Each item has an address (statement, column,
## owner set) and a role (which product and its part or response indices).
xtx_sql_request <- function(D, req, guard = FALSE) {
    r <- list(
        as.character(req$ys %||% character()),
        req[["w"]],
        req$wy,
        isTRUE(req$gram %||% TRUE),
        isTRUE(req$sum_y),
        if (!is.null(req$bad)) as.logical(req$bad),
        isTRUE(req$transpose %||% TRUE),
        isTRUE(req$response_gram %||% is.null(req$wy)),
        req$scales,
        isTRUE(req$diagonal),
        guard
    )
    .Call(C_xtx_c_sql_request, xtx_sql_args(D), r)
}

## X B for the rows of the source `s` of the design, as SQL: list(preds, one
## expression per column of B; joins, the joins they read, or ""). Each term
## adds N_t times the row of C_t B_t of the row's combined level: read off
## a list of values by its index (the code of a variable: an ENUM by its
## position in the type, a logical as 1 or 2), or, when a factor of the term
## has no such code (text), from a table joined on the
## keys, one join per set of factors shared by the terms that have them.
## The keys and numeric variables are those of the base query
## (xtx_sql_base()), written in place. The caller selects the expressions
## from `(source) AS s` followed by the joins (xtx_p_mult(): the node of a
## product).
## `positions` selects design columns directly, in order and with repeats.
## For a product of a subset, `select` skips terms padded with zeros in B.
##
## The statement text comes from the core (xtx_sqlpred_*() in core/sql.c, Kata
## h7xr), which Python calls too; the host gives the levels of each factor
## (and the values of the ENUM type of its column, whose position is the code
## in constant time), and for each term its levels per factor, C_t and the
## rows of B of its columns. Values and names are the core's; the products
## C_t B_t are the core's too.
xtx_sql_predict <- function(D, B = NULL, select = FALSE, positions = NULL) {
    ## The native call takes either a coefficient matrix and logical flag,
    ## or one-based column positions and the integer width of the design.
    if (is.null(positions)) {
        storage.mode(B) <- "double"
        select <- isTRUE(select)
    } else {
        if (!is.null(B) || isTRUE(select) || !is.numeric(positions) || is.object(positions) ||
            !is.null(dim(positions)) || (is.double(positions) &&
            any(!is.finite(positions) | positions != trunc(positions) | positions < 1L | positions > D$p))) {
            stop("Invalid SQL column selector.", call. = FALSE)
        }
        B <- as.integer(positions)
        select <- as.integer(D$p)
    }
    vars <- D$vars
    types <- D$src$types
    st <- D$sql_terms
    enum <- vapply(vars, function(v) v$kind == "factor" && identical(types[[v$col]], "factor"), NA)
    levs <- lapply(vars, function(v) if (v$kind != "numeric") as.character(v$levels))
    dict <- lapply(seq_along(vars), function(j) {
        if (!enum[j]) {
            return(NULL)
        }
        d <- levels(D$src$proto[[vars[[j]]$col]])
        if (!is.null(d)) as.character(d)
    })
    has <- vapply(st, function(t) length(t$cols) > 0L, NA)
    .Call(
        C_xtx_c_sql_predict,
        xtx_sql_args(D),
        levs,
        enum,
        dict,
        lapply(seq_along(st), function(k) if (has[k]) as.integer(st[[k]]$L)),
        lapply(seq_along(st), function(k) {
            if (has[k]) {
                C <- st[[k]]$C
                storage.mode(C) <- "double"
                C
            }
        }),
        lapply(seq_along(st), function(k) if (has[k]) as.integer(st[[k]]$cols)),
        B,
        select
    )
}


## A text of the core by name (xtx_sql_text() in core/sqltext.c): `op` names
## its builder, `...` are the builder's arguments (see xtx_core.h).
xtx_sql_text <- function(D, op, ...) .Call(C_xtx_c_sql_text, op, list(...))

xtx_dialect <- function(D) if (xtx_is_db(xtx_con(D))) xtx_con(D)$dialect else "duckdb"

## The statement of a statistic of the columns `x` within the groups of
## `keys` (SQL expressions over the source of D; xtx_sql_reduce() in
## core/xtx_core.h says what its columns are).
xtx_sql_reduce <- function(D, stat, keys, x, w = NULL, source = sprintf("(%s)", D$src$select),
                           strict = FALSE, text = NULL) {
    xtx_sql_text(D, "reduce", stat, source, D$filter, keys, x, w, xtx_dialect(D), strict, FALSE, text)
}

## SELECT COUNT(*) of the source, of the rows with `filter` (NULL: all).
xtx_sql_count <- function(D, select, filter = NULL) xtx_sql_text(D, "count", select, filter)

## The number of rows of the source where SQL expression `e` is missing.
xtx_sql_count_missing <- function(D, select, e) xtx_sql_text(D, "count_missing", select, e)

## SELECT DISTINCT of columns (raw names) in the rows used; `alias` for one.
xtx_sql_distinct <- function(D, select, filter, cols, alias = NULL) {
    xtx_sql_text(D, "distinct", select, filter, as.character(cols), alias, xtx_binary_keys(D, cols))
}

## ---- y0cf: column sums with totals and missing-value terms ----

## The XTX_SQL_ROLE_* of the generator (core/xtx_core.h) that the plans below are read by.
xtx_sql_roles <- c(
    N = 1L,
    SW = 2L,
    NAW = 3L,
    NAY = 4L,
    SY = 5L,
    GRAM = 7L,
    XTY = 8L,
    YTY = 9L,
    TERM = 10L,
    RANGE = 11L,
    TOTAL = 20L,
    TOTALNULL = 21L,
    BAD = 22L
)

## The item (row of the plan) with role `role` and first index `a`, or integer(0).
xtx_sql_item_of <- function(p, role, a = 0L) which(p$roles[, 1L] == xtx_sql_roles[[role]] & p$roles[, 2L] == a)

## Run the statements and split their rows by grouping set (__xtx_gs).
## get(id) gives the cells and sums of an item and total(id) sums its cells.
xtx_sql_run <- function(D, p, retry = FALSE) {
    if ((length(p$sql) > 1L || retry) && .Call(C_xtx_c_sql_volatile, enc2utf8(p$base), character(), character())) {
        stop("This operation needs several scans and a SQL expression can change between them. ",
             "Store its values in a column first.", call. = FALSE)
    }
    out <- vector("list", nrow(p$items))
    for (k in seq_along(p$sql)) {
        res <- xtx_sql_decode(D, xtx_query(D, p$sql[[k]]))
        masks <- p$masks[[k]]
        parts <- if (!length(masks)) {
            list(res)
        } else {
            lapply(masks, function(m) res[res$`__xtx_gs` == m, , drop = FALSE])
        }
        for (i in which(p$items[, 1L] == k - 1L)) {
            r <- parts[[p$items[i, 3L]]]
            m <- as.double(r[[paste0("__xtx_m", p$items[i, 2L])]])
            m[is.na(m)] <- NaN # NULL: SQLite has no NaN (a sum of no rows is 0 in SQL)
            out[[i]] <- list(res = r, m = m)
        }
    }
    list(get = function(id) out[[id]], total = function(id) sum(out[[id]]$m))
}

## The plan of xtx_sql_colsums(): the group, weights, SQL of the group totals, the terms
## (numbers) with missing values and the SQL that is true where all of each is present,
## which parts to sum (a logical per part).
xtx_sql_colsums_plan <- function(D, group, w, totals, bad, use, sumw = FALSE, scale = NULL) {
    ok <- vapply(bad, function(k) xtx_sql_part_ok(D, k), "")
    .Call(
        C_xtx_c_sql_colsums_ex,
        xtx_sql_args(D),
        list(
            group,
            w,
            as.character(unname(totals)),
            as.integer(bad),
            as.character(ok),
            as.logical(use),
            sumw,
            scale
        )
    )
}

## Run a request of products. Its products are plain. When the scan counts a
## row with a value too large or too small for these, the request is sent
## again with guarded products.
xtx_sql_products <- function(D, req) {
    for (guard in c(FALSE, TRUE)) {
        p <- xtx_sql_request(D, req, guard)
        sc <- xtx_sql_run(D, p, retry = guard)
        range <- xtx_sql_item_of(p, "RANGE")
        if (!length(range) || sc$total(range) == 0) {
            break
        }
    }
    c(p, sc)
}
