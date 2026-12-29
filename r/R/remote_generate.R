## The statements of remote designs are written by the SQL generator of the C
## core (core/sql.c, Kata m6nd), which Python calls too: this file turns a
## design D into the description it takes (plain vectors) and runs what comes
## back. The generator knows the text of the base statement, the scan, the
## cell cap and GROUPING SETS, and (Kata wby8) the na.pass conditions,
## DISTINCT/count queries and the compression estimate; the translation of
## expressions and the filter's variables stay in R (predictions are the core's
## too, Kata h7xr: xtx_sql_predict()).

## The set of keywords that DuckDB's R driver quotes (conn@reserved_words,
## what DBI::dbQuoteIdentifier() uses), as the generator's own table,
## kept with the connection. Without one, the list compiled into the core.
xtx_sql_kw <- function(D) {
    holder <- D$src$holder
    if (is.null(holder)) {
        return(NULL)
    }
    kw <- holder$kw
    if (is.null(kw)) {
        words <- tryCatch(xtx_db_raw(xtx_con(D))@reserved_words, error = function(e) NULL)
        kw <- holder$kw <- if (is.character(words) && length(words)) .Call(C_xtx_c_sql_kw, words) else FALSE
    }
    if (isFALSE(kw)) NULL else kw
}

## Quote identifiers as the driver does: unless a plain word that is no keyword.
xtx_qi <- function(D, x) {
    x <- as.character(x)
    if (anyNA(x)) {
        stop("Cannot pass NA to dbQuoteIdentifier()", call. = FALSE)
    }
    .Call(C_xtx_c_sql_quote, xtx_sql_kw(D), enc2utf8(x))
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

## Certify only a direct cast of a DuckDB integer. The R prototype cannot
## distinguish a DECIMAL or BIGINT returned as double from an arbitrary DOUBLE.
xtx_sql_var_type <- function(D, v) {
    types <- D$src$types
    if (identical(v$kind, "numeric") && is.name(v$expr)) {
        nm <- as.character(v$expr)
        if (isTRUE(types[nm] == "integer") && !xtx_is_db(xtx_con(D)) &&
            identical(v$sql, sprintf("CAST(s.%s AS DOUBLE)", xtx_qi(D, nm)))) {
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
        as.numeric(D$cache$n %||% D$n %||% 0),
        vapply(vars, function(v) xtx_sql_kind(v$kind), 1L, USE.NAMES = FALSE),
        vapply(vars, function(v) as.character(v$col %||% NA_character_), "", USE.NAMES = FALSE),
        vapply(vars, function(v) xtx_sql_var_type(D, v), 1L, USE.NAMES = FALSE),
        vapply(vars, function(v) length(v$levels), 1L, USE.NAMES = FALSE),
        lapply(vars, function(v) if (identical(v$kind, "numeric")) as.character(v$sql)),
        lapply(st, function(t) as.integer(t$S)),
        lapply(st, function(t) as.character(t$M)),
        lapply(st, function(t) as.numeric(t$strides)),
        vapply(st, function(t) length(t$cols), 1L, USE.NAMES = FALSE)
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
    .Call(C_xtx_c_sql_base, xtx_sql_args(D, parts = FALSE), xtx_sql_kw(D), nm, as.character(extra), nm %in% asis)
}

## The key of a factor or logical variable, as SQL over the source `s`: the
## column itself, when R reads its values as the strings that match the
## levels (text, ENUM) or as logicals; else its text, which is what the
## levels match.
xtx_sql_key <- function(D, v) {
    .Call(C_xtx_c_sql_key1, xtx_sql_kw(D), xtx_sql_kind(v$kind), v$col, xtx_sql_coltype(D$src$types[[v$col]]))
}

## Product of numeric columns, responses y and the weights in column w (NULL:
## none), as SQL over the base query (xtx_sql_wprod() of the core: zero
## weights and extreme products as the moments in memory); the columns in
## byte order (not the locale's), so that every host writes the same
## statement. The first n1 columns M are the factors of one column of the
## design, the others those of another.
xtx_sql_prod <- function(M, w = NULL, y = NULL, n1 = length(M)) {
    .Call(C_xtx_c_sql_prod, as.character(M), as.character(y), w, as.integer(n1))
}

## 1 where a (double) expression of the base query is missing, to sum.
xtx_sql_missing <- function(e) .Call(C_xtx_c_sql_missing, as.character(e))

## One scan of the rows used for many sums at once. Each item is a SQL
## expression over the base query `b`, summed within the combined levels of
## a set U of factors: add(U, e) returns its id, run() executes, and
## get(id) gives list(res, m): the cells (their code columns __xtx_c<j>, at
## least those of U) and the sums.
##
## The items are grouped by the factors of their own terms, so that what
## comes back is bounded by the cells of the terms involved and not by
## those of all the factors of the design together: the scan groups by the
## largest sets U (a set within another is summed within the larger one,
## and summed again by the caller: xtx_sql_fold(), or a sparse matrix, which
## adds duplicates), all in one statement and one read of the data, with
## GROUP BY GROUPING SETS; the rows of each set are told apart by
## GROUPING(). One set, of all the factors, when that has no more cells
## than those sets together (and always with a single largest set: a plain
## GROUP BY). When even that would return too many values, each item is
## grouped by its own U, one query per set. (The plan is the core's:
## xtx_sqlscan_plan() in core/sql.c; here the statements are run and their
## rows split by set.)
##
## `by`: columns of the base query that split every sum (the groups of
## colSums(), or the numeric variables of compressed products:
## xtx_sql_cells()); their number is unknown, so one statement is then
## used only for few cells. `limit`: for the trial of compressed products
## (one set of cells): when the scan has more cells than that, or as many
## as rows (xtx_sql_limit()), it returns none; they are counted in the
## database, and nothing of a trial that fails comes back.
## add(u, expr, agg = TRUE): `expr` is summed, or with agg = FALSE it is
## an aggregate expression itself.
xtx_sql_scan <- function(D, base, levels, by = character(), limit = NULL) {
    U <- list()
    e <- character()
    aggs <- logical()
    out <- NULL
    planned <- NULL
    plan <- function() {
        if (is.null(planned)) {
            planned <<- .Call(
                C_xtx_c_sql_scan,
                base,
                as.integer(pmax(1L, levels)),
                as.character(by),
                as.numeric(limit %||% NA_real_),
                as.numeric(D$cache$n %||% D$n %||% 0),
                U,
                e,
                aggs
            )
        }
        planned
    }
    list(
        add = function(u, expr, agg = TRUE) {
            U[[length(U) + 1L]] <<- as.integer(u)
            e <<- c(e, expr)
            aggs <<- c(aggs, isTRUE(agg))
            planned <<- NULL
            length(e)
        },
        sql = function() plan()$sql,
        run = function() {
            p <- plan()
            out <<- vector("list", length(e))
            results <- xtx_queries(D, p$sql)
            for (k in seq_along(p$sql)) {
                res <- xtx_sql_decode(D, results[[k]])
                ## the rows of each set
                masks <- p$masks[[k]]
                parts <- if (!length(masks)) {
                    list(res)
                } else {
                    lapply(masks, function(m) res[res$`__xtx_gs` == m, , drop = FALSE])
                }
                for (i in which(p$items[, 1L] == k - 1L)) {
                    r <- parts[[p$items[i, 3L]]]
                    m <- as.double(r[[paste0("__xtx_m", p$items[i, 2L])]])
                    ## (a sum of no values is NULL, 0; a NaN sum stays)
                    m[is.na(m) & !is.nan(m)] <- 0
                    out[[i]] <<- list(res = r, m = m)
                }
            }
            invisible()
        },
        get = function(id) out[[id]],
        total = function(id) sum(out[[id]]$m)
    )
}

## The scan statements of a request from the generator itself (op "moments":
## xtx_sql_moments()'s ys, w, wy, gram, sum_y, cap; op "colsums": group, w,
## cap, bad: the parts left out with na.pass), with the item of each sum (statement, column, owner set: `items`)
## and what it is (`roles`: XTX_SQL_ROLE_* of core/xtx_core.h, with two
## indices). The client of Python reads results this way; here it is checked
## against the statements the closures above send.
xtx_sql_request <- function(D, op, req) {
    cap <- if (is.null(req$cap)) NA_real_ else as.numeric(req$cap)
    r <- if (op == "moments") {
        list(
            as.character(req$ys %||% character()),
            req$w,
            req$wy,
            isTRUE(req$gram %||% TRUE),
            isTRUE(req$sum_y),
            cap,
            if (!is.null(req$bad)) as.logical(req$bad)
        )
    } else {
        list(req$group, req$w, cap)
    }
    .Call(C_xtx_c_sql_request, xtx_sql_args(D), xtx_sql_kw(D), op, r)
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
## `select`: B selects columns of the design (xtx_p_columns()): its zeros
## are not coefficients, so a column is the expression of its own term
## alone, with no term added for the others (and no product by one).
##
## The statement text comes from the core (xtx_sqlpred_*() in core/sql.c, Kata
## h7xr), which Python calls too; the host gives the levels of each factor
## (and the values of the ENUM type of its column, whose position is the code
## in constant time), and for each term its levels per factor, C_t and the
## rows of B of its columns. Values and names are the core's; the products
## C_t B_t are the core's too.
xtx_sql_predict <- function(D, B, select = FALSE) {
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
    storage.mode(B) <- "double"
    .Call(
        C_xtx_c_sql_predict,
        xtx_sql_args(D),
        xtx_sql_kw(D),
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
        isTRUE(select)
    )
}


## The statements about missing values, DISTINCT/count queries and the
## compression estimate, written by the core (Kata wby8): `op` names the
## builder of c/src/sql.c, `...` its arguments (see xtx_core.h).
xtx_sql_text <- function(D, op, ...) .Call(C_xtx_c_sql_text, op, xtx_sql_kw(D), list(...))

## SELECT COUNT(*) of the source, of the rows with `filter` (NULL: all).
xtx_sql_count <- function(D, select, filter = NULL) xtx_sql_text(D, "count", select, filter)

## The number of rows of the source where SQL expression `e` is missing.
xtx_sql_count_missing <- function(D, select, e) xtx_sql_text(D, "count_missing", select, e)

## SELECT DISTINCT of columns (raw names) in the rows used; `alias` for one.
xtx_sql_distinct <- function(D, select, filter, cols, alias = NULL) {
    xtx_sql_text(D, "distinct", select, filter, as.character(cols), alias)
}

## The query of the levels of a key (SQL expressions `fields`).
xtx_sql_levels_query <- function(D, select, filter, fields, raw = FALSE) {
    xtx_sql_text(D, "levels", select, filter, as.character(fields), isTRUE(raw))
}
## ---- y0cf: column sums with totals and missing-value terms; compressed patterns ----

## The XTX_SQL_ROLE_* of the generator (core/xtx_core.h) that the plans below are read by.
xtx_sql_roles <- c(
    N = 1L,
    SW = 2L,
    NAW = 3L,
    TERM = 10L,
    MAXW = 11L,
    TOTAL = 20L,
    TOTALNULL = 21L,
    BAD = 22L,
    PAT_N = 23L,
    PAT_SW = 24L,
    PAT_SY = 25L,
    PAT_WITHIN = 26L
)

## The item (row of the plan) with role `role` and first index `a`, or integer(0).
xtx_sql_item_of <- function(p, role, a = 0L) which(p$roles[, 1L] == xtx_sql_roles[[role]] & p$roles[, 2L] == a)

## Run the statements of a plan from the generator (xtx_c_sql_colsums_ex() and the like):
## list(get(id) = list(res, m), total(id)), as the closures of xtx_sql_scan(). The rows of
## the sets of a statement are told apart by __xtx_gs, as there.
xtx_sql_run <- function(D, p) {
    out <- vector("list", nrow(p$items))
    results <- xtx_queries(D, p$sql)
    for (k in seq_along(p$sql)) {
        res <- xtx_sql_decode(D, results[[k]])
        masks <- p$masks[[k]]
        parts <- if (!length(masks)) {
            list(res)
        } else {
            lapply(masks, function(m) res[res$`__xtx_gs` == m, , drop = FALSE])
        }
        for (i in which(p$items[, 1L] == k - 1L)) {
            r <- parts[[p$items[i, 3L]]]
            m <- as.double(r[[paste0("__xtx_m", p$items[i, 2L])]])
            m[is.na(m) & !is.nan(m)] <- 0
            out[[i]] <- list(res = r, m = m)
        }
    }
    list(get = function(id) out[[id]], total = function(id) sum(out[[id]]$m))
}

## The plan of xtx_sql_colsums(): the group, weights, SQL of the group totals, the terms
## (numbers) with missing values and the SQL that is true where all of each is present,
## which parts to sum (a logical per part), the cell cap (NULL: not compressed).
xtx_sql_colsums_plan <- function(D, group, w, totals, bad, use, cap) {
    ok <- vapply(bad, function(k) xtx_sql_term_ok(D, k), "")
    .Call(
        C_xtx_c_sql_colsums_ex,
        xtx_sql_args(D),
        xtx_sql_kw(D),
        list(
            group,
            w,
            as.character(unname(totals)),
            as.integer(bad),
            as.character(ok),
            as.logical(use),
            if (is.null(cap)) NA_real_ else as.numeric(cap)
        )
    )
}

## The plan of xtx_sql_patterns(): the response z, weights w, SQL of the keys and the cell cap.
xtx_sql_patterns_plan <- function(D, z, w, keys, cap) {
    .Call(C_xtx_c_sql_patterns, xtx_sql_args(D), xtx_sql_kw(D), z, w, as.character(keys), as.numeric(cap))
}

## The weighted second pass of patterns, around the means of the cells of the plan `p`.
xtx_sql_patterns_pass <- function(D, p, nkeys) {
    .Call(C_xtx_c_sql_patterns_pass, xtx_sql_args(D), xtx_sql_kw(D), p$base, as.integer(nkeys))
}
