#' Summarize a DuckDB design by predictor values
#'
#' Group the retained rows of a DuckDB design by the inputs to its model
#' matrix and, optionally, one more column. DuckDB counts the rows and sums
#' each supplied expression in the same grouped query. R constructs a dense
#' model matrix with one row per cell. This is useful when many rows share
#' predictor values and the cell matrix fits in memory.
#'
#' @param D An unscaled DuckDB design made with [design_matrix()] and
#'   `na.action = na.omit`.
#' @param ... Up to 512 uniquely named numeric or logical remote columns or
#'   expressions from `D`, for example `y = with(D, y)`. Supply row values,
#'   not sums. Omit these arguments for cell counts alone.
#' @param by Optional name of one source column, for example a cluster key.
#' @return A list with a dense matrix `X`, numeric cell counts `n`, a named
#'   list `totals` of sums in the order supplied, and a vector `by` of group
#'   keys or `NULL`. The components share the same cell order. That order is
#'   unspecified. Different cells can have identical model matrix rows.
#' @details For an ordinary formula the grouped query can also supply the
#'   factor levels. Terms such as `factor(k)` can require a separate query
#'   for levels present only on omitted rows. Each retained row must have a
#'   nonmissing grouping key and all requested values. Empty designs,
#'   nonfinite totals or predictors, and more than
#'   `getOption("xtx.remote_compress_max", 1e6)` cells are errors.
#'   SQL sums can differ from row-wise calculations by rounding.
#' @examples
#' if (requireNamespace("DBI", quietly = TRUE) && requireNamespace("duckdb", quietly = TRUE)) {
#'     con <- suppressMessages(DBI::dbConnect(duckdb::duckdb(config = list(threads = "1"))))
#'     DBI::dbWriteTable(con, "cars", mtcars)
#'     D <- design_matrix(~ cyl, con, table = "cars")
#'     a <- design_cells(D, y = with(D, mpg), yy = with(D, mpg * mpg), by = "gear")
#'     G <- crossprod(a$X, a$X * a$n)
#'     b <- solve(G, crossprod(a$X, a$totals$y))
#'     score <- a$totals$y - a$n * drop(a$X %*% b)
#'     crossprod(rowsum(a$X * score, a$by))
#'     DBI::dbDisconnect(con)
#' }
#' @export
design_cells <- function(D, ..., by = NULL) {
    fail <- function(what) stop("design_cells() cannot compress ", what, ".", call. = FALSE)
    if (!inherits(D, "xtx_remote") || xtx_is_db(xtx_con(D))) fail("this source (use DuckDB)")
    if (!is.null(D$scale) || length(D$nodes)) fail("a pre-scaled or joined design")
    if (!identical(D$na, "omit")) fail("a design retaining missing rows")
    args <- list(...)
    xtx_pattern_names(args)
    if (length(args) > 512L) fail("more than 512 expressions")
    inputs <- vapply(args, function(x) {
        if (!xtx_is_column(x)) fail("anything other than a remote column or row expression")
        col <- unclass(x)
        if (!xtx_remote_same(D, col$frame)) fail("multiple designs")
        if (length(col$frame$nodes) || !identical(D$src$select, col$frame$src$select))
            fail("a joined or stored column")
        if (length(col$sql) != 1L) fail("a matrix column")
        if (!xtx_column_type(x) %in% c("", "logical", "integer", "double")) fail("a nonnumeric column")
        col$sql
    }, "", USE.NAMES = FALSE)
    groups <- character()
    if (!is.null(by)) {
        if (!is.character(by) || is.object(by) || !is.null(dim(by)) || length(by) != 1L || is.na(by))
            fail("a group other than a column name")
        groups <- xtx_remote_cols(D, by, "key", numeric = FALSE)$sql
    }
    schema <- xtx_pending_schema(D)
    if (!is.null(schema)) {
        ## Before contrasts exist, use the source variables of the terms.
        ## A numeric response participates in filtering, never grouping.
        kinds <- vapply(schema$vars, function(v) v$kind, "")
        predictors <- which(!names(kinds) %in% schema$response)
        S <- predictors[kinds[predictors] %in% c("factor", "logical")]
        M <- predictors[kinds[predictors] == "numeric"]
        cells <- list(S = S, by = if (length(M)) xtx_sql_vnames(M, 1L, 1L))
    } else {
        cells <- xtx_sql_cells(D)
    }
    gn <- if (length(groups)) "g1" else character()
    vn <- if (length(inputs)) paste0("v", seq_along(inputs)) else character()
    keys <- c(if (length(cells$S)) paste0("__xtx_c", cells$S), cells$by, gn)
    source <- schema %||% D
    if (!is.null(schema)) {
        ## In DuckDB inequality with NaN drops both NULL and NaN in
        ## WHERE. Keep the native key type for simple Parquet columns.
        ok <- vapply(schema$vars, function(v) {
            if (v$kind == "numeric" && is.name(v$expr)) {
                col <- as.character(v$expr)
                key <- xtx_sql_fn("column", col)
                if (identical(v$sql, xtx_sql_fn("double", key))) {
                    if (schema$src$types[[col]] == "integer") return(xtx_sql_fn("not_null", key))
                    if (schema$src$types[[col]] == "double") return(xtx_sql_fn("not_nan", key))
                }
            }
            xtx_remote_var_ok(schema, v)
        }, "", USE.NAMES = FALSE)
        source$filter <- xtx_sql_text(schema, "filter_ok", ok)
    }
    base <- xtx_sql_base(source, setNames(c(inputs, groups), c(vn, gn)), gn)
    limit <- getOption("xtx.remote_compress_max", the$compress_max)
    checkmate::assert_int(limit, lower = 1, upper = .Machine$integer.max)
    pos <- seq_along(vn)
    query <- xtx_sql_text(D, "cell_sums", sprintf("(%s)", base), "TRUE", keys, vn,
                          rep.int(1L, length(pos)), pos, pos, limit + 1)
    res <- xtx_query(D, query)
    if (length(keys)) names(res)[seq_along(keys)] <- keys
    if (nrow(res) > limit) fail("more cells than xtx.remote_compress_max")
    n <- as.numeric(res$n)
    if (!length(n) || !sum(n)) fail("an empty design")
    totals <- lapply(pos, function(i) {
        if (any(res[[paste0("valid", i)]] != n)) fail("missing row operands")
        value <- as.numeric(res[[paste0("m", i)]])
        if (any(!is.finite(value))) fail("non-finite cell moments")
        value
    })
    names(totals) <- names(args)
    if (length(groups)) {
        by <- res[[gn]]
        if (anyNA(by)) fail("missing cluster keys")
        if (xtx_key_rounded(D, groups, list(by))) fail("a cluster key that R rounds")
    }
    if (!is.null(schema)) {
        ## The native SQL key can be text even for factor(integer).
        ## Restore its original order before R constructs the contrasts.
        cache <- schema$cache
        cache$cell_levels <- vector("list", length(schema$vars))
        on.exit(cache$cell_levels <- NULL)
        for (j in cells$S) {
            v <- schema$vars[[j]]
            if (v$kind != "factor") next
            x <- unique(res[[paste0("__xtx_c", j)]])
            if (schema$src$types[[v$col]] == "integer") x <- as.integer(x)
            cache$cell_levels[[j]] <- x
        }
        D$p  # resolve while the marginal keys are available
    }
    xtx_remote_set_n(D, sum(n))
    X <- xtx_sql_cell_design(D, xtx_sql_decode(D, res))
    if (any(!is.finite(X))) fail("non-finite predictors")
    list(X = X, n = n, totals = totals, by = by)
}

## The keys of the cells of a grouped scan: S, the factors of the design, and
## `by`, the numeric columns of the base query (xtx_sql_base()).
xtx_sql_cells <- function(D) {
    st <- Filter(function(t) length(t$cols) > 0L, D$sql_terms)
    list(
        S = sort(unique(as.integer(unlist(lapply(st, function(t) t$S))))),
        by = unique(unlist(lapply(st, function(t) t$M)))
    )
}

## The design of the cells (the rows of `res`, a result of the scan).
xtx_sql_cell_design <- function(D, res) {
    ## (each part's contrasts; the numeric columns multiplied in the locale's order, as ever)
    parts <- lapply(Filter(function(t) length(t$cols) > 0L, D$sql_terms), function(Tt) {
        list(
            as.integer(Tt$cols),
            as.integer(Tt$S),
            as.numeric(Tt$strides),
            sort(Tt$M),
            if (is.double(Tt$C)) Tt$C else matrix(as.double(Tt$C), nrow(Tt$C))
        )
    })
    X <- .Call(C_xtx_remote_cell_design, res, parts, D$p)
    dimnames(X) <- list(NULL, D$colnames)
    attr(X, "assign") <- D$assign
    X
}
