## Compressed remote products: the scan of the SQL engine (remote_sql.R)
## with the numeric variables of the design in its GROUP BY.
##
## Rows with the same factor codes and the same values of the numeric
## variables give the same design row. When the remote data has few such
## cells (a design of factors and discrete numeric variables), the one scan
## (xtx_sql_request()) groups by every factor of the design and every numeric
## variable, and sums, per cell, the rows, the weights and the (weighted)
## responses; the design of the cells is X[c, cols_t] = N_t(c) C_t[F_t(c), ]
## with the engine's own C_t (xtx_sql_cell_design()), and
##
##     X'WX = Xc' diag(sum w) Xc,   X'Wy = Xc' (sum w y),   y'Wy = sum w y^2,
##
## exactly (up to rounding). This is the compression of lm_xtx() (see
## xtx_fit_suffstats() in exports.R), done in the database.
##
## Only designs with na.omit are compressed (with na.pass, rows with
## missing values put NA where the dense computation does).
##
## Option xtx.remote_compress (default FALSE): "auto" compresses by the
## rule of the operation (xtx_compress_rule()) and xtx_compress_worth(), and
## gives up when the scan has more than
## min(n / 2, getOption("xtx.remote_compress_max", 1e6)) cells;
## TRUE always compresses (unless every row is distinct); FALSE never.
## A scan that gives up returns no cell: they are counted in the database
## (xtx_sql_request(), `cap`), and the ordinary scan follows.

xtx_compress_mode <- function(mode = getOption("xtx.remote_compress", FALSE)) {
    if (!(isTRUE(mode) || isFALSE(mode) || identical(mode, "auto"))) {
        stop("Option `xtx.remote_compress` must be \"auto\", TRUE or FALSE.", call. = FALSE)
    }
    mode
}

## Is compression worth it ("auto")? Two steps, before any GROUP BY:
##  1. continuous keys: a DOUBLE key column whose approximate number of
##     distinct values, in a sample of rows, exceeds half the sampled rows
##     makes most rows distinct patterns: skip. (The sample is a system
##     sample, which reads only some blocks, of 0.1% of the rows, or a
##     reservoir sample of 10,000 rows for at most a million rows.) Other
##     types (integers, text, ENUM, logical, dates) go to step 2;
##  2. an estimate of the number of patterns over all the rows used, by
##     approx_count_distinct() of a hash of the key columns (missing
##     values count as values): compress when it is at most `ratio` times
##     the number of rows and at most
##     getOption("xtx.remote_compress_max", 1e6).
## The real GROUP BY gives up as well when it has more patterns than
## that (xtx_sql_request(), `cap`; xtx_sql_cell_design()). The estimate is asked once for the rows of
## a design and a set of keys; the operations differ only in `ratio`.
xtx_compress_worth <- function(D, keys, n, group = character(), ratio) {
    ck <- paste(c(D$filter, keys, group), collapse = "\r")
    if (is.null(D$cache$worth[[ck]])) {
        D$cache$worth[[ck]] <- xtx_compress_estimate(D, keys, n, group)
    }
    xtx_compress_ok(D$cache$worth[[ck]], ratio)
}

xtx_compress_ok <- function(e, ratio) {
    .Call(C_xtx_compress_ok, e[["est"]], e[["rows"]], ratio, getOption("xtx.remote_compress_max", the$compress_max))
}

## c(est, rows): the estimated number of patterns (Inf for continuous keys,
## step 1) and the number of rows.
xtx_compress_estimate <- function(D, keys, n, group = character()) {
    dbl <- keys[D$src$types[keys] == "double"]
    if (length(dbl)) {
        ## TABLESAMPLE accepts a derived table, so no rowid probe is needed.
        base <- if (isTRUE(D$src$holder$rowid)) D$src$base_table
        res <- xtx_query(D, xtx_sql_text(D, "est_sample", D$src$select, base, as.numeric(n), dbl, D$filter))
        m <- as.numeric(res$n)
        dd <- vapply(seq_along(dbl), function(j) as.numeric(res[[paste0("d", j)]]), 0)
        if (m > 0 && any(dd > the$sample_ratio * m)) return(c(est = Inf, rows = n))
    }
    res <- xtx_query(
        D,
        xtx_sql_text(D, "est_patterns", D$src$select, D$filter, as.character(keys), as.character(group))
    )
    c(est = as.numeric(res$est), rows = as.numeric(res$n))
}

## Input columns of the design (not those of the response alone).
xtx_compress_keys <- function(D) {
    tt <- D$plan$terms
    pv <- xtx_terms_vars(tt)$names
    ## offset() terms are not in the design (the fit subtracts them from
    ## the response)
    off <- attr(tt, "offset")
    if (length(off)) {
        pv <- pv[-off]
    }
    unique(unlist(lapply(D$vars[pv], function(v) v$inputs)))
}

## The rule of "auto" for each operation (bench/compression/ANALYSIS.md,
## design.matrix#etg8): NULL, never compress; else list(numeric, ratio):
## compress designs with at least `numeric` numeric columns
## (xtx_compress_numeric(); fewer skip the decision queries entirely) whose
## estimated patterns are at most `ratio` times the rows. The option
## xtx.remote_compress_ratio, when set, caps every ratio (the
## smaller of the two).
##  - "colsums" (colSums(), colMeans(), grouped or not): never. Compressed,
##    the GROUP BY splits the cells (and the groups) by every value of the
##    numeric variables, and there are no products to save: it lost almost
##    everywhere at n >= 1e6 (up to 50x).
##  - "products" (crossprod(), X'y): the uncompressed scan already groups by
##    the factor cells; compression only saves the per-row products of the
##    numeric columns, about m (m + 1) / 2 of them. It won 2.7-10x for 15
##    numeric columns up to ratio 1e-2 and lost for 2. The cutoff of 8 is
##    PROVISIONAL (between 2 and 15 is unmeasured): retune it on a quiet
##    machine with bench/compression/run.R.
##  - the fits (xtx_p_patterns(), xtx_sql_patterns()):
##    - "glm" (glm_xtx()): IRLS reads the rows once per iteration
##      uncompressed, once in all compressed: it gained 2-4x up to ratio
##      1e-2, still 1.1-3x at 0.1, and broke even or lost at 0.5. Ratio 0.2;
##    - "lm" (unweighted lm_xtx()): one pass either way; compression
##      gained a modest 1.2x (2-9x wide) up to 1e-3 and lost at 1e-2 for
##      discrete designs at 5e6. Ratio 1e-3;
##    - "wlm" (weighted lm_xtx()): the weighted sum of squares within the
##      cells takes a second pass, and it lost except for designs with many
##      numeric columns (wide: 1.9-7.8x up to 1e-3). Only with at least 8
##      numeric columns (the cutoff of "products") at ratio 1e-3.
##    These ratios are PROVISIONAL, from a noisy machine: confirm them on a
##    quiet one with bench/compression/run.R.
xtx_compress_rule <- function(op, n = NULL) {
    rule <- .Call(
        C_xtx_compress_plan,
        op,
        n %||% Inf,
        getOption("xtx.remote_compress_ratio") %||% Inf,
        getOption("xtx.remote_compress_max", the$compress_max)
    )
    if (is.null(rule)) {
        return(NULL)
    }
    names(rule) <- c("numeric", "ratio", "cap")
    if (is.null(n)) {
        rule$cap <- NULL
    }
    rule
}

## The number of distinct numeric columns of the products: the distinct
## products of numeric variables in the SQL terms (x, x:f and x:g count
## once; f alone not at all).
xtx_compress_numeric <- function(D) {
    st <- Filter(function(t) length(t$cols) > 0L && length(t$M) > 0L, D$sql_terms)
    length(unique(vapply(st, function(t) paste(sort(t$M), collapse = "*"), "")))
}

## The cap on the number of cells of compressed products of D, or NULL when
## they are not compressed. `group`: SQL expressions that also split the
## cells (the groups of colSums(), the keys of xtx_p_patterns()). `op`: the
## operation, for the rule of "auto" (xtx_compress_rule()).
xtx_compress_cap <- function(
    D,
    mode = xtx_compress_mode(),
    group = character(),
    op = c("lm", "wlm", "glm", "products", "colsums")
) {
    op <- match.arg(op)
    if (isFALSE(mode) || !identical(D$na, "omit")) {
        return(NULL)
    }
    ## Reject ineligible plans before asking the database for a count.
    if (!isTRUE(mode)) {
        if (xtx_is_db(xtx_con(D))) return(NULL)
        rule <- xtx_compress_rule(op)
        if (is.null(rule) || xtx_compress_numeric(D) < rule$numeric) return(NULL)
    }
    n <- xtx_remote_rows(D)
    if (n < 2) {
        return(NULL)
    }
    if (isTRUE(mode)) {
        return(n)
    }
    rule <- xtx_compress_rule(op, n)
    if (is.null(rule)) return(NULL)
    cols <- xtx_compress_keys(D)
    if (
        length(c(cols, group)) &&
            !xtx_compress_bounded(D, n, group, rule$ratio) &&
            !xtx_compress_worth(D, cols, n, group, rule$ratio)
    ) {
        return(NULL)
    }
    rule$cap
}

## Do the levels alone show that compression pays, with no query? With no
## numeric column in the products and no other key (`group`), the cells of
## the scan (xtx_sql_cells()) are at most the combinations of the levels
## of the factors (missing values are not cells: only na.omit designs are
## compressed), which xtx_compress_ok() then judges as it would the
## estimate. The estimate (xtx_compress_estimate()) is a full scan, about
## a quarter of the time of a compressed lm on 1e8 rows of Parquet.
xtx_compress_bounded <- function(D, n, group, ratio) {
    if (length(group)) {
        return(FALSE)
    }
    ck <- xtx_sql_cells(D, cap = n)
    if (length(ck$by)) {
        return(FALSE)
    }
    cells <- prod(vapply(D$vars[ck$S], function(v) max(1, length(v$levels)), 0))
    xtx_compress_ok(c(est = cells, rows = n), ratio)
}

## The keys of the cells of the scan: S, the factors of the design (every
## sum is within their combined levels), and `by`, the numeric columns of
## the base query (xtx_sql_base()). Nothing without `cap` (not compressed).
xtx_sql_cells <- function(D, cap) {
    if (is.null(cap)) {
        return(list(S = integer(), by = character()))
    }
    st <- Filter(function(t) length(t$cols) > 0L, D$sql_terms)
    list(
        S = sort(unique(as.integer(unlist(lapply(st, function(t) t$S))))),
        by = unique(unlist(lapply(st, function(t) t$M)))
    )
}

## The design of the cells (the rows of `res`, a result of the scan), or
## NULL when the trial failed: the scan found more cells than `cap`, or as
## many as the rows, and returned none of them (xtx_sql_request(), `cap`).
xtx_sql_cell_design <- function(D, res, cap) {
    G <- nrow(res)
    if (G == 0L || (!is.null(cap) && G > xtx_sql_limit(D, cap))) {
        return(NULL)
    }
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

## Compressed least squares for xtx_p_patterns(): one scan of the cells
## (with the SQL expressions `keys` in the key, columns __xtx_g1, ...),
## summing the weights `w` and the weighted response `z`, and the weighted
## sum of squares of z around the means of the cells. Returns list(x = the
## design of the cells, n, sw, sy, within, keys), or NULL when compression
## does not pay. `fit`: "lm" or "glm", for the rule of "auto" (a weighted
## "lm" is "wlm").
xtx_sql_patterns <- function(D, z, w = NULL, keys = NULL, mode = xtx_compress_mode(), fit = "lm") {
    op <- if (identical(fit, "glm")) {
        "glm"
    } else if (is.null(w)) {
        "lm"
    } else {
        "wlm"
    }
    cap <- xtx_compress_cap(D, mode, keys, op = op)
    if (is.null(cap)) {
        return(NULL)
    }
    ck <- xtx_sql_cells(D, cap)
    gn <- if (length(keys)) paste0("__xtx_g", seq_along(keys)) else character()
    p <- xtx_sql_patterns_plan(D, z, w, keys, cap)
    if (length(p$sql) != 1L) return(NULL)
    sc <- xtx_sql_run(D, p, cap)
    id <- list(
        n = xtx_sql_item_of(p, "PAT_N"),
        sw = xtx_sql_item_of(p, "PAT_SW"),
        sy = xtx_sql_item_of(p, "PAT_SY"),
        within = if (is.null(w)) xtx_sql_item_of(p, "PAT_WITHIN")
    )
    res <- sc$get(id$n)$res
    X <- xtx_sql_cell_design(D, res, cap)
    if (is.null(X)) {
        return(NULL)
    }
    kc <- c(if (length(ck$S)) paste0("__xtx_c", ck$S), ck$by, gn)
    within <- if (is.null(w)) {
        sc$get(id$within)$m
    } else {
        ## weighted: a second pass, around the means of the cells
        wr <- xtx_sql_decode(D, xtx_query(D, xtx_sql_patterns_pass(D, p, length(keys))))
        ## in the order of the cells
        v <- as.double(wr$`__xtx_within`)[if (length(kc)) xtx_match_rows(res[kc], wr[kc]) else 1L]
        v[is.na(v)] <- 0
        v
    }
    list(
        x = X,
        n = sc$get(id$n)$m,
        sw = sc$get(id$sw)$m,
        sy = sc$get(id$sy)$m,
        within = within,
        keys = if (length(gn)) as.matrix(res[gn])
    )
}

## For each row of `a`, the matching row of `b` (same values, NA matching NA).
xtx_match_rows <- function(a, b) {
    key <- function(d) {
        do.call(
            paste,
            c(
                lapply(d, function(x) {
                    if (is.double(x)) sprintf("%a", x) else as.character(x)
                }),
                sep = "\r"
            )
        )
    }
    match(key(a), key(b))
}
