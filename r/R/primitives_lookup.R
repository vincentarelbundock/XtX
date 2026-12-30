## Lookup columns, keys and codes: primitives of the fitting core (see
## primitives.R for the column conventions), used by fits with fixed effects (absorb.R of xtx.fit).
## Each has an in-memory and a remote method; code that calls them does not
## branch on the backend.
##
##   xtx_c_lookup(values, key, levels = NULL)
##       the column whose value in a row is values[l], l the level of the
##       row's key: a lookup table joined on the key. Without `levels`, the
##       key is one column of integer codes 1..length(values) (or a
##       xtx_c_codes() grouping); with `levels` (a data frame, one row per
##       value, one column per key part), the key has one column per part
##       and a row's level is the row of `levels` with the same values. Keys
##       with no level (codes out of range, new values, NA) give NA (SQL
##       NULL). `values` can be a G x k matrix: k columns, from one lookup
##       table (one join remotely).
##       In memory: values[codes] (C), or values[match(keys)] (key: a vector,
##       or a list or data frame of vectors, one per part), as doubles.
##       Remotely: the lookup table is written to a temporary table at
##       once, and the column is a node (see primitives.R): each read that
##       names it joins the table (LEFT JOIN) to the source relation of the
##       read, once, after the nodes its key reads; integer `values`
##       (codes) give an integer column.
##   xtx_c_key(x, vars, data = NULL)
##       the values of variables (columns of the data, of any type) as a key
##       over the rows of design x: in memory a data frame (from `data`, or
##       from the model frame the design keeps); remotely one SQL column per
##       variable.
##   (is.na(key): xtx_c_present(), which takes the columns of a key of
##       any type)
##   xtx_group_rows(D, keys, cache, query)
##       remotely, the rows of a statement that returns one per group, in the
##       order of the groups in memory, and the levels of the key.
##   xtx_c_subset(col, keep, x2)
##       a column of x restricted to the rows of x2 = xtx_p_subset(x, keep): in
##       memory col[keep]; remotely the column carried over to x2 (xtx_c_on()).
##   xtx_p_nested(a, b)
##       for two xtx_c_codes() groupings: is each level of b in one level of
##       a? (In memory one pass in C; remotely from the crosstab.)
##   xtx_p_center(x, moments = NULL)
##       the design with numeric variables shifted by their mean (in a
##       sample of rows; with `moments`, a function that returns the X'WX
##       of the fit, from its sums for the variables that are columns, see
##       xtx_center_sums(); not called remotely), when that design is X T with T unit upper
##       triangular: list(x = the shifted design, T), or NULL. In memory the
##       design is rebuilt from its model frame, its columns as stored (a
##       column I(x^2) or log(x) is shifted on its own, not rebuilt from a
##       shifted x); remotely the variables' SQL (or the chunks' shift)
##       changes, as in xtx_center(), each variable on its own. The shifted
##       design is a new design: carry columns over with xtx_c_on().

xtx_c_lookup <- function(values, key, levels = NULL) {
    mat <- is.matrix(values)
    ## (remotely, integer values stay integer: codes, which group and join
    ## faster and arrive in R as integers)
    int <- is.integer(values) && !mat
    values <- if (mat) {
        storage.mode(values) <- "double"
        values
    } else {
        as.double(values)
    }
    if (xtx_is_codes(key)) {
        levels <- key$levels %||% levels
        key <- key$codes
    }
    if (!xtx_is_column(key)) {
        if (is.null(levels)) {
            if (!is.integer(key)) {
                key <- as.integer(key)
            }
            ## (a matrix of values gives an n x k matrix, in one call)
            return(.Call(C_xtx_fe_lookup, values, key))
        }
        kd <- if (is.data.frame(key) || is.list(key)) {
            as.data.frame(key, stringsAsFactors = FALSE)
        } else {
            data.frame(key, stringsAsFactors = FALSE)
        }
        if (ncol(kd) != ncol(levels)) {
            stop("`key` and `levels` have different numbers of columns.", call. = FALSE)
        }
        for (j in seq_along(kd)) {
            if (is.factor(kd[[j]])) kd[[j]] <- as.character(kd[[j]])
        }
        i <- xtx_match_keys(kd, levels)
        return(if (mat) values[i, , drop = FALSE] else values[i])
    }
    vm <- if (mat) values else matrix(values, ncol = 1L)
    vcols <- paste0("v", seq_len(ncol(vm)))
    ## (the key's frame, with its nodes: the lookup reads them)
    frame <- unclass(key)$frame
    con <- xtx_con(frame)
    q <- function(x) xtx_qi(frame, x)
    ksql <- unclass(key)$sql
    tab <- if (is.null(levels)) data.frame(code = seq_len(nrow(vm))) else as.data.frame(levels, stringsAsFactors = FALSE)
    if (length(ksql) != ncol(tab)) {
        stop("`key` and `levels` have different numbers of columns.", call. = FALSE)
    }
    names(tab) <- paste0("k", seq_along(ksql))
    tab[] <- lapply(tab, function(x) if (is.factor(x)) as.character(x) else x)
    on <- xtx_sql_text(frame, "on", ksql, vapply(tab, is.character, NA))
    for (j in seq_along(vcols)) {
        tab[[vcols[j]]] <- if (int) as.integer(vm[, j]) else vm[, j]
    }
    ## (the table of values belongs to the session of the connection, as
    ## any temporary table: it lives until the connection is closed)
    tn <- xtx_tmp_name("xtx_lookup")
    xtx_write_temp(con, tn, tab)
    stem <- xtx_node_stem("lk", frame)
    col <- paste0(stem, if (mat) paste0("_", seq_along(vcols)))
    ## (a node: each read that names the column joins the table to its
    ## source, once)
    node <- xtx_node(
        "lookup",
        stem,
        col,
        xtx_frame_nodes(frame),
        sprintf("l.%s AS %s", vcols, q(col)),
        sprintf(" LEFT JOIN %s AS l ON %s", q(tn), on),
        ref = list(table = tn, key = ksql, type = if (int) "integer" else "double")
    )
    xtx_column(xtx_frame_add(xtx_remote_unscaled(frame), node), sprintf("s.%s", q(col)))
}

## A data frame written to the temporary table `name`: registered with
## DuckDB and copied by one statement (DBI::dbWriteTable() first probes
## for the table, which costs much more than the copy of a lookup table).
xtx_write_temp <- function(con, name, df) {
    if (xtx_is_db(con)) {
        DBI::dbWriteTable(con$con, name, df, temporary = TRUE)
        return(invisible(name))
    }
    reg <- paste0(name, "_r")
    duckdb::duckdb_register(con, reg, df)
    on.exit(duckdb::duckdb_unregister(con, reg))
    xtx_db_execute(con, .Call(C_xtx_c_sql_text, "copy", list(name, reg)))
    invisible(name)
}

## The row of `levels` with the same key as each row of `d` (NA for a key
## with a missing value or not among the levels). Each variable
## is matched on its own: numeric with numeric on the values, others on
## their text representation (as lookup tables compare them); the
## positions of a row's values among the distinct values of the levels
## then make one number per row, matched to the same numbers of the levels.
xtx_match_keys <- function(d, levels) {
    plain <- function(x, y) {
        !is.object(x) && !is.object(y) && is.numeric(x) && is.numeric(y) && is.null(dim(x)) && is.null(dim(y))
    }
    if (length(d) == 1L && plain(d[[1L]], levels[[1L]])) {
        codes <- match(d[[1L]], levels[[1L]])
        if (anyNA(levels[[1L]])) {
            codes[is.na(d[[1L]])] <- NA_integer_
        }
        return(codes)
    }
    pos <- function(x, y) {
        if (!plain(x, y)) {
            x <- xtx_lookup_keys(list(x))
            y <- xtx_lookup_keys(list(y))
        }
        u <- unique(y)
        px <- match(x, u)
        px[is.na(x)] <- NA_integer_
        list(x = px, y = match(y, u), U = length(u))
    }
    p <- lapply(seq_along(d), function(j) pos(d[[j]], levels[[j]]))
    kx <- p[[1L]]$x - 1
    ky <- p[[1L]]$y - 1
    for (j in seq_along(p)[-1L]) {
        U <- p[[j]]$U
        if (prod(c(max(ky, 0, na.rm = TRUE) + 1, U)) > 2^52) {
            ## (too many combinations for a double: code the pairs so far)
            u <- unique(ky)
            kx <- match(kx, u) - 1
            ky <- match(ky, u) - 1
        }
        kx <- kx * U + (p[[j]]$x - 1)
        ky <- ky * U + (p[[j]]$y - 1)
    }
    match(kx, ky)
}

## One string per row of a data frame of key values (doubles to 17 digits).
xtx_lookup_keys <- function(d) {
    v <- lapply(d, function(x) if (is.double(x)) format(x, digits = 17, trim = TRUE) else as.character(x))
    if (length(v) == 1L) {
        return(v[[1L]])
    }
    do.call(paste, c(v, sep = "\r"))
}

xtx_c_key <- function(x, vars, data = NULL) {
    if (inherits(x, "xtx_remote")) {
        miss <- setdiff(vars, names(x$src$types))
        if (length(miss)) {
            stop(sprintf("No column `%s` in the remote data.", miss[1L]), call. = FALSE)
        }
        return(xtx_column(x, sprintf("s.%s", xtx_qi(x, vars)), type = unname(x$src$types[vars])))
    }
    d <- data %||% x$vars
    miss <- setdiff(vars, names(d))
    if (length(miss)) {
        stop(sprintf("No variable `%s` in the data.", miss[1L]), call. = FALSE)
    }
    cols <- lapply(vars, function(v) d[[v]])
    ## (vectors of one length without names, the usual key: the data frame
    ## that as.data.frame() makes of them, without its checks, a third of a
    ## millisecond for three keys)
    n <- length(cols[[1L]])
    if (
        n > 0L &&
            all(vapply(cols, function(v) is.atomic(v) && is.null(dim(v)) && is.null(names(v)) && length(v) == n, NA))
    ) {
        return(structure(cols, names = vars, class = "data.frame", row.names = .set_row_names(n)))
    }
    out <- as.data.frame(cols, stringsAsFactors = FALSE)
    names(out) <- vars
    out
}

## ---- the keys of remote groups ----

## The rows of a statement that returns one per group, its keys first (k1,
## ..., one column for each of the SQL expressions `keys` over the frame D),
## in the order that the same groups have in memory: list(rows, levels), the
## levels a data frame. `cache` is that of the grouping, with the names of
## the key. `query(text)` writes the statement: `text` says for each key
## whether the database returns its text.
xtx_group_rows <- function(D, keys, cache, query) {
    at <- seq_along(keys)
    none <- logical(length(keys))
    rows <- xtx_query(D, query(none))
    missing <- vapply(rows[at], anyNA, NA)
    if (any(missing)) stop(xtx_groups_na_msg(cache$names[missing][1L]), call. = FALSE)
    text <- xtx_key_rounded(D, keys, rows[at])
    if (any(text)) {
        exact <- xtx_query(D, query(text))
        if (any(vapply(exact[at][text], function(k) is.character(xtx_key_numbers(k)), NA))) rows <- exact else text <- none
    }
    levels <- stats::setNames(rows[at], cache$names)
    ord <- xtx_key_order(levels, text)
    list(rows = rows[ord, , drop = FALSE], levels = xtx_key_levels(levels[ord, , drop = FALSE], cache$bare))
}

## The levels as in memory: strings for the values of an ENUM, and logical
## values as integers for a grouping, but as they are for a bare key.
xtx_key_levels <- function(keys, bare = FALSE) {
    keys[] <- lapply(keys, function(k) {
        if (is.factor(k)) as.character(k) else if (is.logical(k) && !isTRUE(bare)) as.integer(k) else k
    })
    rownames(keys) <- NULL
    keys
}

## The grouping of a bare key of a statistic: a column name, or SQL.
xtx_bare_groups <- function(D, by) {
    g <- design_groups(D, by)
    attr(g, "group_cache")$bare <- TRUE
    g
}

## Which keys must R read as the text of the database? Those that it would
## round: whole numbers from 2^53 and numbers with decimals, unless they are
## doubles in the database too. And times, which no statement takes back, and
## 64-bit integers of the package bit64, where a value past its type is NA.
xtx_key_rounded <- function(D, keys, values) {
    out <- vapply(values, function(k) {
        if (is.object(k) || is.list(k)) return(is.list(k) || inherits(k, c("difftime", "integer64")))
        is.double(k) && any(abs(k) >= 2^53 | k != floor(k), na.rm = TRUE)
    }, NA, USE.NAMES = FALSE)
    if (any(out) && !xtx_is_db(xtx_con(D))) {
        out <- out & !xtx_query(D, xtx_sql_text(D, "types", D$src$select, keys))$column_type %in% c("DOUBLE", "FLOAT")
    }
    out
}

## A key that came as text: numbers if R tells them apart, the text if not.
xtx_key_numbers <- function(text) {
    x <- suppressWarnings(as.numeric(text))
    if (anyNA(x) || any(abs(x) >= 2^53) || length(unique(x)) < length(unique(text))) text else x
}

## The order of groups: numbers and logical values by value, also those that
## came as text; the values of an ENUM (factors) as its type declares them;
## strings in the C locale.
xtx_key_order <- function(keys, text) {
    rank <- function(k) {
        u <- unique(k)
        negative <- startsWith(u, "-")
        size <- nchar(sub("\\..*", "", u))
        alike <- match(u, sort(u, method = "radix"))
        match(k, u[order(!negative, ifelse(negative, -size, size), ifelse(negative, -alike, alike))])
    }
    keys <- unname(as.list(keys))
    keys[text] <- lapply(keys[text], rank)
    do.call(order, c(keys, method = "radix"))
}

## In memory, the levels of a key (a data frame) that occur, sorted, the
## code of each row, and the rows of each level.
xtx_c_dense_codes <- function(key) {
    cd <- xtx_fe_code_term(key, names(key))
    list(codes = xtx_c_codes(cd$codes, cd$G), levels = cd$levels, n = cd$n)
}

## ---- codes in memory (xtx_c_dense_codes()) ----

## Integer codes 1..G of a vector without missing values, its levels (the
## values that occur, sorted, or in level order for a factor) and the rows
## per level (n), in one pass in C (xtx_fe_code() in src/fe.c: direct
## indexing for integer values with a compact range, hashing otherwise;
## the levels are then sorted as sort(unique(v), method = "radix") sorts
## them). Other types, and strings that occur in several encodings, as
## sort(unique()) and match().
xtx_fe_code <- function(v) {
    if (is.factor(v)) {
        r <- .Call(C_xtx_fe_code, as.integer(v), nlevels(v) + 1)
        if (!is.null(r)) {
            return(list(codes = r[[1L]], G = r[[2L]], levels = levels(v)[r[[3L]]], n = r[[4L]]))
        }
        cd <- xtx_fe_compact(as.integer(v), nlevels(v))
        return(list(codes = cd$codes, G = cd$G, levels = levels(v)[cd$used]))
    }
    if (is.logical(v)) {
        v <- as.integer(v)
    }
    if (is.numeric(v) || (is.character(v) && is.null(attributes(v)))) {
        r <- .Call(C_xtx_fe_code, v, max(4 * length(v), 1e6))
        if (!is.null(r)) {
            if (length(r) == 4L) {
                return(list(codes = r[[1L]], G = r[[2L]], levels = r[[3L]], n = r[[4L]]))
            }
            ## hashed: levels in order of first appearance, sorted here
            ## (as plain values: not for a class with its own order)
            u <- r[[3L]]
            if (is.null(oldClass(v)) && (!is.character(u) || !anyDuplicated(u))) {
                o <- order(u, method = "radix")
                rank <- integer(length(o))
                rank[o] <- seq_along(o)
                return(list(codes = .Call(C_xtx_fe_recode, r[[1L]], rank), G = r[[2L]], levels = u[o], n = r[[4L]][o]))
            }
        }
    }
    u <- sort(unique(v), method = "radix")
    list(codes = match(v, u), G = length(u), levels = u)
}

## Renumber codes so that the levels that occur are 1..G.
xtx_fe_compact <- function(cd, G) {
    used <- tabulate(cd, nbins = G) > 0L
    if (all(used)) {
        return(list(codes = cd, G = G, used = used))
    }
    map <- cumsum(used)
    list(codes = map[cd], G = sum(used), used = used)
}

## Codes of an FE (one or several variables, columns of `d`), with its
## levels as a data frame with one column per variable.
xtx_fe_code_term <- function(d, vars) {
    if (length(vars) == 1L) {
        cd <- xtx_fe_code(d[[vars]])
        lv <- list(cd$levels)
        names(lv) <- vars
        return(list(codes = cd$codes, G = cd$G, levels = as.data.frame(lv, stringsAsFactors = FALSE), n = cd$n))
    }
    parts <- lapply(vars, function(v) xtx_fe_code(d[[v]]))
    ## the codes of the pairs, in turn (C): sorted as the levels of the
    ## key, with the first row of each level, which gives its components
    comb <- list(codes = parts[[1L]]$codes, G = parts[[1L]]$G)
    for (k in seq_along(parts)[-1L]) {
        r <- .Call(C_xtx_fe_code_pair, comb$codes, comb$G, parts[[k]]$codes, parts[[k]]$G)
        comb <- list(codes = r[[1L]], G = r[[2L]], first = r[[3L]], n = r[[4L]])
    }
    lv <- lapply(parts, function(p) p$levels[p$codes[comb$first]])
    names(lv) <- vars
    list(codes = comb$codes, G = comb$G, levels = as.data.frame(lv, stringsAsFactors = FALSE), n = comb$n)
}

xtx_c_subset <- function(col, keep, x2) {
    if (is.null(col)) {
        return(NULL)
    }
    if (xtx_is_codes(col)) {
        stop("Codes change with the rows: compute them again.", call. = FALSE)
    }
    if (xtx_is_column(col)) {
        return(xtx_c_on(col, x2))
    }
    k <- if (is.logical(keep) && !anyNA(keep)) keep else !is.na(keep) & keep
    if (is.data.frame(col) || is.matrix(col)) col[k, , drop = FALSE] else col[k]
}

xtx_p_nested <- function(a, b) {
    if (identical(a, b)) {
        return(TRUE)
    }
    if (!xtx_is_column(a$codes) && !xtx_is_column(b$codes)) {
        return(.Call(C_xtx_fe_nested, a$codes, b$codes, b$G))
    }
    ct <- xtx_p_crosstab(a, b) # Ga x Gb
    all(diff(ct@p) == 1L)
}

xtx_p_center <- function(x, moments = NULL) {
    if (inherits(x, "xtx_remote")) {
        if (!isTRUE(getOption("xtx.remote_center", TRUE))) {
            return(NULL)
        }
        ctr <- xtx_center(x)
        if (is.null(ctr)) {
            return(NULL)
        }
        x2 <- xtx_shifted(x, ctr$shift)
        x2$cache <- new.env(parent = emptyenv())
        x2$from <- c(x$id, x$from)
        x2$id <- xtx_tmp_name("xtx")
        return(list(x = x2, T = ctr$T))
    }
    mt <- x$training_terms
    mf <- x$vars
    if (is.null(mt) || is.null(mf)) {
        return(NULL)
    }
    ## (the sums of the cross-product of the fit, when it gives one: the
    ## fit computes it anyway, and reuses it when no centering applies)
    sums <- if (is.function(moments)) xtx_center_sums(x$setup, moments(), nrow(x))
    ctr <- xtx_center_memory(mt, mf, x$contrasts, sums, cache = attr(x$setup, "xtx_shared"))
    if (is.null(ctr)) {
        return(NULL)
    }
    ## The centered design: x with its shifted variables replaced (the columns
    ## as stored, as T was found: design.matrix#r6g7), which shares the
    ## set-up of x. It is kept in the cache of x for the same shift: a fit of
    ## a generalized linear model decides the shift from the rows, not the
    ## weights, so every step of its iterations (and every refit of x with
    ## other weights, as in a bootstrap) finds it there. Kept with the
    ## variables it was made from, and used only for those (a design's
    ## variables never change; this guards against a copy of x whose
    ## variables were changed by hand, which would share its cache).
    hit <- if (is.environment(x$cache)) x$cache$centered
    if (!is.null(hit) && identical(hit$shift, ctr$shift) && identical(hit$vars, mf)) {
        return(list(x = hit$x, T = ctr$T))
    }
    vals <- lapply(names(ctr$shift), function(nm) mf[[nm]] - ctr$shift[[nm]])
    names(vals) <- names(ctr$shift)
    xc <- design_replace(x, vals)
    if (is.environment(x$cache)) {
        x$cache$centered <- list(shift = ctr$shift, vars = mf, x = xc)
    }
    list(x = xc, T = ctr$T)
}
