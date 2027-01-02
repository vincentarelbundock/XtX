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
##   (is.na(key): xtx_c_present(), which takes the columns of a key of
##       any type)
##   xtx_group_rows(D, keys, cache, query)
##       remotely, the rows of a statement that returns one per group, in the
##       order of the groups in memory, and the levels of the key.
##   xtx_p_nested(a, b)
##       for two xtx_c_codes() groupings: is each level of b in one level of
##       a? (In memory one pass in C; remotely from the crosstab.)
##   xtx_p_center(x)
##       the design with numeric variables shifted by their mean (in a
##       sample of rows), when that design is X T with T unit upper
##       triangular: list(x = the shifted design, T), or NULL. In memory the
##       design is rebuilt from its model frame, its columns as stored (a
##       column I(x^2) or log(x) is shifted on its own, not rebuilt from a
##       shifted x); remotely the variables' SQL (or the chunks' shift)
##       changes, as in xtx_center(), each variable on its own.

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
            if (typeof(key) != "integer") {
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
        i <- xtx_key_match(kd, levels)$codes
        return(if (mat) values[i, , drop = FALSE] else values[i])
    }
    vm <- if (mat) values else matrix(values, ncol = 1L)
    vcols <- paste0("v", seq_len(ncol(vm)))
    ## (the key's frame, with its nodes: the lookup reads them)
    frame <- unclass(key)$frame
    con <- xtx_con(frame)
    ksql <- unclass(key)$sql
    tab <- if (is.null(levels)) data.frame(code = seq_len(nrow(vm))) else as.data.frame(levels, stringsAsFactors = FALSE)
    if (length(ksql) != ncol(tab)) {
        stop("`key` and `levels` have different numbers of columns.", call. = FALSE)
    }
    names(tab) <- paste0("k", seq_along(ksql))
    tab[] <- lapply(tab, function(x) if (is.factor(x)) as.character(x) else x)
    if (xtx_is_db(con) && con$dialect != "sqlite") {
        ## (the drivers cut a time, a number of seconds that can be just below its microsecond, after 6 digits)
        tab[] <- lapply(tab, function(x) if (inherits(x, "POSIXct")) x + 2.5e-7 else x)
    }
    text <- vapply(tab, is.character, NA)
    for (j in seq_along(vcols)) {
        tab[[vcols[j]]] <- if (int) as.integer(vm[, j]) else vm[, j]
    }
    ## (a temporary table, which goes once nothing refers to `holder`, that
    ## is to the node)
    tn <- xtx_tmp_name("xtx_lookup")
    xtx_drop_unused(con)
    xtx_write_lookup(frame, tn, tab, ksql, names(levels))
    holder <- new.env(parent = emptyenv())
    holder$con <- con
    xtx_drop_later(holder, tn)
    stem <- xtx_node_stem("lk", frame)
    col <- paste0(stem, if (mat) paste0("_", seq_along(vcols)))
    ## (a node: each read that names the column joins the table to its
    ## source, once)
    node <- xtx_node(
        "lookup",
        stem,
        col,
        xtx_frame_nodes(frame),
        xtx_sql_text(frame, "joined", col),
        xtx_sql_text(frame, "join", xtx_qi(frame, tn), ksql, text),
        ref = list(table = tn, key = ksql, type = if (int) "integer" else "double", holder = holder)
    )
    xtx_column(xtx_frame_add(xtx_remote_unscaled(frame), node), xtx_sql_fn("column", col))
}

## A data frame written to the temporary table `name`: registered with
## DuckDB and copied by one statement (DBI::dbWriteTable() first probes
## for the table, which costs much more than the copy of a lookup table).
## Returns the number of rows; none if a key of `times`, SQL over the rows of
## `select`, is in nanoseconds (DuckDB).
xtx_write_temp <- function(con, name, df, select = NULL, times = NULL) {
    if (xtx_is_db(con)) {
        DBI::dbWriteTable(con$con, name, df, temporary = TRUE)
        return(invisible(nrow(df)))
    }
    reg <- paste0(name, "_r")
    duckdb::duckdb_register(con, reg, df)
    on.exit(duckdb::duckdb_unregister(con, reg))
    invisible(xtx_db_execute(con, .Call(C_xtx_c_sql_text, "copy", list(name, reg, select, times))))
}

## The row of `levels` with the same values as each row of `key` (lists of
## variables; NA for none, or for a missing value), and `problem`, which is not
## 0 when a level has a missing value or is there twice. Numbers and logical
## values are compared by their value (in C), as two dates, two times or two
## time differences, whose text drops digits; any other pair of types as text (as
## lookup tables compare them).
xtx_key_match <- function(key, levels) {
    number <- function(v) !is.object(v) && is.null(dim(v)) && (is.numeric(v) || is.logical(v))
    key <- unname(as.list(key))
    levels <- unname(as.list(levels))
    for (j in seq_along(key)) {
        for (class in c("Date", "POSIXct", "difftime")) {
            if (inherits(key[[j]], class) && inherits(levels[[j]], class)) {
                seconds <- function(v) if (class == "difftime") as.double(v, units = "secs") else as.double(unclass(v))
                key[[j]] <- seconds(key[[j]])
                levels[[j]] <- seconds(levels[[j]])
            }
        }
        if (!number(key[[j]]) || !number(levels[[j]])) {
            key[[j]] <- xtx_key_text(key[[j]])
            levels[[j]] <- xtx_key_text(levels[[j]])
        }
    }
    stats::setNames(.Call(C_xtx_key_match, key, levels), c("codes", "problem"))
}

## The values of a key as text, doubles to 17 digits.
xtx_key_text <- function(v) {
    out <- if (is.double(v)) format(v, digits = 17, trim = TRUE) else as.character(v)
    out[is.na(v)] <- NA_character_
    enc2utf8(out)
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
    if (any(vapply(levels, inherits, NA, "POSIXct")) && anyDuplicated(levels)) xtx_times_cut(cache$names)
    ord <- xtx_key_order(levels, text)
    list(rows = rows[ord, , drop = FALSE], levels = xtx_key_levels(levels[ord, , drop = FALSE], cache$bare))
}

## The table `name` of a lookup, with the levels of the keys `ksql` first. A
## level that is a time must be the time of the database, or its rows would
## find none. R holds the microseconds until 2^33 seconds from 1970, and cuts
## the nanoseconds of DuckDB: no level is copied if a key has those, and then,
## as for later times, the text of the times in the database is read.
xtx_write_lookup <- function(frame, name, tab, ksql, names) {
    con <- xtx_con(frame)
    time <- vapply(tab[seq_along(ksql)], inherits, NA, "POSIXct", USE.NAMES = FALSE)
    if (!any(time) || (xtx_is_db(con) && con$dialect == "sqlite")) return(xtx_write_temp(con, name, tab))
    keys <- ksql[time]
    fr <- xtx_frame_ready(frame, keys)
    check <- function() {
        exact <- xtx_query(fr, xtx_sql_reduce(fr, "sum", keys, NULL, text = rep(TRUE, length(keys))))
        for (text in exact[seq_along(keys)]) {
            year <- suppressWarnings(as.numeric(sub("-.*", "", text)))
            late <- is.finite(year) & (year < 1698 | year > 2241 | grepl("BC", text, fixed = TRUE))
            fraction <- ifelse(grepl(".", text, fixed = TRUE), sub("^[^.]*(\\.[0-9]+).*$", "0\\1", text), "0")
            ## (R holds the later times to 2^-10 seconds at least)
            if (any(grepl("\\.[0-9]{6}[0-9]*[1-9]", fraction)) || any((as.numeric(fraction[late]) * 1024) %% 1 != 0)) {
                xtx_times_cut(names[time])
            }
        }
    }
    late <- function(k) any(is.finite(k) & abs(as.double(k)) >= 2^33)
    if (any(vapply(tab[seq_along(ksql)][time], late, NA))) check()
    if (xtx_is_db(con)) return(xtx_write_temp(con, name, tab))
    if (nrow(tab) && !xtx_write_temp(con, name, tab, fr$src$select, keys)) {
        check()
        xtx_db_execute(con, .Call(C_xtx_c_sql_text, "drop_table", list(name)))
        xtx_write_temp(con, name, tab)
    }
}

xtx_times_cut <- function(names) {
    stop(
        sprintf("The times of the key `%s` have more digits than R can hold: ", paste(names, collapse = "`, `")),
        "round them in the database, for instance to microseconds.",
        call. = FALSE
    )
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

## A key in memory of 64-bit integers of the package bit64 (doubles whose
## bits are the integers): numbers if R tells them apart; if not, a factor
## of their text, in the order of the values.
xtx_key_integer64 <- function(v) {
    if (!requireNamespace("bit64", quietly = TRUE)) {
        stop("`key`: a variable of class integer64 needs the package bit64.", call. = FALSE)
    }
    x <- suppressWarnings(as.double(v))
    if (!any(abs(x) >= 2^53, na.rm = TRUE)) return(x)
    factor(as.character(v), as.character(sort(unique(v))))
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

## In memory, the groups of a key, a named list of variables (numbers, logical
## values, text and factors): the code of each row, G, the levels that occur,
## sorted (a data frame; logical values as integers), and the rows of each (n).
## Or the number of the first variable with a missing value. The core decides
## everything (c/src/keys.c).
xtx_key_groups <- function(key) {
    out <- .Call(C_xtx_key_groups, key) %||%
        .Call(C_xtx_key_groups, lapply(key, function(v) if (is.character(v)) enc2utf8(v) else v))
    if (is.list(out)) {
        for (j in seq_along(key)) {
            if (is.factor(key[[j]])) out$levels[[j]] <- levels(key[[j]])[out$levels[[j]]]
        }
        out$levels <- as.data.frame(out$levels, stringsAsFactors = FALSE, optional = TRUE)
    }
    out
}

xtx_p_nested <- function(a, b) {
    if (!xtx_is_column(a$codes) && !xtx_is_column(b$codes)) {
        ## The caller checked row alignment before extracting the codes.
        if (!is.null(a$codes) && !is.null(b$codes) && identical(a$G, b$G) &&
            .Call(C_xtx_same_storage, list(a$codes), list(b$codes))) return(TRUE)
        return(.Call(C_xtx_fe_nested, a$codes, b$codes, b$G))
    }
    if (identical(a, b)) return(TRUE)
    ct <- xtx_p_crosstab(a, b) # Ga x Gb
    all(diff(ct@p) == 1L)
}

xtx_p_center <- function(x) {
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
        x2$id <- xtx_tmp_name("xtx")
        return(list(x = x2, T = ctr$T))
    }
    ## Check the switch before lookup, including on a warm QR refit.
    if (!isTRUE(getOption("xtx.fe_center", TRUE))) return(NULL)
    mf <- xtx_vars(x)
    if (is.null(mf)) {
        return(NULL)
    }
    ## QR and weighted refits share the shifted rows of an owned design.
    ## Rebuild T from the layout proof so a second square matrix need not
    ## live in the cache. Replacements inherit only the proof.
    cache <- xtx_data_cache(x)
    if (!is.null(cache)) {
        key <- list(cache$owner, cache$layout, x$contrasts, x$alignment)
        hit <- cache$centered
        if (!is.null(hit) && identical(hit$key, key, extptr.as.ref = TRUE)) {
            if (is.null(hit$shift)) return(NULL)
            ctr <- xtx_center_cached(cache, hit$shift)
            if (!is.null(ctr)) return(list(x = hit$x, T = ctr$T))
        }
    }
    ctr <- xtx_center_memory(x)
    xc <- NULL
    if (!is.null(ctr)) {
        vals <- lapply(names(ctr$shift), function(nm) xtx_method_input(.subset2(mf, nm)) - ctr$shift[[nm]])
        names(vals) <- names(ctr$shift)
        xc <- design_replace(x, vals)
    }
    if (!is.null(cache)) cache$centered <- list(key = key, shift = ctr$shift, x = xc)
    if (!is.null(ctr)) list(x = xc, T = ctr$T)
}
