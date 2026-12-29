## The neutral description of a remote design (Kata xfhj, step 2 of
## notes/remote-shared-sql.md; not "spec": xtx_remote_spec() builds a design
## for scoring): everything the SQL generators of the engine
## (xtx_sql_base(), xtx_sql_request(), xtx_sql_moments(), xtx_sql_colsums()) read
## from a design, as plain data (lists, strings, numbers) that a program in
## another language can use to produce the same statements. Internal, and
## nothing in the package uses it yet.
##
## What it holds, and what the generators read:
##   source$select, source$types   D$src$select, D$src$types (nothing else of D$src)
##   filter, na, n, p, colnames    D$filter, D$na, D$cache$n %||% D$n, D$p, D$colnames
##   vars                          D$vars: kind, col, levels, and `sql`, the
##                                 SQL of a numeric variable (one expression per
##                                 column of a matrix variable), which the host
##                                 translated from its own expression
##   terms, assign                 D$terms (index, label, vars), D$assign
##   parts                         D$sql_terms: S, L, Lt, M, strides, cols, C
##                                 (C as a list of rows)
## Variable and term indices are 1-based, as in R. Identifiers (`col`) are
## raw names: quoting is a rule of the SQL dialect, applied by the generator.
## The request (which sums, which responses and weights, the compression
## cap) is separate: see xtx_remote_request().
xtx_remote_describe <- function(D) {
    I <- base::I
    vars <- lapply(seq_along(D$vars), function(j) {
        v <- D$vars[[j]]
        list(
            id = j,
            name = v$name,
            kind = v$kind,
            col = v$col,
            sql = if (identical(v$kind, "numeric")) I(as.character(v$sql)),
            levels = if (!is.null(v$levels)) I(as.character(v$levels))
        )
    })
    parts <- lapply(D$sql_terms, function(t) {
        list(
            term = t$term,
            S = I(as.integer(t$S)),
            L = I(as.integer(t$L)),
            Lt = as.integer(t$Lt),
            M = I(as.character(t$M)),
            strides = I(as.numeric(t$strides)),
            cols = I(as.integer(t$cols)),
            C = lapply(seq_len(nrow(t$C)), function(i) I(as.numeric(t$C[i, ])))
        )
    })
    terms <- lapply(D$terms, function(t) list(index = t$index, label = t$label, vars = I(as.integer(t$vars))))
    types <- D$src$types
    list(
        version = 1L,
        source = list(select = D$src$select, types = stats::setNames(lapply(types, function(x) x), names(types))),
        filter = D$filter,
        na = D$na,
        n = as.numeric(xtx_remote_rows(D)),
        p = as.integer(D$p),
        colnames = I(as.character(D$colnames)),
        assign = I(as.integer(D$assign)),
        vars = vars,
        terms = terms,
        parts = parts
    )
}

## The request of a product, in the same neutral form: the arguments of
## xtx_sql_moments() (op "moments") or xtx_sql_colsums() (op "colsums").
xtx_remote_request <- function(op, ...) {
    a <- list(...)
    I <- base::I
    switch(
        op,
        moments = list(
            op = op,
            ys = I(as.character(a$ys %||% character())),
            w = a$w,
            wy = a$wy,
            gram = isTRUE(a$gram %||% TRUE),
            cap = a$cap,
            sum_y = isTRUE(a$sum_y)
        ),
        colsums = list(op = op, group = a$group, w = a$w, mean = isTRUE(a$mean), cap = a$cap),
        stop("unknown request: ", op)
    )
}

## A design with only what the spec holds, to test that the spec is
## complete: the generators run on it as on the original. (`con` only
## quotes identifiers; no data is read.) With a spec read back from JSON,
## numbers in vectors may be lists: simplify them first.
xtx_remote_from_spec <- function(spec, con) {
    num <- function(x) as.numeric(unlist(x))
    vars <- lapply(spec$vars, function(v) {
        list(
            name = v$name,
            kind = v$kind,
            col = v$col,
            sql = if (!is.null(v$sql)) as.character(unlist(v$sql)),
            levels = if (!is.null(v$levels)) as.character(unlist(v$levels))
        )
    })
    names(vars) <- vapply(vars, function(v) v$name, "")
    terms <- lapply(spec$terms, function(t) {
        list(index = as.integer(t$index), label = t$label, vars = as.integer(unlist(t$vars)))
    })
    parts <- lapply(spec$parts, function(t) {
        C <- do.call(rbind, lapply(t$C, num))
        if (is.null(C)) {
            C <- matrix(0, 0L, 0L)
        }
        list(
            term = as.integer(t$term),
            S = as.integer(unlist(t$S)),
            L = as.integer(unlist(t$L)),
            Lt = as.integer(t$Lt),
            M = as.character(unlist(t$M)),
            strides = num(t$strides),
            cols = as.integer(unlist(t$cols)),
            C = C
        )
    })
    cache <- new.env(parent = emptyenv())
    cache$n <- spec$n
    holder <- new.env(parent = emptyenv())
    holder$con <- con
    structure(
        list(
            src = list(select = spec$source$select, types = unlist(spec$source$types), holder = holder),
            vars = vars,
            terms = terms,
            sql_terms = parts,
            filter = spec$filter,
            na = spec$na,
            n = spec$n,
            p = as.integer(spec$p),
            colnames = as.character(unlist(spec$colnames)),
            assign = as.integer(unlist(spec$assign)),
            cache = cache
        ),
        class = "xtx_remote"
    )
}

## A small JSON writer (the package has no JSON dependency). Named lists are
## objects, unnamed lists arrays; an atomic vector of length one is a scalar
## unless it is marked with I() (as every vector of the spec is); NULL and NA
## are null. Numbers are written with 17 significant digits (exact).
xtx_json <- function(x) {
    str <- function(s) {
        s <- gsub("\\", "\\\\", s, fixed = TRUE)
        s <- gsub("\"", "\\\"", s, fixed = TRUE)
        s <- gsub("\n", "\\n", s, fixed = TRUE)
        s <- gsub("\r", "\\r", s, fixed = TRUE)
        s <- gsub("\t", "\\t", s, fixed = TRUE)
        paste0("\"", s, "\"")
    }
    one <- function(v) {
        if (is.na(v)) {
            return("null")
        }
        if (is.character(v)) {
            return(str(v))
        }
        if (is.logical(v)) {
            return(if (v) "true" else "false")
        }
        if (is.integer(v)) {
            return(sprintf("%d", v))
        }
        if (!is.finite(v)) {
            stop("a non-finite number cannot be written as JSON", call. = FALSE)
        }
        sprintf("%.17g", v)
    }
    w <- function(x) {
        if (is.null(x)) {
            return("null")
        }
        if (is.list(x)) {
            if (!is.null(names(x))) {
                return(paste0("{", paste(paste0(str(names(x)), ":", vapply(x, w, "")), collapse = ","), "}"))
            }
            return(paste0("[", paste(vapply(x, w, ""), collapse = ","), "]"))
        }
        if (length(x) == 1L && !inherits(x, "AsIs")) {
            return(one(x))
        }
        paste0("[", paste(vapply(x, one, ""), collapse = ","), "]")
    }
    w(x)
}
