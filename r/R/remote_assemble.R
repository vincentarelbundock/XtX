## Assembly of remote products in the C core (core/assemble.c, src/remote.c).
##
## The scan of the database (xtx_sql_scan()) returns, for each pair of terms
## (and for each term, with the responses), the sums of the products of the
## terms' numeric columns by cell of the combined levels of their factors:
## the cells as codes (keys decoded by xtx_sql_decode()) and the sums, the
## same moments the in-memory kernels accumulate from rows. The core turns
## them into X'X, X'y and sums by group: through a dense table and the
## kernels' own contraction with the contrasts when the table of a pair is
## within the cap of the in-memory path (2^23 doubles), else by adding each
## cell to the block (client memory follows the cells, not the product of
## the levels). Nothing here builds a sparse matrix.
##
## The core's unit is a term of the design with its components (factors
## with their contrasts one by one, numeric variables), read off the set-up
## of the prototype design (D$sql_comps, from xtx_sql_layout()); the parts
## of a term with matrix variables are its numeric products u. Without
## the set-up (D$sql_layout is "grid", or a design rebuilt from its
## description), each part is a "general" unit with its matrix C_t as a
## whole, which is only added cell by cell.

## The units of the design (cached): `desc`, what the core takes for each
## (off, count, kind, var, size, fnc, cm, C), and for each part of
## D$sql_terms its unit (1-based) and numeric product u (0-based), 0 and 0
## for a part with no columns.
xtx_sql_units <- function(D) {
    if (!is.null(D$cache$units)) {
        return(D$cache$units)
    }
    st <- D$sql_terms
    term_of <- vapply(st, function(t) t$term, 1L)
    unit <- integer(length(st))
    u <- integer(length(st))
    desc <- list()
    for (k in seq_along(D$terms)) {
        rs <- which(term_of == k & vapply(st, function(t) length(t$cols) > 0L, NA))
        if (!length(rs)) {
            next
        }
        cols <- st[[rs[1L]]]$cols
        if (!identical(as.integer(cols), as.integer(cols[1L] + seq_along(cols) - 1L))) {
            stop("internal error: the columns of a term are not consecutive", call. = FALSE)
        }
        off <- as.integer(cols[1L] - 1L)
        cm <- D$sql_comps[[rs[1L]]]
        ns <- if (is.null(cm)) NA_real_ else prod(as.numeric(cm$size[cm$kind == 1L]))
        if (!is.null(cm) && length(cm$kind) < 32L && length(rs) == ns) {
            desc[[length(desc) + 1L]] <- list(off, length(cols), cm$kind, cm$var - 1L, cm$size, cm$fnc, cm$cm, NULL)
            unit[rs] <- length(desc)
            u[rs] <- seq_along(rs) - 1L
        } else {
            for (r in rs) {
                p <- st[[r]]
                desc[[length(desc) + 1L]] <- list(
                    off,
                    length(cols),
                    rep(0L, length(p$S)),
                    as.integer(p$S) - 1L,
                    as.integer(p$L),
                    rep(1L, length(p$S)),
                    NULL,
                    p$C
                )
                unit[r] <- length(desc)
            }
        }
    }
    out <- list(desc = desc, unit = unit, u = u)
    D$cache$units <- out
    out
}

## One item of the core: the cells of scan result `g` (list(res, m)) of the
## products of part `s` (and part `t`, or NA), response k (0-based) and the
## group of each cell (grp, 0-based).
xtx_sql_item <- function(U, s, t, g, k = 0L, grp = NULL) {
    nm <- grep("^__xtx_c[0-9]+$", names(g$res), value = TRUE)
    list(
        U$unit[s] - 1L,
        U$u[s],
        if (is.na(t)) 0L else U$unit[t] - 1L,
        if (is.na(t)) 0L else U$u[t],
        as.integer(k),
        as.integer(substring(nm, 8L)) - 1L,
        unname(lapply(as.list(g$res)[nm], as.integer)),
        grp,
        as.double(g$m)
    )
}

## The cap of the dense table of a pair of cells: that of the in-memory
## kernels, unless the option xtx.remote_assemble_cap is set (tests).
xtx_assemble_cap <- function() getOption("xtx.remote_assemble_cap")

## Which way the last assembly went: c(dense = tables built, direct = pairs added cell by cell).
xtx_assembled <- function(out) {
    the$assembled <- stats::setNames(attr(out, "paths"), c("dense", "direct"))
    attr(out, "paths") <- NULL
    out
}

## X'WX (p x p) from the items of the pairs of parts.
xtx_assemble_gram <- function(D, items) {
    U <- xtx_sql_units(D)
    xtx_assembled(.Call(C_xtx_remote_gram, U$desc, items, D$p, length(D$vars), xtx_assemble_cap()))
}

## X'WY (p x K).
xtx_assemble_xty <- function(D, items, K) {
    U <- xtx_sql_units(D)
    xtx_assembled(.Call(C_xtx_remote_xty, U$desc, items, D$p, length(D$vars), as.integer(K), xtx_assemble_cap()))
}

## The sums of the columns within `G` groups (G x p).
xtx_assemble_gsum <- function(D, items, G) {
    U <- xtx_sql_units(D)
    xtx_assembled(.Call(C_xtx_remote_gsum, U$desc, items, D$p, length(D$vars), as.integer(G), xtx_assemble_cap()))
}

## The rules for missing values (core/assemble.c): `cols` (1-based) the
## columns with a missing value, `ymiss` a logical per response, `naw` a
## missing weight. Any of xtx, xty, yty may be NULL.
xtx_assemble_na <- function(D, xtx, xty, yty, cols, ymiss, naw) {
    K <- if (!is.null(xty)) ncol(xty) else if (!is.null(yty)) ncol(yty) else 0L
    if (!length(cols) && !any(ymiss) && !isTRUE(naw)) {
        return(list(xtx = xtx, xty = xty, yty = yty))
    }
    r <- .Call(C_xtx_remote_na, xtx, xty, yty, as.integer(cols), as.logical(ymiss), isTRUE(naw), D$p, K)
    list(xtx = r[[1L]], xty = r[[2L]], yty = r[[3L]])
}

## The same for sums by group (G x p): `gna` a logical per group (NULL: all).
xtx_assemble_na_gsum <- function(sums, cols, gna, naw) {
    if (!length(cols) && !isTRUE(naw)) {
        return(sums)
    }
    .Call(C_xtx_remote_na_gsum, sums, as.integer(cols), gna, isTRUE(naw))
}
