## Grouping and coefficient positions do not change with the weights.
## Cache the observed pairs and the order required by the sparse triangle.
## The smaller of a pair lookup and one id per row suffices for each map.
xtx_pair_map <- function(keys, i, j) {
    x <- keys[[i]]
    y <- keys[[j]]
    n <- length(x)
    levels <- as.double(nlevels(x)) * nlevels(y)
    rows <- if (n > 1L) .Call(C_xtx_cell_map, list(x, y), n - 1L)
    first <- if (is.null(rows)) seq_len(n) else rows[[2L]]
    a <- as.integer(x)[first]
    b <- as.integer(y)[first]
    if (levels < n) {
        id <- integer(levels)
        id[a + (b - 1L) * nlevels(x)] <- seq_along(a)
        map <- list(i, j, id)
    } else {
        map <- if (is.null(rows)) first else rows[[1L]]
    }
    list(a = a, b = b, map = map)
}

xtx_pair_pattern <- function(layout, p) {
    groups <- layout$pairs
    keys <- layout$keys
    root <- layout$root
    triplets <- blocks <- list()
    left <- layout$work
    offset <- 0
    ## A block uses the same grouping for every requested basis product.
    ## One moment may feed several coefficients, e.g. a group intercept
    ## crossed with the common slope and with its own varying slope.
    block <- function(map, m, cols, tags, other = NULL, other_tags = NULL) {
        terms <- integer()
        add <- function(i, j, a, b) {
            keep <- i != 0L & j != 0L
            if (!any(keep)) return()
            i <- i[keep]
            j <- j[keep]
            left <<- left - 2 * length(i) + sum(i == j)
            if (left <= 0) return()
            key <- min(a, b) + (max(a, b) - 1L) * length(root)
            t <- match(key, terms)
            if (is.na(t)) {
                terms <<- c(terms, key)
                t <- length(terms)
            }
            at <- offset + (t - 1) * m + which(keep)
            triplets[[length(triplets) + 1L]] <<- list(i = pmin(i, j), j = pmax(i, j), at = at)
        }
        for (a in seq_along(tags)) {
            if (is.null(other)) {
                for (b in seq_len(a)) add(cols[a, ], cols[b, ], tags[a], tags[b])
                if (!is.null(map)) {
                    for (b in seq_along(root)) add(cols[a, ], rep.int(root[b], m), tags[a], b)
                }
            } else {
                for (b in seq_along(other_tags)) add(cols[a, ], other[b, ], tags[a], other_tags[b])
            }
            if (left <= 0) return(FALSE)
        }
        if (length(terms)) {
            blocks[[length(blocks) + 1L]] <<- list(map, m, terms)
            offset <<- offset + as.double(m) * length(terms)
        }
        TRUE
    }
    if (!block(NULL, 1L, matrix(root), seq_along(root))) return(NULL)
    for (i in seq_along(groups)) {
        g <- groups[[i]]
        if (!block(list(i), ncol(g$id), g$id, g$tag)) return(NULL)
        for (j in seq_len(i - 1L)) {
            h <- groups[[j]]
            e <- xtx_pair_map(keys, i, j)
            if (!block(e$map, length(e$a), g$id[, e$a, drop = FALSE], g$tag,
                       h$id[, e$b, drop = FALSE], h$tag)) return(NULL)
        }
    }
    join <- function(field) unlist(lapply(triplets, `[[`, field), use.names = FALSE)
    ## Numeric entries of the template are indices into the moments.
    H <- Matrix::sparseMatrix(i = join("i"), j = join("j"), x = join("at"), dims = c(p, p), symmetric = TRUE)
    list(H = H, blocks = blocks, size = offset)
}

xtx_pair_gram <- function(layout, w, p) {
    cache <- layout$cache
    if (!isTRUE(cache$ready)) {
        cache$pattern <- xtx_pair_pattern(layout, p)
        cache$ready <- TRUE
    }
    pattern <- cache$pattern
    if (is.null(pattern)) return(NULL)
    H <- pattern$H
    moments <- .Call(C_xtx_pair_values, pattern$blocks, layout$basis, w, layout$keys, pattern$size)
    H@x <- moments[H@x]
    if (any(!is.finite(H@x))) return(NULL)
    H
}
