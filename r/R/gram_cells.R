## A cell is an observed tuple of factor levels. Inside it each row
## is a numeric basis times a sparse coefficient map T. Derive T from
## compiled term order (first variable varies fastest), never labels.
xtx_cells <- function(plan) {
    cache <- plan$cells
    if (!isTRUE(cache$ready)) {
        cache$layout <- xtx_cell_layout(plan$x, plan$joint)
        cache$ready <- TRUE
    }
    cache$layout
}

xtx_cell_layout <- function(x, joint) {
    if (!inherits(x, "xtx_matrix") || xtx_is_comb(x) || is.null(x$setup)) {
        return(NULL)
    }
    s <- x$setup
    if (!s$intercept || !s$nterms) {
        return(NULL)
    }
    used <- which(rowSums(s$factors != 0L) > 0L)
    f <- used[s$nlevs[used] > 0L]
    v <- setdiff(used, f)
    if (
        !length(f) ||
            (!joint && length(f) > 1L) ||
            any(s$factors[f, , drop = FALSE] > 1L) ||
            !all(vapply(s$contr1[f], inherits, TRUE, "xtx_cmap")) ||
            !all(vapply(x$vars[f], is.factor, TRUE))
    ) {
        return(NULL)
    }
    terms <- split(seq_along(s$assign), s$assign)
    active <- s$factors != 0L
    factors <- active[f, , drop = FALSE]
    degree <- colSums(factors)
    if (any(rowSums(factors[, colSums(active) == 1L, drop = FALSE]) != 1L)) {
        return(NULL)
    }
    ## Every numeric term needs a common coefficient vector, whether
    ## it varies with all factors, some factors, or none of them.
    numeric_terms <- lapply(seq_len(s$nterms), function(j) v[active[v, j]])
    key <- vapply(numeric_terms, paste, "", collapse = ",")
    pure <- which(!degree)
    source <- match(key, c("", key[pure]))
    if (anyNA(source) || anyDuplicated(key[pure])) {
        return(NULL)
    }
    root <- c(1L, unlist(terms[as.character(pure)], use.names = FALSE))
    q <- length(root)
    width <- c(1L, lengths(terms[as.character(pure)]))
    k <- 1 + sum(width[source])
    n <- nrow(x)
    ## Count gather and scatter terms and local matrix products.
    ## Building a row map adds one visit per factor code. Stop counting once
    ## no possible reduction in term visits remains.
    row_work <- 2 * n * k
    cell_work <- 2 * k + q^2
    limit <- floor((row_work - n * length(f)) / cell_work)
    if (q^2 > .Machine$integer.max) {
        return(NULL)
    }
    keys <- x$vars[f]
    additive <- length(f) >= 2L && all(degree <= 1L)
    ids <- if (limit >= 1) .Call(C_xtx_cell_map, keys, as.integer(limit))
    size <- length(ids[[2L]])
    paired <- FALSE
    if (!size && additive) {
        ## An upper bound on the number of off-diagonal factor pairs,
        ## including all their varying coefficients. No sampling needed.
        widths <- as.vector(factors %*% width[source])
        levels <- as.double(s$nlevs[f])
        edges <- 0
        for (a in seq_along(f)) {
            b <- seq_len(a - 1L)
            edges <- edges + sum(widths[a] * widths[b] * pmin(n, levels[a] * levels[b]))
        }
        terms_per_row <- sum(widths)
        ## One pair has two endpoints. Prefer tables only when even
        ## their worst case visits fewer endpoints than input terms.
        paired <- 2 * edges < n * terms_per_row
    }
    if (!paired && !size) {
        return(NULL)
    }
    if (!paired) {
        first <- ids[[2L]]
        codes <- lapply(seq_along(f), function(i) as.integer(s$contr1[[f[i]]])[as.integer(keys[[i]][first])])
    }
    basis <- list()
    for (j in pure) {
        cols <- list(1)
        for (i in numeric_terms[[j]]) {
            a <- x$vars[[i]]
            if (!is.numeric(a)) {
                return(NULL)
            }
            cols <- do.call(
                c,
                lapply(seq_len(s$columns[i]), function(h) {
                    z <- as.double(if (is.matrix(a)) a[, h] else a)
                    if (identical(cols, list(1))) list(z) else lapply(cols, `*`, z)
                })
            )
        }
        basis <- c(basis, cols)
    }
    if (length(basis) + 1L != q) {
        return(NULL)
    }
    if (paired) {
        groups <- lapply(f, function(i) {
            j <- which(active[i, ])
            rows <- sum(width[source[j]])
            list(id = matrix(0L, rows, s$nlevs[i]), tag = integer(rows))
        })
        used <- integer(length(f))
    } else {
        index <- matrix(1L, k, size)
    }
    tag <- term <- integer(k)
    tag[1L] <- 1L
    start <- cumsum(width) - width
    at <- 1L
    for (j in seq_len(s$nterms)) {
        if (paired) {
            if (!degree[j]) {
                next
            }
            group <- which(factors[, j])
            size <- s$nlevs[f[group]]
        }
        pos <- integer(size)
        offsets <- 0
        stride <- 1
        for (i in which(active[, j])) {
            if (i %in% f) {
                code <- if (paired) as.integer(s$contr1[[i]]) else codes[[match(i, f)]]
                pos <- pos + stride * code
                pos[code < 0L] <- NA_integer_
                stride <- stride * xtx_contr_ncol(s$contr1[[i]])
            } else {
                offsets <- as.vector(outer(offsets, stride * (seq_len(s$columns[i]) - 1L), "+"))
                stride <- stride * s$columns[i]
            }
        }
        cols <- terms[[as.character(j)]]
        if (length(cols) != stride || length(offsets) != width[source[j]]) {
            return(NULL)
        }
        id <- cols[outer(offsets, pos + 1, "+")]
        if (paired) {
            rows <- used[group] + seq_along(offsets)
            id[is.na(id)] <- 0L
            groups[[group]]$id[rows, ] <- id
            groups[[group]]$tag[rows] <- start[source[j]] + seq_along(offsets)
            used[group] <- used[group] + length(rows)
            next
        }
        rows <- at + seq_along(offsets)
        index[rows, ] <- id
        tag[rows] <- start[source[j]] + seq_along(offsets)
        term[rows] <- j
        at <- at + length(rows)
    }
    if (paired) {
        return(list(pairs = groups, keys = keys, basis = basis, root = root, work = row_work,
                    cache = new.env(parent = emptyenv())))
    }
    index[is.na(index)] <- 0L
    attr(index, "basis") <- tag
    groups <- xtx_cell_groups(index, tag, term, degree, factors, codes, s, f, root)
    list(index = index, map = ids[[1L]], basis = basis, root = root, groups = groups)
}

## Within each complete factorial, replace nonreference coefficients
## by deviations from the common basis. The inverse change of basis Q
## is inclusion-exclusion on active subsets. Additive factors use the
## same construction separately on their marginal moments.
xtx_cell_groups <- function(index, tag, term, degree, factors, codes, s, f, root) {
    crossed <- any(degree > 1L)
    parts <- if (crossed) list(seq_along(f)) else as.list(seq_along(f))
    ord <- c(0, degree)[term + 1L]
    parity <- 1L - 2L * (c(0L, degree)[s$assign + 1L] %% 2L)
    groups <- lapply(parts, function(part) {
        marginal <- length(parts) > 1L
        by <- if (marginal) codes[[part]] + 2L
        first <- if (marginal) which(!duplicated(by)) else seq_len(ncol(index))
        if (length(first) != prod(s$nlevs[f[part]])) {
            return(NULL)
        }
        rows <- which(c(FALSE, colSums(factors[part, , drop = FALSE]) > 0L)[term + 1L])
        local <- unique(tag[rows])
        count <- 2^length(part) - 1
        if (any(tabulate(match(tag[rows], local)) != count)) {
            return(NULL)
        }
        cells <- first[colSums(index[rows, first, drop = FALSE] != 0L) > 0L]
        if (length(cells) != length(first) - 1L) {
            return(NULL)
        }
        target <- matrix(0L, length(local), length(cells))
        for (j in rows[order(ord[rows])]) {
            keep <- index[j, cells] != 0L
            target[match(tag[j], local), keep] <- index[j, cells[keep]]
        }
        dest <- as.vector(target)
        if (any(!dest) || anyDuplicated(dest)) {
            return(NULL)
        }
        if (crossed) {
            lookup <- integer(length(s$assign))
            lookup[dest] <- seq_along(dest)
            map <- matrix(0L, count, length(dest))
            for (i in seq_along(local)) {
                a <- index[rows[tag[rows] == local[i]], cells, drop = FALSE]
                idx <- which(a != 0L, arr.ind = TRUE)
                id <- a[idx]
                a[idx] <- lookup[id] * parity[id] * parity[target[i, idx[, 2L]]]
                map[, seq.int(i, length(dest), length(local))] <- a
            }
            storage.mode(map) <- "integer"
        }
        list(dest = dest, local = local, by = by, cells = match(cells, first), map = if (crossed) map)
    })
    if (any(vapply(groups, is.null, TRUE))) {
        return(NULL)
    }
    ids <- c(root, unlist(lapply(groups, `[[`, "dest"), use.names = FALSE))
    if (length(ids) == length(s$assign) && !anyDuplicated(ids)) groups
}

## In deviation coordinates the common basis is coupled to independent
## local blocks. Factor those once and eliminate them via a small Schur
## complement. Diagonal penalties stay local only for identity maps.
xtx_cell_precondition <- function(cells, moments, ridge) {
    if (is.null(cells$groups)) {
        return(NULL)
    }
    root <- cells$root
    q <- length(root)
    A <- matrix(rowSums(moments), q, q)
    diag(A) <- diag(A) + ridge[root]
    inverse <- function(S) {
        U <- tryCatch(chol(S), error = function(e) NULL)
        if (is.null(U) || any(diag(U)^2 <= sqrt(.Machine$double.eps) * diag(A))) {
            return(NULL)
        }
        chol2inv(U)
    }
    common <- inverse(A)
    if (is.null(common)) {
        return(NULL)
    }
    parts <- lapply(cells$groups, function(g) {
        if (!is.null(g$map) && any(ridge[g$dest] != 0)) {
            return(NULL)
        }
        M <- if (is.null(g$by)) moments else t(rowsum(t(moments), g$by, reorder = FALSE))
        M <- array(M[, g$cells, drop = FALSE], c(q, q, length(g$cells)))
        j <- g$local
        l <- length(j)
        D <- matrix(M[j, j, , drop = FALSE], l * l)
        h <- seq.int(1L, l * l, l + 1L)
        D[h, ] <- D[h, , drop = FALSE] + matrix(ridge[g$dest], l)
        L <- .Call(C_xtx_cell_solve, D, NULL)
        if (is.null(L)) {
            return(NULL)
        }
        C <- matrix(aperm(M[j, , , drop = FALSE], c(1, 3, 2)), ncol = q)
        B <- .Call(C_xtx_cell_solve, L, C)
        S <- inverse(A - crossprod(C, B))
        if (is.null(S)) {
            return(NULL)
        }
        if (!is.null(g$map)) {
            B <- .Call(C_xtx_cell_transform, g$map, B, FALSE)
        }
        list(dest = g$dest, map = g$map, L = L, B = B, S = S)
    })
    if (any(vapply(parts, is.null, TRUE))) {
        return(NULL)
    }
    ## Sum the marginal inverse corrections, counting A^-1 only once.
    ## Products still use the complete joint moments, including all
    ## cross-factor terms ignored by this additive preconditioner.
    function(r) {
        z <- r
        base <- r[root, , drop = FALSE]
        z[root, ] <- (1 - length(parts)) * (common %*% base)
        for (a in parts) {
            v <- r[a$dest, , drop = FALSE]
            b <- a$S %*% (base - crossprod(a$B, v))
            t <- if (is.null(a$map)) v else .Call(C_xtx_cell_transform, a$map, v, TRUE)
            u <- .Call(C_xtx_cell_solve, a$L, t)
            if (!is.null(a$map)) {
                u <- .Call(C_xtx_cell_transform, a$map, u, FALSE)
            }
            z[root, ] <- z[root, , drop = FALSE] + b
            z[a$dest, ] <- u - a$B %*% b
        }
        z
    }
}
