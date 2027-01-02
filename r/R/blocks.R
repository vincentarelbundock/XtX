## A term is a product in column order. Its first component varies fastest.
## A numeric component supplies one or more columns. A coded component
## supplies one membership buffer and an encoding. The empty product is 1.
xtx_block_part <- function(x, encoding = NULL, source = NULL, label = "") {
    list(x = x, encoding = encoding, source = source, label = label)
}

## A matrix assembled here has no external owner. Give it the same
## provenance as an owned column of an existing design. The receiving
## frame keeps the slot and the matrix, without retaining this handle.
xtx_private_block_matrix <- function(x, label = "") {
    owner <- .Call(C_xtx_seal_vars, list(x), NULL, NULL)
    xtx_block_part(x, source = list(owner, 1L), label = label)
}

xtx_block_columns <- function(x) {
    dims <- attr(x, "dim", exact = TRUE)
    if (length(dims) == 2L) dims[2L] else 1L
}

xtx_block_width <- function(a) {
    if (is.null(a$encoding)) xtx_block_columns(a$x) else xtx_contr_ncol(a$encoding)
}

xtx_block_map <- function(map, width) {
    structure(map, ncol = as.integer(width), class = "xtx_cmap")
}

## Compile the sparse layout consumed by the formula kernels. Two columns
## can share a slot only by storage identity. Different encodings of one
## partition still need their own contrast selector.
xtx_block_design <- function(terms, cn, n, rn = NULL, alignment = NULL) {
    intercept <- as.integer(length(terms) && !length(terms[[1L]]))
    if (intercept) terms <- terms[-1L]
    counts <- vapply(terms, function(t) as.integer(prod(vapply(t, xtx_block_width, 1L))), 1L)
    parts <- unlist(terms, recursive = FALSE, use.names = FALSE)
    select <- rep.int(1L, length(parts))
    if (!length(parts)) {
        ## Native row counts come from the first slot even for an intercept.
        parts <- list(xtx_private_block_matrix(matrix(numeric(), n, 0L)))
    }
    values <- lapply(parts, `[[`, "x")
    maps <- lapply(parts, `[[`, "encoding")
    sizes <- vapply(maps, function(m) if (is.null(m)) 0L else xtx_contr_nrow(m), 1L)
    keys <- paste(.Call(C_xtx_slot_ids, values), sizes)
    first <- match(keys, keys)
    second <- rep.int(NA_integer_, length(first))
    for (i in which(duplicated(keys) & sizes > 0L)) {
        j <- first[i]
        if (xtx_same_bits(maps[[i]], maps[[j]])) next
        if (is.na(second[j])) second[j] <- i
        if (xtx_same_bits(maps[[i]], maps[[second[j]]])) {
            select[i] <- 2L
        } else {
            ## The native schema has two selectors per slot. More
            ## encodings can still reference the same private codes.
            first[i] <- i
        }
    }
    ## A buffer may serve two roles in a product, as in x * X with
    ## x also a column of X. Keep the two factors of that product.
    if (length(select)) {
        repeated <- duplicated(paste(rep.int(seq_along(terms), lengths(terms)), first))
        first[repeated] <- which(repeated)
        select[repeated] <- 1L
    }
    keep <- unique(first)
    slot <- if (length(select)) match(first, keep) - 1L else integer()
    vars <- values[keep]
    labels <- vapply(parts[keep], `[[`, "", "label")
    empty <- !nzchar(labels) | is.na(labels)
    if (any(empty)) labels[empty] <- paste0(".slot", which(empty))
    names(vars) <- make.unique(labels)
    attr(vars, "row.names") <- rn
    setup <- list(
        schema = list(offset = c(0L, cumsum(lengths(terms))), slot = slot, selector = select),
        contr1 = maps[keep], contr2 = maps[second[keep]], nlevs = sizes[keep],
        columns = unname(vapply(vars, xtx_block_columns, 1L)), count = counts, intercept = intercept,
        xnames = unname(cn), assign = c(if (intercept) 0L else integer(), rep.int(seq_along(counts), counts)),
        nVar = length(vars), nterms = length(terms)
    )
    attr(setup, "xtx_blocks") <- TRUE
    prior <- lapply(parts[keep], `[[`, "source")
    out <- xtx_new_design(NULL, vars, NULL, setup, path = "blocks", owned = prior, n = n)
    if (!is.null(alignment)) out$alignment <- alignment
    out
}

## Project a rectangular term on an ordered list of output positions. A
## full term needs no conversion. A sub-map selects columns in code space.
xtx_block_pick <- function(a, cols) {
    if (identical(cols, seq_len(xtx_block_width(a)))) return(a)
    m <- a$encoding
    if (is.null(m)) {
        ## Only matrix components have multiple numeric columns.
        rows <- seq_len(attr(a$x, "dim", exact = TRUE)[1L])
        return(xtx_private_block_matrix(.subset(a$x, rows, cols, drop = FALSE), a$label))
    }
    if (inherits(m, "xtx_cmap")) {
        a$encoding <- xtx_block_map(match(unclass(m), cols - 1L, nomatch = 0L) - 1L, length(cols))
    } else {
        a$encoding <- m[, cols, drop = FALSE]
    }
    a
}

## Divide a selection into rectangular pieces. Equal runs of the faster
## columns across levels remain one term. No row expansion is required.
xtx_block_select <- function(term, cols) {
    if (!length(cols)) return(list())
    widths <- vapply(term, xtx_block_width, 1L)
    if (length(cols) == prod(widths) && identical(cols, seq_along(cols))) return(list(term))
    if (!length(term)) return(rep(list(term), length(cols)))
    k <- length(term)
    inner <- term[-k]
    stride <- as.integer(prod(widths[-k]))
    if (stride == 1L && !anyDuplicated(cols)) {
        term[[k]] <- xtx_block_pick(term[[k]], cols)
        return(list(term))
    }
    if (widths[k] == 1L) {
        return(lapply(xtx_block_select(inner, cols), function(t) c(t, term[k])))
    }
    level <- (cols - 1L) %/% stride + 1L
    index <- (cols - 1L) %% stride + 1L
    ## A one-hot map has only one destination per level. Split it at
    ## repetitions, so cbind(X[, c(i, i)]) needs two maps even for long i.
    if (stride == 1L) {
        ids <- match(level, unique(level))
        seen <- chunk <- integer(length(ids))
        group <- 1L
        for (j in seq_along(ids)) {
            if (seen[ids[j]] == group) group <- group + 1L
            chunk[j] <- seen[ids[j]] <- group
        }
        picks <- unname(split(level, chunk))
        ## Repeated selections of a short pattern reuse their sub-map.
        at <- unique(picks)
        pieces <- lapply(at, function(j) c(inner, list(xtx_block_pick(term[[k]], j))))
        return(pieces[match(picks, at)])
    }
    run <- rle(level)
    rows <- split(index, rep.int(seq_along(run$lengths), run$lengths))
    groups <- cumsum(vapply(seq_along(rows), function(i) i == 1L || !identical(rows[[i]], rows[[i - 1L]]), NA))
    result <- lapply(split(seq_along(rows), groups), function(g) {
        fast <- xtx_block_select(inner, rows[[g[1L]]])
        slow <- run$values[g]
        if (length(fast) == 1L && !anyDuplicated(slow)) {
            return(list(c(fast[[1L]], list(xtx_block_pick(term[[k]], slow)))))
        }
        unlist(lapply(slow, function(j) {
            a <- xtx_block_pick(term[[k]], j)
            lapply(fast, function(t) c(t, list(a)))
        }), recursive = FALSE, use.names = FALSE)
    })
    unlist(result, recursive = FALSE, use.names = FALSE)
}

#' Build a local design from numeric and encoded columns
#'
#' Use this constructor for known columns without a formula or model frame.
#' The result supports ordinary algebra and prepared computations, including
#' interactions that use the same codes as their indicators.
#'
#' @param blocks A list of named lists in output order. Each has `names`,
#'   a character vector of output column names. The remaining entries are optional.
#'   * `values` is a list of numeric or logical vectors of length `n`.
#'     Omit it for a single column of ones.
#'   * `codes` is a factor, positive integer vector or local grouping
#'     from [design_groups()]. Each row uses the encoding of its group.
#'   * `positions` gives increasing, one-based column positions to keep.
#'     The default selects the first `length(names)` columns. Within each
#'     level, numeric columns vary fastest. Unselected levels give zeros.
#'   * `encoding` supplies a numeric matrix of contrasts in place of
#'     `positions`. Each row corresponds to one code. All contrast columns
#'     are used, each multiplied by the columns of `values` in order.
#'   * `factors` replaces the block's `codes`, `positions` and `encoding`
#'     for interactions. Supply an ordered list of components, each with
#'     `codes` and one of increasing level `positions`, an `encoding` matrix
#'     or a `map`. A map gives one column number per level, with 0 for
#'     omitted levels. Numbers may repeat. The largest gives the width.
#'     Supply one name per combination of columns. Numeric columns
#'     vary fastest, then the first factor, then the second and so on.
#' @param n Row count before selection. Required unless `valid` is supplied.
#' @param valid Optional logical vector selecting input rows. Every retained
#'   row must have a code in each coded block. When supplied, the row names
#'   record the selected positions.
#' @details
#' Supply all inputs in the same row order. Integer codes start at 1.
#' For a factor, the encoding rows follow its levels. For a grouping `g`,
#' they follow `g$levels`. Use the same grouping in several blocks to
#' share its codes while changing the meaning of each output column.
#'
#' The design has no formula. For new observations, supply new blocks
#' with the same coding. To learn transformations on training data and
#' apply them to new data, use [design_matrix()] with a formula.
#' @return A local design with the columns in `blocks` in order. See
#'   [design_methods] for products, QR decomposition and column binding.
#' @examples
#' x <- c(2, 3, 7, 4, 8, 1)
#' f <- factor(rep(c("A", "B", "C"), 2))
#' g <- design_groups(data.frame(f), "f")
#' crossprod(g, cbind(count = 1, x = x, x2 = x^2))
#'
#' ## Two indicators and a contrast that multiplies x by 0, 1 or -1.
#' D <- design_blocks(list(
#'     list(names = "(Intercept)"),
#'     list(names = "x", values = list(x)),
#'     list(names = c("fB", "fC"), codes = g, positions = 2:3),
#'     list(names = "x:contrast", codes = g, values = list(x),
#'          encoding = matrix(c(0, 1, -1)))
#' ), n = length(x))
#' as.matrix(D)
#' D %*% seq_len(ncol(D))
#' w <- c(2, -1, 3, 0, 1, -2)
#' crossprod(D, D * w)
#' qr(D)$rank
#'
#' ## Cross two indicators of f with the two levels of h.
#' h <- rep(1:2, each = 3)
#' H <- design_blocks(list(list(
#'     names = c("B1", "C1", "B2", "C2"),
#'     factors = list(list(codes = f, positions = 2:3),
#'                    list(codes = h, positions = 1:2))
#' )), n = length(h))
#' as.matrix(H)
#' @export
design_blocks <- function(blocks, n = NULL, valid = NULL) {
    if (!is.list(blocks) || is.object(blocks)) stop("`blocks` must be a list.")
    if (!is.null(valid)) {
        if (!is.logical(valid) || is.object(valid) || !is.null(dim(valid)) || anyNA(valid))
            stop("`valid` must be a logical vector without missing values.")
        if (is.null(n)) n <- length(valid)
    }
    checkmate::assert_count(n)
    if (n > .Machine$integer.max) stop("Invalid input row count.")
    n <- as.integer(n)
    if (!is.null(valid) && length(valid) != n) stop("`valid` must have one value per input row.")
    rows <- if (!is.null(valid) && !all(valid)) unname(which(valid))
    specs <- lapply(unname(blocks), xtx_block_spec, n = n)
    specs <- Filter(function(b) length(b$names) > 0L, specs)

    ## Apply the row selection and convert each distinct input only once.
    values <- unlist(lapply(specs, `[[`, "values"), recursive = FALSE, use.names = FALSE)
    if (length(values)) {
        ids <- .Call(C_xtx_slot_ids, values)
        kept <- unique(ids)
        values <- lapply(values[kept], function(x) {
            if (!is.null(rows)) x <- x[rows]
            if (is.logical(x)) as.integer(x) else x
        })
        at <- 0L
        for (k in seq_along(specs)) {
            take <- at + seq_along(specs[[k]]$values)
            specs[[k]]$values <- values[match(ids[take], kept)]
            at <- at + length(take)
        }
    }
    ## Bind all occurrences of a partition together, including main
    ## effects and interactions with other partitions.
    axes <- unlist(lapply(specs, `[[`, "factors"), recursive = FALSE, use.names = FALSE)
    codes <- lapply(axes, `[[`, "codes")
    views <- list()
    if (length(codes)) {
        ids <- .Call(C_xtx_slot_ids, codes)
        for (idx in split(seq_along(ids), ids)) {
            key <- codes[[idx[1L]]]
            if (inherits(key, "xtx_groups")) {
                if (inherits(key$design, "xtx_remote")) stop("`codes` must be a local grouping.")
                xtx_groups_aligned(key, n, views)
                views <- c(views, xtx_group_views(key$design))
            }
            if (!inherits(key, "xtx_groups") && length(key) != n) stop("`codes` must have one value per input row.")
            axes[idx] <- xtx_block_codes(axes[idx], key, rows)
        }
        at <- 0L
        for (k in seq_along(specs)) {
            take <- at + seq_along(specs[[k]]$factors)
            specs[[k]]$factors <- axes[take]
            at <- at + length(take)
        }
    }
    terms <- unlist(lapply(specs, xtx_block_terms), recursive = FALSE, use.names = FALSE)
    cn <- unlist(lapply(specs, `[[`, "names"), use.names = FALSE)
    rn <- if (!is.null(valid)) rows %||% seq_len(n)
    align <- if (length(views)) xtx_row_views(views)
    out <- xtx_block_design(terms, cn %||% character(), if (is.null(rows)) n else length(rows), rn, align)
    if (!is.null(rows) && !is.null(align)) out$alignment <- xtx_row_selection(out)
    out
}

xtx_block_spec <- function(b, n) {
    allowed <- c("names", "codes", "values", "positions", "encoding", "factors")
    if (!is.list(b) || is.object(b) || !all(names(b) %in% allowed) || anyDuplicated(names(b)) ||
        !is.character(b$names) || is.object(b$names) || anyNA(b$names) || !is.null(dim(b$names))) {
        stop("Each block needs `names` and may supply `codes`, `values`, `positions`, `encoding` or `factors`.")
    }
    x <- b$values %||% list()
    if (!is.list(x) || is.object(x) || !all(vapply(x, function(v)
        (is.numeric(v) || is.logical(v)) && !is.object(v) && is.null(dim(v)) && length(v) == n, NA)))
        stop("`values` must be a list of numeric vectors, one value per row.")
    b$values <- unname(x)
    k <- max(1L, length(x))
    if ("factors" %in% names(b)) {
        if (!is.list(b$factors) || is.object(b$factors) || !length(b$factors) ||
            any(c("codes", "positions", "encoding") %in% names(b)))
            stop("Supply a nonempty list of `factors` in place of `codes`, `positions` and `encoding`.")
        b$factors <- lapply(unname(b$factors), function(a) {
            if (!is.list(a) || is.object(a) || anyDuplicated(names(a)) ||
                length(a) != 2L || !all(names(a) %in% c("codes", "positions", "encoding", "map")) ||
                is.null(a$codes) || any(vapply(a, is.null, NA)))
                stop("Each factor needs `codes` and one of `positions`, `map` or `encoding`.")
            if (is.null(a$map)) return(xtx_block_axis(a, 1L))
            m <- a$map
            if (!is.numeric(m) || is.object(m) || !is.null(dim(m)) || !length(m) || anyNA(m) ||
                any(m < 0 | m > .Machine$integer.max | m != floor(m)) || !any(m > 0))
                stop("Supply nonnegative integer column numbers in `map`, including at least one positive number.")
            list(codes = a$codes, encoding = xtx_block_map(as.integer(m) - 1L, max(m)))
        })
        widths <- vapply(b$factors, function(a) xtx_contr_ncol(a$encoding) %||% length(a$positions), 1L)
        if (any(widths < 1L) || k * prod(widths) != length(b$names))
            stop("Supply one name for each combination of numeric and factor columns.")
        return(b)
    }
    ## A single top-level code vector uses flattened positions across
    ## numeric columns and levels, including partial rectangles.
    a <- xtx_block_axis(b, k)
    if (!is.null(a$codes)) b$factors <- list(a)
    b$positions <- a$positions
    b
}

xtx_block_axis <- function(b, k) {
    map <- b$encoding
    if (!is.null(map)) {
        if (is.null(b$codes) || !is.null(b$positions) || !is.matrix(map) || !is.numeric(map) || is.object(map) ||
            (!is.null(b$names) && ncol(map) * as.double(k) != length(b$names)) || !nrow(map))
            stop("Supply a numeric `encoding` matrix with `codes` and one name per output column. Omit `positions`.")
        storage.mode(map) <- "double"
    }
    p <- b$positions %||% seq_along(b$names)
    if (!is.numeric(p) || is.object(p) || !is.null(dim(p)) || (!is.null(b$names) && length(p) != length(b$names)) ||
        anyNA(p) || any(p < 1 | p > .Machine$integer.max | p != floor(p)) || is.unsorted(p, strictly = TRUE))
        stop("Supply one strictly increasing positive integer in `positions` for each column name.")
    if (is.null(b$codes) && any(p > k)) stop("A position without `codes` exceeds the width of `values`.")
    list(codes = b$codes, encoding = map, positions = as.integer(p), width = k)
}

## One membership can have several encodings. A grouping already owns its
## codes, while a raw vector needs validation after any row selection.
xtx_block_codes <- function(specs, key, rows) {
    source <- NULL
    if (inherits(key, "xtx_groups")) {
        owner <- xtx_groups_check(key, "codes", na_ok = !is.null(rows))
        domain <- key$G
        key <- xtx_membership(key, native = TRUE)
        if (is.null(rows) && typeof(owner) == "externalptr") source <- list(owner, 1L)
    } else {
        domain <- if (is.factor(key)) nlevels(key)
        if ((is.null(domain) && (!is.numeric(key) || is.object(key))) || !is.null(dim(key)))
            stop("`codes` must be a factor, positive integer vector or local grouping.")
    }
    if (!is.null(rows)) key <- xtx_var_rows(key, rows)
    if (is.double(key)) {
        if (anyNA(key) || any(key < 1 | key > .Machine$integer.max | key != floor(key)))
            stop("Retained `codes` must be positive integers.")
        key <- as.integer(key)
    }
    levels <- lapply(specs, function(b) if (is.null(b$encoding)) (b$positions - 1L) %/% b$width + 1L)
    known <- unique(c(domain, unlist(lapply(specs, function(b) xtx_contr_nrow(b$encoding)))))
    if (length(known) > 1L) stop("Each `encoding` must have one row per level of `codes`.")
    needed <- unlist(levels, use.names = FALSE)
    if (length(known)) {
        domain <- known[1L]
        if (any(needed > domain)) stop("A position is outside the code domain.")
        if (is.null(source) && !.Call(C_xtx_codes_valid, key, domain, FALSE))
            stop("Retained `codes` must be present and in the encoding.")
    } else {
        if (anyNA(key) || any(key <= 0L)) stop("Retained `codes` must be positive integers.")
        domain <- as.integer(max(needed, key))
        ## A map across sparse integer labels can cost more storage than
        ## recoding the rows and keeping the requested labels alone.
        if (domain > length(key) + as.double(length(needed)) + 1) {
            ids <- sort(unique(needed))
            domain <- length(ids) + 1L
            key <- match(key, ids, nomatch = domain)
            levels <- lapply(levels, match, table = ids)
        }
    }
    base <- xtx_block_map(seq_len(domain) - 1L, domain)
    Map(function(b, id) {
        b$codes <- xtx_block_part(key, b$encoding %||% base, source)
        if (is.null(b$encoding)) b$positions <- (id - 1L) * b$width + (b$positions - 1L) %% b$width + 1L
        b
    }, specs, levels)
}

xtx_block_terms <- function(b) {
    term <- list()
    if (length(b$values)) {
        term <- list(if (length(b$values) == 1L) {
            xtx_block_part(b$values[[1L]], label = b$names[1L])
        } else {
            xtx_private_block_matrix(do.call(base::cbind, b$values), b$names[1L])
        })
    }
    if (!is.null(b$positions)) {
        if (!length(b$factors)) return(xtx_block_select(term, b$positions))
        a <- b$factors[[1L]]
        return(xtx_block_select(c(term, list(a$codes)), a$positions))
    }
    parts <- lapply(b$factors, function(a) {
        if (is.null(a$encoding)) xtx_block_pick(a$codes, a$positions) else a$codes
    })
    list(c(term, parts))
}
