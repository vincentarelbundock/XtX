## Column-structured algebra on a plain design (see src/structured.c).
##
## Term t of the design has X_t[i, colmap_t[u, k]] = N_t(i)[u] C_t[F_t(i), k],
## with F_t(i) the combined level of its factors, N_t(i) the products of its
## numerics and C_t the Kronecker product of its contrasts. Products with the
## design are sums of N's within levels (computed in C), followed by small
## dense products with the C_t (here). Used only when every input is finite
## and no product can overflow; the results then agree with the dense
## computation up to rounding. Option `xtx.structured = FALSE`
## turns these kernels off (the row kernels are used instead).

## Is the structured path available for this plain design? Cached, with
## the scans of the variables it read (struct_scan: list(vars, scans)). The
## verdict is a function of the set-up and of one scan per variable, so a
## design that shares variables with one already checked (design_replace(),
## which hands on its struct_scan) scans only the variables it does not
## share (identical objects).
xtx_struct_ok <- function(d) {
    if (!isTRUE(getOption("xtx.structured", TRUE))) {
        return(FALSE)
    }
    if (xtx_is_comb(d) || !kernel_ok(d)) {
        return(FALSE)
    }
    cache <- d$cache
    if (!is.null(cache) && !is.null(cache$struct_ok)) {
        return(cache$struct_ok)
    }
    r <- .Call(C_xtx_struct_ok, d$setup, d$vars, the$table_cap, if (!is.null(cache)) cache$struct_scan)
    if (!is.null(cache)) {
        cache$struct_ok <- r[[1L]]
        cache$struct_scan <- list(d$vars, r[[2L]])
    }
    r[[1L]]
}

## A contrast of the set-up is a matrix, or an index map (xtx#1qr7): for
## the contrasts of stats::contr.treatment() and contrasts(x, FALSE), an
## integer vector of class "xtx_cmap" holding the 0-based column of each
## level's single 1 (-1 for none), with attributes "ncol", "colnames" and
## "levels" (src/modelmatrix.c), so that a factor of L levels does not hold
## an L x (L - 1) matrix. These read either; xtx_contr_rows() and
## xtx_contr_dense() give rows of the matrix, or all of it.
xtx_contr_nrow <- function(m) if (inherits(m, "xtx_cmap")) length(m) else nrow(m)
xtx_contr_ncol <- function(m) if (inherits(m, "xtx_cmap")) attr(m, "ncol") else ncol(m)
xtx_contr_rows <- function(m, i) {
    if (!inherits(m, "xtx_cmap")) {
        return(m[i, , drop = FALSE])
    }
    r <- seq_along(m)
    names(r) <- attr(m, "levels")
    r <- r[i]
    out <- matrix(0, length(r), attr(m, "ncol"), dimnames = list(names(r), attr(m, "colnames")))
    j <- unclass(m)[r]
    on <- !is.na(j) & j >= 0L
    out[cbind(which(on), j[on] + 1L)] <- 1
    out[is.na(j), ] <- NA
    out
}
xtx_contr_dense <- function(m) if (inherits(m, "xtx_cmap")) xtx_contr_rows(m, seq_along(m)) else m

## Term descriptions: off, colmap (0-based), fvar (the variable of each
## factor), fcm (their contrast matrices; C_t is their Kronecker product, the
## first factor varying fastest), cols (1-based global columns, ns x kc) and
## L (the combined levels); and, for the products, ns, nf, kf (the columns
## of each contrast) and modes (the contrasts as the `mats` of
## xtx_kron_modes(); references to the set-up's matrices). They depend on the set-up only (the
## widths of numeric matrix variables are in it), so they are cached in the
## environment the designs of one set-up share (see xtx_new_design()), or
## in the design's own cache for a set-up made before that environment.
xtx_struct_info <- function(d) {
    cache <- attr(d$setup, "xtx_shared")
    if (is.null(cache)) {
        cache <- d$cache
    }
    if (!is.null(cache) && !is.null(cache$struct_info)) {
        return(cache$struct_info)
    }
    info <- lapply(.Call(C_xtx_struct_info, d$setup, d$vars), function(t) {
        names(t) <- c("off", "colmap", "fvar", "fcm")
        t$cols <- t$off + t$colmap + 1L
        t$L <- prod(vapply(t$fcm, xtx_contr_nrow, 1L))
        t$ns <- nrow(t$cols)
        t$nf <- length(t$fcm)
        t$kf <- vapply(t$fcm, xtx_contr_ncol, 1L)
        t$modes <- lapply(t$fcm, list)
        t
    })
    attr(info, "Q") <- 2 + sum(vapply(info, function(Tt) Tt$L * Tt$ns, 0))
    ## the terms with no factor (their moments are their columns' values)
    ## and their columns, for one assignment in xtx_struct_xty()
    plain <- which(vapply(info, function(Tt) Tt$nf == 0L, NA))
    attr(info, "plain") <- plain
    attr(info, "plain_cols") <- unlist(lapply(info[plain], function(Tt) Tt$cols))
    if (!is.null(cache)) {
        cache$struct_info <- info
    }
    info
}

## t(X) %*% diag(w) %*% X, w NULL or finite. The moments are by cell of
## the union of each pair of terms' factors and are contracted with the
## factors' contrasts one at a time, in C (gram_block() in src/structured.c).
## With Y (a finite double vector or n x K matrix within the bounds of the
## design's numeric inputs, see xtx_struct_ok()), that of [X Y], in the
## same pass: X'WX, X'WY and Y'WY.
xtx_struct_gram <- function(d, w = NULL, Y = NULL) {
    .Call(C_xtx_struct_gram, d$setup, d$vars, if (is.null(w)) NULL else as.double(w), Y, design_threads())
}

## The products below are finished in the C core (src/contract.c): the
## moments by cell of the factors' levels (src/structured.c) are contracted
## with the factors' contrasts, one at a time.

## t(X) %*% Y, Y an n x K finite matrix (a vector: one column).
## Y NULL: a column of ones (column sums, without reading a vector of ones).
xtx_struct_xty <- function(d, Y) {
    if (!is.null(Y) && !is.double(Y)) {
        storage.mode(Y) <- "double"
    }
    .Call(C_xtx_contract_xty, d$setup, d$vars, Y, design_threads())
}

## X %*% B, B a p x K finite matrix.
xtx_struct_mult <- function(d, B) {
    if (!is.double(B)) {
        storage.mode(B) <- "double"
    }
    .Call(C_xtx_contract_mult, d$setup, d$vars, B, design_threads())
}

## For wide designs with few nonzeros per row the row kernel avoids
## building large dense contrast products. Use the maximum support over
## all levels: dispatch must be the same on a subset or deduplicated rows.
xtx_quad_sparse_rows <- function(d) {
    if (ncol(d) < 128L) {
        return(FALSE)
    }
    cache <- attr(d$setup, "xtx_shared")
    if (is.null(cache)) {
        cache <- d$cache
    }
    if (!is.null(cache$quad_sparse)) {
        return(cache$quad_sparse)
    }
    sparse <- .Call(C_xtx_contract_quad_sparse, d$setup, d$vars)
    if (!is.null(cache)) {
        cache$quad_sparse <- sparse
    }
    sparse
}

## The part of the grouped-sum contraction that depends on the design only (the
## non-zero entries of the terms' contrasts), cached like the above.
xtx_gsum_plan <- function(d) {
    cache <- attr(d$setup, "xtx_shared")
    if (is.null(cache)) {
        cache <- d$cache
    }
    if (!is.null(cache$gsum_plan)) {
        return(cache$gsum_plan)
    }
    plan <- .Call(C_xtx_contract_gsum_plan, d$setup, d$vars)
    if (!is.null(cache)) {
        cache$gsum_plan <- plan
    }
    plan
}

## diag(X V t(X)) = rowSums((X %*% V) * X), V a p x p finite matrix, or NULL
## when the tables would hold more than `cap` numbers (the caller then uses
## the row kernel). The columns of the design split into its dense part
## (the terms with one level: the intercept and the products of numeric
## variables, which are non-zero in every row) and its terms with factors,
## which have a few non-zero entries per row. The dense part goes through a
## matrix product, block of rows by block of rows; the terms with factors
## read small tables: the symmetric part of V contracted with their
## contrasts (see xtx_core_quad() in src/contract.c). The split follows
## from the terms of the formula, not from a threshold on the density of
## the rows.
xtx_struct_quad <- function(d, V, cap = the$table_cap) {
    storage.mode(V) <- "double"
    .Call(C_xtx_contract_quad, d$setup, d$vars, V, cap, design_threads())
}
