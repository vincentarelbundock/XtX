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
    if (!isTRUE(getOption("xtx.structured", TRUE))) return(FALSE)
    if (xtx_is_comb(d) || !kernel_ok(d)) return(FALSE)
    cache <- d$cache
    if (!is.null(cache) && !is.null(cache$struct_ok)) return(cache$struct_ok)
    r <- .Call(C_xtx_struct_ok, d$setup, d$vars, 2^23, if (!is.null(cache)) cache$struct_scan)
    if (!is.null(cache)) {
        cache$struct_ok <- r[[1L]]
        cache$struct_scan <- list(d$vars, r[[2L]])
    }
    r[[1L]]
}

## The one-time work of the structured kernels on a new design: the scan of
## its variables (xtx_struct_ok()) and the term layout (xtx_struct_info()),
## both cached. design_matrix() runs it when it builds a design of at least
## xtx_prepare_rows rows (xtx_kernel_prepare_built()), so that the design's
## first operation costs what later ones do, and the cost of the scan is
## part of building the design rather than of whatever operation happens to
## come first; a smaller design scans at its first structured operation.
## (Designs derived from another, by design_replace() or row subsetting,
## still scan lazily: they reuse the scans of the variables they share.)
xtx_kernel_prepare <- function(d) {
    if (xtx_struct_ok(d)) xtx_struct_info(d)
    invisible(d)
}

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
    if (is.null(cache)) cache <- d$cache
    if (!is.null(cache) && !is.null(cache$struct_info)) return(cache$struct_info)
    info <- lapply(.Call(C_xtx_struct_info, d$setup, d$vars), function(t) {
        names(t) <- c("off", "colmap", "fvar", "fcm")
        t$cols <- t$off + t$colmap + 1L
        t$L <- prod(vapply(t$fcm, nrow, 1L))
        t$ns <- nrow(t$cols)
        t$nf <- length(t$fcm)
        t$kf <- vapply(t$fcm, ncol, 1L)
        t$modes <- lapply(t$fcm, list)
        t
    })
    attr(info, "Q") <- 2 + sum(vapply(info, function(Tt) Tt$L * Tt$ns, 0))
    ## the terms with no factor (their moments are their columns' values)
    ## and their columns, for one assignment in xtx_struct_xty()
    plain <- which(vapply(info, function(Tt) Tt$nf == 0L, NA))
    attr(info, "plain") <- plain
    attr(info, "plain_cols") <- unlist(lapply(info[plain], function(Tt) Tt$cols))
    if (!is.null(cache)) cache$struct_info <- info
    info
}

## Products with Kronecker products of contrasts, one factor (mode) at a
## time, instead of with the dense L x kc matrix C_t: X holds an array whose
## first dims are the factors' levels; mats[[f]] is list(A) (contract the
## mode with A: sum_a X[a, ...] A[a, i]) or list(A, B) (a factor two terms
## share: sum_a X[a, ...] A[a, i] B[a, j]). Returns the result with the
## remaining dims first, then the new dims in order. The cost is the size
## of the moments times the non-zero entries per level, not L x kc.
xtx_kron_modes <- function(X, mats) {
    for (m in mats) X <- .Call(C_xtx_kron_mode, X, m[[1L]], if (length(m) > 1L) m[[2L]])
    X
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

## t(X) %*% Y, Y an n x K finite matrix (a vector: one column).
## Y NULL: a column of ones (column sums, without reading a vector of ones).
xtx_struct_xty <- function(d, Y) {
    info <- xtx_struct_info(d)
    mom <- .Call(C_xtx_struct_xty, d$setup, d$vars, Y, design_threads())
    K <- if (is.null(Y)) 1L else NCOL(Y)
    out <- matrix(0, ncol(d), K)
    terms <- seq_along(info)
    plain <- attr(info, "plain")
    if (K == 1L && length(plain)) {
        out[attr(info, "plain_cols"), 1L] <- unlist(mom[plain], use.names = FALSE)
        terms <- terms[-plain]
    }
    for (t in terms) {
        Tt <- info[[t]]
        out[Tt$cols, ] <- xtx_struct_contract(mom[[t]], Tt, K)
    }
    out
}

## Moments of one term, [L, ns, K], contracted with its contrasts: the
## (ns kc) x K matrix whose rows follow the term's columns (Tt$cols).
xtx_struct_contract <- function(M, Tt, K) {
    nf <- Tt$nf
    A <- xtx_kron_modes(M, Tt$modes)
    if (nf == 0L) return(A)
    dim(A) <- c(Tt$ns, K, Tt$kf)
    A <- aperm(A, c(1L, 2L + seq_len(nf), 2L))
    dim(A) <- c(length(Tt$cols), K)
    A
}

## X %*% B, B a p x K finite matrix.
xtx_struct_mult <- function(d, B) {
    cache <- attr(d$setup, "xtx_shared")
    if (is.null(cache)) cache <- d$cache
    info <- cache$prediction_info
    if (is.null(info)) {
        info <- lapply(xtx_struct_info(d), function(t) {
            ## A contrast can use a coefficient lookup exactly when every
            ## level has at most one nonzero entry in its contrast row.
            t$selection <- lapply(t$fcm, function(cm) .Call(C_xtx_contrast_selection, cm))
            t
        })
        if (!is.null(cache)) cache$prediction_info <- info
    }
    K <- ncol(B)
    P <- lapply(info, function(Tt) {
        ## P_t = C_t B_t as [L, ns, K]: B_t is [ns, k_1, .., k_m, K]
        ns <- Tt$ns
        nf <- Tt$nf
        Bt <- B[Tt$cols, , drop = FALSE]
        if (nf == 0L) return(Bt)
        dim(Bt) <- c(ns, Tt$kf, K)
        Bt <- aperm(Bt, c(1L + seq_len(nf), 1L, nf + 2L))
        A <- Bt
        for (f in seq_len(nf)) {
            cm <- Tt$fcm[[f]]
            sel <- Tt$selection[[f]]
            if (is.null(sel)) {
                A <- .Call(C_xtx_kron_mode, A, t(cm), NULL)
            } else {
                A <- .Call(C_xtx_selection_mode, A, sel, ncol(cm))
            }
        }
        dim(A) <- c(ns * K, Tt$L)
        t(A)
    })
    .Call(C_xtx_struct_mult, d$setup, d$vars, P, K, design_threads())
}

## For wide designs with few nonzeros per row the row kernel avoids
## building large dense contrast products. Use the maximum support over
## all levels: dispatch must be the same on a subset or deduplicated rows.
xtx_quad_sparse_rows <- function(d) {
    p <- ncol(d)
    if (p < 128L) return(FALSE)
    cache <- attr(d$setup, "xtx_shared")
    if (is.null(cache)) cache <- d$cache
    if (!is.null(cache$quad_sparse)) return(cache$quad_sparse)
    entries <- 0
    for (term in xtx_struct_info(d)) {
        support <- term$ns
        for (cm in term$fcm) support <- support * max(base::rowSums(cm != 0))
        entries <- entries + support
        if (entries^2 > p) break
    }
    sparse <- entries^2 <= p
    if (!is.null(cache)) cache$quad_sparse <- sparse
    sparse
}

## diag(X V t(X)) = rowSums((X %*% V) * X), V a p x p finite matrix, or NULL
## when the tables below would hold more than `cap` numbers (the caller
## then uses the row kernel). The columns of the design split into its
## dense part (the terms with one level: the intercept and the products of
## numeric variables, which are non-zero in every row) and its terms with
## factors, which have a few non-zero entries per row. The dense part goes
## through a matrix product, block of rows by block of rows; the terms
## with factors read small tables: the symmetric part S of V contracted
## with their contrasts (see xtx_struct_quad() in src/structured.c). The
## split follows from the terms of the formula, not from a threshold on
## the density of the rows.
xtx_struct_quad <- function(d, V, cap = 2^23) {
    info <- xtx_struct_info(d)
    L <- vapply(info, function(Tt) as.double(Tt$L), 0)
    ns <- vapply(info, function(Tt) nrow(Tt$cols), 1L)
    kc <- vapply(info, function(Tt) ncol(Tt$cols), 1L)
    fac <- which(L > 1)
    dcols <- unlist(lapply(info[L == 1], function(Tt) Tt$cols[, 1L]))
    qd <- length(dcols)
    pairs <- if (length(fac) > 1L) utils::combn(fac, 2L) else matrix(0L, 2L, 0L)
    size <- sum(L[fac] * (kc[fac] + ns[fac] * (qd + ns[fac]))) +
        sum(L[pairs[1L, ]] * L[pairs[2L, ]] * ns[pairs[1L, ]] * ns[pairs[2L, ]])
    if (size > cap) return(NULL)
    S <- (V + t(V)) / 2
    storage.mode(S) <- "double"
    ## C_t, L x kc: the Kronecker product of the term's contrasts, the
    ## first factor varying fastest
    C <- vector("list", length(info))
    for (t in fac) C[[t]] <- Reduce(function(acc, cm) kronecker(cm, acc), info[[t]]$fcm)
    A <- Mself <- vector("list", length(info))
    for (t in fac) {
        cols <- info[[t]]$cols
        At <- array(0, c(qd, L[t], ns[t]))
        Mt <- array(0, c(L[t], ns[t], ns[t]))
        for (u in seq_len(ns[t])) {
            if (qd > 0L) At[, , u] <- S[dcols, cols[u, ], drop = FALSE] %*% t(C[[t]])
            for (v in seq_len(ns[t])) {
                Mt[, u, v] <- rowSums((C[[t]] %*% S[cols[u, ], cols[v, ], drop = FALSE]) * C[[t]])
            }
        }
        A[[t]] <- At
        Mself[[t]] <- Mt
    }
    Mpair <- lapply(seq_len(ncol(pairs)), function(j) {
        s <- pairs[1L, j]
        t <- pairs[2L, j]
        cs <- info[[s]]$cols
        ct <- info[[t]]$cols
        M <- array(0, c(L[s], L[t], ns[s], ns[t]))
        for (u in seq_len(ns[s])) for (v in seq_len(ns[t])) {
            M[, , u, v] <- C[[s]] %*% S[cs[u, ], ct[v, ], drop = FALSE] %*% t(C[[t]])
        }
        M
    })
    pairs0 <- pairs - 1L
    storage.mode(pairs0) <- "integer"
    .Call(C_xtx_struct_quad, d$setup, d$vars, S[dcols, dcols, drop = FALSE], A, Mself,
          pairs0, Mpair, design_threads())
}
