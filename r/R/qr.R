#' @rdname design_methods
#' @method qr xtx_matrix
#' @export
qr.xtx_matrix <- function(x, tol = 1e-07, ...) {
    dots <- list(...)
    if (isTRUE(dots$LAPACK)) {
        stop("`LAPACK = TRUE` is not supported for design matrices.", call. = FALSE)
    }
    xtx_qr_factor(x, tol, function() if (isTRUE(getOption("xtx.qr_center", TRUE))) xtx_qr_center_design(x)) %||%
        xtx_qr_dense(x, tol)
}

## The factorization of a design (class "xtx_qr") by the C core
## (xtx_qr_factor() in core/chol.c), which decides everything: the columns kept
## and their order (lm()'s rule on X'X), those that are checked against the
## data, and when a better factor comes from the design with its numeric
## variables shifted or from passes over the rows. It asks for the products
## that it needs (xtx_qr_ask in core/xtx_core.h). NULL when X'X gives no factor
## (a design in memory). `center()`: list(x, T), the shifted design and T with
## x = X T, or NULL. `Y`: remote columns, whose X'Y comes from the scan that
## computes X'X and is kept for xtx_qr_coef().
xtx_qr_factor <- function(x, tol, center, Y = NULL) {
    checkmate::assert_number(tol, lower = 0, finite = TRUE)
    remote <- xtx_is_remote(x)
    moments <- function(D) if (remote) xtx_remote_gram_xty(D, Y) else list(xtx = crossprod(D))
    own <- shifted <- NULL
    ask <- function(what, W) {
        switch(what,
            gram = (own <<- moments(x))$xtx,
            products = crossprod(x, xtx_p_mult(x, W)),
            norms = xtx_p_colnorms(xtx_p_mult(x, W)),
            rows = nrow(x),
            smallest = xtx_p_min_nonzero(x),
            shift = (shifted <<- center())$T,
            `shifted gram` = (shifted <<- c(shifted, moments(shifted$x)))$xtx,
            `shifted products` = crossprod(shifted$x, xtx_p_mult(shifted$x, W))
        )
    }
    ## (ncol() counts the rows of a remote design)
    out <- .Call(C_xtx_qr_factor, ask, if (remote) length(colnames(x)) else ncol(x), tol, remote)
    names(out) <- c("rank", "pivot", "R", "G", "Rt")
    if (out$rank < 0L) {
        if (out$rank == -1L && (remote || !all(finite_rows(x)))) {
            stop("NA/NaN/Inf in 'x'", call. = FALSE)
        }
        if (remote) {
            stop("The columns of the design are too nearly collinear for a factor of X'X, or the squares of some entries underflow.", call. = FALSE)
        }
        return(NULL)
    }
    key <- if (!is.null(Y)) xtx_column_key(Y)
    if (is.null(own$xty) && !is.null(shifted$xty)) {
        own$xty <- backsolve(shifted$T, shifted$xty, transpose = TRUE)
    }
    fields <- list(R = out$R, rank = out$rank, pivot = out$pivot, tol = tol)
    if (remote) {
        fields <- c(fields, list(G = out$G, xty = own$xty, xty_of = key))
    }
    if (!is.null(out$Rt)) {
        top <- seq_len(out$rank)
        keep <- out$pivot[top]
        fields$centered <- list(
            design = shifted$x,
            T = shifted$T[keep, keep, drop = FALSE],
            Rt = out$Rt[top, top, drop = FALSE],
            G = shifted$xtx,
            xty = shifted$xty,
            xty_of = key
        )
    }
    xtx_new_qr(x, fields)
}

## The object of class "xtx_qr" from its fields.
xtx_new_qr <- function(x, fields) {
    if (!is.null(colnames(x))) {
        colnames(fields$R) <- colnames(x)[fields$pivot]
    }
    xtx_qr_base(c(list(design = x), fields))
}

## An in-memory design (or one with rows scaled, as the weighted fits make
## it) with its numeric variables centered: list(x, T) with x = X T (see
## xtx_p_center()), or NULL. The centering of a plain design is cached in it,
## so that refits on reweighted copies (the steps of a GLM) center once;
## the cache holds the shifted numeric variables only. The sample that
## decides the shift does not change the session's random numbers. A dense
## design, see xtx_qr_center_dense().
xtx_qr_center_design <- function(x) {
    sc <- NULL
    if (xtx_is_comb(x)) {
        if (!is.null(x$design2)) {
            return(NULL)
        }
        sc <- x$scale
        x <- x$design
    }
    if (identical(x$path, "dense")) {
        return(xtx_qr_center_dense(x$dense, sc))
    }
    if (is.null(x$vars) || !is.environment(x$cache)) {
        return(NULL)
    }
    key <- list(x$vars, x$setup, x$contrasts, colnames(x))
    hit <- x$cache$qr_center
    if (!is.null(hit) && identical(hit$key, key)) {
        ctr <- hit$value
    } else {
        ctr <- tryCatch(xtx_p_center(x), xtx_core_error = stop, error = function(e) NULL)
        x$cache$qr_center <- list(key = key, value = ctr)
    }
    if (is.null(ctr)) {
        return(NULL)
    }
    if (!is.null(sc)) {
        ctr$x <- xtx_scale(ctr$x, sc)
    }
    ctr
}

## A dense design X (rows scaled by `sc`, or NULL) whose first column is all
## ones (an intercept: otherwise no shift is an exact transform), with every
## other column shifted by its mean, weighted by the squared scales (the
## weights of the fit): list(x, T) with x = X T (scaled as X),
## T unit upper triangular, T[1, -1] = -mean; or NULL. The shift is exact
## whatever its value, as in Python (_centering()). (Measured against exact
## rational sums, on near-constant columns far from zero: the factor and
## chol2inv() of it become accurate to rounding, from errors up to 1e-2.)
xtx_qr_center_dense <- function(X, sc = NULL) {
    n <- nrow(X)
    p <- ncol(X)
    if (p < 2L || !all(X[, 1L] == 1)) {
        return(NULL)
    }
    if (is.null(sc)) {
        mu <- colMeans(X)
    } else {
        w <- rep_len(sc, n)^2
        mu <- colSums(w * X) / sum(w)
    }
    if (!all(is.finite(mu))) {
        return(NULL)
    }
    mu[1L] <- 0
    xs <- xtx_dense_design(X - rep(mu, each = n)) # (not as_design(): it would reject duplicate names that the dense fallback accepts)
    if (!is.null(sc)) {
        xs <- xtx_scale(xs, sc)
    }
    Tm <- diag(p)
    Tm[1L, -1L] <- -mu[-1L]
    list(x = xs, T = Tm)
}

## A remote design has no dense fallback. Its X'X follows from that of the
## shifted design, so that one scan gives both.
#' @rdname design_methods
#' @method qr xtx_remote
#' @export
qr.xtx_remote <- function(x, tol = 1e-07, ..., y = NULL) {
    center <- function() {
        ctr <- if (isTRUE(getOption("xtx.remote_center", TRUE))) xtx_center(x)
        if (!is.null(ctr)) list(x = xtx_shifted(x, ctr$shift), T = ctr$T)
    }
    ## (the response as qr.coef() takes it)
    xtx_qr_factor(x, tol, center, if (!is.null(y)) xtx_p_y(x, y)$Y)
}

## X'Y for the columns Y, from the scan of the factorization when it was
## made for them (qr(x, y = Y)), else computed.
xtx_qr_xty <- function(q, D, Y) {
    ## (the response by its identity, xtx_column_key(): the same SQL text
    ## over another design or stored relation is another response)
    if (!is.null(q$xty) && xtx_is_column(Y) && identical(q$xty_of, xtx_column_key(Y))) {
        return(q$xty)
    }
    xtx_p_crossprod(D, Y)
}

## The remote design with numeric variables shifted (their SQL).
xtx_shifted <- function(x, shift) {
    for (nm in names(shift)) {
        x$vars[[nm]]$sql <- xtx_sql_text(x, "shift", x$vars[[nm]]$sql, shift[[nm]])
    }
    x
}

## Centering of the numeric variables of a remote design: list(shift (named
## by variable), T) with X(shifted) = X T, T unit upper triangular, or NULL
## (nothing to center, or no such T); from a sample of its rows.
xtx_center <- function(D) {
    ## (once for a design: its scaled copies share the cache)
    if (is.null(D$cache$center)) {
        D$cache$center <- list(xtx_center_sample(D))
    }
    D$cache$center[[1L]]
}

xtx_center_sample <- function(D) {
    if (!.Call(C_xtx_center_rows, D$p)) {
        return(NULL)
    }
    plan <- D$plan
    ## (no numeric variable, nothing to shift)
    vars <- D$vars[xtx_terms_vars(plan$terms)$names]
    if (!any(vapply(vars, function(v) v$kind == "numeric", NA))) {
        return(NULL)
    }
    sample <- xtx_remote_sample(D)
    if (!nrow(sample)) {
        return(NULL)
    }
    mf <- tryCatch(
        design_frame(D$terms_full, sample, xlev = plan$xlevels, na.action = stats::na.omit),
        error = function(e) NULL
    )
    if (is.null(mf) || !nrow(mf)) {
        return(NULL)
    }
    xtx_center_shift(xtx_center_means(mf), mf, function(fr) xtx_frame_design(D, fr), D$p)
}

## The numeric variables `vars` of a model frame (its "terms": but the
## response) and, for those whose mean, in the rows `idx` (NULL: all), is
## large compared with their spread, that mean: list(num, shift (named by
## variable)), or NULL when no variable is to be shifted. One variable at
## a time, on its sampled values: no frame of the sample is formed
## (subsetting a data frame copies every column and checks its row names,
## which took more time than the least squares of a small design).
xtx_center_means <- function(frame, idx = NULL, vars = names(frame)) {
    tt <- attr(frame, "terms")
    resp <- if (!is.null(tt) && attr(tt, "response") > 0L) xtx_terms_vars(tt)$names[attr(tt, "response")]
    num <- character(0)
    shift <- numeric(0)
    for (nm in setdiff(vars, resp)) {
        v <- frame[[nm]]
        if (!identical(stats::.MFclass(v), "numeric")) {
            next
        }
        num <- c(num, nm)
        ## only variables whose mean is large compared with their spread
        mu <- .Call(C_xtx_center_shift, as.double(if (is.null(idx)) v else v[idx]))
        if (mu != 0) shift[[nm]] <- mu
    }
    if (length(shift)) list(num = num, shift = shift)
}

## T with X(shifted) = X T unit upper triangular, for the shift of the
## numeric variables of a model frame (`means`: xtx_center_means(), or
## NULL), checked on prototype rows drawn from `proto_frame` (levels and
## logical values at random, numeric values near zero, which keeps the
## prototype design well conditioned), the designs built by build(frame)
## with p columns: list(shift, T), or NULL. The columns of the frames are
## taken as stored (I(x^2), log(x): columns, shifted on their own when far
## from zero), in the prototypes as in the shifted design (xtx_shifted()
## remotely, xtx_p_center() in memory).
## (For remote designs, xtx_center(); in memory, xtx_center_memory().)
## `cache`: NULL, or the environment the designs of one set-up share (see
## xtx_new_design()). T in closed form (xtx_center_exact()) depends on the
## shift only through products of shifts, so the rest is kept there, by
## set of shifted variables, and later fits of the set-up (the replicates
## of a bootstrap, say) skip the prototypes.
xtx_center_shift <- function(means, proto_frame, build, p, cache = NULL) {
    if (is.null(means)) {
        return(NULL)
    }
    tt <- attr(proto_frame, "terms")
    num <- means$num
    shift <- means$shift
    key <- xtx_center_key(shift)
    hit <- xtx_center_cached(cache, shift)
    if (!is.null(hit)) {
        return(hit)
    }
    m <- .Call(C_xtx_center_rows, p)
    if (!m) {
        return(NULL)
    }
    ## (the prototype rows are drawn at random, from the caller's stream,
    ## whose state is then restored: a fit leaves the random numbers drawn
    ## after it unchanged)
    proto <- xtx_keep_seed({
        proto <- proto_frame[sample.int(nrow(proto_frame), m, replace = TRUE), , drop = FALSE]
        for (nm in names(proto)) {
            x <- proto[[nm]]
            if (is.factor(x)) {
                proto[[nm]] <- factor(sample(levels(x), m, TRUE), levels = levels(x))
                attr(proto[[nm]], "contrasts") <- attr(x, "contrasts")
            } else if (is.logical(x)) {
                proto[[nm]] <- sample(c(FALSE, TRUE), m, TRUE)
            } else if (nm %in% num) {
                proto[[nm]] <- stats::rnorm(m)
            }
        }
        proto
    })
    ## The designs are built from the columns of the frames as they are
    ## stored (a model frame: its "terms"), as the shifted design is: a
    ## variable such as I(x^2) or log(x) is a column of the frame, shifted
    ## on its own, not rebuilt from a shifted x (design.matrix#r6g7).
    if (!is.null(tt)) {
        attr(proto, "terms") <- tt
    }
    shifted <- proto
    for (nm in names(shift)) {
        shifted[[nm]] <- proto[[nm]] - shift[[nm]]
    }
    X0 <- tryCatch(as.matrix(build(proto)), error = function(e) NULL)
    X1 <- tryCatch(as.matrix(build(shifted)), error = function(e) NULL)
    if (is.null(X0) || is.null(X1) || ncol(X0) != p || ncol(X1) != p) {
        return(NULL)
    }
    q <- qr(X0)
    if (q$rank < p) {
        return(NULL)
    }
    Tm <- unname(qr.coef(q, X1))
    Tm <- .Call(C_xtx_center_check, X0 %*% Tm, X1, Tm)
    if (is.null(Tm)) {
        return(NULL)
    }
    list(
        shift = shift,
        T = xtx_center_exact(Tm, shift, proto, build, q, attr(X0, "assign"), tt, cache = cache, key = key)
    )
}

## The key of a set of shifted variables in the cache of xtx_center_shift(),
## and the centering kept there for `shift` (list(shift, T)), or NULL.
xtx_center_key <- function(shift) paste(sort(names(shift)), collapse = "\r")

xtx_center_cached <- function(cache, shift) {
    hit <- if (!is.null(cache)) cache$center_closed[[xtx_center_key(shift)]]
    if (is.null(hit$member)) {
        return(NULL)
    }
    Tm <- .Call(C_xtx_center_closed, hit$K, hit$member, shift[hit$names], NULL)
    if (!is.null(Tm)) list(shift = shift, T = Tm)
}

## The value of `expr`, with the state of the random number generator as it
## was before.
xtx_keep_seed <- function(expr) {
    genv <- globalenv()
    had <- exists(".Random.seed", envir = genv, inherits = FALSE)
    if (had) {
        seed <- get(".Random.seed", envir = genv, inherits = FALSE)
    }
    on.exit(
        if (had) {
            assign(".Random.seed", seed, envir = genv)
        } else if (exists(".Random.seed", envir = genv, inherits = FALSE)) {
            rm(".Random.seed", envir = genv)
        }
    )
    expr
}

## T of xtx_center_shift() to rounding in every entry. The least squares
## solve above finds each column of T to about 1e-16 of its largest entry
## only: with x and z near 1e7, the column of x:z has an entry near 1e14
## and entries near 1e7, which come out with nine digits, and coefficients
## mapped back with them (b = T b~) shift the fitted values. But T is
## known in closed form up to constants: the column of a term with shifted
## variables A is the product of (v_a - s_a) over A, so its entry on a
## column of a term with variables B is a constant times the product of
## the s_a, a in A but not in B. The constants are T at unit shifts (a
## well scaled solve, with the factorization `q` of the prototype design),
## the products come from the terms (`assign`: the term of each column).
## Returns `Tm` itself when the terms do not describe the columns, or when
## the two disagree beyond the accuracy of `Tm`. The constants are those of
## the expansion of products of (v_a - s_a), so -1, 0 or 1: they are
## rounded, which makes T the same whatever the prototype rows, and, when
## T is in closed form, they are kept in `cache` under `key` (see
## xtx_center_shift()).
xtx_center_exact <- function(Tm, shift, proto, build, q, assign, tt, cache = NULL, key = NULL) {
    p <- ncol(Tm)
    fac <- if (!is.null(tt)) attr(tt, "factors")
    if (
        is.null(assign) ||
            length(assign) != p ||
            !is.matrix(fac) ||
            anyNA(assign) ||
            any(assign < 0L) ||
            max(assign) > ncol(fac)
    ) {
        return(Tm)
    }
    unit <- proto
    for (nm in names(shift)) {
        unit[[nm]] <- proto[[nm]] - 1
    }
    X1 <- tryCatch(as.matrix(build(unit)), error = function(e) NULL)
    if (is.null(X1) || ncol(X1) != p) {
        return(Tm)
    }
    K <- unname(qr.coef(q, X1))
    if (!all(is.finite(K))) {
        return(Tm)
    }
    ## Each column inherits its term's shifted variables. The intercept
    ## has none. Keep the shift order with K for later fits of this setup.
    vars <- intersect(rownames(fac), names(shift))
    if (!length(vars)) {
        return(Tm)
    }
    member <- cbind(0L, fac[vars, , drop = FALSE])[, assign + 1L, drop = FALSE]
    storage.mode(member) <- "integer"
    K <- round(K)
    Tx <- .Call(C_xtx_center_closed, K, member, shift[vars], Tm)
    if (is.null(Tx)) {
        return(Tm)
    }
    if (!is.null(cache) && !is.null(key)) {
        cache$center_closed[[key]] <- list(K = K, member = member, names = vars)
    }
    Tx
}

## Centering of the numeric variables of an in-memory design (see
## xtx_p_center()), from its terms mt and model frame mf: list(shift, T), with
## the design of the shifted frame X~ = X T and T unit upper triangular, or
## NULL. As xtx_center() does for remote designs: only variables whose mean
## is large compared with their spread, and only when such a T exists
## (from the terms themselves, or checked on prototype rows).
xtx_center_memory <- function(mt, mf, contrasts, cache = NULL, design = NULL) {
    ## (a developer switch: xtx.fit turns the centering of its fits off with it)
    if (!isTRUE(getOption("xtx.fe_center", TRUE))) {
        return(NULL)
    }
    if (attr(mt, "intercept") == 0L) {
        return(NULL)
    }
    ## the decision and the shift from a systematic sample of rows (any
    ## shift is exact; a shift near the mean keeps the sums accurate): 1e5
    ## evenly spaced rows, each position rounded to the nearest row (they
    ## are distinct, their step exceeding one, and none is halfway between
    ## two rows: its fractional part is a multiple of 1 / 99999)
    tv <- xtx_terms_vars(mt)$names
    nr <- nrow(mf)
    attr(mf, "terms") <- mt
    means <- xtx_center_means(
        mf,
        if (nr > 1e5) as.integer(seq.int(1, nr, length.out = 1e5) + 0.5),
        intersect(tv, names(mf))
    )
    if (is.null(means)) {
        return(NULL)
    }
    ## (a later fit of the set-up: T from the cache, without prototypes)
    hit <- xtx_center_cached(cache, means$shift)
    if (!is.null(hit)) {
        return(hit)
    }
    ## When removing a shifted variable always leaves an earlier term
    ## with the same contrasts, the expansion needs no prototype solve.
    if (!is.null(design)) {
        shift <- means$shift
        terms <- .Call(C_xtx_center_terms, design, match(names(shift), names(mf)) - 1L)
        if (!is.null(terms)) {
            Tm <- .Call(C_xtx_center_closed, terms[[1L]], terms[[2L]], shift, NULL)
            if (is.null(Tm)) return(NULL)
            if (!is.null(cache)) {
                cache$center_closed[[xtx_center_key(shift)]] <- list(K = terms[[1L]], member = terms[[2L]], names = names(shift))
            }
            return(list(shift = shift, T = Tm))
        }
    }
    m0 <- mf[seq_len(min(nrow(mf), 2000L)), , drop = FALSE]
    attr(m0, "terms") <- mt
    p <- tryCatch(ncol(design_matrix(mt, m0, contrasts.arg = contrasts)), error = function(e) NA)
    if (is.na(p)) {
        return(NULL)
    }
    xtx_center_shift(means, m0, function(fr) design_matrix(mt, fr, contrasts.arg = contrasts), p, cache = cache)
}

## The in-memory design of a model frame of the plan's terms.
xtx_frame_design <- function(D, mf) {
    plan <- D$plan
    d <- design_matrix(plan$terms, mf, contrasts.arg = plan$contrasts)
    if (isTRUE(plan$drop_intercept)) {
        d <- xtx_drop_intercept(d)
    }
    d
}


## A design whose X'X loses its scale: the dense QR of qr(), kept in the
## object, so that every method gives the dense results.
xtx_qr_dense <- function(x, tol) {
    q <- base::qr(as.matrix(x), tol = tol)
    p <- ncol(x)
    R <- matrix(0, p, p)
    Rd <- base::qr.R(q)
    R[seq_len(nrow(Rd)), ] <- Rd
    xtx_new_qr(x, list(R = R, rank = q$rank, pivot = q$pivot, tol = tol, dense = q))
}

## The factorization as a base R QR decomposition (class "qr"), so that base
## R's functions, which do not dispatch (code in other packages calls them),
## work on it. They read `qr$qr` through nrow(), dim(), `[` and as.double(),
## and `qr$qraux` through as.double(): both are stand-ins. qr.R() takes the
## first ncol rows of qr$qr, which are the factor R of the object: nothing
## is formed. The others hand qr$qr and qr$qraux to LINPACK, which needs the
## compact Householder form of the n x p matrix: it is formed, densely, the
## first time one of them asks (xtx_qr_householder()), and kept. The dense
## fallback has the real ones.
xtx_qr_base <- function(q) {
    if (!is.null(q$dense)) {
        q$qr <- q$dense$qr
        q$qraux <- q$dense$qraux
    } else {
        src <- new.env(parent = emptyenv())
        src$q <- q
        q$qr <- structure(list(src = src), class = "xtx_qr_compact")
        q$qraux <- structure(list(src = src), class = "xtx_qr_aux")
    }
    class(q) <- c("xtx_qr", "qr")
    q
}

## The compact Householder form of X[, pivot] in LINPACK's layout (as
## qr.default() returns it: R on and above the diagonal, the reflectors
## below it, their first entries in qraux), with the pivot and rank of the
## factorization. Only the first `rank` columns get a reflector, as base R's
## functions use only those; the aliased columns keep their products with
## the kept ones above row `rank` and zeros below, as R does here. The
## reflectors map each column to a positive multiple of e_l (LAPACK's
## dlarfgp, where LINPACK's dqrdc2 picks the sign that avoids cancellation),
## so that the diagonal of R is positive, as that of the object: the Q of
## base::qr.Q() then goes with the R of base::qr.R(), and agrees with
## XtX's qr.Q() and qr.qty(), up to rounding. (With v1 = 1 - alpha / nrm,
## computed without cancellation, and v_rest = -x_rest / nrm, ||v||^2 = 2 v1,
## which is all that LINPACK's H = I - v v' / v1 needs.)
xtx_qr_householder <- function(src) {
    if (!is.null(src$compact)) {
        return(src$compact)
    }
    q <- src$q
    D <- q$design
    if (xtx_is_remote(D)) {
        stop(
            "Base R's QR functions (qr.coef(), qr.qy(), ...) need the rows of the design in order, ",
            "which a remote design does not have; call XtX::qr.coef(), XtX::qr.fitted(), ... ",
            "(they dispatch when XtX is attached).",
            call. = FALSE
        )
    }
    A <- as.matrix(D)[, q$pivot, drop = FALSE]
    A <- matrix(as.double(A), nrow(A), ncol(A), dimnames = list(NULL, colnames(q$R)))
    n <- nrow(A)
    p <- ncol(A)
    k <- min(q$rank, n)
    qraux <- double(p)
    ## (LINPACK applies no reflector at row n, min(k, n - 1) in dqrsl: there
    ## the diagonal keeps the sign it has, when n <= p)
    for (l in seq_len(min(k, n - 1L))) {
        rows <- l:n
        x <- A[rows, l]
        alpha <- x[1L]
        rest <- x[-1L]
        s2 <- sum(rest^2)
        if (s2 == 0 && alpha >= 0) {
            next
        }
        nrm <- sqrt(alpha^2 + s2)
        v1 <- if (alpha > 0) s2 / (nrm + alpha) / nrm else (nrm - alpha) / nrm
        v <- c(v1, -rest / nrm)
        if (l < p) {
            cols <- (l + 1L):p
            B <- A[rows, cols, drop = FALSE]
            A[rows, cols] <- B - tcrossprod(v, drop(crossprod(v, B)) / v1)
        }
        A[l, l] <- nrm
        A[rows[-1L], l] <- v[-1L]
        qraux[l] <- v1
    }
    if (k < p && k < n) {
        A[(k + 1L):n, (k + 1L):p] <- 0
    }
    src$compact <- list(qr = A, qraux = qraux)
}

xtx_qr_src_dim <- function(src) c(nrow(src$q$design), ncol(src$q$design))

#' @export
dim.xtx_qr_compact <- function(x) xtx_qr_src_dim(x$src)

#' @export
dimnames.xtx_qr_compact <- function(x) list(NULL, colnames(x$src$q$R))

## Rows within the first ncol are the factor R of the object (what qr.R()
## reads); any other row needs the compact form. With n <= p, whose last
## diagonal entry has the sign of the data (see xtx_qr_householder()), every
## row comes from the compact form, which is then no larger than R.
#' @export
`[.xtx_qr_compact` <- function(x, i, j, ..., drop = TRUE) {
    src <- x$src
    narg <- nargs() - !missing(drop)
    if (narg == 2L) {
        return(if (missing(i)) xtx_qr_householder(src)$qr else xtx_qr_householder(src)$qr[i])
    }
    d <- xtx_qr_src_dim(src)
    rows <- if (missing(i)) {
        seq_len(d[1L])
    } else if (is.character(i)) {
        NULL
    } else {
        seq_len(d[1L])[i]
    }
    m <- if (d[1L] > d[2L] && !is.null(rows) && !anyNA(rows) && all(rows <= d[2L])) {
        R <- src$q$R
        R[rows, , drop = FALSE]
    } else {
        xtx_qr_householder(src)$qr[if (missing(i)) TRUE else i, , drop = FALSE]
    }
    if (missing(j)) m[,, drop = drop] else m[, j, drop = drop]
}

## (an assignment makes a copy: the compact form, as a matrix)
#' @export
`[<-.xtx_qr_compact` <- function(x, i, j, value) {
    m <- xtx_qr_householder(x$src)$qr
    if (nargs() == 3L) {
        if (missing(i)) m[] <- value else m[i] <- value
    } else if (missing(i) && missing(j)) {
        m[,] <- value
    } else if (missing(i)) {
        m[, j] <- value
    } else if (missing(j)) {
        m[i, ] <- value
    } else {
        m[i, j] <- value
    }
    m
}

#' @export
as.matrix.xtx_qr_compact <- function(x, ...) xtx_qr_householder(x$src)$qr

#' @export
as.double.xtx_qr_compact <- function(x, ...) as.double(xtx_qr_householder(x$src)$qr)

#' @export
as.vector.xtx_qr_compact <- function(x, mode = "any") as.vector(xtx_qr_householder(x$src)$qr, mode)

#' @export
print.xtx_qr_compact <- function(x, ...) {
    d <- xtx_qr_src_dim(x$src)
    cat(sprintf(
        "<compact QR of a %s x %d design: R from the object; the rest formed when first needed>\n",
        format(d[1L]),
        d[2L]
    ))
    invisible(x)
}

#' @export
as.double.xtx_qr_aux <- function(x, ...) xtx_qr_householder(x$src)$qraux

#' @export
as.vector.xtx_qr_aux <- function(x, mode = "any") as.vector(xtx_qr_householder(x$src)$qraux, mode)

#' @export
`[.xtx_qr_aux` <- function(x, i) xtx_qr_householder(x$src)$qraux[i]

#' @export
print.xtx_qr_aux <- function(x, ...) {
    cat("<qraux of a design: formed when first needed>\n")
    invisible(x)
}

#' @export
print.xtx_qr <- function(x, ...) {
    cat(sprintf("<design_qr: %d x %d design, rank %d>\n", nrow(x$design), ncol(x$design), x$rank))
    invisible(x)
}

## Base R's dense fallback uses Householder QR directly and does not
## form X'Y. Keep its original response scale for the triangular solve.
xtx_qr_response <- function(qr, y) {
    if (!is.null(qr$dense)) {
        return(xtx_qr_y(y, nrow(qr$design), scale = FALSE))
    }
    xtx_p_y(qr$design, y)
}

## Response as a finite double matrix, retaining the original shape.
xtx_qr_y <- function(y, rows, scale = TRUE) {
    vec <- !is.matrix(y)
    Y <- if (vec) matrix(y, ncol = 1L) else y
    if (!is.numeric(Y) && !is.logical(Y)) {
        stop("`y` must be numeric.", call. = FALSE)
    }
    if (nrow(Y) != rows) {
        stop(sprintf("`y` must have %d rows.", rows), call. = FALSE)
    }
    ## (in C, without the logical vector of is.finite())
    storage.mode(Y) <- "double"
    if (!scale && !xtx_all_finite(Y)) {
        stop("`y` must be finite.", call. = FALSE)
    }
    split <- if (scale) .Call(C_xtx_response_split, Y)
    bands <- NULL
    if (!is.null(split)) {
        Y <- split[[1L]]
        bands <- split[[2L]]
    }
    list(
        Y = unname(Y),
        vec = vec,
        bands = bands,
        rows = if (vec) names(y) else rownames(y),
        cols = if (vec) NULL else colnames(y)
    )
}

## R11 (the factor of the first `rank` pivoted columns) and triangular
## solves with it, which also work at rank 0.
xtx_qr_R11 <- function(qr) {
    k <- qr$rank
    unname(qr$R[seq_len(k), seq_len(k), drop = FALSE])
}

xtx_qr_bs <- function(R11, rhs, transpose = FALSE) {
    if (nrow(R11) == 0L) {
        return(matrix(0, 0L, ncol(rhs)))
    }
    backsolve(R11, rhs, transpose = transpose)
}

## Coefficients of the full design (zero for aliased columns, original
## column order) from those of the first `rank` pivoted columns.
xtx_qr_full <- function(qr, b, fill = 0) {
    p <- ncol(qr$design)
    out <- matrix(fill, p, ncol(b))
    out[qr$pivot[seq_len(qr$rank)], ] <- b
    out
}

## Least squares coefficients of the first `rank` pivoted columns, refined on
## the residuals (xtx_qr_solve() of the C core). With numeric variables shifted,
## X~'Y on the shifted design, solved with its well-conditioned factor, and
## mapped back (beta = T beta~).
xtx_qr_coef <- function(qr, Y) {
    keep <- qr$pivot[seq_len(qr$rank)]
    if (!is.null(qr$dense)) {
        return(base::qr.coef(qr$dense, as.matrix(Y))[keep, , drop = FALSE])
    }
    cc <- qr$centered
    of <- if (is.null(cc)) qr else cc
    D <- of$design
    R11 <- if (is.null(cc)) xtx_qr_R11(qr) else cc$Rt
    h <- xtx_qr_xty(of, D, Y)[keep, , drop = FALSE]
    G <- if (!is.null(qr$G)) of$G[keep, keep, drop = FALSE]
    residual <- function(what, B) xtx_p_crossprod(D, Y - xtx_p_mult(D, xtx_qr_full(qr, B)))[keep, , drop = FALSE]
    b <- .Call(C_xtx_qr_solve, residual, R11, h, G, !is.null(cc))
    out <- if (is.null(cc)) b else cc$T %*% b
    if (!is.null(G)) {
        ## the moments of the solution, for sums of squares without a pass
        ## over the rows (see `qr.coef()` in ?design_methods)
        attr(out, "moments") <- list(b = b, h = h, G = if (is.null(cc)) G else crossprod(R11))
    }
    out
}

## The result as a vector or a matrix like `y`, with row names `rows` and
## (for a matrix) the column names of `y`.
xtx_qr_out <- function(out, yy, rows = yy$rows) {
    if (!is.null(yy$bands)) {
        out <- .Call(C_xtx_response_restore, out, yy$bands)
    }
    if (yy$vec) {
        out <- out[, 1L]
        names(out) <- rows
    } else {
        dimnames(out) <- if (is.null(rows) && is.null(yy$cols)) NULL else list(rows, yy$cols)
    }
    out
}

## A row-wise result of the methods (the columns `cols`, one or several):
## a matrix or vector like `y` in memory (xtx_qr_out()), a table with columns
## `prefix` (or prefix1, prefix2, ...) remotely (xtx_p_output()).
xtx_qr_result <- function(qr, cols, prefix, yy, rows = yy$rows) {
    k <- xtx_ncols(cols)
    nm <- if (k == 1L) prefix else paste0(prefix, seq_len(k))
    xtx_p_output(
        qr$design,
        stats::setNames(lapply(seq_len(k), function(j) xtx_c_col(cols, j)), nm),
        memory = function(d) xtx_qr_out(unname(as.matrix(d)), yy, rows)
    )
}

## The fitted values of y (a column, one or several).
xtx_qr_fitted <- function(qr, Y) {
    if (!is.null(qr$dense)) {
        return(unname(base::qr.fitted(qr$dense, Y)))
    }
    xtx_p_mult(qr$design, xtx_qr_full(qr, xtx_qr_coef(qr, Y)))
}

#' @importFrom methods setOldClass
NULL
setOldClass("xtx_qr")

## qr.coef() and the others are not generic in base R. Their S4 generics
## are those of the Matrix package (implicit generics of base R's
## functions), imported and exported again: the methods below are set on
## them, and they dispatch when XtX or Matrix is attached, or as
## XtX::qr.coef(). A generic created here instead (setMethod() without the
## import) is a function named qr.coef in this namespace, which R CMD check
## reports as an unregistered S3 method of qr() for the class "coef"; only
## Matrix is exempt for these names (tools:::nonS3methods()).
#' @importFrom Matrix qr.coef qr.fitted qr.resid qr.qty qr.qy qr.Q
#' @export qr.coef qr.fitted qr.resid qr.qty qr.qy qr.Q
NULL

#' @rdname design_methods
#' @exportMethod qr.coef
setMethod("qr.coef", "xtx_qr", function(qr, y) {
    yy <- xtx_qr_response(qr, y)
    b <- xtx_qr_coef(qr, yy$Y)
    out <- xtx_qr_full(qr, b, fill = NA_real_)
    out <- xtx_qr_out(out, yy, colnames(qr$design))
    ## (the moments of the solution, when the factorization has them)
    if (!is.null(attr(b, "moments"))) {
        attr(out, "moments") <- attr(b, "moments")
    }
    out
})

#' @rdname design_methods
#' @exportMethod qr.fitted
setMethod("qr.fitted", "xtx_qr", function(qr, y, k = qr$rank) {
    if (!identical(as.integer(k), as.integer(qr$rank))) {
        stop("Only `k = qr$rank` is supported for design matrices.", call. = FALSE)
    }
    yy <- xtx_qr_response(qr, y)
    xtx_qr_result(qr, xtx_qr_fitted(qr, yy$Y), ".fitted", yy)
})

#' @rdname design_methods
#' @exportMethod qr.resid
setMethod("qr.resid", "xtx_qr", function(qr, y) {
    yy <- xtx_qr_response(qr, y)
    xtx_qr_result(qr, yy$Y - xtx_qr_fitted(qr, yy$Y), ".resid", yy)
})

#' @rdname design_methods
#' @exportMethod qr.qty
setMethod("qr.qty", "xtx_qr", function(qr, y) {
    k <- qr$rank
    keep <- qr$pivot[seq_len(k)]
    yy <- xtx_qr_response(qr, y)
    if (!is.null(qr$dense)) {
        return(xtx_qr_out(base::qr.qty(qr$dense, yy$Y)[seq_len(k), , drop = FALSE], yy, yy$rows[seq_len(k)]))
    }
    out <- xtx_qr_bs(xtx_qr_R11(qr), xtx_qr_xty(qr, qr$design, yy$Y)[keep, , drop = FALSE], transpose = TRUE)
    xtx_qr_out(out, yy, yy$rows[seq_len(k)])
})

#' @rdname design_methods
#' @exportMethod qr.qy
setMethod("qr.qy", "xtx_qr", function(qr, y) {
    k <- qr$rank
    yy <- xtx_qr_y(y, k, scale = is.null(qr$dense) && !inherits(qr$design, "xtx_remote"))
    if (!is.null(qr$dense)) {
        Z <- matrix(0, nrow(qr$design), ncol(yy$Y))
        Z[seq_len(k), ] <- yy$Y
        return(xtx_qr_out(unname(base::qr.qy(qr$dense, Z)), yy, NULL))
    }
    b <- xtx_qr_bs(xtx_qr_R11(qr), yy$Y)
    xtx_qr_result(qr, xtx_p_mult(qr$design, xtx_qr_full(qr, b)), ".qy", yy, NULL)
})

#' @rdname design_methods
#' @exportMethod qr.Q
setMethod("qr.Q", "xtx_qr", function(qr, complete = FALSE, Dvec) {
    if (!isFALSE(complete)) {
        stop("`complete = TRUE` is not supported for design matrices.", call. = FALSE)
    }
    if (!missing(Dvec)) {
        stop("`Dvec` is not supported for design matrices.", call. = FALSE)
    }
    k <- qr$rank
    if (!is.null(qr$dense)) {
        return(unname(base::qr.Q(qr$dense)[, seq_len(k), drop = FALSE]))
    }
    if (k == 0L && inherits(qr$design, "xtx_remote")) {
        stop("The rank of the design is 0: Q has no columns.", call. = FALSE)
    }
    xtx_qr_result(
        qr,
        xtx_p_mult(qr$design, xtx_qr_full(qr, xtx_qr_bs(xtx_qr_R11(qr), diag(1, k)))),
        ".Q",
        list(vec = FALSE, cols = NULL),
        NULL
    )
})

#' @rdname design_methods
#' @method solve xtx_qr
#' @export
solve.xtx_qr <- function(a, b, ...) {
    n <- nrow(a$design)
    p <- ncol(a$design)
    if (a$rank != min(n, p)) {
        stop("singular matrix 'a' in solve", call. = FALSE)
    }
    if (missing(b)) {
        if (n != p) {
            stop("only square matrices can be inverted", call. = FALSE)
        }
        b <- diag(1, n)
    }
    ## as solve.qr(): coefficients outside the basis are zero, so that the
    ## result solves the system
    res <- qr.coef(a, b)
    res[is.na(res)] <- 0
    res
}
