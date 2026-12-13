#' @rdname design_methods
#' @method qr xtx_matrix
#' @export
qr.xtx_matrix <- function(x, tol = 1e-07, ...) {
    checkmate::assert_number(tol, lower = 0, finite = TRUE)
    dots <- list(...)
    if (isTRUE(dots$LAPACK))
        stop("`LAPACK = TRUE` is not supported for design matrices.", call. = FALSE)
    G <- crossprod(x)
    storage.mode(G) <- "double"
    if (!all(is.finite(G))) {
        if (!all(finite_rows(x))) stop("NA/NaN/Inf in 'x'", call. = FALSE)
        ## finite entries whose squares overflow
        return(xtx_qr_dense(x, tol))
    }
    dg <- diag(G)
    ## squares near the limits of double precision lose the column's scale
    if (any(dg > 1e280 | (dg > 0 & dg < 1e-280))) return(xtx_qr_dense(x, tol))
    ch <- xtx_qr_chol(x, G, tol)
    if (is.null(ch)) return(xtx_qr_dense(x, tol))
    ch <- xtx_qr_center_memory(x, G, ch)
    R <- ch$R
    cn <- colnames(x)
    if (!is.null(cn)) colnames(R) <- cn[ch$pivot]
    out <- structure(list(design = x, R = R, rank = ch$rank, pivot = ch$pivot, tol = tol),
                     class = "xtx_qr")
    out$centered <- ch$centered
    xtx_qr_base(out)
}

## In memory, the factor of a badly conditioned X'X takes the values of the
## centered design, as remotely (xtx_qr_remote(), xtx_qr_centered()); the
## columns kept and their order still come from the uncentered X'X, as in
## lm(). The normal equations lose about kappa^2 * eps (kappa: the
## condition number of X with columns scaled to unit norm, see xtx_qr_coef()):
## refinement recovers the coefficients but not R, hence vcov(). Centering
## costs a shifted copy of the numeric variables and one more crossprod(),
## so it is done only when kappa^2 > 1e6, where that loss could exceed
## about 2e-10 (with a margin for the estimate of kappa from rcond());
## below, the factor is that of X'X, unchanged.
xtx_qr_center_memory <- function(x, G, ch) {
    k <- ch$rank
    if (k < 2L || !isTRUE(getOption("xtx.qr_center", TRUE))) return(ch)
    if (!(xtx_qr_kappa2(ch$R[seq_len(k), seq_len(k), drop = FALSE]) > 1e6)) return(ch)
    ctr <- xtx_qr_center_design(x)
    if (is.null(ctr)) return(ch)
    Gs <- crossprod(ctr$x)
    storage.mode(Gs) <- "double"
    if (!all(is.finite(Gs))) return(ch)
    xtx_qr_centered(ch, G, ctr$T, ctr$x, list(xtx = Gs))
}

## kappa^2 of the columns of a triangular factor scaled to unit norm (an
## estimate, from rcond()).
xtx_qr_kappa2 <- function(R11) {
    k <- ncol(R11)
    kap <- 1 / rcond(R11 / rep(sqrt(colSums(R11^2)), each = k), triangular = TRUE)
    kap^2
}

## An in-memory design (or one with rows scaled, as the weighted fits make
## it) with its numeric variables centered: list(x, T) with x = X T (see
## xtx_p_center()), or NULL. The centering of a plain design is cached in it,
## so that refits on reweighted copies (the steps of a GLM) center once;
## the cache holds the shifted numeric variables only. The sample that
## decides the shift does not change the session's random numbers. A dense
## design, see xtx_qr_center_dense().
xtx_qr_center_design <- function(x) {
    if (inherits(x, "xtx_remote")) return(NULL)
    sc <- NULL
    if (xtx_is_comb(x)) {
        if (!is.null(x$design2)) return(NULL)
        sc <- x$scale
        x <- x$design
    }
    if (identical(x$path, "dense")) return(xtx_qr_center_dense(x$dense, sc))
    if (is.null(x$vars) || !is.environment(x$cache)) return(NULL)
    key <- list(x$vars, x$setup, x$contrasts, colnames(x))
    hit <- x$cache$qr_center
    if (!is.null(hit) && identical(hit$key, key)) {
        ctr <- hit$value
    } else {
        ctr <- xtx_qr_keep_seed(tryCatch(xtx_p_center(x), error = function(e) NULL))
        x$cache$qr_center <- list(key = key, value = ctr)
    }
    if (is.null(ctr)) return(NULL)
    if (!is.null(sc)) ctr$x <- xtx_scale(ctr$x, sc)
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
    if (p < 2L || !all(X[, 1L] == 1)) return(NULL)
    if (is.null(sc)) {
        mu <- colMeans(X)
    } else {
        w <- rep_len(sc, n)^2
        mu <- colSums(w * X) / sum(w)
    }
    if (!all(is.finite(mu))) return(NULL)
    mu[1L] <- 0
    xs <- xtx_dense_design(X - rep(mu, each = n)) # (not as_design(): it would reject duplicate names that the dense fallback accepts)
    if (!is.null(sc)) xs <- xtx_scale(xs, sc)
    Tm <- diag(p)
    Tm[1L, -1L] <- -mu[-1L]
    list(x = xs, T = Tm)
}

## The value of expr, leaving .Random.seed as it was.
xtx_qr_keep_seed <- function(expr) {
    env <- globalenv()
    seed <- get0(".Random.seed", envir = env, inherits = FALSE)
    on.exit(if (is.null(seed)) {
        if (exists(".Random.seed", envir = env, inherits = FALSE)) rm(".Random.seed", envir = env)
    } else {
        assign(".Random.seed", seed, envir = env)
    })
    expr
}

## The same factorization for a remote design, from the primitives (see
## primitives.R): X'X in the database, and the residual norms of suspect
## columns from products with the data. There is no dense fallback.
#' @method qr xtx_remote
#' @export
qr.xtx_remote <- function(x, tol = 1e-07, ..., y = NULL) {
    if (!is.null(y) && !xtx_is_column(y)) stop("`y` must be a column of the design, such as `with(x, y)`.", call. = FALSE)
    xtx_qr_remote(x, tol, y)
}

## (`Y`, remote columns: X'Y comes from the scan that computes X'X, and is
## kept for xtx_qr_coef(), see xtx_remote_gram_xty())
##
## The columns kept and their order come from X'X (lm()'s rule, as in
## memory), but the values of the factor of the kept columns come from the
## X'X of the design with numeric variables shifted by their mean in a
## sample, when that design is X~ = X T with T unit upper triangular
## (xtx_center()): R = R~ T^-1. A numeric variable far from zero (x + 1e7)
## makes X'X nearly singular, while the shifted one is well conditioned; the
## database sums X'X with another rounding than the in-memory kernels, so
## without the shift the factor would lose the accuracy that in-memory
## designs keep. The sums are then those of the shifted design only (one
## scan), and X'X = T^-T (X~'X~) T^-1 follows from them.
xtx_qr_remote <- function(x, tol, Y = NULL) {
    checkmate::assert_number(tol, lower = 0, finite = TRUE)
    ctr <- if (isTRUE(getOption("xtx.remote_center", TRUE))) xtx_center(x)
    mc <- xs <- NULL
    if (!is.null(ctr)) {
        xs <- xtx_shifted(x, ctr$shift)
        ## (not compressed: the design of the patterns would not be shifted)
        op <- options(xtx.remote_compress = FALSE)
        mc <- tryCatch(xtx_remote_gram_xty(xs, Y), finally = options(op))
        if (!all(is.finite(mc$xtx))) mc <- NULL
    }
    if (is.null(mc)) {
        mo <- xtx_remote_gram_xty(x, Y)
    } else {
        Ti <- backsolve(ctr$T, diag(ncol(ctr$T)))
        G <- crossprod(Ti, mc$xtx %*% Ti)
        mo <- list(xtx = (G + t(G)) / 2, xty = if (!is.null(mc$xty)) crossprod(Ti, mc$xty))
        dimnames(mo$xtx) <- dimnames(mc$xtx)
    }
    G <- mo$xtx
    storage.mode(G) <- "double"
    if (!all(is.finite(G))) stop("NA/NaN/Inf in 'x'", call. = FALSE)
    ch <- xtx_qr_chol(x, G, tol)
    if (is.null(ch)) stop("The squares of some entries of the design underflow.", call. = FALSE)
    if (!is.null(mc)) ch <- xtx_qr_centered(ch, G, ctr$T, xs, mc, Y)
    R <- ch$R
    cn <- colnames(x)
    if (!is.null(cn)) colnames(R) <- cn[ch$pivot]
    out <- structure(list(design = x, R = R, rank = ch$rank, pivot = ch$pivot, tol = tol, G = unname(G),
                          response_ss = if (is.null(mc)) mo$yty else mc$yty,
                          weight_sum = if (is.null(mc)) mo$sumw else mc$sumw,
                          centered = ch$centered, xty = mo$xty, xty_of = if (!is.null(mo$xty)) xtx_column_key(Y)),
                     class = "xtx_qr")
    xtx_qr_base(out)
}

## The factorization of a design for a least squares fit of the columns Y:
## qr(x), which remotely also computes X'Y in the same scan.
xtx_qr_for <- function(x, tol, Y) {
    if (inherits(x, "xtx_remote") && xtx_is_column(Y)) xtx_qr_remote(x, tol, Y) else qr(x, tol = tol)
}

## X'Y for the columns Y, from the scan of the factorization when it was
## made for them (xtx_qr_for()), else computed.
xtx_qr_xty <- function(q, D, Y) {
    ## (the response by its identity, xtx_column_key(): the same SQL text
    ## over another design or stored relation is another response)
    if (!is.null(q$xty) && xtx_is_column(Y) && identical(q$xty_of, xtx_column_key(Y))) return(q$xty)
    xtx_p_crossprod(D, Y)
}

## The factor of a design with the values of the shifted design (see
## xtx_qr_remote(); in memory, xtx_qr_center_memory()): `xs` the shifted
## design, `mc` its X'X and (remotely) X'Y, `Tm` with X~ = X T. Unchanged
## when the kept columns do not allow it (a kept column of X~ uses an
## aliased column of X).
xtx_qr_centered <- function(ch, G, Tm, xs, mc, Y = NULL) {
    if (ch$rank == 0L) return(ch)
    k <- ch$rank
    p <- length(ch$pivot)
    keep <- ch$pivot[seq_len(k)]
    al <- ch$pivot[seq_len(p) > k]
    ## The kept columns are in increasing order, so that T[keep, keep] is
    ## upper triangular and R~ T^-1 a triangular factor: lm()'s pivoting
    ## (xtx_chol_pivot()) takes columns in order and moves only the others
    ## to the end. Anything else would be a bug, not a design to fall back
    ## on silently.
    if (is.unsorted(keep)) stop("internal error: the kept columns are not in order", call. = FALSE)
    ## (not when a kept column of X~ uses an aliased column of X)
    if (length(al) && any(Tm[al, keep] != 0)) return(ch)
    Rt <- tryCatch(chol(unname(mc$xtx[keep, keep, drop = FALSE])), error = function(e) NULL)
    if (is.null(Rt)) return(ch)
    R11 <- Rt %*% backsolve(Tm[keep, keep, drop = FALSE], diag(k))
    R <- ch$R
    R[seq_len(k), seq_len(k)] <- R11
    if (length(al)) {
        R[seq_len(k), k + seq_along(al)] <- backsolve(R11, unname(G[keep, al, drop = FALSE]), transpose = TRUE)
    }
    ch$R <- R
    ch$centered <- list(design = xs, T = Tm[keep, keep, drop = FALSE], Rt = Rt, xty = mc$xty,
                        xty_of = if (!is.null(mc$xty)) xtx_column_key(Y))
    ch
}

## The remote design with numeric variables shifted (their SQL).
xtx_shifted <- function(x, shift) {
    for (nm in names(shift))
        x$vars[[nm]]$sql <- sprintf("(%s - %s)", x$vars[[nm]]$sql, xtx_sql_double(shift[[nm]]))
    x
}

## Centering of the numeric variables of a remote design: list(shift (named
## by variable), T) with X(shifted) = X T, T unit upper triangular, or NULL
## (nothing to center, or no such T); from a sample of its rows.
xtx_center <- function(D) {
    ## (once for a design: its scaled copies share the cache)
    if (is.null(D$cache$center)) D$cache$center <- list(xtx_center_sample(D))
    D$cache$center[[1L]]
}

xtx_center_sample <- function(D) {
    plan <- D$plan
    sample <- xtx_remote_sample(D)
    if (!nrow(sample)) return(NULL)
    mf <- tryCatch(design_frame(plan$terms, sample, xlev = plan$xlevels, na.action = stats::na.omit),
                   error = function(e) NULL)
    if (is.null(mf) || !nrow(mf)) return(NULL)
    if (D$p > 2000L) return(NULL)
    xtx_center_shift(xtx_center_means(mf), mf, function(fr) xtx_frame_design(D, fr), D$p)
}

## The numeric variables `vars` of a model frame (its "terms": but the
## response) and, for those whose mean, in the rows `idx` (NULL: all), is
## large compared with their spread, that mean: list(num, shift (named by
## variable)), or NULL when no variable is to be shifted. One variable at
## a time, on its sampled values: no frame of the sample is formed
## (subsetting a data frame copies every column and checks its row names,
## which took more time than the least squares of a small design).
##
## `sums`: NULL, or for the variables that are columns of the design, the
## sums of the cross-product X'WX of a fit (xtx_center_sums()): their mean
## and variance then come from those, over every row with the fit's
## weights, instead of a pass over their values (see xtx_center_sums()).
xtx_center_means <- function(frame, idx = NULL, vars = names(frame), sums = NULL) {
    tt <- attr(frame, "terms")
    resp <- if (!is.null(tt) && attr(tt, "response") > 0L) xtx_terms_vars(tt)$names[attr(tt, "response")]
    num <- character(0)
    shift <- numeric(0)
    for (nm in setdiff(vars, resp)) {
        v <- frame[[nm]]
        if (!identical(stats::.MFclass(v), "numeric")) next
        num <- c(num, nm)
        s <- sums[[nm]]
        if (!is.null(s)) {
            mu <- s[["mean"]]
            sdv <- s[["sd"]]
        } else {
            if (!is.null(idx)) v <- v[idx]
            mu <- mean(v)
            sdv <- stats::sd(v)
        }
        if (!is.finite(sdv)) sdv <- 0
        ## only variables whose mean is large compared with their spread
        if (is.finite(mu) && abs(mu) > sdv) shift[[nm]] <- mu
    }
    if (length(shift)) list(num = num, shift = shift)
}

## The mean and standard deviation of the numeric variables that are
## columns of a design, from its cross-product G = X'WX (weights W of the
## fit, or none) with an intercept column: list, named by variable, of
## c(mean, sd), with mean = s1 / s0 and the variance (s2 - s1 mean) / s0
## times n / (n - 1) (the n - 1 of sd(), n the rows of the design), s0 the
## weights' sum (the intercept's entry), s1 the variable's sum (its entry
## with the intercept) and s2 its sum of squares (its diagonal entry).
## These are the sums of every row, already in G: no pass over the values.
##
## The variance from these sums cancels: s2 - s1 mean has an absolute
## error of order eps * s2, so that the variance is off by about
## eps * (mean^2 + sd^2) (eps = .Machine$double.eps). The decision of
## xtx_center_means(), mean^2 > sd^2, can then differ from that of exact
## sums only when |mean^2 - sd^2| is of that order, that is when |mean| is
## within a few eps of sd; there both choices are valid, the shift being an
## exact transform of the design (the centered design is better
## conditioned when |mean| > sd, and no worse otherwise). A negative
## variance (rounding, when sd is below sqrt(eps) |mean|) is zero: the
## variable is centered, as it should be.
##
## A variable is a column when a term of the design is that variable alone
## (one column, `assign`). Other numeric variables (in interactions only)
## are not in the list: their mean and spread come from their values. Without
## an intercept column, NULL: no shift is then an exact transform
## (xtx_center_memory() does not center a design without an intercept).
xtx_center_sums <- function(setup, G, n) {
    assign <- setup$assign
    ic <- which(assign == 0L)
    if (length(ic) != 1L || !is.matrix(G) || nrow(G) != length(assign)) return(NULL)
    fac <- setup$factors
    if (!is.matrix(fac) || !ncol(fac)) return(NULL)
    s0 <- G[[ic, ic]]
    out <- list()
    for (t in seq_len(ncol(fac))) {
        v <- which(fac[, t] != 0)
        j <- which(assign == t)
        if (length(v) != 1L || length(j) != 1L) next
        s1 <- G[[ic, j]]
        mu <- s1 / s0
        vr <- (G[[j, j]] - s1 * mu) / s0 * (n / (n - 1))
        out[[rownames(fac)[v]]] <- c(mean = mu, sd = sqrt(max(vr, 0)))
    }
    out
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
    if (is.null(means)) return(NULL)
    tt <- attr(proto_frame, "terms")
    num <- means$num
    shift <- means$shift
    key <- xtx_center_key(shift)
    hit <- xtx_center_cached(cache, shift)
    if (!is.null(hit)) return(hit)
    m <- max(4L * p, 200L)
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
    if (!is.null(tt)) attr(proto, "terms") <- tt
    shifted <- proto
    for (nm in names(shift)) shifted[[nm]] <- proto[[nm]] - shift[[nm]]
    X0 <- tryCatch(as.matrix(build(proto)), error = function(e) NULL)
    X1 <- tryCatch(as.matrix(build(shifted)), error = function(e) NULL)
    if (is.null(X0) || is.null(X1) || ncol(X0) != p || ncol(X1) != p) return(NULL)
    q <- qr(X0)
    if (q$rank < p) return(NULL)
    Tm <- unname(qr.coef(q, X1))
    if (!all(is.finite(Tm)) || max(abs(X0 %*% Tm - X1)) > 1e-8 * max(1, abs(X1))) return(NULL)
    ## (relative to the scale of each column of T: the shift of a product
    ## of variables far from zero, such as x * z with x and z near 1e7,
    ## puts entries near 1e14 and near 1 in T)
    ts <- matrix(pmax(1, apply(abs(Tm), 2L, max)), p, p, byrow = TRUE)
    if (any(abs(diag(Tm) - 1) > 1e-8 * diag(ts)) || any(abs(Tm[lower.tri(Tm)]) > 1e-8 * ts[lower.tri(ts)]))
        return(NULL)
    Tm[lower.tri(Tm)] <- 0
    Tm[abs(Tm) < 1e-10 * ts] <- 0
    diag(Tm) <- 1
    list(shift = shift, T = xtx_center_exact(Tm, shift, proto, build, q, attr(X0, "assign"), tt,
                                             cache = cache, key = key))
}

## The key of a set of shifted variables in the cache of xtx_center_shift(),
## and the centering kept there for `shift` (list(shift, T)), or NULL.
xtx_center_key <- function(shift) paste(sort(names(shift)), collapse = "\r")

xtx_center_cached <- function(cache, shift) {
    hit <- if (!is.null(cache)) cache$center_closed[[xtx_center_key(shift)]]
    if (is.null(hit)) return(NULL)
    list(shift = shift, T = xtx_center_closed(hit$K, shift, hit$vars, hit$assign))
}

## The value of `expr`, with the state of the random number generator as it
## was before.
xtx_keep_seed <- function(expr) {
    genv <- globalenv()
    had <- exists(".Random.seed", envir = genv, inherits = FALSE)
    if (had) seed <- get(".Random.seed", envir = genv, inherits = FALSE)
    on.exit(if (had) assign(".Random.seed", seed, envir = genv)
            else if (exists(".Random.seed", envir = genv, inherits = FALSE))
                rm(".Random.seed", envir = genv))
    expr
}

## T of xtx_center_exact() from its constants K (T at unit shifts), the
## shifted variables of each term (`vars`, the intercept first) and the
## term of each column (`assign`): the product of the shifts of the
## variables a term has and another lacks, computed once per distinct set
## of shifted variables (many terms share one, such as those that
## interact with no shifted variable).
xtx_center_closed <- function(K, shift, vars, assign) {
    keys <- vapply(vars, paste, "", collapse = "\r")
    uk <- unique(keys)
    uv <- vars[match(uk, keys)]
    nu <- length(uv)
    Su <- matrix(1, nu, nu)
    for (j in seq_len(nu)) for (i in seq_len(nu)) Su[i, j] <- prod(shift[setdiff(uv[[j]], uv[[i]])])
    ix <- match(keys, uk)[assign + 1L]
    Tx <- K * Su[ix, ix, drop = FALSE]
    Tx[lower.tri(Tx)] <- 0
    diag(Tx) <- 1
    Tx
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
    if (is.null(assign) || length(assign) != p || !is.matrix(fac) || max(assign) > ncol(fac)) return(Tm)
    unit <- proto
    for (nm in names(shift)) unit[[nm]] <- proto[[nm]] - 1
    X1 <- tryCatch(as.matrix(build(unit)), error = function(e) NULL)
    if (is.null(X1) || ncol(X1) != p) return(Tm)
    K <- unname(qr.coef(q, X1))
    if (!all(is.finite(K))) return(Tm)
    ## the shifted variables of each term (0: the intercept, none), and the
    ## product of the shifts of those a term has and another lacks
    vars <- lapply(c(0L, seq_len(ncol(fac))), function(t) {
        if (t == 0L) character(0) else intersect(rownames(fac)[fac[, t] > 0], names(shift))
    })
    K <- round(K)
    Tx <- xtx_center_closed(K, shift, vars, assign)
    ts <- matrix(pmax(1, apply(abs(Tm), 2L, max)), p, p, byrow = TRUE)
    if (!all(is.finite(Tx)) || any(abs(Tx - Tm) > 1e-6 * ts)) return(Tm)
    if (!is.null(cache) && !is.null(key))
        cache$center_closed[[key]] <- list(K = K, vars = vars, assign = assign)
    Tx
}

## Centering of the numeric variables of an in-memory design (see
## xtx_p_center()), from its terms mt and model frame mf: list(shift, T), with
## the design of the shifted frame X~ = X T and T unit upper triangular, or
## NULL. As xtx_center() does for remote designs: only variables whose mean
## is large compared with their spread, and only when such a T exists
## (checked on prototype rows built, like the shifted design, from the
## frame's columns as stored).
xtx_center_memory <- function(mt, mf, contrasts, sums = NULL, cache = NULL) {
    ## (a developer switch: xtx.fit turns the centering of its fits off with it)
    if (!isTRUE(getOption("xtx.fe_center", TRUE))) return(NULL)
    if (attr(mt, "intercept") == 0L) return(NULL)
    ## the decision and the shift from the sums of a fit's cross-product
    ## (`sums`, xtx_center_sums()) for the variables that are columns,
    ## otherwise from a systematic sample of rows (any
    ## shift is exact; a shift near the mean keeps the sums accurate): 1e5
    ## evenly spaced rows, each position rounded to the nearest row (they
    ## are distinct, their step exceeding one, and none is halfway between
    ## two rows: its fractional part is a multiple of 1 / 99999)
    tv <- xtx_terms_vars(mt)$names
    nr <- nrow(mf)
    attr(mf, "terms") <- mt
    means <- xtx_center_means(mf, if (nr > 1e5) as.integer(seq.int(1, nr, length.out = 1e5) + 0.5),
                              intersect(tv, names(mf)), sums)
    if (is.null(means)) return(NULL)
    ## (a later fit of the set-up: T from the cache, without prototypes)
    hit <- xtx_center_cached(cache, means$shift)
    if (!is.null(hit)) return(hit)
    m0 <- mf[seq_len(min(nrow(mf), 2000L)), , drop = FALSE]
    attr(m0, "terms") <- mt
    p <- tryCatch(ncol(design_matrix(mt, m0, contrasts.arg = contrasts)), error = function(e) NA)
    if (is.na(p) || p > 2000L) return(NULL)
    xtx_center_shift(means, m0, function(fr) design_matrix(mt, fr, contrasts.arg = contrasts), p,
                     cache = cache)
}

## The in-memory design of a model frame of the plan's terms.
xtx_frame_design <- function(D, mf) {
    plan <- D$plan
    d <- design_matrix(plan$terms, mf, contrasts.arg = plan$contrasts)
    if (isTRUE(plan$drop_intercept)) d <- xtx_drop_intercept(d)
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
    cn <- colnames(x)
    if (!is.null(cn)) colnames(R) <- cn[q$pivot]
    xtx_qr_base(structure(list(design = x, R = R, rank = q$rank, pivot = q$pivot, tol = tol, dense = q),
                          class = "xtx_qr"))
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
    if (!is.null(src$compact)) return(src$compact)
    q <- src$q
    D <- q$design
    if (xtx_is_remote(D))
        stop("Base R's QR functions (qr.coef(), qr.qy(), ...) need the rows of the design in order, ",
             "which a remote design does not have; call XtX::qr.coef(), XtX::qr.fitted(), ... ",
             "(they dispatch when XtX is attached).", call. = FALSE)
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
        if (s2 == 0 && alpha >= 0) next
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
    if (k < p && k < n) A[(k + 1L):n, (k + 1L):p] <- 0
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
    if (narg == 2L) return(if (missing(i)) xtx_qr_householder(src)$qr else xtx_qr_householder(src)$qr[i])
    d <- xtx_qr_src_dim(src)
    rows <- if (missing(i)) seq_len(d[1L]) else if (is.character(i)) NULL else seq_len(d[1L])[i]
    m <- if (d[1L] > d[2L] && !is.null(rows) && !anyNA(rows) && all(rows <= d[2L])) {
        R <- src$q$R
        R[rows, , drop = FALSE]
    } else {
        xtx_qr_householder(src)$qr[if (missing(i)) TRUE else i, , drop = FALSE]
    }
    if (missing(j)) m[, , drop = drop] else m[, j, drop = drop]
}

## (an assignment makes a copy: the compact form, as a matrix)
#' @export
`[<-.xtx_qr_compact` <- function(x, i, j, value) {
    m <- xtx_qr_householder(x$src)$qr
    if (nargs() == 3L) {
        if (missing(i)) m[] <- value else m[i] <- value
    } else if (missing(i) && missing(j)) {
        m[, ] <- value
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
    cat(sprintf("<compact QR of a %s x %d design: R from the object; the rest formed when first needed>\n",
                format(d[1L]), d[2L]))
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

#' Pivoted Cholesky factor with limited pivoting
#'
#' `pivoted_chol()` factors a symmetric positive semi-definite matrix `G`
#' (such as `X'X`) with the limited pivoting of [stats::lm()]: columns are
#' taken in order, and a column whose squared residual norm `d` after the
#' columns taken before it is not above `tol * scale[j]` is moved to the
#' end. This is the kernel of [qr()][design_methods] of a design, and of fits
#' with fixed effects.
#'
#' From `G` alone, `d` is accurate only to rounding, so columns near the
#' threshold cannot be judged. With `band`, columns with `lo <= d <= hi`
#' are *suspects*: `recheck(ch, cols)` is called with the current
#' factorization and the suspect columns, and returns their squared
#' residual norms computed from the data. The factorization is repeated
#' until every suspect was judged against the columns actually taken before
#' it.
#'
#' @param G A symmetric numeric matrix.
#' @param scale One positive number per column: the scale of its squared
#'   norm (such as `diag(G)`).
#' @param tol The tolerance, relative to `scale`.
#' @param ties `"keep"`: a column is taken when `d >= tol * scale[j]` (the
#'   rule of `lm()`); `"drop"`: when `d > tol * scale[j]`.
#' @param band `NULL`, or a list with `lo` and `hi`, one value per column:
#'   the range of `d` in which a column is a suspect.
#' @param recheck With `band`, a function of the factorization and the
#'   suspect columns that returns a list with `dres` (their squared residual
#'   norms) and `taken` (which of them pass the rule), or `NULL` to give up.
#' @param lup Columns are tested until this many are taken.
#' @param dres Squared residual norms known in advance (`NA`: not known).
#' @return A list with `R` (the upper triangular factor, columns in pivoted
#'   order), `rank`, `pivot` and `suspects`; `NULL` when `recheck()` gave
#'   up.
#' @examples
#' X <- cbind(1, x = 1:5, x2 = 2 * (1:5), z = c(1, 0, 2, 1, 3))
#' G <- crossprod(X)
#' ch <- pivoted_chol(G, diag(G), 1e-14)
#' ch$rank
#' ch$pivot
#' @noRd
pivoted_chol <- function(G, scale, tol, ties = c("keep", "drop"), band = NULL, recheck = NULL,
                       lup = ncol(G), dres = rep(NA_real_, ncol(G))) {
    ties <- match.arg(ties)
    p <- ncol(G)
    lo <- if (is.null(band)) double(0) else as.double(band$lo)
    hi <- if (is.null(band)) double(0) else as.double(band$hi)
    repeat {
        ch <- .Call(C_xtx_chol_pivot, G, as.double(scale), as.double(tol), ties == "keep", lo, hi,
                    as.integer(lup), as.double(dres))
        names(ch) <- c("R", "rank", "pivot", "suspects")
        new <- ch$suspects[is.na(dres[ch$suspects])]
        if (length(new) == 0L) return(ch)
        v <- recheck(ch, new)
        if (is.null(v)) return(NULL)
        dres[new] <- v$dres
        taken <- new[v$taken]
        if (length(taken) == 0L) return(ch)
        ## a suspect turned out to be independent: every later column,
        ## suspects included, was judged without it
        dres[seq_len(p) > min(taken)] <- NA_real_
    }
}

## Pivoted Cholesky factor of G = X'X with lm()'s rule (pivoted_chol()).
## Columns whose residual norm is too small to judge from G, or whose norm
## in G is zero, are suspects: their residual norms are computed from the
## data (xtx_qr_resid2()). Returns NULL when a column with a zero norm in G is
## not zero in the data (its square underflowed).
xtx_qr_chol <- function(x, G, tol) {
    p <- ncol(G)
    ## columns taken from G alone are clearly above tol
    susp <- max(1e-8, 100 * tol^2)
    dg <- diag(G)
    ## On a wide, full-rank design the limited pivot keeps every column
    ## in order. LAPACK factors it in blocks. Leave a margin above the
    ## recheck band for rounding differences between the factorizations.
    if (p >= 128L && nrow(x) >= p && all(dg > 0)) {
        R <- tryCatch(chol(unname(G)), error = function(e) NULL)
        if (!is.null(R) && all(is.finite(diag(R))) &&
            all(diag(R) > sqrt(2 * susp) * sqrt(dg))) {
            return(list(R = R, rank = p, pivot = seq_len(p), suspects = integer()))
        }
    }
    dres <- rep(NA_real_, p)
    ## A zero norm in G is a zero column unless the column's non-zero
    ## entries can be so small that their squares underflow: when the
    ## design's smallest possible non-zero entry rules that out, zero
    ## columns need no check against the data.
    if (any(dg == 0) && xtx_p_min_nonzero(x)^2 > 1e-300) dres[dg == 0] <- 0
    recheck <- function(ch, new) {
        v <- xtx_qr_resid2(x, G, ch, new)
        if (any(v$nonzero & !(dg[new] > 0))) return(NULL)
        ## the kernel takes a column when dres >= tol^2 * G[j, j], that is,
        ## when its residual norm is at least tol times its norm (as
        ## dqrdc2, a tie with tol keeps the column)
        list(dres = ifelse(v$nonzero, v$ratio^2 * dg[new], 0),
             taken = v$nonzero & v$ratio > 0 & v$ratio >= tol)
    }
    ## (every column with d <= susp * G[j, j], or a zero norm in G, is a
    ## suspect)
    pivoted_chol(G, dg, tol^2, "keep", band = list(lo = rep(-Inf, p), hi = susp * dg), recheck = recheck,
               lup = min(nrow(x), p), dres = dres)
}

## For columns `cols` of x: the norm of the residual after projection on
## the columns taken before each of them, relative to the column's norm,
## both computed from the data (one refinement step) and scaled so that
## neither overflows nor underflows; and whether the column has a non-zero
## entry. In blocks of columns.
xtx_qr_resid2 <- function(x, G, ch, cols) {
    acc <- ch$pivot[seq_len(ch$rank)]
    R <- ch$R
    p <- ncol(G)
    ratio <- numeric(length(cols))
    nonzero <- logical(length(cols))
    for (blk in split(seq_along(cols), (seq_along(cols) - 1L) %/% 32L)) {
        k <- length(blk)
        M <- matrix(0, p, k)
        E <- matrix(0, p, k)
        A <- vector("list", k)
        for (u in seq_len(k)) {
            j <- cols[blk[u]]
            a <- sum(acc < j)
            A[[u]] <- acc[seq_len(a)]
            Ra <- R[seq_len(a), seq_len(a), drop = FALSE]
            cf <- xtx_qr_bs(Ra, xtx_qr_bs(Ra, G[A[[u]], j, drop = FALSE], transpose = TRUE))
            M[j, u] <- 1
            M[A[[u]], u] <- -cf
            E[j, u] <- 1
        }
        res <- xtx_p_mult(x, M)
        h <- crossprod(x, res)
        for (u in seq_len(k)) {
            a <- length(A[[u]])
            Ra <- R[seq_len(a), seq_len(a), drop = FALSE]
            M[A[[u]], u] <- M[A[[u]], u] -
                xtx_qr_bs(Ra, xtx_qr_bs(Ra, h[A[[u]], u, drop = FALSE], transpose = TRUE))
        }
        ## a column's norm is sqrt(G[j, j]), accurate to rounding, unless
        ## G[j, j] is zero (possibly underflow): then it comes from the data
        dz <- diag(G)[cols[blk]] == 0
        nrm <- xtx_p_colnorms(xtx_p_mult(x, cbind(M, E[, dz, drop = FALSE])))
        res_n <- nrm[seq_len(k)]
        col_n <- sqrt(diag(G)[cols[blk]])
        col_n[dz] <- nrm[k + seq_len(sum(dz))]
        nonzero[blk] <- col_n > 0
        ratio[blk] <- ifelse(col_n > 0, res_n / col_n, 0)
    }
    list(ratio = ratio, nonzero = nonzero)
}

#' @export
print.xtx_qr <- function(x, ...) {
    cat(sprintf("<design_qr: %d x %d design, rank %d>\n",
                nrow(x$design), ncol(x$design), x$rank))
    invisible(x)
}

## Base R's dense fallback uses Householder QR directly and does not
## form X'Y. Keep its original response scale for the triangular solve.
xtx_qr_response <- function(qr, y) {
    if (!is.null(qr$dense)) return(xtx_qr_y(y, nrow(qr$design), scale = FALSE))
    xtx_p_y(qr$design, y)
}

## Response as a finite double matrix, retaining the original shape.
xtx_qr_y <- function(y, rows, what = "y", scale = TRUE) {
    vec <- !is.matrix(y)
    Y <- if (vec) matrix(y, ncol = 1L) else y
    if (!is.numeric(Y) && !is.logical(Y))
        stop(sprintf("`%s` must be numeric.", what), call. = FALSE)
    if (nrow(Y) != rows)
        stop(sprintf("`%s` must have %d rows.", what, rows), call. = FALSE)
    ## (in C, without the logical vector of is.finite())
    storage.mode(Y) <- "double"
    split <- scale && !xtx_in_range(Y, 1e-120, 1e120)
    if ((!scale || split) && !xtx_all_finite(Y))
        stop(sprintf("`%s` must be finite.", what), call. = FALSE)
    ## X'Y can overflow or underflow with finite X'X and solution.
    ## Split each response into disjoint bands before scaling by powers
    ## of two, so a large observation never erases a tiny one. All these
    ## operations are linear in Y. Restore the scale in xtx_qr_out().
    bands <- NULL
    if (split) {
        e <- matrix(0, nrow(Y), ncol(Y))
        e[abs(Y) > 1e120] <- 720
        e[abs(Y) < 1e-120 & Y != 0] <- -720
        bands <- which(rbind(colSums(e < 0) > 0,
                             colSums(e == 0 & Y != 0) > 0 | colSums(Y != 0) == 0,
                             colSums(e > 0) > 0), arr.ind = TRUE)
        bands <- list(col = bands[, 2L], exponent = (bands[, 1L] - 2) * 720)
        parts <- matrix(0, nrow(Y), length(bands$col))
        for (j in seq_along(bands$col)) {
            i <- bands$col[j]
            use <- e[, i] == bands$exponent[j]
            parts[use, j] <- Y[use, i] / 2^bands$exponent[j]
        }
        Y <- parts
    }
    list(Y = unname(Y), vec = vec, bands = bands,
         rows = if (vec) names(y) else rownames(y),
         cols = if (vec) NULL else colnames(y))
}

## R11 (the factor of the first `rank` pivoted columns) and triangular
## solves with it, which also work at rank 0.
xtx_qr_R11 <- function(qr) {
    k <- qr$rank
    unname(qr$R[seq_len(k), seq_len(k), drop = FALSE])
}

xtx_qr_bs <- function(R11, rhs, transpose = FALSE) {
    if (nrow(R11) == 0L) return(matrix(0, 0L, ncol(rhs)))
    backsolve(R11, rhs, transpose = transpose)
}

## Solve R11' R11 b = rhs.
xtx_qr_solve <- function(qr, rhs) {
    R11 <- xtx_qr_R11(qr)
    xtx_qr_bs(R11, xtx_qr_bs(R11, rhs, transpose = TRUE))
}

## Coefficients of the full design (zero for aliased columns, original
## column order) from those of the first `rank` pivoted columns.
xtx_qr_full <- function(qr, b, fill = 0) {
    p <- ncol(qr$design)
    out <- matrix(fill, p, ncol(b))
    out[qr$pivot[seq_len(qr$rank)], ] <- b
    out
}

## Least squares coefficients of the first `rank` pivoted columns, with
## iterative refinement on the residuals. Each step costs one product and
## one crossproduct with the design. Refinement stops once the correction
## is at the level of rounding, or stops shrinking (the attainable accuracy
## is reached), and after at most `steps` steps.
xtx_qr_coef <- function(qr, Y, steps = 3L) {
    k <- qr$rank
    D <- qr$design
    keep <- qr$pivot[seq_len(k)]
    if (!is.null(qr$dense))
        return(base::qr.coef(qr$dense, as.matrix(Y))[keep, , drop = FALSE])
    if (!is.null(qr$centered)) {
        ## a remote design with numeric variables shifted (xtx_qr_centered()):
        ## X~'Y on the shifted design, solved with its well-conditioned
        ## factor, and mapped back (beta = T beta~)
        cc <- qr$centered
        op <- options(xtx.remote_compress = FALSE)
        on.exit(options(op))
        ht <- xtx_qr_xty(cc, cc$design, Y)[keep, , drop = FALSE]
        bt <- backsolve(cc$Rt, backsolve(cc$Rt, ht, transpose = TRUE))
        if (is.null(qr$G)) {
            ## in memory: refined from the residuals of the shifted design,
            ## always: its well-conditioned factor does not tell that Y, far
            ## from zero as the columns of X were, loses accuracy in X~'Y
            ## (coefficients measured 5 to 20 times less accurate without
            ## it, against exact sums; one more pass, ~1% of qr() + coef)
            bt <- xtx_qr_refine(cc$design, cc$Rt, keep, bt, Y, steps = steps)
            return(cc$T %*% bt)
        }
        b <- cc$T %*% bt
        ## the moments of the solution, for sums of squares without a pass
        ## over the rows (see `qr.coef()` in ?design_methods)
        attr(b, "moments") <- list(b = bt, h = ht, G = crossprod(cc$Rt))
        return(b)
    }
    h <- xtx_qr_xty(qr, D, Y)
    b <- xtx_qr_solve(qr, h[keep, , drop = FALSE])
    if (k == 0L) return(b)
    ## The normal equations lose about kappa^2 * eps of accuracy, where
    ## kappa is the condition number of X with columns scaled to unit norm
    ## (Cholesky is insensitive to column scaling). When that is already at
    ## the level of rounding, refinement cannot help.
    R11 <- xtx_qr_R11(qr)
    if (xtx_qr_kappa2(R11) > 64) b <- xtx_qr_refine(D, R11, keep, b, Y, qr$G, h, steps)
    if (!is.null(qr$G)) attr(b, "moments") <- list(b = b, h = h[keep, , drop = FALSE], G = qr$G[keep, keep, drop = FALSE])
    b
}

## Iterative refinement of b, the solution of R11'R11 b = X'Y for the
## columns `keep` of the design D (R11 their factor). Stops once the
## correction is at the level of rounding, or stops shrinking. A response
## whose residual or correction is not finite (entries near the largest
## double) keeps its last finite coefficients.
xtx_qr_refine <- function(D, R11, keep, b, Y, G = NULL, h = NULL, steps = 3L) {
    p <- ncol(D)
    full <- function(b) {
        out <- matrix(0, p, ncol(b))
        out[keep, ] <- b
        out
    }
    ## X'(Y - X b): from the data in memory; for a remote design, from the
    ## moments already computed (X'Y - X'X b), which refines the solution
    ## of the normal equations without another pass
    residual <- function(b) {
        if (!is.null(G)) h - G %*% full(b) else xtx_p_crossprod(D, Y - xtx_p_mult(D, full(b)))
    }
    last <- Inf
    for (it in seq_len(steps)) {
        db <- xtx_qr_bs(R11, xtx_qr_bs(R11, residual(b)[keep, , drop = FALSE], transpose = TRUE))
        nb <- b + db
        bad <- colSums(!is.finite(nb)) > 0
        if (all(bad)) break
        db[, bad] <- 0
        nb[, bad] <- b[, bad]
        b <- nb
        size <- max(abs(db)) / max(abs(b), .Machine$double.xmin)
        if (!(size > 64 * .Machine$double.eps) || size > 0.25 * last) break
        last <- size
    }
    b
}

## The result as a vector or a matrix like `y`, with row names `rows` and
## (for a matrix) the column names of `y`.
xtx_qr_out <- function(out, yy, rows = yy$rows) {
    if (!is.null(yy$bands)) {
        bands <- yy$bands
        ans <- matrix(0, nrow(out), max(bands$col))
        for (j in seq_along(bands$col)) {
            i <- bands$col[j]
            ans[, i] <- ans[, i] + out[, j] * 2^bands$exponent[j]
        }
        out <- ans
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
    xtx_p_output(qr$design, stats::setNames(lapply(seq_len(k), function(j) xtx_c_col(cols, j)), nm),
               memory = function(d) xtx_qr_out(unname(as.matrix(d)), yy, rows))
}

## The fitted values of y (a column, one or several).
xtx_qr_fitted <- function(qr, Y) {
    if (!is.null(qr$dense)) return(unname(base::qr.fitted(qr$dense, Y)))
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
    if (!is.null(attr(b, "moments"))) attr(out, "moments") <- attr(b, "moments")
    out
})

#' @rdname design_methods
#' @exportMethod qr.fitted
setMethod("qr.fitted", "xtx_qr", function(qr, y, k = qr$rank) {
    if (!identical(as.integer(k), as.integer(qr$rank)))
        stop("Only `k = qr$rank` is supported for design matrices.", call. = FALSE)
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
    if (!is.null(qr$dense))
        return(xtx_qr_out(base::qr.qty(qr$dense, yy$Y)[seq_len(k), , drop = FALSE], yy,
                        yy$rows[seq_len(k)]))
    out <- xtx_qr_bs(xtx_qr_R11(qr), xtx_p_crossprod(qr$design, yy$Y)[keep, , drop = FALSE],
                   transpose = TRUE)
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
    if (!isFALSE(complete))
        stop("`complete = TRUE` is not supported for design matrices.", call. = FALSE)
    if (!missing(Dvec))
        stop("`Dvec` is not supported for design matrices.", call. = FALSE)
    k <- qr$rank
    if (!is.null(qr$dense)) return(unname(base::qr.Q(qr$dense)[, seq_len(k), drop = FALSE]))
    xtx_qr_result(qr, xtx_p_mult(qr$design, xtx_qr_full(qr, xtx_qr_bs(xtx_qr_R11(qr), diag(1, k)))), ".Q",
                list(vec = FALSE, cols = NULL), NULL)
})

#' @rdname design_methods
#' @method solve xtx_qr
#' @export
solve.xtx_qr <- function(a, b, ...) {
    n <- nrow(a$design)
    p <- ncol(a$design)
    if (a$rank != min(n, p)) stop("singular matrix 'a' in solve", call. = FALSE)
    if (missing(b)) {
        if (n != p) stop("only square matrices can be inverted", call. = FALSE)
        b <- diag(1, n)
    }
    ## as solve.qr(): coefficients outside the basis are zero, so that the
    ## result solves the system
    res <- qr.coef(a, b)
    res[is.na(res)] <- 0
    res
}
