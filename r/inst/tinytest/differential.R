## Randomized differential tests (xtx#71m3): every representation of a design
## against a dense reference computed with base R.
##
## Each seed draws a data set and a formula (integer, logical and double
## variables, factors with an unused level, a single-level factor, missing
## values, magnitudes from 1e-150 to 1e150, repeated rows, rank deficiency,
## transformations and interactions), then compares the products of each
## representation (structured, dense, scaled rows, row subset, column subset,
## combination D1 - D0, remote plain, compressed, scaled and filtered) with
## base R on model.matrix(). The fast tier runs a few seeds, XTX_TESTS=full
## many more.
##
## Tolerances. A product is a sum; its rounding error is bounded by a multiple
## of eps times the same sum of absolute values (the condition number of a sum
## is sum|t| / |sum t|). Each entry is held to TOL * ref_abs, where ref_abs is
## the product of the absolute values (|X|'|W||X| for X'WX, ...), and
## TOL = 64 (n + p) eps. For a combination the bound uses |X1| + |X0|, the
## entries that are added. Least squares fits are compared on fitted values
## (unique also when the design is rank deficient), with a bound proportional
## to the condition number of the column-equilibrated design. NA, NaN and
## +-Inf must be where the dense products have them.
##
## On a failure the message gives the seed, the representation, the operation
## and the case reduced to a few rows.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

## reference products by the plain loops of R (BLAS may skip the zeros of an
## operand: 0 * Inf must give NaN, as in the dense matrix)
op_matprod <- options(matprod = "internal")
EPS <- .Machine$double.eps
fast_seeds <- 1:25
full_seeds <- 26:250
seeds <- if (full_tests) c(fast_seeds, full_seeds) else fast_seeds
remote_seeds <- if (full_tests) 1:70 else 1:8
## test_differential_<k>.R sets `shard` (1..4) and sources this file: each runs
## a quarter of the seeds, so that parallel runs (ncpu) share the work
if (!exists("shard")) {
    shard <- NA_integer_
}
in_shard <- function(s) if (is.na(shard)) s else s[(s - 1L) %% 4L == shard - 1L]
seeds <- in_shard(seeds)
remote_seeds <- in_shard(remote_seeds)

## TRUE, or a message
close_to <- function(got, ref, ref_abs, tol, what) {
    got <- unname(as.matrix(got) + 0)
    ref <- unname(as.matrix(ref) + 0)
    ref_abs <- unname(as.matrix(ref_abs) + 0)
    if (!identical(dim(got), dim(ref))) {
        return(sprintf(
            "%s: dimensions %s != %s",
            what,
            paste(dim(got), collapse = "x"),
            paste(dim(ref), collapse = "x")
        ))
    }
    for (f in list(is.na, function(a) a == Inf, function(a) a == -Inf)) {
        a <- f(got) %in% TRUE
        b <- f(ref) %in% TRUE
        if (any(a != b)) {
            return(sprintf("%s: NA/Inf pattern differs at %s", what, paste(head(which(a != b), 3), collapse = ",")))
        }
    }
    ok <- is.finite(ref)
    err <- abs(got[ok] - ref[ok])
    bound <- tol * ref_abs[ok] + 1e-300
    if (length(err) && !all(err <= bound)) {
        k <- which.max(err / bound)
        return(sprintf(
            "%s: error %.3g > bound %.3g (got %.17g, reference %.17g)",
            what,
            err[k],
            bound[k],
            got[ok][k],
            ref[ok][k]
        ))
    }
    TRUE
}

## ---------------------------------------------------------------------------
## Random cases
## ---------------------------------------------------------------------------

make_case <- function(seed, remote = FALSE) {
    set.seed(seed)
    n <- sample(40:(if (remote) 160 else 100), 1)
    m <- if (runif(1) < 0.4) sample(4:n, 1) else n # few distinct rows: repeated rows
    kind <- sample(c("integer", "logical", "double"), 1)
    mag <- sample(c(1, 1, 1, 1e-150, 1e150, 1e8), 1)
    mag_rows <- runif(1) < 0.5
    x <- round(rnorm(m), 3)
    if (mag != 1) {
        if (mag_rows) {
            i <- sample(m, max(1, m %/% 10))
            x[i] <- x[i] * mag
        } else {
            x <- x * mag
        }
    }
    k <- switch(kind, integer = sample(-100:100, m, TRUE), logical = runif(m) < 0.5, double = round(rnorm(m) * 10, 2))
    d <- data.frame(
        y = rnorm(m),
        x = x,
        z = round(runif(m, 0.5, 3), 3),
        k = k,
        f = factor(sample(c("a", "b", "c"), m, TRUE), levels = c("a", "b", "c", "d")), # "d" unused
        g = sample(c("u", "v", "w"), m, TRUE),
        h = factor(rep("one", m)),
        w = runif(m, 0, 2),
        gb = sample(0:2, m, TRUE),
        stringsAsFactors = FALSE
    )
    d$x2 <- 2 * d$x
    d$w[runif(m) < 0.15] <- 0
    if (m < n) {
        d <- d[sample(m, n, TRUE), ]
    }
    rownames(d) <- NULL
    d$id <- seq_len(n)
    pool <- if (remote) {
        c("x", "f", "k", "f:x", "k:x", "log(z)", "I(x^2)", "f:g", "x:z", "x2", "g", "abs(x)", "sqrt(z)", "f * log(z)")
    } else {
        c(
            "x",
            "f",
            "k",
            "f:x",
            "f:k",
            "k:x",
            "log(z)",
            "I(x^2)",
            "f:g",
            "x:z",
            "x2",
            "g",
            "poly(z, 2)",
            "f * log(z)",
            "abs(x)"
        )
    }
    if (mag >= 1e8) {
        pool <- setdiff(pool, "I(x^2)")
    }
    terms <- sample(pool, sample(1:4, 1))
    if (mag >= 1e8 && "x2" %in% terms && any(grepl("x", setdiff(terms, "x2")))) {
        terms <- setdiff(terms, "x2")
    }
    if (!length(terms)) {
        terms <- "x"
    }
    rhs <- paste(terms, collapse = " + ")
    if (runif(1) < 0.2) {
        rhs <- paste("0 +", rhs)
    }
    na <- "na.omit"
    if (!remote && runif(1) < 0.4) {
        miss <- runif(n) < 0.08
        if (runif(1) < 0.5) {
            na <- "na.pass" # NA, NaN and Inf stay in the matrix
            d$x[miss] <- sample(c(NA, NaN), sum(miss), TRUE)
            d$x[runif(n) < 0.03] <- Inf
            d$x2 <- 2 * d$x
        } else {
            d$x[miss] <- NA
            d$f[runif(n) < 0.05] <- NA
        }
    } else if (remote && runif(1) < 0.4) {
        d$x[runif(n) < 0.08] <- NA
        d$g[runif(n) < 0.05] <- NA
    }
    list(
        seed = seed,
        remote = remote,
        data = d,
        formula = as.formula(paste("y ~", rhs)),
        na = na,
        nan_weights = runif(1) < 0.15,
        info = sprintf("k %s, magnitude %g%s, %d distinct rows", kind, mag, if (mag_rows) " (rows)" else "", m)
    )
}

describe <- function(case, data = case$data) {
    sprintf(
        "seed %d (%s): %s, na.action = %s, %s\ndata = %s",
        case$seed,
        if (case$remote) "remote" else "memory",
        deparse(case$formula),
        case$na,
        case$info,
        paste(deparse(data), collapse = "")
    )
}

## the dense reference: model.matrix() of the model frame
reference <- function(fo, data, na) {
    mf <- stats::model.frame(fo, data, na.action = get(na))
    X <- stats::model.matrix(fo, mf)
    attr(X, "assign") <- NULL
    attr(X, "contrasts") <- NULL
    list(X = X, rows = as.integer(rownames(mf)))
}

## the stream of draws of representation j (one per representation, so that a
## reduced case keeps the draws of the others)
stream <- function(case, j) set.seed(case$seed * 1000 + j)

## ---------------------------------------------------------------------------
## In-memory representations: list(object, dense reference, |entries|)
## ---------------------------------------------------------------------------

representations <- function(case, data) {
    fo <- case$formula
    ## (from a formula, missing values follow options("na.action"), as in model.frame(); `na.action` is
    ## for new data)
    op <- options(na.action = case$na)
    on.exit(options(op))
    D <- suppressWarnings(design_matrix(fo, data))
    ref <- suppressWarnings(reference(fo, data, case$na))
    X <- ref$X
    if (!identical(colnames(D), colnames(X))) {
        stop("column names differ from model.matrix()")
    }
    n <- nrow(X)
    p <- ncol(X)
    out <- list(structured = list(D, X, abs(X)), dense = list(design_matrix(unname(X) + 0), X, abs(X)))
    stream(case, 1)
    s <- round(rnorm(n), 2)
    s[runif(n) < 0.1] <- 0
    Xs <- s * X
    out$scaled <- list(s * D, Xs, abs(Xs))
    stream(case, 2)
    rows <- sample(n, max(1, n - 3), TRUE)
    out$rows <- list(D[rows, ], X[rows, , drop = FALSE], abs(X[rows, , drop = FALSE]))
    out$scaled_rows <- list((s * D)[rows, ], Xs[rows, , drop = FALSE], abs(Xs[rows, , drop = FALSE]))
    if (p) {
        stream(case, 3)
        cols <- sample(p, sample(seq_len(p + 1), 1), TRUE)
        out$cols <- list(D[, cols], X[, cols, drop = FALSE], abs(X[, cols, drop = FALSE]))
    }
    ## D1 - D0: x shifted, f set to its first level where present (the same rows are kept)
    d1 <- transform(data, x = x + 1, z = z * 1.5)
    d0 <- data
    d0$f[!is.na(d0$f)] <- "a"
    J <- tryCatch(
        suppressWarnings(
            design_matrix(D, d1, na.action = get(case$na)) -
                design_matrix(D, d0, na.action = get(case$na))
        ),
        error = function(e) NULL
    )
    if (!is.null(J)) {
        ## the reference of new data: model.frame() with the terms and levels of the design's frame
        mf <- stats::model.frame(fo, data, na.action = get(case$na))
        newX <- function(nd) {
            tt <- stats::delete.response(stats::terms(mf))
            mf2 <- stats::model.frame(tt, nd, na.action = get(case$na), xlev = stats::.getXlevels(stats::terms(mf), mf))
            X <- stats::model.matrix(tt, mf2)
            attr(X, "assign") <- NULL
            attr(X, "contrasts") <- NULL
            X
        }
        X1 <- suppressWarnings(newX(d1))
        X0 <- suppressWarnings(newX(d0))
        if (identical(dim(X1), dim(X)) && identical(dim(X0), dim(X))) {
            out$combination <- list(J, X1 - X0, abs(X1) + abs(X0))
            stream(case, 4)
            s1 <- round(runif(n, 0.5, 2), 2)
            Js <- design_matrix(D, d1, na.action = get(case$na))
            Js <- s1 * Js - design_matrix(D, d0, na.action = get(case$na))
            out$combination_scaled <- list(Js, s1 * X1 - X0, abs(s1 * X1) + abs(X0))
        }
    }
    out
}

## ---------------------------------------------------------------------------
## Operations: each returns TRUE or a message
## ---------------------------------------------------------------------------

operations <- function(case, obj, X, A) {
    n <- nrow(X)
    p <- ncol(X)
    tol <- 64 * (n + p + 1) * EPS
    stream(case, 2001) # draws of size p: kept by a reduced case
    b <- round(rnorm(p), 3)
    B <- matrix(round(rnorm(2 * p), 3), p, 2)
    V <- matrix(round(rnorm(p * p) / max(p, 1), 3), p, p)
    V <- tcrossprod(V) / max(p, 1)
    stream(case, 2000)
    y <- round(rnorm(n), 3)
    Y <- matrix(round(rnorm(2 * n), 3), n, 2)
    w <- round(runif(n, 0, 2), 3)
    w[runif(n) < 0.15] <- 0
    if (case$nan_weights && n) {
        w[sample(n, 1)] <- NA
    }
    aw <- abs(w)
    by <- sample(0:2, n, TRUE)
    stream(case, 2002) # (gram_diagonal(), bilinear_diagonal())
    sw <- round(rnorm(n), 3)
    s2 <- round(rnorm(n), 2)
    s2[runif(n) < 0.1] <- 0
    Vn <- matrix(round(rnorm(p * p) / max(p, 1), 3), p, p) # (not symmetric)
    Vr <- matrix(round(rnorm(2 * p), 3), p, 2)
    Z <- matrix(round(rnorm(2 * n), 3), n, 2)
    all_true <- function(...) {
        for (r in list(...)) {
            if (!isTRUE(r)) return(r)
        }
        TRUE
    }
    ## crossprod(x, y, weights = w) is the computation of crossprod(x, w * y), to the bit, except for a
    ## combination of two designs, whose weights go to its symmetric product (xtx#7t62)
    as_route <- function(got, route, obj, what) {
        if (length(XtX:::xtx_terms(XtX:::xtx_unsub(obj))) == 2L || strict_identical(got, route)) {
            TRUE
        } else {
            sprintf("%s: not the bits of the route", what)
        }
    }
    list(
        matmul = function() {
            all_true(
                close_to(obj %*% b, X %*% b, A %*% abs(b), tol, "D %*% b"),
                close_to(obj %*% B, X %*% B, A %*% abs(B), tol, "D %*% B")
            )
        },
        tmatmul = function() {
            all_true(
                close_to(crossprod(obj, y), crossprod(X, y), crossprod(A, abs(y)), tol, "crossprod(D, y)"),
                close_to(crossprod(obj, Y), crossprod(X, Y), crossprod(A, abs(Y)), tol, "crossprod(D, Y)")
            )
        },
        crossprod = function() {
            all_true(
                close_to(crossprod(obj), crossprod(X), crossprod(A), tol, "crossprod(D)"),
                close_to(
                    crossprod(obj, w * obj),
                    crossprod(X, w * X),
                    crossprod(A, aw * A),
                    tol,
                    "crossprod(D, w * D)"
                ),
                close_to(
                    crossprod(obj, weights = w),
                    crossprod(X, w * X),
                    crossprod(A, aw * A),
                    tol,
                    "crossprod(D, weights = w)"
                ),
                as_route(crossprod(obj, weights = w), crossprod(obj, w * obj), obj, "crossprod(D, weights = w)")
            )
        },
        sums = function() {
            all_true(
                close_to(colSums(obj), colSums(X), colSums(A), tol, "colSums"),
                close_to(rowSums(obj), rowSums(X), rowSums(A), tol, "rowSums"),
                close_to(colSums(w * obj), crossprod(X, w), crossprod(A, aw), tol, "colSums(w * D)"),
                if (n) close_to(colMeans(obj), colMeans(X), colMeans(A), tol, "colMeans") else TRUE
            )
        },
        gram_blocks = function() {
            ## blocks X[, I]' W X[, J] (xtx#3d4a): through crossprod() (its
            ## dispatch) and through the selected-columns kernel itself, and
            ## the blocks of the groups of `by` (xtx#qxxc)
            if (!p) {
                return(TRUE)
            }
            stream(case, 2002)
            I <- sample(p, sample(seq_len(p + 1), 1), TRUE)
            J <- sample(p, sample(seq_len(p + 1), 1), TRUE)
            sel <- function(a, b, ...) {
                o1 <- obj[, a]
                o2 <- if (is.null(b)) o1 else obj[, b]
                P <- XtX:::xtx_unsub(o1)
                XtX:::xtx_gram_sel(
                    P,
                    NULL,
                    XtX:::xtx_sub_cols(o1) %||% seq_len(ncol(P)),
                    XtX:::xtx_sub_cols(o2) %||% seq_len(ncol(P)),
                    ...
                )
            }
            XI <- X[, I, drop = FALSE]
            XJ <- X[, J, drop = FALSE]
            AI <- A[, I, drop = FALSE]
            AJ <- A[, J, drop = FALSE]
            G <- crossprod(obj, w * obj, by = by)
            Gk <- if (n) crossprod(obj[, I], obj[, J], weights = w, by = by, groups = 1L)
            lv <- sort(unique(by))
            Gr <- array(0, c(p, p, length(lv)))
            Ga <- Gr
            for (k in seq_along(lv)) {
                r <- by == lv[k]
                Gr[,, k] <- crossprod(X[r, , drop = FALSE], w[r] * X[r, , drop = FALSE])
                Ga[,, k] <- crossprod(A[r, , drop = FALSE], aw[r] * A[r, , drop = FALSE])
            }
            all_true(
                close_to(crossprod(obj[, I]), crossprod(XI), crossprod(AI), tol, "crossprod(D[, I])"),
                close_to(
                    crossprod(obj[, I], obj[, J]),
                    crossprod(XI, XJ),
                    crossprod(AI, AJ),
                    tol,
                    "crossprod(D[, I], D[, J])"
                ),
                close_to(
                    crossprod(obj[, I], w * obj[, J]),
                    crossprod(XI, w * XJ),
                    crossprod(AI, aw * AJ),
                    tol,
                    "crossprod(D[, I], w * D[, J])"
                ),
                close_to(
                    crossprod(obj[, I], obj[, J], weights = w),
                    crossprod(XI, w * XJ),
                    crossprod(AI, aw * AJ),
                    tol,
                    "crossprod(D[, I], D[, J], weights = w)"
                ),
                as_route(
                    crossprod(obj[, I], obj[, J], weights = w),
                    crossprod(obj[, I], w * obj[, J]),
                    obj,
                    "crossprod(D[, I], D[, J], weights = w)"
                ),
                close_to(
                    matrix(crossprod(obj, weights = w, by = by), p),
                    matrix(Gr, p),
                    matrix(Ga, p),
                    tol,
                    "crossprod(D, weights = w, by)"
                ),
                as_route(crossprod(obj, weights = w, by = by), G, obj, "crossprod(D, weights = w, by)"),
                if (n) {
                    close_to(
                        matrix(Gk, length(I)),
                        crossprod(XI[by == lv[1L], , drop = FALSE], (w * XJ)[by == lv[1L], , drop = FALSE]),
                        crossprod(AI[by == lv[1L], , drop = FALSE], (aw * AJ)[by == lv[1L], , drop = FALSE]),
                        tol,
                        "crossprod(D[, I], D[, J], weights = w, by, groups)"
                    )
                } else {
                    TRUE
                },
                close_to(sel(I, NULL), crossprod(XI), crossprod(AI), tol, "gram_sel(I)"),
                close_to(sel(I, J), crossprod(XI, XJ), crossprod(AI, AJ), tol, "gram_sel(I, J)"),
                close_to(matrix(G, p), matrix(Gr, p), matrix(Ga, p), tol, "crossprod(D, w * D, by)"),
                close_to(
                    matrix(crossprod(obj[, I], obj[, J], by = by, groups = rev(seq_along(lv))), length(I)),
                    matrix(
                        vapply(
                            rev(lv),
                            function(k) crossprod(XI[by == k, , drop = FALSE], XJ[by == k, , drop = FALSE]),
                            numeric(length(I) * length(J))
                        ),
                        length(I)
                    ),
                    matrix(
                        vapply(
                            rev(lv),
                            function(k) crossprod(AI[by == k, , drop = FALSE], AJ[by == k, , drop = FALSE]),
                            numeric(length(I) * length(J))
                        ),
                        length(I)
                    ),
                    tol,
                    "crossprod(D[, I], D[, J], by, groups)"
                )
            )
        },
        quad = function() {
            close_to(
                quadratic_diagonal(obj, V),
                rowSums((X %*% V) * X),
                rowSums((A %*% abs(V)) * A),
                4 * tol,
                "quadratic_diagonal"
            )
        },
        gram_diag = function() {
            all_true(
                close_to(gram_diagonal(obj), colSums(X * X), colSums(A * A), tol, "gram_diagonal(D)"),
                close_to(
                    gram_diagonal(obj, w),
                    colSums(X * (w * X)),
                    colSums(A * (aw * A)),
                    tol,
                    "gram_diagonal(D, w)"
                ),
                close_to(
                    gram_diagonal(obj, sw),
                    colSums(X * (sw * X)),
                    colSums(A * (abs(sw) * A)),
                    tol,
                    "gram_diagonal(D, signed w)"
                )
            )
        },
        bilinear = function() {
            all_true(
                close_to(
                    bilinear_diagonal(obj, Vn, s2 * obj),
                    rowSums((X %*% Vn) * (s2 * X)),
                    rowSums((A %*% abs(Vn)) * (abs(s2) * A)),
                    4 * tol,
                    "bilinear_diagonal(D, V, s * D)"
                ),
                close_to(
                    bilinear_diagonal(obj, Vr, Z),
                    rowSums((X %*% Vr) * Z),
                    rowSums((A %*% abs(Vr)) * abs(Z)),
                    4 * tol,
                    "bilinear_diagonal(D, V, Z)"
                ),
                close_to(
                    bilinear_diagonal(Z, t(Vr), obj),
                    rowSums((Z %*% t(Vr)) * X),
                    rowSums((abs(Z) %*% t(abs(Vr))) * A),
                    4 * tol,
                    "bilinear_diagonal(Z, V, D)"
                )
            )
        },
        statistic = function() {
            S <- rowsum(w * X, by)
            Sa <- rowsum(aw * A, by)
            tot <- drop(rowsum(w, by))
            all_true(
                close_to(design_statistic(obj, "sum", by = by, weights = w), S, Sa, tol, "design_statistic(sum, by)"),
                close_to(
                    design_statistic(obj, "mean", by = by, weights = w),
                    S / tot,
                    Sa / abs(tot),
                    4 * tol,
                    "design_statistic(mean, by)"
                )
            )
        },
        moments = function() {
            mo <- XtX:::xtx_augmented_gram(obj, y, weights = w)
            r <- all_true(
                close_to(mo$xtx, crossprod(X, w * X), crossprod(A, aw * A), tol, "moments xtx"),
                close_to(mo$xty, crossprod(X, w * y), crossprod(A, abs(w * y)), tol, "moments xty"),
                close_to(mo$yty, sum(w * y * y), sum(aw * y * y), tol, "moments yty")
            )
            if (isTRUE(r) && all(is.finite(w)) && sum(w) > 0) {
                yb <- sum(w * y) / sum(w)
                r <- close_to(mo$tss, sum(w * (y - yb)^2), sum(aw * y * y), 4 * tol, "moments tss")
            }
            r
        },
        finite = function() {
            if (identical(design_finite(obj), all(is.finite(X)))) TRUE else "design_finite"
        },
        dense = function() {
            bare <- function(a) {
                a <- as.matrix(a) + 0
                attributes(a) <- list(dim = dim(a))
                a
            }
            if (!identical(bare(as.matrix(obj)), bare(X))) {
                return("as.matrix(D) != model.matrix()")
            }
            if (!identical(bare(as(obj, "CsparseMatrix")), bare(X))) {
                return("as(D, \"CsparseMatrix\") != model.matrix()")
            }
            TRUE
        },
        qr = function() {
            if (!(n > p && p > 0 && all(is.finite(X)))) {
                return(TRUE)
            }
            sc <- sqrt(colSums(X * X))
            if (any(sc == 0) || any(sc > 1e150) || any(sc < 1e-150)) {
                return(TRUE)
            }
            Xe <- sweep(X, 2, sc, "/")
            sv <- svd(Xe, 0, 0)$d
            keep <- sv > sv[1] * 1e-9
            kappa <- sv[1] / min(sv[keep])
            if (kappa > 1e7) {
                return(TRUE)
            }
            q <- qr(obj)
            qm <- qr(Xe)
            if (q$rank != sum(keep)) {
                return(sprintf("qr rank %d != %d", q$rank, sum(keep)))
            }
            err <- max(abs(qr.fitted(q, y) - qr.fitted(qm, y)))
            bound <- 1e3 * kappa * EPS * max(sqrt(sum(y^2)), 1)
            if (err > bound) sprintf("qr fitted: error %.3g > %.3g (kappa %.3g)", err, bound, kappa) else TRUE
        }
    )
}

## cells known to fail (each has a minimal test, "known bug", below)
known <- function(rep, op, X) {
    FALSE
}

run_one <- function(case, data, rep, op) {
    reps <- representations(case, data)
    if (is.null(reps[[rep]])) {
        return(TRUE)
    }
    r <- reps[[rep]]
    operations(case, r[[1]], r[[2]], r[[3]])[[op]]()
}

## drop chunks of rows while fails(data) stays TRUE (a light ddmin)
reduce_rows <- function(fails, data, budget = 150) {
    chunk <- max(1, nrow(data) %/% 2)
    while (chunk >= 1 && budget > 0) {
        i <- 1
        shrunk <- FALSE
        while (i <= nrow(data) && budget > 0) {
            cand <- data[-(i:min(nrow(data), i + chunk - 1)), , drop = FALSE]
            rownames(cand) <- NULL
            budget <- budget - 1
            if (nrow(cand) && fails(cand)) {
                data <- cand
                shrunk <- TRUE
            } else {
                i <- i + chunk
            }
        }
        if (!shrunk) chunk <- chunk %/% 2
    }
    data
}

safely <- function(f) tryCatch(suppressWarnings(f()), error = function(e) paste("error:", conditionMessage(e)))

check_case <- function(case) {
    reps <- representations(case, case$data)
    fails <- character()
    for (rep in names(reps)) {
        r <- reps[[rep]]
        ops <- operations(case, r[[1]], r[[2]], r[[3]])
        for (op in names(ops)) {
            if (known(rep, op, r[[2]])) {
                next
            }
            res <- safely(ops[[op]])
            if (!isTRUE(res)) {
                ## (the same failure: the same message up to its first colon, not an error of the reduced data)
                what <- sub(":.*", "", res)
                small <- reduce_rows(
                    function(d) {
                        r <- safely(function() run_one(case, d, rep, op))
                        !isTRUE(r) && identical(sub(":.*", "", r), what)
                    },
                    case$data
                )
                fails <- c(fails, sprintf("[%s / %s] %s\n  reduced: %s", rep, op, res, describe(case, small)))
            }
        }
    }
    fails
}

for (seed in seeds) {
    case <- make_case(seed)
    fails <- check_case(case)
    expect_true(!length(fails), info = paste(c(describe(case, case$data[0, ]), head(fails, 4)), collapse = "\n"))
}

## Bugs found by the loop above, fixed (a new one: pin it here with an
## expectation that states the bug, and skip its cell in known()).
## (in the first shard only)
if (is.na(shard) || shard == 1L) {
    local({
        op <- options(na.action = "na.pass")
        on.exit(options(op))
        D <- design_matrix(~x, data.frame(x = c(Inf, 1)))
        ## (fixed, 0ehq) quadratic_diagonal() of a column subset padded V with
        ## zeros, and 0 * Inf gave NaN where the dense matrix has Inf (seed 61)
        expect_identical(quadratic_diagonal(D[, 2], diag(1)), c(Inf, 1))
        ## (fixed, w5pj) a repeated column was summed before the product: Inf *
        ## (1 - 0.5) was Inf where the dense matrix has Inf - Inf = NaN (seeds 33,
        ## 61, 78)
        expect_identical(drop(D[, c(2, 2)] %*% c(1, -0.5)), c(NaN, 0.5))
        ## entries beyond 1e100: summing the coefficients (or the entries of V)
        ## would hide an overflow. (Inf - Inf is NaN; a BLAS built with fused
        ## multiply-adds, as R's on arm64 macOS, gives Inf: either way not 0)
        D <- design_matrix(~x, data.frame(x = c(1e300, 1)))
        xb <- drop(D[, c(2, 2)] %*% c(1e10, -1e10))
        expect_true(!is.finite(xb[1L]) && identical(xb[2L], 0))
        expect_identical(quadratic_diagonal(D[, c(2, 2)], matrix(c(1, 0, 0, -1), 2)), c(NaN, 0))
    })
}

## a factor with a single level: model.matrix() and design_matrix() both refuse it
if (is.na(shard) || shard == 1L) {
    d1 <- data.frame(x = 1:4, h = factor(rep("one", 4)))
    msg <- tryCatch(model.matrix(~ x + h, d1), error = conditionMessage)
    expect_error(design_matrix(~ x + h, d1), msg, fixed = TRUE)
}

## ---------------------------------------------------------------------------
## Remote designs (DuckDB): plain, compressed, scaled, filtered
## ---------------------------------------------------------------------------

if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- test_con()
    ## the queries an expression sends
    queries <- function(expr) {
        op <- options(xtx.remote_debug = TRUE)
        on.exit(options(op))
        q <- character()
        v <- withCallingHandlers(expr, message = function(m) {
            q <<- c(q, conditionMessage(m))
            invokeRestart("muffleMessage")
        })
        list(value = v, sql = q)
    }
    by_id <- function(col, ids, name) {
        fr <- as.data.frame(col, keep = "id")
        fr[[name]][match(ids, fr$id)]
    }
    remote_ops <- function(case, mode, obj, X, rr) {
        n <- nrow(X)
        p <- ncol(X)
        A <- abs(X)
        tol <- 64 * (n + p + 1) * EPS
        w <- rr$w
        y <- rr$y
        aw <- abs(w)
        b <- seq(-1, 1, length.out = p)
        V <- diag(0.5, p) + 0.1
        Vn <- V + outer(seq_len(p), seq_len(p), function(i, j) 0.05 * (i - j)) # (not symmetric)
        r <- list(
            close_to(crossprod(obj), crossprod(X), crossprod(A), tol, "crossprod(D)"),
            close_to(crossprod(obj, "w" * obj), crossprod(X, w * X), crossprod(A, aw * A), tol, "crossprod(D, w * D)"),
            close_to(
                crossprod(obj, weights = "w"),
                crossprod(X, w * X),
                crossprod(A, aw * A),
                tol,
                "crossprod(D, weights = w)"
            ),
            close_to(
                crossprod(obj, weights = with(obj, w)),
                crossprod(X, w * X),
                crossprod(A, aw * A),
                tol,
                "crossprod(D, weights = column)"
            ),
            close_to(crossprod(obj, "y"), crossprod(X, y), crossprod(A, abs(y)), tol, "crossprod(D, y)"),
            close_to(colSums(obj), colSums(X), colSums(A), tol, "colSums"),
            close_to(colSums("w" * obj), crossprod(X, w), crossprod(A, aw), tol, "colSums(w * D)"),
            if (n) close_to(colMeans(obj), colMeans(X), colMeans(A), tol, "colMeans") else TRUE,
            if (n) close_to(by_id(obj %*% b, rr$id, ".fitted"), X %*% b, A %*% abs(b), tol, "D %*% b") else TRUE,
            if (n) {
                close_to(
                    by_id(quadratic_diagonal(obj, V), rr$id, ".quad"),
                    rowSums((X %*% V) * X),
                    rowSums((A %*% abs(V)) * A),
                    4 * tol,
                    "quadratic_diagonal"
                )
            } else {
                TRUE
            },
            close_to(
                design_statistic(obj, "sum", by = "gb", weights = "w"),
                rowsum(w * X, rr$gb),
                rowsum(aw * A, rr$gb),
                tol,
                "design_statistic(sum, by)"
            ),
            close_to(gram_diagonal(obj), colSums(X * X), colSums(A * A), tol, "gram_diagonal(D)"),
            close_to(gram_diagonal(obj, "w"), colSums(X * (w * X)), colSums(A * (aw * A)), tol, "gram_diagonal(D, w)"),
            if (n) {
                close_to(
                    by_id(bilinear_diagonal(obj, Vn, "z" * obj), rr$id, ".bilinear"),
                    rowSums((X %*% Vn) * (rr$z * X)),
                    rowSums((A %*% abs(Vn)) * (rr$z * A)),
                    4 * tol,
                    "bilinear_diagonal(D, V, z * D)"
                )
            } else {
                TRUE
            }
        )
        if (mode != "scaled") {
            mo <- XtX:::xtx_augmented_gram(obj, with(obj, y), weights = with(obj, w)) # (a remote design takes columns, not names)
            r <- c(
                r,
                list(
                    close_to(mo$xtx, crossprod(X, w * X), crossprod(A, aw * A), tol, "moments xtx"),
                    close_to(mo$xty, crossprod(X, w * y), crossprod(A, abs(w * y)), tol, "moments xty")
                )
            )
        }
        ## least squares, as in memory (fitted values, by id)
        if (n > p && p > 0 && all(is.finite(X))) {
            sc <- sqrt(colSums(X * X))
            if (all(sc > 1e-150 & sc < 1e150)) {
                Xe <- sweep(X, 2, sc, "/")
                sv <- svd(Xe, 0, 0)$d
                keep <- sv > sv[1] * 1e-9
                kappa <- sv[1] / min(sv[keep])
                if (kappa < 1e7) {
                    q <- qr(obj)
                    fit <- by_id(qr.fitted(q, "y"), rr$id, ".fitted")
                    err <- max(abs(fit - qr.fitted(qr(Xe), y)))
                    bound <- 1e3 * kappa * EPS * max(sqrt(sum(y^2)), 1)
                    r <- c(
                        r,
                        list(
                            if (q$rank != sum(keep)) {
                                sprintf("qr rank %d != %d", q$rank, sum(keep))
                            } else if (!(err <= bound)) {
                                sprintf("qr fitted: error %.3g > %.3g", err, bound)
                            } else {
                                TRUE
                            }
                        )
                    )
                }
            }
        }
        for (x in r) {
            if (!isTRUE(x)) return(x)
        }
        TRUE
    }
    for (seed in remote_seeds) {
        case <- make_case(seed, remote = TRUE)
        d <- case$data
        DBI::dbWriteTable(con, "d", d, overwrite = TRUE)
        if (case$nan_weights) {
            DBI::dbExecute(con, "UPDATE d SET w = NULL WHERE id = 1")
        }
        df <- DBI::dbReadTable(con, "d")
        df <- df[order(df$id), ]
        rownames(df) <- NULL
        df$f <- factor(df$f, levels = levels(d$f)) # (the level "d" unused, as in memory)
        ref <- suppressWarnings(reference(case$formula, df, "na.omit"))
        rr0 <- df[ref$rows, ]
        fails <- character()
        for (mode in c("plain", "compressed", "scaled", "filtered")) {
            op <- options(xtx.remote_compress = mode == "compressed")
            res <- safely(function() {
                D <- design_matrix(case$formula, con, table = "d", xlev = list(f = levels(d$f)))
                if (!identical(colnames(D), colnames(ref$X))) {
                    return("column names differ from model.matrix()")
                }
                X <- ref$X
                rr <- rr0
                if (mode == "scaled") {
                    obj <- DBI::SQL("z - 1.5") * D
                    X <- (rr$z - 1.5) * X
                } else if (mode == "filtered") {
                    obj <- D[DBI::SQL("z > 1.2"), ]
                    keep <- rr$z > 1.2
                    X <- X[keep, , drop = FALSE]
                    rr <- rr[keep, ]
                } else {
                    obj <- D
                }
                r <- remote_ops(case, mode, obj, X, rr)
                if (
                    isTRUE(r) &&
                        mode == "compressed" &&
                        grepl("distinct rows", case$info) &&
                        as.integer(sub(".*, ([0-9]+) distinct rows", "\\1", case$info)) < nrow(d) %/% 2
                ) {
                    ## few distinct rows: compression on must group the scan by the numeric variables
                    q <- queries(crossprod(obj, "w" * obj))
                    if (!any(grepl("GROUP BY ALL", q$sql, fixed = TRUE))) r <- "compression on did not compress"
                }
                r
            })
            options(op)
            if (!isTRUE(res)) fails <- c(fails, sprintf("[remote %s] %s", mode, res))
        }
        expect_true(!length(fails), info = paste(c(describe(case, d[0, ]), fails), collapse = "\n"))
    }
    test_con_done(con)
}

options(op_matprod)
