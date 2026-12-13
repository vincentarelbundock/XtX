if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

# In memory, qr() of a design with numeric variables far from zero factors
# the X'X of the centered design (as remote designs do), so that R, hence
# vcov(), keeps the accuracy of lm() on badly conditioned designs. The
# columns kept and the NA pattern still come from the uncentered X'X, as in
# lm(). (The fits on these designs are tested in xtx.fit.)
same <- function(a, b, tol = 1e-7) isTRUE(all.equal(unname(a), unname(b), tolerance = tol))

set.seed(42)
n <- 3000
d <- data.frame(
    xd = sample(1:5, n, TRUE),
    xc = rnorm(n),
    xe = rnorm(n),
    f1 = sample(c("b", "a", "c", "d"), n, TRUE),
    f2 = factor(sample(c("u", "v", "w"), n, TRUE), levels = c("w", "u", "v", "unused")),
    lg = sample(c(TRUE, FALSE), n, TRUE),
    w = runif(n, 0.5, 2)
)
d$y <- d$xd + d$xc + as.integer(factor(d$f1)) + rnorm(n)
d$xs <- 100 * d$xc + 1e7 # far from zero, not aliased by lm()
d$xt <- d$xc + 1e7 # so close to aliased that lm() drops it
d$xd7 <- d$xd + 1e7
d$xb <- 1e7 + 10 * d$xe # ~1e7 with a small variance
d$f3 <- d$f1 # aliased with f1
d$y[c(3, 50)] <- NA
d$f1[7] <- NA
d$xc[9] <- NaN
d$w[11] <- 0

# qr() directly: rank, pivot and the factor of lm()'s QR, up to sign
d0 <- na.omit(d)
for (fo in list(y ~ xs + f1, y ~ xb * xs, y ~ xs * f2 + f1, y ~ xt + f1, y ~ xb * f2 + xt)) {
    info <- deparse(fo)
    D <- design_matrix(fo, d0)
    X <- as.matrix(D)
    q <- qr(D)
    q0 <- qr(X)
    expect_identical(q$rank, q0$rank, info = paste(info, "rank"))
    expect_identical(q$pivot, q0$pivot, info = paste(info, "pivot"))
    k <- q$rank
    i <- seq_len(k)
    expect_true(same(abs(qr.R(q)[i, i]), abs(qr.R(q0)[i, i])), info = paste(info, "R"))
    V <- chol2inv(qr.R(q)[i, i])
    V0 <- chol2inv(qr.R(q0)[i, i])
    expect_true(same(V, V0), info = paste(info, "(R'R)^-1"))
    expect_true(same(qr.coef(q, d0$y), qr.coef(q0, d0$y)), info = paste(info, "coef"))
    expect_true(same(qr.fitted(q, d0$y), qr.fitted(q0, d0$y)), info = paste(info, "fitted"))
}

# variables computed from a numeric variable far from zero (I(x^2) is a
# column of the model frame, not rebuilt from the shifted x)
set.seed(3)
dc <- data.frame(x = runif(5000) + 100, f = gl(5, 1000))
dc$y <- 1 + dc$x + rnorm(5000)
for (fo in list(y ~ f + x + I(x^2), y ~ f * log(x) + x)) {
    D <- design_matrix(fo, dc)
    expect_true(same(qr.coef(qr(D), dc$y), qr.coef(qr(as.matrix(D)), dc$y), 1e-8), info = deparse(fo))
}

# (design.matrix#r6g7) the shifted design is X T on every row: T is found
# on prototypes built, like the shifted design, from the frame's columns as
# stored; such designs are now centered (no guard)
ns <- asNamespace("XtX")
# the design keeps the frame as a data frame, also where model.matrix()
# unclasses it before its C routine (R-devel 4.7): centering reads nrow()
expect_true(is.data.frame(unclass(design_matrix(y ~ f + x, dc))$vars))
for (fo in list(y ~ f + x + I(x^2), y ~ f * log(x) + x, y ~ I(x^2) + f, y ~ log(x) * I(x^2))) {
    info <- paste(deparse(fo), "X T")
    D <- design_matrix(fo, dc)
    ctr <- ns$xtx_p_center(D)
    expect_false(is.null(ctr), info = info)
    X <- as.matrix(D)
    err <- abs(X %*% ctr$T - as.matrix(ctr$x))
    scale <- abs(X) %*% abs(ctr$T)
    expect_true(all(err <= 1e-10 * pmax(scale, 1)), info = info)
    ## (badly conditioned: qr() centers; I(x^2) alone is not bad enough)
    if (!identical(fo, y ~ I(x^2) + f)) expect_false(is.null(qr(D)$centered), info = paste(info, "centered"))
}

# centering leaves the user's random numbers alone
set.seed(1)
invisible(qr(design_matrix(y ~ xb * xs, d0)))
a <- runif(1)
set.seed(1)
expect_identical(runif(1), a)

# well-conditioned designs are not centered (no extra pass)
q <- qr(design_matrix(y ~ xc * f1 + xd, d0))
expect_null(q$centered)
q <- qr(design_matrix(y ~ xb * xs, d0))
expect_false(is.null(q$centered))

# design_center(): the transform T (X~ = X T) is exact in every entry. With
# x and z near 1e7, the column of x:z has an entry near 1e14 (the product
# of the shifts) and entries near 1e7 (minus each shift): products of the
# shifts, not their least squares estimates, which would give the small
# ones nine digits (and shift the fitted values of coefficients mapped
# back with them).
set.seed(7)
dt <- data.frame(x = 1e7 + rnorm(500), z = 1e7 + 10 * rnorm(500), f = gl(2, 250))
Xt <- design_matrix(~ x * z + f, dt)
Tm <- design_center(Xt)$T
cn <- colnames(Xt)
sx <- -Tm[1L, match("x", cn)]
sz <- -Tm[1L, match("z", cn)]
j <- match("x:z", cn)
expect_true(abs(sx - 1e7) < 1 && abs(sz - 1e7) < 10)
expect_equal(Tm[match("x", cn), j], -sz, tolerance = 1e-13)
expect_equal(Tm[match("z", cn), j], -sx, tolerance = 1e-13)
expect_equal(Tm[1L, j], sx * sz, tolerance = 1e-13)

# design_center(): which variables are shifted, and by how much, is decided
# variable by variable on a sample of rows (xtx_center_means()), without a
# frame of the sample. Up to 1e5 rows, every row; beyond, 1e5 evenly spaced
# rows, each position rounded to the nearest row. A factor, a logical, a
# matrix column and the response are not shifted, nor a variable whose mean
# is small compared with its spread.
set.seed(8)
n <- 150001L
dl <- data.frame(y = 50 + rnorm(n), x = 100 + rnorm(n), u = rnorm(n), f = gl(3, 1, n), l = rnorm(n) > 0)
Dl <- design_matrix(y ~ x + u + f + l, dl)
idx <- unique(round(seq(1, n, length.out = 1e5)))
expect_identical(length(idx), 100000L)
mf <- Dl$vars
attr(mf, "terms") <- Dl$training_terms
mn <- XtX:::xtx_center_means(mf, as.integer(seq.int(1, n, length.out = 1e5) + 0.5))
expect_identical(mn$num, c("x", "u"))
expect_identical(mn$shift, c(x = mean(dl$x[idx])))
ctr <- design_center(Dl)
cn <- colnames(Dl)
expect_equal(-ctr$T[1L, match("x", cn)], mean(dl$x[idx]), tolerance = 1e-14)
expect_true(abs(mean(dl$x[idx]) - mean(dl$x)) > 1e-8)
expect_identical(ctr$T[1L, match("u", cn)], 0)
expect_equal(as.vector(as.matrix(ctr$x)[1:50, ]), as.vector((as.matrix(Dl) %*% ctr$T)[1:50, ]), tolerance = 1e-12)
# (all the rows of a small frame; no shift: NULL)
ds <- dl[1:2000, ]
ms <- ds
attr(ms, "terms") <- terms(y ~ x + u + f + l)
expect_identical(XtX:::xtx_center_means(ms)$shift, c(x = mean(ds$x)))
expect_null(XtX:::xtx_center_means(ms, vars = c("y", "u", "f", "l")))
expect_null(design_center(design_matrix(y ~ u + f, ds)))

# design_center(x, moments = ): the mean and spread of the numeric variables
# that are columns of the design come from the sums of its cross-product
# (xtx_center_sums()), every row with the fit's weights, instead of a
# sample of rows. Same decisions as from the exact mean and sd() of every
# row, and as from the sample here (no variable near |mean| = sd); the
# shift is the mean of every row. A variable that is not a column (in an
# interaction only) is decided on its values; the function is not called
# when the design has no intercept (no exact shift).
set.seed(9)
n2 <- 3000L
dm <- data.frame(
    y = rnorm(n2),
    x = 100 + rnorm(n2),
    u = rnorm(n2),
    v = 2 + rnorm(n2, sd = 0.5),
    q = rnorm(n2, 1e4),
    f = gl(3, 1, n2),
    wt = runif(n2, 0.5, 2)
)
Dm <- design_matrix(y ~ x + u + v + log(v + 10) + f + q:f, dm)
cnm <- colnames(Dm)
G <- crossprod(Dm)
called <- 0L
mom <- function() {
    called <<- called + 1L
    G
}
sm <- XtX:::xtx_center_sums(Dm$setup, G, n2)
expect_identical(sort(names(sm)), sort(c("x", "u", "v", "log(v + 10)")))
for (nm in c("x", "u", "v")) {
    expect_equal(sm[[nm]][["mean"]], mean(dm[[nm]]), tolerance = 1e-12)
    expect_equal(sm[[nm]][["sd"]], sd(dm[[nm]]), tolerance = 1e-9)
}
ctr_m <- design_center(Dm, moments = mom)
ctr_s <- design_center(Dm)
expect_identical(called, 1L)
shifted <- function(ctr) cnm[which(ctr$T[1L, ] != 0)]
expect_identical(shifted(ctr_m), shifted(ctr_s))
expect_identical(shifted(ctr_m), c("(Intercept)", "x", "v", "log(v + 10)", "f1:q"))
expect_equal(-ctr_m$T[1L, match("x", cnm)], mean(dm$x), tolerance = 1e-14)
# (q, in q:f only, is shifted by the mean of its values in the rows, here
# all of them: f2:q and f3:q move by the shift times f2 and f3)
expect_equal(ctr_m$T[match("f2", cnm), match("f2:q", cnm)], -mean(dm$q), tolerance = 1e-14)
# weighted moments: the weighted mean
Gw <- crossprod(Dm, dm$wt * Dm)
ctr_w <- design_center(Dm, moments = function() Gw)
expect_equal(-ctr_w$T[1L, match("x", cnm)], sum(dm$wt * dm$x) / sum(dm$wt), tolerance = 1e-14)
# a variable whose mean is below its spread: not shifted, from the moments
expect_null(design_center(design_matrix(y ~ u + f, dm), moments = function() crossprod(design_matrix(y ~ u + f, dm))))
# no intercept: no shift, and the moments are not computed
called <- 0L
D0 <- design_matrix(y ~ 0 + x + u, dm)
expect_null(design_center(D0, moments = function() {
    called <<- called + 1L
    crossprod(D0)
}))
expect_identical(called, 0L)
# the decision from the sums is that of the exact mean and sd() of every
# row, also for variables near |mean| = sd (within the rounding of the
# sums, both choices are valid, and none falls there below)
for (mu in c(0.5, 0.9, 0.99, 1.01, 1.1, 2, 1e8)) {
    dd <- data.frame(y = rnorm(500), x = mu + rnorm(500))
    Dd <- design_matrix(y ~ x, dd)
    exact <- abs(mean(dd$x)) > sd(dd$x)
    expect_identical(!is.null(design_center(Dd, moments = function() crossprod(Dd))), exact)
}

# The prototype rows of the centering are drawn at random without changing
# the state of the random number generator, which the caller's later draws
# use (also when there is no state yet).
dk <- data.frame(y = rnorm(200), x = rnorm(200, 50, 3), z = rnorm(200, -20, 2), f = gl(4, 50))
Dk <- design_matrix(y ~ x * z * f, dk)
set.seed(11)
s0 <- .Random.seed
expect_false(is.null(design_center(design_matrix(y ~ x * z * f, dk))))
expect_identical(.Random.seed, s0)
had <- exists(".Random.seed", envir = globalenv())
saved <- .Random.seed
rm(".Random.seed", envir = globalenv())
expect_false(is.null(design_center(design_matrix(y ~ x * z, dk))))
expect_false(exists(".Random.seed", envir = globalenv()))
assign(".Random.seed", saved, envir = globalenv())

# T in closed form is kept in the environment the designs of one set-up
# share: a later fit of the set-up with another shift (other weights) gets
# from it the T an uncached centering finds, bit for bit, and T maps the
# design onto the centered one.
G1 <- crossprod(Dk)
w2 <- rexp(200)
G2 <- crossprod(Dk, w2 * Dk)
shared <- attr(Dk$setup, "xtx_shared")
if (exists("center_closed", envir = shared)) {
    rm("center_closed", envir = shared)
}
c1 <- design_center(Dk, moments = function() G1)
expect_true(exists("center_closed", envir = shared))
c2 <- design_center(Dk, moments = function() G2)
rm("center_closed", envir = shared)
c2_fresh <- design_center(Dk, moments = function() G2)
expect_identical(c2$T, c2_fresh$T)
expect_false(identical(c1$T, c2$T))
X <- as.matrix(Dk)
expect_true(max(abs(X %*% c2$T - as.matrix(c2$x))) < 1e-9 * max(abs(X)))
# its constants are those of the expansion of products of shifts
K <- shared$center_closed[[1L]]$K
expect_true(all(K %in% c(-1, 0, 1)))

# The centered design is kept in the cache of the design for the same shift
# (the steps of a GLM, refits with other weights), shares its set-up, and is
# made again for a copy whose variables were changed by hand (which shares
# the cache of the original).
dc <- data.frame(y = rnorm(100), x = rnorm(100, 30, 2), f = gl(4, 25))
Dc <- design_matrix(y ~ x * f, dc)
c1 <- design_center(Dc)
c2 <- design_center(Dc)
expect_identical(c1$x, c2$x)
expect_identical(attr(c1$x$setup, "xtx_shared"), attr(Dc$setup, "xtx_shared"))
expect_true(max(abs(as.matrix(Dc) %*% c1$T - as.matrix(c1$x))) < 1e-9 * max(abs(as.matrix(Dc))))
Gc <- crossprod(Dc)
D2 <- Dc
D2$vars$x <- D2$vars$x + 5
c3 <- design_center(D2, moments = function() Gc)
expect_identical(c3$shift, c1$shift)
expect_true(max(abs(as.matrix(D2) %*% c3$T - as.matrix(c3$x))) < 1e-9 * max(abs(as.matrix(D2))))
expect_false(isTRUE(all.equal(as.matrix(c3$x), as.matrix(c1$x))))

# A dense design (as_design(), or design_matrix()'s dense fallback) is
# centered too, when its first column is all ones: every other column is
# shifted by its mean, weighted by the squared row scales (xtx_qr_center_dense()).
# The factor and its chol2inv() then keep the accuracy of a Householder QR
# where the factor of X'X loses up to kappa^2 * eps; the rank and pivot
# still come from X'X. Errors: of (R'R)^-1 relative to its diagonal, of R by
# column.
verr <- function(V, V0) max(abs(V - V0) / tcrossprod(sqrt(diag(V0))))
rerr <- function(R, R0) max(sqrt(colSums((R - R0)^2) / colSums(R0^2)))
dense_check <- function(X, Y, s = NULL, info, worse = TRUE) {
    D <- as_design(X)
    Xs <- X
    if (!is.null(s)) {
        D <- s * D
        Xs <- s * X
        Y <- s * Y
    }
    q <- qr(D)
    q0 <- qr(Xs)
    expect_false(is.null(q$centered), info = paste(info, "centered"))
    expect_identical(q$rank, q0$rank, info = paste(info, "rank"))
    expect_identical(q$pivot, q0$pivot, info = paste(info, "pivot"))
    i <- seq_len(q$rank)
    R0 <- qr.R(q0)[i, i, drop = FALSE]
    R0 <- R0 * sign(diag(R0))
    expect_true(rerr(qr.R(q)[i, i, drop = FALSE], R0) < 1e-12, info = paste(info, "R"))
    expect_true(verr(chol2inv(qr.R(q)[i, i, drop = FALSE]), chol2inv(R0)) < 1e-9, info = paste(info, "(R'R)^-1"))
    b <- as.matrix(qr.coef(q, Y))[q$pivot[i], , drop = FALSE]
    b0 <- as.matrix(qr.coef(q0, Y))[q0$pivot[i], , drop = FALSE]
    expect_true(max(abs(b - b0) / abs(b0)) < 1e-7, info = paste(info, "coef"))
    ## without centering (the option), the same rank and pivot, a worse
    ## factor (`worse`: by more than the tolerance above)
    op <- options(xtx.qr_center = FALSE)
    on.exit(options(op))
    qn <- qr(D)
    expect_null(qn$centered, info = paste(info, "option"))
    expect_identical(qn$pivot, q$pivot, info = paste(info, "option pivot"))
    if (worse) {
        expect_true(
            verr(chol2inv(qr.R(qn)[i, i, drop = FALSE]), chol2inv(R0)) > 1e-8,
            info = paste(info, "option (R'R)^-1")
        )
    }
}
set.seed(11)
n <- 300
x1 <- 1e5 + rnorm(n)
x2 <- 1e4 + rnorm(n)
x3 <- -1e6 + rnorm(n) / 10
y <- 1 + x1 - x2 + 2 * x3 + rnorm(n)
Xd <- cbind(a = 1, x1 = x1, x2 = x2, x3 = x3)
dense_check(Xd, y, info = "offsets")
w <- runif(n, 0.1, 5)
w[sample(n, 100)] <- 0 # zero scales
dense_check(Xd, y, sqrt(w), info = "weighted")
dense_check(Xd, cbind(y, x1 + rnorm(n), rnorm(n)), info = "responses")
x1r <- 1e5 + round(rnorm(n) * 1024) / 1024
Xa <- cbind(a = 1, x1 = x1r, x1b = 2 * x1r, x2 = x2)
dense_check(Xa, 1 + x1r + x2 + rnorm(n), info = "aliased")
g <- gl(3, 1, n)
dense_check(cbind(a = 1, g2 = g == "2", g3 = g == "3", x1 = x1), y, info = "dummies", worse = FALSE)

# the weighted means: X T with T[1, -1] minus the means, weights s^2
ctr <- ns$xtx_qr_center_dense(Xd, sqrt(w))
expect_equal(-ctr$T[1L, -1L], unname(colSums(w * Xd[, -1L]) / sum(w)), tolerance = 1e-14)
expect_equal(as.matrix(ctr$x), sqrt(w) * (Xd %*% ctr$T), tolerance = 1e-14, check.attributes = FALSE)

# not centered: no intercept first (no exact shift), well conditioned (the
# factor is unchanged, bit for bit), all scales zero
for (X in list(Xd[, -1L], Xd[, c(2, 1, 3)], cbind(1, rnorm(n), rnorm(n)))) {
    q <- qr(as_design(X))
    expect_null(q$centered)
    op <- options(xtx.qr_center = FALSE)
    expect_identical(qr.R(q), qr.R(qr(as_design(X))))
    options(op)
}
expect_null(ns$xtx_qr_center_dense(Xd, rep(0, n)))
expect_null(ns$xtx_qr_center_dense(Xd[, -1L]))

## a dense design with duplicate column names (accepted by the dense
## fallback) is still centered (Roborev 1319)
set.seed(7)
Xd <- cbind(1, 1e6 + rnorm(50), 1e6 + rnorm(50))
colnames(Xd) <- c("(Intercept)", "x", "x")
yd <- drop(Xd %*% c(1, 2, 3)) + rnorm(50)
Dd <- XtX:::xtx_dense_design(Xd)
fd <- qr(Dd)
expect_true(!is.null(fd$centered))
expect_equal(unname(drop(qr.coef(fd, yd))), unname(drop(qr.coef(qr(Xd), yd))), tolerance = 1e-6)

## (qbtn) the coefficients of a centered model-frame design are refined
## even when the centered factor is well conditioned: a response far from
## zero (y ~ 1e9) loses accuracy in X~'Y. Integer data, so that the exact
## least squares solution comes from exact integer sums; nine responses,
## and the median error in standard errors (about 3e-8 unrefined, 3e-9
## refined).
set.seed(11)
n <- 1000
xc <- sample(-100:100, n, TRUE)
E <- matrix(sample(-20:20, 9 * n, TRUE), n)
dq <- data.frame(x = 1e5 + xc)
Yq <- 1e9 + 3 * xc + E
dq$y <- Yq[, 1L]
qq <- qr(design_matrix(y ~ x, dq))
expect_false(is.null(qq$centered))
expect_true(ns$xtx_qr_kappa2(qq$centered$Rt) <= 64)
bq <- qr.coef(qq, Yq)
err <- sapply(seq_len(9), function(j) {
    yc <- Yq[, j] - 1e9
    den <- n * sum(xc^2) - sum(xc)^2
    b <- (n * sum(xc * yc) - sum(xc) * sum(yc)) / den
    a <- 1e9 + (sum(yc) - b * (n * 1e5 + sum(xc))) / n
    s <- sqrt(sum((Yq[, j] - a - b * dq$x)^2) / (n - 2))
    se <- s * c(sqrt(1 / n + mean(dq$x)^2 / (den / n)), 1 / sqrt(den / n))
    max(abs(bq[, j] - c(a, b)) / se)
})
expect_true(median(err) < 7e-9, info = paste("median coef error (SE):", signif(median(err), 2)))

## (qbtn, Roborev 1320) a refinement step whose residual overflows keeps the
## last finite coefficients, for that response only: the centered solve is
## finite (mean(y), 0) where y - X b overflows in the middle row
do <- data.frame(x = 1e5 + c(-1, 0, 1), y = c(1.4e308, -1.4e308, 1.4e308))
Xo <- unname(as.matrix(design_matrix(y ~ x, do)))
Yo <- cbind(do$y, c(1, 2, 4))
for (Do in list(design_matrix(y ~ x, do), as_design(Xo))) {
    qo <- qr(Do)
    expect_false(is.null(qo$centered))
    bo <- unname(qr.coef(qo, Yo))
    expect_true(all(is.finite(bo)))
    expect_equal(bo[, 1L], c(1.4e308 / 3, 0), tolerance = 1e-12)
    expect_equal(bo[, 2L], unname(coef(lm(Yo[, 2L] ~ do$x))), tolerance = 1e-8)
    expect_equal(unname(qr.coef(qo, do$y)), c(1.4e308 / 3, 0), tolerance = 1e-12)
}

## Scaled norms, prototype cleanup, and exact interaction coefficients.
local({
    X <- rbind(c(3e200, 3e-200, 0), c(4e200, 4e-200, 0))
    expect_equal(XtX:::xtx_p_colnorms(X) / c(5e200, 5e-200, 1), c(1, 1, 0))
    Tm <- rbind(c(1, -2, -3, 6), c(0, 1, 0, -3), c(0, 0, 1, -2), c(0, 0, 0, 1))
    K <- sign(Tm)
    member <- rbind(c(0L, 1L, 0L, 1L), c(0L, 0L, 1L, 1L))
    noisy <- Tm + 1e-12 * (Tm == 0)
    expect_identical(.Call(XtX:::C_xtx_center_check, noisy, Tm, noisy), Tm)
    expect_null(.Call(XtX:::C_xtx_center_check, Tm, Tm, t(Tm)))
    expect_identical(.Call(XtX:::C_xtx_center_closed, K, member, c(2, 3), Tm), Tm)
    expect_null(.Call(XtX:::C_xtx_center_closed, K, member, c(2, 4), Tm))
})

## Older serialized plans store vars/assign instead of membership.
local({
    cache <- new.env(parent = emptyenv())
    cache$center_closed <- list(x = list(K = diag(2), vars = list("x"), assign = 0:1))
    expect_null(XtX:::xtx_center_cached(cache, c(x = 1)))
    expect_null(XtX:::xtx_center_sample(list(p = 2001L)))
})
