if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

# Least squares through qr() on a design matrix agrees with qr() on the
# dense matrix, up to rounding: same rank and pivot, coefficients (NA for
# aliased columns), fitted values, residuals, and R, Q and t(Q) y up to sign.
close_to <- function(a, b, tol = 1e-8) {
    a <- unname(as.matrix(a))
    b <- unname(as.matrix(b))
    identical(dim(a), dim(b)) &&
        identical(is.na(a), is.na(b)) &&
        isTRUE(all(abs(a[!is.na(a)] - b[!is.na(b)]) <= tol * pmax(1, abs(b[!is.na(b)]))))
}

check_qr <- function(D, y, info) {
    X <- as.matrix(D)
    q <- qr(D)
    q0 <- qr(X)
    expect_inherits(q, "xtx_qr", info = info)
    expect_equal(q$rank, q0$rank, info = paste(info, "rank"))
    expect_equal(q$pivot, q0$pivot, info = paste(info, "pivot"))
    expect_true(close_to(qr.coef(q, y), qr.coef(q0, y)), info = paste(info, "coef"))
    expect_identical(names(qr.coef(q, y)), names(qr.coef(q0, y)), info = paste(info, "coef names"))
    expect_true(close_to(qr.fitted(q, y), qr.fitted(q0, y)), info = paste(info, "fitted"))
    expect_true(close_to(qr.resid(q, y), qr.resid(q0, y)), info = paste(info, "resid"))
    k <- q$rank
    i <- seq_len(k)
    expect_true(close_to(abs(qr.R(q)[i, i]), abs(qr.R(q0)[i, i])), info = paste(info, "R"))
    expect_true(close_to(abs(qr.R(q)[i, -i]), abs(qr.R(q0)[i, -i])), info = paste(info, "R12"))
    expect_true(close_to(abs(qr.qty(q, y)), abs(qr.qty(q0, y)[i])), info = paste(info, "qty"))
    Q <- qr.Q(q)
    expect_true(close_to(abs(Q), abs(qr.Q(q0)[, i, drop = FALSE])), info = paste(info, "Q"))
    expect_true(close_to(qr.qy(q, seq_len(k)), Q %*% seq_len(k)), info = paste(info, "qy"))
    Y <- cbind(a = y, b = rev(y))
    expect_true(close_to(qr.coef(q, Y), qr.coef(q0, Y)), info = paste(info, "coef matrix"))
    expect_identical(dimnames(qr.coef(q, Y)), dimnames(qr.coef(q0, Y)), info = paste(info, "coef dimnames"))
}

set.seed(11)
d <- fuzz_data(300, special = FALSE)
forms <- list(
    y ~ x1 * f1 + f2,
    y ~ poly(z, 3) * ch + m:lg,
    y ~ splines::ns(z, 3):f2 + i1,
    y ~ 1,
    y ~ f1 * f2 * o1,
    y ~ x1 + x2 + I(x1 + x2) + f1,
    y ~ 0 + f1 + f2
)
for (fo in forms) {
    D <- suppressWarnings(design_matrix(fo, d, contrasts.arg = list(f2 = "contr.sum", o1 = "contr.helmert")))
    check_qr(D, d$y + d$x1, deparse(fo))
}

# random formulas, contrasts and data
for (r in 1:40) {
    d <- fuzz_data(sample(c(5, 30, 200), 1), special = FALSE)
    fo <- fuzz_formula()
    D <- tryCatch(suppressWarnings(design_matrix(fo, d, contrasts.arg = fuzz_contrasts(d))), error = function(e) NULL)
    if (is.null(D) || ncol(D) == 0L || !all(is.finite(as.matrix(D)))) {
        next
    }
    check_qr(D, d$x1 * 2 + rnorm(nrow(d)), paste(r, deparse(fo)))
}

# matches lm()
d <- fuzz_data(500, special = FALSE)
fit <- lm(y ~ x1 * f1 + poly(z, 2), d)
q <- qr(design_matrix(fit))
expect_equal(qr.coef(q, d$y), coef(fit))
expect_equal(qr.resid(q, d$y), unname(residuals(fit)))
expect_equal(solve(q, d$y), coef(fit))

# weighted least squares through scaled rows
w <- runif(500)
fitw <- lm(y ~ x1 * f1, d, weights = w)
Dw <- sqrt(w) * design_matrix(y ~ x1 * f1, d)
expect_equal(qr.coef(qr(Dw), sqrt(w) * d$y), coef(fitw))

# badly conditioned designs: refinement recovers the accuracy of a
# Householder QR, where the plain normal equations do not
set.seed(3)
n <- 5000
dc <- data.frame(x = runif(n) + 100, f = gl(5, n / 5))
dc$y <- 1 + dc$x + rnorm(n)
D <- design_matrix(y ~ f + x + I(x^2), dc)
X <- as.matrix(D)
expect_true(kappa(X, exact = TRUE) > 1e9)
expect_equal(qr(D)$rank, qr(X)$rank)
expect_equal(qr.coef(qr(D), dc$y), qr.coef(qr(X), dc$y), tolerance = 1e-8)

# rank detection follows `tol`
expect_equal(qr(D, tol = 1e-3)$rank, qr(X, tol = 1e-3)$rank)

# empty and degenerate designs
d1 <- data.frame(y = rnorm(5))
q <- qr(design_matrix(y ~ 0, d1))
expect_equal(q$rank, 0L)
expect_identical(qr.coef(q, d1$y), setNames(numeric(0), character(0)))
expect_equal(qr.fitted(q, d1$y), rep(0, 5))
expect_equal(qr.resid(q, d1$y), d1$y)
expect_equal(qr.coef(qr(design_matrix(y ~ 1, d1)), d1$y), c("(Intercept)" = mean(d1$y)))

# errors
d <- data.frame(y = 1:4, x = c(1, Inf, 2, 3))
expect_error(qr(design_matrix(y ~ x, d)), "NA/NaN/Inf")
D <- design_matrix(y ~ x, data.frame(y = rnorm(6), x = rnorm(6)))
q <- qr(D)
expect_error(qr.coef(q, c(1, NA, 1, 1, 1, 1)), "finite")
expect_error(qr.coef(q, 1:3), "6 rows")
expect_error(qr.fitted(q, rnorm(6), k = 1), "k = qr\\$rank")
expect_error(qr.Q(q, complete = TRUE), "complete")
expect_error(qr.qy(q, rnorm(6)), "2 rows")
expect_error(solve(q), "only square")
expect_error(qr(D, LAPACK = TRUE), "LAPACK")
dd <- data.frame(y = rnorm(6), x = rnorm(6))
dd$h <- 2 * dd$x
expect_error(solve(qr(design_matrix(y ~ x + h, dd)), dd$y), "singular")

# Roborev 1271 regressions ----------------------------------------------

same_qr <- function(D, y, tol = 1e-07) {
    X <- as.matrix(D)
    q <- qr(D, tol = tol)
    q0 <- qr(X, tol = tol)
    identical(q$rank, q0$rank) && identical(q$pivot, q0$pivot) && isTRUE(all.equal(qr.coef(q, y), qr.coef(q0, y)))
}

# 1. After a suspect column is accepted, later suspects are judged again:
#    with orthonormal a and z, a + 2e-5 z is a combination of a and a + 1e-5 z
set.seed(1)
Z <- qr.Q(qr(matrix(rnorm(300), 100)))
a <- Z[, 1]
z <- Z[, 2]
d1 <- data.frame(y = rnorm(100), x1 = a, x2 = a + 1e-5 * z, x3 = a + 2e-5 * z)
D1 <- design_matrix(y ~ 0 + x1 + x2 + x3, d1)
expect_equal(qr(D1)$rank, 2L)
expect_true(same_qr(D1, d1$y))

# 2. After columns that are nearly equal, rounding in X'X is larger than the
#    residual of a combination of them: it is judged from the data. (Whole
#    numbers first: python/tests/test_qr.py has the same doubles.)
for (s in list(c(7919, 13, 1e4), c(7919, 101, 1e5), c(104729, 101, 1e4), c(57, 1009, 1e5))) {
    m <- cumsum((seq_len(401) * s[1]) %% s[2] - (s[2] - 1) / 2)
    d2 <- data.frame(price = (100 + m / s[3])[-1], lagged = (100 + m / s[3])[-401], f = gl(2, 1, 400))
    d2$change <- d2$price - d2$lagged
    d2$y <- m[-1] %% 7
    for (f in c(y ~ price + lagged + change, y ~ change + lagged + price + f, y ~ 0 + price + lagged + change)) {
        D2 <- design_matrix(f, d2)
        expect_equal(qr(D2)$pivot, qr(model.matrix(f, d2))$pivot, info = paste(s[2], deparse(f)))
        expect_equal(qr(D2)$rank, qr(model.matrix(f, d2))$rank, info = paste(s[2], deparse(f)))
        expect_equal(qr(rep(2, 400) * D2)$rank, qr(D2)$rank)
    }
}
# the rounding errors of a long sum of few distinct values add up
i <- seq_len(50000)
d2 <- data.frame(g = factor(i %% 3), u = 100 + 0.1 * (i %% 7 + 1))
d2$v <- d2$u + (i %% 11 - 5) / 1e4
d2$e <- d2$v - d2$u
threads <- options(xtx.threads = 1L)
expect_equal(qr(rep(0.1, 50000) * design_matrix(~ g + g:u + g:v + g:e, d2))$rank, 9L)
options(threads)
# a design wide enough for LAPACK's factor first
set.seed(5)
W <- matrix(rnorm(300 * 130), 300)
W[, 127] <- 100 + W[, 127]
W[, 128] <- W[, 127] + 2e-2 * W[, 128]
W[, 129] <- W[, 128] + 2e-2 * W[, 129]
W[, 130] <- W[, 127] - 2 * W[, 128] + W[, 129]
expect_equal(qr(design_matrix(~ 0 + W))$rank, 129L)

# X'X leaves few digits, or none, to the factor of these designs: passes over
# the rows give those of lm() to the rank, R and the residuals (errors up to
# 1e10 times lm()'s sum of squares, without them).
same_lm <- function(D, y, tol = 1e-6, info = NULL) {
    q <- qr(D)
    q0 <- qr(as.matrix(D))
    k <- seq_len(q0$rank)
    expect_identical(q$rank, q0$rank, info = info)
    expect_identical(q$pivot, q0$pivot, info = info)
    expect_equal(abs(diag(qr.R(q)))[k], abs(diag(qr.R(q0)))[k], tolerance = tol, info = info)
    se <- function(q) sqrt(diag(chol2inv(qr.R(q)[k, k])))
    expect_equal(se(q), se(q0), tolerance = tol, info = info)
    expect_equal(sum(qr.resid(q, y)^2), sum(qr.resid(q0, y)^2), tolerance = tol, info = info)
}
set.seed(1)
powers <- function(k) reformulate(c("x", sprintf("I(x^%d)", 2:k)))
x <- seq(-9, -3, length.out = 400)
y <- sin(x) + rnorm(400)
for (k in c(5, 7, 9)) {
    D <- design_matrix(powers(k), data.frame(x))
    same_lm(D, y, info = paste("powers to", k))
    same_lm(runif(400) * D, y, info = paste("weighted powers to", k))
    same_lm(as_design(as.matrix(D)), y, info = paste("dense powers to", k))
}
x <- seq(3, 4, length.out = 100) # here the last power is dropped
same_lm(design_matrix(powers(7), data.frame(x)), rnorm(100), info = "powers on [3, 4]")
# nearly equal columns beside a factor, before or after it
d <- data.frame(x = rnorm(500), f = gl(50, 10))
d$z <- d$x + 1e-6 * rnorm(500)
for (f in c(~ x + z + f, ~ f + z + x, ~ 0 + f * x + z)) {
    same_lm(design_matrix(f, d), rnorm(500), info = deparse(f))
}
# no intercept, so no centering: numeric variables far from zero
d <- data.frame(f = gl(4, 250), x = 5e5 + rnorm(1000), z = 5e5 + rnorm(1000))
same_lm(design_matrix(~ 0 + f + x + z, d), rnorm(1000), 1e-9, "no intercept")
# seconds since 1970: every column that uses t is a suspect
d <- data.frame(x = rnorm(300), t = 1.7e9 + runif(300, 0, 3600), unit = gl(15, 20))
for (f in c(~ 0 + poly(x, 2) * x * t, ~ unit * t, ~ splines::ns(x, 3) * t)) {
    same_lm(design_matrix(f, d), rnorm(300), info = deparse(f))
}
# more columns than rows
set.seed(4)
for (i in 1:20) {
    X <- cbind(1, matrix(rnorm(35), 5))
    X[, 3] <- X[, 2] + 1e-6 * X[, 3]
    X[, 5] <- X[, 2] - X[, 4]
    expect_identical(qr(as_design(X))$pivot, qr(X)$pivot)
    expect_equal(qr.fitted(qr(as_design(X)), X[, 8]), X[, 8])
}

# 3. A column above the suspect cutoff but below `tol` is aliased
d3 <- data.frame(y = rnorm(100), x1 = a, x2 = a + 5e-4 * z)
D3 <- design_matrix(y ~ 0 + x1 + x2, d3)
expect_equal(qr(D3, tol = 1e-3)$rank, 1L)
expect_true(same_qr(D3, d3$y, tol = 1e-3))
expect_equal(qr(D3)$rank, 2L)

# 6. Columns whose squares overflow or underflow keep their rank (dense
#    fallback), and zero columns are still aliased
for (s in c(1e200, 1e-200, 1)) {
    d6 <- data.frame(y = rnorm(20), x = s * rnorm(20), w = rnorm(20), z0 = 0)
    D6 <- design_matrix(y ~ x + w + z0, d6)
    expect_equal(qr(D6)$rank, 3L, info = s)
    expect_true(same_qr(D6, d6$y), info = s)
}

# 8. solve() fills coefficients outside the basis with zero, as solve.qr()
set.seed(2)
dw <- data.frame(y = rnorm(3), x1 = rnorm(3), x2 = rnorm(3), x3 = rnorm(3), x4 = rnorm(3))
Dw <- design_matrix(y ~ x1 + x2 + x3 + x4, dw)
sol <- solve(qr(Dw), dw$y)
expect_false(anyNA(sol))
expect_equal(drop(Dw %*% sol), dw$y)
expect_equal(sol, solve.qr(qr(as.matrix(Dw)), dw$y), check.attributes = FALSE)

# 9. The methods dispatch through the package namespace
q9 <- qr(D1)
expect_equal(XtX::qr.coef(q9, d1$y), qr.coef(q9, d1$y))

# Roborev 1272 regressions -------------------------------------------------

# 4. The dense fallback computes Q products and fitted values from the
#    stored QR, without overflowing intermediates
D4 <- design_matrix(~ 0 + x, data.frame(x = 1e-200))
q4 <- qr(D4)
expect_false(is.null(q4$dense))
expect_true(is.finite(qr.qy(q4, 1e200)))
expect_equal(abs(qr.qy(q4, 1e200)), abs(drop(base::qr.qy(qr(as.matrix(D4)), 1e200))))
expect_equal(qr.fitted(q4, 3), 3)
expect_equal(qr.resid(q4, 3), 0)
expect_equal(abs(qr.Q(q4)), abs(base::qr.Q(qr(as.matrix(D4)))))

# 5. A residual ratio equal to tol keeps the column, as in qr()
D5 <- design_matrix(~ 0 + x, data.frame(x = c(1, 0, 0)))
expect_equal(qr(D5, tol = 1)$rank, qr(as.matrix(D5), tol = 1)$rank)
expect_equal(qr(D5, tol = 1)$rank, 1L)

# Base R's QR functions (which do not dispatch: code in other packages calls
# them) on the factorization of a design: qr.R() reads R, the others the
# compact Householder form, formed when first needed, with the pivot and
# rank of the object and a positive diagonal
set.seed(11)
db <- data.frame(y = rnorm(60), x = rnorm(60), z = runif(60), f = gl(3, 20), w = runif(60))
Db <- design_matrix(y ~ x * f + z, db)
Xb <- as.matrix(Db)
qb <- qr(Db)
fb <- lm(y ~ x * f + z, db)
expect_true(is.qr(qb))
expect_inherits(qb, "xtx_qr")
expect_identical(base::qr.R(qb), qb$R)
expect_true(is.null(qb$qr$src$compact)) # qr.R() formed nothing
expect_equal(chol2inv(base::qr.R(qb)), solve(crossprod(Xb)), check.attributes = FALSE)
expect_equal(base::qr.coef(qb, db$y), coef(fb))
expect_false(is.null(qb$qr$src$compact)) # formed, and kept
expect_equal(base::qr.fitted(qb, db$y), fitted(fb), check.attributes = FALSE)
expect_equal(base::qr.resid(qb, db$y), residuals(fb), check.attributes = FALSE)
expect_equal(qr.solve(qb, db$y), coef(fb))
k <- qb$rank
expect_equal(base::qr.qty(qb, db$y)[seq_len(k)], drop(XtX::qr.qty(qb, db$y)))
expect_equal(base::qr.Q(qb), XtX::qr.Q(qb), check.attributes = FALSE)
expect_equal(base::qr.Q(qb) %*% base::qr.R(qb), Xb[, qb$pivot], check.attributes = FALSE)
expect_equal(base::qr.X(qb), Xb, check.attributes = FALSE)
expect_equal(base::qr.qy(qb, base::qr.qty(qb, db$y)), db$y)
expect_equal(dim(base::qr.Q(qb, complete = TRUE)), c(60L, 60L))
expect_equal(dim(base::qr.R(qb, complete = TRUE)), dim(Xb))
expect_equal(base::qr.R(qb, complete = TRUE)[seq_len(ncol(Xb)), ], qb$R, check.attributes = FALSE)
# weighted, as a fit scales the rows
qw <- qr(sqrt(db$w) * Db)
expect_equal(base::qr.coef(qw, sqrt(db$w) * db$y), coef(lm(y ~ x * f + z, db, weights = w)))
# aliased columns: NA coefficients, as base R; R's block for them is zero
da <- transform(db, x2 = 2 * x)
Da <- design_matrix(y ~ x + x2 + f, da)
qa <- qr(Da)
qa0 <- qr(as.matrix(Da))
expect_equal(qa$rank, qa0$rank)
expect_equal(base::qr.coef(qa, da$y), qr.coef(qa0, da$y))
expect_equal(base::qr.fitted(qa, da$y), qr.fitted(qa0, da$y), check.attributes = FALSE)
expect_equal(
    base::qr.R(qa, complete = TRUE)[(qa$rank + 1):ncol(Da), qa$rank + 1, drop = FALSE] * 0,
    base::qr.R(qa, complete = TRUE)[(qa$rank + 1):ncol(Da), qa$rank + 1, drop = FALSE]
)
# a saturated design (n == p), which LINPACK would read past a p x p matrix
Ds <- design_matrix(~f, data.frame(f = gl(4, 1)))
ys <- c(1, 4, 2, 8)
expect_equal(base::qr.coef(qr(Ds), ys), solve(as.matrix(Ds), ys))
qs <- qr(Ds)
expect_equal(base::qr.Q(qs) %*% base::qr.R(qs), as.matrix(Ds)[, qs$pivot], check.attributes = FALSE)
# badly conditioned (a variable far from zero): Householder accuracy
dc <- transform(db, x = x + 1e7)
expect_equal(base::qr.coef(qr(design_matrix(y ~ x + f, dc)), dc$y), coef(lm(y ~ x + f, dc)), tolerance = 1e-9)
# the dense fallback hands base R its own QR
expect_identical(q4$qr, q4$dense$qr)
expect_equal(base::qr.coef(q4, 3), qr.coef(qr(as.matrix(D4)), 3))
# the stand-ins: R within the first p rows, the rest formed; a copy on assignment
P <- qr(Db)$qr
expect_equal(dim(P), dim(Xb))
expect_equal(P[1:3, 2:4], qb$R[1:3, 2:4])
expect_true(is.matrix(within(list(P = P), P[1, 1] <- 0)$P))
expect_true(is.matrix(as.matrix(P)))
expect_equal(length(as.double(qr(Db)$qraux)), ncol(Db))
# serialisation keeps them working
f_rds <- tempfile()
saveRDS(qr(Db), f_rds)
expect_equal(base::qr.coef(readRDS(f_rds), db$y), coef(fb))
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    DBI::dbWriteTable(con, "db", db)
    Rb <- design_matrix(y ~ x * f + z, con, table = "db")
    qrb <- qr(Rb)
    expect_equal(chol2inv(base::qr.R(qrb)), solve(crossprod(Xb)), check.attributes = FALSE)
    expect_error(base::qr.coef(qrb, db$y), "remote")
    DBI::dbDisconnect(con)
}

## X'Y can overflow or underflow when the result fits.
for (x in c(1e100, 1e-100)) {
    y <- if (x > 1) 1e220 else 1e-230
    q <- qr(design_matrix(~ 0 + x, data.frame(x = rep(x, 4))))
    Y <- cbind(a = rep(y, 4), b = 1, c = 0)
    expect_equal(as.numeric(qr.coef(q, Y)) / c(y / x, 1 / x, 1), c(1, 1, 0))
    expect_equal(qr.fitted(q, Y)[, 1] / y, rep(1, 4))
    expect_equal(as.numeric(qr.qty(q, Y)) / c(y, 1, 1), c(2, 2, 0))
    expect_equal(qr.qy(q, Y[1, , drop = FALSE])[, 1] / y, rep(0.5, 4))
    expect_true(max(abs(qr.resid(q, Y[, 1]) / y)) < 1e-12)
}
y <- c(1e220, 1e-230, 0, 7)
q <- qr(design_matrix(~ 0 + f, data.frame(f = factor(1:4))))
for (op in list(qr.coef, qr.fitted, qr.qty, qr.qy)) {
    expect_identical(as.numeric(op(q, y)), y)
}
## The dense fallback solves with X directly, so keep the original scale.
q <- qr(design_matrix(~ 0 + x, data.frame(x = rep(1e-250, 4))))
expect_equal(as.numeric(qr.coef(q, rep(1e-125, 4))) / 1e125, 1)
