if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("DuckDB is not installed")
source("helpers.R")
library(XtX)

ridge_path <- function(X, y, lambdas, logistic = FALSE) {
    G <- crossprod(X)
    r <- crossprod(X, y)
    P <- diag(ncol(X))
    P[1, 1] <- 0
    lapply(lambdas, function(lambda) {
        if (!logistic) return(solve(G + lambda * P, r))
        ## At b = 0, p = 1/2. Reuse the intercept column of G for X'1.
        b <- solve(G / 4 + lambda * P, r - G[, 1, drop = FALSE] / 2)
        for (i in 1:6) {
            m <- 1 / (1 + exp(-as.vector(X %*% b)))
            H <- crossprod(X, X * (m * (1 - m)))
            b <- solve(H + lambda * P, r - crossprod(X, m) + H %*% b)
        }
        b
    })
}

location_scale <- function(X1, X2, y, b) {
    j <- seq_len(ncol(X1))
    e <- y - as.vector(X1 %*% b[j])
    s <- as.vector(X2 %*% b[-j])
    q <- exp(-2 * s)
    u1 <- e * q
    u2 <- e * u1 - 1
    w <- -2 * u1
    H11 <- crossprod(X1, X1 * (-q))
    H12 <- crossprod(X1, X2 * w)
    H22 <- crossprod(X2, X2 * (-2 * e * u1))
    list(value = sum(-s - (log(2 * pi) + e * u1) / 2),
         score = rbind(crossprod(X1, u1), crossprod(X2, u2)),
         H = rbind(cbind(H11, H12), cbind(t(H12), H22)))
}

spline_path <- function(X, y, S, lambdas) {
    G <- crossprod(X)
    r <- crossprod(X, y)
    lapply(lambdas, function(lambda) {
        A <- G + lambda * S
        list(b = solve(A, r), edf = sum(diag(solve(A, G))))
    })
}

set.seed(197)
n <- 96L
d <- data.frame(x = runif(n, -1, 1), z = rnorm(n), f = rep(letters[1:3], n / 3),
                y = rnorm(n), hit = rbinom(n, 1, .4))
## Store the basis in the table. Penalise second differences of its coefficients.
basis <- splines::bs(d$x, df = 5)
d[paste0("b", 1:5)] <- as.data.frame(basis)
old <- options(xtx.threads = 1L)
con <- test_con()
DBI::dbWriteTable(con, "models", d)
fo <- ~ x + z + f
fs <- ~ b1 + b2 + b3 + b4 + b5 + f
A <- model.matrix(fo, d)
B <- model.matrix(fs, d)
S <- matrix(0, ncol(B), ncol(B))
S[2:6, 2:6] <- crossprod(diff(diag(6), differences = 2)[, -1])
lambdas <- c(.05, .6, 4)
beta <- c(.2, -.1, .15, -.2, -.1, .1)

## Two distinct designs over the very same rows, sharing only the intercept.
fit <- function(X, Z, y, hit, spline_y = y) {
    list(gaussian = ridge_path(X, y, lambdas),
         logistic = ridge_path(X, hit, lambdas, logistic = TRUE),
         likelihood = location_scale(X[, c(1, 2, 4, 5)], X[, c(1, 3)], y, beta),
         spline = spline_path(Z, spline_y, S, lambdas))
}
ref <- fit(A, B, d$y, d$hit)
mem <- fit(design_matrix(fo, d), design_matrix(fs, d), d$y, d$hit)
D <- design_matrix(fo, con, table = "models")
Z <- design_matrix(fs, con, table = "models")
## SQL columns belong to the design that produced them.
db <- fit(D, Z, with(D, y), with(D, hit), with(Z, y))
for (k in names(ref)) {
    expect_equal(mem[[k]], ref[[k]], tolerance = 1e-9, info = paste("memory", k))
    expect_equal(db[[k]], ref[[k]], tolerance = 1e-9, info = paste("DuckDB", k))
}

## Independent checks of stationarity and the trace of the dense smoother.
for (i in seq_along(lambdas)) {
    for (model in c("gaussian", "logistic")) {
        b <- ref[[model]][[i]]
        eta <- A %*% b
        e <- if (model == "logistic") d$hit - plogis(eta) else d$y - eta
        expect_true(max(abs(crossprod(A, e) - lambdas[i] * c(0, b[-1]))) < 1e-9)
    }
    V <- solve(crossprod(B) + lambdas[i] * S)
    b <- ref$spline[[i]]$b
    expect_true(max(abs(crossprod(B, d$y - B %*% b) - lambdas[i] * S %*% b)) < 1e-9)
    expect_equal(ref$spline[[i]]$edf, sum(diag(B %*% V %*% t(B))), tolerance = 1e-10)
}

## Central differences of an independent scalar log likelihood, including
## all entries of the mixed block. Residuals of both signs exercise signed w.
X1 <- A[, c(1, 2, 4, 5)]
X2 <- A[, c(1, 3)]
ll <- function(b) sum(dnorm(d$y, X1 %*% b[1:4], exp(X2 %*% b[5:6]), log = TRUE))
expect_equal(ref$likelihood$value, ll(beta), tolerance = 1e-12)
expect_true(prod(range(d$y - X1 %*% beta[1:4])) < 0)
h <- 5e-5
step <- h * diag(length(beta))
for (i in seq_along(beta)) {
    a <- beta + step[, i]
    b <- beta - step[, i]
    g <- (ll(a) - ll(b)) / (2 * h)
    expect_true(abs(ref$likelihood$score[i] - g) < 1e-5)
    for (j in seq_along(beta)) {
        v <- step[, j]
        H <- (ll(a + v) - ll(a - v) - ll(b + v) + ll(b - v)) / (4 * h^2)
        expect_true(abs(ref$likelihood$H[i, j] - H) < 5e-5)
    }
}
test_con_done(con)
options(old)
