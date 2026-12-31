if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("DuckDB is not installed")
source("helpers.R")
library(XtX)

robust <- function(X, y, cl) {
    G <- crossprod(X)
    r <- crossprod(X, y)
    V <- solve(G)
    b <- V %*% r
    e <- y - X %*% b
    h <- rowSums((X %*% V) * X)
    hc1 <- V %*% crossprod(X * e) %*% V
    hc3 <- V %*% crossprod(X * (e / (1 - h))) %*% V
    cr0 <- V %*% crossprod(rowsum(X * e, cl)) %*% V
    list(b = b, hc1 = hc1, hc3 = hc3, cr0 = cr0)
}

logit <- function(X, y, steps = 25) {
    b <- numeric(ncol(X))
    for (i in seq_len(steps)) {
        m <- with(X, plogis(X %*% b))
        b <- b + solve(crossprod(X, X * (m * (1 - m))), crossprod(X, y - m))
    }
    b
}

set.seed(71)
d <- data.frame(x = rnorm(120), f = rep(letters[1:3], 40), g = rep(letters[4:5], 60),
                cl = rep(1:6, 20), y = rbinom(120, 1, .5), w = runif(120, .5, 2))
d$id <- seq_len(nrow(d))
d$cl2 <- rep(1:5, 24)
d$cell <- (d$cl - 1L) * 5L + d$cl2
con <- test_con()
DBI::dbWriteTable(con, "dispatch_data", d, overwrite = TRUE)
cases <- list(
    square = quote(colSums(X^2)), product = quote(colSums(X * X)), abs = quote(colSums(abs(X))),
    add = quote(colSums(X + 1)), subtract = quote(colSums(X - 1)), compare = quote(colSums(X > 0)),
    leverage = quote(sum(rowSums((X %*% V) * X))),
    grouped = quote(crossprod(rowsum(X * w, cl))),
    residual = quote(crossprod(rowsum(y - X %*% b, cl))),
    vector = quote(crossprod(X * as.vector(y - X %*% b))),
    concatenate = quote(crossprod(X * c(y - X %*% b))),
    sweep = quote(colSums(sweep(X, 2, colMeans(X)))),
    bind = quote({ Z <- cbind(X, y); crossprod(Z, Z * w) }),
    poisson = quote(crossprod(X, X * (w * exp(X %*% b + w)))),
    nb = quote(crossprod(X, X * (w * exp(X %*% b) / (1 + exp(X %*% b) / 2)))),
    probit = quote(crossprod(X, with(X, pnorm(X %*% b) * dnorm(X %*% b)))),
    cloglog = quote(crossprod(X, 1 - exp(-exp(X %*% b)))),
    threshold = quote(crossprod(X, with(X, ifelse(y > 0, pmax(w, 1), 0)))),
    qr = quote(qr.coef(qr(X), y)), logit = quote(logit(X, y, 3)),
    robust = quote(robust(X, y, cl))
)
run <- function(X, y, w, cl, expr) {
    V <- solve(crossprod(X))
    b <- rep(.1, ncol(X))
    eval(expr)
}
for (fo in list(y ~ x, y ~ x + f, y ~ x + f + g, y ~ x * f, y ~ 0 + f + x, y ~ f/x)) {
    A <- model.matrix(fo, d)
    M <- design_matrix(fo, d)
    D <- design_matrix(fo, con, table = "dispatch_data")
    ## The dense oracle handles R's n by 1 residuals and weighted products explicitly.
    dense <- function(X, y, w, cl, key) {
        V <- solve(crossprod(X))
        b <- rep(.1, ncol(X))
        eta <- drop(X %*% b)
        if (key == "bind") return(crossprod(cbind(X, y), w * cbind(X, y)))
        if (key == "poisson") return(crossprod(X, X * (w * exp(eta + w))))
        if (key == "nb") return(crossprod(X, X * (w * exp(eta) / (1 + exp(eta) / 2))))
        if (key == "logit") {
            b <- numeric(ncol(X))
            for (i in 1:3) {
                m <- drop(plogis(X %*% b))
                b <- b + solve(crossprod(X, X * (m * (1 - m))), crossprod(X, y - m))
            }
            return(b)
        }
        if (key == "robust") {
            b <- V %*% crossprod(X, y)
            S <- X * drop(y - X %*% b)
            h <- diag(X %*% V %*% t(X))
            sandwich <- function(z) V %*% crossprod(z) %*% V
            return(list(b = b, hc1 = sandwich(S), hc3 = sandwich(S / (1 - h)), cr0 = sandwich(rowsum(S, cl))))
        }
        if (key == "probit") return(crossprod(X, pnorm(eta) * dnorm(eta)))
        if (key == "threshold") return(crossprod(X, ifelse(y > 0, pmax(w, 1), 0)))
        eval(cases[[key]])
    }
    for (key in names(cases)) {
        ref <- dense(A, d$y, d$w, d$cl, key)
        for (backend in c("memory", "remote")) {
            got <- tryCatch(if (backend == "memory") run(M, d$y, d$w, d$cl, cases[[key]]) else
                run(D, with(D, y), with(D, w), with(D, cl), cases[[key]]), error = identity)
            info <- paste(deparse(fo), backend, key, if (inherits(got, "error")) conditionMessage(got))
            if (key == "qr" && !inherits(got, "error")) attr(got, "moments") <- NULL
            expect_equal(got, ref, tolerance = 1e-8, info = info)
        }
    }
}
## The three groupings correspond to two clusters and their intersections.
## Storing the joint key avoids assuming a row order on the database.
two_way <- function(X, y, cl, cl2, cell) {
    V <- solve(crossprod(X))
    e <- as.vector(y - X %*% (V %*% crossprod(X, y)))
    meat <- function(k) crossprod(rowsum(X * e, k))
    V %*% (meat(cl) + meat(cl2) - meat(cell)) %*% V
}
fo <- y ~ x + f
A <- model.matrix(fo, d)
M <- design_matrix(fo, d)
D <- design_matrix(fo, con, table = "dispatch_data")
ref <- two_way(A, d$y, d$cl, d$cl2, d$cell)
expect_equal(two_way(M, d$y, d$cl, d$cl2, d$cell), ref)
expect_equal(two_way(D, with(D, y), with(D, cl), with(D, cl2), with(D, cell)), ref)

demean <- function(X, y, cl) {
    g <- design_groups(X, cl)
    y - g %*% design_statistic(y, "mean", by = g)
}
centered <- d$y - ave(d$y, d$cl)
expect_equal(as.vector(demean(M, d$y, d$cl)), centered)
z <- as.data.frame(demean(D, with(D, y), with(D, cl)), keep = "id")
expect_equal(z[order(z$id), 2L], centered)

## Score rows in another table in shuffled order using the training design's covariance.
fit <- lm(fo, data = d)
new <- transform(d[1:18, ], x = x - .35)
DBI::dbWriteTable(con, "new_rows", new[sample(nrow(new)), ], overwrite = TRUE)
variance <- function(X, V) rowSums((X %*% V) * X)
V <- solve(crossprod(A))
want <- variance(model.matrix(fo, new), V)
expect_equal(unname(variance(design_matrix(fit, newdata = new), V)), unname(want))
pred <- variance(design_matrix(fit, newdata = con, table = "new_rows"), V)
z <- as.data.frame(pred, keep = "id")
expect_equal(z$id[order(z$id)], new$id)
expect_equal(z[order(z$id), 2L], unname(want))

## Exercise Gram products independently of solves for rank-deficient designs.
gram <- function(X, w) crossprod(X, X * w)
for (coding in c("contr.sum", "contr.helmert")) {
    contrast <- list(f = coding)
    ref <- gram(model.matrix(fo, d, contrasts.arg = contrast), d$w)
    local_X <- design_matrix(fo, d, contrasts.arg = contrast)
    db_X <- design_matrix(fo, con, table = "dispatch_data", contrasts.arg = contrast)
    expect_equal(gram(local_X, d$w), ref, info = coding)
    expect_equal(gram(db_X, with(db_X, w)), ref, info = coding)
}
## Only one factor level occurs on these rows. Keep the training columns.
i <- d$f == "a"
part <- D[DBI::SQL("f = 'a'"), ]
expect_equal(gram(M[i, ], d$w[i]), gram(A[i, ], d$w[i]))
expect_equal(gram(part, with(part, w)), gram(A[i, ], d$w[i]))

d$x[c(2L, 8L)] <- NA_real_
DBI::dbWriteTable(con, "incomplete", d, overwrite = TRUE)
fo_missing <- y ~ x + I(2 * x)
keep <- !is.na(d$x)
ref <- gram(model.matrix(fo_missing, d[keep, ]), d$w[keep])
local_X <- design_matrix(fo_missing, d, na.action = na.omit)
db_X <- design_matrix(fo_missing, con, table = "incomplete", na.action = na.omit)
expect_equal(gram(local_X, d$w[keep]), ref)
expect_equal(gram(db_X, with(db_X, w)), ref)

## Positional indexing assumes a stable row order. Bare stats distribution
## functions are not generics. Their with() alternatives are tested above.
unsupported <- list(
    rows = list(quote(D[1:3, ]), "remote rows have no order"),
    plogis = list(quote(plogis(with(D, x))), "[Nn]on-numeric argument"),
    pnorm = list(quote(pnorm(with(D, x))), "[Nn]on-numeric argument"),
    dnorm = list(quote(dnorm(with(D, x))), "[Nn]on-numeric argument")
)
for (case in unsupported) expect_error(eval(case[[1L]]), case[[2L]])
test_con_done(con)
