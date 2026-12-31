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
        b <- b + solve(crossprod(X, weights = m * (1 - m)), crossprod(X, y - m))
    }
    b
}

set.seed(71)
d <- data.frame(x = rnorm(120), f = rep(letters[1:3], 40), g = rep(letters[4:5], 60),
                cl = rep(1:6, 20), y = rbinom(120, 1, .5), w = runif(120, .5, 2))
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
    bind = quote(crossprod(cbind(X, y), weights = w)),
    poisson = quote(crossprod(X, weights = w * exp(X %*% b + w))),
    nb = quote(crossprod(X, weights = w * exp(X %*% b) / (1 + exp(X %*% b) / 2))),
    probit = quote(crossprod(X, with(X, pnorm(X %*% b) * dnorm(X %*% b)))),
    cloglog = quote(crossprod(X, 1 - exp(-exp(X %*% b)))),
    threshold = quote(crossprod(X, with(X, ifelse(y > 0, pmax(w, 1), 0)))),
    qr = quote(qr.coef(qr(X), y)), logit = quote(logit(X, y, 3)),
    robust = quote(robust(X, y, cl))
)
known <- list(memory = c("square","product","abs","add","subtract","compare","leverage","robust"),
              remote = c("square","product","abs","add","subtract","compare","leverage","robust",
                         "bind","vector","concatenate","residual","grouped","sweep"))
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
        for (backend in names(known)) {
            got <- tryCatch(if (backend == "memory") run(M, d$y, d$w, d$cl, cases[[key]]) else
                run(D, with(D, y), with(D, w), with(D, cl), cases[[key]]), error = identity)
            info <- paste(deparse(fo), backend, key, if (inherits(got, "error")) conditionMessage(got))
            if (key == "qr" && !inherits(got, "error")) attr(got, "moments") <- NULL
            if (key %in% known[[backend]]) expect_true(inherits(got, "error"), info = info)
            else expect_equal(got, ref, tolerance = 1e-8, info = info)
        }
    }
}
unsupported <- list(rows = quote(D[1:3, ]), plogis = quote(plogis(with(D, x))),
                    pnorm = quote(pnorm(with(D, x))), dnorm = quote(dnorm(with(D, x))))
for (expr in unsupported) expect_error(eval(expr))
test_con_done(con)
