if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    logit <- function(X, b, y, offset, a) {
        eta <- as.vector(X %*% b) + offset
        p <- plogis(eta)
        q <- plogis(-eta)
        correction <- log1p(exp(-abs(eta)))
        loss <- a * (y * (pmax(-eta, 0) + correction) + (1 - y) * (pmax(eta, 0) + correction))
        u <- a * ((1 - y) * p - y * q)
        w <- a * p * q
        list(value = sum(loss), gradient = crossprod(X, u), hessian = crossprod(X, X * w))
    }
    ## Independent dense reference. Keep the small probability on both tails.
    reference <- function(X, b, y, offset, a) {
        eta <- as.vector(X %*% b) + offset
        z <- (1 - 2 * y) * eta
        t <- exp(-abs(eta))
        list(
            value = sum(a * (pmax(z, 0) + log1p(t))),
            gradient = as.vector(crossprod(X, a * (1 - 2 * y) * plogis(z))),
            hessian = unname(crossprod(X, X * (a * t / (1 + t)^2)))
        )
    }
    check <- function(got, ref) {
        expect_identical(names(got), names(ref))
        for (name in names(ref)) {
            expect_identical(typeof(got[[name]]), "double")
            expect_identical(attributes(got[[name]]), attributes(ref[[name]]))
            expect_equal(got[[name]], ref[[name]], tolerance = 1e-11, info = name)
        }
        if ("hessian" %in% names(got)) expect_identical(got$hessian, t(got$hessian))
    }

    ## Non-divisible row count and changing values across calls. Mutating
    ## the caller's copy of fixed data must leave the prepared step alone.
    set.seed(171)
    n <- 4099L
    d <- data.frame(x = rnorm(n), f = factor(sample(letters[1:5], n, TRUE)))
    M <- model.matrix(~ x * f, d)
    b <- seq(-0.3, 0.3, length.out = ncol(M))
    offset <- rnorm(n, sd = 0.2)
    y <- sample(0:1, n, TRUE)
    a <- sample(0:3, n, TRUE)
    ref <- reference(M, b, y, offset, a)
    ## Use the exact function supplied to design_prepare on a plain matrix. Base R
    ## returns a one-column matrix for the score and keeps column labels.
    plain <- logit(M, b, y, offset, a)
    plain$gradient <- as.vector(plain$gradient)
    plain$hessian <- unname(plain$hessian)
    for (X in list(M, design_matrix(M), design_matrix(~ x * f, d))) {
        fixed <- list(y = y)
        step <- design_prepare(logit, X, fixed, coefficients = "b", rows = c("offset", "a"))
        fixed$y[] <- 1L - fixed$y
        if (is.matrix(X)) X[1, 1] <- 1e6
        first <- step(a = a, offset = offset, b = b)
        check(first, plain)
        check(first, ref)
        for (out in list("value", "gradient", "hessian", c("gradient", "value"),
                         c("hessian", "value"), c("gradient", "hessian"), rev(names(ref)))) {
            check(step(b = b, offset = offset, a = a, outputs = out), ref[out])
        }
        trial <- b - 0.01 * solve(first$hessian, first$gradient)
        check(step(b = trial, a = a, offset = offset), reference(M, trial, y, offset, a))
        check(step(b = b, a = a, offset = -offset), reference(M, b, y, -offset, a))
        check(step(b = b, a = 2 * a, offset = offset), reference(M, b, y, offset, 2 * a))
        check(first, ref)
        first$gradient[] <- 0
        first$hessian[] <- 0
        expect_error(step(b = matrix(b), offset = offset, a = a))
        expect_error(step(b = b, offset = matrix(offset), a = a))
        expect_error(step(b = b, offset = offset, a = matrix(a)))
    }

    ## These reductions depend only on row inputs. No coefficient vector
    ## is required, even when all inputs are fixed at preparation.
    products <- function(X, w, y) {
        list(gram = crossprod(X, X * w), score = crossprod(X, y), total = sum(y))
    }
    signed <- rep_len(c(1, -2, 0, 3), n)
    response <- seq(-1, 2, length.out = n)
    expected <- products(M, signed, response)
    expected$gram <- unname(expected$gram)
    expected$score <- as.vector(expected$score)
    invalid <- rep(NaN, n)
    for (X in list(M, design_matrix(M), design_matrix(~ x * f, d))) {
        step <- design_prepare(products, X, coefficients = NULL, rows = c("w", "y"))
        check(step(y = response, w = signed), expected)
        for (out in list(c("score", "gram"), c("total", "score"), "gram", "score", "total")) {
            got <- step(y = if (identical(out, "gram")) invalid else response,
                        w = if ("gram" %in% out) signed else invalid, outputs = out)
            check(got, expected[out])
            if ("gram" %in% out) expect_identical(got$gram, t(got$gram))
        }
        expect_error(step(w = invalid, y = response, outputs = "gram"))
        expect_error(step(w = signed, y = invalid, outputs = "score"))
        expect_error(step(w = signed, y = response, b = b))
        expect_error(design_prepare(products, X, rows = c("w", "y")))
        fixed_step <- design_prepare(products, X, coefficients = NULL, fixed = list(y = response, w = signed))
        check(fixed_step(), expected)
    }

    ## Independent decimal references for exp(-x), rounded to binary64.
    ## Above 40 the corrections in log1p(t), t/(1+t), t/(1+t)^2 are
    ## below one ulp. An absolute tolerance would accept an incorrect zero.
    tail <- c(4.248354255291589e-18, 3.720075976020836e-44, 9.859676543759771e-305)
    for (outcome in 0:1) {
        one <- design_prepare(logit, matrix(1), fixed = list(y = outcome), rows = c("offset", "a"))
        for (sign in c(-1, 1)) {
            for (i in seq_along(tail)) {
                eta <- sign * c(40, 100, 700)[i]
                got <- one(b = eta, offset = 0, a = 1)
                small <- (outcome == 1) == (sign == 1)
                want <- c(if (small) tail[i] else abs(eta),
                          (1 - 2 * outcome) * (if (small) tail[i] else 1), tail[i])
                ratio <- unlist(got, use.names = FALSE) / want
                expect_true(all(abs(ratio - 1) <= 8 * .Machine$double.eps))
            }
            got <- one(b = 1000 * sign, offset = 0, a = 1)
            expect_equal(got$value, if (sign == 1 - 2 * outcome) 1000 else 0)
            expect_equal(got$gradient, (sign > 0) - outcome)
            expect_equal(got$hessian, matrix(0))
        }
    }
    literal <- function(X, b) {
        eta <- as.vector(X %*% b)
        p <- plogis(eta)
        w <- p * (1 - p)
        list(hessian = crossprod(X, X * w))
    }
    rounded <- design_prepare(literal, matrix(1))
    expect_identical(rounded(b = 40)$hessian, matrix(0))
    expect_identical(rounded(b = 40), literal(matrix(1), 40))

    ## Change coefficient and output names, declaration order and objective.
    poisson <- function(X, beta, y) {
        z <- drop(X %*% beta)
        mu <- exp(z)
        return(list(curvature = crossprod(X, mu * X), cost = sum(mu - y * z), score = crossprod(X, mu - y)))
    }
    pois <- design_prepare(poisson, M, coefficients = "beta", rows = "y")
    eta <- drop(M %*% b)
    mu <- exp(eta)
    z <- pois(beta = b, y = a)
    ordinary <- poisson(M, b, a)
    ordinary$curvature <- unname(ordinary$curvature)
    ordinary$score <- as.vector(ordinary$score)
    check(z, ordinary)
    check(z, list(curvature = unname(crossprod(M, M * mu)), cost = sum(mu - a * eta),
                  score = as.vector(crossprod(M, mu - a))))
    h <- 1e-5
    dir <- seq_along(b) / length(b)
    plus <- pois(beta = b + h * dir, y = a)
    minus <- pois(beta = b - h * dir, y = a)
    expect_equal((plus$cost - minus$cost) / (2 * h), sum(dir * z$score), tolerance = 1e-8)
    expect_equal((plus$score - minus$score) / (2 * h), drop(z$curvature %*% dir), tolerance = 1e-8)

    ## Dormant roots cannot introduce domain errors. Shapes still matter.
    reductions <- function(X, b, x, w) {
        z <- as.vector(X %*% b)
        list(cost = sum(abs(z)), score = crossprod(X, log(x)), info = crossprod(X, X * w))
    }
    A <- cbind(1, c(-1, 2, 3))
    w <- c(1, 0, -2)
    run <- design_prepare(reductions, A, rows = c("x", "w"))
    cost <- sum(abs(drop(A %*% c(1, 2))))
    info <- unname(crossprod(A, A * w))
    expect_error(run(b = 1:2, x = -1:-3, w = w), "domain|non-finite")
    check(run(b = 1:2, x = -1:-3, w = w, outputs = c("info", "cost")), list(info = info, cost = cost))
    check(run(b = 1:2, x = c(NA, NaN, Inf), w = w, outputs = "cost"), list(cost = cost))
    expect_error(run(b = 1:2, x = 1:2, w = w, outputs = "cost"))
    expect_error(run(b = 1:2, x = 1:3, w = w, outputs = "unknown"))
    expect_error(run(b = 1:2, x = 1:3, w = w, outputs = c("cost", "cost")))
    expect_error(run(b = 1:2, x = 1:3, w = w, outputs = character()))
    expect_error(run(b = 1:2, x = 1:3, w = w, outputs = NA_character_))
    expect_error(run(b = 1:2, x = 1:3))
    expect_error(run(b = 1:2, x = 1:3, w = w, extra = 1))
    expect_error(run(b = 1:2, x = 1:3, w = w, w = w))
    expect_error(run(1:2, x = 1:3, w = w))
    expect_error(run(b = 1:3, x = 1:3, w = w))
    expect_error(run(b = c(NA, 1), x = 1:3, w = w))
    expect_error(run(b = matrix(1:2, 1), x = 1:3, w = w))
    expect_error(run(b = 1:2, x = matrix(1:3, 1), w = w))
    expect_error(run(b = 1:2, x = 1:3, w = letters[1:3]))
    check(run(b = 1:2, x = 1:3, w = w),
          list(cost = cost, score = as.vector(crossprod(A, log(1:3))), info = info))

    fixed <- design_prepare(reductions, A, fixed = list(x = c(Inf, NA, 2)), rows = "w")
    check(fixed(b = 1:2, w = w, outputs = "cost"), list(cost = cost))
    expect_error(fixed(b = 1:2, w = w, outputs = "score"), "domain|non-finite")
    expect_error(fixed(b = 1:2, w = w, x = 1:3))
    expect_error(design_prepare(reductions, matrix(NA_real_), rows = c("x", "w")))
    expect_error(design_prepare(reductions, matrix(1, 0L, 2L), rows = c("x", "w")))
    expect_error(design_prepare(reductions, 2 * design_matrix(A), rows = c("x", "w")))
    expect_error(design_prepare(reductions, A, fixed = list(x = 1:2), rows = "w"))
    expect_error(design_prepare(reductions, A, fixed = list(1:3), rows = "w"))
    expect_error(design_prepare(reductions, A, fixed = list(x = 1:3), rows = c("w", "x")))
    expect_error(design_prepare(reductions, A, rows = c("x", "x", "w")))
    expect_error(design_prepare(reductions, A, rows = c("b", "x", "w")))
    expect_error(design_prepare(reductions, A, coefficients = c("b", "c"), rows = c("x", "w")))
    expect_error(design_prepare(reductions, A, rows = c("x", "w", "outputs")))

    ## Preparation must inspect the function without invoking it or any
    ## helpers in its environment, even on an unused assignment.
    ambient <- 1:3
    called <- FALSE
    arbitrary <- function(z) {
        called <<- TRUE
        z
    }
    expect_error(design_prepare("not a function", A))
    expect_error(design_prepare(function(X, b = 1) list(value = sum(drop(X %*% b))), A))
    expect_error(design_prepare(function(X, b, ...) list(value = sum(drop(X %*% b))), A))
    expect_error(design_prepare(function(X, b, y) list(value = sum(drop(X %*% b))), A))
    expect_error(design_prepare(function(X, b) {
        z <- drop(X %*% b)
        called <<- TRUE
        list(value = sum(z))
    }, A))
    expect_error(design_prepare(function(X, b) {
        z <- drop(X %*% b)
        ignored <- arbitrary(z)
        list(value = sum(z))
    }, A))
    expect_error(design_prepare(function(X, b) {
        z <- drop(X %*% b)
        list(value = sum(z + ambient))
    }, A))
    expect_error(design_prepare(function(X, b) {
        z <- drop(X %*% b)
        list(value = sum(ifelse(z, 1, 2)))
    }, A))
    expect_error(design_prepare(function(X, b) {
        z <- drop(X %*% b)
        list(value = sum(z[1]))
    }, A))
    expect_error(design_prepare(function(X, b) {
        z <- drop(X %*% b)
        z <- exp(z)
        list(value = sum(z))
    }, A))
    expect_error(design_prepare(function(X, b) {
        z <- drop(X %*% b)
        list(value = sum(z), value = crossprod(X, z))
    }, A))
    sums <- function(X, b) {
        z <- drop(X %*% b)
        list(value = sum(z), other = sum(exp(z)))
    }
    expect_equal(design_prepare(sums, A)(b = 1:2), sums(A, 1:2))
    expect_error(design_prepare(function(X, b) {
        z <- drop(X %*% b)
        list(sum(z))
    }, A))
    masked <- local({
        exp <- arbitrary
        function(X, b) {
            z <- drop(X %*% b)
            list(value = sum(exp(z)))
        }
    })
    expect_error(design_prepare(masked, A))
    expect_false(called)
})

## Choosing the Hessian must not change the projection arithmetic.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    d <- data.frame(x1 = rep(1, 30), x2 = 1, x3 = 1, x4 = 1)
    X <- design_matrix(~ x1 + x2 + x3 + x4, d)
    b <- c(1, 1e16, -1e16, 0, 0)
    products <- function(X, b) {
        z <- as.vector(X %*% b)
        list(v = sum(exp(z)), H = crossprod(X, X * 1))
    }
    step <- XtX::design_prepare(products, X)
    expect_identical(step(b = b, outputs = "v")$v, step(b = b)$v)
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    logistic <- function(X, b, y) {
        eta <- as.vector(X %*% b)
        p <- plogis(eta)
        q <- plogis(-eta)
        list(gradient = crossprod(X, (1 - y) * p - y * q),
             hessian = crossprod(X, X * (p * q)))
    }
    X <- matrix(seq_len(10), 5)
    b <- c(0.1, -0.2)
    y <- c(0, 1, 0, 1, 1)
    reference <- logistic(X, b, y)
    step <- XtX::design_prepare(logistic, X, fixed = list(y = y))
    expect_equal(step(b = b)$gradient, as.vector(reference$gradient))
    expect_equal(step(b = b)$hessian, reference$hessian)
    scalar <- function(X, b) {
        z <- as.vector(X %*% b)
        list(value = sum(1), gradient = crossprod(X, z))
    }
    expect_error(XtX::design_prepare(scalar, X))
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    shared <- function(X, b, y) {
        eta <- as.vector(X %*% b)
        neg <- eta < 0
        base <- (1 - neg) - y
        t <- exp(-abs(eta))
        inv <- 1 / (1 + t)
        tail <- t * inv
        u <- base - (1 - 2 * neg) * tail
        w <- tail * inv
        list(value = sum(log1p(t) + base * eta), gradient = crossprod(X, u),
             hessian = crossprod(X, X * w))
    }
    M <- matrix(1, 1L, 1L)
    step <- design_prepare(shared, M, rows = "y")
    for (b in c(-40, 0, 40)) {
        y <- as.double(b > 0)
        ref <- unlist(shared(M, b, y))
        got <- unlist(step(b = b, y = y))
        expect_true(all(abs(got / ref - 1) < 1e-13))
        expect_equal(step(b = b, y = y, outputs = "gradient")$gradient / plogis(-abs(b)), 1 - 2 * y)
    }
    expect_error(design_prepare(function(X, b) list(n = sum(as.vector(X %*% b) < 0)), M))
})

## Both functions bind the snapshot taken before either was compiled.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    loss <- function(X, b, y) {
        r <- as.vector(X %*% b) - y
        list(value = sum(r * r))
    }
    score <- function(X, beta, y, w) {
        r <- as.vector(X %*% beta) - y
        list(gradient = crossprod(X, r * w))
    }
    X <- cbind(1, c(-2, 0, 1, 3))
    fixed <- list(y = c(1, 3, 2, 4))
    b <- c(1, 0.5)
    w <- c(2, 0, 1, 3)
    value <- loss(X, b, fixed$y)$value
    gradient <- as.vector(score(X, b, fixed$y, w)$gradient)
    owned <- design_own(X, fixed)
    X[] <- 0
    fixed$y[] <- 0
    objective <- design_prepare(loss, owned)
    derivative <- design_compile(score, fixed = "y", coefficients = "beta", rows = "w")(owned)
    expect_identical(objective(b = b)$value, value)
    expect_identical(derivative(beta = b, w = w)$gradient, gradient)
    expect_error(design_prepare(loss, owned, rows = "y"))
    expect_error(design_prepare(loss, owned, fixed = fixed))
    expect_error(design_compile(loss, fixed = "y")(owned, fixed = fixed))
    expect_error(design_prepare(score, owned, fixed = list(w = -1), coefficients = "beta"))
    expect_error(design_compile(score, fixed = c("w", "y"), coefficients = "beta")(owned))
    expect_error(design_own(owned))
    expect_error(design_own(X, list(X = fixed$y)), "distinct")
    expect_error(owned$.rows <- NULL)
    expect_error(design_own(list(X = X, Z = X[-1L, ])))
    expect_error(design_own(2 * design_matrix(X)))
    expect_error(design_own(X, list(fixed$y)))
    expect_error(design_own(X, list(y = fixed$y[-1L])))
})

## The owned matrix must outlive the caller. A restored closure has no
## live native pointer and must validate the matrix it uses instead.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    products <- function(X, b) {
        z <- as.vector(X %*% b)
        list(value = sum(z), gradient = crossprod(X, z))
    }
    X <- matrix(as.double(1:8), 4L, 2L)
    b <- c(2, -1)
    ref <- products(X, b)
    ref$gradient <- as.vector(ref$gradient)
    owned <- design_own(X)
    step <- design_prepare(products, owned)
    X[] <- NaN
    dim(X) <- c(2L, 4L)
    rm(X)
    invisible(gc())
    expect_identical(step(b = b), ref)
    restored <- unserialize(serialize(step, NULL))
    snapshot <- unserialize(serialize(owned, NULL))
    rm(step, owned)
    expect_identical(design_compile(products)(snapshot)(b = b), ref)
    invisible(gc())
    expect_identical(restored(b = b), ref)
    expect_identical(restored(b = -b)$gradient, -ref$gradient)

    ## A replacement matrix cannot inherit the snapshot's range check.
    owner <- environment(restored)
    owner$data$X[[1L]] <- matrix(1e308, 4L, 2L)
    expect_error(restored(b = b, outputs = "value"), "range|non-finite")
})

## Binding a named collection in a different order must permute widths
## too. Each grouping and any extra fixed data belong to that binding.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    d <- data.frame(x = 1:6, f = gl(3, 2))
    D <- design_matrix(~ x + f, d)
    Z <- matrix(as.double(1:12), 6L)
    y <- c(1, 2, -1, 3, 0, 4)
    w <- c(1, -1, 0, -2, 2, 1)
    key <- c(3L, 1L, 1L, 3L, 2L, 3L)
    calc <- function(D, Z, w, y) list(score = crossprod(D, w * y), other = crossprod(Z, y))
    meat <- function(score, other) list(V = crossprod(score, other))
    bind <- design_compile(calc, designs = c("D", "Z"), coefficients = NULL, fixed = c("w", "y"))
    ref <- bind(list(D = D, Z = Z), fixed = list(w = w, y = y), by = key)()
    snapshot <- design_own(list(Z = Z, D = D), list(y = y))
    D$vars$x[] <- 0
    Z[] <- 0
    y[] <- 0
    for (owned in list(snapshot, unserialize(serialize(snapshot, NULL)))) {
        extra <- list(w = w)
        step <- bind(owned, extra, by = key)
        extra$w[] <- 0
        expect_identical(step(), ref)
        grouped <- design_prepare(calc, owned, list(w = w), coefficients = NULL, by = key, then = meat)
        expect_equal(grouped(), meat(ref$score, ref$other))
        expect_equal(bind(owned, list(w = w))()$other, colSums(ref$other))
        expect_error(bind(owned, list(w = w), by = key[-1L]))
    }

    score <- function(A, y) list(s = crossprod(A, y))
    renamed <- design_compile(score, designs = "A", fixed = "y", coefficients = NULL)
    own <- design_own(diag(2), list(y = c(2, 1)))
    expect_identical(renamed(own)()$s, c(2, 1))
    expect_error(renamed(design_own(list(X = diag(2)), list(y = c(2, 1)))))
    expect_identical(design_prepare(function(X, y) list(s = crossprod(X, y)), own, coefficients = NULL)()$s, c(2, 1))
})

## Repeating the same row expression in three outputs should cost the
## same number of instructions as naming it once, for every output mask.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    named <- function(X, b, y) {
        eta <- as.vector(X %*% b)
        mu <- exp(eta - 0.5 * y)
        list(value = sum(mu), gradient = crossprod(X, mu), hessian = crossprod(X, X * mu))
    }
    repeated <- function(X, b, y) {
        eta <- as.vector(X %*% b)
        list(
            value = sum(exp(eta - 0.5 * y)),
            gradient = crossprod(X, exp(eta - 0.5 * y)),
            hessian = crossprod(X, X * exp(eta - 0.5 * y))
        )
    }
    instructions <- function(fun) {
        recipe <- XtX:::xtx_recipe_function(fun, "b", "y")
        recipe$ops
    }
    expect_identical(instructions(repeated), instructions(named))

    M <- cbind(1, c(-2, 0, 1, 3))
    X <- design_matrix(M)
    b <- c(0.2, -0.3)
    y <- c(1, 2, 0, -1)
    ref <- named(M, b, y)
    expect_equal(repeated(M, b, y), ref)
    ref$gradient <- as.vector(ref$gradient)
    ref$hessian <- unname(ref$hessian)
    for (fun in list(named, repeated)) {
        step <- XtX::design_prepare(fun, X, fixed = list(y = y))
        for (out in list(names(ref), "gradient", c("hessian", "value"))) {
            got <- step(b = b, outputs = out)
            expect_identical(names(got), out)
            expect_equal(got, ref[out], tolerance = 1e-12)
        }
    }
})

## One compilation, two data sets and two backends. Build each reference
## by splitting ordinary dense matrices before doing any reductions.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    moments <- function(X, b, y, w) {
        e <- y - as.vector(X %*% b)
        list(loss = sum(w * e * e), score = crossprod(X, w * e),
             gram = crossprod(X, X * w))
    }
    bind <- XtX::design_compile(moments, fixed = "y", rows = "w")
    b <- c(0.25, -0.5)
    products <- function(score, loss) {
        list(G = crossprod(score), H = crossprod(score, loss),
             K = crossprod(loss, score), L = crossprod(loss))
    }
    check <- function(X, response, by, weight, M, d) {
        step <- bind(X, fixed = list(y = response), by = by)
        keys <- sort(unique(d$cluster))
        score <- matrix(0, length(keys), ncol(M))
        gram <- array(0, c(length(keys), ncol(M), ncol(M)))
        loss <- numeric(length(keys))
        for (j in seq_along(keys)) {
            take <- d$cluster == keys[j]
            ref <- moments(M[take, , drop = FALSE], b, d$y[take], d$w[take])
            loss[j] <- ref$loss
            score[j, ] <- ref$score
            gram[j, , ] <- ref$gram
        }
        got <- step(b = b, w = weight)
        expect_identical(names(got), c("keys", "loss", "score", "gram"))
        expect_equal(got, list(keys = keys, loss = loss, score = score, gram = gram))
        expect_equal(step(b = b, w = weight, outputs = c("gram", "loss")), got[c("keys", "gram", "loss")])
        clustered <- bind(X, fixed = list(y = response), by = by, then = products)
        expected <- products(score, matrix(loss))
        expect_equal(clustered(b = b, w = weight), expected)
        for (out in list("G", "L", c("K", "H"))) {
            expect_equal(clustered(b = b, w = weight, outputs = out), expected[out])
        }
        expect_error(clustered(b = b, w = weight, outputs = "score"))

        ## Selecting G must leave the reduction with a domain error dormant.
        partial <- XtX::design_prepare(function(X, y) {
            list(score = crossprod(X, y), loss = sum(log(-abs(y) - 1)))
        }, X, fixed = list(y = response), coefficients = NULL, by = by, then = products)
        sums <- rowsum(M * d$y, d$cluster)
        expect_equal(partial(outputs = "G")$G, unname(crossprod(sums)))
        expect_error(partial(outputs = "H"))
    }
    for (n in c(7L, 10L)) {
        i <- seq_len(n)
        d <- data.frame(x = (i - n) / 4, y = i %% 3 + 0.5, w = (i %% 5 - 2) / 2,
                        cluster = rep_len(c(9L, -2L, 9L, 3L), n))
        M <- unname(model.matrix(~ x, d))
        X <- design_matrix(~ x, d)
        check(X, d$y, d$cluster, d$w, M, d)
        expect_error(bind(X, fixed = list(y = d$y), by = d$cluster[-1L]))
        expect_error(bind(X, fixed = list(y = d$y), by = replace(d$cluster, 1L, NA_integer_)))
        plain <- bind(X, fixed = list(y = d$y))
        ref <- moments(M, b, d$y, d$w)
        ref$score <- as.vector(ref$score)
        expect_equal(plain(b = b, w = d$w), ref)
        expect_error(bind(X, fixed = list(y = d$y), then = products))
        expect_error(bind(X, fixed = list(y = d$y), by = d$cluster,
                          then = function(gram) list(G = crossprod(gram))))
        expect_error(bind(X, fixed = list(y = d$y), by = d$cluster,
                          then = function(unknown) list(G = crossprod(unknown))))
        expect_error(bind(X, fixed = list(y = d$y), by = d$cluster,
                          then = function(score) list(G = crossprod(score, score * 2))))
    }
    if (requireNamespace("duckdb", quietly = TRUE)) {
        con <- DBI::dbConnect(duckdb::duckdb())
        on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
        DBI::dbExecute(con, "SET threads = 1")
        DBI::dbWriteTable(con, "observations", d)
        D <- design_matrix(~ x, con, table = "observations")
        check(D, "y", "cluster", "w", M, d)
        expect_equal(bind(D, fixed = list(y = "y"))(b = b, w = "w"), ref)
    }
})

## Differentiate only the dense Gaussian log density, including for the
## Hessian. A rectangular mixed block makes its orientation observable.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    location_scale <- function(X1, X2, b1, b2, y) {
        mu <- as.vector(X1 %*% b1)
        s <- as.vector(X2 %*% b2)
        e <- y - mu
        prec <- exp(-2 * s)
        u <- e * prec
        q <- e * u
        w <- -2 * u
        list(value = sum(-0.9189385332046727 - s - 0.5 * q),
             score1 = crossprod(X1, u), score2 = crossprod(X2, q - 1),
             H11 = crossprod(X1, X1 * (-prec)), H12 = crossprod(X1, X2 * w),
             H22 = crossprod(X2, X2 * (-2 * q)))
    }
    x <- seq(-1, 1, length.out = 13)
    A <- cbind(one = 1, x, square = x * x)
    B <- cbind(one = 1, wave = cos(2 * x))
    y <- sin(3 * x) + 0.2 * x
    theta <- c(0.1, 0.4, -0.3, -0.2, 0.15)
    ll <- function(t) {
        mu <- as.vector(A %*% t[1:3])
        sigma <- exp(as.vector(B %*% t[4:5]))
        sum(stats::dnorm(y, mean = mu, sd = sigma, log = TRUE))
    }
    bind <- XtX::design_compile(location_scale, designs = c("X1", "X2"),
                                   coefficients = c("b1", "b2"), fixed = "y")
    step <- bind(list(X1 = design_matrix(A), X2 = design_matrix(B)), fixed = list(y = y))
    z <- step(b1 = theta[1:3], b2 = theta[4:5])
    expect_equal(z$value, ll(theta), tolerance = 1e-12)
    expect_identical(dim(z$H12), c(3L, 2L))
    cluster <- rep_len(c(3L, 1L, 2L), length(y))
    mixed <- bind(list(X1 = A, X2 = B), fixed = list(y = y), by = cluster,
                  then = function(score2, score1) list(H12 = crossprod(score1, score2)))
    e <- y - as.vector(A %*% theta[1:3])
    u <- e * exp(-2 * as.vector(B %*% theta[4:5]))
    expected <- crossprod(rowsum(A * u, cluster), rowsum(B * (e * u - 1), cluster))
    expect_equal(mixed(b1 = theta[1:3], b2 = theta[4:5])$H12, unname(expected))

    score <- c(z$score1, z$score2)
    H <- rbind(cbind(z$H11, z$H12), cbind(t(z$H12), z$H22))
    directions <- diag(length(theta))
    for (j in seq_along(theta)) {
        d <- 1e-5 * directions[, j]
        g <- (ll(theta + d) - ll(theta - d)) / 2e-5
        expect_true(abs(score[j] - g) < 1e-7)
        for (k in seq_len(j)) {
            u <- 2e-4 * directions[, j]
            v <- 2e-4 * directions[, k]
            h <- (ll(theta + u + v) - ll(theta + u - v) -
                  ll(theta - u + v) + ll(theta - u - v)) / (4 * (2e-4)^2)
            expect_true(abs(H[j, k] - h) < 3e-6)
        }
    }
    expect_equal(H, t(H), tolerance = 1e-12)
})

if (requireNamespace("duckdb", quietly = TRUE)) local({
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbExecute(con, "SET threads = 1")
    d <- data.frame(x = rep(1, 6), g = rep(1:2, each = 3), y = c(1e16, 1, -1e16, -1e16, .25, 1e16))
    DBI::dbWriteTable(con, "obs", d)
    D <- design_matrix(~ 0 + x, con, table = "obs")
    scores <- function(X, y) list(score = crossprod(X, y), total = sum(y))
    products <- function(score) list(meat = crossprod(score))
    bind <- XtX::design_compile(scores, fixed = "y", coefficients = NULL)
    expect_error(design_own(D), "local")
    grouped <- bind(D, fixed = list(y = "y"), by = "g")
    expect_identical(grouped()$score, matrix(c(1, .25)))
    expect_identical(grouped(outputs = "total")$total, c(1, .25))
    step <- bind(D, fixed = list(y = "y"), by = "g", then = products)
    expect_identical(step()$meat, matrix(1.0625))
})

local({
    products <- function(X, w) list(score = crossprod(X, w), gram = crossprod(X, X * w))
    i <- 0:4098
    d <- data.frame(x = i %% 5 - 2, f = factor(i %% 11), g = factor(i %% 7))
    w <- i %% 9 - 4
    for (form in list(~ x + f + g, ~ 0 + f + x + g, ~ x * f + g)) {
        X <- design_matrix(form, d)
        M <- model.matrix(form, d)
        step <- XtX::design_prepare(products, X, rows = "w", coefficients = NULL)
        out <- step(w = w)
        expect_identical(out$score, as.vector(crossprod(M, w)))
        expect_identical(out$gram, unname(crossprod(M, M * w)))
        expect_identical(out$gram, step(w = w, outputs = "gram")$gram)
    }
})

if (isTRUE(.Machine$longdouble.digits > 53 && .Machine$longdouble.max.exp > 1024)) local({
    products <- function(X, w) list(g = crossprod(X, w), H = crossprod(X, X * w))
    d <- data.frame(f = factor(rep(c("a", "b"), each = 3)))
    X <- design_matrix(~ 0 + f, d)
    step <- XtX::design_prepare(products, X, rows = "w", coefficients = NULL)
    top <- .Machine$double.xmax
    z <- step(w = c(1e16, 1, -1e16, top, top, -top))
    expect_identical(z$g, c(1, top))
    expect_identical(z$H, diag(c(1, top)))
})

local({
    X <- design_matrix(~ x + f, data.frame(x = 1:60, f = gl(3, 20)))
    b <- seq_len(ncol(X))
    predict_sum <- function(X, b) list(value = sum(as.vector(X %*% b)))
    bind <- XtX::design_compile(predict_sum)
    expect_true(XtX:::xtx_struct_ok(X))
    before <- bind(X)
    target <- sum(as.matrix(X) %*% b)
    changed <- XtX:::design_replace(X, list(x = rep(2, 60)))
    after <- bind(changed)
    X$vars$x[] <- 10L
    expect_identical(before(b = b)$value, target)
    expect_identical(after(b = b)$value, sum(as.matrix(changed) %*% b))
    expect_identical(bind(X)(b = b)$value, sum(as.matrix(X) %*% b))
})

local({
    products <- function(X, Z, w) {
        list(xx = crossprod(X, X * w), xz = crossprod(X, Z * w), g = crossprod(Z, w),
             zx = crossprod(Z, X * w), total = sum(w))
    }
    i <- 0:4098
    d <- data.frame(x = i %% 5 - 2, f = factor(i %% 11), g = factor(i %% 7))
    w <- i %% 9 - 4
    bind <- XtX::design_compile(products, designs = c("X", "Z"), rows = "w", coefficients = NULL)
    step <- bind(list(X = design_matrix(~ x * f, d), Z = design_matrix(~ 0 + g, d)))
    ref <- products(model.matrix(~ x * f, d), model.matrix(~ 0 + g, d), w)
    ref$g <- as.vector(ref$g)
    for (keys in list(names(ref), c("zx", "xx", "g"), c("total", "xz"))) {
        got <- step(w = w, outputs = keys)
        for (key in keys) expect_identical(got[[key]], unname(ref[[key]]))
    }
})

local({
    products <- function(X, Z, u, w) {
        list(g = crossprod(X, u), H = crossprod(X, X * w), mixed = crossprod(X, Z * w))
    }
    X <- design_matrix(~ 0 + f, data.frame(f = gl(2, 3)))
    bind <- XtX::design_compile(products, designs = c("X", "Z"), coefficients = NULL, rows = c("u", "w"))
    step <- bind(list(X = X, Z = matrix(1, 6, 1)))
    u <- c(1e20, 1, -1e20, 1, 1, 1)
    score <- step(u = u, w = rep(1, 6), outputs = "g")$g
    both <- step(u = u, w = rep(1, 6), outputs = c("mixed", "g"))
    expect_identical(both$mixed, matrix(3, 2, 1))
    expect_identical(both$g, score)
    if (isTRUE(.Machine$longdouble.max.exp > 1024)) {
        top <- .Machine$double.xmax
        for (keys in list(c("g", "H"), c("H", "g", "mixed"))) {
            out <- step(u = u, w = c(top, top, -top, 1, 1, 1), outputs = keys)
            expect_identical(out$g, score)
            expect_identical(out$H, diag(c(top, 3)))
        }
    }
})

local({
    masked <- function(X, y) {
        z <- y * 2 + 1
        list(bounded = sum(plogis(z)), g = crossprod(X, z - y), safe = sum(plogis(y)))
    }
    X <- design_matrix(~ f, data.frame(f = gl(2, 2)))
    step <- XtX::design_prepare(masked, X, coefficients = NULL, rows = "y")
    y <- rep(.Machine$double.xmax, 4)
    expect_identical(step(y = y, outputs = "safe")$safe, 4)
    for (keys in list("bounded", "g", c("bounded", "g"))) {
        expect_error(step(y = y, outputs = keys), "domain|non-finite|range")
    }
})

local({
    products <- function(X, b, u, w) {
        z <- as.vector(X %*% b)
        list(g = crossprod(X, z + u), H = crossprod(X, X * (z + w)))
    }
    ## The first product rounds to one before subtracting one. This
    ## residual is within the bound of a numeric and of a level.
    d <- data.frame(f = gl(2, 3), x = c(1 - 2^-27, rep(1, 5)))
    X <- design_matrix(~ 0 + f + x, d)
    step <- XtX::design_prepare(products, X, rows = c("u", "w"))
    u <- c(1 + 2^-27, -1, 0, 0, 0, 0)
    b <- numeric(3)
    score <- step(b = b, u = u, w = u, outputs = "g")$g
    expect_true(within_contract(score[3], -2^-54, 2, n = 6))
    for (w in list(u, rep(1, 6))) {
        both <- step(b = b, u = u, w = w)
        expect_identical(both$g, score)
        expect_identical(both$H, step(b = b, u = u, w = w, outputs = "H")$H)
    }
    signed <- step(b = b, u = u, w = u)
    expect_true(within_contract(signed$H[1, 3], -2^-54, 2, 2, n = 6))
})

local({
    products <- function(X, w) {
        list(plain = crossprod(X), direct = crossprod(X, X * w),
             shifted = crossprod(X, X * (w + 1)), score = crossprod(X, w))
    }
    i <- seq_len(4099L)
    ref <- cbind(1, i %% 9 - 4, i %% 5)
    step <- design_prepare(products, design_matrix(ref), rows = "w", coefficients = NULL)
    restored <- unserialize(serialize(step, NULL))
    for (w in list(i %% 7 - 3, as.integer(i %% 7), i %% 5 + 2)) {
        expected <- products(ref, w)
        for (keys in list(c("plain", "direct"), names(expected), c("shifted", "score"))) {
            got <- step(w = w, outputs = keys)
            again <- restored(w = w, outputs = keys)
            for (k in keys) {
                expect_equal(as.numeric(got[[k]]), as.numeric(expected[[k]]), tolerance = 0)
                expect_identical(again[[k]], got[[k]])
            }
        }
    }
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    masked_ratio <- function(X, a, d) {
        q <- a / d
        list(score = crossprod(X, a), negative = sum(1 * (q < 0)))
    }
    step <- design_prepare(masked_ratio, design_matrix(matrix(1, 2, 1)),
                           coefficients = NULL, rows = c("a", "d"))
    ## Division can hide an infinite divisor. Comparison can hide a bad quotient.
    for (pair in list(c(1, Inf), c(1, -Inf), c(1, NaN), c(1, NA_real_),
                      c(1, 0), c(-1, 0), c(0, 0))) {
        a <- c(1, pair[1])
        d <- c(1, pair[2])
        expect_identical(as.numeric(step(a = a, d = d, outputs = "score")$score), 1 + pair[1])
        for (keys in list("negative", c("score", "negative"))) {
            expect_error(step(a = a, d = d, outputs = keys), "non-finite")
        }
    }
    expect_identical(step(a = c(1, 1), d = c(1, -1))$negative, 1)
})
