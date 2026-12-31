if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    prepare <- XtX:::xtx_prepare_rows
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
    ## Use the exact function supplied to prepare on a plain matrix. Base R
    ## returns a one-column matrix for the score and keeps column labels.
    plain <- logit(M, b, y, offset, a)
    plain$gradient <- as.vector(plain$gradient)
    plain$hessian <- unname(plain$hessian)
    for (X in list(M, design_matrix(M), design_matrix(~ x * f, d))) {
        fixed <- list(y = y)
        step <- prepare(logit, X, fixed, coefficients = "b", rows = c("offset", "a"))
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
        step <- prepare(products, X, coefficients = NULL, rows = c("w", "y"))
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
        expect_error(prepare(products, X, rows = c("w", "y")))
        fixed_step <- prepare(products, X, coefficients = NULL, fixed = list(y = response, w = signed))
        check(fixed_step(), expected)
    }

    ## Independent decimal references for exp(-x), rounded to binary64.
    ## Above 40 the corrections in log1p(t), t/(1+t), t/(1+t)^2 are
    ## below one ulp. An absolute tolerance would accept an incorrect zero.
    tail <- c(4.248354255291589e-18, 3.720075976020836e-44, 9.859676543759771e-305)
    for (outcome in 0:1) {
        one <- prepare(logit, matrix(1), fixed = list(y = outcome), rows = c("offset", "a"))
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
    rounded <- prepare(literal, matrix(1))
    expect_identical(rounded(b = 40)$hessian, matrix(0))
    expect_identical(rounded(b = 40), literal(matrix(1), 40))

    ## Change coefficient and output names, declaration order and objective.
    poisson <- function(X, beta, y) {
        z <- drop(X %*% beta)
        mu <- exp(z)
        return(list(curvature = crossprod(X, mu * X), cost = sum(mu - y * z), score = crossprod(X, mu - y)))
    }
    pois <- prepare(poisson, M, coefficients = "beta", rows = "y")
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
    run <- prepare(reductions, A, rows = c("x", "w"))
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

    fixed <- prepare(reductions, A, fixed = list(x = c(Inf, NA, 2)), rows = "w")
    check(fixed(b = 1:2, w = w, outputs = "cost"), list(cost = cost))
    expect_error(fixed(b = 1:2, w = w, outputs = "score"), "domain|non-finite")
    expect_error(fixed(b = 1:2, w = w, x = 1:3))
    expect_error(prepare(reductions, matrix(NA_real_), rows = c("x", "w")))
    expect_error(prepare(reductions, matrix(1, 0L, 2L), rows = c("x", "w")))
    expect_error(prepare(reductions, 2 * design_matrix(A), rows = c("x", "w")))
    expect_error(prepare(reductions, A, fixed = list(x = 1:2), rows = "w"))
    expect_error(prepare(reductions, A, fixed = list(1:3), rows = "w"))
    expect_error(prepare(reductions, A, fixed = list(x = 1:3), rows = c("w", "x")))
    expect_error(prepare(reductions, A, rows = c("x", "x", "w")))
    expect_error(prepare(reductions, A, rows = c("b", "x", "w")))
    expect_error(prepare(reductions, A, coefficients = c("b", "c"), rows = c("x", "w")))
    expect_error(prepare(reductions, A, rows = c("x", "w", "outputs")))

    ## Preparation must inspect the function without invoking it or any
    ## helpers in its environment, even on an unused assignment.
    ambient <- 1:3
    called <- FALSE
    arbitrary <- function(z) {
        called <<- TRUE
        z
    }
    expect_error(prepare("not a function", A))
    expect_error(prepare(function(X, b = 1) list(value = sum(drop(X %*% b))), A))
    expect_error(prepare(function(X, b, ...) list(value = sum(drop(X %*% b))), A))
    expect_error(prepare(function(X, b, y) list(value = sum(drop(X %*% b))), A))
    expect_error(prepare(function(X, b) {
        z <- drop(X %*% b)
        called <<- TRUE
        list(value = sum(z))
    }, A))
    expect_error(prepare(function(X, b) {
        z <- drop(X %*% b)
        ignored <- arbitrary(z)
        list(value = sum(z))
    }, A))
    expect_error(prepare(function(X, b) {
        z <- drop(X %*% b)
        list(value = sum(z + ambient))
    }, A))
    expect_error(prepare(function(X, b) {
        z <- drop(X %*% b)
        list(value = sum(ifelse(z, 1, 2)))
    }, A))
    expect_error(prepare(function(X, b) {
        z <- drop(X %*% b)
        list(value = sum(z[1]))
    }, A))
    expect_error(prepare(function(X, b) {
        z <- drop(X %*% b)
        z <- exp(z)
        list(value = sum(z))
    }, A))
    expect_error(prepare(function(X, b) {
        z <- drop(X %*% b)
        list(value = sum(z), value = crossprod(X, z))
    }, A))
    expect_error(prepare(function(X, b) {
        z <- drop(X %*% b)
        list(value = sum(z), other = sum(exp(z)))
    }, A))
    expect_error(prepare(function(X, b) {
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
    expect_error(prepare(masked, A))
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
    step <- XtX:::xtx_prepare_rows(products, X)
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
    step <- XtX:::xtx_prepare_rows(logistic, X, fixed = list(y = y))
    expect_equal(step(b = b)$gradient, as.vector(reference$gradient))
    expect_equal(step(b = b)$hessian, reference$hessian)
    scalar <- function(X, b) {
        z <- as.vector(X %*% b)
        list(value = sum(1), gradient = crossprod(X, z))
    }
    expect_error(XtX:::xtx_prepare_rows(scalar, X), "row vector")
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    prepare <- XtX:::xtx_prepare_rows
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
    step <- prepare(shared, M, rows = "y")
    for (b in c(-40, 0, 40)) {
        y <- as.double(b > 0)
        ref <- unlist(shared(M, b, y))
        got <- unlist(step(b = b, y = y))
        expect_true(all(abs(got / ref - 1) < 1e-13))
        expect_equal(step(b = b, y = y, outputs = "gradient")$gradient / plogis(-abs(b)), 1 - 2 * y)
    }
    expect_error(prepare(function(X, b) list(n = sum(as.vector(X %*% b) < 0)), M), "mask")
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
    compile_step <- XtX:::xtx_own_rows(X, fixed)
    X[] <- 0
    fixed$y[] <- 0
    objective <- compile_step(loss)
    derivative <- compile_step(score, coefficients = "beta", rows = "w")
    expect_identical(objective(b = b)$value, value)
    expect_identical(derivative(beta = b, w = w)$gradient, gradient)
    expect_error(compile_step(loss, rows = "y"))
    expect_error(XtX:::xtx_own_rows(X, list(fixed$y)))
    expect_error(XtX:::xtx_own_rows(X, list(y = fixed$y[-1L])))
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
    bind <- XtX:::xtx_own_rows(X)
    step <- bind(products)
    X[] <- NaN
    dim(X) <- c(2L, 4L)
    rm(X)
    invisible(gc())
    expect_identical(step(b = b), ref)
    restored <- unserialize(serialize(step, NULL))
    rm(step, bind)
    invisible(gc())
    expect_identical(restored(b = b), ref)
    expect_identical(restored(b = -b)$gradient, -ref$gradient)

    ## A replacement matrix cannot inherit the snapshot's range check.
    owner <- parent.env(environment(restored))
    owner$X <- matrix(1e300, 4L, 2L)
    expect_error(restored(b = b, outputs = "value"), "range|non-finite")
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
    sizes <- function(fun) {
        recipe <- XtX:::xtx_recipe_function(fun, "b", "y")
        vapply(recipe$variants, function(v) length(v$ops) %/% 3L, integer(1))
    }
    expect_identical(sizes(repeated), sizes(named))

    M <- cbind(1, c(-2, 0, 1, 3))
    X <- design_matrix(M)
    b <- c(0.2, -0.3)
    y <- c(1, 2, 0, -1)
    ref <- named(M, b, y)
    expect_equal(repeated(M, b, y), ref)
    for (fun in list(named, repeated)) {
        fused <- design_fuse({ fun(X, b, y) })
        expect_equal(fused, ref, check.attributes = FALSE, tolerance = 1e-12)
    }
    ref$gradient <- as.vector(ref$gradient)
    ref$hessian <- unname(ref$hessian)
    for (fun in list(named, repeated)) {
        step <- XtX:::xtx_prepare_rows(fun, X, fixed = list(y = y))
        for (out in list(names(ref), "gradient", c("hessian", "value"))) {
            got <- step(b = b, outputs = out)
            expect_identical(names(got), out)
            expect_equal(got, ref[out], tolerance = 1e-12)
        }
    }
})
