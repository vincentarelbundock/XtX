if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    prepare <- XtX:::xtx_prepare_rows
    logit <- paste(
        "eta = project(X, b) + offset",
        "p = expit(eta)",
        "q = expit(-eta)",
        "loss = a * (y * softplus(-eta) + (1 - y) * softplus(eta))",
        "u = a * ((1 - y) * p - y * q)",
        "w = a * p * q",
        "output value = sum(loss)",
        "output gradient = transpose(X, u)",
        "output hessian = contract(X, w, X)",
        sep = "\n"
    )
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
    for (X in list(M, design_matrix(M), design_matrix(~ x * f, d))) {
        fixed <- list(y = y)
        step <- prepare(logit, X, fixed, coefficients = "b", rows = c("offset", "a"))
        fixed$y[] <- 1L - fixed$y
        first <- step(a = a, offset = offset, b = b)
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
        check(step(b = matrix(b), offset = matrix(offset), a = matrix(a)), ref)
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
    literal <- sub("a * p * q", "a * p * (1 - p)", logit, fixed = TRUE)
    rounded <- prepare(literal, matrix(1), fixed = list(y = 1), rows = c("offset", "a"))
    expect_identical(rounded(b = 40, offset = 0, a = 1)$hessian, matrix(0))

    ## Change coefficient and output names, declaration order and objective.
    poisson <- paste(
        "z = project(X, beta)",
        "mu = exp(z)",
        "output curvature = contract(X, mu, X)",
        "output cost = sum(mu - y * z)",
        "output score = transpose(X, mu - y)",
        sep = "\n"
    )
    pois <- prepare(poisson, M, coefficients = "beta", rows = "y")
    eta <- drop(M %*% b)
    mu <- exp(eta)
    z <- pois(beta = b, y = a)
    check(z, list(curvature = unname(crossprod(M, M * mu)), cost = sum(mu - a * eta),
                  score = as.vector(crossprod(M, mu - a))))
    h <- 1e-5
    dir <- seq_along(b) / length(b)
    plus <- pois(beta = b + h * dir, y = a)
    minus <- pois(beta = b - h * dir, y = a)
    expect_equal((plus$cost - minus$cost) / (2 * h), sum(dir * z$score), tolerance = 1e-8)
    expect_equal((plus$score - minus$score) / (2 * h), drop(z$curvature %*% dir), tolerance = 1e-8)

    ## Dormant roots cannot introduce domain errors. Shapes still matter.
    source <- paste(
        "z = project(X, b)",
        "output cost = sum(abs(z))",
        "output score = transpose(X, log(x))",
        "output info = contract(X, w, X)",
        sep = "\n"
    )
    A <- cbind(1, c(-1, 2, 3))
    w <- c(1, 0, -2)
    run <- prepare(source, A, rows = c("x", "w"))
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

    fixed <- prepare(source, A, fixed = list(x = c(Inf, NA, 2)), rows = "w")
    check(fixed(b = 1:2, w = w, outputs = "cost"), list(cost = cost))
    expect_error(fixed(b = 1:2, w = w, outputs = "score"), "domain|non-finite")
    expect_error(fixed(b = 1:2, w = w, x = 1:3))
    expect_error(prepare(source, matrix(NA_real_), rows = c("x", "w")))
    expect_error(prepare(source, matrix(1, 0L, 2L), rows = c("x", "w")))
    expect_error(prepare(source, 2 * design_matrix(A), rows = c("x", "w")))
    expect_error(prepare(source, A, fixed = list(x = 1:2), rows = "w"))
    expect_error(prepare(source, A, fixed = list(1:3), rows = "w"))
    expect_error(prepare(source, A, fixed = list(x = 1:3), rows = c("w", "x")))
    expect_error(prepare(source, A, rows = c("x", "x", "w")))
    expect_error(prepare(source, A, rows = c("b", "x", "w")))
    expect_error(prepare(source, A, coefficients = c("b", "c"), rows = c("x", "w")))
    expect_error(prepare(source, A, rows = c("x", "w", "outputs")))

    ## No host lookup, including in assignments outside every requested root.
    ambient <- 1:3
    called <- FALSE
    arbitrary <- function(x) { called <<- TRUE; x }
    for (bad in c("ambient", "arbitrary(z)", "z[1]", "ifelse(z, 1, 2)", "log(", "cost + z")) {
        src <- paste(source, paste("unused =", bad), sep = "\n")
        expect_error(prepare(src, A, rows = c("x", "w")), "line 5")
    }
    expect_false(called)
})

## Choosing the Hessian must not change the projection arithmetic.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    d <- data.frame(x1 = rep(1, 30), x2 = 1, x3 = 1, x4 = 1)
    X <- design_matrix(~ x1 + x2 + x3 + x4, d)
    b <- c(1, 1e16, -1e16, 0, 0)
    step <- XtX:::xtx_prepare_rows(
        "z = project(X,b)\noutput v = sum(exp(z))\noutput H = contract(X,1,X)", X)
    expect_identical(step(b = b, outputs = "v")$v, step(b = b)$v)
})
