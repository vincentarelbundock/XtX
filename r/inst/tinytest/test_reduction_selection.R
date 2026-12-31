if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

## Output selection must preserve the arithmetic at a fixed thread budget.
## The dense reference uses a separate reduction order, so only that
## comparison has a tolerance. Leave a partial tile after four workers.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    i <- seq_len(32779L)
    d <- data.frame(x = sin(i / 37) + i / 1e5, f = factor(i %% 3L))
    M <- model.matrix(~ x * f, d)
    Z <- cbind(cos(i / 51), sin(i / 23) - 0.2)
    w <- cos(i / 29) - 0.1
    b <- seq(-0.4, 0.3, length.out = ncol(M))

    check <- function(run, ref) {
        ref$score <- as.vector(ref$score)
        keys <- names(ref)
        for (threads in c(1L, 4L)) {
            options(xtx.threads = threads)
            all <- run(NULL)
            expect_identical(names(all), keys)
            expect_identical(all$gram, t(all$gram))
            for (key in keys) {
                x <- all[[key]]
                target <- ref[[key]]
                expect_identical(dim(x), dim(target))
                expect_identical(length(x), length(target))
                expect_true(max(abs(x - target) / (1 + abs(target))) < 1e-10)
                expect_identical(run(key), all[key], info = paste(key, threads))
            }
            for (out in list(rev(keys), c("score", "total"), c("gram", "score"))) {
                expect_identical(run(out), all[out], info = paste(c(threads, out), collapse = " "))
            }
        }
    }

    ## One shared input. Asking only for the score or the Gram can
    ## otherwise turn a joint reduction into a different primitive.
    sums <- function(X, w) {
        list(total = sum(w), score = crossprod(X, w), gram = crossprod(X, X * w),
             plain = crossprod(X))
    }
    ## A rectangular output reads the same signed weights as the Gram.
    ## Selecting it introduces a second design into the live row program.
    products <- function(X, Z, b, w) {
        eta <- drop(X %*% b)
        u <- eta + w
        list(total = sum(u * u), score = crossprod(X, u), gram = crossprod(X, X * u),
             xz = crossprod(X, Z * u), zx = crossprod(Z, X * u))
    }
    bind <- design_compile(products, designs = c("X", "Z"), fixed = "w")
    for (X in list(M, design_matrix(~ x * f, d))) {
        step <- design_prepare(sums, X, fixed = list(w = w), coefficients = NULL)
        check(function(out) step(outputs = out), sums(M, w))
        mixed <- bind(list(X = X, Z = Z), fixed = list(w = w))
        check(function(out) mixed(b = b, outputs = out), products(M, Z, b, w))
    }
})

## Keep residuals through both multiplication and accumulation. A wider
## mantissa by itself cannot recover 1 between 1e20 and -1e20.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    moments <- function(X, w) {
        list(total = sum(w), score = crossprod(X, w), gram = crossprod(X, X * w))
    }
    check <- function(x, w, expected) {
        d <- data.frame(x = x)
        for (X in list(model.matrix(~ x, d), design_matrix(~ x, d))) {
            step <- design_prepare(moments, X, coefficients = NULL, rows = "w")
            z <- step(w = w)
            expect_identical(z$total, expected[1])
            expect_identical(z$score, expected)
            expect_identical(z$gram[1, ], expected)
            expect_identical(z$gram, t(z$gram))
            for (key in names(z)) expect_identical(step(w = w, outputs = key), z[key])
        }
    }
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        check(rep(1, 3), c(1e20, 1, -1e20), c(1, 1))
        if (.Machine$longdouble.digits > 53) {
            h <- 2^-27
            check(c(1 - h, 1), c(1 + h, -1), c(h, -h*h))
        }
    }
})

## A product residual larger than the answer must not swallow the unit
## between two opposite products when it shares an accumulator.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    d <- data.frame(x = c(1 + 2^-27, 1, 1 + 2^-27, 0), f = factor(c("a", "a", "a", "b")))
    X <- design_matrix(~ 0 + f + x, d)
    products <- function(X, w) list(score = crossprod(X, w), gram = crossprod(X, X * w))
    step <- design_prepare(products, X, coefficients = NULL, rows = "w")
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        z <- step(w = c(1e40, 1, -1e40, 0))
        expect_identical(z$score, c(1, 0, 1))
        expect_identical(z$gram[1, 3], 1)
    }
})
