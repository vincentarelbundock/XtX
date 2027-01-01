if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, contrasts = c("contr.treatment", "contr.poly"))
    on.exit(options(old))

    ## Same variable name, level order and counts, different memberships.
    x <- c(7L, -2L, 1L, 5L, 0L, 3L)
    f <- factor(c("C", "A", "B", "A", "C", "B"), levels = LETTERS[1:3])
    g <- factor(c("B", "C", "C", "B", "A", "A"), levels = levels(f))
    expand <- function(x, f) {
        cbind(`(Intercept)` = 1, x = x, fB = f == "B", fC = f == "C",
              `x:fB` = x * (f == "B"), `x:fC` = x * (f == "C"))
    }
    M <- expand(x, f)
    N <- expand(x, g)
    X <- design_matrix(~ x * f, data.frame(x, f))
    Z <- design_matrix(~ x * f, data.frame(x, f = g))
    w <- c(-2, 3, 1, -1, 4, 0)
    b <- c(1, -2, 3, -4, 5, 6)
    expect_identical(colnames(X), colnames(M))
    expect_identical(as.vector(as.matrix(X)), as.vector(M))
    expect_identical(as.vector(X %*% b), as.vector(M %*% b))

    products <- function(X, Z, w) list(gram = crossprod(X, X * w), mixed = crossprod(X, Z * w))
    bind <- design_compile(products, designs = c("X", "Z"), rows = "w", coefficients = NULL)
    ref <- products(M, N, w)
    expect_identical(products(X, Z, w), ref)
    owned <- design_own(list(X = X, Z = Z))
    step <- bind(owned)
    expect_error(bind(list(X = X, Z = X[6:1, ])), "row selections")

    ## A dormant first design still determines row count and block width.
    ## No row inputs are needed to choose between these two Grams.
    grams <- function(X, Z) list(a = crossprod(X), b = crossprod(Z))
    independent <- design_prepare(grams, list(X = X, Z = N), coefficients = NULL)
    local({
        saved <- options(xtx.structured = FALSE)
        on.exit(options(saved))
        expect_identical(independent(outputs = "b")$b, unname(crossprod(N)))
    })

    ## Reorder and repeat rows, omitting B. C contributes to both sum
    ## contrast columns, but only one treatment column.
    S <- design_matrix(~ x * f, data.frame(x, f), contrasts.arg = list(f = "contr.sum"))
    E <- rbind(c(1, 0), c(0, 1), c(-1, -1))[as.integer(f), ]
    P <- cbind(1, x, E, x * E)
    i <- c(5L, 2L, 1L, 5L, 4L)
    mixed <- bind(list(X = X[i, ], Z = S[i, ]))(w = w[i], outputs = "mixed")
    expect_identical(mixed$mixed, unname(crossprod(M[i, ], P[i, ] * w[i])))

    ## New bindings see changed membership. Saved and restored ones keep
    ## the original rows even when all dimensions and labels still agree.
    X$vars$f <- g
    expect_identical(bind(list(X = X, Z = Z))(w = w), lapply(products(N, N, w), unname))
    expect_identical(step(w = w), lapply(ref, unname))
    expect_identical(bind(unserialize(serialize(owned, NULL)))(w = w), lapply(ref, unname))

    ## A unit survives both cancellations. The first weighted square
    ## expands to 2^1100 * (1 + 2^-39) + 2^1020, beyond double range.
    D <- design_matrix(~ 0 + f + x, data.frame(f = factor(c("a", "a", "a", "b")),
                                               x = c(2^54, 1, -2^54, 0)))
    gram <- function(X) list(G = crossprod(X))
    expect_identical(crossprod(D)[1, 3], 1)
    expect_identical(design_prepare(gram, D, coefficients = NULL)()$G[1, 3], 1)
    a <- c(2^550 * (1 + 2^-40), 2^510, 1, 2^550)
    A <- design_matrix(cbind(a, unit = c(0, 0, 1, 0)))
    w <- c(1, -1, 1, -(1 + 2^-39))
    expect_identical(crossprod(A, A * w)[1, 1], 1)

    product <- function(X, w) list(H = crossprod(X, X * w))
    a <- c(2^100 * (1 + 2^-40), 2^60, 1, 2^100)
    A <- design_matrix(cbind(a, unit = c(0, 0, 1, 0)))
    small <- design_prepare(product, A, coefficients = NULL, rows = "w")
    expect_identical(small(w = w)$H[1, 1], 1)
})

local({
    old <- options(xtx.threads = 1L, contrasts = c("contr.treatment", "contr.poly"))
    on.exit(options(old))

    ## The same width can mean shared or independent partitions, with or
    ## without an omitted level. Rebind one program and revisit old bindings.
    i <- 0:127
    d <- data.frame(x = i %% 9 - 4, f = factor(i %% 16), g = factor((i + i %/% 16) %% 16))
    w <- i %% 7 - 3
    A <- design_matrix(~ x * f, d)
    B <- design_matrix(~ x * g, d)
    C <- design_matrix(~ 0 + x * g, d)
    M <- stats::model.matrix(~ x * f, d)
    N <- stats::model.matrix(~ x * g, d)
    P <- stats::model.matrix(~ 0 + x * g, d)
    products <- function(X, Z, w) list(gram = crossprod(X, X * w), mixed = crossprod(X, Z * w))
    bind <- design_compile(products, designs = c("X", "Z"), rows = "w", coefficients = NULL)
    shared <- bind(list(X = A, Z = A))
    separate <- bind(list(X = A, Z = B))
    check <- function(step, X, Z, w, selected = c("mixed", "gram")) {
        ref <- list(gram = base::crossprod(X, X * w), mixed = base::crossprod(X, Z * w))
        expect_identical(step(w = w, outputs = selected), lapply(ref[selected], unname))
    }
    check(shared, M, M, w)
    check(separate, M, N, w, "mixed")
    check(bind(list(X = C, Z = A)), P, M, -w)
    check(shared, M, M, -w, "gram")
    cache <- environment(shared)$code$layouts
    expect_identical(typeof(cache), "externalptr")
    expect_true(identical(cache, environment(separate)$code$layouts, extptr.as.ref = TRUE))

    ## Restoring clears the native address, but preserves sharing.
    saved <- unserialize(serialize(list(bind = bind, step = separate), NULL))
    check(saved$step, M, N, w)
    again <- saved$bind(list(X = B, Z = B))
    expect_true(identical(environment(again)$code$layouts, environment(saved$step)$code$layouts,
                          extptr.as.ref = TRUE))
    check(again, N, N, -w)
    check(saved$step, M, N, -w, "mixed")
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))

    ## Hand-derived answers for subnormal rounding and cancellation.
    u <- 2^-1074
    check <- function(x, w, want) {
        y <- as.vector(design_matrix(matrix(x, 1L)) %*% w)
        z <- as.vector(crossprod(design_matrix(matrix(x, ncol = 1L)), w))
        expect_identical(y, want)
        expect_identical(z, want)
        if (want == 0) expect_identical(1 / c(y, z), c(-Inf, -Inf))
    }
    check(rep(u, 3), c(.5, -.5, -1/64), -0)
    check(rep(u, 2), c(1, .5), 2*u)
    check(rep(u, 2), c(2, .5), 2*u)
    a <- 2^-1002
    h <- 2^-36
    check(c(a*(1-h), -a*(1-2^-20)), c(1+h, 1), .Machine$double.xmin-u)
    top <- .Machine$double.xmax
    X <- rbind(c(2, 0, 0), c(2, -2, 1))
    w <- c(top, top, 1)
    expect_identical(as.vector(design_matrix(X) %*% w), c(Inf, 1))
    expect_identical(as.vector(crossprod(design_matrix(t(X)), w)), c(Inf, 1))
    expect_identical(as.vector(design_matrix(matrix(1, 1, 3)) %*% c(top, 2^969, 2^969)), Inf)

    X <- design_matrix(matrix(c(1, 1, 1, 1, 2), ncol = 1))
    w <- c(2^60, 1, -2^60, 4096, .Machine$double.xmin/4)
    expect_identical(as.vector(crossprod(X, X * w)), 4097)

    X <- design_matrix(matrix(c(2^200, 8), ncol = 1))
    Z <- design_matrix(matrix(c(2^-200, 16), ncol = 1))
    g <- design_groups(X, c(1, 2))
    scaled <- X * c(2^900, 1)
    full <- crossprod(scaled, Z, by = g)
    expect_identical(as.vector(full), c(2^900, 128))
    expect_identical(crossprod(scaled, Z, by = g, groups = 1L), full[, , 1L, drop = FALSE])
    scaled <- X * c(2^900, NaN)
    expect_identical(as.vector(crossprod(scaled, Z, by = g)), c(2^900, NaN))

    ## Repair the missing payload in its own group. The unit between
    ## cancelling large terms in the other group must survive.
    one <- design_matrix(matrix(1, 4, 1))
    id <- c(1L, 2L, 2L, 2L)
    for (missing in c(NA_real_, NaN)) {
        w <- c(missing, 2^60, 1, -2^60)
        expect_identical(as.vector(crossprod(one, by = id, weights = w)), c(missing, 1))
        expect_identical(as.vector(crossprod(one, one * w, by = id, groups = 2:1)), c(1, missing))
    }

    ## Scaling one side can make the two off-diagonals differ. A formula
    ## with an infinite column takes the row-entry fallback.
    M <- matrix(c(u, Inf), nrow = 1L)
    X <- design_matrix(~ 0 + a + b, data.frame(a = u, b = Inf))
    left <- as.vector(base::crossprod(.5 * M, M))
    expect_identical(as.vector(crossprod(.5 * X, X, by = 1L)), left)
    expect_identical(as.vector(crossprod(.5 * X, X)), left)

    M <- matrix(c(2^-600, Inf), nrow = 1L)
    X <- design_matrix(M)
    expect_identical(as.vector(crossprod(X, X * 2^-600, by = 1L)),
                     as.vector(base::crossprod(M, M * 2^-600)))

    ## An invalid column cannot force a finite neighbor to lose range.
    for (z in list(c(u, 2^500, Inf), c(1 + 2^-52, 1 + 2^-51, Inf))) {
        M <- matrix(z, nrow = 1L)
        scale <- if (z[1L] == u) .5 else 1.25
        for (X in list(design_matrix(M), design_matrix(~ 0 + a + b + c,
                       data.frame(a = z[1L], b = z[2L], c = Inf)))) {
            g <- crossprod(scale * X, X)
            expect_identical(g[1L, 2L], g[2L, 1L])
            if (scale == .5) expect_identical(g[1L, 2L], 2^-575)
        }
    }

    ## An exceptional cell also needs the finite row whose scaled
    ## right value overflows, giving Inf + 0 * Inf.
    M <- matrix(c(1, 0), ncol = 1L)
    N <- matrix(c(1, 2), ncol = 1L)
    w <- c(Inf, .Machine$double.xmax)
    expect_identical(as.vector(crossprod(design_matrix(M), design_matrix(N) * w, by = c(1L, 1L))),
                     as.vector(base::crossprod(M, N * w)))

    ## A direct transpose requires complete membership. Only a selected
    ## grouped product can omit a row by recoding it to zero.
    expect_null(.Call(XtX:::C_xtx_graph_tiles, list(matrix(1, 2, 1)), list(c(3, 4)),
                      c(2L, 0L, -1L), c(0L, 0L, -1L, 0L), 1L, c(1L, 0L), 1L, TRUE, NULL))
    g <- crossprod(design_matrix(matrix(1, 2, 1)), weights = c(3, 4), by = 1:2, groups = 1L)
    expect_identical(as.vector(g), 3)
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    d <- 2^-27
    w <- c(1 - d, 1)
    z <- data.frame(x = c(1 + d, -(1 - d - 2^-53)), b = c(1, 1))
    for (dense in c(FALSE, TRUE)) {
        A <- w * (if (dense) design_matrix(as.matrix(z["x"])) else design_matrix(~ 0 + x, z))
        B <- if (dense) design_matrix(as.matrix(z["b"])) else design_matrix(~ 0 + b, z)
        expect_identical(as.vector(crossprod(A, w * B)), 2^-53)
        expect_identical(as.vector(crossprod(w * B, A)), 2^-53)
        expect_identical(as.vector(crossprod(A, B, weights = w)), 2^-53)
    }
    z <- data.frame(x = rep(1, 3L))
    for (X in list(as.matrix(z), design_matrix(as.matrix(z)), design_matrix(~ 0 + x, z))) {
        expect_identical(as.vector(gram_diagonal(X, weights = c(1e16, 1, -1e16))), 1)
    }
})

local({
    old <- options(xtx.threads = 1L, matprod = "default")
    on.exit(options(old))
    m <- .Machine$double.xmax
    for (D in list(design_matrix(~ 0 + x, data.frame(x = c(2, 2))), design_matrix(matrix(2, 2L)))) {
        X <- c(m, -m) * D
        ## Each scaled entry has already overflowed when summation begins.
        expect_true(is.nan(as.numeric(colSums(X))))
        expect_true(is.nan(as.numeric(design_statistic(X, "sum", by = c(1L, 1L)))))
    }
    ## In a weighted product the lone scale belongs to the triple.
    quarter <- design_matrix(matrix(.5)) - design_matrix(matrix(.25))
    two <- design_matrix(matrix(2))
    expect_identical(as.numeric(crossprod(quarter, m * two)), m / 2)
    expect_identical(as.numeric(crossprod(m * two, quarter)), m / 2)
})
