if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    same <- function(x, y) .Call(XtX:::C_xtx_same_storage, list(x), list(y))
    vars <- XtX:::xtx_vars
    gram <- design_compile(function(X, w) list(G = crossprod(X, X * w)), coefficients = NULL, rows = "w")
    check <- function(X, M) {
        w <- rep_len(c(1, -3, 0, 2), nrow(M))
        b <- seq_len(ncol(M))
        expect_null(X$dense)
        expect_identical(as.matrix(X), M)
        expect_equal(unname(X %*% b), unname(M %*% b))
        expect_equal(crossprod(X), crossprod(M))
        expect_equal(crossprod(X, X * w), crossprod(M, M * w))
        expect_equal(unname(gram(X)(w = w)$G), unname(crossprod(M, M * w)))
    }

    ## A coded column, its numeric interaction and the main effect use only
    ## two distinct input slots. Neither variable is inferred from its name.
    f <- factor(c("B", "A", "C", "B", "C", "C", "A", "B"))
    x <- as.double(1:8)
    z <- 10 - x
    blocks <- list(
        list(names = "(Intercept)"),
        list(names = "x", values = list(x)),
        list(names = c("fB", "fC"), codes = f, positions = 2:3),
        list(names = c("x:fB", "x:fC"), codes = f, positions = 2:3, values = list(x))
    )
    D <- design_blocks(blocks, n = length(x))
    M <- model.matrix(~ x * f)
    attr(M, "assign") <- attr(M, "contrasts") <- rownames(M) <- NULL
    check(D, M)
    expect_identical(length(vars(D)), 2L)
    check(unserialize(serialize(D, NULL)), M)
    changed <- XtX:::design_replace(D, list(x = z))
    expect_true(same(vars(D)[[2L]], vars(changed)[[2L]]))
    expected <- M
    expected[, 2L] <- z
    expected[, 5:6] <- M[, 3:4] * z
    check(changed, expected)
    check(D, M)

    ## Rectangular interactions may have several numeric columns, different
    ## projections of one partition, nonconsecutive codes and empty levels.
    keep <- c(TRUE, TRUE, FALSE, TRUE, TRUE, FALSE, TRUE, FALSE)
    E <- matrix(c(1, 2, -1, 2, -3, 1), 3L)
    K <- design_blocks(list(
        list(names = c("u", "v", "a", "b"), values = list(x, z), codes = f, encoding = E),
        list(names = c("c", "d", "e"), values = list(x, z), codes = f, positions = c(2, 3, 6)),
        list(names = c("h", "i"), codes = f, positions = 1:2)
    ), valid = keep)
    e <- E[as.integer(f), ]
    Kref <- cbind(u = e[, 1] * x, v = e[, 1] * z, a = e[, 2] * x, b = e[, 2] * z,
                  c = z * (f == "A"), d = x * (f == "B"), e = z * (f == "C"),
                  h = as.double(f == "A"), i = as.double(f == "B"))
    rownames(Kref) <- seq_len(nrow(Kref))
    E[] <- 0
    check(K, Kref[keep, , drop = FALSE])
    sparse <- design_blocks(list(list(names = c("a", "b"), codes = c(NA_integer_, 1L, 4L, 1e9),
                                    positions = c(1, 1e9))), valid = c(FALSE, TRUE, TRUE, TRUE))
    check(sparse, matrix(c(1, 0, 0, 0, 0, 1), 3L, dimnames = list(2:4, c("a", "b"))))

    expect_error(XtX:::design_replace(sparse, list(.slot1 = 1:3)), "design_blocks")
    wide <- matrix(1:12, nrow = 3)
    colnames(wide) <- letters[1:4]
    wideD <- design_blocks(list(list(names = colnames(wide), codes = f, encoding = wide)), length(f))
    check(wideD, wide[as.integer(f), ] * 1.0)

    ## Grouping membership is itself a usable set of codes. Changing the
    ## public copy of a grouping cannot change a previous design.
    g <- design_groups(data.frame(f = f), "f")
    B <- design_blocks(list(list(names = levels(f), codes = g)), n = length(x))
    expect_true(same(vars(B)[[1L]], XtX:::xtx_membership(g, native = TRUE)))
    g$codes[] <- 1L
    check(B, cbind(A = +(f == "A"), B = +(f == "B"), C = +(f == "C")) * 1.0)

    ## Three encodings can require more than one schema slot. The slots
    ## share one private buffer only when the original vector was shared.
    sets <- list(f, f, f, XtX:::xtx_copy_column(f), f[c(2L, 1L, 3:8)])
    encodings <- list(c(1, 0, -1), c(0, 2, 1), c(2, 0, -3), c(1, 0, -1), c(1, 0, -1))
    specs <- Map(function(i, key, col) list(names = letters[i], codes = key, encoding = matrix(col)),
                 seq_along(sets), sets, encodings)
    many <- design_blocks(specs, length(f))
    full <- do.call(cbind, Map(function(key, col) col[as.integer(key)], sets, encodings))
    colnames(full) <- letters[seq_along(sets)]
    check(many, full)
    membership <- vars(many)[many$setup$schema$slot + 1L]
    expect_false(same(membership[[1L]], f))
    expect_true(same(membership[[1L]], membership[[2L]]))
    expect_true(same(membership[[1L]], membership[[3L]]))
    expect_false(same(membership[[1L]], membership[[4L]]))
    expect_false(same(membership[[1L]], membership[[5L]]))

    ## A composed design keeps its factor columns, including general
    ## contrasts, terms projected out of order and repeated selections.
    d <- data.frame(x = x, f = f, g = gl(2, 1, 8), row.names = letters[1:8])
    contrasts(d$f) <- contr.sum(3)
    A <- design_matrix(~ x * f + f:g, d)
    R <- model.matrix(~ x * f + f:g, d)
    attr(R, "assign") <- attr(R, "contrasts") <- NULL
    m <- cbind(u = z, v = x + 2)
    joined <- cbind(A, m, z, A)
    check(joined, cbind(R, m, z, R))
    expect_true(same(vars(A)$f, vars(joined)$f))
    first <- design_groups(A, "f")
    second <- design_groups(A[8:1, ], "f")
    expect_error(design_blocks(list(list(names = "first", codes = first),
                                    list(names = "second", codes = second)), 8), "row selections")
    idx <- c(9, 4, 3, 4, 1, 1, 2, 8, 7)
    check(cbind(m, A[, idx], A, z), cbind(m, R[, idx], R, z))
    check(cbind(z * A[, idx], D), cbind(z * R[, idx], M))
    check(cbind(A * x, u = 1, D), cbind(R * x, u = 1, M))
    check(cbind(D, vars(D)$x * D), cbind(M, x * M))
    bad <- c(1, NA_real_, NaN, -Inf, Inf, 0, 2, 3)
    expect_identical(as.matrix(cbind(A * bad, x)), cbind(R * bad, x))
    expect_identical(as.matrix(joined[c(6, 1, 8), ]), cbind(R, m, z, R)[c(6, 1, 8), ])

    ## Centering needs a valid transformation on the matrix, independent
    ## of the availability of formula terms.
    big <- 1e8 + x
    blocks[[2L]]$values <- blocks[[4L]]$values <- list(big)
    shifted <- design_blocks(blocks, n = length(x))
    ctr <- XtX:::xtx_p_center(shifted)
    expect_true(!is.null(ctr))
    expect_equal(unname(as.matrix(ctr$x)), unname(as.matrix(shifted) %*% ctr$T))

    expect_identical(dim(design_blocks(list(), n = 3)), c(3L, 0L))
    expect_identical(dim(design_blocks(blocks, valid = rep(FALSE, length(x)))), c(0L, 6L))
    expect_error(design_blocks(blocks, valid = c(TRUE, NA)), "valid")
    expect_error(design_blocks(list(list(names = "a", values = list(x))), n = 3), "values")
    expect_error(design_blocks(list(list(names = "a", codes = f, positions = 4)), 8), "domain")
    expect_error(design_blocks(list(list(names = "a", codes = f, encoding = matrix(1, 2))), 8), "encoding")
    expect_error(design_blocks(list(list(names = "a", codes = c(1, 0))), 2), "positive")
    expect_error(design_blocks(list(list(names = "a", codes = c(1, NA))), 2), "positive")
    expect_error(design_blocks(list(list(names = c("a", "b"), positions = c(2, 1), codes = f)), 8), "increasing")
})
