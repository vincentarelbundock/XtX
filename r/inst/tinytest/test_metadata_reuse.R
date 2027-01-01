if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE, xtx.qr_center = TRUE, xtx.fe_center = TRUE)
    on.exit(options(old))
    same <- function(x, y) .Call(XtX:::C_xtx_same_storage, list(x), list(y))
    vars <- XtX:::xtx_vars

    ## A borrowed response does not enter the numerical frame. An active
    ## matrix is detached while its neighbouring owned vector stays shared.
    d <- data.frame(x = c(-1, 2, 5, 3, 1, 0), f = gl(3, 2))
    d$y <- cbind(d$x, -d$x)
    d$m <- cbind(d$x + 1, d$x^2)
    D <- design_matrix(y ~ x + f + m, d)
    ref <- model.matrix(y ~ x + f + m, d)
    gram <- design_compile(function(X) list(G = crossprod(X)), coefficients = NULL)
    step <- gram(D)
    captured <- environment(step)$data$X[[1L]]
    slot <- function(nm) vars(captured)[[match(nm, names(vars(D)))]]
    expect_identical(dim(slot("y")), c(6L, 0L))
    expect_true(same(slot("x"), vars(D)$x))
    expect_false(same(slot("m"), vars(D)$m))
    expect_equal(step()$G, unname(crossprod(ref)))
    restored <- unserialize(serialize(D, NULL))
    held <- environment(gram(restored))$data$X[[1L]]
    expect_false(same(vars(held)[[2L]], vars(restored)$x))
    changed <- D
    changed$vars$m[1L, 1L] <- Inf
    expect_error(gram(changed), "product range")
    expect_equal(step()$G, unname(crossprod(ref)))

    ## Two selectors can share a slot. A third encoding uses another slot
    ## for the same codes. A different input with equal values stays separate.
    f <- d$f
    B <- design_blocks(list(
        list(names = "a", codes = f, positions = 1L),
        list(names = "b", codes = f, positions = 2L),
        list(names = "a2", codes = f, positions = 1L),
        list(names = "c", codes = f, positions = 3L),
        list(names = "other", codes = XtX:::xtx_copy_column(f), positions = 1L)
    ), length(f), valid = rep(TRUE, length(f)))
    M <- diag(3)[as.integer(f), c(1, 2, 1, 3, 1)]
    rows <- c(6L, 1L, 6L, 3L)
    selected <- B[rows, ]
    expect_identical(unname(as.matrix(selected)), M[rows, ])
    expect_identical(colnames(selected), c("a", "b", "a2", "c", "other"))
    membership <- vars(selected)[selected$setup$schema$slot + 1L]
    expect_true(same(membership[[1L]], membership[[4L]]))
    expect_false(same(membership[[1L]], membership[[5L]]))
    combo <- (B + 2 * B)[rows, ]
    expect_true(same(combo$design, combo$design2))
    expect_identical(unname(as.matrix(combo)), 3 * M[rows, ])
    ## A valid first selector never exempts the second from validation.
    malformed <- B
    malformed$setup$contr2[[1L]][1L] <- 9L
    expect_error(as.matrix(malformed), "contrast map")

    ## A warm QR uses the current switch and the proof for these rows.
    ## Refinement reads local rows, even without a retained shifted Gram.
    z <- -2:2
    Q <- design_matrix(~ x, data.frame(x = 1e5 + z))
    q <- qr(Q)
    expect_false(is.null(q$centered))
    expect_null(q$centered$G)
    expect_equal(unname(qr.coef(q, 3 + z)), c(3 - 1e5, 1))
    options(xtx.fe_center = FALSE)
    expect_null(XtX:::xtx_qr_center_design(Q))
    options(xtx.fe_center = TRUE)
    expect_identical(XtX:::xtx_qr_center_design(Q)$T, q$centered$T)
    Q2 <- XtX:::design_replace(Q, list(x = 2e5 + z))
    Q2$cache$centered <- Q$cache$centered
    expect_identical(XtX:::xtx_p_center(Q2)$T[1L, 2L], -2e5)
})
