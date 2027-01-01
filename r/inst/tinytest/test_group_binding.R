library(XtX)

## Reuse a grouping without retaining the table or building an indicator matrix.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    d <- data.frame(id = c(40L, 10L, 40L, 70L, 10L, 10L), x = 1:6,
                    year = c(1, 2, 2, 2, 1, 2))
    d$firm <- factor(c("b", "a", "b", "c", "a", "a"), levels = c("c", "absent", "a", "b"))
    M <- cbind(id = d$id, x = d$x)
    g <- design_groups(d, "id")
    expect_null(g$design)
    expect_identical(g$codes, c(2L, 1L, 2L, 3L, 1L, 1L))
    expect_identical(design_groups(M, "id", lazy = TRUE)$codes, g$codes)
    expect_identical(design_groups(M, d$id)$codes, g$codes)
    expect_error(design_groups(M, "unknown"), "Unknown")
    expect_error(design_groups(M, c(1L, 2L)), "per row")
    expect_error(design_groups(d, replace(d$id, 2, NA_integer_)), "missing")
    expect_error(design_statistic("x", "sum", by = g), "values")
    X <- design_matrix(~ x * firm, d)
    Z <- design_matrix(~ 0 + x, d)
    for (A in list(M, X, Z)) {
        B <- as.matrix(A)
        ref <- t(vapply(c(10L, 40L, 70L), function(i) colSums(B[d$id == i, , drop = FALSE]), numeric(ncol(B))))
        dim(ref) <- c(nrow(g$levels), ncol(B))
        means <- ref / c(3, 2, 1)
        expect_equal(unname(design_statistic(A, "sum", by = g)), unname(ref))
        expect_equal(unname(design_statistic(A, "mean", by = g)), unname(means))
        expect_equal(as.vector(g %*% means), as.vector(means[g$codes, , drop = FALSE]))
    }
    firms <- design_groups(d, "firm")
    expect_identical(firms$levels$firm, c("c", "a", "b"))
    expect_identical(firms$codes, c(3L, 2L, 3L, 1L, 2L, 2L))
    expect_identical(design_statistic(g, "components", by = firms), 3L)

    score <- function(X, u) list(s = crossprod(X, u))
    meat <- function(s) list(V = crossprod(s), again = crossprod(s))
    bind <- design_compile(score, coefficients = NULL, rows = "u")
    u <- c(1, 2, -3, 0, 2, -1)
    expect_identical(bind(M, by = g)(u = u), bind(M, by = d$id)(u = u))
    expect_identical(bind(X, by = firms)(u = u)$keys, firms$levels$firm)
    expect_error(bind(M, by = 2 * g), "unweighted")
    expect_error(bind(M[-1, ], by = g), "rows")

    ## Keep the consumer's supplied order and its empty groups. Unmatched
    ## rows can be looked up but cannot be reduced.
    lv <- data.frame(id = c(70L, 9L, 40L, 10L))
    matched <- design_groups(d, "id", levels = lv)
    expect_equal(as.vector(matched %*% lv$id), as.double(d$id))
    expected <- matrix(0, nrow(lv), ncol(M))
    for (i in seq_len(nrow(lv))) {
        take <- d$id == lv$id[i]
        expected[i, ] <- colSums(M[take, , drop = FALSE] * u[take])
    }
    grouped <- bind(M, by = matched)
    clustered <- design_prepare(score, M, coefficients = NULL, rows = "u", by = matched, then = meat)
    matched$codes[] <- 1L
    matched$levels$id[] <- 0L
    expect_equal(grouped(u = u), list(keys = lv$id, s = expected))
    expect_equal(grouped(u = 2 * u)$s, 2 * expected)
    expect_equal(clustered(u = u, outputs = "again"), list(again = crossprod(expected)))
    missing <- design_groups(d, "id", levels = lv[-1L, , drop = FALSE])
    expect_error(bind(M, by = missing), "has rows with no level")

    ## Multiple key columns describe G rows, independent of design widths.
    joint <- design_groups(d, c("id", "year"))
    pair <- function(X, Z, u) list(total = sum(u), mixed = crossprod(X, Z * u))
    bind_pair <- design_compile(pair, designs = c("X", "Z"), coefficients = NULL, rows = "u")
    step <- bind_pair(design_own(list(Z = Z, X = X)), by = joint)
    got <- step(u = u)
    expect_identical(got$keys, joint$levels)
    expect_identical(dim(got$mixed), c(joint$G, ncol(X), ncol(Z)))
    for (i in seq_len(joint$G)) {
        take <- d$id == joint$levels$id[i] & d$year == joint$levels$year[i]
        expected <- crossprod(as.matrix(X)[take, , drop = FALSE], as.matrix(Z)[take, , drop = FALSE] * u[take])
        expect_equal(as.vector(got$mixed[i, , ]), as.vector(expected))
        expect_equal(got$total[i], sum(u[take]))
    }
    expect_identical(step(u = u, outputs = "mixed"), got[c("keys", "mixed")])

    ## A selection has a distinct identity even at the original row count.
    revX <- X[6:1, ]
    own <- design_own(revX)
    gx <- design_groups(X, "firm")
    expect_error(design_statistic(revX, "sum", by = gx), "row selections")
    expect_error(bind(own, by = gx), "row selections")
    expect_error(bind_pair(list(X = X, Z = revX), by = g), "row selections")
    expect_error(bind_pair(list(X = X, Z = revX), by = d$id), "row selections")
    expect_error(crossprod(X, revX, by = d$id), "row selections")
    expect_error(crossprod(X, revX, by = g), "row selections")
    expect_error(crossprod(revX[, 1:2], X[, 1:2], by = g), "row selections")
    expect_error(crossprod(X, revX * u, by = g), "row selections")

    ## Selecting the combination once preserves the common order. It
    ## must not unify operands that already had distinct views.
    both <- (X + X)[6:1, ]
    gb <- design_groups(both, "firm")
    expect_equal(design_statistic(both, "sum", by = gb),
                 design_statistic(2 * as.matrix(revX), "sum", by = gb))
    expect_equal(crossprod(both, by = gb), crossprod(both, both, by = gb))
    expect_error(design_statistic((X + revX)[6:1, ], "sum", by = g), "row selections")
    same <- design_groups(revX, "firm")
    expect_equal(bind(own, by = same)(u = u), bind(as.matrix(revX), by = same)(u = u))
    expect_error(bind(X[6:1, ], by = same), "row selections")

    ## The first operand agrees, but the second design changes order.
    other <- design_matrix(~ x * firm, d)
    left <- design_groups(X + other, d$id)
    right <- design_groups(X + other[6:1, ], d$year)
    expect_error(crossprod(left, right), "row selections")
    expect_error(crossprod(right, left), "row selections")
})
