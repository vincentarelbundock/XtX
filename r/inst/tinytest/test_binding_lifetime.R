if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE, xtx.fe_center = TRUE)
    on.exit(options(old))
    data_cache <- XtX:::xtx_data_cache
    same <- function(x, y) .Call(XtX:::C_xtx_same_storage, list(x), list(y))
    gram <- design_compile(function(X) list(G = crossprod(X)), coefficients = NULL)

    ## Joining plain vectors creates a private matrix. Binding the block
    ## again can reuse its checked snapshot.
    x <- c(1, 2, 3, 4, 5, 6)
    y <- c(2, 1, 2, 1, 2, 1)
    B <- design_blocks(list(list(names = c("x", "y"), values = list(x, y))), n = length(x))
    expect_true(is.environment(data_cache(B)))
    first <- gram(B)
    second <- gram(B)
    expect_true(same(environment(first)$data$X[[1L]], environment(second)$data$X[[1L]]))
    expect_equal(first()$G, unname(crossprod(cbind(x, y))))

    ## A public cache entry for a different matrix cannot replace the
    ## slot's answer. Restoring the frame loses its ownership proof.
    payload <- function(X) environment(gram(X))$data$X[[1L]]
    B$cache$dense_snapshot <- payload(matrix(0, length(x), 2L))
    expect_true(same(payload(B), environment(first)$data$X[[1L]]))
    expect_identical(gram(B)()$G, first()$G)
    B$cache$dense_snapshot <- NULL
    copy <- unserialize(serialize(B, NULL))
    expect_null(data_cache(copy))
    expect_false(same(payload(copy), payload(copy)))
    expect_identical(gram(copy)()$G, first()$G)

    ## Matching values do not establish ownership. Reordering the block
    ## alongside a borrowed matrix preserves only its own native slot.
    pair <- cbind(cbind(x, y), B)
    expect_null(data_cache(pair))
    snapshot <- function(i) .Call(XtX:::C_xtx_dense_snapshot,
                                  XtX:::xtx_vars(pair)[[i]], XtX:::xtx_frame_owner(pair))
    expect_true(same(snapshot(2L), payload(B)))
    expect_false(same(snapshot(1L), snapshot(1L)))

    ## The dense limits apply to the stored magnitudes even after a
    ## structured operation rejected the same buffer.
    scanned <- function(v) {
        Z <- design_blocks(list(list(names = c("x", "y"), values = list(rep(v, length(y)), y))), n = length(y))
        expect_false(XtX:::xtx_struct_ok(Z))
        Z
    }
    expect_identical(gram(scanned(2^-220))()$G[1L, 1L], 6 * 2^-440)
    for (v in c(2^-420, 2^420, Inf)) {
        expect_error(gram(scanned(v)), "Non-finite design entries or unsupported product range")
    }

    ## A caller's matrix remains borrowed. Selecting a strict subset
    ## creates a new private matrix containing only the chosen columns.
    F <- design_blocks(list(list(names = c("a", "b"), codes = gl(2, 3))), length(x))
    M <- cbind(x, y)
    mixed <- cbind(F, M)
    expect_null(data_cache(mixed))
    expect_true(same(XtX:::xtx_vars(mixed)[[2L]], M))
    picked <- cbind(mixed[, c(1L, 4L)], z = x)
    expect_true(is.environment(data_cache(picked)))
    expect_equal(as.matrix(picked), cbind(a = c(1, 1, 1, 0, 0, 0), y, z = x))
    expect_null(data_cache(mixed))
    expect_false(same(XtX:::xtx_vars(XtX:::xtx_freeze(mixed))[[2L]], M))

    ## A QR basis can survive a replacement. Neither that square matrix
    ## nor the centered frame belongs to a prepared numerical binding.
    d <- data.frame(x = x + 100, f = gl(2, 3))
    D <- design_matrix(~ x * f, d)
    center <- XtX:::xtx_p_center(D)
    expect_false(is.null(center))
    expect_false(is.null(D$cache$center_closed))
    moved <- XtX:::design_replace(D, list(x = d$x + 1))
    expect_identical(moved$cache$center_closed, D$cache$center_closed)
    expect_null(moved$cache$centered)
    shifted <- XtX:::xtx_p_center(moved)
    expect_identical(-center$T[1L, 2L], mean(d$x))
    expect_identical(-shifted$T[1L, 2L], mean(d$x + 1))
    expect_identical(as.matrix(shifted$x), as.matrix(center$x))
    bound <- environment(gram(D))$data$X[[1L]]
    expect_true(same(.subset2(bound, "setup"), .subset2(D, "setup")))
    expect_null(bound$cache$center_closed)
    expect_null(bound$cache$centered)
    expect_null(attr(bound$setup, "xtx_shared")$center_closed)

    ## The compiler can omit declared inputs. Keep the argument positions
    ## and alignment checks, without keeping the unused buffers alive.
    score <- function(Z, X, b, extra, y) {
        other <- as.vector(Z %*% b) + extra
        list(s = crossprod(X, y - as.vector(X %*% b)))
    }
    bind <- design_compile(score, designs = c("Z", "X"), fixed = c("extra", "y"))
    inputs <- list(y = y, extra = x)
    expect_error(bind(list(X = D, Z = D[6:1, ]), fixed = inputs), "row selections")
    owned <- design_own(list(X = D, Z = as.matrix(D)), inputs)
    step <- bind(owned)
    payload <- environment(step)$data
    expect_null(payload$X$Z)
    expect_null(payload$fixed$extra)
    expect_false(is.null(owned$.rows$X$Z))
    expect_identical(owned$.rows$fixed$extra, x)
    b <- seq_len(ncol(D))
    ref <- as.vector(score(as.matrix(D), as.matrix(D), b, x, y)$s)
    expect_equal(step(b = b)$s, ref)
    restored <- unserialize(serialize(step, NULL))
    expect_identical(restored(b = b), step(b = b))
})

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE)
    on.exit(options(old))
    total <- function(X, u) list(value = sum(u))
    X <- matrix(Inf, 6L, 3L)
    y <- c(1, -2, 3, 4, -5, 6)
    key <- c(2L, 1L, 3L, 3L, 1L, 2L)
    ## These entries fail a numerical snapshot. A sum needs only the
    ## original dimensions, even when that snapshot was made earlier.
    bind <- design_compile(total, coefficients = NULL, rows = "u")
    expect_error(design_own(X), "Non-finite")
    for (input in list(X, design_own(matrix(0, 6L, 3L)))) {
        step <- bind(input)
        expect_identical(environment(step)$data$X$X, dim(X))
        expect_identical(step(u = y)$value, sum(y))
        grouped <- design_prepare(total, input, fixed = list(u = y), coefficients = NULL, by = key)
        expect_equal(grouped()$value, as.vector(rowsum(matrix(y), key)))
    }
    expect_error(bind(matrix("a", 6L)), "numeric matrix")
    expect_error(bind(matrix(0, 6L, 0L)), "one column")
    D <- design_matrix(~ y, data.frame(y))
    expect_error(bind(2 * D), "plain local")

    ## The grouped stage cannot reach Z or z. Its two outputs can
    ## still request either of the other tables on any later call.
    tables <- function(Z, X, b, z, y, w) {
        list(other = crossprod(Z, z + drop(Z %*% b)), score = crossprod(X, y), total = sum(w))
    }
    finish <- function(total, score) list(A = crossprod(score), B = crossprod(total, score))
    plan <- design_compile(tables, designs = c("Z", "X"), fixed = c("z", "y", "w"))
    inputs <- list(w = y + 1, y = y, z = rep(NA_real_, 6L))
    designs <- list(X = D, Z = X)
    expect_error(plan(designs, inputs, by = key), "Non-finite")
    expect_error(plan(list(X = D, Z = D[6:1, ]), inputs, by = key, then = finish), "row selections")
    expect_error(plan(list(X = D, Z = X[-1L, ]), inputs, by = key, then = finish), "same number")
    expect_error(plan(designs, within(inputs, z <- y[-1L]), by = key, then = finish), "length")
    expect_error(plan(designs, within(inputs, z <- letters[1:6]), by = key, then = finish), "numeric vector")
    step <- plan(designs, inputs, by = key, then = finish)
    saved <- environment(step)$data
    expect_identical(saved$X$Z, dim(X))
    expect_null(saved$fixed$z)
    expect_null(saved$alignment)
    expected <- finish(rowsum(matrix(y + 1), key), rowsum(cbind(1, y) * y, key))
    inputs$w[] <- NA_real_
    restored <- unserialize(serialize(step, NULL))
    for (run in list(step, restored)) {
        expect_equal(run(b = rep(0, 3L), outputs = "A")$A, unname(expected$A))
        expect_equal(run(b = rep(0, 3L), outputs = "B")$B, unname(expected$B))
    }
})
