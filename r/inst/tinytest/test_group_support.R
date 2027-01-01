if (!at_home()) exit_file("at home only: not run on CRAN")
## The grouping can fix part of an encoded design, but only when the
## rows have that membership. Equal labels and counts are insufficient.
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    products <- function(X, Z, w) {
        list(gram = crossprod(X, X * w), mixed = crossprod(X, Z * w),
             reverse = crossprod(Z, X * w), other = crossprod(Z, Z * w),
             sx = crossprod(X, w), sz = crossprod(Z, w))
    }
    bind <- design_compile(products, designs = c("X", "Z"), coefficients = NULL, rows = "w")
    keys <- c(30, -4, 90, 3, 81, 12, 19, 40, -1, 20)
    k <- length(keys)
    positions <- 2:k
    for (empty in c(6L, 1L)) {
        ## Every pair of observed groups occurs once. The reference level
        ## is populated in the first design and absent in the second.
        active <- seq_len(k)[-empty]
        m <- length(active)
        n <- m * m
        i <- (17L * (seq_len(n) - 1L) + 4L) %% n
        gi <- active[1L + i %% m]
        hi <- active[1L + i %/% m]
        x <- (i %% 17L) - 8
        z <- x * c(2, -0.5, 1.5, -1)[1L + i %% 4L]
        w <- ((7L * i + 1L) %% 19L - 9) / 8
        group <- function(id, domain = keys) {
            design_groups(matrix(x), data.frame(key = keys[id]), levels = data.frame(key = domain))
        }
        g <- group(gi)
        h <- group(hi)
        F <- diag(k)[gi, positions]
        H <- diag(k)[hi, positions]
        X <- design_blocks(list(
            list(names = "one"), list(names = "x", values = list(x)),
            list(names = paste0("g", positions), codes = g, positions = positions),
            list(names = paste0("gx", positions), codes = g, positions = positions, values = list(x)),
            list(names = paste0("hx", positions), codes = h, positions = positions, values = list(x))
        ), n = n)
        A <- cbind(1, x, F, x * F, x * H)

        ## A reversed full encoding and a treatment slope use the same
        ## grouping. A signed contrast also exercises the general reader.
        perm <- diag(k)[, k:1]
        contrast <- perm
        contrast[1L, ] <- -1
        for (E in list(perm, contrast)) {
            Z <- design_blocks(list(
                list(names = paste0("e", seq_len(k)), codes = g, encoding = E),
                list(names = paste0("gz", positions), codes = g, positions = positions, values = list(z)),
                list(names = paste0("h", positions), codes = h, positions = positions)
            ), n = n)
            B <- cbind(E[gi, ], z * F, H)
            owner <- design_own(list(X = X, Z = Z))
            ## Each bind fixes one partition and leaves the other free.
            for (turn in c(1L, 2L, 1L)) {
                id <- if (turn == 1L) gi else hi
                step <- bind(owner, by = if (turn == 1L) g else h)
                for (outputs in list("mixed", c("sz", "gram", "sx"), NULL)) {
                    v <- if (is.null(outputs)) w else -2 * w
                    got <- step(w = v, outputs = outputs)
                    pieces <- lapply(seq_len(k), function(j) products(A, B, v * (id == j)))
                    selected <- if (is.null(outputs)) names(pieces[[1L]]) else outputs
                    expect_identical(names(got), c("keys", selected))
                    expect_identical(unname(got$keys), keys)
                    for (name in selected) {
                        parts <- lapply(pieces, `[[`, name)
                        ref <- if (name %in% c("sx", "sz")) {
                            do.call(rbind, lapply(parts, as.vector))
                        } else {
                            aperm(simplify2array(parts), c(3L, 1L, 2L))
                        }
                        expect_identical(unname(got[[name]]), unname(ref))
                    }
                }
            }

            ## Selected batches omit rows of other groups but retain the
            ## requested empty group, column repetitions and caller order.
            left <- c(ncol(A), 1L, ncol(A), 2L)
            right <- c(k + 5L, 2L, 1L, ncol(B), k)
            keep <- c(k, empty, 2L)
            sub <- crossprod(X[, left], Z[, right] * w, by = g, groups = keep)
            for (j in seq_along(keep)) {
                ref <- crossprod(A[, left], B[, right] * (w * (gi == keep[j])))
                expect_identical(unname(sub[, , j]), unname(ref))
            }
        }
        ## An omitted observed key is different from a declared empty group.
        expect_error(bind(owner, by = group(gi, keys[-2L])), "no level")
    }
})
