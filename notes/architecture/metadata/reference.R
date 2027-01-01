## Independent oracle for the column schema, membership and arithmetic.
## Run from an installed package. See REFERENCES.md.
workers <- as.integer(Sys.getenv("XTX_THREADS", "1"))
stopifnot(workers %in% c(1L, 4L))
Sys.setenv(OPENBLAS_NUM_THREADS = workers, MKL_NUM_THREADS = workers, OMP_NUM_THREADS = workers)
options(xtx.threads = workers, contrasts = c("contr.treatment", "contr.poly"))
suppressPackageStartupMessages(library(XtX))

same <- function(got, want, where) {
    if (!identical(dim(got), dim(want)) || length(got) != length(want) || !isTRUE(all(got == want))) {
        stop(where, " disagrees with the reference", call. = FALSE)
    }
}

## Small dyadic values make every operation in the dense oracle exact.
## Permute all triples of two factors and an independent cluster.
i <- (7L * 0:26 + 5L) %% 27L
f <- 1L + i %% 3L
h <- 1L + i %/% 3L %% 3L
x <- 2048 + i - 13
d <- data.frame(case_id = i, x = x, f = LETTERS[f], h = LETTERS[h],
                cluster = c(-4L, 9L, 2L)[1L + i %/% 9L],
                w = ((5 * i + 4) %% 11 - 5) / 8, one = 1,
                y = c(-3, 4, 8)[f] + c(1, -2, 7)[f] * (x - 2048))
treatment <- rbind(c(0, 0), c(1, 0), c(0, 1))
effect <- rbind(c(1, 0), c(0, 1), c(-1, -1))
B <- diag(3)[h, ]
colnames(B) <- paste0("h", LETTERS[1:3])
labels <- c("(Intercept)", "x", "fB", "fC", "x:fB", "x:fC")

moments <- function(X, Z, w) {
    list(gram = crossprod(X, X * w), mixed = crossprod(X, Z * w),
         sx = crossprod(X, w), sz = crossprod(Z, w))
}
finish <- function(sx, sz) list(meat = crossprod(sx, sz))
bind <- design_compile(moments, designs = c("X", "Z"), coefficients = NULL, rows = "w")

## Check one program against an independently expanded numerical matrix.
check <- function(X, Z, A, label, mode, remote = FALSE) {
    message("Checking ", label)
    designs <- list(X = X, Z = Z)
    w <- if (remote) "w" else d$w
    ref <- t(A) %*% (d$w * A)
    mixed <- t(A) %*% (d$w * B)
    same(crossprod(X, w * X), ref, "ordinary Gram")
    step <- bind(designs)
    full <- step(w = w)
    same(full$gram, ref, "compiled Gram")
    same(full$mixed, mixed, "compiled rectangular product")
    same(step(w = w, outputs = "mixed")$mixed, full$mixed, "selection")

    if (remote) {
        ## Give every row its own key. No assumption about SQL scan order.
        rows <- bind(designs, by = "case_id")(w = "one", outputs = c("sx", "sz"))
        same(rows$keys, 0:26, "SQL row keys")
        same(rows$sx, A[order(i), ], "SQL left columns")
        same(rows$sz, B[order(i), ], "SQL right columns")
        by <- "cluster"
        keys <- sort(unique(d$cluster))
    } else {
        same(as.matrix(X), A, "left columns")
        same(as.matrix(Z), B, "right columns")
        k <- c(6L, 1L, 3L, 6L)
        l <- c(2L, 1L)
        same(crossprod(X[, k], w * Z[, l]), mixed[k, l], "repeated selection")
        keys <- c(unique(d$cluster), 17L)
        by <- design_groups(X, d["cluster"], levels = data.frame(cluster = keys))
    }
    G <- outer(d$cluster, keys, "==") * 1
    sx <- t(G) %*% (d$w * A)
    sz <- t(G) %*% (d$w * B)
    grouped <- bind(designs, by = by)(w = w)
    same(grouped$keys, keys, "group order")
    same(grouped$sx, sx, "grouped left score")
    same(grouped$sz, sz, "grouped right score")
    for (j in seq_along(keys)) {
        weights <- d$w * G[, j]
        same(grouped$gram[j, , ], t(A) %*% (weights * A), "grouped Gram")
        same(grouped$mixed[j, , ], t(A) %*% (weights * B), "grouped rectangular product")
    }
    meat <- bind(designs, by = by, then = finish)(w = w)$meat
    same(meat, t(sx) %*% sz, "two-stage rectangular product")
    if (!remote) {
        same(by %*% sx, G %*% sx, "broadcast")
        same(design_statistic(A, "sum", by = by), t(G) %*% A, "same groups on raw matrix")
    }

    if (mode == "treatment") same(colnames(X), labels, "treatment column order")
    same(colnames(Z), colnames(B), "full coding order")
    beta <- switch(mode,
        treatment = c(-2051, 1, 6151, -12277, -3, 6),
        sum = c(-4093, 2, 2042, 8193, -1, -4),
        mixed = c(-2051, 2, 6151, -12277, -1, -4)
    )
    same(drop(A %*% beta), d$y, "analytical slopes and intercepts")
    if (!remote) same(as.vector(X %*% beta), d$y, "projection")
    fit <- qr(X)
    got <- as.vector(qr.coef(fit, if (remote) "y" else d$y))
    stopifnot(fit$rank == 6L, length(got) == 6L,
              all(abs(got - beta) <= sqrt(.Machine$double.eps) * abs(beta)))
}

run <- function() {
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = as.character(workers))))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbWriteTable(con, "observations", d)
    direct <- design_blocks(list(list(names = paste0("h", LETTERS[1:3]), codes = h)), n = nrow(d))
    local <- design_matrix(~ 0 + h, d)
    sql <- design_matrix(~ 0 + h, con, table = "observations")
    for (mode in c("treatment", "sum", "mixed")) {
        is_treatment <- mode == "treatment"
        main <- if (mode == "sum") effect else treatment
        slope <- if (is_treatment) treatment else effect
        A <- cbind(1, x, main[f, ], x * slope[f, ])
        colnames(A) <- labels
        indicator <- if (mode == "sum") list(encoding = effect) else list(positions = 2:3)
        interaction <- if (is_treatment) list(positions = 2:3) else list(encoding = effect)
        X <- design_blocks(list(
            list(names = labels[1]), list(names = labels[2], values = list(x)),
            c(list(names = labels[3:4], codes = f), indicator),
            c(list(names = labels[5:6], codes = f, values = list(x)), interaction)
        ), n = nrow(d))
        check(X, direct, A, paste("blocks", mode), mode = mode)
        if (mode == "mixed") check(design_matrix(A), design_matrix(B), A, "dense mixed", mode)
        ## Omit C while keeping its columns, change row order and duplicate one row.
        take <- c(rev(which(f != 3L)), which(f == 1L)[1])
        lhs <- X[take, ]
        rhs <- direct[take, ]
        got <- bind(list(X = lhs, Z = rhs))(w = d$w[take], outputs = "mixed")
        same(got$mixed, t(A[take, ]) %*% (d$w[take] * B[take, ]), "absent level")
        if (mode == "mixed") next
        contrasts <- list(f = paste0("contr.", mode))
        L <- design_matrix(~ x * f, d, contrasts.arg = contrasts)
        R <- design_matrix(~ x * f, con, table = "observations", contrasts.arg = contrasts)
        same(colnames(L), colnames(R), "SQL column labels")
        check(L, local, A, paste("formula", mode), mode = mode)
        check(R, sql, A, paste("DuckDB", mode), remote = TRUE, mode = mode)
    }
}

run()

## In each group the large terms cancel exactly. The surviving middle
## term is (1 / a) * a * (1 / a) or half its negative.
for (power in c(80, 620)) {
    a <- 2^power
    levels <- rep(1:2, 3L)
    w <- c(1, 1, 1 / a, -0.5 / a, -1, -1)
    X <- design_blocks(list(list(names = c("a", "b"), codes = levels,
                                 values = list(c(a, a, 1 / a, 1 / a, a, a)))), n = 6L)
    Z <- design_matrix(matrix(a, 6L, 1L))
    want <- matrix(c(1 / a, -0.5 / a))
    same(crossprod(X, Z * w), want, "finite signed product")
    same(crossprod(X * w, Z), want, "finite signed product, left weight")
    batched <- crossprod(X[, c(2L, 1L, 2L)], Z * w, by = levels, groups = 2:1)
    ref <- diag(as.vector(want))[c(2L, 1L, 2L), 2:1]
    same(batched[, 1L, ], ref, "grouped signed selection")
    if (power == 80) {
        value <- bind(list(X = X, Z = Z))(w = w, outputs = "mixed")
        same(value$mixed, want, "prepared signed product")
    }
}
message("Metadata references passed in R with ", workers, " XtX thread(s).")
