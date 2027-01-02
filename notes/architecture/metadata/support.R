## Run with a probe.py build. Each stderr label precedes its native counts.
workers <- Sys.getenv("XTX_THREADS", "1")
stopifnot(workers %in% c("1", "4"))
workers <- as.integer(workers)
Sys.setenv(OPENBLAS_NUM_THREADS = workers, OMP_NUM_THREADS = workers, MKL_NUM_THREADS = workers)
options(xtx.threads = workers, contrasts = c("contr.treatment", "contr.poly"))
suppressPackageStartupMessages(library(XtX))

products <- function(X, w) list(score = crossprod(X, w), gram = crossprod(X, X * w))
bind <- design_compile(products, coefficients = NULL, rows = "w")

## Compare the same weighted product across origins and interfaces. The
## interaction can use the same codes but a different encoding than f.
blocks <- function(x, g, main, slope = main) {
    pos <- 2:g$G
    design_blocks(list(
        list(names = "one"), list(names = "x", values = list(x)),
        c(list(names = paste0("f", pos), codes = g), main),
        c(list(names = paste0("xf", pos), codes = g, values = list(x)), slope)
    ), n = length(x))
}

check_routes <- function(X, x, f, g, w) {
    k <- g$G
    d <- data.frame(x, f = factor(f, levels = seq_len(k)))
    ## Independent row definitions. All products and sums are small integers.
    treatment <- outer(f, 2:k, "==")
    effect <- outer(f, seq_len(k - 1L), "==") * 1
    effect[f == k, ] <- -1
    signed <- list(encoding = rbind(diag(k - 1L), -1))
    for (mode in c("treatment", "sum", "mixed")) {
        main <- if (mode == "sum") effect else treatment
        slope <- if (mode == "treatment") treatment else effect
        A <- unname(cbind(1, x, main, x * slope))
        ref <- t(A) %*% (w * A)
        direct <- switch(mode, treatment = X, sum = blocks(x, g, signed),
                         mixed = blocks(x, g, list(positions = 2:k), signed))
        designs <- list(blocks = direct)
        if (mode != "mixed") {
            designs$formula <- design_matrix(~ x * f, d, contrasts.arg = list(f = paste0("contr.", mode)))
        }
        for (origin in names(designs)) {
            D <- designs[[origin]]
            stopifnot(identical(dim(D), dim(A)), all(as.matrix(D) == A))
            step <- bind(D)
            label <- paste0("R k=", k, " by=none threads=", workers, " ", origin, " ", mode)
            message(label, " ordinary gram")
            got <- crossprod(D, D * w)
            stopifnot(identical(unname(got), ref))
            message(label, " prepared gram")
            got <- step(w = w, outputs = "gram")
            stopifnot(identical(names(got), "gram"), identical(unname(got$gram), ref))
            cat(label, "checked ordinary and prepared gram against dense oracle\n")
        }
    }
}

n <- 4096L
i <- (2039L * (seq_len(n) - 1L) + 37L) %% n
x <- (5L * i + 1L) %% 17L - 8
w <- (17L * i + 3L) %% 13L - 6
for (k in c(64L, 256L)) {
    ## Balanced memberships. At 64 levels every f,h pair occurs once.
    f <- 1L + i %% k
    shuffled <- 1L + (i + i %/% k + 1L) %% k
    g <- design_groups(matrix(x), f)
    h <- design_groups(matrix(x), shuffled)
    pos <- 2:k
    X <- blocks(x, g, list(positions = pos))
    if (k == 64L) check_routes(X, x, f, g, w)
    owner <- design_own(X)
    outputs <- if (k == 64L) c("score", "gram") else "score"
    for (label in c("g", "h")) {
        ids <- if (label == "g") f else shuffled
        step <- bind(owner, by = if (label == "g") g else h)
        message("R k=", k, " by=", label, " ", paste(outputs, collapse = ","),
                " threads=", workers, " blocks treatment prepared")
        got <- step(w = w, outputs = outputs)
        stopifnot(identical(names(got), c("keys", outputs)), identical(as.integer(got$keys), seq_len(k)))
        for (j in seq_len(k)) {
            take <- ids == j
            F <- outer(f[take], pos, "==")
            A <- unname(cbind(1, x[take], F, x[take] * F))
            W <- w[take] * A
            stopifnot(identical(got$score[j, ], colSums(W)))
            if ("gram" %in% outputs) stopifnot(identical(got$gram[j, , ], t(A) %*% W))
        }
        cat(sprintf("R n=%d p=%d k=%d by=%s checked score=%d gram=%d values\n",
                    n, ncol(X), k, label, length(got$score), length(got$gram)))
    }
}
