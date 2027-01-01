## Run with a probe.py build. Each stderr label precedes its native counts.
Sys.setenv(OPENBLAS_NUM_THREADS = 1, OMP_NUM_THREADS = 1, MKL_NUM_THREADS = 1)
options(xtx.threads = 1L)
suppressPackageStartupMessages(library(XtX))

products <- function(X, w) list(score = crossprod(X, w), gram = crossprod(X, X * w))
bind <- design_compile(products, coefficients = NULL, rows = "w")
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
    X <- design_blocks(list(
        list(names = "one"), list(names = "x", values = list(x)),
        list(names = paste0("f", pos), codes = g, positions = pos),
        list(names = paste0("xf", pos), codes = g, positions = pos, values = list(x))
    ), n = n)
    owner <- design_own(X)
    outputs <- if (k == 64L) c("score", "gram") else "score"
    for (label in c("g", "h")) {
        ids <- if (label == "g") f else shuffled
        step <- bind(owner, by = if (label == "g") g else h)
        message("R k=", k, " by=", label, " ", paste(outputs, collapse = ","))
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
