# Run in this directory against the installed package. Compare the two
# routes within one process, without reading or populating a fit's cache.
library(XtX)
run <- function(kind, p, trials) {
    L <- if (kind == "add") p - 1L else p %/% 2L
    d <- data.frame(g = factor(rep(seq_len(L), each = 4L)), x = 4096 + rep(c(-2, -1, 1, 2), L))
    D <- design_matrix(if (kind == "add") ~ g + x else ~ g * x, d)
    j <- if (kind == "add") 1L else seq_len(L)
    expected <- diag(p)
    expected[cbind(j, L + j)] <- -4096
    one <- function(direct) {
        attempts <- trials
        ok <- 0L
        for (i in seq_len(attempts)) {
            set.seed(1382L + i)
            ctr <- XtX:::xtx_center_memory(D$training_terms, D$vars, D$contrasts, design = if (direct) D)
            if (!is.null(ctr)) {
                stopifnot(max(abs(ctr$T - expected)) < 1e-8)
                ok <- ok + 1L
            }
        }
        if (direct) stopifnot(ok == attempts)
        ok
    }
    rows <- lapply(c(FALSE, TRUE), function(direct) {
        ok <- one(direct)
        n <- if (direct && p <= 256) 16L else 1L
        elapsed <- replicate(3L, system.time(for (i in seq_len(n)) one(direct), gcFirst = TRUE)[["elapsed"]])
        data.frame(kind, p, method = if (direct) "direct" else "prototype", ok, trials,
                   ms = median(elapsed) * 1000 / (n * trials))
    })
    do.call(rbind, rows)
}
grid <- expand.grid(kind = c("add", "cross"), p = c(32L, 64L, 128L, 256L, 2002L), stringsAsFactors = FALSE)
out <- lapply(seq_len(nrow(grid)), function(i) run(grid$kind[i], grid$p[i], if (grid$p[i] > 256L) 1L else 8L))
write.csv(do.call(rbind, out), "results.csv", row.names = FALSE, quote = FALSE)
