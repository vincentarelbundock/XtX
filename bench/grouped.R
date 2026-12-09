# Grouped operations, raw xtx (no fitting): coding keys, matching new data
# to levels, grouped sums and lookups, grouped sums of designs and of
# contrasts (D1 - D0), sparse aggregation crossprod(W, D), on one thread
# (several threads: website/benchmarks/threads.R).
#
#   Rscript bench/grouped.R                       # the installed xtx
#   Rscript bench/grouped.R lib_main lib_branch   # builds side by side
#
# Each library (a folder with an installed xtx, put first on the library
# path) runs in a fresh process, pinned to one core when taskset exists,
# and the rounds alternate between them, so that a busy machine slows both
# alike. Times are the minimum of REPS runs (default 5), in milliseconds,
# with gc() before each run: the median of a few runs can double from
# garbage collection alone. N (default 1e6) is the number of rows.
# collapse, when installed, gives a reference for the operations it has.
args <- commandArgs(trailingOnly = TRUE)
self <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
if (!nzchar(Sys.getenv("XTX_BENCH_WORKER"))) {
    libs <- if (length(args)) normalizePath(args) else ""
    rounds <- as.integer(Sys.getenv("ROUNDS", "2"))
    pin <- if (nzchar(Sys.which("taskset"))) c("taskset", "-c", Sys.getenv("CORE", "2")) else character()
    res <- list()
    for (r in seq_len(rounds)) for (l in libs) {
        out <- tempfile(fileext = ".rds")
        env <- c(XTX_BENCH_WORKER = "1", XTX_BENCH_LIB = l, XTX_BENCH_OUT = out)
        cmd <- c(pin, file.path(R.home("bin"), "Rscript"), shQuote(self))
        status <- system2(cmd[1L], cmd[-1L], env = paste0(names(env), "=", env))
        if (status != 0L) stop("the run for ", if (nzchar(l)) l else "the installed xtx", " failed")
        t <- readRDS(out)
        key <- if (nzchar(l)) basename(l) else "xtx"
        res[[key]] <- if (is.null(res[[key]])) t else pmin(res[[key]], t)
    }
    ## (rows by name: a build may lack some operations)
    rows <- unique(unlist(lapply(res, names)))
    tab <- vapply(res, function(t) unname(t[rows]), numeric(length(rows)))
    tab <- matrix(tab, nrow = length(rows), dimnames = list(rows, names(res)))
    if (length(res) == 2L) tab <- cbind(tab, ratio = round(tab[, 1L] / tab[, 2L], 2))
    print(tab)
    quit(save = "no")
}

lib <- Sys.getenv("XTX_BENCH_LIB")
if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
suppressMessages({library(xtx); library(Matrix)})
has_collapse <- requireNamespace("collapse", quietly = TRUE)
reps <- as.integer(Sys.getenv("REPS", "5"))
n <- as.numeric(Sys.getenv("N", "1e6"))
design_threads(1L)
ms <- function(e) {
    e <- substitute(e)
    env <- parent.frame()
    min(replicate(reps, system.time(eval(e, env), gcFirst = TRUE)[[3L]])) * 1000
}
## grouped sums of a design by a vector: design_statistic(), or group_sums()
## in builds before it, or colSums(x, group =) before that
gsum <- if ("design_statistic" %in% getNamespaceExports("xtx")) {
    function(x, g) design_statistic(x, "sum", by = g)
} else if ("group_sums" %in% getNamespaceExports("xtx")) {
    function(x, g) group_sums(x, g)
} else {
    function(x, g) colSums(x, group = g)
}
out <- c()
set.seed(1)
d <- data.frame(y = rnorm(n), x1 = rnorm(n), x2 = rnorm(n),
                id = sample(n / 10, n, TRUE), firm = sample(2000, n, TRUE), yr = sample(20, n, TRUE),
                s = sample(sprintf("s%04d", 1:500), n, TRUE),
                f = factor(sample(10, n, TRUE)), tr = factor(sample(c("a", "b"), n, TRUE)))
D1col <- design_matrix(y ~ x1, d)

## coding keys: one, two and three variables (mixed types)
out["code: 1 int key, 1e5 levels"] <- ms(design_groups(D1col, d["id"]))
out["code: firm x yr"] <- ms(design_groups(D1col, d[c("firm", "yr")]))
out["code: id x firm (many pairs)"] <- ms(design_groups(D1col, d[c("id", "firm")]))
out["code: firm x s x yr (mixed)"] <- ms(design_groups(D1col, d[c("firm", "s", "yr")]))
if (has_collapse) out["  collapse::GRP firm x s x yr"] <- ms(collapse::GRP(d[c("firm", "s", "yr")], sort = TRUE))

## new data matched to known levels
g2 <- design_groups(D1col, d[c("firm", "yr")])
nd <- d[sample(n), ]
out["match: newdata firm x yr"] <- ms(design_groups(D1col, nd[c("firm", "yr")], levels = g2$levels))
gs <- design_groups(D1col, d[c("firm", "s")])
out["match: newdata firm x s"] <- ms(design_groups(D1col, nd[c("firm", "s")], levels = gs$levels))

## grouped sums and lookups of plain columns
gi <- design_groups(D1col, d["id"])
X <- as.matrix(d[c("y", "x1", "x2")])
out['design_statistic: 3 cols, 1e5 groups'] <- ms(design_statistic(X, "sum", by = gi))
out["lookup: 3 cols, 1e5 groups"] <- ms(group_lookup(design_statistic(X, "sum", by = gi), gi))
ni <- design_statistic(1, "sum", by = gi)[, 1L]
out["within: 3 cols, 1e5 groups"] <- ms(X - group_lookup(design_statistic(X, "sum", by = gi) / ni, gi))
if (has_collapse) {
    gc_ <- collapse::GRP(d$id)
    out["  collapse::fsum 3 cols"] <- ms(collapse::fsum(X, gc_))
    out["  collapse::fwithin 3 cols"] <- ms(collapse::fwithin(X, gc_))
}

## grouped sums of a design and of a contrast (marginaleffects)
D <- design_matrix(y ~ tr * (x1 + f) + x2, d)
d1 <- d; d1$tr <- factor("b", levels = c("a", "b"))
d0 <- d; d0$tr <- factor("a", levels = c("a", "b"))
D1 <- design_matrix(D, d1)
D0 <- design_matrix(D, d0)
out["sums of D by vector: 2e3 groups"] <- ms(gsum(D, d$firm))
out["sums of D by vector: 1e5 groups"] <- ms(gsum(D, d$id))
out["sums of D1 - D0 by vector: 2e3"] <- ms(gsum(D1 - D0, d$firm))
out["sums of D1 - D0 by vector: 1e5"] <- ms(gsum(D1 - D0, d$id))
if ("design_statistic" %in% getNamespaceExports("xtx")) {
    gf <- design_groups(D1col, d["firm"])
    out['design_statistic(D, "sum", by = grouping): 2e3'] <- ms(design_statistic(D, "sum", by = gf))
    out['design_statistic(D, "sum", by = grouping): 1e5'] <- ms(design_statistic(D, "sum", by = gi))
}
out["design_group_sums: 2 groupings"] <- ms(xtx:::design_group_sums(D, list(xtx:::xtx_c_codes(gi$codes, gi$G),
                                                                            xtx:::xtx_c_codes(d$firm, 2000L))))

## sparse aggregation: each row in two results
W <- sparseMatrix(i = c(seq_len(n), sample(n)), j = c(d$firm, sample(2000, n, TRUE)), x = 1, dims = c(n, 2000))
out["crossprod(W, D): 2 entries/row"] <- ms(crossprod(W, D))
out["crossprod(W, D1 - D0)"] <- ms(crossprod(W, D1 - D0))

saveRDS(round(out), Sys.getenv("XTX_BENCH_OUT"))
