# Run installed XtX or pass R library directories for side-by-side measurements.
#   THREADS=1 Rscript bench/grouped.R
#   THREADS=4 Rscript bench/grouped.R .arch/study/main/lib .arch/study/meta0/lib
# N=1000000 REPS=5 ROUNDS=2. CORE optionally supplies a taskset CPU list.
# Set XTX_REVISION for a single install without a sibling rev file, and
# XTX_SERIES=prototype for experimental runs (default production).
#
# XTX_SECTION=groups or interaction runs the same checks and timers as
# bench/grouped.py. See notes/architecture/metadata/PROFILING.md for cases
# and memory limits. Each TSV row is a warm median. prepared_api=absent
# means the build could not supply the prepared rows. XTX_SECTION=legacy
# gives just the original table of minimum milliseconds, including collapse
# if installed. Default all writes that table to stderr to keep stdout TSV.
args <- commandArgs(trailingOnly = TRUE)
self <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
threads <- as.integer(Sys.getenv("THREADS", "1"))
reps <- as.integer(Sys.getenv("REPS", "5"))
n <- as.integer(Sys.getenv("N", "1e6"))
if (!nzchar(Sys.getenv("XTX_BENCH_WORKER"))) {
    libs <- if (length(args)) normalizePath(args, mustWork = TRUE) else dirname(find.package("XtX"))
    labels <- make.unique(ifelse(basename(libs) == "lib", basename(dirname(libs)), basename(libs)))
    if (!length(args)) labels <- "XtX"
    section <- Sys.getenv("XTX_SECTION", "all")
    series <- Sys.getenv("XTX_SERIES", "production")
    rounds <- as.integer(Sys.getenv("ROUNDS", "2"))
    parts <- c("legacy", "groups", "interaction")
    stopifnot(section %in% c("all", parts), series %in% c("production", "prototype"),
              all(file.exists(file.path(libs, "XtX", "DESCRIPTION"))),
              threads %in% c(1L, 4L), rounds > 0L, reps > 0L, n >= 64L)
    if (section != "all") parts <- section
    revisions <- vapply(libs, function(lib) {
        rev <- file.path(dirname(lib), "rev")
        if (file.exists(rev)) return(readLines(rev, n = 1L))
        if (length(libs) == 1L) return(Sys.getenv("XTX_REVISION", "unknown"))
        "unknown"
    }, character(1))
    if (any(revisions == "unknown")) message("Unlabelled installation. Set XTX_REVISION in a single-build run.")
    core <- Sys.getenv("CORE")
    pin <- if (nzchar(core)) c("taskset", "-c", core)
    limits <- c(OMP_NUM_THREADS = threads, OPENBLAS_NUM_THREADS = threads, MKL_NUM_THREADS = threads,
                BLIS_NUM_THREADS = threads, OPENBLAS_DEFAULT_NUM_THREADS = threads,
                VECLIB_MAXIMUM_THREADS = threads, OMP_THREAD_LIMIT = threads,
                OMP_DYNAMIC = "FALSE", MKL_DYNAMIC = "FALSE")
    res <- list()
    header <- TRUE
    for (r in seq_len(rounds)) {
        order <- seq_along(libs)
        if (r %% 2L == 0L) order <- rev(order)
        for (i in order) for (part in parts) {
            out <- tempfile(fileext = ".rds")
            env <- c(limits, XTX_BENCH_WORKER = part, XTX_BENCH_LIB = libs[[i]], XTX_BENCH_OUT = out,
                     XTX_SECTION = part, XTX_REVISION = revisions[[i]])
            cmd <- c(pin, file.path(R.home("bin"), "Rscript"), "--vanilla", self, threads, n, reps)
            lines <- system2(cmd[1L], shQuote(cmd[-1L]), stdout = TRUE,
                             env = paste0(names(env), "=", shQuote(env)))
            if (!is.null(attr(lines, "status"))) stop(labels[i], " ", part, " failed")
            if (part == "legacy") {
                t <- readRDS(out)
                unlink(out)
                key <- labels[i]
                message(key, " ", series, " ", revisions[[i]], " legacy, threads=", threads, " round=", r)
                res[[key]] <- if (is.null(res[[key]])) t else pmin(res[[key]], t)
            } else {
                if (!length(lines)) next  # unsupported section, reported by worker
                stopifnot(length(lines) > 1L, startsWith(lines[1L], "revision\tlanguage\t"))
                if (header) cat("series\tbuild\tround\tprepared_api\t", lines[1L], "\n", sep = "")
                header <- FALSE
                api <- if (any(grepl("\tprepared_", lines, fixed = TRUE))) "present" else "absent"
                writeLines(paste(series, labels[i], r, api, lines[-1L], sep = "\t"))
            }
        }
    }
    if (length(res)) {
        rows <- unique(unlist(lapply(res, names)))
        tab <- vapply(res, function(t) unname(t[rows]), numeric(length(rows)))
        tab <- matrix(tab, nrow = length(rows), dimnames = list(rows, names(res)))
        if (length(res) == 2L) tab <- cbind(tab, ratio = round(tab[, 1L] / tab[, 2L], 2))
        writeLines(capture.output(print(tab)), if (section == "legacy") stdout() else stderr())
    }
    quit(save = "no")
}

lib <- Sys.getenv("XTX_BENCH_LIB")
.libPaths(c(lib, .libPaths()))
options(xtx.threads = threads)
suppressPackageStartupMessages(library(XtX))
stopifnot(normalizePath(find.package("XtX")) == normalizePath(file.path(lib, "XtX")))
if (Sys.getenv("XTX_BENCH_WORKER") != "legacy") {
    if (Sys.getenv("XTX_SECTION") == "groups" && !"design_statistic" %in% getNamespaceExports("XtX")) {
        message(lib, " has no design_statistic(). Group measurements unavailable.")
    } else {
        source(file.path(dirname(self), "..", "notes", "architecture", "metadata", "bench.R"))
    }
    quit(save = "no")
}

suppressPackageStartupMessages(library(Matrix))
has_collapse <- requireNamespace("collapse", quietly = TRUE)
ms <- function(e) {
    e <- substitute(e)
    env <- parent.frame()
    min(replicate(reps, system.time(eval(e, env), gcFirst = TRUE)[[3L]])) * 1000
}
## grouped sums of a design by a vector: design_statistic(), or group_sums()
## in builds before it, or colSums(x, group =) before that
gsum <- if ("design_statistic" %in% getNamespaceExports("XtX")) {
    function(x, g) design_statistic(x, "sum", by = g)
} else if ("group_sums" %in% getNamespaceExports("XtX")) {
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
out["sums of 3 cols by grouping: 1e5 groups"] <- ms(gsum(X, gi))
out["lookup: 3 cols, 1e5 groups"] <- ms(gi %*% gsum(X, gi))
ni <- gsum(1, gi)[, 1L]
out["within: 3 cols, 1e5 groups"] <- ms(X - gi %*% (gsum(X, gi) / ni))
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
if (any(c("design_statistic", "group_means") %in% getNamespaceExports("XtX"))) {
    gf <- design_groups(D1col, d["firm"])
    out["sums of D by grouping: 2e3"] <- ms(gsum(D, gf))
    out["sums of D by grouping: 1e5"] <- ms(gsum(D, gi))
    out["sums of D by 2 groupings"] <- ms(gsum(D, list(gi, gf)))
}

## sparse aggregation: each row in two results
W <- sparseMatrix(i = c(seq_len(n), sample(n)), j = c(d$firm, sample(2000, n, TRUE)), x = 1, dims = c(n, 2000))
out["crossprod(W, D): 2 entries/row"] <- ms(crossprod(W, D))
out["crossprod(W, D1 - D0)"] <- ms(crossprod(W, D1 - D0))

if (n != 1000000L) names(out) <- sub("1e5", format(n %/% 10L), names(out), fixed = TRUE)
saveRDS(round(out), Sys.getenv("XTX_BENCH_OUT"))
