## Rscript group_width.R THREADS REPS dense|treatment|sum
## One case per process. Set BLAS limits before launching R.
args <- commandArgs(TRUE)
stopifnot(length(args) == 3L)
threads <- as.integer(args[1L])
reps <- as.integer(args[2L])
case <- args[3L]
stopifnot(threads %in% c(1L, 4L), reps > 0L, case %in% c("dense", "treatment", "sum"))
options(xtx.threads = threads)
suppressPackageStartupMessages(library(XtX))
stopifnot(XtX:::design_threads() == threads)
if (nzchar(Sys.getenv("XTX_EXPECT"))) stopifnot(startsWith(find.package("XtX"), Sys.getenv("XTX_EXPECT")))
now <- microbenchmark::get_nanotime
peak <- function() {
    line <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
    as.integer(strsplit(line, "[[:space:]]+")[[1L]][2L])
}

n <- 100000L
G <- 20000L
L <- 128L
p <- 2L * L
i <- seq_len(n) - 1L
key <- 1L + i %% G
J <- c(p, 3L, p, 2L)
if (case == "dense") {
    M <- matrix(0, n, p)
    for (j in seq_len(p)) M[, j] <- ((17L * i + 31L * (j - 1L)) %% 521L - 260L) / 32
    X <- design_matrix(M)
} else {
    x <- ((17L * i) %% 101L - 50L) / 32
    f <- 1L + (i + 3L * (i %/% G)) %% L
    map <- if (case == "sum") list(encoding = rbind(diag(L - 1L), -1)) else list(positions = 2:L)
    X <- design_blocks(list(
        list(names = "one"), list(names = "x", values = list(x)),
        c(list(names = paste0("f", 2:L), codes = f), map),
        c(list(names = paste0("xf", 2:L), codes = f, values = list(x)), map)
    ), n = n)
}
g <- design_groups(X, key)
stopifnot(ncol(X) == p, g$G == G)
run <- function() design_statistic(X[, J], "sum", by = g)

## All three high-water marks include setup. Construct the oracle afterwards.
invisible(gc())
before <- peak()
got <- run()
first <- peak()
got <- NULL
invisible(gc())
ms <- numeric(reps)
for (r in seq_len(reps)) {
    got <- NULL
    t0 <- now()
    got <- run()
    ms[r] <- (now() - t0) / 1e6
}
after <- peak()

## Only four dense columns. Small dyadic contributions sum exactly.
if (case == "dense") {
    A <- M[, J, drop = FALSE]
} else {
    main <- if (case == "sum") (f == 1L) - (f == L) else f == 2L
    slope <- x * (if (case == "sum") (f == L - 1L) - (f == L) else f == L)
    A <- cbind(slope, main, slope, x)
}
ref <- base::rowsum(A, key, reorder = FALSE)
stopifnot(identical(dim(got), dim(ref)), identical(rownames(got), rownames(ref)),
          identical(as.double(got), as.double(ref)))
cat("case\tthreads\treps\tn\tG\tp\tk\tmedian_ms\tbefore_peak_kib\tfirst_peak_kib\tafter_peak_kib\n")
cat(case, threads, reps, n, G, p, length(J), sprintf("%.6f", median(ms)), before, first, after, sep = "\t")
cat("\n")
