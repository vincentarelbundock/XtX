## One build, input and thread setting per process. See run.py.
library(XtX)
args <- commandArgs(TRUE)
folder <- args[1]
layout <- args[2]
n <- as.integer(args[3])
p <- as.integer(args[4])
threads <- as.integer(args[5])
reps <- as.integer(args[6])
ops <- strsplit(args[7], ",", fixed = TRUE)[[1]]
options(xtx.threads = if (threads) threads else NULL)
stopifnot(startsWith(find.package("XtX"), paste0(Sys.getenv("XTX_EXPECT"), "/")))
now <- microbenchmark::get_nanotime
get_array <- function(name, type = double()) {
    path <- file.path(folder, name)
    readBin(path, type, n = file.size(path) / if (is.integer(type)) 4 else 8)
}
Y <- matrix(get_array("Y"), n)
u <- Y[, 1L]
w <- get_array("w")
g <- get_array("g", integer())
keep <- get_array("keep", integer()) + 1L
k <- length(keep)
refs <- list(gram = matrix(get_array("gram"), k), group = matrix(get_array("group"), ncol = k),
             rhs = matrix(get_array("rhs"), k))
refs$score <- refs$rhs[, 1L]

joint <- function(X, w, u) list(gram = crossprod(X, X * w), score = crossprod(X, u))

verify <- function(key, z) {
    if (key %in% c("joint", "separate")) return(max(verify("gram", z$gram), verify("score", z$score)))
    if (key == "both") return(max(verify("gram", z$gram), verify("plain", z$plain)))
    if (key == "prepared") key <- "gram"
    if (key %in% c("plain", "gram")) stopifnot(identical(unname(z), t(unname(z))))
    val <- switch(key, plain = , gram = z[keep, keep, drop = FALSE], group = z[, keep, drop = FALSE],
                  rhs = z[keep, , drop = FALSE], score = as.vector(z)[keep])
    ref <- refs[[key]]
    stopifnot(identical(dim(val), dim(ref)))
    err <- max(abs(val - ref) / (1 + abs(ref)))
    if (!is.finite(err) || err >= 2e-8) stop(key, " scaled gap ", err)
    err
}

if (layout == "continuous") {
    data <- matrix(get_array("X"), n)
} else {
    data <- data.frame(x = get_array("x"), b = get_array("b", integer()), f = factor(get_array("f", integer())))
    formula <- if (layout == "mixed") ~ x + b + f else ~ x * f
}
start <- now()
X <- if (layout == "continuous") design_matrix(data) else design_matrix(formula, data)
build <- (now() - start)/1e6
stopifnot(ncol(X) == p, nrow(X) == n)
start <- now()
step <- design_prepare(joint, X, coefficients = NULL, rows = c("w", "u"))
prep <- (now() - start)/1e6
start <- now()
groups <- design_groups(X, g)
coding <- (now() - start)/1e6
calls <- list(gram = function() crossprod(X, X * w), rhs = function() crossprod(X, Y),
              group = function() design_statistic(X, "sum", by = groups),
              joint = function() step(w = w, u = u), separate = function() joint(X, w, u))
if ("plain" %in% ops) {
    pair <- function(X, w) list(plain = crossprod(X), gram = crossprod(X, X * w))
    refs$plain <- base::crossprod(data)
    matrices <- design_prepare(pair, X, coefficients = NULL, rows = "w")
    calls$plain <- function() matrices(w = w, outputs = "plain")$plain
    calls$prepared <- function() matrices(w = w, outputs = "gram")$gram
    calls$both <- function() matrices(w = w)
}
invisible(gc())
for (key in ops) {
    count <- 1L
    fun <- calls[[key]]
    for (rep in 0:reps) {
        before <- proc.time()
        start <- now()
        for (i in seq_len(count)) ans <- fun()
        ms <- (now() - start)/1e6/count
        cpu <- 1000 * sum((proc.time() - before)[1:2])/count
        peak <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
        rss <- as.numeric(strsplit(peak, "[[:space:]]+")[[1]][2])
        cat(paste(key, rep, count, ms, cpu, rss, verify(key, ans), build, prep, coding,
                  XtX:::design_threads(), if (is.null(X$dense)) "structured" else "dense", sep = "\t"), "\n", sep = "")
        if (rep == 1L) count <- as.integer(min(512, max(1, 6/max(ms, .001))))
    }
}
