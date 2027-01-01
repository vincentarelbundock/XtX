## One method, fixture and thread budget per process. The driver compares
## the binary outputs across methods before publishing any timings.
args <- commandArgs(TRUE)
if (length(args) != 9L) stop("panel.R FOLDER LAYOUT N P THREADS REPS METHOD MODE OPS")
folder <- args[1L]
layout <- args[2L]
n <- as.integer(args[3L])
p <- as.integer(args[4L])
threads <- as.integer(args[5L])
reps <- as.integer(args[6L])
method <- args[7L]
modes <- if (args[8L] == "both") c("ready", "build") else args[8L]
ops <- strsplit(args[9L], ",", fixed = TRUE)[[1L]]
stopifnot(n > p, p >= 16L, threads >= 1L, reps >= 0L, method %in% c("base-r", "xtx-r"),
          all(modes %in% c("ready", "build")), length(ops) > 0L)
options(xtx.threads = threads, contrasts = c("contr.treatment", "contr.poly"))
xtx <- method == "xtx-r"
if (xtx) {
    suppressPackageStartupMessages(library(XtX))
    stopifnot(XtX:::design_threads() == threads)
}
if ("sparse" %in% ops) stopifnot(requireNamespace("Matrix", quietly = TRUE))
clock <- microbenchmark::get_nanotime

read_array <- function(name, count = n, type = double()) {
    path <- file.path(folder, name)
    stopifnot(file.size(path) == count * if (is.integer(type)) 4 else 8)
    x <- readBin(path, type, n = count)
    stopifnot(length(x) == count)
    x
}
if (layout == "continuous") {
    ## A single matrix-valued predictor keeps all p numeric columns in order.
    data <- structure(list(Z = matrix(read_array("X", n * p), n)),
                      class = "data.frame", row.names = seq_len(n))
    formula <- ~ 0 + Z
} else {
    data <- data.frame(x = read_array("x"), b = read_array("b", type = integer()),
                       f = factor(read_array("f", type = integer())))
    formula <- switch(layout, mixed = ~ x + b + f, interaction = ~ x * f, stop("Unknown layout"))
}
Y <- matrix(read_array("Y", n * 8L), n)
y <- Y[, 1L]
Y4 <- Y[, 1:4]
w <- read_array("w")
g <- read_array("g", type = integer())
B <- matrix(read_array("B", p * 8L), p)
beta <- B[, 1L]
V <- matrix(read_array("V", p * p), p)
outcome <- read_array("outcome")
counts <- read_array("counts")
penalty <- diag(p)
left <- seq_len(8L)
right <- p - 8L + left
stopifnot(all(g >= 0L & g < 64L), all(tabulate(g + 1L, 64L) > 1L))

## Both engines use the same penalized Newton iterations. The intercept,
## where present, has the same unit penalty as the other coefficients.
fit <- function(X, response, logistic) {
    b <- numeric(p)
    for (iteration in seq_len(40L)) {
        eta <- as.vector(X %*% b)
        mu <- if (logistic) plogis(eta) else exp(eta)
        weight <- if (logistic) mu * (1 - mu) else mu
        score <- as.vector(crossprod(X, response - mu)) - b
        H <- crossprod(X, X * weight) + penalty
        delta <- solve(H, score)
        b <- b + delta
        if (max(abs(delta)) < 1e-8) return(b)
    }
    stop("Newton iteration did not converge")
}

weighted <- function(X, w) list(gram = crossprod(X, X * w))
both <- function(X, w) list(plain = crossprod(X), gram = crossprod(X, X * w))
joint <- function(X, w, y) list(gram = crossprod(X, X * w), xty = crossprod(X, y))

logstep <- function(X, b, outcome) {
    mu <- plogis(as.vector(X %*% b))
    weight <- mu * (1 - mu)
    list(score = crossprod(X, outcome - mu), gram = crossprod(X, X * weight))
}

## Construct only the objects needed for this operation. A build call
## repeats this entire setup, even on every iteration of a timed batch.
prepare <- function(op) {
    X <- if (xtx) design_matrix(formula, data) else stats::model.matrix(formula, data)
    if (op %in% c("group", "means", "variance", "cluster", "counts")) {
        if (xtx) {
            groups <- design_groups(X, g)
        } else if (op %in% c("means", "variance", "counts")) {
            index <- g + 1L
            if (op != "counts") size <- tabulate(index, 64L)
        }
    }
    if (xtx && op == "logstep") {
        step <- design_prepare(logstep, X, fixed = list(outcome = outcome))
        return(function() step(b = beta))
    }
    if (xtx && op %in% c("prepared", "both", "joint")) {
        fun <- switch(op, prepared = weighted, both = both, joint = joint)
        rows <- if (op == "joint") c("w", "y") else "w"
        step <- design_prepare(fun, X, coefficients = NULL, rows = rows)
        if (op == "joint") return(function() step(w = w, y = y))
        if (op == "prepared") return(function() step(w = w)$gram)
        return(function() step(w = w))
    }
    switch(op,
        qr = function() qr.coef(qr(X), Y4),
        center = if (xtx) function() design_sweep(X, colMeans(X)) else function() sweep(X, 2L, colMeans(X)),
        dense = function() as.matrix(X),
        sparse = function() methods::as(X, "CsparseMatrix"),
        diagonal = if (xtx) function() gram_operator(X, w)$diagonal else function() colSums(X * (X * w)),
        repeatop = if (xtx) function() {
            A <- gram_operator(X, w)
            vapply(seq_len(8L), function(j) A$mult(B[, j]), numeric(p))
        } else function() {
            vapply(seq_len(8L), function(j) as.vector(crossprod(X, w * (X %*% B[, j]))), numeric(p))
        },
        logstep = function() logstep(X, beta, outcome),
        counts = if (xtx) function() design_statistic(groups, "counts") else function() tabulate(index, 64L),
        plain = function() crossprod(X),
        gram = , prepared = function() crossprod(X, X * w),
        xty = function() crossprod(X, y),
        rhs = function() crossprod(X, Y),
        xb = function() X %*% beta,
        predict = function() X %*% B,
        quadratic = if (xtx) function() quadratic_diagonal(X, V) else function() rowSums((X %*% V) * X),
        selected = function() crossprod(X[, left, drop = FALSE], X[, right, drop = FALSE] * w),
        group = if (xtx) function() design_statistic(X, "sum", by = groups) else function() rowsum(X, g),
        means = if (xtx) function() design_statistic(X, "mean", by = groups) else function() rowsum(X, g) / size,
        variance = if (xtx) function() design_statistic(X, "var", by = groups) else function() {
            means <- rowsum(X, g) / size
            rowsum((X - means[index, ])^2, g) / (size - 1L)
        },
        both = function() both(X, w),
        joint = , separate = function() joint(X, w, y),
        operator = if (xtx) function() gram_operator(X, w)$mult(beta) else
            function() crossprod(X, w * (X %*% beta)),
        cluster = if (xtx) function() crossprod(design_statistic(X, "sum", by = groups, weights = y)) else
            function() crossprod(rowsum(X * y, g)),
        ols = function() solve(crossprod(X), crossprod(X, y)),
        ridge = function() solve(crossprod(X) + penalty, crossprod(X, y)),
        logistic = function() fit(X, outcome, TRUE),
        poisson = function() fit(X, counts, FALSE),
        stop("Unknown operation: ", op)
    )
}

if (reps == 0L) {
    source(Sys.getenv("XTX_HEAP_R"))
    meter <- heap_meter()
}

measure <- function(mode, op) {
    run <- if (mode == "build") function() prepare(op)() else prepare(op)
    start <- clock()
    warm <- run()
    pilot <- clock() - start
    if (reps == 0L) {
        rm(warm)
        ans <- meter(run)
        cat(sprintf("%s\t%s\t%.0f\t%.0f\n", mode, op, ans$peak, ans$allocated))
        return(invisible(NULL))
    }
    if (op == "sparse") warm <- as.matrix(warm)
    check <- if (is.list(warm)) unlist(warm, use.names = FALSE) else as.double(warm)
    stopifnot(length(check) > 0L, all(is.finite(check)))
    writeBin(as.double(check), file.path(folder, paste("check", mode, op, sep = "-")))
    rm(check, warm)
    batch <- as.integer(min(512, ceiling(3e6 / max(1, pilot))))
    for (rep in seq_len(reps)) {
        start <- clock()
        for (j in seq_len(batch)) run()
        ms <- (clock() - start) / (1e6 * batch)
        cat(paste(mode, op, rep, batch, ms, sep = "\t"), "\n", sep = "")
    }
}

for (mode in modes) {
    invisible(gc())
    for (op in ops) measure(mode, op)
}
