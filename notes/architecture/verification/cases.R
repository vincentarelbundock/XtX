## R driver for oracle.py. Send binary64 values in hexadecimal and column order.
options(xtx.threads = as.integer(Sys.getenv("XTX_THREADS")), matprod = "default")
suppressPackageStartupMessages(library(XtX))
root <- commandArgs(trailingOnly = TRUE)[1L]
read_data <- function(name) {
    path <- file.path(root, name)
    readBin(path, "double", n = file.size(path) / 8, endian = "little")
}
emit <- function(name, value) {
    shape <- if (is.null(dim(value))) length(value) else dim(value)
    cat(name, paste(shape, collapse = ","), paste(sprintf("%a", as.double(value)), collapse = " "),
        sep = "\t")
    cat("\n")
}

products <- function(X, Z, u, w) {
    list(score = crossprod(X, u), gram = crossprod(X, X * w), rect = crossprod(X, Z * w))
}
masked <- function(X, eta, bad) {
    p <- plogis(eta)
    q <- plogis(-eta)
    list(curvature = crossprod(X, p * q), bounded = sum(plogis(2 * bad)), total = sum(bad))
}
bind <- design_compile(products, designs = c("X", "Z"), rows = c("u", "w"), coefficients = NULL)
prepared <- function(name, X, Z, u, w, by = NULL) {
    step <- bind(list(X = X, Z = Z), by = by)
    full <- step(u = u, w = w)
    if (!is.null(by)) stopifnot(identical(full$keys, sort(unique(by))))
    fields <- c("score", "gram", "rect")
    for (outputs in list(fields, rev(fields), "score", "gram", "rect")) {
        got <- step(u = u, w = w, outputs = outputs)
        wanted <- c(if (!is.null(by)) "keys", outputs)
        stopifnot(identical(got, full[wanted], num.eq = FALSE))
    }
    for (key in fields) emit(paste(name, key, sep = "."), full[[key]])
}

ordinary <- function(name, X, Z, u, w, z, by) {
    A <- X[, c(3, 1, 3, 3)]
    V <- matrix(0, 5, 5)
    V[1, 3] <- V[3, 1] <- 0.25
    V[2, 3] <- V[3, 2] <- -0.25
    V[3, 3] <- 2^-603
    out <- products(X, Z, u, w)
    out$score <- as.vector(out$score)
    out$prediction <- as.vector(X %*% c(2^60, 2^60, 1, -2^60, -2^60))
    out$residual <- as.vector(X %*% c(-1, -1, 1 - 2^-27, 0, 0))
    out$selected <- as.vector(A %*% c(2^60, 1, 0, -2^60))
    out$quadratic <- quadratic_diagonal(X, V)
    out$diagonal <- gram_diagonal(X, weights = w)
    out$weighted <- design_statistic(X, "sum", by = by, weights = w)
    out$scaled <- design_statistic(X * w, "sum", by = by)
    out$twice <- design_statistic((X * w) * z, "sum", by = by)
    out$selected_gram <- aperm(crossprod(A, A * w, by = by), c(3, 1, 2))
    for (key in names(out)) emit(paste(name, key, sep = "."), out[[key]])
}

for (source in c("data", "spread")) {
    d <- matrix(read_data(source), ncol = 6L, byrow = TRUE)
    key <- as.integer(d[, 1L])
    f <- as.integer(d[, 2L])
    x <- d[, 3L]
    z <- d[, 4L]
    u <- d[, 5L]
    w <- d[, 6L]
    F <- diag(2)[f, ]
    dense <- design_matrix(unname(cbind(F, x, F * x)))
    mapped <- design_blocks(list(
        list(names = c("a", "b"), codes = f, positions = 1:2),
        list(names = "x", values = list(x)),
        list(names = c("ax", "bx"), codes = f, positions = 1:2, values = list(x))
    ), n = length(f))
    Z <- design_matrix(cbind(one = 1, z = z))
    for (label in c("dense", "mapped")) {
        X <- if (label == "dense") dense else mapped
        if (source == "data") {
            ordinary(paste0(label, ".ordinary"), X, Z, u, w, z, key)
            prepared(paste0(label, ".prepared"), X, Z, u, w)
            prepared(paste0(label, ".grouped"), X, Z, u, w, key)
        } else {
            prepared(paste0(label, ".spread"), X, Z, u, w, key)
        }
    }
}

block <- matrix(read_data("overflow"), ncol = 5L, byrow = TRUE)
D <- design_matrix(block[, -5L])
emit("overflow", as.vector(crossprod(D, block[, 5L])))
emit("negative", as.vector(crossprod(D, -block[, 5L])))

extreme <- matrix(read_data("extreme"), ncol = 3L, byrow = TRUE)
A <- design_matrix(diag(extreme[, 1L]))
B <- design_matrix(diag(extreme[, 2L]))
weight <- extreme[, 3L]
emit("extreme_rect", crossprod(A, B * weight))
emit("extreme_gram", crossprod(A, A * weight))

eta <- read_data("eta")
step <- design_prepare(masked, diag(length(eta)), coefficients = NULL, rows = c("eta", "bad"))
good <- step(eta = eta, bad = numeric(length(eta)))
emit("curvature", good$curvature)
for (bad in list(rep(.Machine$double.xmax, length(eta)), rep(Inf, length(eta)))) {
    safe <- step(eta = eta, bad = bad, outputs = "curvature")
    stopifnot(identical(safe$curvature, good$curvature))
    for (outputs in list("bounded", "total", c("curvature", "bounded"), c("total", "curvature"))) {
        error <- tryCatch(step(eta = eta, bad = bad, outputs = outputs), error = identity)
        stopifnot(inherits(error, "error"), grepl("non-finite|domain|range", conditionMessage(error)))
    }
    stopifnot(identical(step(eta = eta, bad = numeric(length(eta))), good))
}
