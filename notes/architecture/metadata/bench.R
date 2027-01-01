## One installed revision per process. Set BLAS limits before starting R.
args <- as.integer(commandArgs(TRUE))
threads <- args[1L]
rows <- if (length(args) > 1L) args[2L] else 1000000L
reps <- if (length(args) > 2L) args[3L] else 5L
section <- Sys.getenv("XTX_SECTION", "all")
revision <- Sys.getenv("XTX_REVISION", "unspecified")
stopifnot(threads %in% c(1L, 4L), rows >= 64L, reps > 0L,
          section %in% c("all", "groups", "interaction", "composition"))
options(xtx.threads = threads, contrasts = c("contr.treatment", "contr.poly"))
suppressPackageStartupMessages(library(XtX))
stopifnot(XtX:::design_threads() == threads)
now <- microbenchmark::get_nanotime
prepared <- "design_compile" %in% getNamespaceExports("XtX")
cat("revision\tlanguage\tthreads\tcase\tn\tp\tgroups\torder\tkey\top\treps\tmedian_ms\tretained_bytes\n")

## The XtX frame slots use R weak references. A collection that clears a
## dead owner can still count its protected buffers. Collect again to reclaim
## them before reading the heap. Count cons cells (e.g. closure environments)
## at this build's node size and vector storage at eight bytes per cell.
node_bytes <- as.numeric(object.size(pairlist(NULL)))
heap_bytes <- function() {
    invisible(gc(full = TRUE))
    h <- gc(full = TRUE)
    node_bytes * h["Ncells", "used"] + 8 * h["Vcells", "used"]
}

## Drop just the result. The caller, input data, source designs and caches
## shared with them stay live on both sides. Neither reading includes native
## allocations outside R's heap. Keep the sample storage itself constant.
retained_bytes <- function(fn) {
    samples <- numeric(2L)
    held <- fn()
    samples[1L] <- heap_bytes()
    held <- NULL
    samples[2L] <- heap_bytes()
    samples[1L] - samples[2L]
}

measure <- function(case, n, p, groups, order = "-", key = "-") {
    function(op, fn, retain = FALSE) {
        invisible(fn())
        invisible(gc())
        ms <- numeric(reps)
        for (j in seq_len(reps)) {
            start <- now()
            ans <- fn()
            ms[j] <- (now() - start) / 1e6
            ans <- NULL
        }
        bytes <- if (retain) retained_bytes(fn) else NA_real_
        cat(revision, "R", threads, case, n, p, groups, order, key, op, reps,
            sprintf("%.6f", median(ms)), sprintf("%.0f", bytes), sep = "\t")
        cat("\n")
    }
}

## The two languages use the same dyadic numbers and stable permutation.
permutation <- function(i) {
    k <- (i * 48271) %% 2147483647
    order((k %% 65521)^2 + k %/% 65521, method = "radix")
}
gram <- function(X, w) list(G = crossprod(X, X * w))
score <- function(X, w) list(s = crossprod(X, w))

products <- function(n) {
    i <- as.double(seq_len(n))
    f <- factor((permutation(i) - 1L) %% 64L + 1L)
    x <- ((i * 73) %% 257 - 128) / 32
    d <- data.frame(x, f, g = factor((i - 1) %% 64))
    w <- (i %% 13 - 4) / 8
    model <- function(form) function() design_matrix(form, d)
    cases <- list(shared = model(~ x * f), distinct = model(~ x + f + x:g),
                  contrast = model(~ x * C(f, contr.sum)))
    if ("design_blocks" %in% getNamespaceExports("XtX")) {
        blocks <- list(list(names = "one"), list(names = "x", values = list(x)),
                       list(names = paste0("f", 2:64), codes = f, positions = 2:64),
                       list(names = paste0("xf", 2:64), codes = f, positions = 2:64, values = list(x)))
        cases$blocks <- function() design_blocks(blocks, n = n)
    }
    for (layout in names(cases)) {
        build <- cases[[layout]]
        X <- build()
        b <- seq_len(ncol(X)) / ncol(X)
        run <- measure(layout, n, ncol(X), 64L)
        run("build", build, TRUE)
        run("build_gram", function() gram(build(), w))
        run("gram", function() gram(X, w))
        run("predict", function() X %*% b)
        if (prepared) {
            compile <- function() design_compile(gram, coefficients = NULL, rows = "w")
            bind <- compile()
            run("compile", compile, TRUE)
            run("bind", function() bind(X), TRUE)
            run("own", function() design_own(X), TRUE)
            own <- design_own(X)
            run("bind_owned", function() bind(own), TRUE)
            step <- bind(own)
            stopifnot(isTRUE(all.equal(unname(step(w = w)$G), unname(gram(X, w)$G),
                                       tolerance = 1e-10, check.attributes = FALSE)))
            run("prepared_gram", function() step(w = w))
        }
    }
}

composition <- function(n) {
    i <- as.double(seq_len(n))
    d <- data.frame(x = ((i * 73) %% 257 - 128) / 32, f = factor((permutation(i) - 1L) %% 64L + 1L))
    X <- design_matrix(~ x * f, d)
    extra <- cbind(a = i %% 7, b = i %% 5)
    stack <- function() cbind(X, extra)
    Z <- stack()
    stopifnot(ncol(Z) == ncol(X) + 2L)
    b <- seq_len(ncol(Z)) / ncol(Z)
    run <- measure("composition", n, ncol(Z), 64L)
    run("stack", stack, TRUE)
    run("stack_predict", function() stack() %*% b)
    run("predict", function() Z %*% b)
}

grouped <- function(n) {
    i <- as.double(seq_len(n))
    M <- cbind(a = ((i * 73) %% 257 - 128) / 32, b = i %% 7, c = i %% 5)
    X <- design_matrix(M)
    w <- (i %% 31 + 1) / 32
    sorted <- as.integer((i - 1) %/% 10 + 1)
    G <- max(sorted)
    for (ordering in c("sorted", "shuffled")) {
        id <- if (ordering == "sorted") sorted else sorted[permutation(i)]
        ref <- unname(rowsum(M, id))
        avg <- unname(rowsum(M * w, id)) / rowsum(matrix(w), id)[, 1L]
        for (kind in c("numeric", "integer", "factor", "character")) {
            key <- switch(kind, numeric = id + 0.125, integer = 2L * id, factor = factor(id),
                          character = sprintf("k%08d", seq_len(G))[id])
            ## A character vector given to design_groups() denotes column names.
            column <- if (is.character(key)) list(id = key) else key
            code <- function() design_groups(X, column)
            g <- code()
            sum_by <- function(k) design_statistic(M, "sum", by = k)
            stopifnot(identical(as.numeric(sum_by(key)), as.numeric(ref)),
                      identical(as.numeric(sum_by(g)), as.numeric(ref)))
            run <- measure("groups", n, ncol(M), G, ordering, kind)
            run("code", code, kind == "numeric")
            run("sum_raw", function() sum_by(key))
            run("sum_recode", function() sum_by(code()))
            run("sum_coded", function() sum_by(g))
            if (kind %in% c("numeric", "factor")) {
                means <- function(k) design_statistic(M, "mean", by = k, weights = w)
                stopifnot(identical(as.numeric(means(key)), as.numeric(avg)),
                          identical(as.numeric(means(g)), as.numeric(avg)))
                run("wmean_raw", function() means(key))
                run("wmean_coded", function() means(g))
            }
            if (kind != "numeric") next
            mean_by <- function() design_statistic(M, "mean", by = g)
            expected <- ref / tabulate(id, G)
            stopifnot(isTRUE(all.equal(as.numeric(mean_by()), as.numeric(expected),
                                       tolerance = 4 * .Machine$double.eps)),
                      identical(as.numeric(crossprod(g, X)), as.numeric(ref)),
                      identical(as.numeric(crossprod(g, M)), as.numeric(ref)))
            run("mean_coded", mean_by)
            run("indicator_design", function() crossprod(g, X))
            run("indicator_matrix", function() crossprod(g, M))
            run("var_coded", function() design_statistic(M, "var", by = g))
            run("sd_coded", function() design_statistic(M, "sd", by = g))
            run("broadcast", function() g %*% avg)
            if (prepared) {
                run("code_matrix", function() design_groups(M, key), TRUE)
                compile <- function() design_compile(score, coefficients = NULL, rows = "w")
                run("compile", compile, TRUE)
                bind <- compile()
                run("own", function() design_own(X), TRUE)
                own <- design_own(X)
                run("bind_raw", function() bind(own, by = key), TRUE)
                run("bind_coded", function() bind(own, by = g), TRUE)
                step <- bind(own, by = g)
                stopifnot(identical(as.numeric(step(w = w)$s), as.numeric(rowsum(M * w, id))))
                run("prepared_score", function() step(w = w))
            }
        }
    }
}

if (section %in% c("all", "interaction")) products(min(rows, 200000L))
if (section %in% c("all", "composition")) composition(min(rows, 20000L))
if (section %in% c("all", "groups")) grouped(rows)
