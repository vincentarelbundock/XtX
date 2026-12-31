# Use the isolated library from run.sh. Arguments are raw CSV, case CSV.
library(XtX)
args <- commandArgs(trailingOnly = TRUE)
prototype <- length(args) == 3L && args[3] == "prototype"
stopifnot(length(args) == 2L || prototype)
print(sessionInfo())
print(Sys.getenv(c("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")))
cases <- data.frame(
    kind = c(rep("numeric", 7), "mixed", "mixed", "mixed", "mixed",
             "interaction", "sparse", "sparse", "sparse"),
    n = c(2048, 65536, 16384, 4096, 65536, 65536, 32768,
          4096, 65536, 65536, 32768, 65536, 4096, 65536, 65536),
    p = c(32, 32, 64, 128, 128, 128, 128, 128, 128, 128, 128, 128, 512, 512, 512),
    weights = seq_len(15) %in% c(6, 10, 15),
    groups = as.integer(seq_len(15) %in% c(7, 11)) * 4L
)
cases <- rbind(cases, data.frame(
    kind = c("integer", "logical", "numeric", "numeric"),
    n = c(32768, 32768, 16384, 131072), p = c(128, 128, 256, 64),
    weights = FALSE, groups = 0L))
draw <- function(kind, n, p) {
    nums <- function(q) as.data.frame(matrix(rnorm(n * q), n))
    fac <- function(q) factor(sample(rep_len(seq_len(q), n)))
    df <- switch(kind,
                 integer = as.data.frame(matrix(sample(-100:100, n*(p-1), TRUE), n)),
                 logical = as.data.frame(matrix(sample(c(TRUE,FALSE), n*(p-1), TRUE), n)),
                 numeric = nums(p - 1L), mixed = cbind(nums(p / 4L), f = fac(3 * p / 4L)),
                 interaction = data.frame(x = rnorm(n), f = fac(p / 2L)),
                 sparse = data.frame(f = fac(p)))
    design_matrix(switch(kind, interaction = ~ x * f, sparse = ~ 0 + f, ~ .), df)
}
stamp <- function(f) {
    a <- microbenchmark::get_nanotime() * 1e-9
    f()
    1000 * (microbenchmark::get_nanotime() * 1e-9 - a)
}
append_csv <- function(x, path, first) {
    write.table(x, path, sep = ",", row.names = FALSE, col.names = first, append = !first, quote = FALSE)
}
one <- function(id, kind, n, p, weights, groups) {
    if (prototype && (!kind %in% c("numeric", "integer") || groups)) return()
    set.seed(3141 + id)
    x <- draw(kind, n, p)
    stopifnot(ncol(x) == p, XtX:::xtx_struct_ok(x))
    w <- if (weights) runif(n, 0.1, 2.0)
    codes <- if (groups) sample(rep_len(seq_len(groups), n))
    cut <- as.integer(p / 4)
    sets <- lapply(c(cut/2, cut-1, cut, cut+1, cut*2), function(k) {
        j <- as.integer(round(seq(1, p, length.out = k)))
        list(shape = "spread", a = j, b = j)
    })
    if (id %in% c(5:7,9:12,14,16:19)) {
        for (k in c(p/16, p/16 + 1))
            sets <- c(sets, list(list(shape = "strip", a = seq_len(k), b = seq_len(p)),
                                list(shape = "strip", a = seq_len(p), b = seq_len(k))))
        sets <- c(sets, list(list(shape = "offset", a = seq_len(cut), b = cut + seq_len(cut)),
                             list(shape = "repeat", a = rep(seq_len(cut/2), 2), b = seq_len(cut))))

    }
    if (kind == "mixed") {
        sets <- c(sets, list(list(shape = "numeric", a = seq_len(cut), b = seq_len(cut)),
                             list(shape = "factor", a = p + 1L - seq_len(cut), b = p + 1L - seq_len(cut))))
    }
    for (s in sets) {
        a <- s$a
        b <- s$b
        direct <- function() XtX:::xtx_gram_sel(x, cx = a, cy = b, weights = w, codes = codes,
                                                G = if (groups) groups else 1L)
        full <- if (groups) function() XtX:::xtx_gram_groups_loop(x, NULL, a, b, codes, groups, w) else
            function() XtX:::xtx_gram(x, weights = w)[a, b, drop = FALSE]
        xa <- as.matrix(x[, a])
        xb <- if (identical(a, b)) xa else as.matrix(x[, b])
        if (weights) xb <- w * xb
        ref <- if (!groups) crossprod(xa, xb) else {
            out <- array(0, c(length(a), length(b), groups))
            for (g in seq_len(groups)) out[,,g] <- crossprod(xa[codes == g,,drop = FALSE], xb[codes == g,,drop = FALSE])
            out
        }
        rm(xa, xb)
        for (workers in as.integer(Sys.getenv("OMP_NUM_THREADS"))) {
            options(xtx.threads = workers)
            stopifnot(XtX:::design_threads() == workers)
            chosen <- XtX:::xtx_sel_pays(x, NULL, length(a), length(b), w)
            stopifnot(chosen == (16 * length(a) * length(b) <= p^2))
            if (prototype) {
                methods <- list(rows = direct, pack = direct, full = full)
                call <- function(key, timed = FALSE) {
                    if (key == "pack") Sys.setenv(XTX_BENCH_PACK = "1") else Sys.unsetenv("XTX_BENCH_PACK")
                    if (timed) stamp(methods[[key]]) else methods[[key]]()
                }
                errors <- vapply(names(methods), function(key) {
                    z <- call(key)
                    stopifnot(identical(dim(z), dim(ref)), all(is.finite(z)))
                    max(abs(z - ref) / pmax(1, abs(ref)))
                }, numeric(1))
                stopifnot(max(errors) < 1e-9)
                times <- t(replicate(5L, {
                    order <- sample(names(methods))
                    vapply(order, call, numeric(1), timed = TRUE)[names(methods)]
                }))
                info <- data.frame(id, kind, n, p, weights, groups, workers, shape = s$shape,
                                   na = length(a), nb = length(b), selected = chosen)
                first <- !file.exists(args[1])
                append_csv(cbind(info, batch = 1:5, times), args[1], first)
                append_csv(cbind(info, data.frame(rows_ms=median(times[,"rows"]), pack_ms=median(times[,"pack"]),
                    full_ms=median(times[,"full"]), worst_error=max(errors))), args[2], first)
                next
            }
            err <- vapply(list(direct, full), function(f) {
                z <- f()
                stopifnot(identical(dim(z), dim(ref)), all(is.finite(z)))
                max(abs(z - ref) / pmax(1, abs(ref)))
            }, numeric(1))
            stopifnot(max(err) < 1e-9)
            flip <- sample(0:1, 1)
            times <- t(vapply(seq_len(5), function(i) {
                if ((i + flip) %% 2) c(stamp(direct), stamp(full)) else rev(c(stamp(full), stamp(direct)))
            }, numeric(2)))
            info <- data.frame(id, kind, n, p, weights, groups, workers, shape = s$shape,
                               na = length(a), nb = length(b), selected = chosen)
            first <- !file.exists(args[1])
            append_csv(cbind(info, data.frame(batch = 1:5, direct_first = (1:5 + flip) %% 2 == 1,
                        direct_ms = times[,1], full_ms = times[,2])), args[1], first)
            append_csv(cbind(info, direct_ms = median(times[,1]), full_ms = median(times[,2]),
                             direct_error = err[1], full_error = err[2]), args[2], first)
        }
    }
    cat("Finished", id, kind, as.character(Sys.time()), "\n")
}
stopifnot(!any(file.exists(args)))
for (i in seq_len(nrow(cases))) do.call(one, c(list(id = i), as.list(cases[i,])))
