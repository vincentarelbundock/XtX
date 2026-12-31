# Run from this directory with a local install of XtX. See README.md.
library(XtX)
options(xtx.structured = TRUE, xtx.dedup = "auto",
        contrasts = c("contr.treatment", "contr.poly"))
set.seed(845)

# All levels occur. Use the same design and symmetric V for both routes.
make_case <- function(type, n, p) {
    code <- function(k) factor(sample(rep_len(seq_len(k), n)))
    if (type == "factor") {
        d <- data.frame(f = code(p))
        form <- ~ f
    } else if (type == "slope") {
        d <- data.frame(f = code(p / 2), x = rnorm(n))
        form <- ~ f * x
    } else if (type == "cross") {
        k <- max(which(p %% seq_len(floor(sqrt(p))) == 0))
        d <- data.frame(f = code(k), g = code(p / k))
        form <- ~ f * g
    } else {
        k <- if (type == "mixed") 2L else 9L
        d <- data.frame(f = code(p - k), matrix(rnorm(n * k), n))
        form <- ~ .
    }
    D <- design_matrix(form, d)
    stopifnot(ncol(D) == p)
    V <- crossprod(matrix(rnorm(p * p), p)) / p
    list(D = D, V = V)
}

measure <- function(case, type, threads, first, dedup = "auto") {
    options(xtx.threads = threads, xtx.dedup = dedup)
    D <- case$D
    V <- case$V
    n <- nrow(D)
    p <- ncol(D)
    J <- XtX:::as_jac(D)
    s <- XtX:::xtx_struct_single(J)$design
    cache <- attr(s$setup, "xtx_shared")
    if (is.null(cache)) cache <- s$cache
    # Override only the memoized C recommendation. The actual methods still
    # check symmetry, ranges and table feasibility. Restore it on return.
    stock <- .Call(XtX:::C_xtx_contract_quad_sparse, s)
    stopifnot(is.environment(cache), isTRUE(stock == (p >= 128)),
              XtX:::design_threads() == threads, XtX:::xtx_struct_ok(s),
              .Call(XtX:::C_xtx_symmetric, V), XtX:::xtx_safe_product(V))
    on.exit(cache$quad_sparse <- stock)
    pick <- function(rows) {
        cache$quad_sparse <- rows
        stopifnot(identical(XtX:::xtx_quad_sparse_rows(s), rows))
    }
    run <- function() quadratic_diagonal(D, V)
    pick(FALSE)
    tables <- run()
    ref <- XtX:::xtx_struct_quad(s, V)
    stopifnot(!is.null(ref), all(is.finite(ref)), all(tables == ref))
    pick(TRUE)
    rows <- run()
    groups <- XtX:::xtx_dedup_groups(J, cost = XtX:::xtx_row_cost(J)^2)
    direct <- .Call(XtX:::C_xtx_jac_predict, J, NULL, NULL, V, groups$first, threads)$diag_xvxt
    if (!is.null(groups)) direct <- direct[groups$map]
    stopifnot(all(is.finite(rows)), all(rows == direct))
    delta <- max(abs(rows - tables))
    ii <- unique(round(seq(1, n, length.out = 64)))
    X <- as.matrix(D[ii, ])
    dense <- rowSums((X %*% V) * X)
    dense_error <- max(abs(c(rows[ii] - dense, tables[ii] - dense)))
    stopifnot(delta < 1e-9, dense_error < 1e-9)
    reps <- if (n < 10000 && p <= 130) 8L else if (p >= 512) 1L else 2L
    time <- function(use_rows) {
        pick(use_rows)
        start <- Sys.time()
        for (i in seq_len(reps)) run()
        as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000 / reps
    }
    timings <- vapply(seq_len(6L), function(i) {
        if ((i + first) %% 2L) c(time(FALSE), time(TRUE))
        else rev(c(time(TRUE), time(FALSE)))
    }, numeric(2L))
    data.frame(type, n, p, threads, dedup = as.character(dedup), stock = if (stock) "rows" else "tables",
               rows_evaluated = if (is.null(groups)) n else length(groups$first),
               reps, table_ms = median(timings[1, ]), row_ms = median(timings[2, ]),
               rows_faster_batches = sum(timings[2, ] < timings[1, ]),
               max_abs_diff = delta, sample_dense_error = dense_error)
}

widths <- list(factor = c(20,64,127,128,129,256,512),
               slope = c(20,64,126,128,130,256,512),
               cross = c(20,64,126,128,130,256,512),
               mixed = c(20,64,127,128,129,256,512),
               nine = c(127,128,129,256,512))
grid <- do.call(rbind, lapply(names(widths), function(k)
    expand.grid(type = k, n = c(4096L, 65536L, 400000L), p = widths[[k]], stringsAsFactors = FALSE)))
grid <- grid[sample.int(nrow(grid)), ]
ans <- list()
for (i in seq_len(nrow(grid))) {
    z <- grid[i, ]
    case <- make_case(z$type, z$n, z$p)
    for (threads in sample(c(1L, 2L))) {
        ans[[length(ans) + 1L]] <- measure(case, z$type, threads, i)
        if (z$type == "cross" && z$n == 400000L)
            ans[[length(ans) + 1L]] <- measure(case, z$type, threads, i, FALSE)
    }
    message(i, "/", nrow(grid), " ", z$type, " ", z$n, " x ", z$p)
}
out <- do.call(rbind, ans)
out <- out[order(out$type, out$n, out$threads, out$dedup, out$p), ]
write.csv(out, "results.csv", row.names = FALSE)
