# Rscript stable.R [library containing the previous version of XtX]
# Use separate R sessions to interleave the two versions of the package.
setup <- function(lib) {
    library(XtX, lib.loc = lib)
    set.seed(27)
    options(xtx.threads = 1L)
    n <- 500000L
    d <- as.data.frame(matrix(rnorm(n * 10), n))
    X <- design_matrix(~ ., d)
    beta <- rep(.05, ncol(X))
    offset <- runif(n, -.2, .2)
    w <- runif(n, .5, 1.5)
    y <- rbinom(n, 1, .4)

    # A reference evaluated on the original numeric columns.
    M <- cbind(1, as.matrix(d))
    e <- drop(M %*% beta) + offset
    ref <- list(value = sum(w * (log1p(exp(-abs(e))) + pmax(e, 0) - y * e)),
                gradient = drop(crossprod(M, w * (plogis(e) - y))),
                hessian = crossprod(M, (w * dlogis(e)) * M))

    step <- function(second, inspect = FALSE) design_fuse({
        eta <- X %*% beta + offset
        negative <- eta < 0
        base <- (1 - negative) - y
        t <- exp(-abs(eta))
        inv <- 1 / (1 + t)
        tail <- t * inv
        ans <- list(value = sum(w * (log1p(t) + base * eta)),
                    gradient = crossprod(X, w * (base - (1 - 2 * negative) * tail)))
        if (second) ans$hessian <- crossprod(X, (w * (tail * inv)) * X)
        if (inspect) design_explain(ans, analyze = TRUE) else ans
    })
    old <- "row_kernel" %in% getNamespaceExports("XtX")
    if (old) {
        P <- design_prepare(X)
        K <- getExportedValue("XtX", "row_kernel")("logit", y, w)
    }

    function(second, mode, check = FALSE) {
        keys <- c("value", "gradient", if (second) "hessian")
        options(xtx.graph_tiles = mode == "tiled")
        if (old != (mode == "previous")) stop("Wrong library for ", mode)
        if (check && mode == "tiled")
            stopifnot("tiled row expressions" %in% step(second, TRUE)$optimizations)
        invisible(gc())
        start <- proc.time()[3]
        z <- if (old) design_products(P, beta, K, offset = offset, outputs = keys) else step(second)
        elapsed <- unname(1000 * (proc.time()[3] - start))
        if (check) for (key in keys)
            stopifnot(isTRUE(all.equal(as.numeric(z[[key]]), as.numeric(ref[[key]]), tolerance = 1e-10)))
        elapsed
    }
}

compare <- function(previous) {
    libs <- c(dirname(find.package("XtX")), previous)
    cl <- parallel::makeCluster(length(libs))
    on.exit(parallel::stopCluster(cl))
    parallel::clusterMap(cl, function(f, path) {
        assign("run_step", f(path), envir = .GlobalEnv)
        TRUE
    }, MoreArgs = list(f = setup), path = libs)
    workers <- c(tiled = 1L, ordinary = 1L, if (length(previous)) c(previous = 2L))
    set.seed(84)
    for (second in c(FALSE, TRUE)) {
        run <- function(mode, check = FALSE) {
            parallel::clusterCall(cl[workers[[mode]]], function(...) run_step(...),
                                  second, mode, check)[[1]]
        }
        for (mode in names(workers)) run(mode, TRUE)
        times <- matrix(0, 9, length(workers), dimnames = list(NULL, names(workers)))
        for (i in seq_len(nrow(times))) for (mode in sample(names(workers)))
            times[i, mode] <- run(mode)
        print(c("value", "gradient", if (second) "hessian"))
        print(times)
        print(apply(times, 2, median))
    }
}
compare(commandArgs(TRUE))
