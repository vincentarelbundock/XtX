## Run from XtX's repository root, with R_LIBS set to the candidate library.
Sys.setenv(OPENBLAS_NUM_THREADS = 1, OMP_NUM_THREADS = 1, MKL_NUM_THREADS = 1)
library(XtX)
options(xtx.threads = 1L)

candidate <- function() {
    dir <- "notes/architecture/downstream"
    source <- Sys.getenv("XTX_FIT_SOURCE", "../XtX.fit")
    tmp <- tempfile("fit-", tmpdir = dir)
    dir.create(tmp)
    on.exit(unlink(tmp, recursive = TRUE))
    for (sub in c("R", "man", "inst/tinytest", "notes")) dir.create(file.path(tmp, sub), recursive = TRUE)
    patch <- file.path(dir, "XtX.fit.patch")
    files <- sub("^--- a/", "", grep("^--- a/", readLines(patch), value = TRUE))
    files <- unique(c(files, file.path("R", list.files(file.path(source, "R"), pattern = "[.]R$"))))
    stopifnot(all(file.copy(file.path(source, files), file.path(tmp, files))))
    stopifnot(system2("patch", c("-d", tmp, "-p1", "--batch", "--silent", "--fuzz=0"), stdin = patch) == 0L)
    fit <- new.env(parent = globalenv())
    stopifnot(all(c("design_compile", "design_prepare") %in% getNamespaceExports("XtX")))
    for (path in list.files(file.path(tmp, "R"), full.names = TRUE, pattern = "[.]R$"))
        sys.source(path, envir = fit)
    fit
}
fit <- candidate()
check <- function(x, ref, tol = 1e-10) {
    stopifnot(length(x) == length(ref), all(is.finite(x)), all(is.finite(ref)))
    gap <- max(abs(x - ref))
    if (gap > tol * max(1, abs(ref))) stop("Unexpected absolute difference ", gap)
    gap
}

set.seed(932)
n <- 120L
d <- data.frame(x = rnorm(n), f = factor(rep(1:3, n / 3)), y = rnorm(n),
                off = rnorm(n, sd = 0.1), w = rep(c(0, 1, 1.5, 2), n / 4))
M <- model.matrix(~ x + f, d)
D <- design_matrix(~ x + f, d)
b <- c(-0.15, 0.2, 0.1, -0.25)
eta <- drop(M %*% b) + d$off
responses <- list(least_squares = d$y, logistic = rbinom(n, 1, plogis(eta)),
                  poisson = rpois(n, exp(eta)), huber = d$y)
for (k in seq_along(responses)) {
    y <- responses[[k]]
    bind <- fit$xo_compile_products(k)
    rows <- fit$xo_rows(k, y, d$w, 0.8)
    ref <- rows(eta)
    errors <- numeric()
    for (X in list(M, D)) {
        step <- fit$xo_bind_products(bind, X, y, d$w, d$off, k, 0.8)
        stopifnot(is.function(step))
        for (second in c(FALSE, TRUE)) {
            z <- step(b = b, outputs = if (!second) c("value", "gradient"))
            stopifnot(is.null(z$hessian) == !second)
            errors <- c(errors, check(z$value, ref$value),
                        check(z$gradient, drop(crossprod(M, ref$gradient))),
                        if (second) check(z$hessian, crossprod(M, M * ref$hessian)))
        }
    }
    cat(names(responses)[k], "largest product difference", max(errors), "\n")
    if (k == 4L) next
    family <- list(gaussian(), binomial(), poisson())[[k]]
    ref <- suppressWarnings(glm.fit(M, y, weights = d$w, offset = d$off, family = family,
                                    control = glm.control(epsilon = 1e-12)))
    stopifnot(ref$converged)
    for (method in c("newton", "reduce", "lbfgs", "fista")) {
        z <- fit$optimize_xtx(D, y, names(responses)[k], method, weights = d$w, offset = d$off)
        stopifnot(z$converged)
        err <- check(z$coefficients, ref$coefficients, 1e-6)
        val <- check(z$value, rows(ref$linear.predictors)$value, 1e-9)
        cat(names(responses)[k], method, "coefficient difference", err, "loss difference", val, "\n")
    }
}

## Check tiny positive and negative scores individually, without cancellation.
X <- diag(3L)
step <- fit$xo_bind_products(fit$xo_compile_products(2L), X, c(0, 1, 1), c(1, 1, 0), NULL, 2L, 1)
z <- step(b = c(-40, 40, 1000))
stopifnot(check(z$gradient / exp(-40), c(1, -1, 0)) < 1e-10,
          check(diag(z$hessian) / exp(-40), c(1, 1, 0)) < 1e-10)
invalid <- tryCatch(fit$optimize_xtx(D, responses$poisson, "poisson", "newton",
                                     start = c(1000, 0, 0, 0)), error = conditionMessage)
stopifnot(is.character(invalid), grepl("Invalid initial", invalid))

## The first pass switches the bound data to one row per distinct factor.
small <- design_matrix(~ f, d)
compressed <- fit$optimize_xtx(small, responses$poisson, "poisson", "reduce",
                               control = list(compress = TRUE))
ordinary <- fit$optimize_xtx(small, responses$poisson, "poisson", "reduce")
stopifnot(compressed$compressed, compressed$patterns == 3L, compressed$converged, ordinary$converged)
cat("compressed Poisson difference", check(compressed$coefficients, ordinary$coefficients), "\n")

d$k <- responses$poisson
src <- design_matrix(~ x + f, function(i) d[seq_len(40) + (i - 1L) * 40L, ],
                     n_chunks = 3L, prototype = d)
z <- fit$optimize_xtx(src, "y", method = "reduce", weights = "w", offset = "off")
stopifnot(z$converged)
cat("stream Gaussian difference", check(z$coefficients, lm.wfit(M, d$y, d$w, offset = d$off)$coefficients), "\n")

z <- fit$optimize_xtx(src, "k", "poisson", "reduce", weights = "w", offset = "off",
                      control = list(compress = FALSE))
stopifnot(z$converged)
ref <- fit$optimize_xtx(D, d$k, "poisson", "reduce", weights = d$w, offset = d$off)
cat("stream Poisson difference", check(z$coefficients, ref$coefficients, 1e-6), "\n")

local({
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbWriteTable(con, "dat", d)
    X <- design_matrix(~ x + f, con, table = "dat")
    z <- fit$optimize_xtx(X, "y", method = "reduce")
    stopifnot(z$converged)
    cat("DuckDB Gaussian difference", check(z$coefficients, lm.fit(M, d$y)$coefficients), "\n")
})
