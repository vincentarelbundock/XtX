## Instrument the private R closure in a separate environment. Leave the
## namespace alone. Setup, variables and fixed data are copied in that order.
options(xtx.threads = 1L)
library(XtX)
logistic <- function(X, b, y) {
    mu <- plogis(as.vector(X %*% b))
    list(gradient = crossprod(X, y - mu), hessian = crossprod(X, X * (mu * (1 - mu))))
}
clock <- function() as.numeric(Sys.time()) * 1000
profile <- function(X, y) {
    stopifnot(XtX:::xtx_struct_ok(X))
    timed <- XtX:::xtx_own_rows
    context <- new.env(parent = environment(timed))
    environment(timed) <- context
    context$xtx_recipe_function <- function(...) {
        t <- clock()
        result <- XtX:::xtx_recipe_function(...)
        translate <<- clock() - t
        result
    }
    context$.Call <- function(...) {
        t <- clock()
        result <- base::.Call(...)
        copies <<- c(copies, clock() - t)
        result
    }
    context$xtx_struct_ok <- function(...) {
        t <- clock()
        result <- XtX:::xtx_struct_ok(...)
        validation <<- clock() - t
        result
    }
    for (i in 0:17) {
        copies <- numeric()
        translate <- validation <- NA_real_
        before <- gc.time()[3]
        t <- clock()
        bind <- timed(X, fixed = list(y = y))
        step <- bind(logistic)
        elapsed <- clock() - t
        gc_ms <- (gc.time()[3] - before) * 1000
        stopifnot(length(copies) == 3L, is.function(step), is.finite(translate), is.finite(validation))
        ## A lower bound for rebinding already owned inputs. Include a
        ## fresh translation, shape check and cache lookup. No snapshot,
        ## closure construction or binding of call-time arguments here.
        owned <- environment(bind)
        t <- clock()
        XtX:::xtx_recipe_function(logistic, "b", "y")
        XtX:::xtx_recipe_column(owned$fixed$y, owned$n, "y")
        ok <- XtX:::xtx_struct_ok(owned$X)
        cached <- clock() - t
        stopifnot(ok)
        rm(step, owned, bind)
        cat(paste(c(nrow(X), i, elapsed, translate, copies, validation, gc_ms, cached),
                  collapse = "\t"), "\n", sep = "")
    }
}
invisible(gc.time(TRUE))
cat("n\titeration\ttotal_ms\ttranslate_ms\tlayout_ms\tvariables_ms\tfixed_ms\tvalidation_ms\tgc_ms\tcached_probe_ms\n")
for (n in c(100L, 200000L, 5000000L)) {
    set.seed(33)
    data <- data.frame(x = rnorm(n), f = factor(sample(rep_len(1:100, n))))
    X <- design_matrix(~ x + f, data)
    y <- as.double(rbinom(n, 1, 0.5))
    profile(X, y)
}
