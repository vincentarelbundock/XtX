library(XtX)
options(xtx.threads = 1L)
dyn.load(paste0("loss", .Platform$dynlib.ext))
set.seed(994)
n <- 200000L
d <- data.frame(x = rnorm(n), z = rnorm(n), g = gl(20, 1, n), y = rnorm(n))
results <- list()
for (formula in list(~ x + z, ~ x * g)) {
    D <- design_matrix(formula, d)
    b <- runif(ncol(D))
    r_loss <- function(X, y) {
        design_eval(X, b, function(eta, rows, order) {
            r <- eta - y[rows]
            s <- sqrt(1 + r * r)
            list(value = sum(r * r / (s + 1)), gradient = r / s, hessian = 1 / (s * s * s))
        })
    }
    c_loss <- function(X, y) {
        stopifnot(is.double(y), length(y) == nrow(X), is.double(b), length(b) == ncol(X))
        ans <- .Call("pseudo_huber", X, b, y)
        if (is.null(ans)) return(r_loss(X, y))
        ans
    }
    stopifnot(!is.null(.Call("pseudo_huber", D, b, d$y)))
    ref <- r_loss(D, d$y)
    for (size in c(n, 20000L, 2000L)) {
        X <- if (size == n) D else design_matrix(formula, function(i)
            d[(i - 1L) * size + seq_len(size), ], n_chunks = n %/% size, prototype = d)
        y <- if (size == n) d$y else "y"
        run <- function(k) design_reduce(X, if (k == "C") c_loss else r_loss, y)
        for (k in c("C","R")) {
            ans <- run(k)
            for (key in c("value","gradient","info"))
                stopifnot(isTRUE(all.equal(as.numeric(ans[[key]]), as.numeric(ref[[key]]), tolerance=1e-9)))
        }
        for (i in 1:7) for (k in sample(c("C","R"))) {
            gc()
            ms <- system.time(for (j in 1:3) run(k), gcFirst = FALSE)[[3]] * 1000 / 3
            results[[length(results)+1L]] <- data.frame(p=ncol(D), size, k, i, ms)
        }
    }
}
tab <- do.call(rbind, results)
print(aggregate(ms ~ p + size + k, tab, median))
write.csv(tab, "timings.csv", row.names = FALSE)
