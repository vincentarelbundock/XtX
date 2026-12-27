## Compare an ordinary .Call per batch with the same call through design_reduce.
library(XtX)
options(xtx.threads = 1L)
dyn.load(paste0("loss", .Platform$dynlib.ext))
set.seed(994)
tab <- list()
for (n in c(2000L, 20000L, 200000L)) {
    D <- design_matrix(~ x + z, data.frame(x = rnorm(n), z = rnorm(n)))
    y <- rnorm(n)
    b <- runif(ncol(D))
    loss <- function(X, y) .Call("pseudo_huber", X, b, y)
    run <- function(route) {
        if (route == "direct") return(loss(D, y))
        if (route == "state") return(design_reduce(D, loss, y, merge = stop))
        design_reduce(D, loss, y)
    }
    ref <- run("direct")
    stopifnot(!is.null(ref), identical(ref, run("state")), identical(ref, run("add")))
    reps <- 2000000L %/% n
    for (i in 1:9) for (route in sample(c("direct", "state", "add"))) {
        gc()
        elapsed <- system.time(for (j in seq_len(reps)) run(route), gcFirst = FALSE)[[3]]
        tab[[length(tab)+1L]] <- data.frame(n, i, route, us = elapsed * 1e6 / reps)
    }
}
tab <- do.call(rbind, tab)
print(aggregate(us ~ n + route, tab, median))
write.csv(tab, "overhead.csv", row.names = FALSE)
