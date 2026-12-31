## Compare batches of changing coefficients, including a fresh preparation
## in each batch. The design stays fixed. No linear system is solved.
library(XtX)
options(xtx.threads = 4L)
n <- 5000000L
set.seed(33)
data <- data.frame(x = rnorm(n), f = factor(sample(rep_len(1:100, n))))
X <- design_matrix(~ x + f, data)
y <- as.double(rbinom(n, 1, 0.5))
betas <- replicate(25, rnorm(ncol(X)) / 30, simplify = FALSE)
logistic <- function(X, b, y) {
    mu <- plogis(as.vector(X %*% b))
    list(gradient = crossprod(X, y - mu), hessian = crossprod(X, X * (mu * (1 - mu))))
}
block <- function(b) {
    design_fuse({
        mu <- plogis(X %*% b)
        list(gradient = crossprod(X, y - mu), hessian = crossprod(X, X * (mu * (1 - mu))))
    })
}
elapsed <- function(start) 1000 * as.numeric(difftime(Sys.time(), start, units = "secs"))
batch <- function(prepared) {
    t0 <- Sys.time()
    step <- if (prepared) XtX:::xtx_prepare_rows(logistic, X, fixed = list(y = y)) else block
    setup <- elapsed(t0)
    times <- numeric(25)
    checksum <- 0
    for (i in seq_along(betas)) {
        z <- step(b = betas[[i]])
        times[i] <- elapsed(t0)
        checksum <- checksum + sum(z$gradient^2) + sum(z$hessian^2)
    }
    c(setup = setup, first = times[1], five = times[5], total = times[25], checksum = checksum)
}
cat("iteration\tmethod\tsetup_ms\tfirst_ms\tfive_ms\ttotal_ms\tchecksum\n")
for (i in 0:17) {
    result <- list()
    for (method in if (i %% 2) c("block", "prepared") else c("prepared", "block")) {
        result[[method]] <- batch(method == "prepared")
        cat(paste(i, method, paste(result[[method]], collapse = "\t"), sep = "\t"), "\n", sep = "")
    }
    stopifnot(isTRUE(all.equal(result$prepared["checksum"], result$block["checksum"], tolerance = 1e-10)))
}
