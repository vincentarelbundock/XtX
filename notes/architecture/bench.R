# See bench.sh. One Linux worker per case. Peak RSS includes setup and all
# requested methods in this process, measured before reference calculations.
library(XtX)
a <- commandArgs(TRUE)
tag <- sub("^smoke-", "", a[1])
n <- as.integer(a[2])
reps <- as.integer(a[3])
threads <- as.integer(Sys.getenv("OMP_NUM_THREADS"))
options(xtx.threads = threads)
message("R ", find.package("XtX"), " ", a[1], " threads ", threads, " BLAS ", sessionInfo()$BLAS)
set.seed(33)
dense <- tag %in% c("10", "128", "512")
if (dense) {
    data <- matrix(rnorm(n * as.integer(tag)), n)
} else {
    k <- if (tag == "small") 20L else 100L
    data <- data.frame(x = rnorm(n), f = factor(sample(rep_len(seq_len(k), n))))
    if (startsWith(tag, "fg")) data$g <- factor(sample(30L, n, TRUE))
    formula <- if (startsWith(tag, "fg")) ~ x + f + g else ~ x + f
}
elapsed <- function(start) 1000 * as.numeric(difftime(Sys.time(), start, units = "secs"))
start <- Sys.time()
X <- if (dense) design_matrix(data) else design_matrix(formula, data)
construct <- elapsed(start)
p <- ncol(X)
b <- rnorm(p) / 30
y <- as.double(rbinom(n, 1, 0.5))
methods <- strsplit(Sys.getenv("METHODS"), " +")[[1]]
outputs <- strsplit(Sys.getenv("OUTPUTS"), " +")[[1]]
logistic <- function(X, b, y) {
    eta <- as.vector(X %*% b)
    mu <- plogis(eta)
    u <- y - mu
    w <- mu * (1 - mu)
    list(gradient = crossprod(X, u), hessian = crossprod(X, X * w))
}
if ("native" %in% methods) {
    dll <- dyn.load(".arch/native.so")
    native <- dll$arch_logistic
}
prep <- NA_real_
if ("plain" %in% methods) M <- if (dense) data else as.matrix(X)
if (any(c("prepared", "split") %in% methods)) {
    start <- Sys.time()
    step <- XtX::design_prepare(logistic, X, fixed = list(y = y), coefficients = "b")
    prep <- elapsed(start)
}

calls <- list(
    plain.gradient = function() list(gradient = crossprod(M, y - plogis(M %*% b))),
    plain.full = function() logistic(M, b, y),
    split.full = function() c(step(b = b, outputs = "gradient"), step(b = b, outputs = "hessian")),
    dispatch.gradient = function() list(gradient = crossprod(X, y - plogis(X %*% b))),
    dispatch.full = function() logistic(X, b, y),
    block.gradient = function() design_fuse({
        mu <- plogis(X %*% b)
        list(gradient = crossprod(X, y - mu))
    }),
    block.full = function() design_fuse({
        mu <- plogis(X %*% b)
        list(gradient = crossprod(X, y - mu), hessian = crossprod(X, X * (mu * (1 - mu))))
    }),
    prepared.gradient = function() step(b = b, outputs = "gradient"),
    prepared.full = function() step(b = b),
    native.gradient = function() .Call(native, X, b, y, threads, FALSE),
    native.full = function() .Call(native, X, b, y, threads, TRUE)
)
jobs <- expand.grid(method = methods, output = outputs, stringsAsFactors = FALSE)
keys <- paste(jobs$method, jobs$output, sep = ".")
stopifnot(all(keys %in% names(calls)), reps > 0)
calls <- calls[keys]
order <- seq_along(calls)
ms <- matrix(0, reps + 1L, length(calls))
results <- vector("list", length(calls))
invisible(gc())
for (i in 0:reps) {
    for (j in if (i %% 2L) rev(order) else order) {
        f <- calls[[j]]
        start <- Sys.time()
        value <- f()
        ms[i + 1L, j] <- elapsed(start)
        if (i == 0L) results[[j]] <- value
    }
}
peak <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
peak <- as.numeric(strsplit(peak, "[[:space:]]+")[[1]][2]) / 1024

# Independent dense reference where available. For factors, avoid an n by p
# copy by taking the symmetric Gram of the square-root-scaled design.
A <- if (dense) data else X
mu <- as.vector(plogis(A %*% b))
ref <- list(gradient = crossprod(A, y - mu))
if ("full" %in% outputs) ref$hessian <- crossprod(A * sqrt(mu * (1 - mu)))
versions <- paste(getRversion(), packageVersion("XtX"), sep = "/")
for (j in order) {
    z <- results[[j]]
    full <- jobs$output[j] == "full"
    stopifnot(setequal(names(z), if (full) names(ref) else "gradient"), length(z$gradient) == p)
    if (full) stopifnot(identical(dim(z$hessian), c(p, p)))
    error <- max(vapply(names(z), function(k)
        max(abs(as.vector(z[[k]]) - as.vector(ref[[k]])) / (1 + abs(ref[[k]]))), numeric(1)))
    stopifnot(is.finite(error), error < 1e-8)
    raw <- ms[-1L, j]
    cat(paste(Sys.getenv("REVISION"), "R", versions, threads, a[1], n, p, jobs$method[j],
              jobs$output[j], construct, if (jobs$method[j] %in% c("prepared", "split")) prep else NA,
              ms[1L, j], median(raw), min(raw), max(raw), peak, sum(z$gradient^2),
              if (full) sum(z$hessian^2) else NA, error, paste(raw, collapse = ","), sep = "\t"), "\n", sep = "")
}
