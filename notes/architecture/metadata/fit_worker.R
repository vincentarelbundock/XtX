## Same weighted rows, starting point and Newton trials as the Python study.
args <- commandArgs(TRUE)
n <- as.integer(args[1L])
factors <- as.integer(args[2L])
reps <- as.integer(args[3L])
threads <- as.integer(args[4L])
mode <- Sys.getenv("XTX_FIT_MODE")
options(xtx.threads = threads, contrasts = c("contr.treatment", "contr.poly"))
suppressPackageStartupMessages(library(XtX))
stopifnot(startsWith(find.package("XtX"), paste0(Sys.getenv("XTX_EXPECT"), "/")),
          XtX:::design_threads() == threads)
now <- microbenchmark::get_nanotime

## The original script also runs fits at top level. Load just its two functions.
for (expr in parse("notes/architecture/fit.R")) {
    if (is.call(expr) && identical(expr[[1L]], quote(`<-`)) &&
        is.name(expr[[2L]]) && as.character(expr[[2L]]) %in% c("newton", "logistic_shared")) eval(expr)
}
read <- function(name, type = double()) readBin(file.path(args[5L], name), type, n)
data <- data.frame(x = read("x"), f = factor(read("f", integer())))
if (factors == 2L) data$g <- factor(read("g", integer()))
response <- read("y")
a <- read("a")
offset <- read("offset")
formula <- if (factors == 1L) ~ x + f else ~ x + f + g

## The same expression runs directly or inside main's block. Skip the Gram
## on every trial. Main can fuse the entire expression with its projection.
products <- function(X, b, y, active, a, offset, second) {
    eta <- (X %*% b + offset) * active
    neg <- eta < 0
    base <- (1 - neg) - y
    t <- exp(-abs(eta))
    inv <- 1 / (1 + t)
    tail <- t * inv
    v <- a * (log1p(t) + base * eta)
    u <- a * (base - (1 - 2 * neg) * tail)
    if (second) {
        w <- a * (tail * inv)
        list(value = sum(v), gradient = crossprod(X, u), hessian = crossprod(X, X * w))
    } else list(value = sum(v), gradient = crossprod(X, u))
}

measure <- function() {
    start <- now()
    X <- design_matrix(formula, data)
    p <- ncol(X)
    built <- now()
    active <- as.double(a != 0)
    y <- response * active
    if (mode == "prepared") {
        step <- design_prepare(logistic_shared, X, fixed = list(y = y, active = active), rows = c("a", "offset"))
        evaluate <- function(b, second) step(b = b, a = a, offset = offset,
                                             outputs = if (!second) c("value", "gradient"))
    } else {
        evaluate <- function(b, second) {
            if (mode == "block") {
                z <- design_fuse({ products(X, b, y, active, a, offset, second) })
            } else z <- products(X, b, y, active, a, offset, second)
            z$gradient <- as.vector(z$gradient)
            z
        }
    }
    scale <- sum(a)
    ready <- now()
    z <- newton(evaluate, c(3, numeric(p - 1L)), scale)
    end <- now()
    stopifnot(z$converged)
    peak <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
    rss <- as.numeric(strsplit(peak, "[[:space:]]+")[[1L]][2L])
    full <- vapply(z$trace, function(row) !is.null(row$hessian), logical(1))
    path <- paste0(ifelse(full, "f", ifelse(c(full[-1L], FALSE), "a", "r")), collapse = "")
    list(ms = c(built - start, ready - built, end - start) / 1e6, rss = rss, path = path,
         solution = c(z$value, z$b))
}

for (rep in 0:reps) {
    invisible(gc())
    fit <- measure()
    if (rep) cat(paste(c(rep, fit$ms, fit$rss, fit$path, sprintf("%.17g", fit$solution)), collapse = "\t"), "\n", sep = "")
}
