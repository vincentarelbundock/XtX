library(XtX)
options(xtx.threads = 1)
# Build the model frame exactly as model.matrix() does, so that comparisons
# with functions that call it are fair, and compute every row.
options(xtx.skip_na_copy = FALSE, xtx.dedup = FALSE)

# BENCH_SIZE=quick (make bench-quick) checks the scripts on fewer rows and
# at most 3 iterations; run.R then saves the results outside results/.
quick <- identical(Sys.getenv("BENCH_SIZE", "full"), "quick")
iters <- function(k) if (quick) min(k, 3) else k

set.seed(1)
n <- if (quick) 2e4 else 2e5
big <- data.frame(
    y = rnorm(n),
    x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n), x4 = rnorm(n), x5 = rnorm(n),
    f1 = factor(sample(sprintf("a%02d", 1:10), n, TRUE)),
    f2 = factor(sample(letters[1:5], n, TRUE)),
    cl = sample(1:1000, n, TRUE))
fo <- y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2

# Prebuilt dense and design matrices, and a fitted model
X <- model.matrix(fo, big)
DX <- design_matrix(fo, big)
delayedAssign("fit_big", lm(fo, big))
delayedAssign("spec_big", design_matrix(fit_big, output = "plan"))

# The first call of an operation on a design. The first operation on a new
# design scans its variables and caches what it learns in the design, so
# bench::mark(), which repeats the operation on one design, times only the
# later calls. Base R and collapse keep no such cache: their repeated time is
# also their first. first_call() builds a fresh design with make(), outside
# the timer, then times op(D) twice on it: the first call and a repeated one.
# Garbage is collected before each timing (as bench::mark() drops iterations
# with a collection). Returns the median times in seconds, c(first =,
# repeated =), measured in the same way so that they compare.
first_call <- function(op, make = function() design_matrix(fo, big), iterations = 10) {
    once <- function(D) {
        invisible(gc(verbose = FALSE))
        t0 <- bench::hires_time()
        op(D)
        as.numeric(bench::hires_time() - t0)
    }
    t <- vapply(seq_len(iters(iterations)), function(i) {
        D <- make()
        c(first = once(D), repeated = once(D))
    }, c(first = 0, repeated = 0))
    apply(t, 1, median)
}

# A bench::mark() result as run.R saves it, with the median of the XtX row
# (`row`) replaced by its first call and a `repeated` column with its
# repeated time (`times`, from first_call()): the charts show the first call
# and give the repeated time in the label.
with_first <- function(res, times, row = 2L) {
    out <- data.frame(
        expression = format(res$expression),
        min = format(res$min),
        median = format(res$median),
        repeated = "",
        mem_alloc = format(res$mem_alloc))
    out$median[row] <- format(bench::as_bench_time(times[["first"]]))
    out$repeated[row] <- format(bench::as_bench_time(times[["repeated"]]))
    out
}

# Checks for exact and approximate results
same <- function(a, b) identical(a, b, num.eq = FALSE, single.NA = FALSE, attrib.as.set = FALSE)
flat <- function(v) unname(c(unlist(v)))
close <- function(a, b) isTRUE(all.equal(flat(a), flat(b)))
