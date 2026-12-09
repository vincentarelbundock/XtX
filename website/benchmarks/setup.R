library(xtx)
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
    x = rnorm(n),
    f1 = factor(sample(sprintf("a%02d", 1:50), n, TRUE)),
    f2 = factor(sample(letters[1:20], n, TRUE)),
    cl = sample(1:1000, n, TRUE))
fo <- y ~ x * f1 + f2

# Prebuilt dense and design matrices, and a fitted model
X <- model.matrix(fo, big)
DX <- design_matrix(fo, big)
delayedAssign("fit_big", lm(fo, big))
delayedAssign("spec_big", design_matrix(fit_big, output = "plan"))

# The first call of an operation on a design. The first operation on a new
# design scans its variables and caches what it learns in the design, so
# bench::mark(), which repeats the operation on one design, times only the
# later calls. Base R and collapse keep no such cache: their repeated time is
# also their first. first_call() builds a fresh design with make() before
# each timing, outside the timer, collects garbage (as bench::mark() drops
# iterations with a collection), and returns the median time of op(D) in
# seconds.
first_call <- function(op, make = function() design_matrix(fo, big), iterations = 10) {
    t <- vapply(seq_len(iters(iterations)), function(i) {
        D <- make()
        invisible(gc(verbose = FALSE))
        t0 <- bench::hires_time()
        op(D)
        as.numeric(bench::hires_time() - t0)
    }, 0)
    median(t)
}

# A bench::mark() result as run.R saves it, with the median of the xtx row
# (`row`) replaced by its first call (seconds, from first_call()) and its
# repeated median kept in a `repeated` column: the charts show the first
# call and give the repeated time in the label.
with_first <- function(res, first, row = 2L) {
    out <- data.frame(
        expression = format(res$expression),
        min = format(res$min),
        median = format(res$median),
        repeated = "",
        mem_alloc = format(res$mem_alloc))
    out$repeated[row] <- out$median[row]
    out$median[row] <- format(bench::as_bench_time(first))
    out
}

# Checks for exact and approximate results
same <- function(a, b) identical(a, b, num.eq = FALSE, single.NA = FALSE, attrib.as.set = FALSE)
flat <- function(v) unname(c(unlist(v)))
close <- function(a, b) isTRUE(all.equal(flat(a), flat(b)))
