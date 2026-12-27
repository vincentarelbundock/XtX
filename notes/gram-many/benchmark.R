# OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript benchmark.R results.csv
library(XtX)
options(xtx.threads = 1L)
set.seed(813)
n <- 100000L
r <- 8L
d <- data.frame(a = factor(sample.int(50, n, TRUE)), b = factor(sample.int(20, n, TRUE)),
                x = rnorm(n), z = rnorm(n))
w <- runif(n)
Y <- matrix(rnorm(n*r), n)
X <- design_matrix(~ a*b*(x+z), d)
designs <- list(dense = matrix(rnorm(n*30), n), rows = design_prepare(X, cells = FALSE),
                cells = design_prepare(X), additive = design_prepare(design_matrix(~ (a+b)*x, d)))
compare <- function(label, op, input) {
    many <- function() op(input)
    separate <- function() do.call(cbind, lapply(seq_len(r), function(j) op(input[,j])))
    a <- many()
    b <- separate()
    err <- max(abs(a-b))
    stopifnot(err < 1e-8, identical(dim(a),dim(b)))
    gc()
    tm <- microbenchmark::microbenchmark(batch = many(), loop = separate(), times = 9L)
    ms <- tapply(tm$time/1e6, tm$expr, median)
    mem <- bench::mark(many(), separate(), iterations = 1, check = FALSE)$mem_alloc
    data.frame(operation = label, n, directions = r, error = err,
               batch_ms = ms[[1]], loop_ms = ms[[2]], speedup = ms[[2]]/ms[[1]],
               batch_KiB = as.numeric(mem[1])/1024, loop_KiB = as.numeric(mem[2])/1024)
}
run <- function(key) {
    plan <- design_prepare(designs[[key]])
    A <- gram_operator(plan, w)
    V <- matrix(rnorm(length(A$diagonal)*r), ncol = r)
    result <- rbind(compare("mult", A$mult, V), compare("precondition", A$precondition, V),
                    compare("setup_rhs", function(y) gram_operator(plan,w,rhs=y)$transpose, Y))
    print(cbind(design = key, result))
    cbind(design = key, result)
}
out <- do.call(rbind,lapply(names(designs), run))
args <- commandArgs(TRUE)
if (length(args)) write.csv(out,args[1],row.names=FALSE)
