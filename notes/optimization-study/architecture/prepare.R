# From the repo root, run
# R_LIBS="$PWD/cache/dbreg-library" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript notes/optimization-study/architecture/prepare.R
library(XtX)
options(xtx.threads = 1L)
set.seed(387)
n <- 20000L
X <- matrix(rnorm(n * 8L), n)
D <- design_matrix(~ . - 1, as.data.frame(X))
F <- design_matrix(~ a + b + h, data.frame(
    a = gl(34, 1, n), b = gl(32, 5, n), h = factor(sample.int(36L, n, TRUE))
))
weights <- replicate(6L, runif(n), simplify = FALSE)

# Each batch cycles through the same six weight vectors. Both paths start
# with a built design. Only the prepared path reuses an execution plan.
compare <- function(x, evaluate) {
    plan <- design_prepare(x)
    for (w in weights) {
        stopifnot(isTRUE(all.equal(evaluate(x, w), evaluate(plan, w), tolerance = 1e-9)))
    }
    batch <- function(input) {
        for (w in weights) invisible(evaluate(input, w))
    }
    elapsed <- microbenchmark::microbenchmark(raw = batch(x), prepared = batch(plan), times = 9L)
    ms <- tapply(elapsed$time, elapsed$expr, median) / (length(weights) * 1e6)
    c(rows = nrow(x), columns = ncol(x), raw_ms = unname(ms["raw"]),
      prepared_ms = unname(ms["prepared"]),
      extra_serialized_bytes = length(serialize(plan, NULL)) - length(serialize(x, NULL)))
}

gram <- function(x, w) design_products(x, w = w, outputs = "xtwx")$xtwx
# Request the diagonal so both operators build their weighted state.
diagonal <- function(x, w) gram_operator(x, w)$diagonal
print(round(rbind(
    matrix_gram = compare(X, gram),
    formula_gram = compare(D, gram),
    factor_operator_diagonal = compare(F, diagonal)
), 3))
