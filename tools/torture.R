# The results of the binding while R collects garbage at every STEP-th
# allocation are the same as without: an object that lacks a PROTECT() is
# freed and overwritten. The sanitizer job runs it (sanitizers.yml); by hand,
# with XtX installed: STEP=7 Rscript tools/torture.R
suppressMessages(library(XtX))
step <- as.integer(Sys.getenv("STEP", "7"))
set.seed(1)
n <- 40
d <- data.frame(x = 1:n, z = rnorm(n), f = factor(rep(letters[1:4], n / 4)), g = factor(sample(letters[1:3], n, TRUE)))
D <- design_matrix(~ x * f + z + C(g, contr.sum), d)
i <- 1:n
m <- matrix(1L, n, 2)
storage.mode(m) <- "integer"
b <- seq_len(ncol(D)) / 10
V <- diag(ncol(D)) + 0.1
w <- runif(n)
by <- rep(1:4, each = n / 4)
J <- w * D - D
Di <- D
Di$scale <- NULL
E <- design_matrix(~ x * f, d)
pairs <- design_matrix(~ a + b + h, data.frame(a = gl(40, 50), b = gl(50, 1, 2000), h = gl(25, 4, 2000)))
gop <- function(D, w = NULL, rhs = NULL) {
    if (!is.null(D$cache)) rm(list = ls(D$cache), envir = D$cache)
    A <- gram_operator(D, w, 1, rhs = rhs)
    list(A$cells, A$compact, A$diagonal, A$transpose, A$mult(seq_len(ncol(D))), A$precondition(diag(ncol(D))[, 1:2]))
}
N <- design_matrix(~ x + z, d)
bn <- seq_len(ncol(N)) / 10
y <- sin(i)
Y <- cbind(y, w)
ops <- list(
    selection = function() design_fuse({ G <- crossprod(D); list(G[cbind(1:3, 3:1)], diag(G)) }),
    response_squares = function() design_fuse({ list(crossprod(D), crossprod(D, Y), crossprod(Y)) }),
    stream = function() design_fuse({ diag(D %*% V %*% t(D)) }),
    stored = function() design_fuse({
        r <- y - D %*% b
        mu <- plogis(r)
        list(crossprod(D, mu * D), crossprod(D, r), sum(r^2), r)
    }),
    panel = function() design_fuse({ list(colSums(N), crossprod(N, y), diag(crossprod(N)), N %*% bn) }),
    gop_rows = function() gop(D, w, cbind(i, i)),
    gop_cells = function() gop(E, w, cbind(i, i)),
    gop_pairs = function() gop(pairs),
    dense = function() as.matrix(D),
    mult = function() D %*% b,
    mult_int = function() D %*% seq_len(ncol(D)),
    gram = function() crossprod(D),
    gram_w = function() crossprod(D, weights = w),
    gram_int = function() crossprod(D, weights = i),
    xty = function() crossprod(D, cbind(i, i)),
    quad = function() XtX:::quadratic_diagonal(D, V),
    diag = function() XtX:::gram_diagonal(D, w),
    group = function() design_statistic(D, "sum", by = by),
    sparse = function() if (requireNamespace("Matrix", quietly = TRUE)) as.matrix(methods::as(D, "CsparseMatrix")),
    jac = function() crossprod(J),
    jac_mult = function() J %*% b,
    jac_quad = function() XtX:::quadratic_diagonal(J, V),
    jac_sparse = function() as.matrix(J),
    sub = function() crossprod(D[, c(1, 3, 6)], D[, 2:4]),
    build = function() as.matrix(design_matrix(~ x * f + log(z^2), d)),
    qr = function() qr.coef(qr(D), i)
)
bad <- 0L
only <- Sys.getenv("OPS", "")
if (nzchar(only)) ops <- ops[strsplit(only, ",")[[1L]]]
for (st in c(TRUE, FALSE)) {
    options(xtx.structured = st, xtx.threads = 1L)
    for (k in names(ops)) {
        want <- ops[[k]]()
        t0 <- proc.time()[[3L]]
        got <- NULL
        for (s in step + 0:2) {
            old <- gctorture2(s)
            got <- tryCatch(ops[[k]](), error = function(e) conditionMessage(e))
            gctorture2(0L)
            if (!identical(got, want)) {
                bad <- bad + 1L
                cat("DIFFERENT", k, "structured", st, "step", s, if (is.character(got)) got[1L], "\n")
            }
        }
        cat(sprintf("%-10s %-5s %.1f s\n", k, st, proc.time()[[3L]] - t0))
    }
}
cat("RESULT", bad, "differences\n")
quit(status = bad > 0L)
