library(XtX)
options(xtx.threads = 1L)
set.seed(38)
cat("n,p,mode,allocations,bytes,max_bytes\n")
for (n in c(16, 32768)) {
    X <- matrix(rnorm(n * 32), n)
    y <- rnorm(n)
    fs <- list(eager = function() crossprod(X),
               fused = function() design_fuse({crossprod(X)}),
               assigned = function() design_fuse({g <- crossprod(X); g}),
               rhs = function() design_fuse({crossprod(X, y)}),
               reduced = function() design_fuse({list(diag(crossprod(X)), crossprod(X, y))}))
    # A copy would also print its tracemem stack to the CSV.
    tracemem(X)
    for (j in seq_along(fs)) {
        f <- fs[[j]]
        for (i in 1:10) f()
        file <- tempfile()
        Rprofmem(file, threshold = 0)
        for (i in 1:20) f()
        Rprofmem(NULL)
        lines <- grep("^[0-9]+ ", readLines(file), value = TRUE)
        vals <- as.numeric(sub(" .*", "", lines))
        cat(n, 32, names(fs)[j], length(vals) / 20, sum(vals) / 20, max(c(vals, 0)), sep = ",")
        cat("\n")
    }
    untracemem(X)
}
