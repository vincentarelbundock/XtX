# R allocations for a wide indicator design. Requires R built with memory profiling.
library(XtX)
options(xtx.threads=1L)
p <- 3000L
D <- design_matrix(~ 0 + f, data.frame(f=factor(rep(seq_len(p), 7))))
full <- function() design_fuse({
    G <- design_compute(crossprod(D))
    diag(G)
})
projected <- function() design_fuse({diag(crossprod(D))})
profile <- function(fun) {
    path <- tempfile()
    on.exit(unlink(path))
    gc()
    Rprofmem(path, threshold=1000)
    v <- tryCatch(fun(), finally=Rprofmem(NULL))
    stopifnot(length(v)==p, all(v==7), identical(names(v),colnames(D)))
    records <- grep("^[0-9]",readLines(path), value=TRUE)
    max(as.numeric(sub(" .*","",records)))
}
invisible(projected())
invisible(full())
print(c(full=profile(full),projected=profile(projected)))
