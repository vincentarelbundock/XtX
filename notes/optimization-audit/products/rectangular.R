library(XtX)
args <- commandArgs(trailingOnly=TRUE)
set.seed(3146)
options(xtx.threads = as.integer(args[2]))
n <- 65536L
x <- design_matrix(~., as.data.frame(matrix(rnorm(n * 127L), n)))
w <- runif(n,.1,2)
result <- list()
for (pair in list(c(8,128), c(128,8), c(16,32), c(32,32), c(1,128))) {
    a <- seq_len(pair[1])
    b <- seq_len(pair[2])
    for (wt in list(NULL,w)) {
        f <- function() XtX:::xtx_gram_sel(x, cx=a, cy=b, weights=wt)
        result[[length(result)+1L]] <- f()
        tm <- replicate(5,{s <- as.numeric(Sys.time()); f(); 1000*(as.numeric(Sys.time())-s)})
        cat(pair, !is.null(wt), tm, "\n")
    }
}
saveRDS(result,args[1])
