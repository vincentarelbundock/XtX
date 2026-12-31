library(XtX)
dyn.load(commandArgs(TRUE)[1])
set.seed(38)
cat("n,p,threads,mode,peak_MiB,rise_MiB,largest_R_bytes\n")
for (t in c(1,4)) for (dim in list(c(500,2048), c(32768,32))) {
    options(xtx.threads=t)
    x <- matrix(rnorm(prod(dim)),dim[1])
    eager <- function() crossprod(x)
    full <- function() design_fuse({crossprod(x)})
    diag_only <- function() design_fuse({diag(crossprod(x))})
    stopifnot(identical(eager(), full()),isTRUE(all.equal(diag(eager()),diag_only())))
    for (mode in c("eager","full","diag_only")) {
        f <- get(mode)
        gc()
        invisible(.C("begin_rss"))
        y <- f()
        m <- .C("end_rss",double(2))[[1L]]
        path <- tempfile()
        Rprofmem(path)
        y <- f()
        Rprofmem(NULL)
        sizes <- grep("^[0-9]",readLines(path),value=TRUE)
        cat(dim[1],dim[2],t,mode,m[1],m[2],max(as.numeric(sub(" .*","",sizes))),sep=",")
        cat("\n")
        unlink(path)
        rm(y)
    }
}
