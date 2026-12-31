# Run in a fresh Rscript process. No installed package files change.
library(XtX)
library(microbenchmark)
options(xtx.threads = as.integer(Sys.getenv("OMP_NUM_THREADS", "1")))
ns <- asNamespace("XtX")
set.seed(820)
# Emulate caching an additional terminal version of the rewritten block.
# Only discard capture adapters when no subsequent operation can see
# the returned value. Preserve S3 dispatch, scope and context.
terminal <- function(made) {
    if (length(made) != 2L || !identical(made[[1L]], quote(`{`))) return(made)
    e <- made[[2L]]
    if (!is.call(e) || any(vapply(as.list(e)[-1L], is.call, FALSE))) return(made)
    if (identical(e[[1L]], XtX:::xtx_block_cross) ||
        (identical(e[[1L]], XtX:::xtx_block_product) && length(e) == 4L))
        made[[2L]] <- as.call(as.list(e)[-1L])
    made
}
patch <- function() {
    f <- XtX:::xtx_block_code
    b <- as.list(body(f))
    i <- which(vapply(b, function(expr) identical(expr, quote(entry$made <- xtx_block_rewrite(code, kinds, formals = formals))), FALSE))
    stopifnot(length(i) == 1L)
    body(f) <- as.call(append(b, list(substitute(entry$terminal <- fn(entry$made), list(fn = terminal))), i))
    assignInNamespace("xtx_block_code", compiler::cmpfun(f), "XtX")
    f <- XtX:::xtx_graph_block
    body(f) <- parse(text=sub("eval(entry$made, scope)", "eval(if (compress) entry$made else entry$terminal, scope)",paste(deparse(body(f)),collapse="\n"),fixed=TRUE))[[1L]]
    assignInNamespace("xtx_graph_block", compiler::cmpfun(f), "XtX")
    cache <- XtX:::xtx_block_cache
    cache$entries <- list()
}
cases <- list(c(16,4), c(32768,32), c(16384,128), c(1024,1024))
run <- function(n,p,build) {
    X <- matrix(rnorm(n*p),n,p)
    y <- rnorm(n)
    funcs <- list(
        eager=function() crossprod(X),
        fused=function() design_fuse({crossprod(X)}),
        assigned=function() design_fuse({g <- crossprod(X);g}),
        unused=function() design_fuse({g <- crossprod(X);NULL}),
        empty=function() design_fuse({NULL}),
        host=function() XtX:::xtx_plain_gram(d),
        rhs=function() design_fuse({crossprod(X,y)}),
        rhs_eager=function() crossprod(X,y))
    d <- XtX:::xtx_dense_design(X)
    for (f in funcs) f()
    stopifnot(identical(funcs$eager(),funcs$fused()),identical(funcs$rhs_eager(),funcs$rhs()))
    reps <- if (n==16) 25 else if(p==32) 3 else 1
    m <- replicate(if(p <= 32) 51 else 11,{
        res <- numeric(length(funcs))
        for(j in sample(seq_along(funcs))) {
            f <- funcs[[j]]
            k <- if(j %in% c(4,5)) 25 else reps
            t <- get_nanotime()
            for(i in seq_len(k)) f()
            res[j] <- (get_nanotime()-t)/1000/k
        }
        res
    })
    write.table(data.frame(build,n,p,mode=names(funcs),us=round(apply(m,1,median),2)),stdout(),sep=",",row.names=FALSE,col.names=FALSE,quote=FALSE)
}
if (sys.nframe() == 0L) {
    cat("build,n,p,mode,us\n")
    for(mode in c("current","prototype")) {
        if (mode=="prototype") patch()
        set.seed(38)
        for (case in cases) run(case[1L],case[2L],mode)
    }
}
