# Exercise separate spellings of a Gram and preserve an explicitly returned Gram.
source("notes/query-planner/guard/workloads.R")
first <- TRUE
for (n in c(30003L,100003L)) {
    env <- setup(n, if(n==30003L) 64L else 16L)
    for (kind in c("F","D")) {
        x <- env[[kind]]
        expected <- crossprod(x)
        for (key in c("single","separate","multi","full")) {
            f <- switch(key,
                single = function() design_fuse({ A <- crossprod(x); list(A[,1], A[1,1]) }),
                separate = function() design_fuse({ list(crossprod(x)[,1], crossprod(x)[1,1]) }),
                multi = function() design_fuse({ list(crossprod(x)[,1], crossprod(x)[4,]) }),
                full = function() design_fuse({ list(crossprod(x), crossprod(x)[,1]) }))
            ref <- switch(key,
                full=list(expected,expected[,1]),
                multi=list(expected[,1],expected[4,]),
                list(expected[,1],expected[1,1]))
            stopifnot(isTRUE(all.equal(f(),ref,tolerance=1e-8)))
            row <- data.frame(host="r",build,threads=workers,n,p=ncol(x),case=paste(kind,key,sep="_"),measure(f))
            write.table(row,args[4],row.names=FALSE,col.names=first,append=!first,sep=",")
            first <- FALSE
        }
    }
}
