# Use modest n because the control may allocate n squared.
source("notes/query-planner/guard/workloads.R")
first <- TRUE
for (n in c(503L,2048L)) {
    p <- if (n==503L) 8L else 32L
    env <- setup(n,p)
    for (mixed in c(FALSE,TRUE)) {
        if (mixed) env$D <- env$F
        k <- ncol(env$D)
        env$V <- crossprod(matrix(rnorm(k*k),k))
        for (live in c(FALSE, TRUE)) {
            key <- paste0(if (live) "live" else "prediction", if (mixed) "_mixed")
            f <- if (live)
                eval(quote(function() design_fuse({ P <- D%*%V; list(diag(P%*%t(D)),P) })), env)
            else eval(quote(function() design_fuse({ list(diag(D%*%V%*%t(D))) })), env)
            row <- data.frame(host="r",build,threads=workers,n,p=k,case=key,measure(f))
            write.table(row,args[4],row.names=FALSE,col.names=first,append=!first,sep=",")
            first <- FALSE
        }
    }
}
