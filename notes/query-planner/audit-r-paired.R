# Logical indices force the ordinary full path while requesting identical results.
source("notes/query-planner/guard/workloads.R")
first <- TRUE
for (n in c(30003L,100003L)) {
    env <- setup(n, if(n==30003L) 64L else 16L)
    for (kind in c("F","D")) {
        x <- env[[kind]]
        one <- seq_len(ncol(x)) == 1L
        four <- seq_len(ncol(x)) == 4L
        for (key in c("single","multi")) {
            project <- if (key=="single")
                function() design_fuse({ A <- crossprod(x); list(A[,1], A[1,1]) })
                else function() design_fuse({ list(crossprod(x)[,1], crossprod(x)[4,]) })
            full <- if (key=="single")
                function() design_fuse({ A <- crossprod(x); list(A[,one], A[one,one]) })
                else function() design_fuse({ list(crossprod(x)[,one], crossprod(x)[four,]) })
            stopifnot(isTRUE(all.equal(project(), full(), tolerance=1e-8)))
            a <- instrument(project)$steps
            b <- instrument(full)$steps
            stopifnot(grepl("selection",a),!grepl("selection",b))
            gc()
            timed <- function(f) {
                t <- clock()
                f()
                (clock()-t)/1e6
            }
            times <- replicate(16L, if(sample(c(TRUE,FALSE),1L))
                c(timed(project),timed(full)) else rev(c(timed(full),timed(project))))
            row <- data.frame(workers,n,kind,key,project_ms=median(times[1,]),full_ms=median(times[2,]),
                              ratio=median(times[1,]/times[2,]),wins=sum(times[1,]<times[2,]),a,b)
            write.table(row,args[4],row.names=FALSE,col.names=first,append=!first,sep=",")
            first <- FALSE
        }
    }
}
