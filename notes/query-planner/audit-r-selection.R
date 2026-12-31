source("notes/query-planner/guard/workloads.R")
first <- TRUE
for (n in c(30003L,100003L)) {
    env <- setup(n,if(n==30003L) 64L else 16L)
    for (kind in c("F","I","D")) {
        x <- env[[kind]]
        for (j in list(1L, 4L, c(1L,4L,7L,9L))) {
            full <- function() crossprod(x)[,j,drop=FALSE]
            selected <- function() XtX:::xtx_gram_sel(x, cy=j)
            rhs <- function() crossprod(x,as.matrix(x[,j]))
            fs <- list(full=full, selected=selected, rhs=rhs)
            for (f in fs) stopifnot(isTRUE(all.equal(unname(f()), unname(full()), tolerance=1e-8)))
            gc()
            t <- replicate(11L,{
                order <- sample(seq_along(fs))
                ans <- numeric(length(fs))
                for (k in order) {
                    start <- clock()
                    fs[[k]]()
                    ans[k] <- (clock() - start)/1e6
                }
                ans
            })
            row <- data.frame(workers,n,kind,j=paste(j,collapse="+"),full=median(t[1,]),
                              selected=median(t[2,]),rhs=median(t[3,]))
            write.table(row,args[4],row.names=FALSE,col.names=first,append=!first,sep=",")
            first <- FALSE
        }
    }
}
