library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con,"SET threads=8")
DBI::dbExecute(con,"SELECT setseed(0.42)")
set.seed(10)
for(k in c(100L,100000L)) {
    DBI::dbExecute(con,sprintf(paste("CREATE OR REPLACE TABLE d AS SELECT sin(i%%%d) AS x,",
          "cos(i%%%d) AS z,random()+x-z AS y FROM range(3000000) t(i)"),k,k))
    X <- design_matrix(~x+z,con,table="d")
    y <- with(X,y)
    g <- design_groups(X,c("x","z"))
    eval_cells <- function(download) {
        v <- design_fuse({
            S <- crossprod(g, cbind(1, X, y, y * y))
            if(download) S <- design_compute(S)
            list(gram = crossprod(S[, 2:5, drop = FALSE] / sqrt(S[, 1])), n = sum(S[,1]), yy = sum(S[,6]))
        })
        v$gram[4L,4L] <- v$yy
        unname(v$gram)
    }
    ref <- unname(crossprod(cbind(X,y)))
    times <- matrix(0,5,2,dimnames=list(NULL,c("download","lazy")))
    for (r in 0:5) for (method in if (r%%2) rev(colnames(times)) else colnames(times)) {
        gc()
        start <- proc.time()[3]
        ans <- eval_cells(method=="download")
        if (r) times[r,method] <- 1000*(proc.time()[3]-start)
        stopifnot(isTRUE(all.equal(ref,ans,tolerance=1e-7)))
    }
    print(k)
    print(times)
    print(apply(times,2,median))
}
DBI::dbDisconnect(con)
