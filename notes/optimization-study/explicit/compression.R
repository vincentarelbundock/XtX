# Use the comparison estimators from the user's dbreg.R (first argument).
source(commandArgs(TRUE)[1])
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con,"SET threads=8")
DBI::dbExecute(con,"SELECT setseed(0.42)")
set.seed(10)
for(k in c(100L,100000L)) {
    DBI::dbExecute(con,sprintf(paste("CREATE OR REPLACE TABLE d AS SELECT sin(i%%%d) AS x,",
          "cos(i%%%d) AS z,random()+x-z AS y FROM range(3000000) t(i)"),k,k))
    times <- matrix(0,3,2,dimnames=list(NULL,c("moments","compress")))
    for (r in 0:3) for (method in if (r%%2) rev(colnames(times)) else colnames(times)) {
        gc()
        start <- proc.time()[3]
        X <- design_matrix(~x+z,con,table="d")
        fit <- dbreg_xtx(X,with(X,y),strategy=method,vcov="hc1")
        if (r) times[r,method] <- 1000*(proc.time()[3]-start)
        ans <- c(coef(fit),vcov(fit))
        if (!r && method=="moments") ref <- ans
        stopifnot(isTRUE(all.equal(ref,ans,tolerance=1e-7)))
    }
    print(k)
    print(times)
    print(apply(times,2,median))
}
DBI::dbDisconnect(con)
