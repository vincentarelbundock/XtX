# From the repository root, with the R build under test on R_LIBS.
src <- readLines("notes/optimization-study/dbreg.R")
src <- src[seq_len(grep("^benchmark <-", src)-1)]
eval(parse(text=src))
variant <- function(expr) {
    env <- new.env()
    eval(parse(text=sub("crossprod(X, weights = e * e)", expr, src, fixed=TRUE)), env)
    env$xtx_fit
}
scaled <- variant("crossprod(e * X)")
scores <- variant("crossprod(e * cbind(X))")
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con,"SET threads=8")
DBI::dbExecute(con,"SELECT setseed(0.42)")
DBI::dbExecute(con,paste(
    "CREATE TABLE d AS SELECT *, 2*x - z + random() + (worker%11)*0.1 AS y",
    "FROM (SELECT (i%500000)::INT AS worker, random() AS x, random() AS z FROM range(10000000) t(i))"))
set.seed(31)
time_cases <- function(fs, reps=5) {
    times <- matrix(0,reps,length(fs),dimnames=list(NULL,names(fs)))
    ref <- fs[[1]]()
    for (r in 0:reps) for (k in sample(names(fs))) {
        gc()
        start <- proc.time()[3]
        ans <- fs[[k]]()
        if (r) times[r,k] <- (proc.time()[3]-start)*1000
        stopifnot(isTRUE(all.equal(ans,ref,tolerance=1e-7,check.attributes=FALSE)))
    }
    print(times)
    print(apply(times,2,median))
}
time_cases(list(dbreg=function() dbreg_fit(con,"hc1"), weighted=function() xtx_fit(con,"hc1"),
                scaled=function() scaled(con,"hc1"), scores=function() scores(con,"hc1")))
time_cases(list(dbreg=function() dbreg_fit(con,"within"), XtX=function() xtx_fit(con,"within")))
# Same finite, complete data. Compare just the within scatter, without fitting.
X <- design_matrix(~0+x+z+y,con,table="d")
g <- design_groups(X,"worker")
ij <- which(upper.tri(diag(3),diag=TRUE),arr.ind=TRUE)
a <- colnames(X)[ij[,1]]
b <- colnames(X)[ij[,2]]
terms <- ifelse(a==b,sprintf("VAR_POP(%s)",a),sprintf("COVAR_POP(%s,%s)",a,b))
sql <- sprintf("SELECT %s FROM (SELECT %s FROM d GROUP BY worker) z",
    paste(sprintf("SUM(p%d)",1:6),collapse=", "),
    paste(sprintf("%s * COUNT(*) AS p%d",terms,1:6),collapse=", "))
time_cases(list(join=function() design_fuse({crossprod(X-g%*%design_statistic(X,"mean",by=g))})[ij],
                covariance=function() as.numeric(DBI::dbGetQuery(con,sql))))
DBI::dbDisconnect(con)
