library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con,"CREATE TABLE d AS SELECT i%10 AS worker, sin(i) AS x, cos(i) AS z, sin(i*3) AS y FROM range(200) t(i)")
D <- design_matrix(~0+x+z,con,table="d")
y <- with(D,y)
for (i in c("within","grouped")) {
 g <- design_groups(D,"worker")
 log <- new.env()
 options(xtx.sql_log=log)
 S <- design_fuse({
    Z <- cbind(D,y)
    W <- if(i=="within") Z - g %*% design_statistic(Z,"mean",by=g) else crossprod(g,Z)
    list(Q=crossprod(W),G=g$G)
 })
 stopifnot(length(log$sql)==1L)
 writeLines(log$sql,paste0(i,".sql"))
 print(S)
}
DBI::dbDisconnect(con)
