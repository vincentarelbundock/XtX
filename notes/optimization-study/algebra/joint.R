library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con, "SET threads=8")
DBI::dbExecute(con, "SELECT setseed(0.42)")
n <- as.integer(commandArgs(TRUE)[1])
DBI::dbExecute(con, paste("CREATE TABLE d AS SELECT random() AS x, random() AS v, random() AS z, random() AS y, random() AS w FROM range(",n,")"))
D <- design_matrix(~x+v+z, con, table="d")
X <- D[,c("(Intercept)", "x","v"),drop=FALSE]
Z <- D[,c("(Intercept)", "x","z"),drop=FALSE]
y <- with(D,y)
w <- with(D,w)
f <- function() design_fuse({A <- cbind(X,Z,y); crossprod(A,w*A)})
a <- f()
times <- replicate(5, {
  gc()
  start <- proc.time()[3]
  b <- f()
  t <- proc.time()[3] - start
  stopifnot(isTRUE(all.equal(a,b)))
  t*1000
})
print(times)
print(median(times))
DBI::dbDisconnect(con)
