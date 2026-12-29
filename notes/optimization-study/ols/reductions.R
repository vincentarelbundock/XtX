# Compare installed builds with identical expressions, one process per build.
library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con, "SET threads=8")
DBI::dbExecute(con, "SELECT setseed(0.42)")
DBI::dbExecute(con, paste("CREATE TABLE d AS SELECT (i%2000)::INTEGER AS g,",
    "(i%173)::INTEGER AS a, (i%13)::INTEGER AS b, random() AS x, random() AS z,",
    "random() AS y, random() AS w FROM range(10000000) t(i)"))
D <- design_matrix(~x+z, con, table="d")
y <- with(D, y)
B <- design_matrix(~a+b, con, table="d")
w <- with(B, w)
Z <- design_matrix(~0+x+z+y, con, table="d")
g <- design_groups(Z, "g")
stopifnot(g$G == 2000)
runs <- list(
    six = function() design_fuse({
        list(A=crossprod(D), b=crossprod(D,y), ss=sum(y^2), s=sum(y), m=mean(y), n=nrow(D))
    }),
    bounded = function() crossprod(B, weights=w),
    within = function() design_fuse({crossprod(Z - g %*% design_statistic(Z, "mean", by=g))})
)
set.seed(10)
t <- matrix(0,7,length(runs),dimnames=list(NULL,names(runs)))
ref <- lapply(runs, function(f) f())
for(i in seq_len(nrow(t))) for(k in sample(names(runs))) {
    gc()
    start <- proc.time()[3]
    z <- runs[[k]]()
    t[i,k] <- (proc.time()[3]-start)*1000
    stopifnot(isTRUE(all.equal(ref[[k]], z, tolerance=1e-7)))
}
print(find.package("XtX"))
print(t)
print(apply(t,2,median))
args <- commandArgs(TRUE)
if (length(args)) saveRDS(ref, args[1])
DBI::dbDisconnect(con)
