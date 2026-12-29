library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con,"set threads=8")
DBI::dbExecute(con,"select setseed(0.42)")
n <- as.integer(commandArgs(TRUE)[1])
DBI::dbExecute(con,sprintf("create table d as select *,2*x-z+random()+(worker%%11)*0.1 as y from (select (i%%%d)::int as worker, case when i%%17=0 then NULL else random() end as x, random() as z from range(%d) t(i))",n%/%20,n))
mode <- last <- NULL
orig <- XtX:::xtx_db_get
sample_ <- XtX:::xtx_remote_sample
get_ <- function(con,sql) {
 if(mode!='base' && startsWith(sql,"SELECT COUNT(*) AS n FROM")) return(data.frame(n=1))
 if(mode=='lazy' && startsWith(sql,"SELECT rowid FROM")) stop('rowid not needed')
 qs <<- c(qs,sql)
 orig(con,sql)
}
proto_ <- function(D,n=2000L) {
 if(mode!='lazy') return(sample_(D,n))
 stopifnot(all(D$src$types[c("x","z")]=="double"))
 data.frame(x=1,z=1)
}
assignInNamespace('xtx_db_get',get_,'XtX')
assignInNamespace('xtx_remote_sample',proto_,'XtX')
run <- function(k){
 mode <<- k; qs <<- character()
 t <- proc.time()[3]
 D <- design_matrix(~ x+z, con, table="d")
 y <- with(D,y)
 t1 <- proc.time()[3]
 S <- design_fuse({crossprod(cbind(D,y))})
 N <- S[1,1];stopifnot(N>0)
 b <- solve(S[1:3,1:3],S[1:3,4])
 se <- sqrt(diag(solve(S[1:3,1:3]))*(S[4,4]-sum(b*S[1:3,4]))/(N-3))
 t2 <- proc.time()[3]
 if(exists('ref'))stopifnot(isTRUE(all.equal(c(N,b,se),ref,tolerance=1e-8)),identical(gsub("__xtx_([fp])[0-9a-f]{8}","id",tail(qs,1)),gsub("__xtx_([fp])[0-9a-f]{8}","id",last)))
 else {ref <<- c(N,b,se)}
 last <<- tail(qs,1)
 data.frame(mode=k,calls=length(qs),setup=(t1-t)*1000,total=(t2-t)*1000,row.names=NULL)
}
modes <- c("base","nocount","lazy")
for(k in modes){print(run(k));print(substr(qs,1,78))}
set.seed(42)
tm <- do.call(rbind,lapply(1:7,function(i)do.call(rbind,lapply(sample(modes),run))))
print(aggregate(.~mode,tm,median))
print(tm)
DBI::dbDisconnect(con)
