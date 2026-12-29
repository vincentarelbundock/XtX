# Run from this directory after capture.R with R_LIBS pointing to the XtX installation.
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con,"SET threads=8")
print(packageVersion("duckdb"))
q <- function(sql) DBI::dbGetQuery(con,sql)
within_sql <- readLines("within.sql")[1]
gram <- readLines("grouped.sql")[1]
stats <- sub("[)] AS s$","",sub("^.*COUNT[(][*][)] AS ng FROM [(]","",gram))
# Match XtX's key check and row filter
from <- paste("FROM d AS s WHERE",sub("^.* WHERE ","",within_sql),"GROUP BY",sub("^.* GROUP BY ","",stats))
v <- c("x","z","y")
ij <- which(upper.tri(diag(3),diag=TRUE),arr.ind=TRUE)
i <- v[ij[,1]]; j <- v[ij[,2]]
compute <- function(term) {
 items <- sprintf("CASE WHEN count(%s)=count(*) AND count(%s)=count(*) THEN %s END AS m%d",i,j,term,1:6)
 assemble <- sprintf("CASE WHEN count(m%d)=count(*) THEN coalesce(sum(m%d),0) END AS p%d",1:6,1:6,1:6)
 paste0("select ",paste(assemble,collapse=","),", count(*) AS ng from (select ",paste(items,collapse=",")," ",from,") t")
}
covq <- compute(ifelse(i==j,sprintf("var_pop(%s)*count(*)",i),sprintf("covar_pop(%s,%s)*count(*)",i,j)))
rawq <- compute(sprintf("sum(%s*%s)-sum(%s)*sum(%s)/count(*)",i,j,i,j))
writeLines(covq,"stable.sql");writeLines(rawq,"raw.sql")
within_ref <- function(){
 a <- q(within_sql)
 m <- as.numeric(a[1,1:6])
 for (l in 1:6) if(a[[6+ij[l,1]]]>0||a[[6+ij[l,2]]]>0)m[l]<-NA
 c(m,a[[10]])
}
plans <- list(join=within_ref,cov=function()as.numeric(q(covq)),raw=function()as.numeric(q(rawq)))
scores <- function(){
 a <- q(stats)
 as.matrix(a[order(a$k1,method="radix"),2:4])
}
run <- list(gram=function()as.numeric(q(gram)),scores_and_gram=function(){s <- scores();c(crossprod(s)[ij],nrow(s))},two_queries=function(){s <- scores(); a <- as.numeric(q(gram));stopifnot(nrow(s)==a[7]);a})
set.seed(5)
timing <- function(fs,n=5){
 ref <- fs[[1]]()
 tm <- matrix(NA_real_,n,length(fs),dimnames=list(NULL,names(fs)))
 for(r in 1:n)for(k in sample(seq_along(fs))){
   t <- proc.time()[3]
   ans <- fs[[k]]()
   tm[r,k] <- 1000*(proc.time()[3]-t)
   stopifnot(isTRUE(all.equal(ref,ans,tolerance=1e-9)))
 }
 print(tm)
 print(apply(tm,2,median))
}
make <- function(n,g,shift=0) DBI::dbExecute(con,sprintf("CREATE OR REPLACE TABLE d AS SELECT (i%%%d)::int AS worker, sin(i)+%g AS x, cos(i/3)+%g AS z, sin(i)+cos(i/3)+cos(i/2)+%g AS y FROM range(%d) t(i)",g,shift,shift,shift,n))
for (g in c(2000,100000)){
 cat("Groups",g,"\n")
 make(2000000,g)
 timing(plans)
 timing(run)
}
make(100000,5000,1e8)
shifted <- sapply(plans,function(f)f())
print(shifted)
print(apply(abs(shifted[1:6,]-shifted[1:6,1]),2,max)/max(abs(shifted[1:6,1])))
DBI::dbExecute(con,"UPDATE d SET y=NULL WHERE worker=4")
print(sapply(plans,function(f)f()))
DBI::dbDisconnect(con)
