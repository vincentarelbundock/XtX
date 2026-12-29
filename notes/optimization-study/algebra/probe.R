source("capture.R")
sql <- readLines("full.sql")
mult <- gsub("pow((CAST(s.y AS DOUBLE)), CAST('2' AS DOUBLE))","((CAST(s.y AS DOUBLE)) * (CAST(s.y AS DOUBLE)))",sql,fixed=TRUE)
stopifnot(length(sql)==1,sql!=mult)
share <- sub(", coalesce(sum(__xtx_r6), 0) AS __xtx_a14","",mult,fixed=TRUE)
share <- sub(", coalesce(sum(__xtx_r9), 0) AS __xtx_a17, count(__xtx_r9) AS __xtx_a18","",share,fixed=TRUE)
stopifnot(!grepl("__xtx_a14|__xtx_a17|__xtx_a18",share))
metrics <- paste("count(*),sum(x),sum(x*x),sum(z),sum(x*z),sum(z*z),sum(y),sum(x*y),sum(z*y),sum(y*y)")
filter <- "FROM d WHERE x IS NOT NULL AND NOT isnan(x) AND z IS NOT NULL AND NOT isnan(z)"
safe <- paste("SELECT",metrics,",sum(case when y is null then 1 else 0 end),sum(case when isnan(y) then 1 else 0 end)",filter)
bound <- paste("SELECT",metrics,filter)
sqls <- list(actual=sql,multiply=mult,share=share,safe=safe,unsafe_bound=bound)
run <- function(q)as.numeric(DBI::dbGetQuery(con,q)[1,])
ref <- c(a$A[upper.tri(a$A,diag=TRUE)],a$b,a$c)
for(i in seq_along(sqls)){
 out <- run(sqls[[i]])
 if(i<=3)out <- out[-7]
 stopifnot(isTRUE(all.equal(ref,out[1:10],tolerance=1e-9)),isTRUE(all.equal(out[7],a$s,tolerance=1e-9)),isTRUE(all.equal(out[7]/out[1],a$m,tolerance=1e-9)))
 writeLines(sqls[[i]],paste0(names(sqls)[i],".sql"))
}
set.seed(18)
tm <- matrix(0,7,length(sqls),dimnames=list(NULL,names(sqls)))
for(i in 1:7){
 for(j in sample(seq_along(sqls))){
  t <- proc.time()[3]
  x <- run(sqls[[j]])
  tm[i,j] <- 1000*(proc.time()[3]-t)
 }
 print(tm[i,])
}
print(apply(tm,2,median))
write.csv(tm,"timings.csv",row.names=FALSE)
DBI::dbDisconnect(con)
