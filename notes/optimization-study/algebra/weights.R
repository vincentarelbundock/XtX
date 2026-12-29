source("capture.R")
sql <- readLines("weighted.sql")
shared <- sql
for(slot in c(2,14,20,23)) {
 old <- c("coalesce(sum(__xtx_r1 * cast(1 AS DOUBLE)), 0) AS __xtx_a2","coalesce(sum(__xtx_r4 * __xtx_r4), 0) AS __xtx_a14","coalesce(sum(__xtx_r10), 0) AS __xtx_a20","coalesce(sum(__xtx_r13), 0) AS __xtx_a23")[match(slot,c(2,14,20,23))]
 stopifnot(grepl(old,shared,fixed=T))
 shared <- sub(paste0(", ",old),"",shared,fixed=TRUE)
}
writeLines(shared,"weighted_share.sql")
run <- function(q) unlist(DBI::dbGetQuery(con,q),use.names=T)
a <- run(sql); b <- run(shared)
stopifnot(all.equal(a[names(b)],b,tolerance=1e-9)==TRUE,all.equal(unname(a[c(2,20,23)]),unname(b[c("__xtx_a4","__xtx_a11","__xtx_a4")]),tolerance=1e-9)==TRUE)
tm <- matrix(0,6,2,dimnames=list(NULL,c("original","shared")))
for(i in 1:6)for(j in if(i%%2==1)1:2 else 2:1){
 q <- if(j==1)sql else shared
 t <- proc.time()[3]; x <- run(q); tm[i,j] <- 1000*(proc.time()[3]-t)
}
print(tm)
print(apply(tm,2,median))
write.csv(tm,"timings-weighted.csv",row.names=FALSE)
DBI::dbDisconnect(con)
