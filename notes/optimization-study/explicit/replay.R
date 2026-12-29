library(duckdb)
con <- DBI::dbConnect(duckdb())
DBI::dbExecute(con,"SET threads=8")
DBI::dbExecute(con,"SELECT setseed(0.42)")
DBI::dbExecute(con,paste("CREATE TABLE d AS SELECT *, 2*x - z + random() + (worker%11)*0.1 AS y",
"FROM (SELECT (i%500000)::INT AS worker, random() AS x, random() AS z FROM range(10000000) t(i))"))
for (k in c("hc1","within")){
 q <- lapply(commandArgs(TRUE),function(p)readLines(paste0(p,"-",k,".sql")))
 times <- matrix(0,8,2)
 for(i in 0:8) for(j in if(i%%2) 2:1 else 1:2){
  t<-proc.time()[3]; a<-as.numeric(DBI::dbGetQuery(con,q[[j]]));if(i)times[i,j]<-(proc.time()[3]-t)*1000
  if(!i&&j==1)ref<-a
  stopifnot(isTRUE(all.equal(a,ref,tolerance=1e-8)))
 }
 print(k);print(times);print(apply(times,2,median))
}
