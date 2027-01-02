src <- readLines("notes/optimization-study/dbreg.R")
eval(parse(text=src[seq_len(grep("^benchmark <-",src)-1)]))
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con,"SET threads=1")
DBI::dbExecute(con,"CREATE TABLE d AS SELECT i%10 AS worker, sin(i) AS x, cos(i) AS z, sin(i/3) AS y FROM range(10000) t(i)")
log <- new.env()
options(xtx.sql_log=log)
for(k in c("hc1","within")){
 log$sql <- NULL
 x <- xtx_fit(con,k)
 writeLines(tail(log$sql,1),paste0(commandArgs(TRUE)[1],"-",k,".sql"))
}
DBI::dbDisconnect(con)
