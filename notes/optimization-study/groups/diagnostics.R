library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con, "SET threads=4")
DBI::dbExecute(con, "CREATE TABLE d AS SELECT i AS x, (i%50000)::int AS g, (i%7)::int AS h FROM range(700000) t(i)")
D <- design_matrix(~x, con,table="d")
bench <- function(method) {
 g <- design_groups(D,"g")
 h <- design_groups(D,"h")
 log <- new.env()
 old <- options(xtx.sql_log=log)
 on.exit(options(old))
 start <- proc.time()[3]
 if(method=="cells") {
   ab <- crossprod(g,h)
   b <- length(ab@x)==prod(dim(ab)) && all(ab@x == ab@x[1L])
 } else b <- design_statistic(g,"balanced",by=h)
 stopifnot(b)
 c(ms=unname(proc.time()[3]-start)*1000,queries=length(log$sql))
}
print(bench("cells"));print(bench("summary"))
print(apply(replicate(3,c(bench("summary"),bench("cells"))),1,median))
DBI::dbDisconnect(con)
