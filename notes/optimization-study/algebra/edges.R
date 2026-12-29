library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con,"SET threads=2")
for(txt in c("1.5","NULL::DOUBLE","'NaN'::DOUBLE","'Infinity'::DOUBLE","'-Infinity'::DOUBLE","1e308","-0.0::DOUBLE","1e-310")){
 DBI::dbExecute(con,paste("create or replace table d as select i+0.25::double as x, i+1.0::double as z, CASE WHEN i%2=0 THEN",txt,"else -3.75::double end as y from range(12) t(i)"))
 D <- design_matrix(~x+z,con,table="d")
 y <- with(D,y)
 a <- design_fuse({list(A=crossprod(D),b=crossprod(D,y),c=sum(y^2),s=sum(y),m=mean(y),n=nrow(D))})
 v <- as.numeric(DBI::dbGetQuery(con,readLines("safe.sql"))[1,])
 b <- v[7:9]; if(sum(v[11:12])>0)b[] <- NA_real_
 qualify <- function(x)if(v[11]>0) NA_real_ else if(v[12]>0)NaN else x
 obs <- c(v[1:6],b,qualify(v[10]),qualify(v[7]),qualify(v[7])/v[1],v[1])
 ref <- unname(c(a$A[upper.tri(a$A,diag=TRUE)],a$b,a$c,a$s,a$m,a$n))
 cat(txt,all.equal(obs,ref),identical(is.nan(obs),is.nan(ref)),"\n")
 if(!identical(is.nan(obs),is.nan(ref))) print(rbind(obs,ref))
}
DBI::dbDisconnect(con)
