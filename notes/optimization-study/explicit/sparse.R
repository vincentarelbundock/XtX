# Compare the two products N' diag(1/d) N and N' diag(1/d) b.
library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con,"SET threads=4")
for (degree in c(2L,10L)) {
    DBI::dbExecute(con,sprintf(paste("CREATE OR REPLACE TABLE d AS SELECT (i//10)::INT AS g,",
        "(hash(i//10,i%%%d)%%200)::INT AS h, (1+i%%3)::DOUBLE AS w, sin(i) AS x FROM range(1000000) t(i)"),degree))
    D <- design_matrix(~0+x,con,table="d")
    w <- with(D,w)
    g <- design_groups(D,"g")
    h <- design_groups(D,"h")
    # The result indices in this experiment are contiguous integers.
    stopifnot(g$G==100000L, h$G==200L)
    local <- function() {
        a <- design_fuse({list(N=crossprod(g,w*h), totals=crossprod(g,cbind(w,w*with(D,x))))})
        d <- a$totals[,1]
        b <- a$totals[,2]
        N <- a$N
        list(S=as.matrix(Matrix::crossprod(N,Matrix::Diagonal(x=1/d)%*%N)),
             B=as.numeric(Matrix::crossprod(N,b/d)))
    }
    sql <- function() {
        rows <- DBI::dbGetQuery(con,paste(
            "WITH cells AS (SELECT g,h,sum(w) n,sum(w*x) bx FROM d GROUP BY g,h),",
            "a AS (SELECT *,sum(n) OVER (PARTITION BY g) d,sum(bx) OVER (PARTITION BY g) b FROM cells)",
            "SELECT a.h i,c.h j,sum(a.n*c.n/a.d) v FROM a JOIN cells c USING(g) WHERE a.h<=c.h GROUP BY a.h,c.h",
            "UNION ALL SELECT h,-1,sum(n*b/d) FROM a GROUP BY h"))
        S <- matrix(0,200,200)
        B <- numeric(200)
        f <- rows$j==-1
        B[rows$i[f]+1] <- rows$v[f]
        ij <- cbind(rows$i[!f]+1,rows$j[!f]+1)
        S[ij] <- S[ij[,2:1]] <- rows$v[!f]
        list(S=S,B=B)
    }
    fs <- list(local=local,sql=sql)
    times <- matrix(0,3,2,dimnames=list(NULL,names(fs)))
    for (r in 0:3) for (name in if (r%%2) rev(names(fs)) else names(fs)) {
        gc()
        start <- proc.time()[3]
        res <- fs[[name]]()
        if (r) times[r,name] <- 1000*(proc.time()[3]-start)
        if (!r && name=="local") ref <- res
        stopifnot(isTRUE(all.equal(ref,res,tolerance=1e-8,check.attributes=FALSE)))
    }
    print(degree)
    print(times)
    print(apply(times,2,median))
}
DBI::dbDisconnect(con)
