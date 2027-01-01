# Run from XtX root using installed XtX and dbreg. In-memory DuckDB, complete doubles.
src <- readLines("notes/optimization-study/dbreg.R")
eval(parse(text=src[seq_len(grep("^benchmark <-",src)-1)]))
main <- function(n=1e7, rounds=8) {
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con))
    DBI::dbExecute(con, "SET threads=8")
    DBI::dbExecute(con, "SELECT setseed(0.42)")
    DBI::dbExecute(con,sprintf(paste(
        "CREATE TABLE d AS SELECT *, 2*x - z + random() + (worker%%11)*0.1 AS y",
        "FROM (SELECT (i%%%d)::INT AS worker, random() AS x, random() AS z FROM range(%d) t(i))"
    ), n %/% 20L, n))
    # Reuse exactly the same post-scan estimator in every XtX experiment.
    run <- xtx_fit
    D0 <- design_matrix(~x+z,con,table="d")
    safe <- paste("SELECT count(*), sum(x),sum(x*x),sum(z),sum(z*x),sum(z*z),",
                  "sum(y),sum(y*x),sum(y*z),sum(y*y),count(y),count(*) FILTER (WHERE isnan(y))",
                  "FROM d WHERE x IS NOT NULL AND NOT isnan(x) AND z IS NOT NULL AND NOT isnan(z)")
    finite <- paste("SELECT count(*), sum(x),sum(x*x),sum(z),sum(z*x),sum(z*z),",
                  "sum(y),sum(y*x),sum(y*z),sum(y*y) FROM d")
    moment <- function(q) {
        row <- DBI::dbGetQuery(con,q)
        if(ncol(row)==12L) stopifnot(row[[11]]==row[[1]],row[[12]]==0)
        S <- matrix(0,4,4)
        S[upper.tri(S,diag=TRUE)] <- as.numeric(row[1,1:10])
        S[lower.tri(S)] <- t(S)[lower.tri(S)]
        list(S=S)
    }
    # Have the stock fit do the very same work after forming the Gram.
    make <- function(reuse=FALSE,sql=NULL) {
        f <- run
        args <- as.list(body(f))
        stopifnot(identical(args[[3]][[2]],quote(D)),identical(args[[6]][[2]],quote(moments)))
        if(reuse) args[[3]] <- quote(D <- D0)
        if(!is.null(sql)) args[[6]] <- substitute(moments <- moment(q),list(q=sql))
        body(f) <- as.call(args)
        environment(f) <- scope
        f
    }
    scope <- environment()
    runs <- list(current=run, reuse=make(TRUE), checked=make(FALSE,safe),
                 reuse_checked=make(TRUE,safe), reuse_finite=make(TRUE,finite), dbreg=dbreg_fit)
    set.seed(100)
    ref <- dbreg_fit(con,"iid")
    t <- matrix(0,rounds,length(runs),dimnames=list(NULL,names(runs)))
    for(i in 0:rounds) for(j in sample(seq_along(runs))) {
        gc()
        start <- proc.time()[3]
        a <- runs[[j]](con,"iid")
        elapsed <- proc.time()[3]-start
        for(k in names(ref)) stopifnot(isTRUE(all.equal(a[[k]],ref[[k]],check.attributes=FALSE,tolerance=1e-7)))
        if(i>0) t[i,j] <- elapsed*1000
    }
    print(t)
    print(apply(t,2,median))
    print(sapply(c("XtX","dbreg","duckdb"),function(x) as.character(packageVersion(x))))
}
do.call(main, as.list(as.numeric(commandArgs(TRUE))))
