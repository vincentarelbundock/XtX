source("cases.R")
source("bridge.R")
set.seed(7092)
record <- function(...) info <<- list(...)
timed <- function(kind,T,label,f) {
    options(xtx.threads=T)
    modes <- list(NULL,bridge(layout=2L))
    options(xtx.query.study=NULL)
    ref <- f()
    options(xtx.query.study=modes[[2]])
    info <<- NULL
    val <- f()
    stopifnot(!is.null(info),isTRUE(all.equal(ref,val,tolerance=1e-9)))
    times <- matrix(0,5,2)
    for (j in 1:5) for(i in sample(1:2)) {
        options(xtx.query.study=modes[[i]])
        t <- clock()
        z <- f()
        times[j,i] <- (clock()-t)*1e-6
    }
    bytes <- vapply(modes,function(m) {
        options(xtx.query.study=m)
        path <- tempfile()
        Rprofmem(path)
        z <- f()
        Rprofmem(NULL)
        lines <- readLines(path)
        unlink(path)
        sum(as.numeric(sub(" .*","",grep("^[0-9]",lines,value=TRUE))))
    },0.0)
    cat(paste(c(kind,T,label,unlist(info),apply(times,2,median),bytes),collapse=","),"\n",sep="")
    options(xtx.query.study=NULL)
}
cat("kind,threads,test,steps,live,nodes,actual,stock,shared,stock_bytes,shared_bytes\n")
for (kind in c("numeric","mixed","interaction","indicator","integer")) {
    e <- make_env(kind,200003L,if(kind %in% c("numeric","integer")) 24L else 512L)
    assigned <- eval(quote(function() design_fuse({
        fit <- D %*% b
        err <- y - fit
        list(fit,crossprod(D,w*err),sum(err*err),gram_diagonal(D,weights=w))
    })),e)
    for(T in c(1L,4L)) {
        timed(kind,T,"written_out",make_call(queries$residual,e,TRUE))
        timed(kind,T,"assigned",assigned)
        timed(kind,T,"summary",make_call(queries$summary,e,TRUE))
        timed(kind,T,"many_scores",make_call(alist(crossprod(D,y),crossprod(D,z),crossprod(D,w),crossprod(D,h)),e,TRUE))
    }
}
