source("cases.R")
source("bridge.R")
record <- function(...) info <<- list(...)
modes <- list(stock=NULL,panel=bridge(),split=bridge(TRUE),native=bridge(layout=2L))
trial <- function(env,what,T,reps) {
    options(xtx.threads=T,xtx.query.study=NULL)
    q <- queries[[what]]
    f <- make_call(q,env,TRUE)
    ref <- f()
    validate <- function(mode) {
        options(xtx.query.study=mode)
        info <<- NULL
        v <- f()
        stopifnot(!is.null(info))
        eq <- all.equal(ref,v,tolerance=1e-9)
        if(!isTRUE(eq)) stop(what,": ",paste(eq,collapse=", "))
        info
    }
    a <- validate(modes$panel)
    b <- validate(modes$split)
    validate(modes$native)
    times <- matrix(0,reps,4)
    for (j in seq_len(reps)) for (i in sample.int(4)) {
        options(xtx.query.study=modes[[i]])
        start <- clock()
        value <- f()
        times[j,i] <- (clock()-start)*1e-6
    }
    options(xtx.query.study=NULL)
    cat(paste(c(env$kind,env$n,ncol(env$D),what,T,unlist(a),b[[3]],apply(times,2,median)),collapse=","),"\n",sep="")
}
