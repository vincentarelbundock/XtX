source("cases.R")
test <- function(env,roots,what,T,reps) {
    options(xtx.threads=T)
    stock <- make_call(roots,env,TRUE)
    separate <- make_call(roots,env,FALSE)
    pl <- compile_stage(roots)
    single <- lapply(roots,function(r) compile_stage(list(r)))
    light <- !vapply(roots,function(x) identical(x[[1]],quote(quadratic_diagonal)) ||
                     (identical(x[[1]],quote(crossprod)) && (length(x)==2L || !is.null(x$weights))),TRUE)
    methods <- list(separate=separate,stock=stock,
        rescans=function() lapply(single,function(s)run_stage(s,env,T)[[1L]]),
        row=function() run_stage(pl,env,T,FALSE),
        panel=function() run_stage(pl,env,T),
        cold=function() run_stage(compile_stage(roots),env,T))
    if(any(!light)) {
        heavy <- make_call(roots[!light],env,FALSE)
        sub <- compile_stage(roots[light])
        methods$split <- function() {
            ans <- vector("list",length(roots))
            ans[!light] <- heavy()
            ans[light] <- run_stage(sub,env,T)
            ans
        }
    }
    reference <- separate()
    group <- vapply(roots,function(x) identical(x[[1]],quote(design_statistic)),TRUE)
    error <- function(v,nm) {
        stopifnot(length(v)==length(reference))
        max(vapply(seq_along(roots),function(i) {
            ref <- reference[[i]]
            if(group[i] && !nm %in% c("stock","separate")) ref <- t(ref)
            stopifnot(length(v[[i]])==length(ref))
            max(abs(as.double(v[[i]])-as.double(ref)))/max(1,max(abs(ref)))
        },0.0))
    }
    err <- max(vapply(names(methods),function(nm)error(methods[[nm]](),nm),0.0))
    if(!is.finite(err) || err>1e-9) stop(what, " error ",err)
    actual <- attr(methods$panel(),"workers")
    times <- matrix(NA_real_,reps,7)
    for(rep in seq_len(reps)) for(j in sample(seq_along(methods))) {
        fun <- methods[[j]]
        t0 <- clock()
        val <- fun()
        times[rep,j] <- (clock()-t0)*1e-6
    }
    cat(paste(c(env$kind,env$n,ncol(env$D),what,T,actual,ncol(pl$ops),err,apply(times,2,median)),collapse=","),"\n",sep="")
}
set.seed(209)
small <- "quick" %in% commandArgs(TRUE)
cat("kind,n,p,query,requested,workers,nodes,error,separate,stock,rescans,row,panel,cold,split\n")
for (kind in c("mixed","indicator","interaction","integer","numeric")) {
    for (v in if(small) list(c(1031,6)) else list(c(2049,8),c(65537,8),c(65537,48),c(300001,12))) {
        env <- make_env(kind,v[1],v[2])
        for (T in c(1L,4L)) for (what in names(queries)) test(env,queries[[what]],what,T,if(small) 1 else 5)
    }
}
