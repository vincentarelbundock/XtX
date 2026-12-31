library(XtX)
build <- function(kind,n) {
    set.seed(713)
    fac <- function(k) factor(sample(rep_len(seq_len(k),n)))
    if (kind %in% c("dense","wide")) {
        p <- if(kind=="dense") 128L else 512L
        d <- design_matrix(matrix(rnorm(n*p),n,p,dimnames=list(NULL,paste0("x",seq_len(p)))))
    } else if(kind %in% c("tiny","slope")) {
        d <- design_matrix(~x*f,data.frame(x=rnorm(n),f=fac(if(kind=="tiny") 4L else 32L)))
    } else if(kind=="numeric") {
        df <- data.frame(replicate(5,rnorm(n)),replicate(5,sample(0:7,n,TRUE)),replicate(5,runif(n)>.25))
        d <- design_matrix(~.,df)
    } else if(kind=="crossed") {
        d <- design_matrix(~x*f*g,data.frame(x=rnorm(n),f=fac(8),g=fac(8)))
    } else if(kind=="factors") {
        d <- design_matrix(~.,data.frame(replicate(8,fac(32),simplify=FALSE)))
    } else if(kind=="hybrid") {
        d <- design_matrix(~.,data.frame(replicate(32,rnorm(n)),f=fac(32)))
    } else stop(kind)
    p <- ncol(d)
    x <- as.matrix(d)
    w <- runif(n,-1,1)
    ref <- crossprod(x)
    ref_w <- crossprod(x,w*x)
    k <- seq.int(3L,min(p-1L,10L))
    near <- cbind(k,k+1L)
    ij <- matrix(sample.int(p,8L*p,TRUE),ncol=2L)
    ij[1:4,] <- matrix(c(2L,3L,1L,1L,3L,2L,1L,1L),4L)
    ji <- ij[,2:1]
    axes <- c(2L,3L,2L)
    invalid <- rbind(c(1L,1L),c(p+1L,2L))
    choose <- function(g) switch(mode,
        full=g, diag=diag(g), near=g[near], random=g[ij],
        diag_near=list(diag(g),g[near]), diag_random=,weighted=list(diag(g),g[ij]),
        overlap=list(diag(g),g[ij],t(g)[ji],g[,axes],g[axes,]),
        full_live=list(g,diag(g),g[ij]), invalid=list(diag(g),g[invalid]), stop(mode))
    plan <- function(z) {
        q <- XtX:::xtx_plan_request(XtX:::xtx_graph_context$current,z)
        paste(names(q$steps),collapse="+")
    }
    mode <- NULL
    run <- function() design_fuse({
        g <- if(mode=="weighted") crossprod(d,weights=w) else crossprod(d)
        choose(g)
    })
    prepare <- function(which,workers) {
        options(xtx.threads=workers)
        mode <<- which
        route <- design_fuse({
            g <- if(mode=="weighted") crossprod(d,weights=w) else crossprod(d)
            plan(choose(g))
        })
        if(mode=="invalid") {
            check <- function() {
                failed <- tryCatch({ run(); FALSE },error=function(e) grepl("subscript out of bounds",conditionMessage(e)))
                stopifnot(failed)
            }
            check()
            return(list(run=check,route=route))
        }
        want <- choose(if(mode=="weighted") ref_w else ref)
        got <- run()
        if(!is.list(want)) { want <- list(want); got <- list(got) }
        stopifnot(length(want)==length(got))
        for(j in seq_along(want)) {
            v <- want[[j]]
            a <- got[[j]]
            stopifnot(identical(dim(v),dim(a)),identical(names(v),names(a)),
                      identical(dimnames(v),dimnames(a)),all(abs(v-a)<=2e-9+1e-10*abs(v)))
        }
        run()
        list(run=run,route=route)
    }
    list(p=p,prepare=prepare)
}
if (nzchar(Sys.getenv("RSS"))) dyn.load(Sys.getenv("RSS"))
input <- file("stdin","r")
repeat {
    cmd <- readLines(input,n=1L)
    if (!length(cmd)) break
    a <- strsplit(cmd," ")[[1L]]
    if (a[1]=="build") {
        model <- build(a[2],as.integer(a[3]))
        cat(model$p,"\n")
    } else if (a[1]=="case") {
        trial <- model$prepare(a[2],as.integer(a[3]))
        run <- trial$run
        cat(trial$route,"\n")
    } else if (a[1]=="memory") {
        gc()
        invisible(.C("begin_rss"))
        result <- run()
        cat(.C("end_rss",double(2))[[1]],"\n")
        rm(result)
    } else {
        k <- as.integer(a[1])
        start <- as.numeric(Sys.time())
        for(i in seq_len(k)) run()
        cat((as.numeric(Sys.time())-start)*1000/k,0,"\n")
    }
    flush(stdout())
}
