library(XtX)
args <- commandArgs(TRUE)
root <- args[1]
build <- args[2]
workers <- as.integer(args[3])
stopifnot(startsWith(find.package("XtX"),file.path(root,build)))
options(xtx.threads=workers)
dyn.load(file.path(root,"rss.so"))
clock <- microbenchmark::get_nanotime
cases <- c(
    outside="crossprod(D,y),D%*%b",
    outside_diag="gram_diagonal(D,weights=w)",
    unsupported="max(D%*%b),min(D%*%c2),max(abs(y-D%*%b))",
    matrix_rhs="crossprod(D,Y),crossprod(D,Z)",
    partial="crossprod(D,y),crossprod(D,Y),colSums(D),gram_diagonal(D,weights=w)",
    gram_pair="crossprod(D),crossprod(D,y)",
    weighted_pair="crossprod(D,weights=w),crossprod(D,w*y)",
    quadratic="D%*%b,quadratic_diagonal(D,V),crossprod(D,y)",
    groups="design_statistic(D,'sum',by=g),design_statistic(D,'mean',by=g)",
    factor="crossprod(F,y),crossprod(F,z),gram_diagonal(F,weights=w),colSums(F)",
    factor_pair="crossprod(F),crossprod(F,y)",
    factor_groups="design_statistic(F,'sum',by=g),crossprod(F,y)",
    designs="crossprod(D,y),crossprod(E,z),D%*%b,E%*%c2",
    coefficients="D%*%b,D%*%c2,crossprod(D,y),colSums(D)",
    keep="e,crossprod(D,w*e),sum(e*e),colSums(D)",
    row_program="crossprod(D,w*e),sum(e*e)",
    nan_tail="crossprod(D,bad),colSums(D),gram_diagonal(D,weights=w)",
    extreme_tail="crossprod(D,big),colSums(D),gram_diagonal(D,weights=w)",
    numeric="crossprod(N,y),crossprod(N,z),colSums(N),gram_diagonal(N,weights=w)",
    integer="crossprod(I,y),crossprod(I,z),colSums(I),gram_diagonal(I,weights=w)",
    panel="crossprod(D,y),crossprod(D,z),colSums(D),gram_diagonal(D,weights=w)",
    full_and_diag="A,diag(A)",
    diag="diag(crossprod(D)),crossprod(D,y)",
    complex=paste(sprintf("max((D%%*%%b)+%d)",1:80),collapse=","),
    many_rhs=paste(sprintf("crossprod(D,y+%d)",1:48),collapse=","),
    many_partial=paste(c("crossprod(D,Y)",sprintf("crossprod(D,y+%d)",1:48)),collapse=",")
)
setup <- function(n,p) {
    set.seed(121)
    a <- matrix(rnorm(n*p),n)
    D <- design_matrix(a)
    E <- design_matrix(a[,p:1])
    y <- rnorm(n); z <- rnorm(n); w <- rnorm(n)
    b <- rnorm(p); c2 <- rnorm(p)
    g <- rep_len(1:37,n)
    bad <- big <- y; bad[n] <- NaN; big[n] <- 1e135
    Y <- matrix(rnorm(n*5),n); Z <- matrix(rnorm(n*5),n); V <- diag(p)
    F <- design_matrix(~ f*x+h*i+flag,data.frame(f=factor(g),h=factor(rep_len(1:11,n)),x=y,
                            i=sample(0:9,n,TRUE),flag=rep_len(c(TRUE,FALSE),n)))
    N <- design_matrix(~ 0 + .,as.data.frame(a))
    I <- design_matrix(~ 0 + .,as.data.frame(matrix(sample(0:7,n*p,TRUE),n)))
    environment()
}
make <- function(key,env) {
    stmt <- paste0("list(",cases[[key]],")")
    prefix <- if (key %in% c("keep","row_program")) "e <- y-D%*%b;" else if(key=="full_and_diag") "A <- crossprod(D);" else ""
    if (!startsWith(key,"outside")) stmt <- paste0("design_fuse({",prefix,stmt,"})")
    eval(parse(text=paste("function()",stmt)),env)
}
instrument <- function(f) {
    pt <- rt <- passes <- 0
    steps <- NULL
    ns <- asNamespace("XtX")
    plan <- ns$xtx_plan_steps
    record <- ns$xtx_graph_add
    assignInNamespace("xtx_plan_steps",function(...) {
        t <- clock()
        ans <- plan(...)
        pt <<- pt + clock()-t
        passes <<- passes+1
        steps <<- c(steps,names(ans$steps))
        ans
    },ns)
    assignInNamespace("xtx_graph_add",function(...) {
        t <- clock()
        ans <- record(...)
        rt <<- rt + clock()-t
        ans
    },ns)
    on.exit({
        assignInNamespace("xtx_plan_steps",plan,ns)
        assignInNamespace("xtx_graph_add",record,ns)
    })
    a <- replicate(5,{
        pt <<- rt <<- passes <<- 0
        steps <<- NULL
        f()
        c(pt,rt)/1e3
    })
    list(plan_us=median(a[1,]),record_us=median(a[2,]),passes=passes,steps=paste(unique(steps),collapse="+"))
}
measure <- function(f) {
    f()
    start <- clock();f()
    reps <- max(1,min(10,floor(1500000/max(1,clock()-start))))
    # Normalize the heap after the preceding case. Release idle pages
    # before the warm-up, never during a timed batch.
    if (nzchar(Sys.getenv("RESET_HEAP"))) {
        gc()
        .C("reset_heap")
        f()
    }
    times <- replicate(7,{
        t <- clock()
        for(j in seq_len(reps)) f()
        (clock()-t)/reps/1e6
    })
    gc()
    .C("begin_rss")
    ans <- f()
    rss <- .C("end_rss",double(2))[[1L]]
    check <- paste(vapply(ans,function(v) {
        v <- as.matrix(v)
        sprintf("%.8g/%d/%d",sum(v,na.rm=TRUE),sum(is.na(v)),length(v))
    },""),collapse=":")
    prof <- instrument(f)
    data.frame(ms=median(times),plan_us=prof$plan_us,record_us=prof$record_us,
               peak_mb=rss[1],rise_mb=rss[2],passes=prof$passes,steps=prof$steps,check)
}
run <- function() {
    first <- TRUE
    for(n in c(503,100003,30003)) {
        if(nzchar(Sys.getenv("SHAPE")) && n!=as.integer(Sys.getenv("SHAPE"))) next
        p <- switch(as.character(n),"503"=8,"100003"=16,"30003"=64)
        env <- setup(n,p)
        for(key in names(cases)) {
            if(nzchar(Sys.getenv("ONLY")) && !key %in% strsplit(Sys.getenv("ONLY"),",")[[1L]]) next
            if(n==100003 && key %in% c("complex","many_rhs","many_partial")) next
            row <- data.frame(host="r",build,threads=workers,n,p,case=key,measure(make(key,env)))
            write.table(row,args[4],row.names=FALSE,col.names=first,append=!first,sep=",")
            first <- FALSE
        }
        rm(env)
        gc()
    }
}
if (sys.nframe() == 0L) run()
