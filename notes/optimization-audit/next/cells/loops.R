library(XtX)
clock <- microbenchmark::get_nanotime
options(xtx.dedup=FALSE,xtx.threads=1L)
# Same solver and tolerance as the adoption checks.
solve_cg <- function(A,b) {
    r <- b
    x <- numeric(length(b))
    norm <- function(x) sqrt(sum(x*x))
    for (step in 1:500) {
        z <- A$precondition(r)
        a <- sum(r*z)
        stopifnot(a>0)
        p <- if(step==1) z else z+(a/last)*p
        y <- A$mult(p)
        alpha <- a/sum(p*y)
        x <- x+alpha*p
        r <- r-alpha*y
        last <- a
        if(norm(r)<=1e-8*norm(b)) break
    }
    err <- norm(A$mult(x)-b)/norm(b)
    stopifnot(err < 1e-7)
    c(step,err)
}
cat('id,n,factors,levels,correlated,formula,task,policy,route,iters,residual,ms\n')
for (id in c(49,50,55,70,79,82,88,98,100,102)) {
    case <- subset(read.csv(commandArgs(TRUE)[1]),policy=='one' & id==get('id',envir=.GlobalEnv))
    stopifnot(nrow(case)==1)
    n<-case$n; L<-case$levels; rho<-case$correlated; F<-case$factors; kind<-case$formula
    set.seed(500+id)
    base <- sample.int(L,n,TRUE)
    d <- as.data.frame(lapply(seq_len(F),function(j) {
        x <- sample.int(L,n,TRUE)
        x[seq_len(floor(n*rho))] <- base[seq_len(floor(n*rho))]
        factor(x)
    }))
    names(d) <- letters[seq_len(F)]
    stopifnot(nrow(unique(d))==case$m)
    if(kind=='numeric') { d$x <- rnorm(n); d$i <- sample.int(60,n,TRUE) }
    if(kind=='slopes') d$x <- rnorm(n)
    form <- if(kind=='slopes') as.formula(paste0('~(',paste(letters[seq_len(F)],collapse='+'),')*x')) else ~.
    D <- design_matrix(form,d)
    b <- rnorm(ncol(D))
    w <- lapply(1:10,function(i)runif(n,.25,1.5))
    stopifnot(XtX:::xtx_struct_ok(D,sums=TRUE),XtX:::design_finite(D))
    J <- XtX:::as_jac(D)
    truth <- lapply(w,function(u) .Call(XtX:::C_xtx_jac_gram_mult,J,u,b,1L)+b)
    for(task in c('CG','reweight','repeat')) {
        rounds <- list(one=numeric(),none=numeric())
        for(i in seq_len(5L)) for(policy in sample(c('one','none'))) {
            Sys.setenv(STUDY_CHARGE=policy)
            D$cache$gram_plan2 <- NULL
            start <- clock()
            for(k in seq_len(if(task=='reweight') 10 else 1)) {
                A <- XtX:::xtx_gram_build(D,w[[k]],1,TRUE,NULL,2L)
                stopifnot(A$compact)
                if(task=='CG') {
                    op <- list(mult=function(v) .Call(XtX:::C_xtx_gop_apply,A$plan,A$numbers,v,FALSE),
                               precondition=function(v) .Call(XtX:::C_xtx_gop_apply,A$plan,A$numbers,v,TRUE))
                    res <- solve_cg(op,b)
                } else {
                    reps <- if(task=='repeat') 100 else 1
                    for(j in seq_len(reps)) y <- .Call(XtX:::C_xtx_gop_apply,A$plan,A$numbers,b,FALSE)
                }
            }
            ms <- (clock()-start)/1e6
            if(task!='CG') {
                res <- c(reps,max(abs(y-truth[[k]]))/max(1,max(abs(truth[[k]]))))
                stopifnot(res[2]<1e-9)
            }
            rounds[[policy]][i]<-ms
            if(i==5L)cat(paste(c(id,n,F,L,rho,kind,task,policy,if(is.null(A$cells))'Pairs' else 'Cells',res,median(rounds[[policy]])),collapse=','),'\n',sep='')
        }
    }
}
