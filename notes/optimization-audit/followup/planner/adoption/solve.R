library(XtX)
clock <- microbenchmark::get_nanotime
options(xtx.dedup=FALSE)
# Include the cost of a weaker preconditioner if the representation changes.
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
cat('design,n,p,workers,route,steps,relative_residual,median_ms\n')
for(id in c('add','slopes','four','cross','correlated')) {
    n <- 36000L
    set.seed(112)
    d <- data.frame(a=factor(sample.int(157,n,TRUE)),b=factor(sample.int(109,n,TRUE)),x=rnorm(n))
    if(id=='four') d <- as.data.frame(lapply(c(8,9,10,11),function(L) factor(sample.int(L,n,TRUE))))
    if(id=='correlated') d$b <- factor(ifelse(runif(n)<.85,as.integer(d$a),sample.int(109,n,TRUE)))
    D <- design_matrix(switch(id,add=~a+b,slopes=~a*x+b,four=~.,cross=~a*b,correlated=~a+b),d)
    p <- ncol(D)
    b <- rnorm(p)
    w <- runif(n,.1,2)
    for(T in c(1L,4L)) {
        options(xtx.threads=T)
        times <- numeric(5L)
        for (i in seq_along(times)) {
            D$cache$gram_plan2 <- NULL
            start <- clock()
            A <- gram_operator(D,w,ridge=1)
            res <- solve_cg(A,b)
            times[i] <- (clock()-start)/1e6
        }
        route <- if(!A$compact) 'Rows' else if(is.null(A$cells)) 'Pairs' else 'Cells'
        cat(paste(c(id,n,p,T,route,res,median(times)),collapse=','),'\n',sep='')
    }
}
