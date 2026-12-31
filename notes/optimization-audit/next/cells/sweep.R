library(XtX)
clock <- microbenchmark::get_nanotime
options(xtx.dedup=FALSE, xtx.threads=1L)
cat('id,n,factors,levels,correlated,formula,p,m,policy,route,bytes,max_relerr,plan_ms,build_ms,apply1_ms,apply4_ms\n')
sweep <- function(id,n,F,L,rho,kind) {
    set.seed(500+id)
    base <- sample.int(L,n,TRUE)
    d <- as.data.frame(lapply(seq_len(F),function(j) {
        x <- sample.int(L,n,TRUE)
        x[seq_len(floor(n*rho))] <- base[seq_len(floor(n*rho))]
        factor(x)
    }))
    names(d) <- letters[seq_len(F)]
    m <- nrow(unique(d))
    if(kind=='numeric') { d$x <- rnorm(n); d$i <- sample.int(60,n,TRUE) }
    if(kind=='slopes') d$x <- rnorm(n)
    form <- if(kind=='slopes') as.formula(paste0('~(',paste(letters[seq_len(F)],collapse='+'),')*x')) else ~.
    D <- design_matrix(form,d)
    p <- ncol(D)
    w <- lapply(1:5,function(i)runif(n,.25,1.5))
    V <- matrix(rnorm(p*4L),p)
    J <- XtX:::as_jac(D)
    truth <- lapply(w,function(u) .Call(XtX:::C_xtx_jac_gram_mult,J,u,V,1L))
    stopifnot(XtX:::xtx_struct_ok(D,sums=TRUE),XtX:::design_finite(D))
    policies <- c('one','none','maps','sums')
    getplan <- function(policy) {
        Sys.setenv(STUDY_CHARGE=policy)
        .Call(XtX:::C_xtx_gop_plan,D,p,2L)
    }
    plans <- lapply(policies,getplan)
    k <- sapply(plans,function(z)z[1])
    pt <- matrix(NA_real_,length(policies),5L)
    for(i in 1:5) for(j in sample.int(length(policies))) {
        Sys.setenv(STUDY_CHARGE=policies[j])
        t <- clock()
        P <- .Call(XtX:::C_xtx_gop_plan,D,p,2L)
        pt[j,i] <- (clock()-t)/1e6
        stopifnot(identical(P,plans[[j]]))
    }
    for(whichroute in unique(k)) {
        sel <- which(k==whichroute)
        P <- plans[[sel[1]]]
        stopifnot(all(vapply(plans[sel],identical,FALSE,P)))
        if(!P[1]) {
            stopifnot(length(sel)==4)
            for(j in sel)cat(paste(c(id,n,F,L,rho,kind,p,m,policies[j],'Rows',NA,NA,median(pt[j,]),NA,NA,NA),collapse=','),'\n',sep='')
            next
        }
        D$cache$gram_plan2 <- P
        build <- function(j) XtX:::xtx_gram_build(D,w[[j]],0,TRUE,NULL,2L)
        A <- build(1L)
        run <- function(x) .Call(XtX:::C_xtx_gop_apply,A$plan,A$numbers,x,FALSE)
        errors <- numeric(5L)
        timing <- numeric(5L)
        for(i in seq_len(5L)) {
            t <- clock()
            A <- build(i)
            timing[i] <- (clock()-t)/1e6
            errors[i] <- max(abs(run(V)-truth[[i]]))/max(1,max(abs(truth[[i]])))
            stopifnot(identical(P,A$plan),errors[i] < 1e-9)
        }
        bench <- function(x) {
            force(x)
            t <- clock()
            run(x)
            reps <- max(1L,min(100L,ceiling(5e5/(clock()-t))))
            median(replicate(5L,{
                t <- clock()
                for(j in seq_len(reps)) run(x)
                (clock()-t)/reps/1e6
            }))
        }
        one <- bench(V[,1])
        four <- bench(V)
        bytes <- 4*length(P)+8*length(A$numbers)
        for(j in sel)cat(paste(c(id,n,F,L,rho,kind,p,m,policies[j],c('Rows','Cells','Pairs')[P[1]+1],bytes,max(errors),median(pt[j,]),median(timing),one,four),collapse=','),'\n',sep='')
    }
}
id <- 0
for(n in c(12000L,120000L)) for(F in c(2L,3L,4L,6L)) {
    for(rho in c(0,.90)) for(kind in c('add','numeric','slopes')) {
        for(ratio in c(.035,.18,.65)) {
            L <- max(3,round((n*ratio)^(1/F)))
            if(rho>0 && ratio!=.65) next
            id<-id+1
            sweep(id,n,F,L,rho,kind)
        }
    }
}
for(n in c(500000L)) for(F in c(2L,4L,6L)) for(rho in c(0,.95)) {
    id <- id+1
    sweep(id,n,F,round((n*.22)^(1/F)),rho,'add')
}
