library(XtX)
clock <- microbenchmark::get_nanotime
med <- function(f, r = 5L) median(replicate(r, {t <- clock(); f(); (clock()-t)/1e6}))
relative <- function(x,y) max(abs(x-y))/max(1,max(abs(y)))
set.seed(235)
options(xtx.dedup=FALSE)
spec <- list(add=list(~f+g,3,1), cross=list(~f*g,4,1), numeric=list(~f+g+x+z,5,3),
             slopes=list(~(f+g)*x,6,2))
cat('design,n,p,limit,m,threads,rhs,policy,route,plan_ms,build_ms,mult_ms,retained_bytes,relerr\n')
for (n in c(12000L,120000L)) for (id in names(spec)) {
    s <- spec[[id]]
    B <- floor(n*(2*s[[2]]-2)/(2*s[[2]]+s[[3]]^2))
    for(m in c(floor(n/32),B-1,B,B+1,floor(n*.92))) {
        a <- sample(rep(seq_len(m)-1L,length.out=n))
        L <- ceiling(sqrt(m))
        d <- data.frame(f=factor(a%%L),g=factor(a%/%L),x=rnorm(n),z=rnorm(n))
        D <- design_matrix(s[[1]],d)
        J <- XtX:::as_jac(D)
        p <- ncol(D)
        w <- runif(n,.5,1.5)
        b <- matrix(rnorm(4*p),p)
        stopifnot(XtX:::xtx_struct_ok(D,sums=TRUE))
        XtX:::design_finite(D)
        for (T in 1:2) {
            options(xtx.threads=T)
            truth <- .Call(XtX:::C_xtx_jac_gram_mult,J,w,b,T)
            diag0 <- gram_diagonal(D,w)
            for (policy in sample(c('auto','Rows','Cells','Pairs'))) {
                Sys.setenv(STUDY_ROUTE=policy)
                moments <- if(policy=='Rows') 0L else 2L
                plan <- function() .Call(XtX:::C_xtx_gop_plan,D,p,moments)
                P <- plan()
                route <- c('Rows','Cells','Pairs')[P[1]+1]
                if(policy=='Pairs' && route!='Pairs') next
                if(policy=='auto') stopifnot((m<=B)==(route=='Cells'))
                if(policy=='Cells') stopifnot(route=='Cells',P[2]==m,P[5]==s[[3]],P[6]==s[[2]])
                tp <- med(plan)
                D$cache[[paste0("gram_plan",moments)]] <- P
                build <- function() XtX:::xtx_gram_build(D,w,0,FALSE,NULL,moments)
                A <- build()
                stopifnot(identical(A$plan,P),relative(A$diagonal,diag0)<1e-9)
                tb <- med(build)
                for (r in c(1L,4L)) {
                    v <- b[,seq_len(r),drop=FALSE]
                    mult <- if(route=='Rows') function() .Call(XtX:::C_xtx_jac_gram_mult,J,w,v,T) else
                        function() .Call(XtX:::C_xtx_gop_apply,P,A$numbers,v,FALSE)
                    err <- relative(mult(),truth[,seq_len(r),drop=FALSE])
                    stopifnot(err<1e-9)
                    tm <- med(mult)
                    cat(id,n,p,B,m,T,r,policy,route,tp,tb,tm,4*length(P)+8*length(A$numbers),err,sep=',')
                    cat('\n')
                }
            }
        }
    }
}
