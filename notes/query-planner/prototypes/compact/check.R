label <- commandArgs(TRUE)[1]
library(XtX,lib.loc=label)
options(xtx.dedup=FALSE)
set.seed(7432)
cat("build,design,n,p,workers,table_ms,rows_ms,largest_alloc_bytes,total_alloc_bytes\n")
for (kind in c("slope","nested","overlap","unshared","densecontrast")) {
    for (n in if (kind == "slope") c(4096L,70003L,400000L) else 70003L) {
        L <- if(kind=="slope") 512L else 16L
        df <- data.frame(x=rnorm(n),f=factor(sample(rep_len(1:L,n))),
                         g=factor(sample(rep_len(1:12,n))),h=factor(sample(rep_len(1:12,n))))
        if (kind=="densecontrast") contrasts(df$f) <- contr.sum(L)
        d <- design_matrix(switch(kind, slope=~x*f, nested=~x*f*g,
                     overlap=~f:g+g:h, unshared=~f+g+x, densecontrast=~x*f),df)
        p <- ncol(d)
        b <- rnorm(p)
        A <- matrix(rnorm(p*p),p)
        V <- A+t(A)
        J <- XtX:::as_jac(d)
        D <- XtX:::xtx_struct_single(J)$design
        for (T in c(1L,4L)) {
            q <- function(b=NULL,VV=V,cap=1e8) .Call(XtX:::C_xtx_contract_predict,D,b,VV,cap,T)
            row <- function() .Call(XtX:::C_xtx_jac_predict,J,NULL,NULL,V,NULL,T)$diag_xvxt
            if (kind=="slope") {
                cap <- 2*L*(L-1+3)+L*L
                stopifnot(is.null(q(cap=cap-1)), !is.null(q(cap=cap)))
            }
            ans <- list(q(),q(b,A))
            stopifnot(isTRUE(all.equal(row(),ans[[1]]$diag_xvxt,tolerance=1e-11)))
            fn <- paste0("answer",kind,n,"-",T,".rds")
            if(label=="lib0") saveRDS(ans,fn,compress=FALSE) else
                stopifnot(identical(ans,readRDS(fn),num.eq=FALSE))
            Rprofmem("alloc")
            invisible(q())
            Rprofmem(NULL)
            bytes <- as.numeric(sub(" .*","",grep("^[0-9]+ ",readLines("alloc"),value=TRUE)))
            measure <- function(fun) {
                k <- if(n==4096) 15L else 3L
                t <- proc.time()[3L]
                for(i in seq_len(k)) fun()
                (proc.time()[3L]-t)*1000/k
            }
            res <- replicate(7,c(measure(q),measure(row)))
            cat(label,kind,n,p,T,round(median(res[1,]),4),round(median(res[2,]),4),
                max(bytes),sum(bytes),sep=",")
            cat("\n")
        }
    }
}
