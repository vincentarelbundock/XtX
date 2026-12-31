library(XtX)
stopifnot(dirname(find.package("XtX")) == normalizePath("lib"))
set.seed(144)
cat("rows,p,widths,squares,workers,weighted,aug_ms,sep_ms,direct_ms\n")
n <- 20003L
X <- design_matrix(~x*f, data.frame(x=rnorm(n), f=factor(seq_len(n)%%16)))
for (q in list(32L, c(1L,31L), c(16L,16L), rep(4L,8L), 64L)) {
    ys <- lapply(q, function(k) matrix(rnorm(n*k),n))
    signed <- runif(n,-0.5,1)
    for (t in c(1L,4L)) for (weighted in c(FALSE,TRUE)) {
        options(xtx.threads=t)
        w <- if (weighted) signed
        objects <- c(list(X,w),ys)
        get <- function(i) objects[[i]]
        ids <- c(20L,1L,if (weighted) 2L else NA_integer_,as.vector(rbind(30L+seq_along(q),2L+seq_along(q),0L)))
        for (k in unique(c(1L,length(q)))) {
            full <- c(ids,as.vector(rbind(40L+seq_len(k),2L+seq_len(k),1L)))
            aug <- function() XtX:::xtx_step_gram(full,get)[[2]]
            direct <- function() XtX:::xtx_step_gram(full,get,TRUE)[[2]]
            sep <- function() {
                a <- XtX:::xtx_step_gram(ids,get)[[2]]
                c(a,lapply(ys[seq_len(k)],function(y) if (weighted) crossprod(y,w*y) else crossprod(y)))
            }
            stopifnot(isTRUE(all.equal(aug(),direct(),tolerance=1e-9)),
                      isTRUE(all.equal(aug(),sep(),tolerance=1e-9)))
            measure <- function(fun) {
                t0 <- proc.time()[3]
                for(i in 1:6) fun()
                1000*(proc.time()[3]-t0)/6
            }
            vals <- matrix(0,3,9)
            for (i in 1:9) for (j in sample(3L))
                vals[j,i] <- measure(list(aug,sep,direct)[[j]])
            cat(paste(c(n,ncol(X),paste(q,collapse="+"),k,t,as.integer(weighted),
                        round(apply(vals,1,median),4)),collapse=","),"\n",sep="")
        }
    }
}
