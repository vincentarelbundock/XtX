library(XtX)
set.seed(777)
trial <- function(n,p) {
    X <- matrix(rnorm(n*p),n)
    P <- design_prepare(X)
    K <- row_kernel("logit", rbinom(n, 1, .5))
    beta <- rnorm(p)/sqrt(p)
    run <- function(t) {
        options(xtx.threads = t)
        design_eval(P,beta,K)
    }
    ref <- run(1L)
    do.call(rbind,lapply(c(1L,2L,4L),function(t) {
        a <- run(t)
        data.frame(n,p,threads=t,identical=identical(a,ref),
                   value=abs(a$value-ref$value),
                   gradient=max(abs(a$gradient-ref$gradient)),
                   info=max(abs(a$info-ref$info)))
    }))
}
z <- rbind(trial(100000L,30L),trial(50000L,128L),trial(8192L,512L),trial(1024L,2048L))
print(z)
write.csv(z,"native.csv",row.names=FALSE)
