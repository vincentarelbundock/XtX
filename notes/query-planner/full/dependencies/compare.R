library(XtX)
set.seed(71)
options(xtx.dedup=FALSE, xtx.structured=TRUE)
test <- function(n, k, m, threads, mixed) {
    options(xtx.threads=threads)
    d <- as.data.frame(replicate(m, factor(sample.int(k,n,TRUE),levels=seq_len(k)),simplify=FALSE))
    names(d) <- paste0("f",seq_len(m))
    if(mixed) d$x <- rnorm(n)
    D <- design_matrix(~., d)
    s <- XtX:::xtx_struct_single(XtX:::as_jac(D))$design
    run <- function() XtX:::xtx_struct_gram(s)
    toggle <- function(flag) if(flag) Sys.setenv(MARGINAL="1") else Sys.unsetenv("MARGINAL")
    toggle(FALSE)
    ref <- run()
    toggle(TRUE)
    stopifnot(is.matrix(ref), identical(ref,run()))
    reps <- if(n <= 4096 && k<100) 20L else 2L
    batch <- function(flag) {
        toggle(flag)
        start <- Sys.time()
        for(i in seq_len(reps)) run()
        as.numeric(difftime(Sys.time(),start,units="secs"))*1000/reps
    }
    times <- replicate(9,{ o<-sample(2); vapply(o,function(i) batch(i==2),0)[order(o)] })
    data.frame(n,k,m,threads,mixed,p=ncol(D),base=median(times[1,]),derived=median(times[2,]),ratio=median(times[2,]/times[1,]))
}
grid <- expand.grid(n=c(4096,250000),k=c(8,64,384),m=c(2,5),threads=c(1,4),mixed=c(FALSE,TRUE))
grid <- subset(grid,k<384 | m==2)
write.csv(do.call(rbind,lapply(seq_len(nrow(grid)),function(i) do.call(test,as.list(grid[i,])))), "results.csv",row.names=FALSE)
