library(XtX)
clock <- microbenchmark::get_nanotime
set.seed(178)
n <- 300000L
d <- data.frame(f=factor(sample.int(127,n,TRUE)), a=factor(sample.int(7,n,TRUE)),
                x=rnorm(n), y=sample.int(120L,n,TRUE), b=sample(c(TRUE,FALSE),n,TRUE))
g <- 76800L
codes <- list(sample(rep(seq_len(g),length.out=n)))
w <- runif(n,.5,1.5)
for (shape in c("mixed","numeric","treatment","sparse","dense")) {
    D <- switch(shape, mixed=design_matrix(~x*y*b*a,d),numeric=design_matrix(~x*y,d),
                treatment=design_matrix(~f,d),
                sparse=design_matrix(~f,d,contrasts.arg=list(f=diag(127)[,1:61])),
                dense=design_matrix(~f,d,contrasts.arg=list(f=matrix(rnorm(127*61),127))))
    M <- .Call(XtX:::C_xtx_fe_struct_gsum,D,w,codes,g,1L)[[1]]
    run <- function() .Call(XtX:::C_xtx_contract_gsum,D,M)
    invisible(run())
    times <- replicate(5,{
        gc(FALSE)
        t0 <- clock()
        run()
        (clock()-t0)/1e6
    })
    cat(commandArgs(TRUE)[1],shape,median(times),sep=",")
    cat("\n")
}
