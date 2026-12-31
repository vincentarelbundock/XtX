# One CPU, one BLAS thread. Run the earlier build first to write references.
library(XtX)
clock <- microbenchmark::get_nanotime
args <- commandArgs(TRUE)
path <- args[1]
options(xtx.dedup=TRUE, xtx.threads=1L)
set.seed(422)
run <- function(kind, f) {
    ref <- file.path(path, paste(kind,n,k,"rds",sep="."))
    val <- f()
    if (file.exists(ref)) stopifnot(identical(val,readRDS(ref)))
    else saveRDS(val,ref,compress=FALSE)
    times <- replicate(5, {
        t <- clock()
        f()
        (clock()-t)/1e6
    })
    cat(kind,n,k,median(times),min(times),max(times),sep=",")
    cat("\n")
}
cat("operation,n,levels,median_ms,min_ms,max_ms\n")
for (n in c(20000L,400000L)) for (k in c(8L,128L,1024L)) {
    d <- data.frame(a=factor(sample.int(k,n,TRUE)), b=factor(sample.int(k,n,TRUE)))
    A <- design_matrix(~a,d)
    B <- design_matrix(~a,data.frame(a=d$b))
    AB <- XtX:::as_jac(design_matrix(~a+b,d))
    run("build", function() .Call(XtX:::C_xtx_row_groups,AB))
    JA <- XtX:::as_jac(A)
    JB <- XtX:::as_jac(B)
    invisible(XtX:::xtx_dedup_groups(JA))
    invisible(XtX:::xtx_dedup_groups(JB))
    J <- A-B
    group <- as.integer(d$b)
    run("refine", function() XtX:::xtx_dedup_groups(JA,group))
    run("combine", function() XtX:::xtx_groups_from_designs(J))
    rows <- sample.int(n,n,TRUE)
    out <- list(cache=new.env(parent=emptyenv()))
    run("subset", function() {XtX:::xtx_carry_groups(A,out,rows);out$cache$groups})
    if (k < 1024L) {
        w <- matrix(rnorm(n),n)
        run("grouped_xty",function() XtX:::xtx_crossprod_kernel(JA,w,group,k))
    }
}
