library(XtX)
options(xtx.dedup = FALSE, xtx.threads = 1L)
clock <- microbenchmark::get_nanotime
before <- getDLLRegisteredRoutines(dyn.load(commandArgs(TRUE)[1L]))$.Call$xtx_gop_build
after <- XtX:::C_xtx_gop_build
stopifnot(before$dll[["path"]] != after$dll[["path"]])
cat("n,factors,levels,kind,p,route,old_ms,new_ms,speedup\n")
for (n in c(12003L,120000L,500001L)) for (nf in c(2,4,8)) {
    for (lev in switch(as.character(nf),'2'=c(64,175),'4'=c(12,52),'8'=c(8,47))) {
        for (kind in c("add","mixed","slope")) {
            set.seed(222)
            d <- as.data.frame(lapply(seq_len(nf),function(i) factor(sample.int(lev,n,TRUE))))
            names(d) <- letters[seq_len(nf)]
            if (kind != "add") d$x <- rnorm(n)
            if (kind == "mixed") {
                d$i <- sample.int(80,n,TRUE)
                d$flag <- runif(n) < .35
            }
            form <- if (kind=="slope") as.formula(paste0("~(", paste(names(d)[1:nf], collapse="+"), ")*x")) else ~.
            D <- design_matrix(form,d)
            P <- XtX:::xtx_gram_plan(D,2L)
            if (P[1] != 2L) next
            penalty <- rep(.01,ncol(D))
            build <- function(ptr,w) .Call(ptr,P,D,0L,w,penalty,NULL,NULL)
            W <- list(NULL,runif(n),rnorm(n),numeric(n))
            for (w in W) {
                x <- build(before,w)
                y <- build(after,w)
                stopifnot(!is.null(x),identical(x,y))
            }
            times <- matrix(0,2,10)
            for (i in 1:10) for (j in if (i%%2) 1:2 else 2:1) {
                ptr <- if(j==1) before else after
                w <- W[[2+i%%2]]
                start <- clock()
                a <- build(ptr,w)
                times[j,i] <- (clock()-start)/1e6
            }
            cat(n,nf,lev,kind,ncol(D),P[1],median(times[1,]),median(times[2,]),
                median(times[1,]/times[2,]),sep=",")
            cat("\n")
        }
    }
}
