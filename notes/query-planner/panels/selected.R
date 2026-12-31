library(XtX)
dyn.load(file.path(Sys.getenv("SCRATCH"),"rss.so"))
Sys.setenv(OMP_NUM_THREADS=2)
clock <- microbenchmark::get_nanotime
set.seed(864)
cat("n,k,sources,workers,weighted,mode,wall_ms,peak_MiB,delta_MiB,max_diff,same\n")
for(n in c(8L,32L))for(p in c(8L,65537L)){
    M<-matrix(rnorm(n*p),n)
    D<-design_matrix(~0+M,data.frame(M=I(M)))
    J<-XtX:::as_jac(D)
    for(k in c(4095L,32767L,65534L,65535L,65536L,65537L)){
        left<-rep_len(seq_len(p),k)
        for(t in c(1L,2L))for(w in if(n==8L && k %in% 65535:65536)list(NULL,rnorm(n)) else list(NULL)){
            run<-function().Call(XtX:::C_xtx_jac_gram_sel,J,NULL,left,1L,w,NULL,NULL,1L,t)
            expected<-drop(crossprod(M,if(is.null(w))M[,1L] else w*M[,1L]))[left]
            Sys.setenv(SELECT_MODE=0L)
            first<-run()
            Sys.setenv(SELECT_LOG=1L)
            stats<-list()
            for(mode in 0:2){
                Sys.setenv(SELECT_MODE=mode)
                .C("begin_rss")
                z<-run()
                mem<-.C("end_rss",double(2))[[1L]]
                stopifnot(isTRUE(all.equal(drop(z),expected,tolerance=1e-10)))
                stats[[mode+1L]]<-list(z=z,mem=mem)
            }
            Sys.unsetenv("SELECT_LOG")
            times<-matrix(0,5L,3L)
            for(r in 1:5)for(mode in sample(0:2)){
                Sys.setenv(SELECT_MODE=mode)
                start<-clock()
                z<-run()
                times[r,mode+1L]<-(clock()-start)/1e6
                stopifnot(identical(z,stats[[mode+1L]]$z))
            }
            for(mode in 0:2){
                s<-stats[[mode+1L]]
                cat(n,k,p,t,as.integer(!is.null(w)),mode,round(median(times[,mode+1L]),4),
                    round(s$mem,3),max(abs(s$z-first)),as.integer(identical(s$z,first)),sep=",")
                cat("\n")
            }
        }
    }
}
