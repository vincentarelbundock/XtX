library(XtX)
set.seed(7141)
options(xtx.structured=TRUE,xtx.dedup="auto")
draw <- function(k,n,p){
    fac <- function(m) factor(sample(rep_len(seq_len(m),n)))
    d <- data.frame(x=rnorm(n),u=sample(-3:3,n,TRUE),b=runif(n)>.5)
    if(k=="slope"){
        d$f=fac(p/2)
        f=~x*f
    }else if(k=="cross"){
        d$f=fac(8)
        d$g=fac(p/8)
        f=~f*g
    }else if(k %in% c("independent","repeat")){
        d$f=fac(p%/%2)
        d$g=fac(p-p%/%2+1)
        if(k=="repeat"){
            y=as.integer(d$f)
            y[seq_len(nlevels(d$g))]=seq_len(nlevels(d$g))
            d$g=factor(y)
        }
        f=~f+g
    }else if(k=="factor"){
        d$f=fac(p)
        f=~f
    }else if(k=="mixed"){
        d$f=fac(p-3)
        f=~f+x+u+b
    }else{
        d$f=fac(p-9)
        for(j in 1:6)d[[paste0("a",j)]]=rnorm(n)
        f=~.
    }
    design_matrix(f,d)
}
run <- function(k,D,t,V,subset){
    options(xtx.threads=t)
    d=if(subset)D[seq(1,nrow(D),5),] else D
    n=nrow(d)
    p=ncol(d)
    s=XtX:::xtx_struct_single(XtX:::as_jac(d))$design
    cache=attr(s$setup,"xtx_shared")
    if(is.null(cache))cache=s$cache
    q=function() XtX:::quadratic_diagonal(d,V)
    cache$quad_sparse=NULL
    Sys.unsetenv("TEST_OBSERVED")
    start=Sys.time()
    current=q()
    cold=as.numeric(Sys.time()-start,units="secs")*1e6
    sparse=cache$quad_sparse
    stopifnot(is.logical(sparse))
    choose=function(i){
        if(i==3L)Sys.setenv(TEST_OBSERVED=1L) else Sys.unsetenv("TEST_OBSERVED")
        cache$quad_sparse=if(i==4L)sparse else i==1L
    }
    results=lapply(1:4,function(i){choose(i);q()})
    stopifnot(identical(results[[2]],results[[3]]),identical(current,results[[if(sparse)1 else 2]]))
    ix=as.integer(seq(1,n,length.out=64))
    X=as.matrix(d[ix,])
    ref=rowSums((X%*%V)*X)
    for(z in results)stopifnot(max(abs(z[ix]-ref)) < 1e-9)
    times=matrix(0,5,4)
    for(j in 1:5)for(i in sample(1:4)){
        choose(i)
        start=Sys.time()
        q()
        times[j,i]=as.numeric(Sys.time()-start,units="secs")*1e6
    }
    rss=readLines("/proc/self/status")
    peak=as.numeric(gsub("[^0-9]","",grep("VmHWM",rss,value=TRUE)))
    cat(paste(c(k,n,p,as.integer(subset),t,as.integer(sparse),round(c(cold,apply(times,2,median)),2),peak,max(abs(results[[1]]-results[[2]]))),collapse=","),"\n",sep="")
    if(subset){
        V=matrix(rnorm(p*p),p)
        V[1,2]=1e22
        V[2,1]=-1e22
        choose(2L)
        old=q()
        choose(3L)
        stopifnot(identical(old,q()))
    }
}
cat("kind,n,p,subset,t,sparse,cold_us,rows_us,table_us,observed_us,current_us,rss_kib,max_diff\n")
for(k in c("independent","repeat","cross","slope","mixed","nine","factor")){
    for(z in list(c(65536,128),c(400000,512),c(4096,127),c(4096,129),c(65536,127),c(65536,129))){
        n=z[1];p=z[2]
        if(k %in% c("slope","cross") && p%%2) next
        d=draw(k,n,p)
        stopifnot(ncol(d)==p)
        A=matrix(rnorm(p*p),p)
        V=A+t(A)
        for(t in c(1L,4L))for(sub in c(FALSE,TRUE))run(k,d,t,V,sub)
    }
}
