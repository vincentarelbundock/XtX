sink("/dev/null")
load_fns=function(file)for(expr in parse(file))if(!identical(expr[[1]],as.name("for")))eval(expr,.GlobalEnv)
load_fns("q.R")
qdraw=draw
load_fns("rect.R")
cat("family,kind,n,p,t,mode,path,peak_bytes,elapsed_us,plan_us,buffers_us,run_us,assembly_us,raw_or_panel,pack_worker0_us\n",file=stderr())
for(t in c(1L,4L)){
    options(xtx.threads=t)
    for(k in c("dense","mixed","factor","interaction")){
        d=draw(k,16384,128)
        stopifnot(XtX:::xtx_struct_ok(d))
        for(pair in list(c(8,128),c(32,32),c(112,128)))for(w in list(NULL,rnorm(nrow(d)))){
            a=seq_len(pair[1])
            b=seq_len(pair[2])
            Sys.setenv(PROFILE_CASE=paste0("gram,",k,",16384,128,",t,",",length(a),"x",length(b),"w",as.integer(!is.null(w))))
            .Call(XtX:::C_xtx_test_rectangle,XtX:::as_jac(d),a,b,w,t)
            XtX:::xtx_gram_sel(d,cx=a,cy=b,weights=w)
            XtX:::xtx_gram(d,weights=w)
        }
    }
    for(k in c("independent","cross","mixed","slope")){
        d=qdraw(k,65536,512)
        A=matrix(rnorm(512*512),512)
        V=A+t(A)
        s=XtX:::xtx_struct_single(XtX:::as_jac(d))$design
        cache=attr(s$setup,"xtx_shared")
        if(is.null(cache))cache=s$cache
        for(m in c("rows","table","observed")){
            if(m=="observed")Sys.setenv(TEST_OBSERVED=1)else Sys.unsetenv("TEST_OBSERVED")
            Sys.setenv(PROFILE_CASE=paste0("quad,",k,",65536,512,",t,",",m))
            cache$quad_sparse=m=="rows"
            XtX:::quadratic_diagonal(d,V)
        }
    }
}
