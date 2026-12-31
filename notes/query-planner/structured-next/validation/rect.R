library(XtX)
set.seed(745)
options(xtx.structured=TRUE)
draw = function(kind,n,p){
    nums=function(k)as.data.frame(matrix(rnorm(n*k),n))
    fac=function(k)factor(sample(rep_len(seq_len(k),n)),levels=seq_len(k))
    if(kind=="dense")return(design_matrix(~.,nums(p-1L)))
    if(kind=="factor")return(design_matrix(~0+f,data.frame(f=fac(p))))
    if(kind=="mixed")return(design_matrix(~.,data.frame(z=sample(-3:3,n,TRUE),b=runif(n)>.5,x=rnorm(n),f=fac(p-3))))
    design_matrix(~x*f*g,data.frame(x=rnorm(n),f=fac(8),g=fac(p/16)))
}
cat("kind,n,p,t,weighted,groups,shape,na,nb,rect_us,rows_us,full_us,validation_us,gather_us,rss_kib,max_diff\n")
run=function(kind,n,p,groups){
    d=draw(kind,n,p)
    if(!XtX:::xtx_struct_ok(d)||ncol(d)!=p) stop(kind)
    X=as.matrix(d)
    labels=if(groups>1L)sample(rep_len(seq_len(groups),n))
    idx=if(groups>1L)split(seq_len(n),labels)
    axis=seq_len(p)
    rect=function(D,a,b,w,t){
        .Call(XtX:::C_xtx_test_rectangle,XtX:::as_jac(D),a,b,w,t)
    }
    grouped=function(which){
        out=array(0,c(length(a),length(b),groups))
        for(i in seq_len(groups)){
            ii=idx[[i]]
            sub=d[ii,]
            weight=if(!is.null(w))w[ii]
            out[,,i]=if(which)rect(sub,a,b,weight,t)else XtX:::xtx_gram(sub,weights=weight)[a,b,drop=FALSE]
        }
        out
    }
    shapes=list(strip7=list(1:7,axis),strip8=list(1:8,axis),strip9=list(1:9,axis),
                left7=list(axis,1:7),left8=list(axis,1:8),left9=list(axis,1:9),
                square=list(1:32,1:32),scatter=list(sample(axis,32),sample(axis,32)),
                dup=list(sample(axis,73,TRUE),sample(axis,59,TRUE)),
                near=list(sample(axis,p-8),sample(axis,p-8)),all=list(axis,axis))
    if(p!=128L||groups>1L)shapes=shapes[c("strip8","strip9","square","dup","near")]
    for(w in list(NULL,rnorm(n))){
        tmp=if(is.null(w))X else w*X
        ref=if(groups==1L)crossprod(X,tmp)else lapply(idx,function(ii)crossprod(X[ii,],tmp[ii,]))
        for(t in c(1L,4L)){
            options(xtx.threads=t)
            for(shape in names(shapes)){
                a=as.integer(shapes[[shape]][[1]])
                b=as.integer(shapes[[shape]][[2]])
                gather=function()if(groups==1L)ref[a,b,drop=FALSE]else simplify2array(lapply(ref,function(z)z[a,b,drop=FALSE]))
                methods=list(function()if(groups==1L)rect(d,a,b,w,t)else grouped(TRUE),
                             function()XtX:::xtx_gram_sel(d,cx=a,cy=b,weights=w,codes=labels,G=groups),
                             function()if(groups==1L)XtX:::xtx_gram(d,weights=w)[a,b,drop=FALSE]else grouped(FALSE),
                             function()XtX:::xtx_sel_pays(d,NULL,length(a),length(b),w),gather)
                target=gather()
                delta=0
                for(f in methods[1:3]){
                    z=f()
                    stopifnot(identical(dim(z),dim(target)))
                    delta=max(delta,abs(target-z))
                }
                stopifnot(delta<1e-8)
                times=matrix(0,5,5)
                for(i in 1:5)for(j in sample(1:5)){
                    start=Sys.time()
                    methods[[j]]()
                    times[i,j]=as.numeric(Sys.time()-start,units="secs")*1e6
                }
                rss=as.numeric(gsub("[^0-9]","",grep("VmHWM",readLines("/proc/self/status"),value=TRUE)))
                cat(paste(c(kind,n,p,t,as.integer(!is.null(w)),groups,shape,length(a),length(b),round(apply(times,2,median),2),rss,delta),collapse=","),"\n",sep="")
            }
        }
    }
}
for(kind in c("mixed","interaction","factor","dense")){
    run(kind,64L,256L,1L)
    run(kind,128L,128L,1L)
    run(kind,16384L,128L,1L)
    run(kind,32768L,128L,4L)
}
