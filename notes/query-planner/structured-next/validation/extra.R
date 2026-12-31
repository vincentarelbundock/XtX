for(expr in parse("q.R"))if(!identical(expr[[1]],as.name("for")))eval(expr,.GlobalEnv)
for(k in c("crossx","repeatx","many","nested","explicit")){
    for(n in c(4096,200000)){
        fac=function(m)factor(sample(rep_len(seq_len(m),n)))
        d=data.frame(x=rnorm(n))
        if(k %in% c("crossx","repeatx")){
            d$f=fac(16);d$g=fac(32)
            if(k=="repeatx")d$x=as.numeric(d$f)
            form=~x+f*g
        }else if(k=="many"){
            for(j in 1:16)d[[paste0("f",j)]]=fac(32)
            form=~.
        }else if(k=="explicit"){
            d$f=fac(512)
            contrasts(d$f)=2*contr.treatment(512)
            form=~x+f
        }else{
            d$f=fac(8);d$g=fac(16);d$h=fac(32)
            form=~x+f:g+g:h
        }
        D=design_matrix(form,d)
        stopifnot(XtX:::xtx_struct_ok(D))
        p=ncol(D)
        A=matrix(rnorm(p*p),p)
        V=A+t(A)
        for(t in c(1L,4L))for(sub in c(FALSE,TRUE))run(k,D,t,V,sub)
    }
}
