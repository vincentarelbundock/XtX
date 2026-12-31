library(XtX)
D=design_matrix(~x+f,data.frame(x=0:99,f=factor(rep(1:5,20))))
a=c(1L,2L,2L)
b=c(3L,1L)
for(z in c(1,Inf,NaN,1e280)){
    w=rep(1,100)
    w[1]=z
    actual=crossprod(D[,a],D[,b],weights=w)
    expected=crossprod(as.matrix(D)[,a],w*as.matrix(D)[,b])
    stopifnot(isTRUE(all.equal(actual,expected)),identical(dimnames(actual),dimnames(expected)))
    if(XtX:::xtx_safe_product(w)){
        out=.Call(XtX:::C_xtx_test_rectangle,XtX:::as_jac(D),a,b,w,1L)
        stopifnot(isTRUE(all.equal(out,unname(expected))))
    }
    cat(z,"eligible",XtX:::xtx_safe_product(w),"\n")
}
for(f in list(function()crossprod(D[,99L]),function().Call(XtX:::C_xtx_test_rectangle,XtX:::as_jac(D),a,99L,NULL,1L))){
    err=tryCatch(f(),error=function(e)e)
    stopifnot(inherits(err,"error"))
    cat(conditionMessage(err),"\n")
}
