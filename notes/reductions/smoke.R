library(XtX)
dyn.load("smoke.so")
set.seed(843)
for (X in list(matrix(rnorm(50000*8),50000), design_matrix(~g*x,data.frame(g=gl(40,20,50000),x=rnorm(50000))))) {
    M=as.matrix(X); p=ncol(M); V=diag(p); b=runif(p)
    q=rowSums(M*M)
    z=.Call("test",X,b,V)
    print(c(abs(z$value-sum(q)),max(abs(z$gradient-crossprod(M,drop(M%*%b)+q))),max(abs(z$info-crossprod(M,q*M)))))
    stopifnot(is.null(z$quadratic), max(abs(z$gradient-crossprod(M,drop(M%*%b)+q)))<1e-7,
              abs(z$value-sum(q))<1e-7,max(abs(z$info-crossprod(M,q*M)))<1e-7)
}
