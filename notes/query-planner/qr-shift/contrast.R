library(XtX)
set.seed(42)
for (L in c(3,25,64)) for (ct in c("contr.treatment","contr.sum","contr.helmert")) for (off in 10^c(3,4,5,6)) {
n<-2000L
d<-data.frame(x=off+rnorm(n), f=gl(L,1,n))
X<-design_matrix(~f + f:x, d,contrasts.arg=list(f=ct))
y<-2+d$x-off+rnorm(n)
m<-as.matrix(X)
q0<-qr(m);b<-qr.coef(q0,y)
go<-function(center){
options(xtx.qr_center=center)
q<-qr(X)
c(!is.null(q$centered),max(abs(qr.coef(q,y)-b)/(1+abs(b))), max(abs(qr.fitted(q,y)-qr.fitted(q0,y))),max(abs(abs(qr.R(q))-abs(qr.R(q0)))) )
}
cat(L,ct,off,signif(go(T),2),signif(go(F),2),'\n')
}
