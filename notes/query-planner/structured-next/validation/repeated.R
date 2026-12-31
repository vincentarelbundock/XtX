for(expr in parse("q.R"))if(!identical(expr[[1]],as.name("for")))eval(expr,.GlobalEnv)
for(k in c("slope","mixed","nine")){
    n=400000L
    d=data.frame(f=factor(sample(rep_len(seq_len(256L),n))))
    for(j in seq_len(switch(k,slope=1,mixed=3,nine=9)))d[[paste0("x",j)]]=rnorm(256L)[as.integer(d$f)]
    D=design_matrix(if(k=="slope")~f*x1 else ~.,d)
    p=ncol(D)
    A=matrix(rnorm(p*p),p)
    V=A+t(A)
    for(t in c(1L,4L))for(sub in c(FALSE,TRUE))run(k,D,t,V,sub)
}
