source("cases.R")
source("bridge.R")
set.seed(39)
record <- function(...) info <<- list(...)
options(xtx.threads=1)
n <- 400L
D <- design_matrix(~f+x+z,data.frame(f=factor(rep_len(c(2,1,3:18),n)),x=rep(1,n),z=rnorm(n)))
p <- ncol(D)
V <- matrix(0,p,p)
V[1:2,1:2] <- 1e16*matrix(c(1,-1,-1,1),2)
V[p-1,p-1] <- 1
cat("exact first quadratic",1,"\n")
for(m in list(NULL,bridge(),bridge(TRUE))) {
    options(xtx.query.study=m)
    z <- design_fuse({list(quadratic_diagonal(D,V),colSums(D))})
    cat("first quadratic",z[[1]][1],"\n")
}
# A fit which depends on completed reductions cannot join their pass.
d <- make_env("mixed",4097,8)
f <- eval(quote(function() design_fuse({
    co <- solve(crossprod(D),crossprod(D,y))
    list(D %*% co,crossprod(D,z))
})),d)
options(xtx.query.study=NULL)
ref <- f()
info <- NULL
options(xtx.query.study=bridge())
stopifnot(isTRUE(all.equal(ref,f())),is.null(info))
cat("solve boundary declined, original result preserved\n")
# Distinct designs must stay separate.
d$U <- make_env("mixed",4097,8)$D
f <- eval(quote(function() design_fuse({list(crossprod(D,y),crossprod(U,y))})),d)
options(xtx.query.study=NULL)
ref <- f()
info <- NULL
options(xtx.query.study=bridge())
stopifnot(isTRUE(all.equal(ref,f())),is.null(info))
cat("distinct designs declined, original result preserved\n")
# CSE and elimination of dead work.
f <- eval(quote(function() design_fuse({
    unused <- crossprod(D)
    list(a=D %*% b,b=D %*% b,c=crossprod(D,y),d=crossprod(D,y))
})),d)
options(xtx.query.study=NULL)
ref <- f()
options(xtx.query.study=bridge())
value <- f()
stopifnot(isTRUE(all.equal(ref,value)),info[[3]]==3L)
cat("live requests",info[[2]],"instructions",info[[3]],"\n")
