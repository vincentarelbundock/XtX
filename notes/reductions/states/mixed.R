library(XtX)
options(xtx.threads = 1L)
dyn.load(paste0("loss", .Platform$dynlib.ext))
set.seed(100)
n <- 200000L
d <- data.frame(x=rnorm(n),z=rnorm(n),g=factor(sample(40,n,TRUE)),h=factor(sample(30,n,TRUE)))
d$M <- I(matrix(rnorm(n*12), n))
y <- rnorm(n)
forms <- list(add=~g+x, slope=~x*g+z, crossed=~g+h+x, matrix=~g+M)
tab <- list()
for (label in names(forms)) {
    D <- design_matrix(forms[[label]], d)
    X <- design_prepare(D)
    b <- runif(ncol(D))
    k <- row_kernel("gaussian", y)
    Rloss <- function(eta, rows, order) {
        r <- eta-y[rows]
        s <- sqrt(1 + r*r)
        list(value=sum(r*r/(s+1)), gradient=r/s, hessian=1/(s*s*s))
    }
    eval_c <- function() .Call("pseudo_huber", D, b, y)
    native <- !is.null(eval_c())
    run <- function(method) switch(method,
        custom=if(native) eval_c() else design_eval(X,b,Rloss),
        builtin=design_eval(X,b,k), callback=design_eval(X,b,Rloss))
    eta <- as.vector(D %*% b)
    for (method in c("builtin","custom","callback")) {
        ans <- run(method)
        ref <- if (method == "builtin") k(eta) else Rloss(eta, seq_len(n),2L)
        check <- function(a,b) stopifnot(isTRUE(all.equal(as.numeric(a),as.numeric(b), tolerance=1e-9)))
        check(ans$value,ref$value)
        check(ans$gradient,crossprod(D,ref$gradient))
        check(ans$info,crossprod(D,weights=ref$hessian))
    }
    for (i in 1:5) for (method in sample(c("custom","builtin","callback"))) {
        t <- system.time(for(j in 1:3) run(method),gcFirst=FALSE)[[3]]
        tab[[length(tab)+1L]] <- data.frame(label,native,method,i,ms=t*1000/3)
    }
}
tab <- do.call(rbind,tab)
print(aggregate(ms~label+native+method,tab,median))
write.csv(tab,commandArgs(TRUE)[1],row.names=FALSE)
