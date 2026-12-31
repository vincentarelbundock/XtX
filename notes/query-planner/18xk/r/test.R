library(XtX)
ns <- asNamespace("XtX")
traced <- list()
traceit <- function(k) {
    original <- get(k,ns)
    assignInNamespace(k,function(...) {
        z <- original(...)
        label <- if (k=="xtx_plan_steps") paste(names(z$steps),collapse="+") else if(is.null(z)) "decline" else "accept"
        traced <<- c(traced,label)
        z
    },"XtX")
}
traceit("xtx_plan_steps");traceit("xtx_graph_tile_eval")
set.seed(18)
check <- function(expr) {
    e <- substitute(expr)
    capture <- function(e){
        warnings <- character()
        z <- withCallingHandlers(tryCatch(eval(e,envir=new.env(parent=.GlobalEnv)), error=function(err)sub("^design_fuse.*: ","",conditionMessage(err))), warning=function(w) {
            warnings <<- c(warnings,conditionMessage(w))
            invokeRestart("muffleWarning")
        })
        list(z,warnings)
    }
    traced <<- character()
    expected <- capture(e)
    got <- capture(substitute(design_fuse(E),list(E=e)))
    ok <- all.equal(expected,got,tolerance=1e-8)
    if (!isTRUE(ok)) {
        cat(deparse(e), "\n");print(ok); str(expected,max.level=2);str(got,max.level=2)
        failed <<- failed + 1L
    }
    passed <<- passed + as.integer(isTRUE(ok))
    paths <<- c(paths,paste(traced,collapse="|"))
}
passed<-failed<-0L
paths<-character()
for (n in c(1L,7L,37L)) for (p in c(1L,7L)) {
    X <- matrix(rnorm(n*p),n)
    y <- rnorm(n); b <- rnorm(p); V <- matrix(rnorm(p*p),p)
    for (dn in list(NULL,list(NULL,letters[1:p]),list(rows=as.character(1:n),features=letters[1:p]))) {
        dimnames(X)<-dn
        check({m<-plogis(drop(X%*%b));w<-m*(1-m);list(m,crossprod(X,y-m),crossprod(X,w*X))})
        check({m<-plogis(drop(X%*%b));w<-m*(1-m);list(m,w,crossprod(X,y-m),crossprod(X,X*w))})
        check({e<-X%*%b; d<-drop(e); m<-plogis(d); w<-m*(1-m);list(e,d,m,w,crossprod(X,y-m),crossprod(X,w*X),sum(d*y))})
        check({e<-X%*%b; d<-drop(e); m<-plogis(d); w<-m*(1-m);list(d,m,w,crossprod(X,y-m),crossprod(X,w*X),sum(d*y))})
        check({m<-plogis(X%*%b);w<-m*(1-m);list(m,crossprod(X,y-m),crossprod(X,w*X))})
        check({m<-plogis(drop(X%*%b));w<-m*(1-m);xw<-w*X;list(xw,crossprod(X,y-m),crossprod(X,xw))})
        check({m<-plogis(drop(X%*%b));w<-m*(1-m);list(crossprod(X,y-m),crossprod(X,w*X))})
        check({m<-plogis(drop(X%*%b));list(m,crossprod(X,y-m))})
        check({m<-plogis(drop(X%*%b));list(crossprod(X,y-m),diag(crossprod(X)))})
        check({e <- X%*%b; list(e,crossprod(X, y-drop(e)),diag(crossprod(X)))})
        check({m <- drop(X%*%b);list(m,crossprod(X,y-m),crossprod(X,m*X))})
        check({m <- drop(X%*%b);list(m,crossprod(X,y-m),crossprod(X,log(m)*X))})
        check({m <- drop(X%*%b);list(crossprod(X,y[-1]-m),crossprod(X,m*X))})
        check({a<-X%*%V; list(a,diag(a%*%t(X)),crossprod(X,a))})
    }
}
for (entry in c(NA_real_,Inf,NaN,1e200,1e-200)) {
    X[1,1]<-entry
    check({m<-plogis(drop(X%*%b));w<-m*(1-m);list(m,crossprod(X,y-m),crossprod(X,w*X))})
}
X <- matrix(rnorm(60),20L); b <- setNames(rnorm(3),letters[1:3])
for(y in list(setNames(rnorm(20),letters[1:20]),matrix(rnorm(20),20,dimnames=list(NULL,outcome="y")),
              rbinom(20,1,.5), sample(c(TRUE,FALSE),20,replace=TRUE))){
    check({m<-plogis(drop(X%*%b));w<-m*(1-m);list(m,crossprod(X,y-m),crossprod(X,w*X))})
    check({m<-plogis(drop(X%*%b));list(crossprod(X,y-m),diag(crossprod(X)))})
}
check({m<-drop(X%*%b);X[1,1]<-100;list(crossprod(X,y-m),crossprod(X,m*X))})
check({m<-drop(X%*%b);list(crossprod(X,y-m),crossprod(X,m*X),diag(X%*%b%*%t(X)))})
for(u in list(rep(1e-200,20),rep(1e200,20), rep(NaN,20),rep(Inf,20),rnorm(20))) {
    check({m<-drop(X%*%b);w<-u+m*0;list(crossprod(X,y-m),crossprod(X,w*X),w)})
}
print(table(paths)); cat("passed",passed,"failed",failed,"\n"); stopifnot(!failed)
