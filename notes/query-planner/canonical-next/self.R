library(XtX)
ns <- asNamespace("XtX")
if (length(commandArgs(TRUE))) {
    env <- new.env(parent = ns)
    sys.source(commandArgs(TRUE)[1], envir = env)
    assignInNamespace("xtx_plan_kind", env$xtx_plan_kind, "XtX")
}
plan <- ns$xtx_plan_steps
path <- ""
assignInNamespace("xtx_plan_steps", function(...) {
    z <- plan(...)
    path <<- paste(path, paste(names(z$steps), collapse = "+"), sep = " ")
    z
}, "XtX")
set.seed(5)
X <- matrix(rnorm(24*1024), 24)
Y <- X + 0
cat("form,median_ms,max_allocation,plan\n")
probe <- function(expr) {
    code <- substitute(expr)
    want <- eval(code)
    run <- function() eval(substitute(design_fuse({E}), list(E = code)))
    stopifnot(isTRUE(all.equal(want, run(), tolerance = 1e-12)))
    path <<- ""
    temp <- tempfile()
    Rprofmem(temp)
    got <- run()
    Rprofmem(NULL)
    steps <- trimws(path)
    alloc <- suppressWarnings(as.double(sub(" .*", "", readLines(temp))))
    unlink(temp)
    elapsed <- median(replicate(5, system.time(run(), gcFirst = FALSE)[[3]]))
    cat(sprintf('"%s",%.3f,%.0f,"%s"\n', deparse1(code), 1e3*elapsed, max(alloc, na.rm=TRUE), steps))
}
probe(diag(crossprod(X)))
probe(diag(crossprod(X, X)))
probe(diag(crossprod(X, Y)))
probe(diag(crossprod(x = X)))
probe(diag(t(X) %*% X))
probe(crossprod(X, X)[, 5])
probe(list(g = crossprod(X, X), d = diag(crossprod(X, X))))
for (v in list(NA_real_, Inf, NaN, 1e200, 1e-200, 2)) {
    X <- matrix(rnorm(21), 7, dimnames=list(NULL, c("a", "a", "")))
    X[1,1] <- v
    want <- list(d=diag(crossprod(X, X)), u=unname(diag(crossprod(X, X))), c=crossprod(X, X)[,2])
    got <- design_fuse({g <- crossprod(X, X); list(d=diag(g), u=diag(g,names=FALSE), c=g[,2])})
    stopifnot(isTRUE(all.equal(got, want)))
}
for (n in c(1L, 7L, 19L, 75L)) {
    X <- matrix(rnorm(n * 63), n)
    got <- design_fuse({list(a = crossprod(X), b = crossprod(X, X))})
    stopifnot(identical(got$a, crossprod(X)), identical(got$b, crossprod(X, X)))
}
for (p in c(1L, 3L, 61L)) {
    X <- matrix(rnorm(p * 47), ncol=p)
    Y <- X + 0
    Y[1,1] <- 18
    got <- design_fuse({list(g = crossprod(X, X), d = diag(crossprod(X, X)), y = diag(crossprod(X, Y)))})
    stopifnot(identical(got$g, crossprod(X, X)), identical(got$d, diag(got$g)),
              identical(got$y, diag(crossprod(X, Y))))
}
for (dn in list(NULL, list(rows=letters[1:7], cols=c("", "u", "u")), list(NULL, c(NA, "", "x")))) {
    X <- matrix(rnorm(21), 7, dimnames=dn)
    got <- design_fuse({g <- crossprod(X, X); list(diag(g), g[,2], g[2,,drop=FALSE], g[cbind(2,1)])})
    g <- crossprod(X,X)
    stopifnot(isTRUE(all.equal(got, list(diag(g), g[,2], g[2,,drop=FALSE], g[cbind(2,1)]))))
    old <- X
    got <- design_fuse({g <- crossprod(X, X); X[1,1] <- 50; list(diag(g),diag(crossprod(X,X)))})
    old[1,1] <- 50
    stopifnot(isTRUE(all.equal(got,list(diag(g),diag(crossprod(old,old))))))
}
