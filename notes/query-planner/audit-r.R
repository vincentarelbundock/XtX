# Keep the guard fixture, measurement and plan/record hooks unchanged.
source("notes/query-planner/guard/workloads.R")
setup_guard <- setup
setup <- function(n,p) {
    env <- setup_guard(n,p)
    env$B <- design_matrix(~0+., as.data.frame(env$a > 0))
    env
}
cases <- c(cases, boolean="crossprod(B,y),crossprod(B,z),colSums(B),gram_diagonal(B,weights=w)",
           selection="A[,1],A[1,1]", selection_mixed="A[,1],A[1,1]",
           selection_full="A,A[,1]", solves="solve(A,b),solve(A,c2)",
           registers="mu,crossprod(D,weights=u),crossprod(D,y-mu),sum(eta*y)")
make_guard <- make
make <- function(key,env) {
    prefix <- switch(key, selection=, selection_full=, solves="A <- crossprod(D)",
                     selection_mixed="A <- crossprod(F)",
                     registers="eta <- D%*%b; mu <- plogis(eta); u <- mu*(1-mu)", NULL)
    if (is.null(prefix)) return(make_guard(key,env))
    eval(parse(text=sprintf("function() design_fuse({ %s; list(%s) })", prefix, cases[[key]])), env)
}
run()
