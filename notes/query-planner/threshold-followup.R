## Run in the repository with R_LIBS set to an installed build.
library(XtX)
options(xtx.dedup = "auto", xtx.structured = FALSE)
previous_limit <- function(n, cost) {
    pays <- function(u) u < n * (1 - xtx_dedup_hash_cost(u) / cost)
    if (!(n >= 1) || !pays(1)) return(0)
    if (pays(n)) return(n)
    lo <- 0
    hi <- log(n)
    for (k in 1:30) {
        mid <- (lo + hi) / 2
        if (pays(exp(mid))) lo <- mid else hi <- mid
    }
    exp(lo)
}
source_env <- new.env(parent=asNamespace("XtX"))
for (expr in parse("r/R/algebra.R")) {
    if (is.call(expr) && length(expr) > 1 && identical(expr[[2]],quote(xtx_dedup_limit))) eval(expr,source_env)
}
new <- previous <- XtX:::xtx_dedup_groups
environment(new) <- source_env
old_env <- new.env(parent=asNamespace("XtX"))
old_env$xtx_dedup_limit <- previous_limit
environment(old_env$xtx_dedup_limit) <- asNamespace("XtX")
environment(previous) <- old_env
environment(previous_limit) <- asNamespace("XtX")
direct <- function(J, group = NULL, cost = Inf) NULL
proof <- function(J, group = NULL, cost = Inf) {
    if (!XtX:::xtx_dedup_bound_below(J, nrow(J))) return(NULL)
    g <- .Call(XtX:::C_xtx_row_groups, J)
    names(g) <- c("map", "first")
    cache <- J$cache
    cache$groups <- g
    g
}
run <- function(J, fn, method, V, b, w) {
    g <- fn(J, cost = XtX:::xtx_row_cost(J)^if (method == "quad") 2 else 1)
    if (method == "cross") {
        if (!is.null(g)) w <- rowsum(w, g$map, reorder = TRUE)
        return(.Call(XtX:::C_xtx_jac_crossprod, J, w, NULL, 1L, g$first, XtX:::design_threads()))
    }
    z <- if (method == "quad") {
        .Call(XtX:::C_xtx_jac_predict, J, NULL, NULL, V, g$first, XtX:::design_threads())$diag_xvxt
    } else .Call(XtX:::C_xtx_jac_mult, J, b, g$first, XtX:::design_threads())
    if (is.null(g)) as.vector(z) else z[g$map]
}
set.seed(301)
cat("n,threads,shape,method,policy,ms,patterns\n")
for (n in c(4000L, 100000L)) {
    d <- data.frame(g=gl(64L,1L,n), h=gl(31L,1L,n), x=rnorm(n), i=sample.int(8,n,TRUE),
                    flag=sample(c(TRUE,FALSE),n,TRUE), m=sample(rnorm(n/100),n,TRUE))
    inputs <- list(single=~g, pair=~g+h, mixed=~g*i+flag, repeated=~m*g, slope=~x*g, numeric=~x)
    for (shape in names(inputs)) {
        D <- design_matrix(inputs[[shape]], d)
        p <- ncol(D)
        V <- diag(p)
        b <- matrix(rnorm(p), ncol=1L)
        w <- matrix(rnorm(n),ncol=1L)
        for (threads in c(1L,4L)) for (method in c("quad","mult","cross")) {
            options(xtx.threads=threads)
            policies <- list(previous=previous,integer=new, direct=direct, proof=proof)
            z <- matrix(0,5L,length(policies),dimnames=list(NULL,names(policies)))
            counts <- integer(length(policies))
            ref <- run(XtX:::as_jac(D),direct,method,V,b,w)
            for (iter in seq_len(nrow(z))) for (k in sample.int(length(policies))) {
                ## Fresh setup, no warmed counts or partitions. Exclude design construction.
                J <- XtX:::as_jac(design_matrix(inputs[[shape]],d))
                t <- as.numeric(Sys.time())
                result <- run(J,policies[[k]],method,V,b,w)
                z[iter,k] <- as.numeric(Sys.time())-t
                stopifnot(isTRUE(all.equal(result,ref,tolerance=1e-9,check.attributes=FALSE)))
                counts[k] <- length(J$cache$groups$first)
            }
            for (k in seq_along(policies))
                cat(n,threads,shape,method,names(policies)[k],round(1000*median(z[,k]),3),
                    counts[k],sep=",",fill=TRUE)
        }
    }
}
