library(XtX)
set.seed(805)
explicit <- Sys.getenv("EXPLICIT")=="1"
if (explicit) options(xtx.implicit_contrasts=FALSE)
options(xtx.dedup="auto", xtx.structured=TRUE, contrasts=c("contr.treatment","contr.poly"))
measure <- function(type, n, w, T) {
    options(xtx.threads=T)
    k <- switch(type, slope=w/2, repeated=w/2, independent=w/2, additive=w-1, 8)
    fac <- function(m) factor(sample(rep_len(seq_len(m), n)))
    d <- data.frame(f=fac(k),g=fac(if(type=="independent") k else w/8),x=rnorm(n))
    if (type=="repeated") d$x <- sample(c(-1,1),n,replace=TRUE)
    D <- design_matrix(switch(type, slope=,repeated=~f*x, additive=~f+x, independent=~f+g+x,
                              crossed=~f*g, overlap=~f*g+x),d)
    p <- ncol(D)
    V <- crossprod(matrix(rnorm(p*p), p))/p
    J <- XtX:::as_jac(D)
    s <- XtX:::xtx_struct_single(J)$design
    cache <- attr(s$setup, "xtx_shared")
    if (is.null(cache)) cache <- s$cache
    stock <- .Call(XtX:::C_xtx_contract_quad_sparse,s)
    run <- function() XtX:::quadratic_diagonal(D,V)
    ref <- XtX:::xtx_struct_quad(s,V)
    stopifnot(!is.null(ref))
    for (mode in c(FALSE,TRUE)) {
        cache$quad_sparse <- mode
        stopifnot(identical(XtX:::xtx_quad_sparse_rows(s),mode))
        q <- run()
        stopifnot(max(abs(q-ref))<1e-9)
        if (!mode) stopifnot(all(q==ref))
    }
    g <- XtX:::xtx_dedup_groups(J,cost=XtX:::xtx_row_cost(J)^2)
    visits <- if (is.null(g)) n else length(g$first)
    reps <- if (n==4096) 4 else 1
    timing <- function(mode) {
        cache$quad_sparse <- c(FALSE, TRUE, stock)[mode]
        start <- Sys.time()
        for (i in seq_len(reps)) run()
        as.numeric(difftime(Sys.time(),start,units="secs"))*1000/reps
    }
    t <- replicate(5, {o <- sample(3); vapply(o,timing,0)[order(o)]})
    data.frame(type,n,p,threads=T,visits,stock=as.integer(stock),table=median(t[1,]),rows=median(t[2,]),
               stock_ms=median(t[3,]),maxdiff=max(abs(q-ref)))
}
grid <- expand.grid(type=c("slope","repeated","additive","independent","crossed","overlap"),
                    n=c(4096,200000),w=c(64,128,512),T=c(1,2),stringsAsFactors=FALSE)
if (explicit) grid <- subset(grid,w==512 & T==1)
write.csv(do.call(rbind,lapply(seq_len(nrow(grid)),function(i) do.call(measure,as.list(grid[i,])))),
          commandArgs(TRUE)[1],row.names=FALSE)
