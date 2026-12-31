library(XtX)
make <- function(n,p,qa,qb,mode,weighted,threads,state) {
    options(xtx.threads = threads)
    set.seed(142)
    D <- design_matrix(~x*f, data.frame(x=rnorm(n), f=factor(seq_len(n) %% (p/2L))))
    stopifnot(ncol(D) == p)
    coefs <- function(q, prefix) {
        matrix(rnorm(p*q), p, q, dimnames=list(NULL,paste0(prefix,seq_len(q))))
    }
    A <- coefs(qa,"a")
    if (qb) B <- coefs(qb,"b")
    w <- if(weighted) runif(n,-1,1) else rep(1,n)
    if (state == "decline") w[n] <- 1e110
    run <- function() design_fuse({
        y <- D %*% A
        if (qb) z <- D %*% B
        if (state != "late") design_compute(if (qb) list(y,z) else y)
        g <- if(weighted) crossprod(D,weights=w) else crossprod(D)
        a <- if(weighted) crossprod(w*D,y) else crossprod(D,y)
        if (qb) b <- if(weighted) crossprod(w*D,z) else crossprod(D,z)
        if (mode != "none") u <- if(weighted) crossprod(y,w*y) else crossprod(y)
        if (qb && mode == "all") v <- if(weighted) crossprod(z,w*z) else crossprod(z)
        if (mode == "none") {
            if (qb) list(g,a,b) else list(g,a)
        } else if (!qb) list(g,a,u) else if (mode == "all") list(g,a,b,u,v) else list(g,a,b,u)
    })

    observe <- function() {
        .GlobalEnv$events <- integer(3L)
        invisible(trace("xtx_step_gram", where=asNamespace("XtX"), exit=quote({
            own <- sum(matrix(ids[-(1:3)], 3L)[3L,])
            .GlobalEnv$events <- .GlobalEnv$events + c(1L,own,is.null(returnValue()))
        }),print=FALSE))
        on.exit(untrace("xtx_step_gram",where=asNamespace("XtX")))
        run()
    }
    got <- suppressMessages(observe())
    x <- as.matrix(D)
    y <- x %*% A
    if (qb) z <- x %*% B
    ref <- list(crossprod(x,w*x),crossprod(x,w*y))
    if (qb) ref <- c(ref,list(crossprod(x,w*z)))
    if (mode != "none") ref <- c(ref,list(crossprod(y,w*y)))
    if (qb && mode == "all") ref <- c(ref,list(crossprod(z,w*z)))
    stopifnot(length(ref)==length(got))
    for (j in seq_along(ref)) {
        v <- ref[[j]]
        r <- got[[j]]
        stopifnot(identical(dim(v),dim(r)), identical(dimnames(v),dimnames(r)),
                  all(abs(v-r) <= 2e-9 + 1e-10*abs(v)))
    }
    run()
    run
}

input <- file("stdin","r")
repeat {
    cmd <- readLines(input,n=1L)
    if (!length(cmd)) break
    if (startsWith(cmd,"case")) {
        a <- strsplit(cmd," ")[[1L]]
        run <- make(as.integer(a[2]),as.integer(a[3]),as.integer(a[4]),as.integer(a[5]),
                    a[6],as.integer(a[7]),as.integer(a[8]),a[9])
        cat(events,"\n")
    } else {
        count <- as.integer(cmd)
        start <- as.numeric(Sys.time())
        for(i in seq_len(count)) run()
        cat((as.numeric(Sys.time())-start)*1000/count,"\n")
    }
    flush(stdout())
}
