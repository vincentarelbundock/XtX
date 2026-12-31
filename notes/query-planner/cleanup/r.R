library(XtX)
library(microbenchmark)
options(xtx.threads = as.integer(Sys.getenv("XTX_WORKERS", "1")))
args <- commandArgs(TRUE)
ns <- asNamespace("XtX")
changed <- c("xtx_graph_run", "xtx_plan_request", "xtx_response_label", "xtx_step_panel", "xtx_step_rows")
if (args[1L] == "save") {
    saveRDS(mget(changed, ns), args[2L])
    quit()
}
old <- mget(changed, ns)
new <- readRDS(args[2L])
switch_code <- function(names) {
    for (key in changed) assignInNamespace(key, if (key %in% names) new[[key]] else old[[key]], "XtX")
}
set.seed(79)
run <- function(n,p) {
    X <- matrix(rnorm(n*p), n)
    D <- design_matrix(X)
    S <- design_matrix(~ v * f, data.frame(v=X[,1L],f=factor(seq_len(n) %% 4L)))
    b <- seq_len(p)/p
    y <- rnorm(n)
    repeated <- function(X, depth) design_fuse({
        h <- X %*% b
        for (i in seq_len(depth)) h <- h + h
        list(diag(crossprod(X)), crossprod(X, h))
    })
    fs <- list(
        plain = function() repeated(X,1L),
        wrapped = function() repeated(D,1L),
        structured = function() design_fuse({list(diag(crossprod(S)),crossprod(S,y))}),
        gram = function() design_fuse({crossprod(X)}),
        rows = function() design_fuse({
            mu <- plogis(drop(X %*% b))
            w <- mu * (1 - mu)
            list(mu, w, crossprod(X,y - mu), crossprod(X,w*X))
        }),
        explain = function() design_fuse({
            g <- crossprod(X)
            design_explain(lapply(seq_len(500L), function(i) g))
        }))
    if (n==32L) fs <- c(fs, list(
        plain_dag = function() repeated(X,12L),
        wrapped_dag = function() repeated(D,12L)))
    for (key in names(fs)) {
        f <- fs[[key]]
        change <- switch(key, plain_dag="xtx_step_panel", wrapped_dag="xtx_response_label",
                         explain=c("xtx_graph_run","xtx_plan_request"),rows="xtx_step_rows", changed)
        variants <- list(NULL, change, changed)
        if (identical(change,changed)) variants <- variants[c(1,3)]
        switch_code(NULL)
        truth <- f()
        for(v in variants){
            switch_code(v)
            stopifnot(isTRUE(all.equal(truth,f())))
        }
        times <- replicate(if(grepl("dag",key)) 5L else 17L, {
            elapsed <- numeric(length(variants))
            for(j in sample(seq_along(variants))) {
                switch_code(variants[[j]])
                t <- get_nanotime()
                f()
                elapsed[j] <- (get_nanotime()-t)/1000
            }
            elapsed
        })
        med <- round(apply(times,1L,median),1)
        cat(n,p,key,med[1L],if(length(med)==3) med[2L] else NA,tail(med,1L),sep=",")
        cat("\n")
    }
}
cat("n,p,case,base_us,isolated_us,combined_us\n")
run(32L,8L)
run(32768L,32L)
