source("trial.R")
set.seed(984)
small <- "quick" %in% commandArgs(TRUE)
cat("kind,n,p,query,requested,stock_steps,live,panel_nodes,workers,split_nodes,stock,panel,split,native\n")
for(kind in c("mixed","indicator","interaction","numeric","integer")) {
    for(v in if(small) list(c(1031,6)) else list(c(2049,8),c(65537,8),c(65537,48),c(300001,12))) {
        env <- make_env(kind,v[1],v[2])
        for(T in c(1L,4L)) for(what in names(queries)) trial(env,what,T,if(small)1 else 5)
    }
}
