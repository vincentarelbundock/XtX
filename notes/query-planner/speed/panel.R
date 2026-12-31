source("notes/query-planner/guard/workloads.R")
gram_diagonal <- XtX:::gram_diagonal
con <- file("stdin","r")
repeat {
    cmd <- readLines(con,1)
    if (!length(cmd)) break
    if (cmd == "sample") {
        t <- clock()
        for (i in 1:4) f()
        cat((clock()-t)/4e6,"\n")
    } else {
        arg <- strsplit(cmd," ")[[1]]
        n <- as.integer(arg[1])
        if (!exists("data_env") || nrow(data_env$a)!=n) data_env <- setup(n,if(n==100003)16 else 64)
        options(xtx.threads=as.integer(arg[2]))
        f <- make(arg[3],data_env)
        f()
        gc()
        cat(sum(unlist(f())),"\n")
    }
    flush(stdout())
}
