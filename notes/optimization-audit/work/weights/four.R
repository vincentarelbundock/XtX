# Compare forced full cells with the new pairs for the earlier regression.
source_file <- "notes/optimization-audit/followup/planner/adoption/repeated.R"
original <- readLines(source_file)
code <- paste(original[1:grep("test <- bench",original)],collapse="\n")
code <- sub("XtX:::xtx_gram_build","build",code,fixed=TRUE)
library(XtX)
before <- getDLLRegisteredRoutines(dyn.load(commandArgs(TRUE)[1L]))$.Call$xtx_gop_plan
after <- XtX:::C_xtx_gop_plan
build <- XtX:::xtx_gram_build
e <- new.env(parent=environment(build))
environment(build) <- e
e$xtx_gram_plan <- XtX:::xtx_gram_plan
environment(e$xtx_gram_plan) <- e
eval(parse(text=paste0(code,'
    if (id != "four") next
    for (target in list(c(1,1),c(1,10),c(1,100),c(10,1))) {
        times <- matrix(0,2,10)
        for (i in 1:10) for (j in if (i%%2) 1:2 else 2:1) {
            e$C_xtx_gop_plan <- if (j==1) before else after
            p0 <- .Call(e$C_xtx_gop_plan,D,p,moments)
            stopifnot(p0[1]==j)
            a <- bench(target[1],target[2],TRUE)
            times[j,i] <- a[1]
            if (i==10) {
                cat(id,n,m,p,c("forced","auto")[j],c("Cells","Pairs")[j],target[1],target[2],median(times[j,]),a[2],a[3],sep=",")
                cat("\\n")
            }
        }
    }
    break
}')))
