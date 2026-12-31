# Reuse the previous audit's exact RNG sequence, design grid and
# plan-cache reset. Swap only the native build routine between timings.
source_file <- "notes/optimization-audit/followup/planner/adoption/repeated.R"
original <- readLines(source_file)
code <- paste(original[1:grep("test <- bench",original)],collapse="\n")
code <- sub("XtX:::xtx_gram_build","build",code,fixed=TRUE)
library(XtX)
before <- getDLLRegisteredRoutines(dyn.load(commandArgs(TRUE)[1L]))$.Call$xtx_gop_build
after <- XtX:::C_xtx_gop_build
build <- XtX:::xtx_gram_build
environment(build) <- new.env(parent=environment(build))
environment(build)$C_xtx_gop_build <- after
eval(parse(text=paste0(code,'
    for (target in list(c(1,1),c(1,10),c(1,100),c(10,1))) {
        times <- matrix(0,2,4)
        results <- matrix(0,2,3)
        for (i in 1:4) for (j in if (i%%2) 1:2 else 2:1) {
            environment(build)$C_xtx_gop_build <- if (j==1) before else after
            a <- bench(target[1],target[2],TRUE)
            times[j,i] <- a[1]
            results[j,] <- a
        }
        for (j in 1:2) {
            cat(id,n,m,p,c("old","new")[j],route,target[1],target[2],median(times[j,]),results[j,2],results[j,3],sep=",")
            cat("\\n")
        }
    }
}')))
