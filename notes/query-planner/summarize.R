summary_by <- function(x) {
    x$win <- x$native<x$stock
    x$gain <- x$stock-x$native
    x$ratio <- x$native/x$stock
    print(median(x$ratio))
    print(aggregate(ratio~kind,x,median))
    print(aggregate(cbind(stock,native,win)~query,x,sum))
    print(aggregate(cbind(stock,native,win)~kind,x,sum))
    print(aggregate(cbind(stock,native,win)~requested,x,sum))
    print(colSums(x[c("stock","native","win")]))
    print(head(x[order(x$gain),c("kind","n","p","query","requested","stock","native")],3))
}
for (study in c("main","holdout")) {
    paths <- if(study=="main") c("native","repeat","controlled") else
             c("holdout","holdout-repeat","holdout-controlled")
    sets <- lapply(paste0(paths,".csv"),read.csv)
    for(x in sets) stopifnot(nrow(x)==if(study=="main")240 else 60,
                             identical(x[1:5],sets[[1]][1:5]))
    stopifnot(all(sets[[3]]$workers==1))
    for(i in 1:2) {
        cat(study,i,"\n")
        one <- subset(sets[[3]],requested==1)
        many <- subset(sets[[i]],requested!=1)
        x <- rbind(one,many)
        if(study=="main") {
            x <- subset(x,n>3000)
            cohort <- subset(x,kind %in% c("numeric","integer") &
                                 !query %in% c("normal","diagnostics"))
            summary_by(cohort)
        }
        summary_by(x)
    }
}
