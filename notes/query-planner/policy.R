# Counterfactual using measured executions from each exact graph.
for (file in c("native.csv","repeat.csv")) {
    x <- read.csv(file)
    stopifnot(nrow(x)==240)
    # Preserve complete paired normal equations. Do not change the
    # numerical algorithm of a quadratic. Preserve factor Gram paths.
    x$numeric <- x$kind %in% c("integer","numeric")
    x$heavy <- x$query %in% c("normal","multi","mixed","diagnostics")
    x$numeric_only <- with(x,numeric & !query %in% c("normal","diagnostics"))
    x$explore <- with(x,numeric_only | !heavy)
    x$gain <- x$stock-x$native
    x$win <- x$gain>0
    for (cohort in c("numeric_only","explore")) {
        s <- subset(x,n>3000)
        chosen <- s[s[[cohort]],]
        cat(file,cohort,nrow(chosen),"wins",sum(chosen$win),"loss",max(-chosen$gain),"ms\n")
        print(aggregate(cbind(stock,native,win)~requested,chosen,sum))
        print(aggregate(cbind(stock,native,win)~kind,chosen,sum))
        print(c(whole=sum(s$stock),replay=sum(s$stock)-sum(chosen$gain)))
    }
    print(aggregate(cbind(stock,native,win)~numeric+query,subset(x,n>3000),sum))
}
