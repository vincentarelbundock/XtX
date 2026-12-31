# Arguments are stock serial, panel serial, stock parallel and panel parallel CSVs from production.R.
args <- commandArgs(TRUE)
compare <- function(before, after, target) {
    a <- subset(read.csv(before), threads == target)
    b <- subset(read.csv(after), threads == target)
    stopifnot(identical(a[1:4],b[1:4]))
    do.call(rbind,lapply(names(a)[5:8],function(op) {
        data.frame(a[1:4],op,base_ms=a[[op]],panel_ms=b[[op]],ratio=b[[op]]/a[[op]])
    }))
}
tab <- rbind(compare(args[1],args[2],1),compare(args[3],args[4],4))
write.csv(tab,"production.csv",row.names=FALSE)
report <- function(d) c(cases=nrow(d),wins=sum(d$ratio < 1),median=median(d$ratio),worst=max(d$ratio))
print(report(tab))
for (n in unique(tab$n)) {
    d <- tab[tab$n==n,]
    print(n)
    print(report(d))
    print(sapply(split(d,d$op),report))
    print(sapply(split(d,d$threads),report))
    print(d[d$ratio>=1,])
}
