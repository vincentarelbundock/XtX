for(file in commandArgs(TRUE)) {
    print(file)
    x <- read.csv(file)
    stopifnot(nrow(x)==240, !anyDuplicated(x[1:5]))
    for(size in c("small","large")) {
        cat(size,"\n")
        s <- x[if(size=="small") x$n<3000 else x$n>3000,]
        cols <- intersect(c("separate","stock","rescans","row","panel","cold","split","native"),names(x))
        data <- s[cols]
        print(round(colSums(data),2))
        if(size=="small") next
        comp <- if("native" %in% names(x)) s$native else s$panel
        data$wins <- as.integer(comp<s$stock)
        for(by in c("query","kind","requested")) print(aggregate(data,s[by],sum))
        if("native" %in% names(x)) {
            print(aggregate(data,s[c("kind","query")],sum))
            print(head(s[order(s$stock-comp),c(1:5,11:14)],6))
        }
        if("rescans" %in% names(x)) {
            print(max(x$error))
            print(sum(s$panel<s$rescans))
            print(sum(s$panel<s$row))
        }
    }
}
if(file.exists("stress.csv")) {
    s <- read.csv("stress.csv")
    print(aggregate(cbind(stock,shared,stock_bytes,shared_bytes,win=stock>shared)~test,s,sum))
    print(aggregate(cbind(stock,shared,stock_bytes,shared_bytes,win=stock>shared)~kind,s,sum))
}
if(file.exists("controls.csv")) {
    c <- read.csv("controls.csv")
    print(aggregate(c[6:11],c["query"],sum))
    print(colSums(c[6:10]))
}
if(file.exists("fit.csv")) {
    f <- read.csv("fit.csv")
    print(aggregate(cbind(stock,staged_stock,hybrid,both,win=hybrid<stock)~kind,f,sum))
    print(colSums(f[5:8]))
}
if(file.exists("holdout.csv")) {
    h <- read.csv("holdout.csv")
    stopifnot(nrow(h)==60)
    print(aggregate(cbind(stock,native,win=stock>native)~query,h,sum))
    print(aggregate(cbind(stock,native,win=stock>native)~requested,h,sum))
    print(aggregate(cbind(stock,native,win=stock>native)~kind,h,sum))
    print(table(h$workers))
    print(head(h[order(h$stock-h$native),c(1:5,9,11,14)],5))
}
