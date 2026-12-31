args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
stopifnot(nrow(d)==150L, all(is.finite(as.matrix(d[,12:15]))), max(d$worst_error)<1e-9)
d$current <- ifelse(d$selected, d$rows_ms, d$full_ms)
d$extra <- d$pack_ms - d$current
d$best <- pmin(d$rows_ms, d$full_ms)
groups <- list(all = d, one = subset(d, workers == 1), two = subset(d, workers == 2),
               strips = subset(d, shape == "strip"), weighted = subset(d, weights),
               integer = subset(d, kind == "integer"))
stats <- do.call(rbind, lapply(names(groups), function(key) {
    x <- groups[[key]]
    data.frame(group=key, n=nrow(x), current_ms=sum(x$current), packed_ms=sum(x$pack_ms),
               wins=sum(x$extra<0), beats_both=sum(x$pack_ms<x$best),
               worst_loss_ms=max(0,x$extra), loss_gt_1ms=sum(x$extra>1),
               worst_error=max(x$worst_error))
}))
write.csv(stats,args[2],quote=FALSE,row.names=FALSE)
