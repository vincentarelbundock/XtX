# Rscript notes/query-planner/audit-r-summary.R notes/query-planner/audit-r.csv
x <- read.csv(commandArgs(TRUE)[1])
groups <- list(
    outside=c("outside","outside_diag"),
    unsupported=c("unsupported","matrix_rhs","groups"),
    partial=c("partial","factor_groups","designs","coefficients","keep"),
    optimized=c("gram_pair","weighted_pair","quadratic","factor","factor_pair","row_program",
                "numeric","integer","boolean","panel","full_and_diag","diag"),
    complex=c("complex","many_rhs","many_partial"),
    extreme=c("nan_tail","extreme_tail"),
    selection="selection", mixed_selection="selection_mixed",
    full="selection_full",
    solves="solves",
    registers="registers",
    prediction=c("prediction","prediction_mixed"),
    live=c("live","live_mixed"))
group <- setNames(rep(names(groups), lengths(groups)),unlist(groups,use.names=FALSE))[x$case]
stopifnot(!anyNA(group))
x$group <- group
x$size <- ifelse(x$n==503,"small","larger")
x$percent <- 100*(x$ratio-1)
for (k in c("plan_us","record_us","peak_mb","rise_mb"))
    x[[k]] <- x[[paste0("new_", k)]] - x[[paste0("base_", k)]]
by_group <- aggregate(cbind(percent,delta_ms,plan_us,record_us,peak_mb,rise_mb)~size+group,x,median)
by_group$count <- as.numeric(table(interaction(x$size,x$group))[interaction(by_group$size,by_group$group)])
print(by_group,digits=3)
print(head(x[order(-x$delta_ms),c("case","n","threads","base_ms","new_ms","percent","delta_ms","plan_us","rise_mb")],12),digits=3)
