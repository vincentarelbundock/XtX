for (suffix in c("", "-repeat")) {
    load_run <- function(version) read.csv(paste0(version, suffix, ".csv"))
    x <- merge(load_run("old"), load_run("new"), by = 1:6)
    stopifnot(nrow(x) == 156)
    x$class <- with(x, ifelse(r > p, "wide", ifelse(p * p > n, "square", "both")))
    print(aggregate(cbind(ms.x, ms.y, win = ms.x > ms.y) ~ class + workers, x, sum))
    print(colSums(x[c("ms.x", "ms.y")]))
    print(max(x$error.y))
    print(head(x[order(x$ms.x - x$ms.y), ], 4))
}
for (file in c("paired.csv", "final.csv")) {
x <- read.csv(file)
stopifnot(nrow(x) == 156)
x$class <- with(x, ifelse(r > p, "wide", ifelse(p * p > n, "square", "both")))
print(aggregate(cbind(old_ms,new_ms, win = old_ms > new_ms) ~ class + workers, x, sum))
print(colSums(x[c("old_ms", "new_ms")]))
print(max(x$new_error))
print(head(x[order(x$old_ms - x$new_ms), ], 4))
}
