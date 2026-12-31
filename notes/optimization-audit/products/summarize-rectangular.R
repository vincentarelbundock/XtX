d <- commandArgs(trailingOnly = TRUE)[1]
out <- lapply(1:2, function(t) {
    timings <- lapply(c("A1","B1","B2","A2"), function(v)
        read.table(file.path(d, paste0(v, "-", t, ".txt"))))
    key <- timings[[1]][,1:3]
    stopifnot(all(vapply(timings, function(z) identical(key, z[,1:3]), logical(1))))
    names(key) <- c("left", "right", "weighted")
    data.frame(workers = t, key,
        prior_ms = apply(cbind(timings[[1]][,4:8], timings[[4]][,4:8]), 1, median),
        changed_ms = apply(cbind(timings[[2]][,4:8], timings[[3]][,4:8]), 1, median))
})
write.csv(do.call(rbind,out), file.path(d, "rectangular.csv"), row.names = FALSE, quote = FALSE)
