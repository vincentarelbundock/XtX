# Score existing forced-route timings without fitting a replacement.
args <- commandArgs(trailingOnly = TRUE)
x <- read.csv(args[1])
stopifnot(nrow(x) == 350L, max(x$direct_error, x$full_error) < 1e-9,
          all(x$selected == (16 * x$na * x$nb <= x$p^2)))
x$family <- with(x, ifelse(shape %in% c("strip","offset","repeat"), shape, ifelse(groups > 0, "grouped", kind)))
policies <- list(faster = x$direct_ms < x$full_ms, direct = rep(TRUE, nrow(x)),
                 full = rep(FALSE, nrow(x)))
for (k in c(4, 8, 16, 32, 64)) {
    policies[[paste0("ratio", k)]] <- k * x$na * x$nb <= x$p^2
}
out <- list()
for (family in c("all", unique(x$family))) {
    i <- family == "all" | x$family == family
    for (rule in names(policies)) {
        ms <- ifelse(policies[[rule]][i], x$direct_ms[i], x$full_ms[i])
        extra <- ms - pmin(x$direct_ms[i], x$full_ms[i])
        out[[length(out)+1L]] <- data.frame(family, rule, cases = sum(i),
            total_ms = sum(ms), extra_ms = sum(extra), worst_extra_ms = max(extra),
            above_one_ms = sum(extra > 1))
    }
}
write.csv(do.call(rbind, out), args[2], row.names = FALSE, quote = FALSE)
