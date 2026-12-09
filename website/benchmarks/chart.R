# Shared helpers for the benchmark charts of the website: reading the results
# saved by run.R, the colours, the theme, and one standard bar chart. Sourced
# by every page that draws a benchmark, from the page's own directory.
library(ggplot2)

bench_dir <- local({
    d <- c("benchmarks", file.path("..", "benchmarks"))
    d[dir.exists(d)][1]
})

# "1.2ms", " 3.02GB" -> numbers in ms or MB
bench_amount <- function(x, units) {
    x <- trimws(x)
    unname(as.numeric(sub("[^0-9.]+$", "", x)) * units[sub("^[0-9.]+", "", x)])
}
bench_ms <- function(x) bench_amount(x, c(ns = 1e-6, "µs" = 1e-3, us = 1e-3, ms = 1, s = 1e3, m = 6e4))
bench_mb <- function(x) bench_amount(x, c(B = 2^-20, KB = 2^-10, MB = 1, GB = 2^10))

# Three significant digits, with thousands separators
bench_fmt <- function(v) ifelse(is.na(v), "",
    ifelse(v < 0.01, "<0.01", format(signif(v, 3), big.mark = ",", scientific = FALSE, drop0trailing = TRUE, trim = TRUE)))

# The label of a time bar: the time, and for XtX its repeated time when
# known. The bar is the first call of an operation on a fresh design
# (first_call() in setup.R); later calls on the same design skip the scan of
# its variables, and the label gives their time: "1.8 (repeated: 0.8)".
bench_time_label <- function(ms, repeated = NULL) {
    out <- bench_fmt(ms)
    if (is.null(repeated)) return(out)
    has <- !is.na(repeated)
    out[has] <- paste0(out[has], " (repeated: ", bench_fmt(repeated[has]), ")")
    out
}

bench_colours <- c("XtX" = "#18756d", "Base R" = "#a9a9a9")

bench_theme <- function() {
    theme_minimal(base_size = 14) +
        theme(panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
              panel.spacing = unit(1.5, "lines"),
              strip.text = element_text(face = "bold", hjust = 0),
              axis.text.y = element_text(family = "mono", colour = "grey20", lineheight = 1.2))
}

# The standard chart: one bar per command, in the order given (first on top),
# XtX in green and everything else in grey, with the median time and, when
# known, the memory allocated side by side. `res` has columns `command`, `ms`
# (in the unit of `time`), optionally `MB` and `repeated` (the repeated time
# of XtX, in the unit of `time`, given in the label), and `XtX` (logical).
bench_bars <- function(res, time = "Median time, ms") {
    res$command <- factor(res$command, rev(unique(res$command)))
    res$who <- ifelse(res$xtx, "XtX", "Base R")
    long <- data.frame(res[c("command", "who")], measure = time, value = res$ms)
    if (!is.null(res$MB) && any(!is.na(res$MB)))
        long <- rbind(long, data.frame(res[c("command", "who")], measure = "Memory allocated, MB", value = res$MB))
    long$measure <- factor(long$measure, c(time, "Memory allocated, MB"))
    long$label <- bench_fmt(long$value)
    if (!is.null(res$repeated)) {
        is_time <- long$measure == time
        long$label[is_time] <- bench_time_label(res$ms, res$repeated)
    }
    ggplot(long, aes(ifelse(is.na(value), 0, value), command, fill = who)) +
        geom_col(width = 0.7) +
        geom_text(aes(label = label), hjust = -0.12, size = 3.6, colour = "grey30") +
        facet_wrap(~ measure, scales = "free_x") +
        scale_x_continuous(expand = expansion(mult = c(0, if (is.null(res$repeated)) 0.35 else 0.75)),
                           labels = scales::label_comma()) +
        scale_fill_manual(values = bench_colours) +
        labs(x = NULL, y = NULL) +
        bench_theme() +
        theme(legend.position = "none")
}

# The chart of a results file of run.R (results/<name>.csv). `XtX` says which
# rows are xtx: a regular expression on the expression column, or a logical
# vector; `labels`, if given, replaces the expressions on the axis. A
# `repeated` column (with_first() in setup.R) is given in the labels.
bench_chart <- function(name, xtx = "fast_|xtx|grouped|every row", labels = NULL) {
    r <- read.csv(file.path(bench_dir, "results", paste0(name, ".csv")), colClasses = "character")
    if (is.character(xtx)) xtx <- grepl(xtx, r$expression)
    res <- data.frame(command = if (is.null(labels)) r$expression else labels,
                      ms = bench_ms(r$median), MB = bench_mb(r$mem_alloc), xtx = xtx)
    if (!is.null(r$repeated)) res$repeated <- bench_ms(r$repeated)
    bench_bars(res)
}
