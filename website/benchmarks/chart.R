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

# The chart of the task of workflow.R (and python/workflow.py): one row of
# panels per data set, one column per measure (the median time, and the
# memory allocated when the results have an MB column), one line per number
# of rows, the other package and XtX as two points on a log scale, and the
# ratio on the right ("5.2x faster", "13x less" for XtX). `packages` gives
# the other package, then XtX, and `labels` their legend.
bench_workflow_chart <- function(res, packages, labels = packages, colour = "#a9a9a9") {
    measures <- c(ms = "Median time, ms", MB = "Memory allocated, MB")
    cols <- intersect(names(measures), names(res))
    cols <- cols[vapply(cols, function(k) any(!is.na(res[[k]])), TRUE)]
    lev <- format(sort(unique(res$n)), big.mark = ",", scientific = FALSE, trim = TRUE)
    ds <- unique(res$dataset)
    strip <- setNames(paste0(ds, " (", res$p[match(ds, res$dataset)], " columns)"), ds)
    long <- do.call(rbind, lapply(cols, function(k) data.frame(
        panel = factor(strip[res$dataset], strip),
        rows = factor(format(res$n, big.mark = ",", scientific = FALSE, trim = TRUE), rev(lev)),
        package = factor(res$package, packages),
        measure = factor(measures[[k]], measures[cols]),
        unit = k, v = res[[k]])))
    other <- long[long$package == packages[1], ]
    xtx <- long[long$package == packages[2], ]
    key <- function(d) paste(d$panel, d$rows, d$measure)
    xtx <- xtx[match(key(other), key(xtx)), ]
    ratio <- other$v / xtx$v
    num <- function(r) ifelse(r < 9.95, sprintf("%.1f", r), sprintf("%.0f", r))
    more <- ifelse(other$unit == "MB", "x less", "x faster")
    less <- ifelse(other$unit == "MB", "x more", "x slower")
    lab <- ifelse(ratio >= 1, paste0(num(ratio), more), paste0(num(1 / ratio), less))
    xmax <- tapply(long$v, long$measure, max, na.rm = TRUE) * 40
    seg <- data.frame(other[c("panel", "rows", "measure")], lo = pmin(other$v, xtx$v),
                      hi = pmax(other$v, xtx$v), label = lab, xlab = xmax[as.character(other$measure)])
    ggplot(long, aes(v, rows)) +
        geom_segment(data = seg, aes(x = lo, xend = hi, y = rows, yend = rows), colour = "grey80", linewidth = 1.2) +
        geom_point(aes(colour = package), size = 3) +
        geom_text(data = seg, aes(x = xlab, y = rows, label = label), hjust = 1, size = 3.2, colour = "grey30") +
        facet_grid(panel ~ measure, scales = "free_x") +
        scale_x_log10(labels = scales::label_comma(drop0trailing = TRUE), expand = expansion(mult = c(0.05, 0.02))) +
        scale_colour_manual(values = setNames(c(colour, bench_colours[["XtX"]]), packages),
                            breaks = rev(packages), labels = rev(labels)) +
        labs(x = "Log scale", y = "Rows", colour = NULL) +
        bench_theme() +
        theme(legend.position = "bottom", strip.text.y = element_text(angle = 0, hjust = 0),
              panel.grid.major.y = element_line(colour = "grey94"))
}

# The results of workflow.R (R) or python/workflow.py (`python = TRUE`)
bench_workflow <- function(python = FALSE) {
    read.csv(file.path(bench_dir, "results", if (python) "python_workflow.csv" else "workflow.csv"))
}
