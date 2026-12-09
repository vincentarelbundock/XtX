# Bar charts of the least squares comparison (bench/ols/results.csv, written
# by bench/ols/run.sh), for one mode (the site shows "formula"): the median
# time and the peak memory of each method on each design, fastest first, one
# row per design, time and memory in columns. XtX in green, every other method (base R
# included) in grey, no legend. A method whose coefficients differ from lm()'s is
# marked, one that stopped with an error is listed without a bar. Sourced by
# fit/lm_xtx.typ when the site is built.
library(ggplot2)
ols_chart <- function(res, mode) {
    r <- res[res$mode == mode, ]
    fam <- c(many_factors = "Many factors", mixed = "Mixed", few_factors = "Few factors",
             numeric = "Numeric only", aliased = "Aliased columns")
    r <- r[order(match(r$family, names(fam)), r$p), ]
    r$design <- paste0(fam[r$family], " (", r$p, " columns)")
    r$design <- factor(r$design, unique(r$design))
    r$who <- ifelse(r$method %in% c("lmXtX()", "XtX qr()"), "XtX",
                    ifelse(r$method == "lm()", "Base R", "Other packages"))
    num <- function(v) format(signif(v, 3), big.mark = ",", drop0trailing = TRUE, trim = TRUE)
    ## fastest first within each design (an error last), the same order in
    ## both measures
    r$key <- paste(r$design, r$method)
    o <- order(r$design, -ifelse(is.na(r$ms), Inf, r$ms))
    r$key <- factor(r$key, r$key[o])
    long <- rbind(transform(r, measure = "Median time, ms", value = ms,
                            label = ifelse(is.na(ms), "error", paste0(num(ms), ifelse(matches_lm %in% TRUE, "", " (differs)")))),
                  transform(r, measure = "Peak memory, MB", value = MB,
                            label = ifelse(is.na(MB), "", num(MB))))
    long$measure <- factor(long$measure, c("Median time, ms", "Peak memory, MB"))
    long$panel <- factor(paste0(long$design, "\n", long$measure),
                         as.vector(t(outer(levels(factor(long$design, unique(long$design))), levels(long$measure), paste, sep = "\n"))))
    ggplot(long, aes(ifelse(is.na(value), 0, value), key, fill = who)) +
        geom_col(width = 0.7) +
        geom_text(aes(label = label), hjust = -0.08, size = 3.1, colour = "grey30") +
        facet_wrap(~ panel, ncol = 2, scales = "free") +
        scale_y_discrete(labels = setNames(r$method, r$key)) +
        scale_x_continuous(expand = expansion(mult = c(0, 0.45)), labels = scales::label_comma(), n.breaks = 3) +
        scale_fill_manual(values = c("XtX" = "#18756d", "Base R" = "#a9a9a9", "Other packages" = "#a9a9a9"),
                          breaks = c("XtX", "Base R", "Other packages")) +
        labs(x = NULL, y = NULL, fill = NULL) +
        theme_minimal(base_size = 13) +
        theme(legend.position = "none",
              panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
              panel.spacing.x = unit(2, "lines"), panel.spacing.y = unit(0.8, "lines"),
              strip.text = element_text(face = "bold", hjust = 0, lineheight = 1.05),
              axis.text.y = element_text(family = "mono", colour = "grey20", size = 9),
              axis.text.x = element_text(size = 8),
              plot.margin = margin(5.5, 18, 5.5, 5.5))
}
