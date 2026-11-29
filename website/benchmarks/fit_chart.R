# Bar chart of a model-fit benchmark (results/lm.csv, results/glm.csv): the
# median time and the memory allocated of each fitter, fastest first, one row
# per model, time and memory in columns; xtx.fit
# in green, every other fitter (base R included) in grey, no legend. A fitter whose
# coefficients differ from base R's is marked, one that stopped with an
# error is listed without a bar. Sourced by fit/lm_xtx.typ and
# fit/glm_xtx.typ when the site is built.
library(ggplot2)
fit_chart <- function(name) {
    xtx_fun <- if (name == "glm") "glm_xtx()" else "lm_xtx()"
    r <- read.csv(file.path("..", "benchmarks", "results", paste0(name, ".csv")), colClasses = "character")
    unit <- c(ns = 1e-6, "µs" = 1e-3, us = 1e-3, ms = 1, s = 1e3, m = 6e4)
    med <- trimws(r$median)
    r$ms <- as.numeric(sub("[^0-9.]+$", "", med)) * unit[sub("^[0-9.]+", "", med)]
    r$who <- ifelse(grepl("_xtx", r$expression), "xtx.fit",
                    ifelse(r$expression %in% c("lm()", "glm()"), "Base R", "Other packages"))
    r$model <- factor(r$model, unique(r$model))
    mem <- trimws(r$mem_alloc)
    r$MB <- as.numeric(sub("[^0-9.]+$", "", mem)) * c(B = 2^-20, KB = 2^-10, MB = 1, GB = 2^10)[sub("^[0-9.]+", "", mem)]
    num <- function(v) format(signif(v, 3), big.mark = ",", drop0trailing = TRUE, trim = TRUE)
    ## fastest first within each model (an error last), the same order in
    ## both measures
    r$key <- paste(r$model, r$expression)
    o <- order(r$model, -ifelse(is.na(r$ms), Inf, r$ms))
    r$key <- factor(r$key, r$key[o])
    long <- rbind(transform(r, measure = "Median time, ms", value = ms,
                            label = ifelse(is.na(ms), "error", paste0(num(ms), ifelse(matches == "TRUE", "", " (differs)")))),
                  transform(r, measure = "Memory allocated, MB", value = MB,
                            label = ifelse(is.na(MB), "", num(MB))))
    long$measure <- factor(long$measure, c("Median time, ms", "Memory allocated, MB"))
    long$panel <- factor(paste0(long$model, "\n", long$measure),
                         as.vector(t(outer(levels(factor(long$model, unique(long$model))), levels(long$measure), paste, sep = "\n"))))
    ggplot(long, aes(ifelse(is.na(value), 0, value), key, fill = who)) +
        geom_col(width = 0.7) +
        geom_text(aes(label = label), hjust = -0.1, size = 3.8, colour = "grey30") +
        facet_wrap(~ panel, ncol = 2, scales = "free") +
        scale_y_discrete(labels = setNames(r$expression, r$key)) +
        scale_x_continuous(expand = expansion(mult = c(0, 0.4)), labels = scales::label_comma(), n.breaks = 3) +
        scale_fill_manual(values = c("xtx.fit" = "#18756d", "Base R" = "#a9a9a9", "Other packages" = "#a9a9a9"),
                          breaks = c("xtx.fit", "Base R", "Other packages")) +
        labs(x = NULL, y = NULL, fill = NULL,
             caption = paste0(xtx_fun, " in green. Every fitter at its package defaults, from the formula and the data.\n",
                              "Fitters that build a model frame with na.omit() copy the data even when no value is missing:\n",
                              xtx_fun, " skips that copy, and fixest builds no model frame. Part of the difference on numeric\n",
                              "data is that copy.")) +
        theme_minimal(base_size = 15) +
        theme(legend.position = "none",
              panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
              panel.spacing = unit(1.5, "lines"),
              strip.text = element_text(face = "bold", hjust = 0, lineheight = 1.05),
              axis.text.y = element_text(family = "mono", colour = "grey20"),
              axis.title = element_text(colour = "grey35"),
              plot.caption = element_text(colour = "grey35", hjust = 0, size = 11, lineheight = 1.1),
              plot.caption.position = "plot",
              plot.margin = margin(5.5, 24, 5.5, 5.5))
}
